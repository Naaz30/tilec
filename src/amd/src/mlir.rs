// the entire matrix is divided into tiles
// each tile belonging to a 'workgroup' 
// a workgroup is a group of threads or work-items(amd terms) that share fast memory (LDS) and run in one CU and can wait for barrier
// a workgroup is divided into 'wavefronts' , another smaller group of threads within a workgroup
// one wavefront corresponds to one Lockstep group (instructions always issue at wavefront granularity, with all threads in the wavefront executing the same instruction in lockstep)
// one work-ietm = one thread = one copy of kernel
// a compute unit (CU) same as a GPU core
// one CU has 4 SIMD units, can run multiple wavefronts through scheduling
// LDS = shared scratchpad memory shared by a workgroup
// HBM = global memory or main memory
// 1 wavefront =  64 work-items (fixed by hardware on MI200/MI300, gfx9; RDNA can also run 32)
// 1 workgroup = 4 wavefronts (user's choice: 1 to 16, since a workgroup is at most 1024 work-items)
// VGPR or Vector Registers = each CU has a 512 KB VGPR file (register file) -> one register per work-item
// SGPR or Scalar Registers = holds a value shared by the whole wavefront.
// AccVGPRs or AGPRs = registers specifically to hold MFMA accumulators. On the MI100 they were a separate pool (256 VGPR and 256 AccVGPR). On MI200/MI300 they share the 512 KB file with ordinary VGPRs.

use pyo3::prelude::*;

use crate::ir::{Attr, Function};

const PATCH_ROW_SIZE: usize = 4;
const PATCH_COL_SIZE: usize = 4;

const TILE_ROW_SIZE: usize = 64;
const TILE_COL_SIZE: usize = 64;

const SIMD_SIZE: usize = 64;

const SIMDS_X: usize = TILE_ROW_SIZE / 32;
const SIMDS_Y: usize = TILE_COL_SIZE / 32;

const NUMWARPS: usize = SIMDS_X * SIMDS_Y;

pub fn program_id(backend: &mut Backend, axis: &str) -> String {
    let ssa = backend.get_ssa();
    backend.line(format!("{ssa} = gpu.block_id {axis}"));
    let id = backend.get_ssa();
    backend.line(format!("{id} = arith.index_cast {ssa} : index to i32"));
    id
}

fn emit(backend: &mut Backend, rhs: String) -> String {
    let ssa = backend.get_ssa();
    backend.line(format!("{ssa} = {rhs}"));
    ssa
}





pub fn get_patch(backend: &mut Backend) -> (String, String) {
    let ssa = backend.get_ssa();
    backend.line(format!("{ssa} = gpu.thread_id x"));
    let tid = emit(backend, format!("arith.index_cast {ssa} : index to i32"));

    let simd_size = emit(backend, format!("arith.constant {SIMD_SIZE} : i32"));
    let ssa1 = emit(backend, format!("arith.divui {tid}, {simd_size} : i32"));
    let ssa2 = emit(backend, format!("arith.remui {tid}, {simd_size} : i32"));

    let simds_y = emit(backend, format!("arith.constant {SIMDS_Y} : i32"));
    let x_simd = emit(backend, format!("arith.divui {ssa1}, {simds_y} : i32"));
    let y_simd = emit(backend, format!("arith.remui {ssa1}, {simds_y} : i32"));

    let c32 = emit(backend, "arith.constant 32 : i32".to_string());
    let pos_x = emit(backend, format!("arith.muli {x_simd}, {c32} : i32"));
    let pos_y = emit(backend, format!("arith.muli {y_simd}, {c32} : i32"));

    let c8 = emit(backend, "arith.constant 8 : i32".to_string());
    let x = emit(backend, format!("arith.divui {ssa2}, {c8} : i32"));
    let y = emit(backend, format!("arith.remui {ssa2}, {c8} : i32"));

    let prow = emit(backend, format!("arith.constant {PATCH_ROW_SIZE} : i32"));
    let pcol = emit(backend, format!("arith.constant {PATCH_COL_SIZE} : i32"));
    let x = emit(backend, format!("arith.muli {x}, {prow} : i32"));
    let y = emit(backend, format!("arith.muli {y}, {pcol} : i32"));
    let row0 = emit(backend, format!("arith.addi {pos_x}, {x} : i32"));
    let col0 = emit(backend, format!("arith.addi {pos_y}, {y} : i32"));

    (row0, col0)
}

pub fn load(backend: &mut Backend, f: &Function, ptr: usize, matrix_ssa: &str, num_warps: usize) -> Vec<String> {
    assert_eq!(num_warps, NUMWARPS);

    let (row0, col0) = get_patch(backend);

    let mut values = Vec::new();
    for i in 0..PATCH_ROW_SIZE {
        for j in 0..PATCH_COL_SIZE {
            let ci = emit(backend, format!("arith.constant {i} : i32"));
            let cj = emit(backend, format!("arith.constant {j} : i32"));
            let row = emit(backend, format!("arith.addi {row0}, {ci} : i32"));
            let col = emit(backend, format!("arith.addi {col0}, {cj} : i32"));
            let e = eval(backend, f, ptr, &[row, col]);
            let e = emit(backend, format!("arith.index_cast {e} : i32 to index"));
            values.push(emit(backend, format!("memref.load {matrix_ssa}[{e}] : memref<?xf32>")));
        }
    }
    values
}

fn arg_of(f: &Function, v: usize) -> Option<usize> {
    if let Some(i) = f.params.iter().position(|(_, p)| *p == v) {
        return Some(i);
    }
    let op = f.ops.iter().find(|op| op.result == Some(v))?;
    arg_of(f, *op.operands.first()?)
}

fn eval(backend: &mut Backend, f: &Function, v: usize, idx: &[String]) -> String {
    if let Some(a) = f.params.iter().position(|(_, p)| *p == v) {
        if f.ty(v).ptr {
            return emit(backend, "arith.constant 0 : i32".to_string());
        }
        let c0 = emit(backend, "arith.constant 0 : index".to_string());
        return emit(backend, format!("memref.load %a{a}[{c0}] : memref<1xi32>"));
    }

    let op = f.ops.iter().find(|op| op.result == Some(v)).unwrap();
    match op.opcode {
        "arange" => {
            let Attr::Int(start) = op.attr("start") else { unreachable!() };
            let s = emit(backend, format!("arith.constant {start} : i32"));
            emit(backend, format!("arith.addi {s}, {} : i32", idx[0]))
        }
        "program_id" => {
            let axis = match op.attr("axis") {
                Attr::Int(1) => "y",
                Attr::Int(2) => "z",
                _ => "x",
            };
            program_id(backend, axis)
        }
        "constant" => {
            let Attr::Int(c) = op.attr("value") else { panic!("AMD backend: only integer constants in addresses") };
            emit(backend, format!("arith.constant {c} : i32"))
        }
        "addptr" | "binary" => {
            let a = eval(backend, f, op.operands[0], idx);
            let b = eval(backend, f, op.operands[1], idx);
            if op.opcode == "binary" && matches!(op.attr("kind"), Attr::Str("mul")) {
                emit(backend, format!("arith.muli {a}, {b} : i32"))
            } else {
                emit(backend, format!("arith.addi {a}, {b} : i32"))
            }
        }
        "broadcast" => eval(backend, f, op.operands[0], idx),
        "expand_dims" => {
            let Attr::Int(axis) = op.attr("axis") else { unreachable!() };
            let mut sub = idx.to_vec();
            sub.remove(*axis as usize);
            eval(backend, f, op.operands[0], &sub)
        }
        other => panic!("AMD backend: cannot evaluate {other}"),
    }
}


pub struct Backend {
    pub ssa: usize,
    pub body: Vec<String>,
}

impl Backend {
    pub fn new() -> Backend {
        Backend { ssa: 0, body: Vec::new() }
    }

    pub fn get_ssa(&mut self) -> String {
        self.ssa += 1;
        format!("%{}", self.ssa)
    }

    pub fn line(&mut self, s: String) {
        self.body.push(s);
    }

    pub fn generate(&mut self, f: &Function, num_warps: usize) -> PyResult<String> {

        let args: Vec<String> = f.params.iter().enumerate()
            .map(|(i, (_, v))| {
                let t = f.ty(*v);
                if t.ptr {
                    format!("%a{i}: memref<?x{}>", t.elem.name())
                } else {
                    format!("%a{i}: memref<1x{}>", t.elem.name())
                }
            })
            .collect();
        self.body.push("module attributes {gpu.container_module} {".to_string());
        self.body.push("gpu.module @tilec {".to_string());
        self.body.push(format!("gpu.func @{}({}) kernel {{", f.name, args.join(", ")));

        for op in &f.ops {
            if op.opcode == "program_id" {
                let axis = match op.attr("axis") {
                    Attr::Int(1) => "y",
                    Attr::Int(2) => "z",
                    _ => "x",
                };
                program_id(self, axis);
            }

            if op.opcode == "load" {
                if let Some(a) = arg_of(f, op.operands[0]) {
                    load(self, f, op.operands[0], &format!("%a{a}"), num_warps);
                }
            }
        }

        self.body.push("gpu.return".to_string());
        self.body.push("}".to_string());
        self.body.push("}".to_string());
        self.body.push("}".to_string());
        Ok(self.body.join("\n"))
    }
}


pub fn generate(f: &Function, num_warps: usize) -> PyResult<String> {
    let mlir = Backend::new().generate(f, num_warps)?;
    println!("{mlir}");
    Ok(mlir)
}

pub fn lower(_tool: &str, ir: &str) -> PyResult<(String, String)> {
    Ok((ir.to_string(), String::new()))
}

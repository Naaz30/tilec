mod frontend;
mod ir;
#[path = "../metal/src/mlir.rs"]
mod metal;
#[path = "../amd/src/mlir.rs"]
mod amd;

use std::collections::HashMap;

use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use ir::{Elem, Type};

create_exception!(_core, CompileError, PyException, "A kernel could not be compiled.");

fn parse_type(s: &str) -> PyResult<Type> {
    match s {
        "ptr<f32>" => Ok(Type { elem: Elem::F32, ptr: true, shape: vec![] }),
        "i32" => Ok(Type::scalar(Elem::I32)),
        _ => Err(CompileError::new_err(format!("unsupported parameter type {s}"))),
    }
}

#[pyfunction]
#[pyo3(signature = (fdef, param_types, constexprs, globals, source, first_line, num_warps=4, backend="metal"))]
fn compile<'py>(fdef: Bound<'py, PyAny>, param_types: HashMap<String, String>,
                constexprs: Bound<'py, PyDict>, globals: Bound<'py, PyDict>,
                source: &str, first_line: usize, num_warps: usize, backend: &str) -> PyResult<(String, String)> {
    let types = param_types.iter()
        .map(|(k, v)| Ok((k.clone(), parse_type(v)?)))
        .collect::<PyResult<HashMap<_, _>>>()?;
    let name: String = fdef.getattr("name")?.extract()?;
    let mut fe = frontend::FrontEnd::new(&name, globals, source, first_line);
    fe.build(&fdef, &types, &constexprs)?;
    let ir = fe.func.to_string();
    match backend {
        "metal" => match std::env::var("TILEC_OPT") {
            Ok(tool) if !tool.is_empty() => {
                let (opt, msl) = metal::lower(&tool, &metal::generate(&fe.func, num_warps)?)?;
                Ok((format!("{ir}\n\n{opt}"), msl))
            }
            _ => Err(CompileError::new_err(format!("only lowering via mlir supported now"))),
        },
        "amd" => {
            let (opt, code) = amd::lower("", &amd::generate(&fe.func, num_warps)?)?;
            Ok((format!("{ir}\n\n{opt}"), code))
        }
        _ => Err(CompileError::new_err(format!("unknown backend {backend:?} (use \"metal\" or \"amd\")"))),
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(compile, m)?)?;
    m.add("CompileError", m.py().get_type::<CompileError>())?;
    Ok(())
}

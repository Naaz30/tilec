import ast
import ctypes
import inspect
import os
import subprocess
import tempfile
import textwrap
from dataclasses import dataclass, field

from . import language as tl
from ._core import compile as _compile

os.environ.setdefault("TILEC_OPT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                "mlir", "build", "tilec-opt"))



# the entire matrix is divided into tiles
# each tile belonging to a 'workgroup' 
# a workgroup is a group of threads or work-items(amd terms) that share fast memory (LDS) and run in one CU and can wait for barrier
# a workgroup is divided into 'wavefronts' , another smaller group of threads within a workgroup
# one wavefront corresponds to one Lockstep group (instructions always issue at wavefront granularity, with all threads in the wavefront executing the same instruction in lockstep)
# one work-ietm = one thread = one copy of kernel
# a compute unit (CU) same as a GPU core
# one CU has 4 SIMD units, can run multiple wavefronts through scheduling
# LDS = shared scratchpad memory shared by a workgroup
# HBM = global memory or main memory
# 1 wavefront =  64 work-items (fixed by hardware on MI200/MI300, gfx9; RDNA can also run 32)
# 1 workgroup = 4 wavefronts (user's choice: 1 to 16, since a workgroup is at most 1024 work-items)
# VGPR or Vector Registers = each CU has a 512 KB VGPR file (register file) -> one register per work-item
# SGPR or Scalar Registers = holds a value shared by the whole wavefront.
# AccVGPRs or AGPRs = registers specifically to hold MFMA accumulators. On the MI100 they were a separate pool (256 VGPR and 256 AccVGPR). On MI200/MI300 they share the 512 KB file with ordinary VGPRs.


WAVE_SIZE = 64
_LIBRARIES: dict = {}
_HIP = None




def _arg_type(x) -> str:
    if str(getattr(x, "dtype", "")) == "torch.float32":
        return "ptr<f32>"
    if isinstance(x, int) and not isinstance(x, bool):
        return "i32"
    raise TypeError(f"unsupported kernel argument {x!r} (use float32 tensors and ints)")


@dataclass
class CompiledKernel:
    name: str
    ir: str = field(repr=False)
    num_warps: int = 4


class JITFunction:
    def __init__(self, fn):
        self.fn = fn
        self.signature = inspect.signature(fn)
        self.constexpr_names = {n for n, p in self.signature.parameters.items()
                                if p.annotation is tl.constexpr}
        if "NUM_WARPS" not in self.constexpr_names:
            raise TypeError(f"{fn.__name__}: add a `NUM_WARPS: tl.constexpr` parameter")
        self.cache: dict = {}

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.run(grid, *args, **kwargs)

    def _bind(self, args, kwargs):
        params = dict(self.signature.bind(*args, **kwargs).arguments)
        constexprs = {k: v for k, v in params.items() if k in self.constexpr_names}
        runtime = {k: v for k, v in params.items() if k not in self.constexpr_names}
        return runtime, constexprs

    def compile(self, runtime, constexprs) -> CompiledKernel:
        num_warps = constexprs.get("NUM_WARPS")
        if not isinstance(num_warps, int) or not 1 <= num_warps <= 1024 // WAVE_SIZE:
            raise ValueError(f"NUM_WARPS must be an int from 1 to {1024 // WAVE_SIZE}, got {num_warps!r}")
        types = {k: _arg_type(v) for k, v in runtime.items()}
        key = (tuple(sorted(types.items())), tuple(sorted((k, repr(v)) for k, v in constexprs.items())))
        if key not in self.cache:
            lines, first_line = inspect.getsourcelines(self.fn)
            source = textwrap.dedent("".join(lines))
            fdef = ast.parse(source).body[0]                    
            ir = _compile(fdef, types, constexprs, self.fn.__globals__,
                          source, first_line)
            self.cache[key] = CompiledKernel(self.fn.__name__, ir, num_warps)
        return self.cache[key]

    def inspect(self, *args, **kwargs) -> CompiledKernel:
        return self.compile(*self._bind(args, kwargs))

    def run(self, grid, *args, **kwargs):
        runtime, constexprs = self._bind(args, kwargs)
        ck = self.compile(runtime, constexprs)
        _launch(ck, grid, list(runtime.values()))
        return ck


def _hip():
    global _HIP
    if _HIP is None:
        import torch
        candidates = [os.path.join(os.path.dirname(torch.__file__), "lib", "libamdhip64.so"),
                      os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "lib", "libamdhip64.so"),
                      "libamdhip64.so"]
        for path in candidates:
            try:
                _HIP = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                break
            except OSError:
                continue
        else:
            raise RuntimeError("could not load libamdhip64.so (is this a ROCm build of PyTorch?)")
    return _HIP


def _check(err, what):
    if err != 0:
        raise RuntimeError(f"{what} failed with HIP error {err}")


def _arch():
    import torch
    return os.environ.get("TILEC_ARCH") or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]


def _code_object(ir: str) -> bytes:
    clang = os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "llvm", "bin", "clang")
    with tempfile.TemporaryDirectory() as tmp:
        src, out = os.path.join(tmp, "kernel.ll"), os.path.join(tmp, "kernel.hsaco")
        with open(src, "w") as f:
            f.write(ir)
        subprocess.run([clang, "-x", "ir", src, "-target", "amdgcn-amd-amdhsa", f"-mcpu={_arch()}",
                        "-O3", "-nogpulib", "-o", out], check=True)
        with open(out, "rb") as f:
            return f.read()


def _function(ck):
    if ck.ir not in _LIBRARIES:
        hip = _hip()
        image = _code_object(ck.ir)
        module, function = ctypes.c_void_p(), ctypes.c_void_p()
        _check(hip.hipModuleLoadData(ctypes.byref(module), ctypes.c_char_p(image)), "hipModuleLoadData")
        _check(hip.hipModuleGetFunction(ctypes.byref(function), module, ck.name.encode()), "hipModuleGetFunction")
        _LIBRARIES[ck.ir] = (image, module, function)
    return _LIBRARIES[ck.ir][2]


def _launch(ck, grid, args):
    import torch
    function = _function(ck)
    packed = [torch.tensor([a], dtype=torch.int32, device="cuda") if isinstance(a, int) else a
              for a in args]
    pointers = [ctypes.c_void_p(t.data_ptr()) for t in packed]
    params = (ctypes.c_void_p * len(pointers))(*[ctypes.addressof(p) for p in pointers])
    threads = ck.num_warps * WAVE_SIZE
    gx, gy, gz = (tuple(grid) + (1, 1))[:3]
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    _check(_hip().hipModuleLaunchKernel(function, gx, gy, gz, threads, 1, 1, 0, stream, params, None),
           "hipModuleLaunchKernel")


def jit(fn):
    return JITFunction(fn)

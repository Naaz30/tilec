import ast
import inspect
import os
import textwrap
from dataclasses import dataclass, field

from . import amd, metal
from . import language as tl
from ._core import compile as _compile

BACKENDS = {"metal": metal, "amd": amd}
_backend = None


def set_backend(name):
    global _backend
    if name is not None and name not in BACKENDS:
        raise ValueError(f"unknown backend {name!r}, choose from {sorted(BACKENDS)}")
    _backend = name


def default_backend():
    name = os.environ.get("TILEC_BACKEND") or _backend
    if name:
        if name not in BACKENDS:
            raise ValueError(f"unknown backend {name!r}, choose from {sorted(BACKENDS)}")
        return name
    import torch
    if torch.version.hip is not None and torch.cuda.is_available():
        return "amd"
    return "metal"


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
    code: str = field(repr=False)
    backend: str = "metal"
    num_warps: int = 4

    @property
    def msl(self):
        return self.code


class JITFunction:
    def __init__(self, fn, backend=None):
        if backend is not None and backend not in BACKENDS:
            raise ValueError(f"unknown backend {backend!r}, choose from {sorted(BACKENDS)}")
        self.fn = fn
        self.backend = backend
        self.signature = inspect.signature(fn)
        self.constexpr_names = {n for n, p in self.signature.parameters.items()
                                if p.annotation is tl.constexpr}
        self.cache: dict = {}

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.run(grid, *args, **kwargs)

    def _bind(self, args, kwargs):
        params = dict(self.signature.bind(*args, **kwargs).arguments)
        constexprs = {k: v for k, v in params.items() if k in self.constexpr_names}
        runtime = {k: v for k, v in params.items() if k not in self.constexpr_names}
        return runtime, constexprs

    def compile(self, runtime, constexprs) -> CompiledKernel:
        backend = self.backend or default_backend()
        module = BACKENDS[backend]
        num_warps = constexprs.get("NUM_WARPS", module.NUM_WARPS)
        max_warps = 1024 // getattr(module, "WARP_SIZE", getattr(module, "WAVE_SIZE", 32))
        if not isinstance(num_warps, int) or not 1 <= num_warps <= max_warps:
            raise ValueError(f"NUM_WARPS must be an int from 1 to {max_warps} on {backend}, got {num_warps!r}")
        types = {k: _arg_type(v) for k, v in runtime.items()}
        key = (backend, num_warps, tuple(sorted(types.items())),
               tuple(sorted((k, repr(v)) for k, v in constexprs.items())))
        if key not in self.cache:
            lines, first_line = inspect.getsourcelines(self.fn)
            source = textwrap.dedent("".join(lines))
            fdef = ast.parse(source).body[0]                    
            ir, code = _compile(fdef, types, constexprs, self.fn.__globals__,
                                source, first_line, num_warps, backend)
            self.cache[key] = CompiledKernel(self.fn.__name__, ir, code, backend, num_warps)
        return self.cache[key]

    def inspect(self, *args, **kwargs) -> CompiledKernel:
        return self.compile(*self._bind(args, kwargs))

    def run(self, grid, *args, **kwargs):
        runtime, constexprs = self._bind(args, kwargs)
        ck = self.compile(runtime, constexprs)
        BACKENDS[ck.backend].launch(ck, grid, list(runtime.values()))
        return ck


def jit(fn=None, *, backend=None):
    if fn is None:
        return lambda f: JITFunction(f, backend)
    return JITFunction(fn, backend)

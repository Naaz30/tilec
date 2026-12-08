import os

os.environ.setdefault("TILEC_OPT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                "metal", "mlir", "build", "tilec-opt"))

# each threadgroup is further devided into 4 SIMD groups
# as name suggests each SIMD group runs same instruction on diff data.
# while one SIMD group of a threadgroup is waiting the core
# might schedule a different SIMD group to execute

# 4 SIMD-groups in a theadgroup x 32 threads in an SIMD group = 128 threads per threadgroup
NUM_WARPS = 4                    
WARP_SIZE = 32
_LIBRARIES: dict = {}



# Note: the compiler (or user) chooses the number of WARPS per threadgroup, not a raw
# thread count: threads per threadgroup = NUM_WARPS * 32.
# A warp (Metal: SIMD-group) is the group of threads the GPU runs in lockstep;
# it is 32 threads on all Apple GPUs (and NVIDIA), fixed by the hardware.
# Metal would accept any thread count, but anything other than a multiple of 32
# leaves idle lanes in the last warp, so we always launch whole warps.
# The total number of warps is (number of threadgroups in the grid) * NUM_WARPS.
# https://developer.apple.com/metal/limits


def launch(ck, grid, args):
    import torch
    if ck.code not in _LIBRARIES:
        _LIBRARIES[ck.code] = torch.mps.compile_shader(ck.code)
    kernel = getattr(_LIBRARIES[ck.code], ck.name)
    packed = [torch.tensor([a], dtype=torch.int32, device="mps") if isinstance(a, int) else a
              for a in args]                                   
    threads = ck.num_warps * WARP_SIZE
    gx, gy, gz = (tuple(grid) + (1, 1))[:3]

    # we call the msl kernel function and pass all the args (*packed)
    # we specify the threadgroups layout. if (gx,gy,gz) is the number of
    # threadgroups we want along each axis, then we need to provide
    # the number of threads along each axis across all threadgroups 
    # as an arg to msl kernel so the gpu creates the threadgroup layout we want
    # we also specify how many threads in a threadgroup, 'threads' threads along 
    # x in a threadgroup and 1 each on y and z
    kernel(*packed, threads=[gx * threads, gy, gz], group_size=[threads, 1, 1])

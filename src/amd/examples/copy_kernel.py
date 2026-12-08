import torch

import tilec
import tilec.language as tl


@tilec.jit(backend="amd")
def copy(x, N, BM: tl.constexpr, BN: tl.constexpr, NUM_WARPS: tl.constexpr):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.arange(0, BN)
    v = tl.load(x + rm[:, None] * N + rn[None, :])


x = torch.arange(4 * 64 * 64, dtype=torch.float32).reshape(4 * 64, 64)

copy.inspect(x, 64, BM=64, BN=64, NUM_WARPS=4)

"""One-launch signed transform on independent native head feature vectors."""

import torch

from spikingjelly.logger import logger

try:
    import triton
    import triton.language as tl
except ImportError as error:
    logger.info("CUDA rotation dependency unavailable: {}", error)
    raise ImportError("CUDA Hadamard rotation requires Triton") from error


@triton.jit
def _head_kernel(
    X,
    SIGNS,
    Y,
    N: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    LOG_D: tl.constexpr,
    ROWS: tl.constexpr,
    USE_SIGNS: tl.constexpr = True,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    features = tl.arange(0, D)
    value = tl.load(X + rows[:, None] * D + features[None, :], rows[:, None] < N, 0.0)
    value = value.to(tl.float32)
    if USE_SIGNS:
        sign = tl.load(SIGNS + (rows[:, None] % H) * D + features[None, :])
        value = value * sign
    for stage in tl.static_range(0, LOG_D):
        stride = 1 << stage
        neighbor = tl.gather(
            value, tl.broadcast_to((features ^ stride)[None, :], (ROWS, D)), axis=1
        )
        value = tl.where(
            (features[None, :] & stride) == 0, value + neighbor, neighbor - value
        )
    tl.store(
        Y + rows[:, None] * D + features[None, :], value * (D**-0.5), rows[:, None] < N
    )


def head_hadamard_cuda(value, signs):
    value = value.contiguous()
    output = torch.empty(value.shape, device=value.device, dtype=torch.float32)
    heads, width = signs.shape
    rows = value.numel() // width
    _head_kernel[(triton.cdiv(rows, 4),)](
        value,
        signs.contiguous(),
        output,
        rows,
        heads,
        width,
        width.bit_length() - 1,
        4,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output


@triton.jit
def _hadamard4096_kernel(X, Y):
    offsets = tl.program_id(0) * 4096 + tl.arange(0, 4096)
    value = tl.load(X + offsets).to(tl.float32)
    for stage in tl.static_range(0, 12):
        stride = 1 << stage
        pairs = tl.reshape(value, (4096 // (2 * stride), 2, stride))
        left, right = tl.split(tl.permute(pairs, (0, 2, 1)))
        pairs = tl.join(left + right, left - right)
        value = tl.reshape(tl.permute(pairs, (0, 2, 1)), (4096,))
    tl.store(Y + offsets, value * (1.0 / 64))


def hadamard4096_cuda(value):
    value = value.contiguous()
    output = torch.empty(value.shape, device=value.device, dtype=torch.float32)
    rows = value.numel() // 4096
    _hadamard4096_kernel[(rows,)](
        value,
        output,
        num_warps=8,
        enable_fp_fusion=False,
    )
    return output

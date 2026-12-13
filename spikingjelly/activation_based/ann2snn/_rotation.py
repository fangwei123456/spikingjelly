"""The existing attention fork's normalized input-coordinate H4096."""

import torch


def hadamard4096(value):
    if value.shape[-1] != 4096:
        raise ValueError("Expected4096 projection input coordinates")
    if value.is_cuda:
        from ._rotation_cuda import hadamard4096_cuda

        return hadamard4096_cuda(value)
    shape = value.shape
    result = value.float()
    stride = 1
    while stride < 4096:
        pair = result.reshape(*shape[:-1], 4096 // (2 * stride), 2, stride)
        left, right = pair.unbind(-2)
        result = torch.stack((left + right, left - right), -2).reshape(shape)
        stride *= 2
    return result * (1 / 64)


def head_hadamard(value, signs):
    width = value.shape[-1]
    if width == 0 or width & (width - 1):
        raise ValueError("Expected a power-of-two head feature width")
    if (
        value.ndim < 2
        or signs.shape != value.shape[-2:]
        or signs.device != value.device
        or signs.dtype != torch.float32
    ):
        raise ValueError("Frozen FP32 signs must match the native head/feature axes")
    if value.is_cuda:
        from ._rotation_cuda import head_hadamard_cuda

        return head_hadamard_cuda(value, signs)
    result = value.float() * signs
    stride = 1
    while stride < width:
        pair = result.reshape(*value.shape[:-1], width // (2 * stride), 2, stride)
        left, right = pair.unbind(-2)
        result = torch.stack((left + right, left - right), -2).reshape(value.shape)
        stride *= 2
    return result * (width**-0.5)

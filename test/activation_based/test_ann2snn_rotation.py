import pytest
import torch
from spikingjelly.activation_based.ann2snn._rotation import hadamard4096


def torch_reference(value):
    shape = value.shape
    result = value.float()
    stride = 1
    while stride < 4096:
        left, right = result.reshape(
            *shape[:-1], 4096 // (2 * stride), 2, stride
        ).unbind(-2)
        result = torch.stack((left + right, left - right), -2).reshape(shape)
        stride *= 2
    return result / 64


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("shape", [(2, 3, 4096), (1, 128, 3, 4096)])
def test_rotation_keeps_the_frozen_butterfly_arithmetic(dtype, device, shape):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(41)
    value = torch.randn(*shape, device=device, dtype=dtype).transpose(0, 1)
    expected = torch_reference(value)
    torch.testing.assert_close(hadamard4096(value), expected, rtol=0, atol=0)

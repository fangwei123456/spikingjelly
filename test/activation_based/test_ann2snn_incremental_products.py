import pytest
import torch

from spikingjelly.activation_based.ann2snn.operators import matmul_delta, mul_delta


@pytest.fixture(autouse=True)
def cuda_full_precision():
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = previous


def device_or_skip(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return device


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_matmul_delta_tracks_bounded_events_without_mutating_inputs(device):
    device = device_or_skip(device)
    torch.manual_seed(20261109)
    a = torch.zeros(2, 3, 5, 4, device=device)
    b = torch.zeros(1, 3, 4, 6, device=device)
    a_scale = torch.tensor([0.125, 0.25, 0.0625, 0.125], device=device)
    b_scale = torch.tensor([0.25, 0.125, 0.25, 0.0625], device=device)[:, None]
    a_count = torch.zeros_like(a)
    b_count = torch.zeros_like(b)
    accumulated = torch.zeros(2, 3, 5, 6, device=device)
    for _ in range(32):
        next_a = (a_count + torch.randint(-1, 2, a.shape, device=device)).clamp(-16, 15)
        next_b = (b_count + torch.randint(-1, 2, b.shape, device=device)).clamp(-16, 15)
        delta_a, delta_b = (next_a - a_count) * a_scale, (next_b - b_count) * b_scale
        a_count, b_count = next_a, next_b
        a, b = a_count * a_scale, b_count * b_scale
        inputs = (a.clone(), b.clone(), delta_a.clone(), delta_b.clone())
        accumulated = accumulated + matmul_delta(a, b, delta_a, delta_b)
        torch.testing.assert_close(accumulated, a @ b, rtol=0, atol=0)
        for actual, expected in zip((a, b, delta_a, delta_b), inputs, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_matmul_delta_noncontiguous_heads_and_simultaneous_cross_term(device):
    device = device_or_skip(device)
    torch.manual_seed(20261109)
    a = torch.randn(2, 3, 4, 5, device=device).transpose(-1, -2)
    b = torch.randn(1, 3, 6, 4, device=device).transpose(-1, -2)
    delta_a = torch.randn(2, 3, 4, 5, device=device).transpose(-1, -2) * 0.125
    delta_b = torch.randn(1, 3, 6, 4, device=device).transpose(-1, -2) * 0.125
    assert not a.is_contiguous() and not b.is_contiguous()
    expected = a @ b - (a - delta_a) @ (b - delta_b)
    torch.testing.assert_close(
        matmul_delta(a, b, delta_a, delta_b), expected, rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        matmul_delta(delta_a, delta_b, delta_a, delta_b),
        delta_a @ delta_b,
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mul_delta_broadcast_gate_events_reconstruct_the_product(device):
    device = device_or_skip(device)
    torch.manual_seed(20261109)
    a_count = torch.zeros(1, 2, 3, 4, device=device)
    b_count = torch.zeros(1, 2, 1, 1, device=device)
    accumulated = torch.zeros_like(a_count)
    for _ in range(32):
        next_a = (a_count + torch.randint(-1, 2, a_count.shape, device=device)).clamp(
            -16, 15
        )
        next_b = (b_count + torch.randint(-1, 2, b_count.shape, device=device)).clamp(
            0, 31
        )
        delta_a, delta_b = (next_a - a_count) * 0.125, (next_b - b_count) * 0.03125
        a_count, b_count = next_a, next_b
        a, b = a_count * 0.125, b_count * 0.03125
        accumulated = accumulated + mul_delta(a, b, delta_a, delta_b)
        torch.testing.assert_close(accumulated, a * b, rtol=0, atol=0)


@pytest.mark.parametrize("operation", [matmul_delta, mul_delta])
def test_incremental_product_requires_current_and_delta_shapes_to_match(operation):
    a = torch.zeros(2, 3)
    b = torch.zeros(3, 4)
    with pytest.raises(ValueError, match="same shape"):
        operation(a, b, torch.zeros(1, 3), b)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float64, torch.int8])
@pytest.mark.parametrize("operation", [matmul_delta, mul_delta])
def test_incremental_product_requires_decoded_fp32_inputs(operation, dtype):
    a = torch.zeros(2, 3, dtype=dtype)
    b = torch.zeros(3, 4, dtype=dtype)
    with pytest.raises(ValueError, match="FP32"):
        operation(a, b, a, b)


@pytest.mark.parametrize("operation", [matmul_delta, mul_delta])
def test_incremental_product_rejects_mixed_devices(operation):
    a = torch.zeros(2, 3)
    b = torch.zeros(3, 4, device="meta")
    with pytest.raises(ValueError, match="same device"):
        operation(a, b, a, b)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("operation", [matmul_delta, mul_delta])
def test_incremental_products_preserve_fp32_inside_outer_autocast(operation, device):
    device = device_or_skip(device)
    torch.manual_seed(20261109)
    a, b = torch.randn(2, 3, 3, device=device), torch.randn(2, 3, 3, device=device)
    da, db = torch.randn_like(a) * 0.125, torch.randn_like(b) * 0.125
    expected = operation(a, b, da, db)
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        actual = operation(a, b, da, db)
        assert torch.is_autocast_enabled(device)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("operation", [matmul_delta, mul_delta])
def test_incremental_products_keep_meta_shape_support_without_an_amp_backend(operation):
    a = torch.empty(2, 3, 3, device="meta")
    result = operation(a, a, a, a)
    assert (
        result.device.type == "meta"
        and result.shape == a.shape
        and result.dtype == torch.float32
    )

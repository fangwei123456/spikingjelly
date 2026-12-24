import importlib

import pytest
import torch

import spikingjelly.configure as configure
from spikingjelly.activation_based import neuron, surrogate
from spikingjelly.activation_based.functional import neuron as functional_neuron
from spikingjelly._ops import triton_runtime as triton_utils
from spikingjelly._ops.fp8_capability import supports_triton_fp8_neuron_backward
from spikingjelly._ops.fp8_capability import supports_triton_fp8_neuron_forward
from spikingjelly._ops.fp8_capability import triton_fp8_neuron_capability_report
from spikingjelly._ops.if_ import triton_precision as if_triton_kernel
from spikingjelly._ops.lif import triton_precision as lif_triton_kernel
from spikingjelly._ops.plif import triton_precision as plif_triton_kernel
from spikingjelly._ops import triton_layout as neuron_triton_utils


def _assert_close(a: torch.Tensor, b: torch.Tensor, dtype: torch.dtype):
    if dtype == torch.float16:
        atol, rtol = 1e-2, 1e-2
    else:
        atol, rtol = 1e-6, 1e-6
    torch.testing.assert_close(a, b, atol=atol, rtol=rtol)


def _assert_no_host_scalar_read(operation_names):
    assert "aten::item" not in operation_names
    assert "aten::_local_scalar_dense" not in operation_names


def _make_training_node(kind: str):
    common_kwargs = {
        "v_threshold": 1.0,
        "v_reset": 0.0,
        "step_mode": "m",
    }
    if kind == "if":
        return neuron.IFNode(**common_kwargs).to("cuda")
    if kind == "lif":
        return neuron.LIFNode(tau=2.0, **common_kwargs).to("cuda")
    if kind == "plif":
        return neuron.ParametricLIFNode(init_tau=2.0, **common_kwargs).to("cuda")
    raise ValueError(f"Unsupported neuron kind: {kind}.")


def _relative_l2(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    numerator = torch.linalg.vector_norm(candidate.float() - reference.float())
    denominator = torch.linalg.vector_norm(reference.float()).clamp_min(1e-12)
    return float((numerator / denominator).item())


def _assert_gradient_metrics(candidate: torch.Tensor, reference: torch.Tensor) -> None:
    candidate = candidate.float().reshape(-1)
    reference = reference.float().reshape(-1)
    reference_norm = float(torch.linalg.vector_norm(reference).item())
    if reference_norm < 1e-8:
        assert float(torch.linalg.vector_norm(candidate).item()) < 1e-5
        return
    # FP8 acceptance bounds cover both e4m3fn and e5m2 and were calibrated by
    # the dual-environment RTX 5090 validation documented in CHANGELOG.md.
    cosine = float(torch.nn.functional.cosine_similarity(candidate, reference, dim=0))
    assert cosine >= 0.95
    assert _relative_l2(candidate, reference) <= 0.30


def _call_mixed_precision_forward(
    kind,
    x,
    v,
    *,
    decay_input=True,
    v_reset=0.0,
    storage_dtype=torch.float32,
    compute_dtype="fp32",
    backward_compute_dtype="fp32",
    spike_dtype=torch.float32,
    save_intermediates=True,
    detach_reset=False,
    r_tau=None,
):
    if kind == "if":
        return if_triton_kernel._multistep_if_mp(
            x,
            v,
            v_threshold=1.0,
            v_reset=v_reset,
            storage_dtype=storage_dtype,
            compute_dtype=compute_dtype,
            backward_compute_dtype=backward_compute_dtype,
            spike_dtype=spike_dtype,
            save_intermediates=save_intermediates,
            detach_reset=detach_reset,
        )
    if kind == "lif":
        return lif_triton_kernel._multistep_lif_mp(
            x,
            v,
            decay_input=decay_input,
            tau=2.0,
            v_threshold=1.0,
            v_reset=v_reset,
            storage_dtype=storage_dtype,
            compute_dtype=compute_dtype,
            backward_compute_dtype=backward_compute_dtype,
            spike_dtype=spike_dtype,
            save_intermediates=save_intermediates,
            detach_reset=detach_reset,
        )
    if kind == "plif":
        if r_tau is None:
            r_tau = torch.tensor(0.5, device=x.device, dtype=torch.float32)
        return plif_triton_kernel._multistep_plif_mp(
            x,
            v,
            r_tau,
            decay_input=decay_input,
            v_threshold=1.0,
            v_reset=v_reset,
            storage_dtype=storage_dtype,
            compute_dtype=compute_dtype,
            backward_compute_dtype=backward_compute_dtype,
            spike_dtype=spike_dtype,
            save_intermediates=save_intermediates,
            detach_reset=detach_reset,
        )
    raise ValueError(f"Unsupported mixed-precision neuron kind: {kind}.")


def _call_mixed_precision_forward_with_plan(
    kind,
    x,
    v,
    plan,
    *,
    decay_input=True,
    v_reset=0.0,
    detach_reset=False,
    r_tau=None,
):
    if kind == "if":
        return if_triton_kernel._multistep_if_mp_with_plan(
            x,
            v,
            plan,
            v_threshold=1.0,
            v_reset=v_reset,
            detach_reset=detach_reset,
        )
    if kind == "lif":
        return lif_triton_kernel._multistep_lif_mp_with_plan(
            x,
            v,
            plan,
            decay_input=decay_input,
            tau=2.0,
            v_threshold=1.0,
            v_reset=v_reset,
            detach_reset=detach_reset,
        )
    if kind == "plif":
        if r_tau is None:
            r_tau = torch.tensor(0.5, device=x.device, dtype=torch.float32)
        return plif_triton_kernel._multistep_plif_mp_with_plan(
            x,
            v,
            r_tau,
            plan,
            decay_input=decay_input,
            v_threshold=1.0,
            v_reset=v_reset,
            detach_reset=detach_reset,
        )
    raise ValueError(f"Unsupported mixed-precision neuron kind: {kind}.")


def _fp8_storage_dtype_or_skip(
    dtype_name: str,
    *,
    compute_dtype: str = "fp32",
    require_backward: bool = False,
) -> torch.dtype:
    storage_dtype = getattr(torch, dtype_name, None)
    if storage_dtype is None:
        pytest.skip(f"This PyTorch build does not expose torch.{dtype_name}.")
    device = torch.device("cuda")
    if not supports_triton_fp8_neuron_forward(
        storage_dtype, device, compute_dtype=compute_dtype
    ):
        pytest.skip(
            f"Triton forward does not support {dtype_name} with "
            f"compute_dtype={compute_dtype!r} on this CUDA device."
        )
    if require_backward and not supports_triton_fp8_neuron_backward(
        storage_dtype, device, compute_dtype=compute_dtype
    ):
        pytest.skip(
            f"Triton backward does not support {dtype_name} with "
            f"compute_dtype={compute_dtype!r} on this CUDA device."
        )
    return storage_dtype


def _quantize_for_storage(x: torch.Tensor, storage_dtype: torch.dtype) -> torch.Tensor:
    return x.to(storage_dtype).to(torch.float32)


def _mixed_precision_reference(
    kind: str,
    x_seq: torch.Tensor,
    v_init: torch.Tensor,
    *,
    storage_dtype: torch.dtype,
    decay_input: bool = True,
    v_reset: float | None = 0.0,
    r_tau: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_seq = _quantize_for_storage(x_seq, storage_dtype)
    v = _quantize_for_storage(v_init, storage_dtype)
    s_seq = torch.empty_like(x_seq, dtype=torch.float32)
    v_seq = torch.empty_like(x_seq, dtype=torch.float32)
    h_seq = torch.empty_like(x_seq, dtype=torch.float32)
    reset_value = 0.0 if v_reset is None else v_reset
    for t in range(x_seq.shape[0]):
        x = x_seq[t]
        if kind == "if":
            h = v + x
        elif kind in ("lif", "plif"):
            if decay_input:
                h = v + r_tau * (reset_value - v + x)
            else:
                h = v + r_tau * (reset_value - v) + x
        else:
            raise ValueError(f"Unsupported mixed-precision neuron kind: {kind}.")
        s = (h >= 1.0).to(torch.float32)
        if v_reset is None:
            v = h - s
        else:
            v = s * reset_value + (1.0 - s) * h
        s_seq[t] = s
        v_seq[t] = _quantize_for_storage(v, storage_dtype)
        h_seq[t] = _quantize_for_storage(h, storage_dtype)
    return s_seq, v_seq, h_seq


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("kind", ["if", "lif", "plif"])
@pytest.mark.parametrize(
    ("dtype", "storage_dtype", "compute_dtype"),
    [
        (torch.float16, torch.float32, "fp32"),
        (torch.bfloat16, torch.float32, "fp32"),
        (torch.bfloat16, torch.bfloat16, "bf16"),
    ],
)
def test_explicit_precision_preserves_spike_dtype_and_optional_trace(
    kind, dtype, storage_dtype, compute_dtype
):
    torch.manual_seed(7)
    x = torch.randn(4, 2, 3, device="cuda", dtype=dtype)
    v = torch.randn(2, 3, device="cuda", dtype=storage_dtype)

    def run(store_v_seq):
        weight = torch.tensor(0.0, device="cuda", requires_grad=True)
        x_leaf = x.detach().clone().requires_grad_()
        v_leaf = v.detach().clone().requires_grad_()
        kwargs = dict(
            v_threshold=1.0,
            v_reset=0.0,
            neuron_storage=storage_dtype,
            neuron_fwd=compute_dtype,
            neuron_bwd=compute_dtype,
            store_v_seq=store_v_seq,
        )
        if kind == "if":
            spike, final_voltage, trace = functional_neuron.if_multi_step(
                x_leaf, v_leaf, **kwargs
            )
        elif kind == "lif":
            spike, final_voltage, trace = functional_neuron.lif_multi_step(
                x_leaf, v_leaf, tau=2.0, **kwargs
            )
        else:
            spike, final_voltage, trace = functional_neuron.plif_multi_step(
                x_leaf, v_leaf, weight, **kwargs
            )
        assert spike.dtype == x.dtype
        assert final_voltage.dtype == v.dtype
        voltage = trace if store_v_seq else final_voltage
        (spike.sum() + final_voltage.sum()).backward()
        parameter_grad = weight.grad if kind == "plif" else None
        return spike, final_voltage, x_leaf.grad, v_leaf.grad, parameter_grad, voltage

    full = run(True)
    final_only = run(False)

    assert final_only[-1].shape == v.shape
    for expected, actual in zip(full[:-1], final_only[:-1], strict=True):
        torch.testing.assert_close(actual, expected)


def _run_explicit_precision(kind, x, v, w, **kwargs):
    if kind == "if":
        return functional_neuron.if_multi_step(x, v, **kwargs)
    if kind == "lif":
        return functional_neuron.lif_multi_step(x, v, tau=2.0, **kwargs)
    return functional_neuron.plif_multi_step(x, v, w, **kwargs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("kind", ["if", "plif"])
@pytest.mark.parametrize(("dynamic", "v_reset"), [(False, 0.0), (True, None)])
@pytest.mark.parametrize("training", [False, True])
def test_explicit_precision_final_voltage_matches_trace(
    kind, dynamic, v_reset, training, monkeypatch
):
    monkeypatch.setattr(
        configure, "triton_neuron_kernel_static_range_max_T", 4 if dynamic else 64
    )
    torch.manual_seed(864)
    x = (3 * torch.rand(3, 8, 5, device="cuda")).transpose(0, 1)
    x.requires_grad_(training)
    v = torch.rand(3, 5, device="cuda", requires_grad=training)
    w = torch.tensor(0.3, device="cuda", requires_grad=training)
    inputs = (x, v, w) if kind == "plif" else (x, v)

    def run(store_v_seq):
        spikes, final, trace = _run_explicit_precision(
            kind,
            x,
            v,
            w,
            v_reset=v_reset,
            neuron_storage="fp32",
            store_v_seq=store_v_seq,
        )
        grads = ()
        if training:
            weight = torch.arange(1.0, 6.0, device="cuda")
            grads = torch.autograd.grad((final * weight).sum() + spikes.sum(), inputs)
        return (spikes, final, *grads), trace

    full, trace = run(True)
    final_only, no_trace = run(False)
    assert no_trace is None
    assert full[0].any()
    torch.testing.assert_close(final_only[1], trace[-1], rtol=0, atol=0)
    for actual, expected in zip(final_only, full, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    ("kind", "training"),
    [("if", False), ("lif", False), ("plif", False), ("if", True), ("lif", True)],
)
def test_explicit_precision_skips_voltage_buffer_without_trace(kind, training):
    # PLIF training keeps the sequence: its backward reads the previous voltages.
    x = torch.rand(32, 1 << 16, device="cuda", requires_grad=training)
    v = torch.zeros(1 << 16, device="cuda")
    w = torch.tensor(0.0, device="cuda")

    def peak(store_v_seq):
        for _ in range(2):  # The first call may autotune and allocate more.
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            output = _run_explicit_precision(
                kind, x, v, w, neuron_storage="fp32", store_v_seq=store_v_seq
            )
            torch.cuda.synchronize()
            used = torch.cuda.max_memory_allocated() - base
            del output
        return used

    buffer_bytes = x.numel() * x.element_size()
    assert peak(True) - peak(False) >= buffer_bytes * 0.9


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    "module", [if_triton_kernel, lif_triton_kernel, plif_triton_kernel]
)
def test_precision_autotune_keys_include_layout(module):
    kernels = [
        value
        for name, value in vars(module).items()
        if name.endswith(("_kernel_static", "_kernel_dynamic"))
    ]
    assert len(kernels) == 4
    for kernel in kernels:
        assert {"SIZES", "STRIDES"} <= set(kernel.keys)


def test_triton_fp8_capability_report_cpu_is_unavailable():
    report = triton_fp8_neuron_capability_report(torch.device("cpu"))
    assert report["device_type"] == "cpu"
    assert {"fp32", "fp16", "bf16", "fp8"} <= set(report["compute_dtypes"])
    for dtype_report in report["dtypes"].values():
        assert dtype_report["forward"]["available"] is False
        assert dtype_report["forward"]["reason"]
        assert dtype_report["backward"]["available"] is False
        assert dtype_report["backward"]["reason"]
    for compute_report in report["compute_dtypes"].values():
        for dtype_report in compute_report.values():
            assert dtype_report["forward"]["available"] is False
            assert dtype_report["forward"]["reason"]
            assert dtype_report["backward"]["available"] is False
            assert dtype_report["backward"]["reason"]


def test_triton_fp8_capability_compatibility_field_is_independent():
    report = triton_fp8_neuron_capability_report(torch.device("cpu"))
    dtype_name = next(iter(report["dtypes"]))
    compute_entry = report["compute_dtypes"]["fp32"][dtype_name]["forward"]
    original_reason = compute_entry["reason"]

    report["dtypes"][dtype_name]["forward"]["reason"] = "mutated"

    assert compute_entry["reason"] == original_reason


def test_triton_fp8_capability_rejects_invalid_dtype():
    with pytest.raises(ValueError, match="Unsupported Triton FP8 dtype"):
        supports_triton_fp8_neuron_forward(torch.float32, torch.device("cpu"))
    with pytest.raises(ValueError, match="Unsupported Triton FP8 dtype"):
        supports_triton_fp8_neuron_backward(torch.float32, torch.device("cpu"))


def test_normalize_triton_compute_dtype_accepts_native_fp8_dtype():
    if hasattr(torch, "float8_e4m3fn"):
        assert (
            triton_utils.normalize_triton_compute_dtype_name(torch.float8_e4m3fn)
            == "fp8"
        )
    if hasattr(torch, "float8_e5m2"):
        assert (
            triton_utils.normalize_triton_compute_dtype_name(torch.float8_e5m2) == "fp8"
        )


def test_normalize_neuron_storage_dtype_rejects_ambiguous_fp8_alias():
    with pytest.raises(ValueError, match="ambiguous"):
        triton_utils.normalize_triton_storage_dtype("fp8")


def test_resolve_triton_compute_dtype_reports_unavailable_type_dict(monkeypatch):
    monkeypatch.setattr(triton_utils, "type_dict", {})
    with pytest.raises(ValueError, match="fp32 compute dtype is unavailable"):
        triton_utils.resolve_triton_compute_dtype("fp32")
    with pytest.raises(ValueError, match="fp16 compute dtype is unavailable"):
        triton_utils.resolve_triton_compute_dtype("fp16")


def test_triton_neuron_dtype_id_roundtrip():
    dtypes = [torch.float32, torch.float16]
    if hasattr(torch, "bfloat16"):
        dtypes.append(torch.bfloat16)
    if hasattr(torch, "float8_e4m3fn"):
        dtypes.append(torch.float8_e4m3fn)
    if hasattr(torch, "float8_e5m2"):
        dtypes.append(torch.float8_e5m2)
    for dtype in dtypes:
        dtype_id = triton_utils.torch_dtype_to_triton_neuron_dtype_id(dtype)
        assert triton_utils.triton_neuron_dtype_id_to_torch_dtype(dtype_id) == dtype

    with pytest.raises(ValueError, match="dtype id"):
        triton_utils.triton_neuron_dtype_id_to_torch_dtype(999)


def test_fp8_backward_capability_uses_backward_probe(monkeypatch):
    storage_dtype = getattr(torch, "float8_e4m3fn", None)
    if storage_dtype is None:
        pytest.skip("This PyTorch build does not expose torch.float8_e4m3fn.")

    from spikingjelly._ops import fp8_capability as fp8_capability

    calls = {"forward": 0, "backward": 0}

    def _unexpected_forward(*args, **kwargs):
        del args, kwargs
        calls["forward"] += 1
        return {"available": True, "reason": None}

    def _backward_probe(*args, **kwargs):
        del args, kwargs
        calls["backward"] += 1
        return {"available": False, "reason": "backward probe failed"}

    monkeypatch.setattr(
        fp8_capability, "triton_fp8_neuron_capability", _unexpected_forward
    )
    monkeypatch.setattr(
        fp8_capability, "triton_fp8_neuron_backward_capability", _backward_probe
    )

    with pytest.raises(RuntimeError, match="backward probe failed"):
        neuron_triton_utils._check_fp8_capability(
            storage_dtype,
            torch.device("cuda", 0),
            "fp32",
            "LIF",
            "backward",
        )
    assert calls == {"forward": 0, "backward": 1}


def test__prepare_triton_neuron_execution_plan_rejects_cpu_device():
    with pytest.raises(RuntimeError, match="CUDA device"):
        neuron_triton_utils._prepare_triton_neuron_execution_plan(
            neuron_type="lif",
            device="cpu",
            storage_dtype=torch.float32,
            forward_compute_dtype="fp32",
        )


def test__prepare_triton_neuron_execution_plan_rejects_invalid_options():
    with pytest.raises(ValueError, match="neuron_type"):
        neuron_triton_utils._prepare_triton_neuron_execution_plan(
            neuron_type="bad",
            device="cpu",
            storage_dtype=torch.float32,
        )
    with pytest.raises(ValueError, match="storage dtype"):
        neuron_triton_utils._prepare_triton_neuron_execution_plan(
            neuron_type="lif",
            device="cpu",
            storage_dtype=torch.int32,
        )
    with pytest.raises(ValueError, match="compute_dtype"):
        neuron_triton_utils._prepare_triton_neuron_execution_plan(
            neuron_type="lif",
            device="cpu",
            storage_dtype=torch.float32,
            forward_compute_dtype="bad",
        )
    with pytest.raises(ValueError, match="requires an FP8 storage_dtype"):
        neuron_triton_utils._prepare_triton_neuron_execution_plan(
            neuron_type="lif",
            device="cpu",
            storage_dtype=torch.float32,
            forward_compute_dtype="fp8",
        )
    with pytest.raises(ValueError, match="backward_compute_dtype"):
        neuron_triton_utils._prepare_triton_neuron_execution_plan(
            neuron_type="lif",
            device="cpu",
            storage_dtype=torch.float32,
            backward_compute_dtype="bad",
        )
    with pytest.raises(ValueError, match="backward_compute_dtype='fp8'"):
        neuron_triton_utils._prepare_triton_neuron_execution_plan(
            neuron_type="lif",
            device="cpu",
            storage_dtype=torch.float32,
            backward_compute_dtype="fp8",
        )


def test_mixed_precision_forward_rejects_invalid_options():
    kind = "lif"
    x = torch.randn(4, 2)
    v = torch.zeros(2)
    with pytest.raises(ValueError, match="storage dtype"):
        _call_mixed_precision_forward(
            kind,
            x,
            v,
            storage_dtype=torch.int32,
        )
    with pytest.raises(ValueError, match="compute_dtype"):
        _call_mixed_precision_forward(
            kind,
            x,
            v,
            storage_dtype=torch.float32,
            compute_dtype="bad",
        )


def test_mixed_precision_forward_fp8_cpu_fails_with_capability_reason():
    kind = "lif"
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("This PyTorch build does not expose torch.float8_e4m3fn.")
    x = torch.randn(4, 2)
    v = torch.zeros(2)
    with pytest.raises(RuntimeError, match="unavailable"):
        _call_mixed_precision_forward(
            kind,
            x,
            v,
            storage_dtype=torch.float8_e4m3fn,
        )


def test_automatic_path_supports_non_spiking_surrogate():
    x = torch.randn(5, 2, 4)
    for node in (
        neuron.IFNode(
            step_mode="m", surrogate_function=surrogate.Sigmoid(spiking=False)
        ),
        neuron.LIFNode(
            tau=2.0,
            step_mode="m",
            surrogate_function=surrogate.Sigmoid(spiking=False),
        ),
    ):
        output = node(x)
        assert torch.isfinite(output).all()
        assert ((output != 0) & (output != 1)).any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kind", ["if", "lif", "plif"])
def test_automatic_backward_accepts_noncontiguous_upstream_gradient(kind):
    torch.manual_seed(20260713)
    torch_node = _make_training_node(kind)
    automatic_node = _make_training_node(kind)
    x = torch.randn(8, 3, 4, device="cuda", dtype=torch.float32)
    x_torch = x.clone().requires_grad_()
    x_automatic = x.clone().requires_grad_()

    out_torch = torch_node(x_torch)
    out_automatic = automatic_node(x_automatic)
    _assert_close(out_torch, out_automatic, torch.float32)

    upstream = torch.randn(3, 8, 4, device="cuda", dtype=torch.float32)
    assert not upstream.permute(1, 0, 2).is_contiguous()
    received_grad_layouts = []
    out_automatic.register_hook(
        lambda grad: received_grad_layouts.append(grad.is_contiguous())
    )

    out_torch.permute(1, 0, 2).backward(upstream)
    out_automatic.permute(1, 0, 2).backward(upstream)

    assert received_grad_layouts == [False]
    _assert_close(x_torch.grad, x_automatic.grad, torch.float32)
    if kind == "plif":
        _assert_close(torch_node.w.grad, automatic_node.w.grad, torch.float32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kind", ["if", "lif", "plif"])
def test_mixed_precision_backward_accepts_noncontiguous_upstream_gradient(kind):
    torch.manual_seed(20260713)
    torch_node = _make_training_node(kind)
    x = torch.randn(8, 3, 4, device="cuda", dtype=torch.float32)
    x_torch = x.clone().requires_grad_()
    x_mixed = x.clone().requires_grad_()
    v_torch = torch.zeros_like(x[0], requires_grad=True)
    v_mixed = torch.zeros_like(x[0], requires_grad=True)
    torch_node.v = v_torch
    r_tau = torch.tensor(0.5, device="cuda", dtype=torch.float32)
    if kind == "plif":
        r_tau.requires_grad_()

    out_torch = torch_node(x_torch)
    out_mixed, _, _ = _call_mixed_precision_forward(
        kind,
        x_mixed,
        v_mixed,
        backward_compute_dtype="fp16",
        r_tau=r_tau,
    )
    _assert_close(out_torch, out_mixed, torch.float16)

    upstream = torch.randn(3, 8, 4, device="cuda", dtype=torch.float32)
    assert not upstream.permute(1, 0, 2).is_contiguous()
    received_grad_layouts = []
    out_mixed.register_hook(
        lambda grad: received_grad_layouts.append(grad.is_contiguous())
    )

    out_torch.permute(1, 0, 2).backward(upstream)
    out_mixed.permute(1, 0, 2).backward(upstream)

    assert received_grad_layouts == [False]
    _assert_close(x_torch.grad, x_mixed.grad, torch.float16)
    _assert_close(v_torch.grad, v_mixed.grad, torch.float16)
    if kind == "plif":
        expected_w_grad = r_tau.grad * r_tau.detach() * (1.0 - r_tau.detach())
        _assert_close(torch_node.w.grad, expected_w_grad, torch.float16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("kind", "kernel_module", "T", "decay_input", "v_reset"),
    [
        ("if", if_triton_kernel, 16, True, 0.0),
        ("lif", lif_triton_kernel, 32, False, None),
        ("plif", plif_triton_kernel, 16, False, None),
    ],
)
def test_mixed_precision_float32_matches_torch_eval(
    kind, kernel_module, T, decay_input, v_reset
):
    pytest.importorskip("triton")
    original_threshold = configure.triton_neuron_kernel_static_range_max_T
    try:
        configure.triton_neuron_kernel_static_range_max_T = 16
        x = torch.randn(T, 4, 8, device="cuda", dtype=torch.float32)
        v_init = torch.zeros_like(x[0])
        if kind == "if":
            node = (
                neuron.IFNode(
                    v_threshold=1.0,
                    v_reset=v_reset,
                    step_mode="m",
                    store_v_seq=True,
                )
                .to("cuda")
                .eval()
            )
            r_tau = None
        elif kind == "lif":
            node = (
                neuron.LIFNode(
                    tau=2.0,
                    decay_input=decay_input,
                    v_threshold=1.0,
                    v_reset=v_reset,
                    step_mode="m",
                    store_v_seq=True,
                )
                .to("cuda")
                .eval()
            )
            r_tau = None
        elif kind == "plif":
            node = (
                neuron.ParametricLIFNode(
                    init_tau=2.0,
                    decay_input=decay_input,
                    v_threshold=1.0,
                    v_reset=v_reset,
                    step_mode="m",
                    store_v_seq=True,
                )
                .to("cuda")
                .eval()
            )
            r_tau = node.w.sigmoid().to(x)
        else:
            raise ValueError(kind)

        plan = neuron_triton_utils._prepare_triton_neuron_execution_plan(
            neuron_type=kind,
            device=x.device,
            storage_dtype=torch.float32,
            forward_compute_dtype="fp32",
            spike_dtype=torch.float32,
            save_intermediates=True,
        )
        with torch.no_grad():
            expected = node(x)
            spike, v_seq, h_seq = _call_mixed_precision_forward(
                kind,
                x,
                v_init,
                decay_input=decay_input,
                v_reset=v_reset,
                storage_dtype=torch.float32,
                compute_dtype="fp32",
                spike_dtype=torch.float32,
                save_intermediates=True,
                r_tau=r_tau,
            )
            plan_spike, plan_v_seq, plan_h_seq = (
                _call_mixed_precision_forward_with_plan(
                    kind,
                    x,
                    v_init,
                    plan,
                    decay_input=decay_input,
                    v_reset=v_reset,
                    r_tau=r_tau,
                )
            )
        _assert_close(expected, spike, torch.float32)
        _assert_close(node.v_seq, v_seq, torch.float32)
        assert h_seq is not None and h_seq.dtype == torch.float32
        _assert_close(spike, plan_spike, torch.float32)
        _assert_close(v_seq, plan_v_seq, torch.float32)
        assert plan_h_seq is not None and plan_h_seq.dtype == torch.float32
        _assert_close(h_seq, plan_h_seq, torch.float32)
        expected_kernel = getattr(
            kernel_module,
            f"_multistep_{kind}_forward_kernel_{'static' if T <= 16 else 'dynamic'}",
        )
        assert kernel_module._select_forward_kernel(T) is expected_kernel
    finally:
        configure.triton_neuron_kernel_static_range_max_T = original_threshold


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kind", ["if", "plif"])
def test_mixed_precision_forward_with_plan_skips_repeated_preflight(kind, monkeypatch):
    x = torch.randn(8, 4, device="cuda", dtype=torch.float32)
    v_init = torch.zeros_like(x[0])
    r_tau = torch.tensor(0.5, device=x.device, dtype=torch.float32)
    plan = neuron_triton_utils._prepare_triton_neuron_execution_plan(
        neuron_type=kind,
        device=x.device,
        storage_dtype=torch.float32,
        forward_compute_dtype="fp32",
        spike_dtype=torch.float32,
        save_intermediates=True,
    )

    def _unexpected_preflight(*args, **kwargs):
        del args, kwargs
        raise AssertionError("with-plan forward must not repeat preflight")

    monkeypatch.setattr(
        neuron_triton_utils,
        "normalize_triton_storage_dtype",
        _unexpected_preflight,
    )
    monkeypatch.setattr(
        neuron_triton_utils,
        "normalize_triton_compute_dtype_name",
        _unexpected_preflight,
    )
    monkeypatch.setattr(
        neuron_triton_utils,
        "resolve_triton_compute_dtype",
        _unexpected_preflight,
    )
    monkeypatch.setattr(
        neuron_triton_utils,
        "_check_fp8_capability",
        _unexpected_preflight,
    )

    with torch.no_grad():
        for _ in range(3):
            spike, v_seq, h_seq = _call_mixed_precision_forward_with_plan(
                kind,
                x,
                v_init,
                plan,
                decay_input=True,
                v_reset=0.0,
                r_tau=r_tau,
            )
            assert spike.shape == x.shape
            assert v_seq.shape == x.shape
            assert h_seq is not None and h_seq.shape == x.shape


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("use_plan", [False, True])
def test_mixed_precision_rejects_v_init_shape_mismatch(use_plan):
    kind = "lif"
    x = torch.randn(8, 2, 4, device="cuda", dtype=torch.float32)
    v_init = torch.zeros(4, device="cuda", dtype=torch.float32)
    r_tau = torch.tensor(0.5, device=x.device, dtype=torch.float32)
    plan = None
    if use_plan:
        plan = neuron_triton_utils._prepare_triton_neuron_execution_plan(
            neuron_type=kind,
            device=x.device,
            storage_dtype=torch.float32,
            forward_compute_dtype="fp32",
            spike_dtype=torch.float32,
            save_intermediates=True,
        )

    with torch.no_grad(), pytest.raises(RuntimeError, match="v_init shape"):
        if use_plan:
            _call_mixed_precision_forward_with_plan(
                kind,
                x,
                v_init,
                plan,
                decay_input=True,
                v_reset=0.0,
                r_tau=r_tau,
            )
        else:
            _call_mixed_precision_forward(
                kind,
                x,
                v_init,
                decay_input=True,
                v_reset=0.0,
                storage_dtype=torch.float32,
                compute_dtype="fp32",
                spike_dtype=torch.float32,
                save_intermediates=True,
                r_tau=r_tau,
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kind", ["if", "plif"])
def test_mixed_precision_backward_with_plan_skips_repeated_preflight(kind, monkeypatch):
    x = torch.randn(8, 4, device="cuda", dtype=torch.float32)
    v_init = torch.zeros_like(x[0])
    r_tau = torch.tensor(0.5, device=x.device, dtype=torch.float32)
    plan = neuron_triton_utils._prepare_triton_neuron_execution_plan(
        neuron_type=kind,
        device=x.device,
        storage_dtype=torch.float32,
        forward_compute_dtype="fp32",
        backward_compute_dtype="fp32",
        spike_dtype=torch.float32,
        save_intermediates=True,
    )

    def _unexpected_preflight(*args, **kwargs):
        del args, kwargs
        raise AssertionError("with-plan backward must not repeat preflight")

    monkeypatch.setattr(
        neuron_triton_utils,
        "normalize_triton_storage_dtype",
        _unexpected_preflight,
    )
    monkeypatch.setattr(
        neuron_triton_utils,
        "normalize_triton_compute_dtype_name",
        _unexpected_preflight,
    )
    monkeypatch.setattr(
        neuron_triton_utils,
        "resolve_triton_compute_dtype",
        _unexpected_preflight,
    )
    monkeypatch.setattr(
        neuron_triton_utils,
        "_check_fp8_capability",
        _unexpected_preflight,
    )

    for _ in range(3):
        x_req = x.clone().requires_grad_()
        v_req = v_init.clone().requires_grad_()
        if kind == "plif":
            r_tau_req = r_tau.clone().requires_grad_()
        else:
            r_tau_req = r_tau
        spike, v_seq, h_seq = _call_mixed_precision_forward_with_plan(
            kind,
            x_req,
            v_req,
            plan,
            decay_input=True,
            v_reset=0.0,
            r_tau=r_tau_req,
        )
        assert h_seq is not None
        (spike.sum() + v_seq.float().sum() * 0.125).backward()
        assert torch.isfinite(x_req.grad).all()
        assert torch.isfinite(v_req.grad).all()
        if kind == "plif":
            assert torch.isfinite(r_tau_req.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kind", ["if", "lif", "plif"])
def test_mixed_precision_autograd_with_plan_matches_safe_wrapper(kind):
    v_reset = 0.0
    x = torch.randn(8, 4, device="cuda", dtype=torch.float32)
    v_init = torch.randn(4, device="cuda", dtype=torch.float32) * 0.1
    r_tau_safe = torch.tensor(0.5, device=x.device, dtype=torch.float32)
    r_tau_plan = torch.tensor(0.5, device=x.device, dtype=torch.float32)
    if kind == "plif":
        r_tau_safe.requires_grad_()
        r_tau_plan.requires_grad_()
    x_safe = x.clone().requires_grad_()
    x_plan = x.clone().requires_grad_()
    v_safe = v_init.clone().requires_grad_()
    v_plan = v_init.clone().requires_grad_()
    plan = neuron_triton_utils._prepare_triton_neuron_execution_plan(
        neuron_type=kind,
        device=x.device,
        storage_dtype=torch.float32,
        forward_compute_dtype="fp32",
        backward_compute_dtype="fp32",
        spike_dtype=torch.float32,
        save_intermediates=True,
    )

    safe_out = _call_mixed_precision_forward(
        kind,
        x_safe,
        v_safe,
        decay_input=True,
        v_reset=v_reset,
        storage_dtype=torch.float32,
        compute_dtype="fp32",
        backward_compute_dtype="fp32",
        r_tau=r_tau_safe,
    )
    plan_out = _call_mixed_precision_forward_with_plan(
        kind,
        x_plan,
        v_plan,
        plan,
        decay_input=True,
        v_reset=v_reset,
        r_tau=r_tau_plan,
    )
    for safe_tensor, plan_tensor in zip(safe_out, plan_out):
        if safe_tensor is not None:
            torch.testing.assert_close(safe_tensor, plan_tensor, atol=0.0, rtol=0.0)

    safe_loss = safe_out[0].sum() + safe_out[1].float().sum() * 0.125
    plan_loss = plan_out[0].sum() + plan_out[1].float().sum() * 0.125
    safe_loss.backward()
    plan_loss.backward()
    torch.testing.assert_close(x_safe.grad, x_plan.grad, atol=0.0, rtol=0.0)
    torch.testing.assert_close(v_safe.grad, v_plan.grad, atol=0.0, rtol=0.0)
    if kind == "plif":
        torch.testing.assert_close(r_tau_safe.grad, r_tau_plan.grad, atol=0.0, rtol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kind", ["if", "plif"])
@pytest.mark.fp8_hardware
def test_mixed_precision_fp8_storage_backward_fp32_compute_produces_finite_grad(kind):
    dtype_name = "float8_e4m3fn"
    storage_dtype = _fp8_storage_dtype_or_skip(dtype_name, require_backward=True)
    x = torch.randn(8, 4, device="cuda", dtype=torch.float32).requires_grad_()
    v_init = torch.zeros(4, device="cuda", dtype=torch.float32).requires_grad_()
    r_tau = torch.tensor(0.5, device=x.device, dtype=torch.float32)
    if kind == "plif":
        r_tau.requires_grad_()
    spike, v_seq, h_seq = _call_mixed_precision_forward(
        kind,
        x,
        v_init,
        decay_input=True,
        v_reset=0.0,
        storage_dtype=storage_dtype,
        compute_dtype="fp32",
        backward_compute_dtype="fp32",
        spike_dtype=torch.float32,
        save_intermediates=False,
        r_tau=r_tau,
    )

    assert h_seq is None
    spike.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(v_init.grad).all()
    if kind == "plif":
        assert torch.isfinite(r_tau.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kind", ["if", "lif", "plif"])
@pytest.mark.parametrize("v_reset", [0.0, None])
@pytest.mark.fp8_hardware
def test_mixed_precision_fp8_storage_matches_quantized_reference(kind, v_reset):
    dtype_name = "float8_e4m3fn"
    storage_dtype = _fp8_storage_dtype_or_skip(dtype_name, require_backward=False)
    x = torch.tensor(
        [
            [0.25, 0.50, 0.75, 1.00],
            [0.50, -0.25, 0.25, -0.50],
            [0.25, 0.75, -0.50, 0.50],
            [-0.25, 0.50, 0.25, 0.75],
        ],
        device="cuda",
        dtype=torch.float32,
    )
    v_init = torch.zeros_like(x[0])
    r_tau = torch.tensor(0.5, device=x.device, dtype=torch.float32)
    plan = neuron_triton_utils._prepare_triton_neuron_execution_plan(
        neuron_type=kind,
        device=x.device,
        storage_dtype=storage_dtype,
        forward_compute_dtype="fp32",
        spike_dtype=torch.float32,
        save_intermediates=True,
    )

    with torch.no_grad():
        spike, v_seq, h_seq = _call_mixed_precision_forward(
            kind,
            x,
            v_init,
            decay_input=True,
            v_reset=v_reset,
            storage_dtype=storage_dtype,
            compute_dtype="fp32",
            spike_dtype=torch.float32,
            save_intermediates=True,
            r_tau=r_tau,
        )
        plan_spike, plan_v_seq, plan_h_seq = _call_mixed_precision_forward_with_plan(
            kind,
            x,
            v_init,
            plan,
            decay_input=True,
            v_reset=v_reset,
            r_tau=r_tau,
        )
    expected_s, expected_v, expected_h = _mixed_precision_reference(
        kind,
        x,
        v_init,
        storage_dtype=storage_dtype,
        decay_input=True,
        v_reset=v_reset,
        r_tau=float(r_tau.item()),
    )

    torch.testing.assert_close(spike, expected_s, atol=0.0, rtol=0.0)
    torch.testing.assert_close(plan_spike, expected_s, atol=0.0, rtol=0.0)
    torch.testing.assert_close(
        v_seq.to(torch.float32), expected_v, atol=0.0625, rtol=0.0
    )
    torch.testing.assert_close(
        plan_v_seq.to(torch.float32), expected_v, atol=0.0625, rtol=0.0
    )
    assert h_seq is not None
    assert plan_h_seq is not None
    torch.testing.assert_close(
        h_seq.to(torch.float32), expected_h, atol=0.0625, rtol=0.0
    )
    torch.testing.assert_close(
        plan_h_seq.to(torch.float32), expected_h, atol=0.0625, rtol=0.0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kind", ["if", "lif", "plif"])
@pytest.mark.parametrize("dtype_name", ["float8_e4m3fn", "float8_e5m2"])
@pytest.mark.fp8_hardware
def test_mixed_precision_fp8_inference_runs_without_saved_intermediates(
    kind, dtype_name
):
    storage_dtype = _fp8_storage_dtype_or_skip(dtype_name, require_backward=False)
    x = torch.tensor(
        [
            [0.25, 0.50, 0.75, 1.00],
            [0.50, -0.25, 0.25, -0.50],
            [0.25, 0.75, -0.50, 0.50],
            [-0.25, 0.50, 0.25, 0.75],
        ],
        device="cuda",
        dtype=torch.float32,
    )
    v_init = torch.zeros_like(x[0])
    r_tau = torch.tensor(0.5, device=x.device, dtype=torch.float32)

    with torch.inference_mode():
        spike, v_seq, h_seq = _call_mixed_precision_forward(
            kind,
            x,
            v_init,
            decay_input=True,
            v_reset=0.0,
            storage_dtype=storage_dtype,
            compute_dtype="fp32",
            backward_compute_dtype="fp32",
            spike_dtype=torch.float32,
            save_intermediates=False,
            r_tau=r_tau,
        )
    expected_spike, expected_v, _ = _mixed_precision_reference(
        kind,
        x,
        v_init,
        storage_dtype=storage_dtype,
        decay_input=True,
        v_reset=0.0,
        r_tau=float(r_tau.item()),
    )

    assert h_seq is None
    torch.testing.assert_close(spike, expected_spike, atol=0.0, rtol=0.0)
    torch.testing.assert_close(
        v_seq.to(torch.float32), expected_v, atol=0.0625, rtol=0.0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kind", ["if", "lif", "plif"])
@pytest.mark.parametrize("dtype_name", ["float8_e4m3fn", "float8_e5m2"])
@pytest.mark.fp8_hardware
def test_mixed_precision_pure_fp8_compute_runs_forward_and_backward(kind, dtype_name):
    storage_dtype = _fp8_storage_dtype_or_skip(
        dtype_name,
        compute_dtype="fp8",
        require_backward=True,
    )
    x = (
        torch.linspace(-0.1, 0.1, 16, device="cuda", dtype=torch.float32)
        .reshape(4, 4)
        .requires_grad_()
    )
    v_init = torch.zeros(4, device="cuda", dtype=torch.float32).requires_grad_()
    r_tau = torch.tensor(
        0.5,
        device=x.device,
        dtype=torch.float32,
        requires_grad=kind == "plif",
    )

    spike, v_seq, h_seq = _call_mixed_precision_forward(
        kind,
        x,
        v_init,
        decay_input=True,
        v_reset=0.0,
        storage_dtype=storage_dtype,
        compute_dtype="fp8",
        backward_compute_dtype="fp8",
        spike_dtype=torch.float32,
        save_intermediates=True,
        r_tau=r_tau,
    )
    loss = spike.float().sum() + v_seq.float().sum() * 0.125
    loss.backward()

    reference_x = x.detach().clone().requires_grad_()
    reference_v_init = v_init.detach().clone().requires_grad_()
    reference_r_tau = r_tau.detach().clone().requires_grad_(kind == "plif")
    reference_spike, reference_v_seq, _ = _call_mixed_precision_forward(
        kind,
        reference_x,
        reference_v_init,
        decay_input=True,
        v_reset=0.0,
        storage_dtype=torch.float32,
        compute_dtype="fp32",
        backward_compute_dtype="fp32",
        spike_dtype=torch.float32,
        save_intermediates=True,
        r_tau=reference_r_tau,
    )
    reference_loss = (
        reference_spike.float().sum() + reference_v_seq.float().sum() * 0.125
    )
    reference_loss.backward()

    assert h_seq is not None
    assert torch.isfinite(spike).all()
    assert torch.isfinite(v_seq.float()).all()
    assert torch.isfinite(h_seq.float()).all()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert v_init.grad is not None and torch.isfinite(v_init.grad).all()
    torch.testing.assert_close(spike, reference_spike, atol=0.0, rtol=0.0)
    torch.testing.assert_close(
        v_seq.float(), reference_v_seq.float(), atol=0.125, rtol=0.25
    )
    _assert_gradient_metrics(x.grad, reference_x.grad)
    _assert_gradient_metrics(v_init.grad, reference_v_init.grad)
    if kind == "plif":
        assert r_tau.grad is not None and torch.isfinite(r_tau.grad).all()
        _assert_gradient_metrics(r_tau.grad, reference_r_tau.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kind", ["if", "lif", "plif"])
@pytest.mark.parametrize(
    ("dtype_name", "compute_dtype", "v_reset", "decay_input", "detach_reset", "T"),
    [
        ("float8_e4m3fn", "fp16", 0.0, True, False, 8),
        ("float8_e4m3fn", "bf16", None, False, True, 32),
        ("float8_e4m3fn", "fp32", 0.0, False, True, 65),
        ("float8_e5m2", "fp32", 0.0, False, True, 65),
        ("float8_e5m2", "fp16", None, True, False, 16),
        ("float8_e5m2", "bf16", None, False, True, 32),
    ],
)
@pytest.mark.fp8_hardware
def test_mixed_precision_fp8_matrix_meets_numerical_gates(
    kind,
    dtype_name,
    compute_dtype,
    v_reset,
    decay_input,
    detach_reset,
    T,
):
    storage_dtype = _fp8_storage_dtype_or_skip(
        dtype_name,
        compute_dtype=compute_dtype,
        require_backward=False,
    )
    # The execution plan uses the selected dtype for forward and FP32 for backward.
    if not supports_triton_fp8_neuron_backward(
        storage_dtype, torch.device("cuda"), compute_dtype="fp32"
    ):
        pytest.skip(
            f"Triton backward does not support {dtype_name} with "
            "compute_dtype='fp32' on this CUDA device."
        )
    N = 32
    x = torch.full((T, N), -0.5, device="cuda", dtype=torch.float32)
    x[::4] = 3.0
    x.requires_grad_()
    v_init = torch.zeros(N, device="cuda", dtype=torch.float32, requires_grad=True)
    r_tau = torch.tensor(
        0.5,
        device="cuda",
        dtype=torch.float32,
        requires_grad=kind == "plif",
    )
    reference_x = x.detach().clone().requires_grad_()
    reference_v = v_init.detach().clone().requires_grad_()
    reference_r_tau = r_tau.detach().clone().requires_grad_(kind == "plif")

    spike, v_seq, h_seq = _call_mixed_precision_forward(
        kind,
        x,
        v_init,
        decay_input=decay_input,
        v_reset=v_reset,
        storage_dtype=storage_dtype,
        compute_dtype=compute_dtype,
        backward_compute_dtype="fp32",
        spike_dtype=torch.float32,
        save_intermediates=True,
        detach_reset=detach_reset,
        r_tau=r_tau,
    )
    reference_spike, reference_v_seq, reference_h_seq = _call_mixed_precision_forward(
        kind,
        reference_x,
        reference_v,
        decay_input=decay_input,
        v_reset=v_reset,
        storage_dtype=torch.float32,
        compute_dtype="fp32",
        backward_compute_dtype="fp32",
        spike_dtype=torch.float32,
        save_intermediates=True,
        detach_reset=detach_reset,
        r_tau=reference_r_tau,
    )
    loss = spike.float().sum() + v_seq.float().sum() * 0.125
    reference_loss = (
        reference_spike.float().sum() + reference_v_seq.float().sum() * 0.125
    )
    loss.backward()
    reference_loss.backward()

    # These state-error budgets come from the same RTX 5090 FP8 acceptance runs.
    max_state_relative_l2 = 0.10 if dtype_name == "float8_e4m3fn" else 0.18
    assert h_seq is not None and reference_h_seq is not None
    assert reference_spike.any()
    assert (reference_spike == 0).any()
    torch.testing.assert_close(spike, reference_spike, atol=0.0, rtol=0.0)
    assert _relative_l2(v_seq, reference_v_seq) <= max_state_relative_l2
    assert _relative_l2(h_seq, reference_h_seq) <= max_state_relative_l2
    _assert_gradient_metrics(x.grad, reference_x.grad)
    _assert_gradient_metrics(v_init.grad, reference_v.grad)
    if kind == "plif":
        _assert_gradient_metrics(r_tau.grad, reference_r_tau.grad)


def test_plif_launch_requires_device_local_r_tau():
    x_seq = torch.empty(2, 3, device="meta")
    v_init = torch.empty(3, device="meta")
    output = torch.empty_like(x_seq)

    with pytest.raises(ValueError, match="same device"):
        plif_triton_kernel._launch_plif_forward_kernel(
            x_seq,
            v_init,
            output,
            output,
            output,
            r_tau=torch.tensor(0.5),
            decay_input=True,
            v_threshold=1.0,
            v_reset=0.0,
            soft_reset=False,
            compute_dtype=None,
            save_intermediates=True,
            store_v_seq=True,
            use_torch_wrap=True,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_plif_mp_helper_dynamic_backward_uses_nonzero_initial_state():
    T = 32
    torch_node = neuron.ParametricLIFNode(init_tau=2.0, step_mode="m").to("cuda")
    x = torch.randn(T, 3, 8, device="cuda")
    x_torch = x.clone().requires_grad_()
    x_mixed = x.clone().requires_grad_()
    v = torch.randn_like(x[0]) * 0.1
    v_torch = v.clone().requires_grad_()
    v_mixed = v.clone().requires_grad_()
    torch_node.v = v_torch
    r_tau = torch_node.w.sigmoid().detach().clone().requires_grad_()

    output_torch = torch_node(x_torch)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as profile:
        output_mixed, _, _ = _call_mixed_precision_forward(
            "plif",
            x_mixed,
            v_mixed,
            storage_dtype=torch.float32,
            compute_dtype="fp32",
            backward_compute_dtype="fp32",
            r_tau=r_tau,
        )

    operation_names = {event.key for event in profile.key_averages()}
    assert "aten::cat" not in operation_names
    _assert_no_host_scalar_read(operation_names)
    _assert_close(output_torch, output_mixed, torch.float32)
    output_torch.sum().backward()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as backward_profile:
        output_mixed.sum().backward()
    backward_operation_names = {event.key for event in backward_profile.key_averages()}
    _assert_no_host_scalar_read(backward_operation_names)
    _assert_close(x_torch.grad, x_mixed.grad, torch.float32)
    _assert_close(v_torch.grad, v_mixed.grad, torch.float32)
    expected_w_grad = r_tau.grad * r_tau.detach() * (1.0 - r_tau.detach())
    _assert_close(torch_node.w.grad, expected_w_grad, torch.float32)


@pytest.mark.parametrize(
    ("kernel_module", "kind"),
    [
        (if_triton_kernel, "if"),
        (lif_triton_kernel, "lif"),
        (plif_triton_kernel, "plif"),
    ],
)
def test_triton_loop_mode_switches_for_large_T(kernel_module, kind):
    original_threshold = configure.triton_neuron_kernel_static_range_max_T
    try:
        configure.triton_neuron_kernel_static_range_max_T = 16
        assert kernel_module._select_forward_kernel(8) is getattr(
            kernel_module, f"_multistep_{kind}_forward_kernel_static"
        )
        assert kernel_module._select_forward_kernel(32) is getattr(
            kernel_module, f"_multistep_{kind}_forward_kernel_dynamic"
        )
        assert kernel_module._select_backward_kernel(8) is getattr(
            kernel_module, f"_multistep_{kind}_backward_kernel_static"
        )
        assert kernel_module._select_backward_kernel(32) is getattr(
            kernel_module, f"_multistep_{kind}_backward_kernel_dynamic"
        )
    finally:
        configure.triton_neuron_kernel_static_range_max_T = original_threshold


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("variant", ["stable", "mp"])
def test_triton_plif_low_precision_dynamic_backward_compiles(dtype, variant):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA device does not support bfloat16")

    original_threshold = configure.triton_neuron_kernel_static_range_max_T
    try:
        configure.triton_neuron_kernel_static_range_max_T = 16
        x = torch.rand(32, 64, device="cuda", dtype=dtype, requires_grad=True)
        v = torch.zeros(64, device="cuda", dtype=dtype, requires_grad=True)
        r_tau = torch.tensor(0.25, device="cuda", dtype=dtype, requires_grad=True)
        if variant == "stable":
            s_seq, v_seq = plif_triton_kernel.multistep_plif(
                x,
                v,
                r_tau,
                True,
                1.0,
                0.0,
                False,
                surrogate.Sigmoid(),
            )
        else:
            compute_dtype = "fp16" if dtype == torch.float16 else "bf16"
            s_seq, v_seq, _ = plif_triton_kernel._multistep_plif_mp(
                x,
                v,
                r_tau,
                decay_input=True,
                v_threshold=1.0,
                v_reset=0.0,
                storage_dtype=dtype,
                compute_dtype=compute_dtype,
                backward_compute_dtype=compute_dtype,
                spike_dtype=dtype,
                surrogate_function=surrogate.Sigmoid(),
            )

        (s_seq.float().mean() + v_seq.float().mean()).backward()

        assert torch.isfinite(x.grad.float()).all()
        assert torch.isfinite(v.grad.float()).all()
        assert torch.isfinite(r_tau.grad.float()).all()
    finally:
        configure.triton_neuron_kernel_static_range_max_T = original_threshold


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "kind",
    [
        "if_inference",
        "if_forward",
        "if_mp_inference",
        "if_mp_forward",
        "lif_backward",
        "plif_forward",
        "plif_mp_inference",
    ],
)
def test_registered_triton_neuron_contracts_pass_opcheck(kind):
    training = kind in {"if_forward", "if_mp_forward", "plif_forward", "ilif_forward"}
    x = torch.randn(4, 32, device="cuda", requires_grad=training)
    v = torch.zeros(32, device="cuda", requires_grad=training)
    scalar = torch.tensor(0.25, device="cuda")
    kwargs = {}
    if kind == "if_inference":
        name, args = "multistep_if_inference", (x, v, 1.0, 0.0, False, False)
    elif kind == "if_forward":
        name, args = (
            "multistep_if_forward",
            (x, v, 1.0, 0.0, False, False, 0, 4.0, True),
        )
    elif kind == "if_mp_inference":
        name, args = (
            "multistep_if_mp_inference",
            (x, v, 1.0, 0.0, False, 1, 0, 0, False, False),
        )
    elif kind == "if_mp_forward":
        name, args = (
            "multistep_if_mp_forward",
            (x, v, 1.0, 0.0, False, False, 0, 4.0, 0, 0, 0, 0, False),
        )
    elif kind == "plif_mp_inference":
        name, args = (
            "multistep_plif_mp_inference",
            (x, v, scalar, True, 1.0, 0.0, False, 1, 0, 0, False, False),
        )
    elif kind == "lif_backward":
        name = "lif_backward_kernel"
        args = (x, v, torch.randn_like(x), torch.empty_like(x), torch.empty_like(v))
        kwargs = {
            "tau": 2.0,
            "v_threshold": 1.0,
            "v_reset": 0.0,
            "sg_alpha": 4.0,
            "compute_dtype_id": 0,
            "storage_dtype_id": 0,
            "sg_triton_id": 0,
            "decay_input": True,
            "soft_reset": False,
            "detach_reset": True,
            "store_v_seq": False,
        }
    elif kind == "plif_forward":
        name, args = (
            "multistep_plif_forward",
            (x, v, scalar.requires_grad_(), True, 1.0, 0.0, False, False, 0, 4.0),
        )
    family = (
        "activation_aware_if" if kind == "activation_aware_if" else kind.split("_")[0]
    )
    package = "if_" if family == "if" else family
    importlib.import_module(f"spikingjelly._ops.{package}.triton_precision")
    namespace = getattr(torch.ops, "sj_" + family)
    torch.library.opcheck(getattr(namespace, name).default, args, kwargs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kind", ["if", "lif", "plif"])
@pytest.mark.parametrize("storage_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("broadcast", [False, True])
def test_mixed_precision_strided_dynamic_time(
    kind, storage_dtype, broadcast, monkeypatch
):
    monkeypatch.setattr(configure, "triton_neuron_kernel_static_range_max_T", 4)
    torch.manual_seed(20261001)
    shape = (2, 3, 5) if broadcast else (2, 3, 5, 17)
    source = torch.rand(shape, device="cuda", requires_grad=True)
    source_ref = source.detach().clone().requires_grad_()
    x = (
        source.unsqueeze(0).expand(17, *shape)
        if broadcast
        else source.permute(3, 0, 1, 2)
    )
    xr = (
        source_ref.unsqueeze(0).expand_as(x)
        if broadcast
        else source_ref.permute(3, 0, 1, 2)
    ).contiguous()
    v = torch.rand(2, 3, 10, device="cuda")[..., ::2].requires_grad_()
    vr = v.detach().contiguous().requires_grad_()
    tau = torch.tensor(0.5, device="cuda", requires_grad=True)
    taur = tau.detach().clone().requires_grad_()
    kwargs = dict(
        storage_dtype=storage_dtype, compute_dtype="fp32", backward_compute_dtype="fp32"
    )
    output = _call_mixed_precision_forward(kind, x, v, r_tau=tau, **kwargs)
    reference = _call_mixed_precision_forward(kind, xr, vr, r_tau=taur, **kwargs)
    for a, b in zip(output, reference):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    inputs = (source, v, tau) if kind == "plif" else (source, v)
    refs = (source_ref, vr, taur) if kind == "plif" else (source_ref, vr)
    ga = torch.autograd.grad(output[0].sum() + output[1].sum(), inputs)
    gb = torch.autograd.grad(reference[0].sum() + reference[1].sum(), refs)
    for a, b in zip(ga, gb):
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)

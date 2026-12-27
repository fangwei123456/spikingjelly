import copy
import math

import pytest
import torch

from spikingjelly.activation_based.neuron.flexsn import FlexSN


def _lif_core(x, v, threshold):
    h = v + (x - v) * 0.5
    spike = torch.sigmoid(h - threshold)
    return spike, h * (1.0 - spike)


def _reference(x_seq, v, threshold):
    outputs, states = [], []
    for x in x_seq:
        output, v = _lif_core(x, v, threshold)
        outputs.append(output)
        states.append(v)
    return torch.stack(outputs), v, torch.stack(states)


def test_cpu_sequence_matches_reference_and_tracks_state_sequences():
    threshold = torch.nn.Parameter(torch.tensor(0.8))
    module = FlexSN(_lif_core, 1, (threshold,), store_state_seqs=True)
    x = torch.randn(4, 2, 3, requires_grad=True)
    initial = torch.randn(2, 3, requires_grad=True)
    module.states = (initial,)

    actual = module(x)
    expected, final, state_seq = _reference(x, initial, threshold)

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(module.states[0], final)
    torch.testing.assert_close(module.state_seqs[0], state_seq)
    loss = actual.sum() + module.states[0].sum()
    reference_loss = expected.sum() + final.sum()
    got = torch.autograd.grad(loss, (x, initial, threshold))
    want = torch.autograd.grad(reference_loss, (x, initial, threshold))
    for actual_grad, expected_grad in zip(got, want, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("path", ["hop", "triton"])
def test_stored_sequence_final_state_detaches_without_aliasing(path):
    if path == "triton":
        if not torch.cuda.is_available():
            pytest.skip("CUDA required")
        pytest.importorskip("triton")
    from spikingjelly.activation_based import functional

    device = "cuda" if path == "triton" else "cpu"
    threshold = torch.nn.Parameter(torch.tensor(0.8, device=device))
    module = FlexSN(_lif_core, 1, (threshold,), store_state_seqs=True)
    x = torch.randn(4, 2, 3, device=device, requires_grad=True)
    initial = torch.randn(2, 3, device=device, requires_grad=True)
    args = ((x,), (initial,), module.static_inputs, True)
    if path == "hop":
        outputs, states, traces = module._hop_scan(*args)
    else:
        outputs, states, traces = module._triton_scan(*args, x[0])
    expected, final, trace = _reference(x, initial, threshold)
    for got, want in zip((outputs[0], states[0], traces[0]), (expected, final, trace)):
        torch.testing.assert_close(got, want)
    actual_gradients = torch.autograd.grad(
        outputs[0].sum() + states[0].sum() + traces[0].sum(),
        (x, initial, threshold),
    )
    reference_gradients = torch.autograd.grad(
        expected.sum() + final.sum() + trace.sum(), (x, initial, threshold)
    )
    for got, want in zip(actual_gradients, reference_gradients):
        torch.testing.assert_close(got, want)
    module.states = states
    functional.detach_net(module)
    assert module.states[0].grad_fn is None
    with torch.no_grad():
        module.states[0].add_(1)
    torch.testing.assert_close(traces[0], trace)


def test_functional_forward_does_not_mutate_managed_state():
    module = FlexSN(_lif_core, 1, (torch.tensor(0.8),), store_state_seqs=True)
    x = torch.randn(3, 2)
    state = torch.zeros_like(x[0])

    outputs, updated = module.functional_forward((x,), (state,))

    assert module.states == (None,)
    assert module.state_seqs is None
    torch.testing.assert_close(outputs[0], module(x))
    torch.testing.assert_close(updated[0], module.states[0])
    assert module.state_seqs is not None


@pytest.mark.parametrize("step_mode", ["s", "m"])
def test_functional_static_defaults_follow_registration_and_preserve_overrides(
    step_mode,
):
    module = FlexSN(_lif_core, 1, (torch.tensor(0.8),), step_mode=step_mode)
    module = module.to(dtype=torch.float64)
    x = torch.randn((2,) if step_mode == "s" else (3, 2), dtype=torch.float64)
    state = torch.randn(2, dtype=torch.float64)
    registered = module.static_inputs[0]
    default = module.functional_forward((x,), (state,))
    explicit = module.functional_forward((x,), (state,), static_inputs=(registered,))
    for actual, expected in zip(
        (*default[0], *default[1]), (*explicit[0], *explicit[1])
    ):
        torch.testing.assert_close(actual, expected)

    override = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    outputs, updated = module.functional_forward(
        (x,), (state,), static_inputs=(override,)
    )
    if step_mode == "s":
        expected, final = _lif_core(x, state, override)
    else:
        expected, final, _ = _reference(x, state, override)
    torch.testing.assert_close(outputs[0], expected)
    torch.testing.assert_close(updated[0], final)
    got = torch.autograd.grad(outputs[0].sum(), override)[0]
    want = torch.autograd.grad(expected.sum(), override)[0]
    torch.testing.assert_close(got, want)
    assert module.static_inputs[0] is registered
    assert module.states == (None,)
    with pytest.raises(ValueError, match="static inputs"):
        module.functional_forward((x,), (state,), static_inputs=())
    low_level = (
        module.single_step_functional_forward
        if step_mode == "s"
        else module.multi_step_functional_forward
    )
    module.step_mode = "s" if step_mode == "m" else "m"
    prepared = module.materialize_states((x,), (state,), step_mode)
    torch.testing.assert_close(low_level((x,), prepared), default)
    torch.testing.assert_close(
        low_level((x,), prepared, static_inputs=(override,)), (outputs, updated)
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_functional_static_defaults_compile_with_gradients(device):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA required")
        pytest.importorskip("triton")
    from spikingjelly.activation_based import base

    threshold = torch.nn.Parameter(torch.tensor(0.8, device=device))
    module = FlexSN(_lif_core, 1, (threshold,))
    function = base.to_functional_forward(module)
    x = torch.randn(3, 2, device=device, requires_grad=True)
    initial = torch.randn(2, device=device, requires_grad=True)
    expected, final, _ = _reference(x, initial, threshold)
    function((x,), (initial,))
    outputs, states = torch.compile(function, fullgraph=True)((x,), (initial,))
    torch.testing.assert_close(outputs[0], expected)
    torch.testing.assert_close(states[0], final)
    actual_gradients = torch.autograd.grad(
        outputs[0].sum() + states[0].sum(), (x, initial, threshold)
    )
    expected_gradients = torch.autograd.grad(
        expected.sum() + final.sum(), (x, initial, threshold)
    )
    for actual, expected in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual, expected)
    assert module.states == (None,)


def test_cpu_scan_is_visible_to_fullgraph_compile():
    x = torch.randn(3, 2, 4)
    eager = FlexSN(_lif_core, 1, (torch.tensor(0.8),))(x)
    compiled = torch.compile(
        FlexSN(_lif_core, 1, (torch.tensor(0.8),)), fullgraph=True
    )(x)
    torch.testing.assert_close(compiled, eager)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("fullgraph", [False, True])
def test_cuda_triton_runtime_builds_on_first_compiled_call(fullgraph):
    pytest.importorskip("triton")
    if fullgraph and torch.__version__ < "2.11":
        pytest.skip("Torch < 2.11 cannot build FlexSN kernels while tracing")
    threshold = torch.nn.Parameter(torch.tensor(0.8, device="cuda"))
    module = FlexSN(_lif_core, 1, (threshold,))
    x = torch.randn(4, 2, 3, device="cuda", requires_grad=True)
    initial = torch.zeros(2, 3, device="cuda")

    actual = torch.compile(module, fullgraph=fullgraph)(x)
    expected, final, _ = _reference(x, initial, threshold)

    assert module._triton_capability[x.device, x.dtype] is True
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(module.states[0], final)
    got = torch.autograd.grad(actual.sum(), (x, threshold))
    want = torch.autograd.grad(expected.sum(), (x, threshold))
    for actual_grad, expected_grad in zip(got, want, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("compiled", [False, True])
def test_cuda_data_parallel_replica_selects_its_implementation(compiled):
    pytest.importorskip("triton")
    threshold = torch.nn.Parameter(torch.tensor(0.8, device="cuda"))
    module = FlexSN(_lif_core, 1, (threshold,))
    # The replication nn.DataParallel performs on each forward.
    (replica,) = torch.nn.parallel.replicate(module, [threshold.device])
    x = torch.randn(4, 2, 3, device="cuda")
    expected, _, _ = _reference(x, torch.zeros(2, 3, device="cuda"), threshold)

    actual = (torch.compile(replica) if compiled else replica)(x)

    torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_compiled_conv_network_builds_triton_runtimes_on_first_call():
    pytest.importorskip("triton")
    from spikingjelly.activation_based import functional, layer

    def core(x, v):
        return _lif_core(x, v, 0.8)

    def block(in_channels):
        return (
            layer.Conv2d(in_channels, 4, 3, padding=1, step_mode="m"),
            FlexSN(core, 1),
            layer.MaxPool2d(2, step_mode="m"),
        )

    net = torch.nn.Sequential(*block(3), *block(4), *block(4)).cuda()
    reference = copy.deepcopy(net)
    x = torch.randn(2, 2, 3, 16, 16, device="cuda")

    actual = torch.compile(net)(x)
    expected = reference(x)

    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(net[0].weight.grad, reference[0].weight.grad)
    functional.reset_net(net)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("detach_first_output", [False, True])
def test_multi_input_output_and_state_counts(device, detach_first_output):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")

    def core(x, y, v, w, scale):
        v_next = v + x
        w_next = w + y * scale
        output = (x + y).detach() if detach_first_output else x + y
        return output, x - y, v_next, w_next

    scale = torch.nn.Parameter(torch.tensor(2.0, device=device))
    module = FlexSN(core, 2, (scale,), store_state_seqs=True)
    x = torch.randn(3, 2, device=device, requires_grad=True)
    y = torch.randn(3, 2, device=device, requires_grad=True)
    v0 = torch.randn(2, device=device, requires_grad=True)
    w0 = torch.randn(2, device=device, requires_grad=True)
    module.states = (v0, w0)
    outputs = module(x, y)
    if device == "cuda":
        assert module._triton_handle is not None
    expected = ((x + y).detach() if detach_first_output else x + y, x - y)
    traces = (v0 + x.cumsum(0), w0 + (y * scale).cumsum(0))
    for got, want in zip(outputs, expected, strict=True):
        torch.testing.assert_close(got, want)
    for got, want in zip(module.state_seqs, traces, strict=True):
        torch.testing.assert_close(got, want)
    for got, want in zip(module.states, (t[-1] for t in traces), strict=True):
        torch.testing.assert_close(got, want)
    loss = sum(t.sum() for t in (*outputs, *module.states, *module.state_seqs))
    reference = sum(t.sum() for t in (*expected, *(t[-1] for t in traces), *traces))
    got = torch.autograd.grad(loss, (x, y, v0, w0, scale))
    want = torch.autograd.grad(reference, (x, y, v0, w0, scale))
    for actual, reference in zip(got, want, strict=True):
        torch.testing.assert_close(actual, reference)


def test_triton_codegen_lowers_explicit_aten_alias_node():
    """Covers aten.alias independently of how the installed torch traces detach()."""
    from spikingjelly._ops.torch2triton.graph2triton import generate_triton_code_str

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    alias = graph.call_function(torch.ops.aten.alias.default, (x,))
    product = graph.call_function(torch.ops.aten.mul.Tensor, (alias, x))
    graph.output((alias, product))

    code, _ = generate_triton_code_str(graph, "alias_probe")
    assert f"{alias.name} = x" in code
    assert f"{product.name} = {alias.name} * x" in code
    assert f"return {alias.name}, {product.name}" in code


_X = object()  # Stands for the graph input in the parameterized arguments.


@pytest.mark.parametrize(
    "target, args, kwargs, expected",
    [
        (
            torch.ops.aten.round.default,
            (_X,),
            None,
            "tl.extra.cuda.libdevice.rint(x.to(tl.float32)).to(x.dtype)",
        ),
        (
            torch.ops.aten.clamp.default,
            (_X, None, math.inf),
            None,
            'tl.minimum(x, float("inf"))',
        ),
        (
            torch.ops.aten.clamp_min.default,
            (_X, -math.inf),
            None,
            'tl.maximum(x, float("-inf"))',
        ),
        (
            torch.ops.aten.masked_fill.Scalar,
            (_X, _X, math.nan),
            None,
            'tl.where(x.to(tl.int1), float("nan"), x)',
        ),
        (
            torch.ops.aten.scalar_tensor.default,
            (-math.inf,),
            {"dtype": torch.float32},
            'tl.full([], float("-inf"), tl.float32)',
        ),
        (
            torch.ops.aten.add.Tensor,
            (_X, _X),
            {"alpha": math.inf},
            'x + (float("inf") * x)',
        ),
        (
            torch.ops.aten.sub.Tensor,
            (_X, _X),
            {"alpha": -math.inf},
            'x - (float("-inf") * x)',
        ),
    ],
)
def test_triton_codegen_round_and_non_finite_constants(
    monkeypatch, target, args, kwargs, expected
):
    from spikingjelly._ops.torch2triton import graph2triton

    # The dtype table is empty without Triton; source generation only needs its text.
    monkeypatch.setitem(graph2triton.type_str_dict, torch.float32, "tl.float32")
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    node_args = tuple(x if arg is _X else arg for arg in args)
    graph.output(graph.call_function(target, node_args, kwargs or {}))
    code, _ = graph2triton.generate_triton_code_str(graph, "codegen_probe")
    assert f" = {expected}\n" in code


def _integer_spike_core(x, v):
    h = v + x
    spike = torch.round(h)
    return spike, h - spike


def _masked_neg_inf_core(x, v):
    h = torch.clamp(v + x, max=math.inf).masked_fill(x < -0.9, -math.inf)
    spike = (h >= 1.0).to(h.dtype)
    return spike, torch.clamp(h * (1.0 - spike), min=-1.0)


def test_cuda_float64_selection_skips_triton_build(monkeypatch):
    from spikingjelly._ops.triton_runtime import type_dict

    # Exercise dtype selection with a nonempty table even without Triton or CUDA.
    monkeypatch.setitem(type_dict, torch.float32, object())
    module = FlexSN(_integer_spike_core, 1)
    device = torch.device("cuda:0")
    assert module._prepare_implementation(device, torch.float64) is False
    assert module._triton_handle is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("core", [_integer_spike_core, _masked_neg_inf_core])
def test_cuda_triton_core_with_round_and_non_finite_constants_matches_torch(
    core, dtype
):
    pytest.importorskip("triton")
    half_integers = torch.tensor([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, -0.95, 0.25])
    x = torch.stack([half_integers, half_integers.flip(0)]).to("cuda", dtype)
    module = FlexSN(core, 1).cuda()
    for values, use_triton in ((x, True), (x.double(), False), (x, True)):
        module.reset()
        actual = module(values)
        assert module._triton_capability[values.device, values.dtype] is use_triton
        spikes, final = [], torch.zeros_like(values[0])
        for step in values:
            spike, final = core(step, final)
            spikes.append(spike)
        torch.testing.assert_close(actual, torch.stack(spikes), rtol=0, atol=0)
        torch.testing.assert_close(module.states[0], final, rtol=0, atol=0)


def test_constructor_rejects_invalid_or_captured_core_values():
    with pytest.raises(ValueError, match="num_states"):
        FlexSN(_lif_core, -1)
    with pytest.raises(TypeError, match="static_inputs"):
        FlexSN(_lif_core, 1, (1.0,))

    captured = torch.tensor(1.0)

    def invalid_core(x, v):
        return x + captured, v

    with pytest.raises(TypeError, match="capture tensors"):
        FlexSN(invalid_core, 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_automatically_builds_triton_for_supported_core():
    pytest.importorskip("triton")
    threshold = torch.nn.Parameter(torch.tensor(0.8, device="cuda"))
    module = FlexSN(_lif_core, 1, (threshold,), store_state_seqs=True).cuda()
    x = torch.randn(4, 2, 3, device="cuda", requires_grad=True)
    initial = torch.randn(2, 3, device="cuda", requires_grad=True)
    module.states = (initial,)

    actual = module(x)
    expected, final, state_seq = _reference(x, initial, threshold)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(module.states[0], final)
    torch.testing.assert_close(module.state_seqs[0], state_seq)
    torch.autograd.grad(actual.sum() + module.states[0].sum(), (x, initial, threshold))
    assert module._triton_handle is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_runtime_lifetime_survives_copy_and_rebuilds():
    pytest.importorskip("triton")
    module = FlexSN(_lif_core, 1, (torch.tensor(0.8, device="cuda"),)).cuda()
    x = torch.randn(3, 2, device="cuda")
    module(x)
    assert module._triton_handle is not None

    copied = copy.deepcopy(module)
    assert copied._triton_handle is None
    torch.testing.assert_close(copied(x), module(x))
    assert copied._triton_handle is not None


def _division_core(x, v, scale):
    h = (x + v) / 2.5
    return torch.sigmoid(h / scale), h


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_runtime_kernel_codegen_on_cpu(monkeypatch, dtype):
    from spikingjelly import configure
    from spikingjelly._ops.flexsn import template
    from spikingjelly._ops.flexsn.kernel import _build_kernels
    from spikingjelly._ops.flexsn.launch import _t_static
    from spikingjelly.activation_based.neuron.flexsn_trace import _trace_core

    monkeypatch.setattr(configure, "triton_neuron_kernel_static_range_max_T", 16)
    assert _t_static(16) == 16
    assert _t_static(17) == 0

    monkeypatch.setattr(template, "compile_triton_code_str", lambda code, name: code)
    scale = torch.ones(1, dtype=dtype)
    core = FlexSN(_division_core, 1, (scale,))._wrapped_core(1, 1)
    graphs = _trace_core(core, (scale,) * 3, num_outputs=1, num_states=2)
    kernels = _build_kernels("division_core", 1, 2, 1, *graphs)
    for name, source in kernels.items():
        if name.endswith("_kernel"):
            assert "    T,\n    NCL,\n    T_STATIC: tl.constexpr," in source
            assert "tl.static_range(" in source and "tl.range(" in source
            divisions = [line for line in source.splitlines() if " / " in line]
            assert divisions
            if dtype == torch.float32:
                assert all(".to(" not in line for line in divisions)
            else:
                cast = f").to(tl.{str(dtype).removeprefix('torch.')})"
                assert all(line.endswith(cast) for line in divisions)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("T", [5, 37])
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("store_state_seqs", [False, True])
def test_cuda_runtime_time_loop_matches_reference(
    monkeypatch, dtype, T, training, store_state_seqs
):
    pytest.importorskip("triton")
    from spikingjelly import configure

    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 required")
    use_triton = dtype != torch.bfloat16 or torch.cuda.is_bf16_supported(
        including_emulation=False
    )
    monkeypatch.setattr(configure, "triton_neuron_kernel_static_range_max_T", 16)
    scale = torch.nn.Parameter(torch.tensor(1.25, device="cuda", dtype=dtype))
    module = FlexSN(_division_core, 1, (scale,), store_state_seqs=store_state_seqs)
    x = torch.linspace(-1, 1, T * 129, device="cuda", dtype=dtype).reshape(T, 129)
    initial = torch.linspace(1, -1, 129, device="cuda", dtype=dtype)
    x.requires_grad_(training)
    initial.requires_grad_(training)
    module.states = (initial,)
    tolerance = (
        dict(rtol=1e-2, atol=2e-3)
        if dtype == torch.float16
        else dict(rtol=4e-2, atol=1e-2)
    )

    with torch.set_grad_enabled(training):
        actual = module(x)
        assert module._triton_capability[x.device, dtype] is use_triton
        spikes, states = [], []
        final = initial
        # Match gradient reduction order. Only Triton broadcasts before the loop.
        reference_scale = scale.expand_as(initial) if use_triton else scale
        for step in x:
            spike, final = _division_core(step, final, reference_scale)
            spikes.append(spike)
            states.append(final)
        got = (actual, module.states[0])
        want = (torch.stack(spikes), final)
        if store_state_seqs:
            got += (module.state_seqs[0],)
            want += (torch.stack(states),)
        else:
            assert module.state_seqs is None
        torch.testing.assert_close(got, want, **tolerance)
        if training:
            inputs = (x, initial, scale)
            got_grads = torch.autograd.grad(sum(t.sum() for t in got), inputs)
            want_grads = torch.autograd.grad(sum(t.sum() for t in want), inputs)
            torch.testing.assert_close(got_grads, want_grads, **tolerance)


def test_nondifferentiable_core_reports_unsupported_training_graph():
    from spikingjelly.activation_based.neuron.flexsn_trace import _trace_core

    def core(x):
        return ((x > 0).float(),)

    with pytest.raises(NotImplementedError, match="No differentiable Tensor"):
        _trace_core(core, (torch.zeros(1),), num_outputs=1, num_states=0)


def test_core_tracing_isolates_outer_saved_tensor_hooks_and_rng():
    from spikingjelly.activation_based.neuron.flexsn_trace import _trace_core

    saved = []

    def pack(tensor):
        saved.append(tensor.detach())
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        rng_state = torch.random.get_rng_state()
        _trace_core(_lif_core, (torch.zeros(1),) * 3, num_outputs=1, num_states=1)
        assert not saved
        assert torch.equal(torch.random.get_rng_state(), rng_state)
        x = torch.randn(2, requires_grad=True)
        loss = x.square().sum()
        assert saved
    loss.backward()
    torch.testing.assert_close(x.grad, 2 * x.detach())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_nondifferentiable_core_automatically_uses_hop():
    def core(x):
        return (x > 0).float()

    module = FlexSN(core, num_states=0).cuda()
    x = torch.tensor([[-1.0, 1.0], [2.0, -2.0]], device="cuda", requires_grad=True)
    for values in (x, -x):
        actual = module(values)
        torch.testing.assert_close(actual, core(values))
        assert actual.requires_grad is False
        assert module.states == ()
    assert module._triton_capability[x.device, x.dtype] is False
    compiled = torch.compile(module, fullgraph=True)
    torch.testing.assert_close(compiled(x), core(x))

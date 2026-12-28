import copy
import importlib.util
import math

import pytest
import torch
import torch.nn as nn

from spikingjelly.activation_based import base, layer, memopt, neuron, surrogate
from spikingjelly.activation_based.functional.net_config import detach_net, reset_net
from spikingjelly.activation_based.learning.online_learning import (
    fptt_online_training,
    fptt_online_training_init_w_ra,
    ottt_online_training,
)
from spikingjelly.activation_based.model.spiking_vggws_ottt import OTTTSpikingVGG


def test_learning_public_locations_preserve_plasticity_and_remove_old_training_paths():
    from spikingjelly.activation_based import functional, learning

    for name in learning.plasticity.__all__:
        assert getattr(learning, name) is getattr(learning.plasticity, name)
    for name in (
        "stdp_linear_single_step",
        "mstdp_linear_single_step",
        "mstdpet_linear_single_step",
        "stdp_conv1d_single_step",
        "stdp_conv2d_single_step",
        "stdp_multi_step",
    ):
        assert not hasattr(learning, name)
        assert not hasattr(learning.plasticity, name)
    for name in learning.online_learning.__all__:
        assert not hasattr(functional, name)
    assert (
        importlib.util.find_spec(
            "spikingjelly.activation_based.functional.online_learning"
        )
        is None
    )
    for name in ("stdp_trace", "mstdp", "mstdpet", "stdp_mnist"):
        assert (
            importlib.util.find_spec(f"spikingjelly.activation_based.examples.{name}")
            is None
        )
        assert importlib.util.find_spec(
            f"spikingjelly.activation_based.examples.plasticity.{name}"
        )


@pytest.mark.parametrize("decay_input", [False, True])
@pytest.mark.parametrize("v_reset", [None, 0.2])
def test_ottt_matches_sltt_forward_and_truncates_time(decay_input, v_reset):
    torch.manual_seed(830)
    projection = nn.Linear(3, 2)
    kwargs = dict(tau=4.0, decay_input=decay_input, v_reset=v_reset, store_v_seq=True)
    net = layer.OTTTLIF(projection, **kwargs)
    ref = neuron.SLTTLIFNode(**kwargs)
    x1 = (8 * torch.randn(4, 3)).requires_grad_()
    x2 = torch.randn(4, 3, requires_grad=True)
    for x in (x1, x2):
        spike = net(x)
        current = projection(x)
        torch.testing.assert_close(spike, ref(current))
        torch.testing.assert_close(net.v, ref.v)
    torch.testing.assert_close(net.v_seq, ref.v_seq)
    torch.testing.assert_close(net.trace, 0.75 * x1 + x2)
    assert not net.trace.requires_grad
    spike.sum().backward()
    assert x1.grad is None
    # The current gradient already includes the charging scale when input decays.
    scale = 0.25 if decay_input else 1.0
    previous_v = ref.v_seq[0].detach()
    h = 0.75 * previous_v + 0.25 * (v_reset or 0.0) + scale * current
    s = torch.sigmoid(4 * (h - 1))
    delta = scale * 4 * s * (1 - s)
    torch.testing.assert_close(x2.grad, delta @ projection.weight)
    torch.testing.assert_close(projection.weight.grad, delta.T @ (x2 + 0.75 * x1))
    torch.testing.assert_close(projection.bias.grad, delta.sum(0))

    net.reset()
    ref.reset()
    assert net.trace is None and net.v_seq is None
    assert net.v == ref.v == (v_reset or 0.0)
    net.eval()
    ref.eval()
    for x in (x1, x2):
        torch.testing.assert_close(net(x), ref(projection(x)))
        assert net.trace is None


def test_ottt_trace_uses_the_target_decay_and_skips_the_readout():
    first, second, readout = (nn.Linear(1, 1) for _ in range(3))
    with torch.no_grad():
        for projection in (first, second, readout):
            projection.weight.fill_(1.0)
            projection.bias.zero_()
    net = nn.Sequential(
        layer.OTTTLIF(first, tau=2.0), layer.OTTTLIF(second, tau=4.0), readout
    )
    net(torch.ones(1, 1))
    net(torch.zeros(1, 1)).backward()
    for projection, effective_input in zip((first, second, readout), (0.5, 0.75, 0.0)):
        assert projection.bias.grad.item() != 0
        assert (projection.weight.grad / projection.bias.grad).item() == pytest.approx(
            effective_input
        )


@pytest.mark.parametrize("affine", [False, True])
def test_ottt_batch_norm_and_dropout_advance_once(affine):
    torch.manual_seed(830)
    net = nn.Sequential(
        layer.OTTTLIF(nn.Linear(3, 4)),
        nn.BatchNorm1d(4, affine=affine),
        nn.Dropout(0.25),
    )
    ref = nn.Sequential(
        copy.deepcopy(net[0].projection),
        neuron.SLTTLIFNode(decay_input=False, v_reset=None),
        copy.deepcopy(net[1]),
        copy.deepcopy(net[2]),
    )
    for x in torch.randn(3, 8, 3) * 3:
        rng = torch.get_rng_state()
        output = net(x)
        torch.set_rng_state(rng)
        expected = ref(x)
        torch.testing.assert_close(output, expected)
        output.square().sum().backward()
        expected.square().sum().backward()
    for actual, reference in zip(net[1].buffers(), ref[2].buffers(), strict=True):
        torch.testing.assert_close(actual, reference)
    if affine:
        torch.testing.assert_close(net[1].weight.grad, ref[2].weight.grad)
        torch.testing.assert_close(net[1].bias.grad, ref[2].bias.grad)


def test_ottt_uses_the_actual_pooled_input_and_snapshots_each_step():
    net = nn.Sequential(nn.MaxPool1d(2), nn.Flatten(1), layer.OTTTLIF(nn.Linear(1, 1)))
    for x in torch.eye(2).view(2, 1, 1, 2):
        spike = net(x)
    assert net[-1].trace.item() == 1.5
    net(torch.zeros(1, 1, 2))
    spike.backward()
    projection = net[-1].projection
    assert (projection.weight.grad / projection.bias.grad).item() == pytest.approx(1.5)


@pytest.mark.parametrize("detach", [False, True])
def test_ottt_voltage_loss_observes_detach_reset(detach):
    projection = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        projection.weight.fill_(1.0)
    net = layer.OTTTLIF(projection, detach_reset=detach)
    net(torch.ones(1, 1))
    net.v.sum().backward()
    assert projection.weight.grad.item() == float(detach)


@pytest.mark.parametrize(
    "projection, shape",
    [
        (nn.Linear(4, 3, bias=False), (2, 5, 4)),
        (layer.WSLinear(4, 3), (3, 4)),
        (nn.Conv1d(4, 6, 3, padding=1, groups=2), (2, 4, 8)),
        (
            layer.Conv2d(4, 6, 3, stride=2, padding=2, dilation=2, groups=2),
            (2, 4, 9, 8),
        ),
        (layer.WSConv2d(2, 3, 3, bias=False), (3, 2, 6, 6)),
        (nn.Conv3d(2, 4, 2), (2, 2, 4, 5, 3)),
    ],
)
@pytest.mark.parametrize("pair", [layer.OTTTLIF, layer.DPETLIF])
def test_online_projection_gradients(projection, shape, pair):
    torch.manual_seed(830)
    projection = copy.deepcopy(projection).double()
    net = pair(projection, tau=4.0)
    ref = copy.deepcopy(projection)
    previous = torch.randn(shape, dtype=torch.float64)
    x = torch.randn_like(previous, requires_grad=True)
    with torch.no_grad():
        net(previous)
        old_v = ref(previous)
        decay = 0.75
        if pair is layer.DPETLIF:
            s = torch.sigmoid(4.0 * (old_v - 1.0))
            slope = (4.0 * s * (1.0 - s)).flatten(1).mean(1)
            decay = 0.75 * (1.0 - slope).reshape(-1, *([1] * (x.ndim - 1)))
        old_v -= (old_v >= 1.0).double()
    current = ref(x)
    h = 0.75 * old_v + current
    spike = net(x)
    torch.testing.assert_close(spike, (h >= 1.0).double())
    torch.testing.assert_close(net.v, h - spike)
    grad = torch.randn_like(spike)
    spike.backward(grad)
    with torch.no_grad():
        s = torch.sigmoid(4.0 * (h - 1.0))
        delta = grad * (4.0 * s * (1.0 - s))
    (expected_dx,) = torch.autograd.grad(current, x, delta)
    torch.testing.assert_close(x.grad, expected_dx)
    ref(x.detach() + decay * previous).backward(delta)
    if pair is layer.DPETLIF and ref.bias is not None:
        ref.bias.grad *= 1.0 + decay.mean()
    for p, expected in zip(projection.parameters(), ref.parameters(), strict=True):
        torch.testing.assert_close(p.grad, expected.grad)


@pytest.mark.parametrize("pair", [layer.OTTTLIF, layer.DPETLIF])
def test_frozen_projection_preserves_input_gradient(pair):
    conv = nn.Conv2d(2, 3, 3).requires_grad_(False)
    x = torch.randn(2, 2, 5, 4, requires_grad=True)
    net = pair(conv)
    net(x).sum().backward()
    ref = neuron.SLTTLIFNode(decay_input=False, v_reset=None)
    (expected,) = torch.autograd.grad(ref(conv(x)).sum(), x)
    torch.testing.assert_close(x.grad, expected)
    assert conv.weight.grad is None and conv.bias.grad is None


@pytest.mark.parametrize(
    "make_leaf",
    [
        neuron.SLTTLIFNode,
        lambda: layer.OTTTLIF(layer.WSLinear(3, 2)),
        lambda: layer.DPETLIF(nn.Linear(3, 2)),
        lambda: layer.DPETLIF(nn.Linear(3, 2, bias=False)),
    ],
)
@pytest.mark.parametrize("training", [True, False])
def test_online_leaf_uses_only_its_registered_states(make_leaf, training):
    leaf = make_leaf().train(training)
    x = torch.randn(4, 3)
    initial = tuple(leaf.memories())
    for step in (leaf.functional_forward, leaf.single_step_functional_forward):
        for wrong in (initial[:-1], initial + (None,)):
            with pytest.raises(ValueError, match="states"):
                step((x,), wrong)
        with pytest.raises(TypeError, match="state 'v'"):
            step((x,), (None, *initial[1:]))

    leaf.register_memory("aux", torch.tensor(1.0))
    aux = torch.tensor(2.0)
    states = (*initial, aux)
    outputs, updated = leaf.functional_forward((x,), states)
    assert len(updated) == len(states) and updated[-1] is aux
    torch.testing.assert_close(
        leaf.single_step_functional_forward((x,), states), (outputs, updated)
    )
    assert tuple(leaf.memories())[:-1] == initial
    assert leaf.aux.item() == 1
    resumed = (updated[0].double(), *updated[1:])
    torch.testing.assert_close(
        leaf.single_step_functional_forward((x,), resumed),
        leaf.functional_forward((x,), resumed),
    )
    torch.testing.assert_close(leaf(x), outputs[0])
    torch.testing.assert_close(tuple(leaf.memories())[:-1], updated[:-1])
    assert leaf.aux.item() == 1


def test_online_leaves_reject_indirect_stateful_children():
    class StatefulSurrogate(surrogate.Sigmoid):
        def __init__(self):
            super().__init__()
            self.hidden = nn.Sequential(neuron.IFNode())

        def forward(self, x):
            return self.hidden(x)

    with pytest.raises(TypeError, match="surrogate_function"):
        neuron.SLTTLIFNode(surrogate_function=StatefulSurrogate())
    with pytest.raises(TypeError, match="surrogate_function"):
        layer.OTTTLIF(nn.Linear(1, 1), surrogate_function=StatefulSurrogate())
    projection = nn.Linear(1, 1)
    projection.hidden = nn.Sequential(neuron.IFNode())
    with pytest.raises(TypeError, match="projection"):
        layer.DPETLIF(projection)


@pytest.mark.parametrize("pair", [layer.OTTTLIF, layer.DPETLIF])
def test_recurrent_online_pair_replays_feedback_and_traces(pair):
    torch.manual_seed(830)
    cell = pair(layer.Linear(3, 3), store_v_seq=True)
    net = layer.ElementWiseRecurrentContainer(cell, torch.add, step_mode="m")
    initial = tuple(base.extract_memories(net))
    x = torch.randn(4, 2, 3, requires_grad=True)
    (spikes,), updated = net.functional_forward((x,), initial)
    assert tuple(base.extract_memories(net)) == initial and cell.v_seq is None
    expected = net(x)
    torch.testing.assert_close(spikes, expected)
    torch.testing.assert_close(updated, tuple(base.extract_memories(net)))
    inputs = (x, *net.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(spikes.sum(), inputs),
        torch.autograd.grad(expected.sum(), inputs),
    )


def test_online_network_replay_preserves_hooks_and_voltage_history():
    cell = layer.DPETLIF(nn.Linear(1, 1, bias=False), store_v_seq=True)
    nn.init.ones_(cell.projection.weight)
    cell.register_forward_hook(lambda module, inputs, y: 2 * y)
    net = nn.Sequential(cell)
    x = torch.tensor([[1.125]], requires_grad=True)
    (spikes,), states = base.to_functional_forward(net)(
        (x,), tuple(base.extract_memories(net))
    )
    assert spikes.item() == 2 and cell.v_seq is None
    assert cell.trace is None
    out = memopt.checkpoint_module(net)(x)
    torch.testing.assert_close(out, spikes)
    torch.testing.assert_close(
        torch.autograd.grad(out.sum(), x), torch.autograd.grad(spikes.sum(), x)
    )
    torch.testing.assert_close(tuple(cell.memories()), states)
    assert cell.v_seq is None


@pytest.mark.parametrize("pair", [layer.OTTTLIF, layer.DPETLIF])
def test_explicit_steps_leave_caller_and_managed_state_unchanged(pair):
    net = pair(nn.Linear(3, 2), store_v_seq=True)
    step = base.to_functional_forward(net)
    initial = tuple(base.extract_memories(net))
    x = torch.randn(4, 3)
    (spike,), states = step((x,), initial)
    assert tuple(net.memories()) == initial and net.v_seq is None
    torch.testing.assert_close(spike, net(x))
    managed = tuple(net.memories())
    torch.testing.assert_close(managed, states)
    before = tuple(s.detach().clone() for s in states)
    next_x = torch.randn_like(x)
    (next_spike,), updated = step((next_x,), states)
    torch.testing.assert_close(states, before)
    assert all(a is b for a, b in zip(managed, net.memories(), strict=True))
    torch.testing.assert_close(net(next_x), next_spike)
    torch.testing.assert_close(tuple(net.memories()), updated)
    assert net.v_seq.shape == (2, 4, 2)
    reset_net(net)
    torch.testing.assert_close(states, before)


@pytest.mark.parametrize("pair", [layer.OTTTLIF, layer.DPETLIF])
@pytest.mark.parametrize("training", [True, False])
def test_online_layer_rejects_broadcastable_state_without_advancing(pair, training):
    net = pair(nn.Linear(3, 2))
    x = torch.randn(1, 3)
    net(x)
    net.train(training)
    snapshot = net.trace.clone()
    x.zero_()
    torch.testing.assert_close(net.trace, snapshot)
    with pytest.raises(ValueError, match="Trace shape"):
        net(torch.ones(4, 3))
    torch.testing.assert_close(net.trace, snapshot)
    net.v = torch.ones(1, 1)
    with pytest.raises(ValueError, match="shape"):
        net(torch.ones(1, 3))
    torch.testing.assert_close(net.trace, snapshot)


def test_ottt_rejects_unsupported_projections():
    class Nonlinear(nn.Linear):
        def forward(self, x):
            return super().forward(x).square()

    with pytest.raises(TypeError, match="Nonlinear"):
        layer.OTTTLIF(Nonlinear(2, 2))
    with pytest.raises(ValueError, match="step_mode"):
        layer.OTTTLIF(layer.Linear(2, 2, step_mode="m"))
    with pytest.raises(ValueError, match="padding_mode"):
        layer.OTTTLIF(nn.Conv2d(1, 1, 3, padding=1, padding_mode="reflect"))
    with pytest.raises(ValueError, match="padding"):
        layer.OTTTLIF(nn.Conv2d(1, 1, 3, padding="same"))


def test_dpet_matches_local_bptt_for_one_output_per_sample():
    torch.manual_seed(830)
    # For one output per sample the scalar projection is exact.
    projection = nn.Linear(3, 1, bias=False, dtype=torch.float64)
    net = layer.DPETLIF(
        projection,
        tau=3.0,
        v_threshold=1.25,
        surrogate_function=surrogate.Sigmoid(alpha=5.0),
    )
    ref = nn.Sequential(
        copy.deepcopy(projection),
        neuron.LIFNode(
            tau=3.0,
            v_threshold=1.25,
            decay_input=False,
            v_reset=None,
            surrogate_function=surrogate.Sigmoid(alpha=5.0),
            detach_reset=False,
        ),
    )
    for x in torch.randn(7, 4, 3, dtype=torch.float64) * 3:
        x.requires_grad_()
        y = net(x)
        expected = ref(x.detach())
        torch.testing.assert_close(y, expected)
        assert not net.phi_next.requires_grad
        assert not net.trace.requires_grad
    y.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(projection.weight.grad, ref[0].weight.grad)


def test_dpet_shared_inputs_keep_separate_postsynaptic_decay_and_bias_history():
    projection = nn.Linear(2, 1, dtype=torch.float64)
    with torch.no_grad():
        projection.weight.copy_(torch.tensor([[1.0, 0.0]]))
        projection.bias.zero_()
    left = layer.DPETLIF(projection)
    right = layer.DPETLIF(projection)
    right.v = torch.tensor([[-2.0], [2.0]], dtype=torch.float64)
    x = torch.eye(2, dtype=torch.float64, requires_grad=True)
    left(x)
    right(x)
    decay = 0.5 * (1.0 - 4.0 * math.exp(4) / (1 + math.exp(4)) ** 2)
    torch.testing.assert_close(left.phi_next, x.new_tensor([0.0, decay]))
    torch.testing.assert_close(right.phi_next, x.new_tensor([decay, 0.0]))
    zeros = torch.zeros_like(x)
    spike = left(zeros)
    right(zeros)
    torch.testing.assert_close(left.trace, x.new_tensor([[0.0, 0.0], [0.0, decay]]))
    torch.testing.assert_close(right.trace, x.new_tensor([[decay, 0.0], [0.0, 0.0]]))
    assert left.bias_trace.item() == pytest.approx(1.0 + decay / 2)
    left(zeros)
    assert left.bias_trace.item() == pytest.approx(1.0 + decay * (1.0 + decay / 2))
    spike.backward(x.new_tensor([[2.0], [-1.0]]) / (1.0 - 2.0 * decay))
    assert x.grad is None
    torch.testing.assert_close(projection.weight.grad, x.new_tensor([[0.0, -decay]]))
    assert projection.bias.grad.item() == pytest.approx(1.0 + decay / 2)


def test_dpet_checkpoint_commits_one_transition_and_one_batch_norm_update():
    torch.manual_seed(830)
    ref = nn.Sequential(layer.DPETLIF(nn.Linear(3, 4)), nn.BatchNorm1d(4))
    net = copy.deepcopy(ref)
    wrapped = memopt.checkpoint_module(net)
    for x in torch.randn(3, 5, 3) * 2:
        x.requires_grad_()
        actual = wrapped(x)
        expected = ref(x.detach())
        torch.testing.assert_close(actual, expected)
        error = torch.randn_like(actual)
        actual.backward(error)
        expected.backward(error)
        torch.testing.assert_close(tuple(net[0].memories()), tuple(ref[0].memories()))
        torch.testing.assert_close(net.state_dict(), ref.state_dict())
        for p, q in zip(net.parameters(), ref.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad)


def test_dpet_compiled_step_preserves_bias_and_extra_state():
    net = layer.DPETLIF(nn.Linear(3, 2))
    net.register_memory("aux", torch.tensor(7.0))
    ref = copy.deepcopy(net)
    compiled = torch.compile(net, backend="eager", fullgraph=True)
    for x in torch.randn(2, 4, 3):
        torch.testing.assert_close(compiled(x), ref(x))
        torch.testing.assert_close(tuple(net.memories()), tuple(ref.memories()))


def test_dpet_eval_only_advances_voltage():
    net = layer.DPETLIF(nn.Linear(3, 4))
    x = torch.ones(2, 3)
    net(x)
    history = tuple(net.memories())[1:]
    net.eval()
    net(x)
    assert all(a is b for a, b in zip(tuple(net.memories())[1:], history, strict=True))
    reset_net(net)
    net(x)
    assert tuple(net.memories())[1:] == (None, None, None)
    assert net.v.shape == (2, 4)


def test_dpet_requires_the_spiking_sigmoid_used_by_the_decay():
    with pytest.raises(TypeError, match="Sigmoid"):
        layer.DPETLIF(nn.Linear(2, 3), surrogate_function=surrogate.ATan())
    net = layer.DPETLIF(nn.Linear(2, 3))
    net.surrogate_function.set_spiking_mode(False)
    with pytest.raises(ValueError, match="spiking"):
        net(torch.ones(2, 2))


@pytest.mark.parametrize("training", [True, False])
def test_dpet_rejects_inconsistent_explicit_history(training):
    net = layer.DPETLIF(nn.Linear(3, 2))
    step = base.to_functional_forward(net)
    x = torch.ones(2, 3)
    _, (v, trace, phi, bias) = step((x,), tuple(net.memories()))
    net.train(training)
    for invalid in (
        (v, None, phi, bias),
        (v, 3.0, phi, bias),
        (v, trace, None, bias),
        (v, trace, phi, None),
        (v, trace, phi[:, None], bias),
        (v, trace, phi, bias.expand(2)),
    ):
        with pytest.raises(ValueError):
            step((x,), invalid)
    assert tuple(net.memories()) == (0.0, None, None, None)


@pytest.mark.parametrize("bias", [True, False])
def test_dpet_rejects_changes_to_projection_bias_layout(bias):
    projection = nn.Linear(3, 2, bias=bias)
    cell = layer.DPETLIF(projection)
    projection.bias = None if bias else nn.Parameter(torch.zeros(2))
    with pytest.raises(ValueError, match="bias"):
        cell(torch.ones(2, 3))


def test_dpet_resumes_explicit_traces_on_the_current_device():
    source = "cuda" if torch.cuda.is_available() else "cpu"
    net = layer.DPETLIF(nn.Linear(3, 2, dtype=torch.float64, device=source))
    x = torch.randn(4, 3)
    _, states = net.functional_forward(
        (x.to(net.projection.weight),), tuple(net.memories())
    )
    net.float().cpu()
    (spikes,), updated = net.functional_forward((x,), states)
    expected = 1 + states[2].to(x).mean() * states[3].to(x)
    torch.testing.assert_close(updated[3], expected)
    spikes.sum().backward()
    assert torch.isfinite(net.projection.bias.grad).all()


def test_dpet_reference_reduces_the_surrogate_input_in_float32():
    projection = nn.Linear(1, 1, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        projection.weight.fill_(1)
    net = layer.DPETLIF(projection)
    # Subtracting the threshold rounds to -1 before the Torch surrogate sees it.
    net(torch.tensor([[-1 / 256]], dtype=torch.bfloat16))
    slope = 4 * math.exp(4) / (1 + math.exp(4)) ** 2
    torch.testing.assert_close(net.phi_next, torch.tensor([0.5 * (1 - slope)]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_online_cuda_autocast_uses_the_same_pre_reset_threshold(dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    # The exact second charge is just below 1 but rounds to 1 in the input dtype.
    eps = torch.finfo(dtype).eps
    projection = nn.Linear(1, 1, bias=False, device="cuda")
    with torch.no_grad():
        projection.weight.fill_(1.0)
    sltt = neuron.SLTTLIFNode(decay_input=False, v_reset=None)
    ottt = layer.OTTTLIF(projection)
    dpet = layer.DPETLIF(projection)
    for value in (0.75 * eps, 1.0 - 0.5 * eps):
        x = torch.tensor([[value]], device="cuda", requires_grad=True)
        with torch.autocast("cuda", dtype=dtype):
            expected = sltt(projection(x))
            fixed = ottt(x)
            adaptive = dpet(x)
        for actual in (fixed, adaptive):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(dpet.v, sltt.v, atol=0, rtol=0)
        assert dpet.phi_next.dtype == torch.float32
        assert dpet.trace.dtype == x.dtype
    adaptive.sum().backward()
    assert torch.isfinite(projection.weight.grad).all()


def test_dpet_convolution_can_infer_bias_gradient_shape_on_meta():
    with torch.device("meta"):
        net = layer.DPETLIF(layer.WSConv2d(2, 4, 3))
        net(torch.empty(3, 2, 8, 8)).sum().backward()
    assert net.projection.bias.grad.shape == (4,)


def test_cifar100_clips_convolution_filters_independently_and_bias_as_one_vector():
    from spikingjelly.activation_based.examples.online_learning import _clip_gradients

    conv = nn.Conv2d(2, 2, 1)
    with torch.no_grad():
        conv.weight[:, :, 0, 0].copy_(torch.tensor([[3.0, 4.0], [1.0, 0.0]]))
        conv.bias.copy_(torch.tensor([3.0, 4.0]))
    conv.weight.grad = torch.tensor([[3.0, 4.0], [0.001, 0.0]]).view_as(conv.weight)
    conv.bias.grad = torch.tensor([0.0, 1.0])

    _clip_gradients(conv)
    torch.testing.assert_close(
        conv.weight.grad[:, :, 0, 0], torch.tensor([[0.024, 0.032], [0.001, 0.0]])
    )
    torch.testing.assert_close(conv.bias.grad, torch.tensor([0.0, 0.04]))


def test_ottt_spiking_vgg_applies_requested_dropout_rate():
    model = OTTTSpikingVGG(cfg=[4], num_classes=2, init_weights=False, drop_rate=0.25)
    dropouts = [m for m in model.features if isinstance(m, layer.Dropout)]
    assert len(dropouts) == 1
    assert dropouts[0].p == 0.25


@pytest.mark.parametrize("pair", [layer.OTTTLIF, layer.DPETLIF])
def test_ottt_vgg_plain_neurons_keep_separate_projections_and_legacy_keys(pair):
    torch.manual_seed(830)
    kwargs = dict(cfg=[4, "M", 512], v_threshold=0.2, num_classes=5, fc_hw=2)
    plain = OTTTSpikingVGG(
        **kwargs, spiking_neuron=neuron.SLTTLIFNode, decay_input=False, v_reset=None
    ).eval()
    paired = OTTTSpikingVGG(**kwargs, spiking_neuron=pair).eval()
    assert isinstance(plain.features[0], layer.WSConv2d)
    assert isinstance(plain.features[1], neuron.SLTTLIFNode)
    weights = {
        key.replace("features.0.", "features.0.projection.").replace(
            "features.4.", "features.3.projection."
        ): value
        for key, value in plain.state_dict().items()
    }
    paired.load_state_dict(weights, strict=True)
    for x in torch.randn(3, 2, 3, 8, 8):
        expected = plain(x)
        assert expected.count_nonzero()
        torch.testing.assert_close(paired(x), expected)
    with pytest.raises(ValueError, match="fc_hw"):
        OTTTSpikingVGG(**kwargs, light_classifier=False)


def test_fptt_does_not_silently_skip_parameters_missing_from_w_ra():
    model = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    with pytest.raises(IndexError):
        fptt_online_training(
            model,
            optimizer,
            x_seq=torch.ones(1, 1, 2),
            target_seq=torch.ones(1, 1, 1),
            f_loss_t=nn.functional.mse_loss,
            alpha=0.1,
            w_ra=[],
        )


def test_fptt_running_average_starts_from_independent_parameter_snapshots():
    model = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    snapshots = fptt_online_training_init_w_ra(optimizer)
    original = [snapshot.clone() for snapshot in snapshots]

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(1.0)

    for snapshot, expected, parameter in zip(snapshots, original, model.parameters()):
        assert snapshot.data_ptr() != parameter.data_ptr()
        torch.testing.assert_close(snapshot, expected)


@pytest.mark.parametrize("online", [True, False])
def test_online_training_matches_manual_updates(online):
    torch.manual_seed(780)
    net = nn.Sequential(
        layer.OTTTLIF(layer.WSLinear(4, 3)), layer.WSLinear(3, 2), neuron.LIFNode()
    )
    reference = copy.deepcopy(net)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
    x_seq = torch.rand(2, 3, 4)
    target_seq = torch.rand(2, 3, 2)

    for _ in range(2):
        expected_outputs, expected_losses = [], []
        reference_optimizer.zero_grad()
        for t in range(x_seq.shape[1]):
            output = reference(x_seq[:, t])
            loss = nn.functional.mse_loss(output, target_seq[:, t])
            loss.backward()
            expected_outputs.append(output.detach())
            expected_losses.append(loss.detach())
            detach_net(reference)
            if online:
                reference_optimizer.step()
                reference_optimizer.zero_grad()
        if not online:
            reference_optimizer.step()

        batch_loss, outputs = ottt_online_training(
            net, optimizer, x_seq, target_seq, nn.functional.mse_loss, online
        )
        torch.testing.assert_close(outputs, torch.stack(expected_outputs, dim=1))
        torch.testing.assert_close(batch_loss, torch.stack(expected_losses).sum())
        assert not outputs.requires_grad
        assert not batch_loss.requires_grad
        for actual, expected in zip(net.parameters(), reference.parameters()):
            torch.testing.assert_close(actual, expected)
        for actual, expected in zip(net.modules(), reference.modules()):
            if isinstance(actual, neuron.BaseNode):
                torch.testing.assert_close(actual.v, expected.v)
                assert actual.v.grad_fn is None
        reset_net(net)
        reset_net(reference)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("online", [False, True])
@pytest.mark.parametrize("rule", ["sltt", "ottt", "dpet"])
def test_online_linear_updates_match_two_step_derivation(dtype, online, rule):
    projection = nn.Linear(2, 1, dtype=dtype)
    with torch.no_grad():
        projection.weight.copy_(torch.tensor([[1.0, 0.0]]))
        projection.bias.zero_()
    if rule == "sltt":
        net = nn.Sequential(
            projection, neuron.SLTTLIFNode(decay_input=False, v_reset=None)
        )
    else:
        net = (layer.OTTTLIF if rule == "ottt" else layer.DPETLIF)(projection)
    optimizer = torch.optim.SGD(net.parameters(), lr=1.0)
    x = torch.zeros(2, 2, 2, dtype=dtype)
    x[:, 0] = torch.eye(2)
    x.requires_grad_()
    errors = torch.tensor([[[-1.0], [2.0]], [[0.0], [-1.0]]], dtype=dtype)
    loss, spikes = ottt_online_training(
        net, optimizer, x, errors, lambda y, error: (y * error).sum(), online
    )

    # Step one contributes (-1, 0) to dW and -1 to db. An immediate update
    # puts both samples exactly at threshold on step two, despite zero input.
    slope_at_zero = 4 * math.exp(4) / (1 + math.exp(4)) ** 2
    delta = errors[:, 1] * (1.0 if online else slope_at_zero)
    expected_weight = x.new_tensor([[2.0, 0.0]])
    bias_trace = 1.0
    if rule == "ottt":
        expected_weight -= 0.5 * delta.T
    elif rule == "dpet":
        decay = 0.5 * (1.0 - slope_at_zero)
        expected_weight[0, 1] -= decay * delta[1, 0]
        bias_trace += decay / 2
    torch.testing.assert_close(projection.weight, expected_weight)
    torch.testing.assert_close(projection.bias, 1.0 - bias_trace * delta.sum(dim=0))
    torch.testing.assert_close(spikes[:, 0], x.new_tensor([[1.0], [0.0]]))
    torch.testing.assert_close(spikes[:, 1], torch.full_like(delta, float(online)))
    assert loss.item() == (-1.0 + float(online))
    torch.testing.assert_close(x.grad[:, 0], x.new_tensor([[-1.0, 0.0], [0.0, 0.0]]))
    step_two_weight = x.new_tensor([[2.0 if online else 1.0, 0.0]])
    torch.testing.assert_close(x.grad[:, 1], delta @ step_two_weight)


@pytest.mark.parametrize("shape", [(2,), (1, 3), (2, 1), (2, 4), (2, 0)])
def test_online_training_rejects_mismatched_sequences_before_updating(shape):
    net = nn.Linear(3, 1)
    before = net.weight.detach().clone()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
    x = torch.randn(2, 0 if shape == (2, 0) else 3, 3)
    with pytest.raises(ValueError, match="B, T"):
        ottt_online_training(
            net, optimizer, x, torch.randn(*shape), nn.functional.mse_loss, True
        )
    torch.testing.assert_close(net.weight, before)


def test_online_training_requires_a_single_output_tensor():
    net = nn.GRU(2, 2, batch_first=True)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
    x = torch.randn(2, 2, 2)
    with pytest.raises(TypeError, match="one tensor"):
        ottt_online_training(net, optimizer, x, x, nn.functional.mse_loss, False)


def test_fptt_updates_parameters_and_running_average():
    # With a scalar parameter, averaging the squared differences also passes.
    model = nn.Linear(2, 1, bias=False).double()
    with torch.no_grad():
        model.weight.fill_(0.5)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    # zero_grad(set_to_none=False) clears .grad in place, which must not reach the
    # gradient snapshot FPTT keeps for the next step.
    optimizer.zero_grad = lambda set_to_none=True: torch.optim.SGD.zero_grad(
        optimizer, set_to_none=False
    )
    w_ra = fptt_online_training_init_w_ra(optimizer)
    x_seq = torch.tensor(
        [[[1.0, -0.5]], [[2.0, 1.0]], [[0.5, 1.0]]], dtype=torch.double
    )
    targets = torch.tensor([0.2, 0.8, -0.1], dtype=torch.double).reshape(3, 1, 1)
    weight = model.weight.detach().clone()
    average = weight.clone()
    previous_gradient = 0.0
    alpha = 0.3
    for t, (x, target) in enumerate(zip(x_seq, targets)):
        gradient = 2 * (x @ weight.T - target) * x
        gradient += alpha * (weight - average) - previous_gradient / 2
        weight -= 0.1 * gradient
        if t < 2:
            previous_gradient = 2 * (x @ weight.T - target) * x
            average = (average + weight) / 2 - previous_gradient / (2 * alpha)

    fptt_online_training(
        model, optimizer, x_seq, targets, nn.functional.mse_loss, alpha, w_ra
    )
    torch.testing.assert_close(model.weight, weight)
    torch.testing.assert_close(w_ra[0], average)


def test_fptt_preserves_frozen_parameter_and_running_average():
    model = nn.Sequential(
        nn.Linear(1, 1, bias=False), nn.Linear(1, 1, bias=False)
    ).double()
    with torch.no_grad():
        model[0].weight.fill_(0.5)
        model[1].weight.fill_(0.8)
    optimizer = torch.optim.SGD(
        [{"params": model[0].parameters()}, {"params": model[1].parameters()}], lr=0.1
    )
    averages = fptt_online_training_init_w_ra(optimizer)
    x = torch.tensor([1.0, 2.0, 0.5], dtype=torch.double).reshape(3, 1, 1)
    targets = torch.tensor([0.2, 0.8, -0.1], dtype=torch.double).reshape(3, 1, 1)
    fptt_online_training(
        model, optimizer, x, targets, nn.functional.mse_loss, 0.3, averages
    )
    model[0].requires_grad_(False)
    reference = copy.deepcopy(model)
    reference_optimizer = torch.optim.SGD(reference[1].parameters(), lr=0.1)
    reference_averages = [averages[1].clone()]
    frozen_snapshot = model[0].weight.detach().clone()
    trainable_snapshot = model[1].weight.detach().clone()
    average_snapshot = averages[0].clone()
    assert not torch.equal(frozen_snapshot, average_snapshot)
    for net, opt, state in [
        (reference, reference_optimizer, reference_averages),
        (model, optimizer, averages),
    ]:
        fptt_online_training(net, opt, x, targets, nn.functional.mse_loss, 0.3, state)
    torch.testing.assert_close(model[0].weight, frozen_snapshot, rtol=0, atol=0)
    torch.testing.assert_close(model[1].weight, reference[1].weight, rtol=0, atol=0)
    torch.testing.assert_close(averages[0], average_snapshot, rtol=0, atol=0)
    torch.testing.assert_close(averages[1], reference_averages[0], rtol=0, atol=0)
    assert model[0].weight.grad is None
    assert not torch.equal(model[1].weight, trainable_snapshot)


@pytest.mark.parametrize("bias", [False, True])
def test_online_dropconnect_reuses_mask_with_current_parameters(monkeypatch, bias):
    weight_mask = torch.tensor([[True, False, True], [False, True, False]])
    bias_mask = torch.tensor([False, True])
    draws = []

    def fixed_draw(tensor):
        draws.append(tensor.shape)
        mask = weight_mask if tensor.ndim == 3 else bias_mask
        return mask.to(tensor).expand_as(tensor) * 0.75

    monkeypatch.setattr(torch, "rand_like", fixed_draw)
    torch.manual_seed(830)
    model = layer.DropConnectLinear(
        3, 2, bias=bias, p=0.5, invariant=True, activation=None
    )
    with torch.no_grad():
        model.weight[0, 0] = 0
        if bias:
            model.bias[1] = 0
    reference = copy.deepcopy(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.05)
    x = torch.randn(4, 3, 3)
    targets = torch.randn(4, 3, 2)
    expected_loss = 0
    expected_outputs = []
    for t in range(3):
        reference_optimizer.zero_grad()
        output = nn.functional.linear(
            x[:, t],
            reference.weight * weight_mask,
            reference.bias * bias_mask if bias else None,
        )
        loss = nn.functional.mse_loss(output, targets[:, t])
        loss.backward()
        reference_optimizer.step()
        expected_loss = expected_loss + loss.detach()
        expected_outputs.append(output.detach())

    actual_loss, actual_outputs = ottt_online_training(
        model, optimizer, x, targets, nn.functional.mse_loss, online=True
    )
    torch.testing.assert_close(actual_loss, expected_loss)
    torch.testing.assert_close(actual_outputs, torch.stack(expected_outputs, dim=1))
    torch.testing.assert_close(model.weight, reference.weight)
    if bias:
        torch.testing.assert_close(model.bias, reference.bias)
    assert model.weight[0, 0] != 0
    assert len(draws) == (2 if bias else 1)
    reset_net(model)
    model(x[:, 0])
    assert len(draws) == (4 if bias else 2)


def test_fptt_auxiliary_forward_starts_from_incoming_state():
    model = nn.Sequential(
        layer.Delay(delay_steps=1, step_mode="s"),
        nn.Linear(1, 1, bias=False),
    )
    with torch.no_grad():
        model[1].weight.fill_(1.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.25)
    w_ra = fptt_online_training_init_w_ra(optimizer)
    x = torch.tensor([1.0, 0.0, 0.0]).reshape(3, 1, 1)
    outputs = []

    def loss_fn(y, target):
        outputs.append(y.item())
        return nn.functional.mse_loss(y, target)

    fptt_online_training(
        model, optimizer, x, torch.zeros_like(x), loss_fn, alpha=1.0, w_ra=w_ra
    )
    assert outputs == [0.0, 0.0, 1.0, 0.5, 0.0]
    assert model[1].weight.item() == pytest.approx(0.5625)

    # The same Delay replayed alone returns a value that depends on no parameter,
    # so backward is skipped and the parameter the model never uses contributes a
    # zero gradient: only the regularization term updates it, 2.0 - 0.1 * (0.1 *
    # (2.0 - 1.0)) and then 1.99 - 0.1 * (0.1 * (1.99 - 1.495)), while the running
    # average becomes (1.0 + 1.99) / 2.
    reset_net(model[0])
    unused = nn.Parameter(torch.ones(1))
    optimizer = torch.optim.SGD([unused], lr=0.1)
    w_ra = fptt_online_training_init_w_ra(optimizer)
    with torch.no_grad():
        unused.fill_(2.0)
    fptt_online_training(
        model[0],
        optimizer,
        x[:2],
        torch.zeros_like(x[:2]),
        nn.functional.mse_loss,
        alpha=0.1,
        w_ra=w_ra,
    )
    assert unused.item() == pytest.approx(1.98505)
    assert w_ra[0].item() == pytest.approx(1.495)


@pytest.mark.parametrize("fail_replay", [False, True])
def test_fptt_only_commits_main_voltage_history_and_queue(fail_replay):
    cell = layer.DPETLIF(nn.Linear(2, 2), store_v_seq=True)
    delay = layer.Delay(delay_steps=1)
    net = nn.Sequential(delay, cell, nn.Linear(2, 1))
    optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
    averages = fptt_online_training_init_w_ra(optimizer)
    x = torch.randn(3, 2, 2)
    main_voltage = None

    def loss(y, target):
        nonlocal main_voltage
        if main_voltage is None:
            main_voltage = cell.v.detach().clone()
        elif fail_replay:
            raise RuntimeError("auxiliary loss failed")
        return nn.functional.mse_loss(y, target)

    targets = torch.zeros(3, 2, 1)
    if fail_replay:
        with pytest.raises(RuntimeError, match="auxiliary loss failed"):
            fptt_online_training(net, optimizer, x, targets, loss, 0.1, averages)
        torch.testing.assert_close(cell.v, main_voltage)
        assert not cell.v.requires_grad
    else:
        fptt_online_training(net, optimizer, x, targets, loss, 0.1, averages)
    steps = 1 if fail_replay else len(x)
    torch.testing.assert_close(delay.queue[0], x[steps - 1])
    assert len(cell.v_seq) == steps
    torch.testing.assert_close(cell.v_seq[0], main_voltage)


def test_fptt_accepts_a_state_still_in_the_callers_graph():
    model = nn.Sequential(nn.Linear(2, 2), neuron.IFNode(step_mode="s"))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    model(torch.rand(1, 2))  # leaves a non-leaf membrane potential behind
    w_ra = fptt_online_training_init_w_ra(optimizer)
    x = torch.rand(2, 1, 2)
    fptt_online_training(
        model,
        optimizer,
        x,
        torch.zeros(2, 1, 2),
        nn.functional.mse_loss,
        alpha=0.1,
        w_ra=w_ra,
    )


def test_fptt_auxiliary_forward_reuses_the_sequence_dropout_mask(monkeypatch):
    model = nn.Sequential(nn.Linear(4, 4), layer.Dropout(0.5, step_mode="s"))
    masks = []
    create = layer.Dropout.create_mask

    def counting_create(self, x):
        masks.append(create(self, x))
        return masks[-1]

    monkeypatch.setattr(layer.Dropout, "create_mask", counting_create)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    w_ra = fptt_online_training_init_w_ra(optimizer)
    x = torch.rand(3, 1, 4)
    fptt_online_training(
        model,
        optimizer,
        x,
        torch.zeros(3, 1, 4),
        nn.functional.mse_loss,
        alpha=0.1,
        w_ra=w_ra,
    )
    assert len(masks) == 1


def test_fptt_reuses_invariant_dropconnect_masks_on_first_replay():
    torch.manual_seed(93)
    model = layer.DropConnectLinear(4, 4, invariant=True, activation=None)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    w_ra = fptt_online_training_init_w_ra(optimizer)
    x = torch.randn(2, 3, 4)
    masks = []

    def loss(y, target):
        masks.append((model.weight_mask, model.bias_mask))
        return nn.functional.mse_loss(y, target)

    fptt_online_training(model, optimizer, x, torch.zeros_like(x), loss, 0.1, w_ra)
    main, replay, next_step = masks
    torch.testing.assert_close(replay, main)
    torch.testing.assert_close(next_step, main)

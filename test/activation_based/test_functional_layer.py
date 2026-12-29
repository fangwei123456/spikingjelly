import copy
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from spikingjelly.activation_based import base, functional, layer, memopt, neuron


def test_delay_step_matches_sequence_delay_and_gradients():
    x_seq = torch.randn(5, 2, 3, requires_grad=True)
    queue = ()
    outputs = []
    for x in x_seq:
        y, queue = functional.delay_step(x, queue, delay_steps=2)
        outputs.append(y)
    y_seq = torch.stack(outputs)
    y_seq.sum().backward()

    x_ref = x_seq.detach().clone().requires_grad_()
    functional.delay(x_ref, 2).sum().backward()

    assert torch.allclose(y_seq, functional.delay(x_seq.detach(), 2))
    assert torch.allclose(x_seq.grad, x_ref.grad)
    assert torch.equal(queue[0], x_seq[-2])
    assert torch.equal(queue[1], x_seq[-1])


def test_delay_step_does_not_mutate_queue():
    x = torch.randn(2, 3)
    queue = (torch.randn(2, 3), torch.randn(2, 3))
    snapshot = tuple(item.clone() for item in queue)

    y, queue_next = functional.delay_step(x, queue, delay_steps=2)

    assert y is queue[0]
    assert queue_next[0] is queue[1]
    assert queue_next[1] is x
    for actual, expected in zip(queue, snapshot):
        assert torch.equal(actual, expected)


def test_delay_step_rejects_negative_delay():
    with pytest.raises(ValueError, match="non-negative integer"):
        functional.delay_step(torch.randn(2, 3), (), -1)


def test_delay_module_keeps_public_queue_list():
    x0 = torch.randn(2, 3)
    x1 = torch.randn(2, 3)
    module = layer.Delay(delay_steps=1)
    queue = module.queue

    y0 = module(x0)
    y1 = module(x1)

    assert module.queue is queue
    assert torch.equal(y0, torch.zeros_like(x0))
    assert y1 is x0
    assert module.queue == [x1]


@pytest.mark.parametrize("learnable", [False, True])
def test_synapse_filter_step_matches_module_and_gradients(learnable):
    x = torch.rand(2, 3)
    state = torch.rand(2, 3)
    tau = 3.5

    module = layer.SynapseFilter(tau=tau, learnable=learnable)
    x_module = x.clone().requires_grad_()
    state_module = state.clone().requires_grad_()
    module.out_i = state_module
    module(x_module).sum().backward()

    x_functional = x.clone().requires_grad_()
    state_functional = state.clone().requires_grad_()
    if learnable:
        w = torch.tensor(-math.log(tau - 1.0), requires_grad=True)
        reciprocal_tau = w.sigmoid()
    else:
        w = None
        reciprocal_tau = 1.0 / tau
    output = functional.synapse_filter_step(
        x_functional, state_functional, reciprocal_tau
    )
    output.sum().backward()

    assert torch.allclose(output, module.out_i)
    assert torch.allclose(x_functional.grad, x_module.grad)
    assert torch.allclose(state_functional.grad, state_module.grad)
    if learnable:
        assert torch.allclose(w.grad, module.w.grad)


def test_synapse_filter_step_does_not_mutate_state():
    x = torch.rand(2, 3)
    state = torch.rand(2, 3)
    x_before = x.clone()
    state_before = state.clone()

    functional.synapse_filter_step(x, state, 0.25)

    assert torch.equal(x, x_before)
    assert torch.equal(state, state_before)


def test_neunorm_step_matches_module():
    in_spikes = torch.randn(2, 3, 4, 5)
    state = torch.randn(2, 1, 4, 5)
    module = layer.NeuNorm(3, 4, 5)
    module.x = state.clone()

    output, state_next = functional.neunorm_step(
        in_spikes,
        state,
        module.w,
        module.k0,
        module.k1,
    )
    module_output = module(in_spikes)
    expected_state = module.k0 * state + module.k1 * in_spikes.sum(dim=1, keepdim=True)

    torch.testing.assert_close(output, module_output)
    torch.testing.assert_close(state_next, module.x)
    torch.testing.assert_close(state_next, expected_state)
    torch.testing.assert_close(output, in_spikes - module.w * expected_state)


@pytest.mark.parametrize("step_mode", ["s", "m"])
def test_neunorm_materializes_channel_shared_state(step_mode):
    module = layer.NeuNorm(3, 4, 5, step_mode=step_mode)
    x = torch.randn(2, 3, 4, 5)
    output = module(x if step_mode == "s" else x.unsqueeze(0))

    assert output.shape == (x.shape if step_mode == "s" else (1, *x.shape))
    assert module.x.shape == (2, 1, 4, 5)


@pytest.mark.parametrize(
    ("spiking_type", "torch_type", "shape"),
    [
        (layer.BatchNorm1d, nn.BatchNorm1d, (3, 2, 4)),
        (layer.BatchNorm2d, nn.BatchNorm2d, (3, 2, 4, 5, 6)),
        (layer.BatchNorm3d, nn.BatchNorm3d, (3, 2, 4, 2, 3, 5)),
    ],
)
def test_multistep_batch_norm_matches_flattened_torch(spiking_type, torch_type, shape):
    spiking_bn = spiking_type(4, step_mode="m").eval()
    torch_bn = torch_type(4).eval()
    torch_bn.load_state_dict(spiking_bn.state_dict())
    x_seq = torch.randn(shape)

    actual = spiking_bn(x_seq)
    expected = torch_bn(x_seq.flatten(0, 1)).view_as(actual)

    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("bn_type", "torch_type", "shape"),
    [
        (layer.ThresholdDependentBatchNorm1d, nn.BatchNorm1d, (3, 2, 4)),
        (layer.ThresholdDependentBatchNorm2d, nn.BatchNorm2d, (3, 2, 4, 5, 6)),
        (
            layer.ThresholdDependentBatchNorm3d,
            nn.BatchNorm3d,
            (3, 2, 4, 2, 3, 5),
        ),
    ],
)
def test_threshold_dependent_batch_norm_uses_threshold_scaled_affine_weight(
    bn_type, torch_type, shape
):
    alpha = 0.5
    v_th = 1.5
    module = bn_type(alpha=alpha, v_th=v_th, num_features=4).eval()
    x_seq = torch.randn(shape)
    reference = torch_type(4).eval()
    with torch.no_grad():
        reference.weight.fill_(alpha * v_th)

    output = module(x_seq)
    expected = reference(x_seq.flatten(0, 1)).view_as(output)

    assert output.shape == x_seq.shape
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize(
    ("bn_type", "torch_type", "shape"),
    [
        (layer.TemporalEffectiveBatchNorm1d, nn.BatchNorm1d, (3, 2, 4)),
        (layer.TemporalEffectiveBatchNorm2d, nn.BatchNorm2d, (3, 2, 4, 5, 6)),
        (
            layer.TemporalEffectiveBatchNorm3d,
            nn.BatchNorm3d,
            (3, 2, 4, 2, 3, 5),
        ),
    ],
)
def test_temporal_effective_batch_norm_applies_per_step_scale(
    bn_type, torch_type, shape
):
    module = bn_type(3, num_features=4).eval()
    with torch.no_grad():
        module.scale.copy_(torch.tensor([1.0, 2.0, 3.0]))
    x_seq = torch.randn(shape)
    unscaled = torch_type(4).eval()(x_seq.flatten(0, 1)).view_as(x_seq)
    scale_shape = (3,) + (1,) * (x_seq.ndim - 1)

    torch.testing.assert_close(module(x_seq), unscaled * module.scale.view(scale_shape))


@pytest.mark.parametrize(
    ("bn_type", "shape"),
    [
        (layer.BatchNormThroughTime1d, (3, 2, 4)),
        (layer.BatchNormThroughTime2d, (3, 2, 4, 5, 6)),
        (layer.BatchNormThroughTime3d, (3, 2, 4, 2, 3, 5)),
    ],
)
def test_batch_norm_through_time_uses_independent_step_modules_and_resets(
    bn_type, shape
):
    module = bn_type(3, 4, eps=0.0, step_mode="m").eval()
    with torch.no_grad():
        for index, bn in enumerate(module.bn_list, start=1):
            bn.weight.fill_(index)
    x_seq = torch.randn(shape)
    expected = torch.stack([index * x for index, x in enumerate(x_seq, 1)])

    torch.testing.assert_close(module(x_seq), expected)
    module.reset()
    torch.testing.assert_close(module(x_seq), expected)


@pytest.mark.parametrize("step_mode", ["s", "m"])
def test_batch_norm_through_time_rejects_more_than_t_steps_without_reset(step_mode):
    module = layer.BatchNormThroughTime1d(2, 4, step_mode=step_mode)
    x_seq = torch.randn(2, 3, 4)
    if step_mode == "s":
        for x in x_seq:
            module(x)
    else:
        module(x_seq)

    next_step = x_seq[0] if step_mode == "s" else x_seq
    with pytest.raises(ValueError, match="T=2"):
        module(next_step)
    module.reset()
    module(next_step)


def test_multistep_and_seq_to_ann_containers_match_their_execution_models():
    linear = nn.Linear(4, 3)
    x_seq = torch.randn(5, 2, 4)
    loop_container = layer.MultiStepContainer(linear)
    batch_container = layer.SeqToANNContainer(linear)
    expected = torch.stack([linear(x) for x in x_seq])

    torch.testing.assert_close(loop_container(x_seq), expected)
    torch.testing.assert_close(batch_container(x_seq), expected)


def test_multistep_container_checks_mode_through_plain_blocks():
    block = nn.Sequential(layer.Flatten(step_mode="m"))
    with pytest.raises(ValueError, match="Flatten.step_mode"):
        layer.MultiStepContainer(block)
    functional.set_step_mode(block, "s")
    net = layer.MultiStepContainer(block)
    functional.set_step_mode(net, "m")
    x = torch.randn(3, 2, 4, 5)
    torch.testing.assert_close(net(x), x.flatten(2))


@pytest.mark.parametrize(
    "wrapper",
    [
        layer.MultiStepContainer,
        layer.SeqToANNContainer,
        layer.TLastMultiStepContainer,
        layer.TLastSeqToANNContainer,
    ],
)
def test_multistep_only_wrappers_cannot_process_one_step_as_a_sequence(wrapper):
    child = layer.Linear(2, 2)
    block = nn.Sequential(wrapper(child))
    with pytest.raises(ValueError, match="step_mode"):
        layer.StepModeContainer(True, "s", block)
    functional.set_step_mode(block, "m")
    assert child.step_mode == "s"
    with pytest.raises(ValueError, match="step_mode"):
        functional.set_step_mode(block, "s")


def test_recurrent_body_rejects_multistep_only_neuron():
    with pytest.raises(ValueError, match="step_mode"):
        layer.ElementWiseRecurrentContainer(neuron.NonSpikingIFNode(), torch.add)


def test_elementwise_recurrent_container_accumulates_and_reset_clears_state():
    module = layer.ElementWiseRecurrentContainer(
        nn.Identity(), lambda previous, current: previous + current, step_mode="m"
    )
    x_seq = torch.tensor([[1.0], [2.0], [3.0]])

    assert torch.equal(module(x_seq), torch.tensor([[1.0], [3.0], [6.0]]))
    functional.reset_net(module)
    assert torch.equal(module(x_seq), torch.tensor([[1.0], [3.0], [6.0]]))


@pytest.mark.parametrize(
    "container_factory",
    [
        lambda sub_module: layer.LinearRecurrentContainer(sub_module, 3, 3),
        lambda sub_module: layer.ElementWiseRecurrentContainer(sub_module, torch.add),
    ],
)
def test_recurrent_containers_expose_wrapped_neuron_v_seq_in_multi_step_mode(
    container_factory,
):
    container = container_factory(neuron.LIFNode(store_v_seq=True))
    functional.set_step_mode(container, "m")
    reference = copy.deepcopy(container)
    functional.set_step_mode(reference, "s")
    x_seq = torch.rand(5, 2, 3) + 0.5

    y_seq = container(x_seq)
    expected_y_steps = []
    expected_v_steps = []
    for x in x_seq:
        expected_y_steps.append(reference(x))
        expected_v_steps.append(reference.sub_module.v)

    inner = container.sub_module
    assert inner.step_mode == "s"
    assert inner.v_seq.shape == x_seq.shape
    torch.testing.assert_close(y_seq, torch.stack(expected_y_steps))
    torch.testing.assert_close(inner.v_seq, torch.stack(expected_v_steps))
    torch.testing.assert_close(inner.v_seq[-1], inner.v)

    functional.reset_net(container)
    assert inner.v_seq is None


def test_recurrent_explicit_replay_includes_body_and_feedback_states():
    class Feedback(nn.Module):
        def __init__(self):
            super().__init__()
            self.filter = neuron.IFNode()

        def forward(self, previous, current):
            return self.filter(previous) + current

        def functional_forward(self, inputs, states):
            previous, current = inputs
            (feedback,), states = self.filter.functional_forward((previous,), states)
            return (feedback + current,), states

    net = layer.ElementWiseRecurrentContainer(neuron.IFNode(), Feedback())
    assert list(dict(base.named_memories(net))) == [
        "y",
        "sub_module.v",
        "element_wise_function.filter.v",
    ]
    initial = tuple(base.extract_memories(net))
    step = net.functional_forward
    x = torch.tensor([[0.625]])
    for _ in range(2):
        (out,), states = step((x,), initial)
        torch.testing.assert_close(out, torch.zeros_like(x))
        torch.testing.assert_close(states[1], x)
        assert tuple(base.extract_memories(net)) == initial

    functional.set_step_mode(net, "m")
    assert net.sub_module.step_mode == net.element_wise_function.filter.step_mode == "s"
    seq = x.expand(4, 1, 1).requires_grad_()
    (out,), states = step((seq,), initial)
    torch.testing.assert_close(out.flatten(), torch.tensor([0.0, 1.0, 1.0, 1.0]))
    torch.testing.assert_close(net(seq), out)
    torch.testing.assert_close(tuple(base.extract_memories(net)), states)
    functional.detach_net(net)
    assert all(not t.requires_grad for t in base.memories(net))
    net.reset()
    assert net.y is None and isinstance(net.sub_module.v, torch.Tensor)
    functional.reset_net(net)
    assert tuple(base.extract_memories(net)) == initial


def test_nested_recurrent_explicit_transition_preserves_both_feedback_paths(
    monkeypatch,
):
    class Feedback(base.MemoryModule):
        def __init__(self):
            super().__init__()
            self.register_memory("z", 0.0)

        def single_step_functional_forward(self, inputs, states, **kwargs):
            previous, x = inputs
            (z,) = states
            z = 0.5 * z + 0.125 * x
            return (previous + x + z,), (z,)

    inner = layer.ElementWiseRecurrentContainer(neuron.IFNode(), Feedback())
    net = layer.ElementWiseRecurrentContainer(inner, Feedback(), step_mode="m")
    assert list(dict(base.named_memories(net))) == [
        "y",
        "sub_module.y",
        "sub_module.sub_module.v",
        "sub_module.element_wise_function.z",
        "element_wise_function.z",
    ]
    x = torch.tensor([0.625, 0.625, -1.25, 0.5, -0.25]).reshape(5, 1, 1)
    x.requires_grad_()
    initial = tuple(torch.full_like(x[0], i / 20, requires_grad=True) for i in range(5))
    base.load_memories(net, list(initial))
    expected = net(x)
    saved = tuple(base.extract_memories(net))
    net.reset()
    assert net.y is None and inner.y is saved[1]
    with pytest.raises(ValueError):
        net.functional_forward((x,), initial[:-1])

    def fail(*args, **kwargs):
        pytest.fail("native transition must not bind memories or rescan the model")

    with monkeypatch.context() as patch:
        for name in (
            "to_functional_forward",
            "_temporary_memories",
            "named_memories",
            "extract_memories",
        ):
            patch.setattr(base, name, fail)
        patch.setattr(inner, "forward", fail)
        (a,), middle = net.functional_forward((x[:2],), initial)
        (b,), final = net.functional_forward((x[2:],), middle)
    actual = torch.cat((a, b))
    torch.testing.assert_close((actual, final), (expected, saved), rtol=0, atol=0)
    assert net.y is None and all(
        a is b for a, b in zip(base.memories(inner), saved[1:4])
    )
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), (x, *initial)),
        torch.autograd.grad(expected.sum(), (x, *initial)),
    )


def test_recurrent_rejects_hidden_state_without_explicit_transition():
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.node = neuron.IFNode()

        def forward(self, x):
            return self.node(x)

    with pytest.raises(TypeError, match="functional_forward"):
        layer.ElementWiseRecurrentContainer(Block(), torch.add)
    node = neuron.IFNode()
    with pytest.raises(ValueError, match="share"):
        layer.ElementWiseRecurrentContainer(node, node)


@pytest.mark.parametrize("slot", ["body", "combine", "activation"])
def test_single_step_slots_reject_changed_mode_before_updating_state(slot):
    child = neuron.IFNode()
    if slot == "body":
        net = layer.LinearRecurrentContainer(child, 1, 1, step_mode="m")
    elif slot == "combine":
        net = layer.ElementWiseRecurrentContainer(nn.Identity(), child, step_mode="m")
    else:
        net = layer.DropConnectLinear(1, 1, activation=child, step_mode="m")
    child.step_mode = "m"
    initial = tuple(base.extract_memories(net))
    x = torch.full((2, 2, 1), 0.625)
    with pytest.raises(ValueError, match="step_mode"):
        net(x)
    with pytest.raises(ValueError, match="step_mode"):
        net.functional_forward((x,), initial)
    assert tuple(base.extract_memories(net)) == initial


def test_recurrent_sequence_keeps_queue_as_one_slot_across_chunks():
    body = nn.Sequential(
        nn.Linear(2, 2), nn.Sequential(layer.Delay(2), neuron.IFNode())
    )
    net = layer.ElementWiseRecurrentContainer(body, torch.add, step_mode="m")
    initial = tuple(base.extract_memories(net))
    assert initial == (None, [], 0.0)
    x = torch.randn(5, 3, 2, requires_grad=True)
    (head,), state = net.functional_forward((x[:1],), initial)
    (tail,), final = net.functional_forward((x[1:],), state)
    assert len(state[1]) == 1 and len(final[1]) == 2
    assert tuple(base.extract_memories(net)) == initial
    expected = net(x)
    actual = torch.cat((head, tail))
    torch.testing.assert_close(
        (actual, final), (expected, tuple(base.extract_memories(net)))
    )
    args = (x, *net.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), args),
        torch.autograd.grad(expected.sum(), args),
    )


@pytest.mark.parametrize("wrapped", [False, True])
def test_recurrent_inplace_activation_does_not_mutate_incoming_delay_queue(wrapped):
    relu = nn.ReLU()
    activation = (
        layer.StepModeContainer(False, "s", nn.Sequential(relu)) if wrapped else relu
    )
    body = nn.Sequential(layer.Delay(1), activation)
    net = layer.ElementWiseRecurrentContainer(body, torch.add)
    relu.inplace = True
    history = torch.tensor([[-1.0, 0.5]], requires_grad=True)
    (out,), _ = net.functional_forward((torch.ones_like(history),), (None, [history]))
    torch.testing.assert_close(history, torch.tensor([[-1.0, 0.5]]))
    torch.testing.assert_close(out, torch.tensor([[0.0, 0.5]]))
    (grad,) = torch.autograd.grad(out.sum(), history)
    torch.testing.assert_close(grad, torch.tensor([[0.0, 1.0]]))


def test_stateless_child_uses_normal_call_even_with_unrelated_functional_method():
    class Scale(nn.Module):
        def forward(self, x):
            return 2 * x

        def functional_forward(self, inputs, states):
            return inputs, states

    net = layer.ElementWiseRecurrentContainer(Scale(), torch.add)
    x = torch.ones(2)
    (out,), (y,) = net.functional_forward((x,), (None,))
    torch.testing.assert_close(out, net(x))
    torch.testing.assert_close(y, net.y)


def test_zero_slot_child_still_uses_its_explicit_transition():
    class ZeroSlot(base.MemoryModule):
        def single_step_functional_forward(self, inputs, states):
            return (inputs[0] + 1,), states

    class Body(nn.Module):
        def __init__(self):
            super().__init__()
            self.op = ZeroSlot()

        def forward(self, x):
            return self.op(x)

        def functional_forward(self, inputs, states):
            return self.op.functional_forward(inputs, states)

    net = layer.ElementWiseRecurrentContainer(Body(), torch.add)
    net.sub_module.register_forward_hook(lambda m, args, out: 2 * out)
    x = torch.ones(2)
    (out,), _ = net.functional_forward((x,), (None,))
    torch.testing.assert_close(out, x + 1)
    torch.testing.assert_close(net(x), 2 * (x + 1))


def test_recurrent_rejects_sequential_with_custom_stateful_forward():
    body = nn.Sequential(neuron.IFNode())
    body.forward = lambda x: 2 * body[0](x)
    with pytest.raises(TypeError, match="functional_forward"):
        layer.ElementWiseRecurrentContainer(body, torch.add)


@pytest.mark.parametrize("mode", ["s", "m"])
def test_temporal_wrappers_reject_extra_arguments(mode):
    for net in (
        layer.ElementWiseRecurrentContainer(neuron.IFNode(), torch.add, mode),
        layer.DropConnectLinear(2, 2, step_mode=mode),
    ):
        x = torch.ones(1, 2) if mode == "s" else torch.ones(3, 1, 2)
        states = tuple(base.extract_memories(net))
        with pytest.raises(TypeError, match="attention_mask"):
            net.functional_forward((x,), states, attention_mask=None)
        with pytest.raises(ValueError):
            net.functional_forward((x, x), states)


def test_recurrent_body_reports_multiple_outputs():
    class TwoOutputs(base.MemoryModule):
        def single_step_functional_forward(self, inputs, states):
            (x,) = inputs
            return (x, x), states

    net = layer.ElementWiseRecurrentContainer(TwoOutputs(), torch.add)
    with pytest.raises(ValueError, match="TwoOutputs.*one output"):
        net.functional_forward((torch.ones(1, 2),), tuple(base.extract_memories(net)))


def test_recurrent_errors_do_not_broadcast_or_leak_explicit_states():
    net = layer.ElementWiseRecurrentContainer(
        neuron.IFNode(store_v_seq=True), torch.add
    )
    net(torch.full((2, 1), 0.5))
    with pytest.raises(ValueError, match="reset_net"):
        net(torch.ones(1, 1))
    functional.set_step_mode(net, "m")
    saved = tuple(base.extract_memories(net))
    trace = net.sub_module.v_seq

    def fail_after_first_step(module, inputs):
        if inputs[0].min() > 1:
            raise RuntimeError("interrupted sequence")

    net.sub_module.register_forward_pre_hook(fail_after_first_step)
    with pytest.raises(RuntimeError, match="interrupted sequence"):
        base.to_functional_forward(net)(
            (torch.tensor([[[1.0]], [[2.0]]]),), (None, 0.0)
        )
    assert all(a is b for a, b in zip(saved, base.memories(net)))
    assert net.sub_module.v_seq is trace

    with pytest.raises(ValueError, match="feedback shape"):
        layer.LinearRecurrentContainer(nn.Identity(), 4, 2)(torch.rand(2, 4))
    with pytest.raises(ValueError, match="step_mode"):
        layer.ElementWiseRecurrentContainer(
            nn.Sequential(neuron.IFNode(step_mode="m")), torch.add
        )
    with pytest.raises(ValueError, match="out_features"):
        layer.LinearRecurrentContainer(nn.Identity(), 3, 0)
    with pytest.raises(ValueError, match="non-empty time"):
        net(torch.empty(0, 2, 1))


@pytest.mark.parametrize("chunks", [1, 2])
def test_recurrent_checkpoint_matches_packed_linear_and_preserves_gradients(chunks):
    torch.manual_seed(12)
    net = layer.LinearRecurrentContainer(
        nn.Sequential(nn.Linear(4, 2), neuron.IFNode()), 4, 2, step_mode="m"
    )
    assert list(dict(net.named_parameters())) == [
        "rc.weight",
        "rc.bias",
        "sub_module.0.weight",
        "sub_module.0.bias",
    ]
    reference = copy.deepcopy(net)
    x = (torch.randn(6, 3, 4) * 5).requires_grad_()
    previous = x.new_zeros(3, 2)
    expected = []
    for current in x:
        drive = reference.rc(torch.cat((current, previous), dim=-1))
        previous = reference.sub_module(drive)
        expected.append(previous)
    expected = torch.stack(expected)
    assert expected.count_nonzero() > 0

    wrapped = memopt.checkpoint_module(net, chunks=chunks)
    actual = wrapped(x)
    saved = tuple(base.extract_memories(net))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(saved, (previous, reference.sub_module[1].v))
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum() + saved[1].sum(), (x, *net.parameters())),
        torch.autograd.grad(
            expected.sum() + reference.sub_module[1].v.sum(),
            (x, *reference.parameters()),
        ),
    )
    assert all(a is b for a, b in zip(saved, base.memories(net)))


def test_recurrent_argument_order():
    def combine(previous, current):
        return current[:, :2] - previous

    net = layer.ElementWiseRecurrentContainer(nn.Identity(), combine, step_mode="m")
    x = torch.tensor([[[3.0, 4.0]], [[4.0, 8.0]]])
    torch.testing.assert_close(net(x), torch.tensor([[[3.0, 4.0]], [[1.0, 4.0]]]))
    net.double()
    assert net.y.dtype == torch.float64


def test_drop_connect_p_zero_keeps_connections_when_sampler_returns_zero(monkeypatch):
    monkeypatch.setattr(torch, "rand_like", torch.zeros_like)
    module = layer.DropConnectLinear(3, 2, p=0.0, activation=None).train()
    x = torch.randn(4, 3)

    torch.testing.assert_close(module(x), F.linear(x, module.weight, module.bias))


def test_voting_layer_averages_fixed_size_groups_in_both_step_modes():
    x = torch.tensor([[1.0, 3.0, 2.0, 6.0]])
    expected = torch.tensor([[2.0, 4.0]])

    assert torch.equal(layer.VotingLayer(2)(x), expected)
    assert torch.equal(layer.VotingLayer(2, step_mode="m")(x.unsqueeze(0))[0], expected)


def test_linear_recurrent_container_rejects_batch_change_until_reset():
    module = layer.LinearRecurrentContainer(nn.Identity(), 3, 3, bias=False)
    module(torch.zeros(1, 3))
    previous = module.y.clone()
    with pytest.raises(ValueError, match="reset_net"):
        module(torch.zeros(2, 3))
    torch.testing.assert_close(module.y, previous)
    functional.reset_net(module)
    assert module(torch.zeros(2, 3)).shape == (2, 3)


@pytest.mark.parametrize("padding_mode", ["zeros", "reflect", "circular", "replicate"])
@pytest.mark.parametrize("step_mode", ["s", "m"])
def test_ws_conv2d_honors_padding_mode(padding_mode, step_mode):
    torch.manual_seed(0)
    conv = layer.WSConv2d(
        2, 3, 3, padding=1, padding_mode=padding_mode, step_mode=step_mode
    )
    x = torch.randn(2, 2, 2, 5, 5) if step_mode == "m" else torch.randn(2, 2, 5, 5)
    pad_mode = "constant" if padding_mode == "zeros" else padding_mode
    x_flat = x.flatten(0, 1) if step_mode == "m" else x
    expected = F.conv2d(
        F.pad(x_flat, (1, 1, 1, 1), mode=pad_mode), conv.get_weight(), conv.bias
    )
    expected = expected.view(*x.shape[:-3], *expected.shape[1:])

    torch.testing.assert_close(conv(x), expected)


@pytest.mark.parametrize("gain", [True, False])
@pytest.mark.parametrize("step_mode", ["s", "m"])
def test_ws_linear_matches_standardized_weight_values_and_gradients(gain, step_mode):
    torch.manual_seed(780)
    linear = layer.WSLinear(4, 3, gain=gain, step_mode=step_mode).double()
    if gain:
        with torch.no_grad():
            linear.gain.copy_(torch.tensor([[0.5], [1.0], [1.5]]))
    shape = (2, 4) if step_mode == "s" else (3, 2, 4)
    x = torch.randn(shape, dtype=torch.double, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    parameters = list(linear.parameters())
    reference = [p.detach().clone().requires_grad_() for p in parameters]
    weight, bias = reference[:2]
    centered = weight - weight.mean(dim=1, keepdim=True)
    variance = centered.square().sum(dim=1, keepdim=True) / 3
    standardized = centered / (4 * variance + linear.eps).sqrt()
    if gain:
        standardized = standardized * reference[2]
    expected = F.linear(x_ref, standardized, bias)

    actual = linear(x)
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    expected.square().sum().backward()
    for actual_input, expected_input in zip([x, *parameters], [x_ref, *reference]):
        torch.testing.assert_close(actual_input.grad, expected_input.grad)


def test_drop_connect_eval_mixed_zero_variance():
    activation = nn.PReLU(init=0.5)
    module = layer.DropConnectLinear(
        2, 2, bias=False, p=0.5, samples_num=8, activation=activation
    ).eval()
    with torch.no_grad():
        module.weight.copy_(torch.tensor([[0.0, 0.0], [-1.0, -2.0]]))
    x = torch.tensor([[0.0, 0.0], [1.0, 2.0]], requires_grad=True)
    mu = 0.5 * F.linear(x, module.weight)
    std = (0.25 * F.linear(x.square(), module.weight.square())).sqrt()
    torch.manual_seed(918)
    samples = torch.distributions.Normal(mu, std, validate_args=False).sample((8,))
    expected = activation(samples).mean(0)
    torch.manual_seed(918)

    actual = module(x)

    torch.testing.assert_close(actual, expected)
    assert torch.equal(actual[0], torch.zeros(2))
    assert torch.equal(actual[:, 0], torch.zeros(2))
    assert torch.isfinite(actual).all()
    actual.sum().backward()
    assert activation.weight.grad is not None
    assert x.grad is None
    assert module.weight.grad is None


@pytest.mark.parametrize("p", [-0.25, 1.25, float("nan")])
def test_drop_connect_eval_rejects_invalid_probability_with_zero_variance(p):
    module = layer.DropConnectLinear(2, 1, bias=False, p=p).eval()
    with pytest.raises(ValueError, match="p must be between 0 and 1"):
        module(torch.zeros(1, 2))


@pytest.mark.parametrize("training", [True, False])
def test_dropconnect_explicit_state_includes_single_step_activation(training):
    module = layer.DropConnectLinear(
        1,
        1,
        bias=False,
        p=0.0,
        invariant=True,
        samples_num=3,
        activation=nn.Sequential(neuron.IFNode()),
    ).train(training)
    with torch.no_grad():
        module.weight.fill_(1.0)
    functional.set_step_mode(module, "m")
    assert module.activation[0].step_mode == "s"
    assert list(dict(base.named_memories(module))) == [
        "weight_mask",
        "activation.0.v",
    ]
    initial = tuple(base.extract_memories(module))
    x = torch.full((2, 1, 1), 0.625)
    (y,), states = module.functional_forward((x,), initial)
    torch.testing.assert_close(y.flatten(), torch.tensor([0.0, 1.0]))
    assert tuple(base.extract_memories(module)) == initial
    torch.testing.assert_close(module(x), y)
    torch.testing.assert_close(tuple(base.extract_memories(module)), states)
    functional.reset_net(module)
    assert tuple(base.extract_memories(module)) == initial


def test_dropconnect_native_eval_activates_before_averaging(monkeypatch):
    module = layer.DropConnectLinear(
        1, 1, p=0.5, samples_num=2, activation=nn.ReLU()
    ).eval()
    samples = torch.tensor([[[-1.0]], [[3.0]]])
    monkeypatch.setattr(torch, "normal", lambda mean, std: samples)
    x = torch.ones(1, 1)
    (out,), _ = module.functional_forward((x,), (None, None))
    torch.testing.assert_close(out, samples.relu().mean(0))
    torch.testing.assert_close(module(x), out)


def test_dropconnect_native_chunks_reuse_mask_and_activation_state():
    module = layer.DropConnectLinear(
        5, 4, p=0.5, invariant=True, activation=neuron.IFNode(), step_mode="m"
    )
    x = torch.rand(4, 2, 5)
    initial = tuple(base.extract_memories(module))
    rng = torch.get_rng_state()
    (head,), first = module.functional_forward((x[:2],), initial)
    after_first = torch.get_rng_state()
    (tail,), final = module.functional_forward((x[2:],), first)
    assert final[0] is first[0] and final[1] is first[1]
    assert torch.equal(torch.get_rng_state(), after_first)
    with pytest.raises(ValueError, match="non-empty"):
        module.functional_forward((x[:0],), initial)
    with pytest.raises(ValueError, match="non-empty"):
        module(x[:0])
    assert tuple(base.extract_memories(module)) == initial
    torch.set_rng_state(rng)
    torch.testing.assert_close(module(x), torch.cat((head, tail)))
    torch.testing.assert_close(tuple(base.extract_memories(module)), final)


def test_dropconnect_public_drop_uses_fresh_masks_without_caching(monkeypatch):
    monkeypatch.setattr(torch, "rand_like", torch.ones_like)
    module = layer.DropConnectLinear(3, 2, p=0.5, invariant=True, activation=None)
    weights, biases = module.drop(4)
    torch.testing.assert_close(weights, module.weight.expand(4, 2, 3))
    torch.testing.assert_close(biases, module.bias.expand(4, 2))
    assert module.weight_mask is None
    assert module.bias_mask is None


def test_dropconnect_non_invariant_forward_uses_overridden_drop():
    class KeepConnections(layer.DropConnectLinear):
        def drop(self, batch_size):
            return self.weight.expand(batch_size, -1, -1), None

    module = KeepConnections(3, 2, bias=False, p=1, activation=None, step_mode="m")
    x = torch.ones(2, 4, 3)
    with torch.no_grad():
        module.weight.fill_(1)

    torch.testing.assert_close(module(x), F.linear(x, module.weight))
    assert module.weight_mask is None

    module.step_mode = "s"
    module.invariant = True
    with pytest.raises(ValueError, match="_sample_masks"):
        module(x[0])


def test_dropconnect_invariant_subclass_reuses_custom_mask_views():
    class KeepConnections(layer.DropConnectLinear):
        def _sample_masks(self, batch_size):
            return (
                self.weight.new_ones((1, 2, 3), dtype=torch.bool).expand(
                    batch_size, -1, -1
                ),
                self.bias.new_ones((1, 2), dtype=torch.bool).expand(batch_size, -1),
            )

    module = KeepConnections(3, 2, p=1, invariant=True, activation=None)
    x = torch.ones(4, 3)
    torch.testing.assert_close(module(x), F.linear(x, module.weight, module.bias))
    functional.detach_net(module)

    with torch.no_grad():
        module.weight.add_(1)
    outputs, states = base.to_functional_forward(module)(
        (x,), tuple(base.extract_memories(module))
    )
    torch.testing.assert_close(outputs[0], F.linear(x, module.weight, module.bias))
    assert states[0] is module.weight_mask
    assert states[1] is module.bias_mask
    outputs[0].sum().backward()
    torch.testing.assert_close(module.weight.grad, torch.full_like(module.weight, 4))
    torch.testing.assert_close(module.bias.grad, torch.full_like(module.bias, 4))


def test_dropconnect_rejects_legacy_cached_parameter_products():
    module = layer.DropConnectLinear(3, 2, invariant=True, activation=None)
    with pytest.raises(ValueError, match="boolean connection masks"):
        base.to_functional_forward(module)(
            (torch.randn(4, 3),),
            (module.weight.expand(4, 2, 3), module.bias.expand(4, 2)),
        )


def test_dropconnect_conversion_preserves_other_memories_and_reset_masks():
    class Tracked(layer.DropConnectLinear):
        def __init__(self):
            super().__init__(2, 2, invariant=True)
            self.register_memory("count", 3)
            self.register_memory("trace", torch.tensor(0.5))

    net = Tracked()
    net.set_reset_value("weight_mask", torch.ones(1, 2, 2, dtype=torch.bool))
    net.type(torch.DoubleTensor)
    assert net.count == 3
    assert net.trace.dtype == torch.float64 and net.trace.item() == 0.5
    net.reset()
    assert net.weight_mask.dtype == torch.bool


@pytest.mark.parametrize("conversion", ["double", "type"])
def test_dropconnect_cached_masks_survive_parameter_dtype_conversion(
    monkeypatch, conversion
):
    monkeypatch.setattr(torch, "rand_like", torch.ones_like)
    module = layer.DropConnectLinear(3, 2, p=0.5, invariant=True, activation=None)
    x = torch.randn(4, 3)
    module(x)
    if conversion == "type":
        module.type(torch.DoubleTensor)
    else:
        module.double()
    actual = module(x.double())
    expected = F.linear(x.double(), module.weight, module.bias)
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    assert module.weight.grad is not None

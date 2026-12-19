"""Tests for activation-based functional helpers."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from spikingjelly.activation_based import base, layer, neuron
from spikingjelly.activation_based.functional import (
    chunk_multi_step_forward,
    collect_reset_modules,
    kernel_dot_product,
    multi_step_forward,
    reset_collected_modules,
    reset_net,
    seq_to_ann_forward,
    spike_similar_loss,
    t_last_multi_step_forward,
    t_last_seq_to_ann_forward,
    temporal_efficient_training_cross_entropy,
)


class _ResetCounter(nn.Module):
    def __init__(self):
        super().__init__()
        self.reset_calls = 0

    def reset(self):
        self.reset_calls += 1


class _NonCallableReset(nn.Module):
    def __init__(self):
        super().__init__()
        self.reset = 1


class _StatefulCounter(base.MemoryModule):
    def __init__(self):
        super().__init__()
        self.register_memory("state", 0.0)
        self.reset_calls = 0

    def single_step_forward(self, x: torch.Tensor):
        self.state = x.detach().clone()
        return self.state

    def reset(self):
        self.reset_calls += 1
        super().reset()


@pytest.fixture(params=["traversal", "snapshot"])
def reset(request):
    if request.param == "traversal":
        return reset_net
    return lambda net: reset_collected_modules(collect_reset_modules(net))


def test_collect_reset_modules_ignores_non_callable_reset_attributes(loguru_records):
    net = nn.Sequential(_NonCallableReset(), _ResetCounter())
    modules = collect_reset_modules(net)
    assert modules == (net[1],)
    assert loguru_records == []


def test_reset_net_with_ifnode_actually_resets():
    net = nn.Sequential(nn.Linear(4, 8), neuron.IFNode())
    x = torch.randn(2, 4)
    net(x)
    assert torch.is_tensor(net[1].v)
    reset_net(net)
    assert net[1].v == 0.0


def test_reset_net_with_deeply_nested_modules():
    net = nn.Sequential(
        nn.Sequential(nn.Sequential(nn.Linear(4, 8), neuron.IFNode())),
        nn.Sequential(nn.Linear(8, 4), neuron.IFNode()),
    )
    x = torch.randn(2, 4)
    net(x)
    reset_net(net)
    assert net[0][0][1].v == 0.0
    assert net[1][1].v == 0.0


def test_reset_net_with_module_list():
    net = nn.ModuleList(
        [nn.Sequential(nn.Linear(4, 8), neuron.IFNode()) for _ in range(3)]
    )
    x = torch.randn(2, 4)
    for block in net:
        block(x)
    reset_net(net)
    for block in net:
        assert block[1].v == 0.0


def test_collect_reset_modules_deduplicates_without_resetting(reset):
    shared = _StatefulCounter()
    net = nn.Sequential(shared, nn.Sequential(shared), _NonCallableReset())
    state = shared(torch.ones(2, 3))
    modules = collect_reset_modules(net)
    assert modules == (shared,)
    assert shared.state is state
    assert shared.reset_calls == 0
    reset(net)
    assert shared.reset_calls == 1
    assert shared.state == 0.0


def test_reset_net_in_training_loop():
    net = nn.Sequential(nn.Linear(4, 8), neuron.IFNode(), nn.Linear(8, 2))
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
    for _ in range(5):
        x = torch.randn(2, 4)
        y = torch.randn(2, 2)
        out = net(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        reset_net(net)
        assert net[1].v == 0.0


def test_reset_net_preserves_parameters():
    net = nn.Sequential(nn.Linear(4, 8), neuron.IFNode())
    params_before = [p.clone() for p in net.parameters()]
    reset_net(net)
    params_after = list(net.parameters())
    for pb, pa in zip(params_before, params_after, strict=True):
        assert torch.equal(pb, pa)


def test_reset_warns_for_non_memorymodule(reset, loguru_records):
    net = nn.Sequential(_NonCallableReset(), _ResetCounter())
    reset(net)
    reset(net)
    assert net[1].reset_calls == 2
    assert [record["level"].name for record in loguru_records] == ["WARNING"] * 2
    assert all("not a MemoryModule" in record["message"] for record in loguru_records)


def test_reset_propagates_submodule_reset_exception(reset):
    error = RuntimeError("boom")

    class _BrokenReset(nn.Module):
        def reset(self):
            raise error

    net = nn.Sequential(_StatefulCounter(), _BrokenReset(), _StatefulCounter())
    with pytest.raises(RuntimeError, match="boom") as caught:
        reset(net)
    assert caught.value is error
    assert net[0].reset_calls == 1
    assert net[2].reset_calls == 0


@pytest.mark.parametrize("mutation", ["replace", "add", "delete"])
def test_reset_net_follows_current_modules(mutation):
    old_module = _StatefulCounter()
    net = nn.ModuleList([old_module])
    reset_net(net)
    replacement = _StatefulCounter()
    if mutation == "replace":
        net[0] = replacement
    elif mutation == "add":
        net.append(replacement)
    else:
        del net[0]
    old_state = old_module(torch.ones(2, 3))
    replacement(torch.ones(2, 3))
    reset_net(net)
    assert old_module.reset_calls == (2 if mutation == "add" else 1)
    if mutation == "add":
        assert old_module.state == 0.0
    else:
        assert old_module.state is old_state
    assert replacement.reset_calls == (0 if mutation == "delete" else 1)
    if mutation != "delete":
        assert replacement.state == 0.0


def test_reset_collected_modules_reuses_snapshot_until_recollected():
    old_module = _StatefulCounter()
    net = nn.Sequential(old_module)
    modules = collect_reset_modules(net)
    replacement = _StatefulCounter()
    net[0] = replacement
    for _ in range(2):
        old_module(torch.ones(2, 3))
        replacement_state = replacement(torch.ones(2, 3))
        reset_collected_modules(modules)
        assert old_module.state == 0.0
        assert replacement.state is replacement_state
    assert old_module.reset_calls == 2
    assert replacement.reset_calls == 0
    modules = collect_reset_modules(net)
    reset_collected_modules(modules)
    assert replacement.state == 0.0
    assert replacement.reset_calls == 1
    assert old_module.reset_calls == 2


def test_reset_root_memorymodule(reset):
    net = _StatefulCounter()
    x = torch.randn(2, 3)
    net(x)
    reset(net)
    reset(net)
    assert net.reset_calls == 2
    assert net.state == 0.0


def test_reset_empty_network(reset):
    net = nn.Sequential(_NonCallableReset(), nn.ReLU())
    assert collect_reset_modules(net) == ()
    reset(net)


def test_multi_step_forward_supports_both_time_axes_and_module_lists():
    modules = [nn.Linear(4, 3), nn.ReLU()]
    x_seq = torch.randn(5, 2, 4)
    expected = torch.stack([modules[1](modules[0](x)) for x in x_seq])

    assert torch.equal(multi_step_forward(x_seq, modules), expected)
    assert torch.equal(
        t_last_multi_step_forward(x_seq.movedim(0, -1), modules),
        expected.movedim(0, -1),
    )


def test_chunk_multi_step_forward_matches_unsplit_forward():
    module = nn.Linear(4, 3)
    x_seq = torch.randn(7, 2, 4)
    expected = module(x_seq)
    chunk_sizes = []
    module.register_forward_pre_hook(
        lambda _module, inputs: chunk_sizes.append(inputs[0].shape[0])
    )

    actual = chunk_multi_step_forward(3, x_seq, module)

    torch.testing.assert_close(actual, expected)
    assert chunk_sizes == [3, 3, 1]


@pytest.mark.parametrize(
    ("kernel", "args"),
    [("linear", ()), ("polynomial", (2,)), ("sigmoid", (0.5,)), ("gaussian", (1.5,))],
)
def test_kernel_dot_product_matches_direct_reference(kernel, args):
    x = torch.tensor([[1.0, 2.0], [-1.0, 0.5]])
    # y has more rows than x: every kernel returns an [N, K] matrix.
    y = torch.tensor([[0.5, -2.0], [3.0, 1.0], [0.0, -1.5]])
    dot = x @ y.T
    if kernel == "linear":
        expected = dot
    elif kernel == "polynomial":
        expected = dot.square()
    elif kernel == "sigmoid":
        expected = torch.sigmoid(0.5 * dot)
    else:
        expected = torch.exp(-torch.cdist(x, y).square() / (2 * 1.5**2))

    torch.testing.assert_close(kernel_dot_product(x, y, kernel, *args), expected)


def test_spike_similar_loss_matches_cosine_similarity_reference_and_backpropagates():
    spikes = torch.tensor(
        [[[1.0, 0.0]], [[0.25, 1.0]], [[1.0, 1.0]]], requires_grad=True
    )
    labels = torch.tensor([[1, 0], [0, 1], [1, 0]])
    flat_spikes = spikes.flatten(start_dim=1)
    similarity = flat_spikes @ flat_spikes.T
    lengths = flat_spikes.norm(dim=1, keepdim=True)
    similarity = similarity / (lengths @ lengths.T + 1e-8)
    expected = F.mse_loss(similarity, (labels.float() @ labels.float().T).clamp_max(1))

    actual = spike_similar_loss(spikes, labels)
    actual.backward()

    torch.testing.assert_close(actual, expected)
    assert spikes.grad is not None


def test_temporal_efficient_cross_entropy_matches_per_step_mean_and_gradient():
    logits = torch.randn(4, 3, 5, requires_grad=True)
    target = torch.tensor([0, 3, 1])
    expected = torch.stack([F.cross_entropy(step, target) for step in logits]).mean()

    actual = temporal_efficient_training_cross_entropy(logits, target)
    actual.backward()

    torch.testing.assert_close(actual, expected)
    assert logits.grad is not None


@pytest.mark.parametrize("spatial", [(), (2, 3)])
def test_temporal_efficient_cross_entropy_soft_targets_match_per_step_reference(
    spatial,
):
    logits = torch.randn(3, 2, 4, *spatial, dtype=torch.float64, requires_grad=True)
    target = torch.randn(2, 4, *spatial, dtype=torch.float64).softmax(1)
    target.requires_grad_()
    expected = torch.stack([F.cross_entropy(step, target) for step in logits]).mean()

    actual = temporal_efficient_training_cross_entropy(logits, target)

    torch.testing.assert_close(actual, expected)
    actual_gradients = torch.autograd.grad(actual, (logits, target))
    expected_gradients = torch.autograd.grad(expected, (logits, target))
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual_gradient, expected_gradient)


def test_t_last_multi_step_forward_preserves_contiguous_output_layout():
    x_seq = torch.randn(2, 4, 5)
    expected = torch.stack([x_seq[..., t] for t in range(x_seq.shape[-1])], dim=-1)
    actual = t_last_multi_step_forward(x_seq, nn.Identity())

    assert torch.equal(actual, expected)
    assert actual.stride() == expected.stride()


def test_t_last_multi_step_container_preserves_stateful_execution():
    class RunningSum(nn.Module):
        def __init__(self):
            super().__init__()
            self.total = 0

        def forward(self, x):
            self.total = self.total + x
            return self.total

    x_seq = torch.tensor([[1.0, 2.0, 3.0]])
    container = layer.TLastMultiStepContainer(RunningSum())

    assert torch.equal(container(x_seq), torch.tensor([[1.0, 3.0, 6.0]]))


def test_seq_to_ann_forward_supports_both_time_axes_and_module_lists():
    modules = [nn.Linear(4, 3), nn.ReLU()]
    x_seq = torch.randn(5, 2, 4)
    expected = torch.stack([modules[1](modules[0](x)) for x in x_seq])

    torch.testing.assert_close(seq_to_ann_forward(x_seq, modules), expected)
    torch.testing.assert_close(
        t_last_seq_to_ann_forward(x_seq.movedim(0, -1), modules),
        expected.movedim(0, -1),
    )


def test_seq_to_ann_forward_restores_tuple_outputs():
    x_seq = torch.randn(3, 2, 1, 4, 4)
    pool = nn.MaxPool2d(2, return_indices=True)
    expected = pool(x_seq.flatten(0, 1))
    values, indices = seq_to_ann_forward(x_seq, pool)

    assert torch.equal(values.flatten(0, 1), expected[0])
    assert torch.equal(indices.flatten(0, 1), expected[1])


def test_seq_to_ann_forward_tuple_inputs_match_per_timestep_loop():
    torch.manual_seed(0)
    a = torch.randn(4, 3, 2)
    b = torch.randn(4, 3, 2)
    expected = torch.stack([a[t] * 2.0 + b[t] for t in range(a.shape[0])])

    assert torch.equal(seq_to_ann_forward((a, b), lambda u, v: u * 2.0 + v), expected)


def test_seq_to_ann_forward_tuple_inputs_feed_two_argument_modules():
    torch.manual_seed(0)
    x_seq = torch.randn(3, 2, 1, 4, 4)
    pooled, indices = seq_to_ann_forward(x_seq, nn.MaxPool2d(2, return_indices=True))
    unpool = nn.MaxUnpool2d(2)
    expected = torch.stack(
        [unpool(pooled[t], indices[t]) for t in range(pooled.shape[0])]
    )

    assert torch.equal(seq_to_ann_forward((pooled, indices), unpool), expected)


def test_seq_to_ann_forward_rejects_mismatched_tuple_leading_dimensions():
    with pytest.raises(ValueError, match=r"\[T, batch_size\] leading dimensions"):
        seq_to_ann_forward((torch.randn(3, 2, 4), torch.randn(2, 3, 4)), nn.Identity())


def test_t_last_seq_to_ann_forward_preserves_vmap_output_layout():
    def stateless_module(x):
        return x.square(), x + 1

    x_seq = torch.randn(2, 3, 5)
    expected = torch.vmap(stateless_module, in_dims=-1, out_dims=-1)(x_seq)
    actual = t_last_seq_to_ann_forward(x_seq, stateless_module)

    for actual_item, expected_item in zip(actual, expected):
        assert torch.equal(actual_item, expected_item)
        assert actual_item.stride() == expected_item.stride()


def test_t_last_seq_to_ann_forward_draws_independent_randomness_per_step():
    torch.manual_seed(0)
    dropout = nn.Dropout(0.5).train()
    x_seq = torch.ones(4, 64, 3, requires_grad=True)

    actual = t_last_seq_to_ann_forward(x_seq, dropout)
    actual.sum().backward()

    assert actual.shape == x_seq.shape
    assert set(actual.unique().tolist()) == {0.0, 2.0}
    assert not torch.equal(actual[..., 0], actual[..., 1])
    assert torch.equal(x_seq.grad, actual.detach())


def test_t_last_seq_to_ann_container_trains_with_dropout():
    torch.manual_seed(0)
    container = layer.TLastSeqToANNContainer(nn.Linear(3, 5), nn.Dropout(0.5))
    container.train()

    actual = container(torch.randn(2, 4, 3, 6))

    assert actual.shape == (2, 4, 5, 6)


def test_t_last_seq_to_ann_forward_calls_sequential_container():
    calls = []
    modules = nn.Sequential(nn.Identity())
    modules.register_forward_hook(lambda *args: calls.append(None))

    x_seq = torch.randn(2, 3, 5)
    actual = t_last_seq_to_ann_forward(x_seq, modules)

    assert torch.equal(actual, x_seq)
    assert calls == [None]


def test_multistep_max_pool_wrapper_restores_tuple_outputs():
    x_seq = torch.randn(3, 2, 1, 4, 4)
    wrapper = layer.MaxPool2d(2, return_indices=True, step_mode="m")
    expected = nn.MaxPool2d(2, return_indices=True)(x_seq.flatten(0, 1))
    values, indices = wrapper(x_seq)

    assert torch.equal(values.flatten(0, 1), expected[0])
    assert torch.equal(indices.flatten(0, 1), expected[1])

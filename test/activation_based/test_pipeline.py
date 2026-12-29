import copy
from contextlib import nullcontext

import pytest
import torch
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointWrapper,
)

from spikingjelly.activation_based import base, functional, layer, memopt
from spikingjelly.activation_based.examples.memopt.models import (
    VGGBlock,
    _optimize_vgg_memory,
)
from spikingjelly.activation_based.memopt import pipeline


class Target(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        return x * self.scale


class BudgetModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.small = Target()
        self.large = Target()
        self.medium = Target()

    def forward(self, x):
        return (
            self.small(x[:, :1]).sum()
            + self.large(x).sum()
            + self.medium(x[:, :2]).sum()
        )


def test_level_zero_is_strict_noop():
    model = BudgetModel()
    state = copy.deepcopy(model.state_dict())

    result = memopt.optimize_memory(model, Target, level=0)

    assert result is model
    assert all(
        torch.equal(model.state_dict()[key], value) for key, value in state.items()
    )


@pytest.mark.parametrize("level", [-1, 5])
def test_optimize_memory_rejects_invalid_level(level):
    with pytest.raises(ValueError, match="level"):
        memopt.optimize_memory(BudgetModel(), Target, level=level)


def test_positive_level_requires_example_forward():
    with pytest.raises(ValueError, match="example_forward"):
        memopt.optimize_memory(BudgetModel(), Target, level=1)


@pytest.mark.parametrize(
    "budget,wrapped",
    [
        ("speed", {"large", "medium"}),
        ("balanced", {"small", "large", "medium"}),
        ("memory", {"small", "large", "medium"}),
    ],
)
def test_level_one_selects_largest_observed_inputs(budget, wrapped):
    model = BudgetModel()
    calls = 0

    def example(current):
        nonlocal calls
        calls += 1
        return current(torch.ones(2, 4))

    result = memopt.optimize_memory(
        model,
        Target,
        example,
        level=1,
        checkpoint_budget=budget,
    )

    assert result is model
    assert calls == 1
    assert {
        name
        for name in ("small", "large", "medium")
        if isinstance(getattr(model, name), CheckpointWrapper)
    } == wrapped


def test_can_compress_cannot_override_a_nonbinary_input():
    model = nn.Sequential(Target())
    frames = torch.tensor([0.5, 2.0])
    memopt.optimize_memory(
        model,
        Target,
        lambda current: current(frames),
        level=1,
        can_compress=lambda _: True,
    )
    torch.testing.assert_close(model(frames), frames)


@pytest.mark.parametrize("level", [2, 3])
def test_level_without_a_matching_rule_skips_profiling(level, monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "_measure_peak",
        lambda *args: pytest.fail("profiling should not run"),
    )

    memopt.optimize_memory(
        BudgetModel(),
        Target,
        lambda current: current(torch.ones(2, 4)),
        level=level,
    )


@pytest.mark.parametrize("fail", [False, True])
def test_probe_preserves_mode_rng_buffers_memories_and_grads(fail):
    class LazyTensor(base.MemoryModule):
        def forward(self, x):
            self.value = x
            return x

    lazy = LazyTensor()
    lazy.register_memory("value", None)
    bn = nn.BatchNorm1d(4).eval()
    delay = layer.Delay(1)
    source = torch.ones(3, 4, requires_grad=True)
    history = bn(source)
    expected = history.detach().clone()
    (expected_grad,) = torch.autograd.grad(history.sum(), source, retain_graph=True)
    delay(history)
    model = nn.Sequential(bn, lazy, delay, Target())
    model.eval()
    parameter = next(model.parameters())
    parameter.grad = torch.ones_like(parameter)
    rng = torch.get_rng_state().clone()
    state = copy.deepcopy(model.state_dict())

    def example(current):
        parameter.grad = None
        delay.queue[0].detach().zero_()
        result = current(torch.randint(0, 2, (3, 4)).float()).sum()
        if fail:
            raise RuntimeError("probe failed")
        return result

    with pytest.raises(RuntimeError, match="probe failed") if fail else nullcontext():
        memopt.optimize_memory(model, Target, example, level=1)

    assert not model.training
    assert lazy.value is None
    assert delay.queue[0] is history
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(parameter.grad, torch.ones_like(parameter))
    assert all(
        torch.equal(model.state_dict()[key], value) for key, value in state.items()
    )
    output = delay(torch.zeros_like(source))
    torch.testing.assert_close(output, expected)
    output.sum().backward()
    torch.testing.assert_close(source.grad, expected_grad)


def test_backward_probe_isolates_shared_differentiable_memories():
    model = base.MemoryModule()
    model.delay = layer.Delay(1)
    model.register_memory("state", None)
    source = torch.ones(2, requires_grad=True)
    model.state = history = source * 2
    model.delay.queue.append(history)
    queue = model.delay.queue

    def example(current):
        assert current.state is current.delay.queue[0]
        current.state.add_(1)
        return current.state.square()

    pipeline._execute_example(model, example, backward=True)

    assert model.state is history
    assert model.delay.queue is queue and queue[0] is history
    assert source.grad is None
    torch.testing.assert_close(history, torch.full_like(source, 2.0))
    history.sum().backward()
    torch.testing.assert_close(source.grad, torch.full_like(source, 2.0))


def test_training_probes_isolate_shared_batch_norm_buffers():
    bn = nn.BatchNorm1d(2)
    model = nn.Sequential(bn)
    model.register_buffer("mean", bn.running_mean, persistent=False)
    original = tuple(bn.buffers())
    saved = tuple(buffer.clone() for buffer in original)

    def example(current):
        output = current(torch.ones(3, 2))
        assert current.mean is bn.running_mean
        assert bn.num_batches_tracked.item() == 1
        assert torch.all(current.mean > 0)
        torch.testing.assert_close(original, saved)
        if fail:
            raise RuntimeError("probe failed")
        return output

    for fail in (True, False):
        with (
            pytest.raises(RuntimeError, match="probe failed") if fail else nullcontext()
        ):
            memopt.optimize_memory(model, nn.Linear, example, level=1)
        assert model.mean is bn.running_mean
        assert all(a is b for a, b in zip(bn.buffers(), original, strict=True))
        torch.testing.assert_close(original, saved)


class Splittable(Target):
    def __init__(self):
        super().__init__()
        self.first = nn.ReLU()
        self.second = nn.Identity()

    def forward(self, x):
        return self.second(self.first(x)) * self.scale


class SplitModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = Splittable()

    def forward(self, x):
        return self.block(x)


def _split(module):
    return (module.first, module.second) if isinstance(module, Splittable) else ()


def _wrapper_count(model):
    return sum(isinstance(module, CheckpointWrapper) for module in model.modules())


@pytest.mark.parametrize("level, compress_x", [(1, True), (1, False), (2, True)])
def test_cifar10_dvs_preserves_nonbinary_frames(monkeypatch, level, compress_x):
    torch.manual_seed(2026)
    model = nn.Sequential(VGGBlock(2, 4, 3, 1, 1), VGGBlock(4, 4, 3, 1, 1))
    functional.set_step_mode(model, "m")
    reference = copy.deepcopy(model)
    frames = torch.rand(2, 3, 2, 8, 8) * 3
    # Accept every spatial split so the search revisits both children on CPU.
    monkeypatch.setattr(
        pipeline,
        "_measure_peak",
        lambda current, example: 100 / _wrapper_count(current),
    )
    _optimize_vgg_memory(
        model, T=2, device=frames.device, level=level, compress_x=compress_x
    )
    assert _wrapper_count(model) == (2 if level == 1 else 4)
    if level == 1:
        compressor = pipeline._checkpoint_options(model[1])["compressor"]
        assert (compressor is not None) == compress_x

    actual, expected = model(frames), reference(frames)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    expected.sum().backward()
    for param, ref in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(param.grad, ref.grad)


@pytest.mark.parametrize("excluded", [None, "block", "block.first"])
def test_spatial_split_only_keeps_compression_on_eligible_first_child(
    monkeypatch, excluded
):
    model = SplitModel()
    blocked = model.get_submodule(excluded) if excluded else None
    monkeypatch.setattr(
        pipeline,
        "_measure_peak",
        lambda current, example: 100 / _wrapper_count(current),
    )

    memopt.optimize_memory(
        model,
        Splittable,
        lambda current: current(torch.ones(4, 3)).sum(),
        level=2,
        can_compress=lambda module: module is not blocked,
        split_fn=_split,
    )

    assert isinstance(model.block, Splittable)
    assert isinstance(model.block.first, CheckpointWrapper)
    assert isinstance(model.block.second, CheckpointWrapper)
    first = pipeline._checkpoint_options(model.block.first)["compressor"]
    assert (first is not None) == (excluded is None)
    assert pipeline._checkpoint_options(model.block.second)["compressor"] is None


def test_level_three_checks_final_leaves_once_and_keeps_best_chunks(monkeypatch):
    model = SplitModel()

    def peak(current, example):
        options = [
            pipeline._checkpoint_options(module)
            for module in current.modules()
            if isinstance(module, CheckpointWrapper)
        ]
        chunks = max(int(option["chunks"]) for option in options)
        if len(options) == 1:
            return 100
        return {1: 80, 2: 70, 4: 75}[chunks]

    monkeypatch.setattr(pipeline, "_measure_peak", peak)
    checked = []

    def can_chunk(module):
        checked.append(module)
        return isinstance(module, nn.ReLU)

    memopt.optimize_memory(
        model,
        Splittable,
        lambda current: current(torch.ones(4, 3)).sum(),
        level=3,
        split_fn=_split,
        can_chunk=can_chunk,
    )

    assert len(checked) == 2
    assert pipeline._checkpoint_options(model.block.first)["chunks"] == 2
    assert pipeline._checkpoint_options(model.block.second)["chunks"] == 1
    assert pipeline._checkpoint_options(model.block.first)["compressor"] is not None
    assert pipeline._checkpoint_options(model.block.second)["compressor"] is None


def test_spatial_oom_reverts_candidate(monkeypatch):
    model = SplitModel()

    def peak(current, example):
        if _wrapper_count(current) > 1:
            raise torch.cuda.OutOfMemoryError("candidate")
        return 100

    monkeypatch.setattr(pipeline, "_measure_peak", peak)
    memopt.optimize_memory(
        model,
        Splittable,
        lambda current: current(torch.ones(4, 3)).sum(),
        level=2,
        split_fn=_split,
    )

    assert isinstance(model.block, CheckpointWrapper)


def test_non_oom_candidate_error_reverts_and_propagates(monkeypatch):
    model = SplitModel()

    def peak(current, example):
        if _wrapper_count(current) > 1:
            raise LookupError("original failure")
        return 100

    monkeypatch.setattr(pipeline, "_measure_peak", peak)
    with pytest.raises(LookupError, match="original failure"):
        memopt.optimize_memory(
            model,
            Splittable,
            lambda current: current(torch.ones(4, 3)).sum(),
            level=2,
            split_fn=_split,
        )

    assert isinstance(model.block, CheckpointWrapper)


def test_level_four_unwraps_only_memory_neutral_candidates(monkeypatch):
    model = BudgetModel()
    monkeypatch.setattr(pipeline, "_measure_peak", lambda current, example: 100)
    monkeypatch.setattr(
        pipeline,
        "_forward_costs",
        lambda current, example, group: {"large": 2.0, "medium": 1.0, "small": 0.5},
    )

    memopt.optimize_memory(
        model,
        Target,
        lambda current: current(torch.ones(2, 4)),
        level=4,
        split_fn=None,
        can_chunk=None,
    )

    assert not any(isinstance(module, CheckpointWrapper) for module in model.children())

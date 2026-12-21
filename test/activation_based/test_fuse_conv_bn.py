import copy

import pytest
import torch
from torch import nn

from spikingjelly.activation_based import base, layer
from spikingjelly.activation_based.functional.conv_bn_fusion import (
    _TrainConvBnWrapper,
    fuse_conv_bn_eval_modules,
    pack_conv_bn_train_modules,
)


class _StepBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = layer.Conv2d(
            3, 8, kernel_size=3, stride=1, padding=1, bias=False, step_mode="m"
        )
        self.bn = layer.BatchNorm2d(8, step_mode="m")
        self.tail = layer.Conv2d(
            8, 8, kernel_size=3, stride=1, padding=1, bias=False, step_mode="m"
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.tail(x)
        return x


class _NativeStepBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(8)
        self.tail = nn.Conv2d(8, 8, kernel_size=3, stride=1, padding=1, bias=False)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.tail(x)
        return x


class _NoRunningStatsBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(8, track_running_stats=False)

    def forward(self, x):
        return self.bn(self.conv(x))


class _SharedEvalConvBnBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(8)

    def forward(self, x):
        a = self.bn(self.conv(x))
        b = self.bn(self.conv(x))
        return a + b


class _SharedTrainConvBnBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(8)

    def forward(self, x):
        a = self.bn(self.conv(x))
        b = self.bn(self.conv(x))
        return a + b


class _SharedConvDifferentBnEvalBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(8)
        self.bn2 = nn.BatchNorm2d(8)

    def forward(self, x):
        return self.bn1(self.conv(x)) + self.bn2(self.conv(x))


class _SharedConvDifferentBnTrainBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(8)
        self.bn2 = nn.BatchNorm2d(8)

    def forward(self, x):
        return self.bn1(self.conv(x)) + self.bn2(self.conv(x))


class _PartialConvBnBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(8)

    def forward(self, x):
        return self.bn(self.conv(x)) + self.conv(x)


def test_fuse_conv_bn_eval_modules_matches_step_block():
    torch.manual_seed(0)
    model = _StepBlock().eval()
    x = torch.randn(4, 2, 3, 16, 16)

    with torch.no_grad():
        y_ref = model(x)
        fused = fuse_conv_bn_eval_modules(copy.deepcopy(model))
        y_fused = fused(x)

    torch.testing.assert_close(y_fused, y_ref, atol=1e-5, rtol=1e-4)
    assert not any(isinstance(m, layer.BatchNorm2d) for m in fused.modules())


def test_fuse_conv_bn_eval_modules_treats_step_modules_as_leaves():
    torch.manual_seed(0)
    model = nn.Sequential(
        layer.Conv2d(3, 8, kernel_size=3, padding=1, bias=False, step_mode="m"),
        layer.BatchNorm2d(8, step_mode="m"),
        layer.MaxPool2d(2, step_mode="m"),
    ).eval()
    x = torch.randn(4, 2, 3, 16, 16)

    with torch.no_grad():
        y_ref = model(x)
        fused = fuse_conv_bn_eval_modules(copy.deepcopy(model))
        y_fused = fused(x)

    torch.testing.assert_close(y_fused, y_ref, atol=1e-5, rtol=1e-4)
    assert not any(isinstance(m, layer.BatchNorm2d) for m in fused.modules())


@pytest.mark.parametrize("step_mode", ["s", "m"])
def test_fusion_only_opens_single_step_containers(step_mode):
    block = layer.StepModeContainer(
        False, step_mode, nn.Conv2d(2, 2, 1), nn.BatchNorm2d(2)
    )
    model = nn.Sequential(block).eval()
    x = torch.randn(1, 2, 4, 4)
    if step_mode == "m":
        x = x.unsqueeze(0)

    fused = fuse_conv_bn_eval_modules(model)

    has_bn = any(isinstance(m, nn.BatchNorm2d) for m in fused.modules())
    assert has_bn == (step_mode == "m")
    assert block.step_mode == step_mode and isinstance(block[1], nn.BatchNorm2d)
    torch.testing.assert_close(fused(x), model(x))


def test_fuse_conv_bn_eval_modules_matches_native_block():
    torch.manual_seed(0)
    model = _NativeStepBlock().eval()
    x = torch.randn(2, 3, 16, 16)

    with torch.no_grad():
        y_ref = model(x)
        fused = fuse_conv_bn_eval_modules(copy.deepcopy(model))
        y_fused = fused(x)

    torch.testing.assert_close(y_fused, y_ref, atol=1e-5, rtol=1e-4)
    assert not any(isinstance(m, nn.BatchNorm2d) for m in fused.modules())


def test_fuse_conv_bn_eval_modules_rejects_missing_running_stats():
    model = _NoRunningStatsBlock().eval()

    with pytest.raises(ValueError, match="track running stats"):
        fuse_conv_bn_eval_modules(copy.deepcopy(model))


def test_fuse_conv_bn_eval_modules_handles_shared_conv_bn_pairs():
    torch.manual_seed(0)
    model = _SharedEvalConvBnBlock().eval()
    x = torch.randn(2, 3, 16, 16)

    with torch.no_grad():
        y_ref = model(x)
        fused = fuse_conv_bn_eval_modules(copy.deepcopy(model))
        y_fused = fused(x)

    torch.testing.assert_close(y_fused, y_ref, atol=1e-5, rtol=1e-4)
    assert not any(isinstance(m, nn.BatchNorm2d) for m in fused.modules())


def test_fuse_conv_bn_eval_modules_skips_shared_conv_with_different_bn():
    torch.manual_seed(0)
    model = _SharedConvDifferentBnEvalBlock().eval()
    x = torch.randn(2, 3, 16, 16)

    with torch.no_grad():
        y_ref = model(x)
        fused = fuse_conv_bn_eval_modules(copy.deepcopy(model))
        y_fused = fused(x)

    torch.testing.assert_close(y_fused, y_ref, atol=1e-5, rtol=1e-4)
    assert sum(isinstance(m, nn.BatchNorm2d) for m in fused.modules()) == 2


def test_fuse_conv_bn_eval_modules_skips_partial_conv_bn_callsites():
    torch.manual_seed(0)
    model = _PartialConvBnBlock().eval()
    x = torch.randn(2, 3, 16, 16)

    with torch.no_grad():
        y_ref = model(x)
        fused = fuse_conv_bn_eval_modules(copy.deepcopy(model))
        y_fused = fused(x)

    torch.testing.assert_close(y_fused, y_ref, atol=1e-5, rtol=1e-4)
    assert any(isinstance(m, nn.BatchNorm2d) for m in fused.modules())


def test_fuse_conv_bn_eval_modules_preserves_memories():
    class CountingNet(base.MemoryModule):
        def __init__(self):
            super().__init__()
            self.register_memory("trace_count", torch.tensor(0))
            self.conv = nn.Conv2d(2, 2, 3, padding=1, bias=False)
            self.bn = nn.BatchNorm2d(2)

        def forward(self, x):
            self.trace_count.add_(1)
            return self.bn(self.conv(x))

    class FailingNet(base.MemoryModule):
        def __init__(self):
            super().__init__()
            self.register_memory("trace_count", torch.tensor(0))

        def forward(self, x):
            self.trace_count.add_(1)
            raise RuntimeError("trace failed")

    net = CountingNet().eval()
    held = net.trace_count
    fuse_conv_bn_eval_modules(net)
    assert net.trace_count is held
    assert torch.equal(held, torch.tensor(0))

    failing = FailingNet().eval()
    held_failing = failing.trace_count
    with pytest.raises(RuntimeError, match="trace failed"):
        fuse_conv_bn_eval_modules(failing)
    assert failing.trace_count is held_failing
    assert torch.equal(held_failing, torch.tensor(0))


@pytest.mark.parametrize(
    "mode", [torch.enable_grad, torch.no_grad, torch.inference_mode]
)
def test_fusion_detaches_memory_constants(mode):
    class Offset(base.MemoryModule):
        def forward(self, x):
            self.offset.add_(1)
            return x + self.offset

    net = Offset().eval()
    original = torch.ones(2, requires_grad=True)
    net.register_memory("offset", original)
    net._tensor_constant0 = original
    before = set(vars(net))
    with mode():
        fused = fuse_conv_bn_eval_modules(net)
    assert set(vars(net)) == before
    assert net._tensor_constant0 is original
    result = copy.deepcopy(fused)(torch.ones(2))
    assert not result.requires_grad
    torch.testing.assert_close(result, torch.full((2,), 3.0))
    assert net.offset is original
    torch.testing.assert_close(original, torch.ones(2))


def test_failed_fusion_removes_only_fx_tensor_constants():
    class FailingNet(base.MemoryModule):
        def forward(self, x):
            self._tensor_constant_user = torch.ones(2)
            x = x + self.offset
            raise RuntimeError("after capture")

    net = FailingNet().eval()
    net.register_memory("offset", torch.ones(2))
    before = set(vars(net))
    with pytest.raises(RuntimeError, match="after capture"):
        fuse_conv_bn_eval_modules(net)
    assert vars(net).keys() - before == {"_tensor_constant_user"}


def test_pack_conv_bn_train_modules_matches_step_block():
    torch.manual_seed(0)
    model = _StepBlock().train()
    packed = pack_conv_bn_train_modules(copy.deepcopy(model))
    x = torch.randn(4, 2, 3, 16, 16, requires_grad=True)
    x_packed = x.detach().clone().requires_grad_(True)

    y_ref = model(x)
    y_packed = packed(x_packed)
    torch.testing.assert_close(y_packed, y_ref, atol=1e-5, rtol=1e-4)

    loss_ref = y_ref.square().mean()
    loss_packed = y_packed.square().mean()
    loss_ref.backward()
    loss_packed.backward()

    torch.testing.assert_close(x_packed.grad, x.grad, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(
        packed.conv.conv.weight.grad, model.conv.weight.grad, atol=1e-5, rtol=1e-4
    )
    torch.testing.assert_close(
        packed.conv.bn.weight.grad, model.bn.weight.grad, atol=1e-5, rtol=1e-4
    )
    assert any(isinstance(m, _TrainConvBnWrapper) for m in packed.modules())


def test_pack_conv_bn_train_modules_matches_native_block():
    torch.manual_seed(0)
    model = _NativeStepBlock().train()
    packed = pack_conv_bn_train_modules(copy.deepcopy(model))
    x = torch.randn(2, 3, 16, 16, requires_grad=True)
    x_packed = x.detach().clone().requires_grad_(True)

    y_ref = model(x)
    y_packed = packed(x_packed)
    torch.testing.assert_close(y_packed, y_ref, atol=1e-5, rtol=1e-4)

    loss_ref = y_ref.square().mean()
    loss_packed = y_packed.square().mean()
    loss_ref.backward()
    loss_packed.backward()

    torch.testing.assert_close(x_packed.grad, x.grad, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(
        packed.conv.conv.weight.grad, model.conv.weight.grad, atol=1e-5, rtol=1e-4
    )
    torch.testing.assert_close(
        packed.conv.bn.weight.grad, model.bn.weight.grad, atol=1e-5, rtol=1e-4
    )
    assert any(isinstance(m, _TrainConvBnWrapper) for m in packed.modules())


def test_train_conv_bn_wrapper_packs_native_multistep_inputs():
    torch.manual_seed(0)
    model = _NativeStepBlock().train()
    wrapped = _TrainConvBnWrapper(
        copy.deepcopy(model.conv), copy.deepcopy(model.bn)
    ).train()
    x = torch.randn(4, 2, 3, 16, 16, requires_grad=True)
    x_packed = x.detach().clone().requires_grad_(True)

    y_packed = wrapped(x_packed)

    x_ref = x.flatten(0, 1)
    y_ref = model.bn(model.conv(x_ref)).view_as(y_packed)
    torch.testing.assert_close(y_packed, y_ref, atol=1e-5, rtol=1e-4)

    loss_ref = y_ref.square().mean()
    loss_packed = y_packed.square().mean()
    loss_ref.backward()
    loss_packed.backward()

    torch.testing.assert_close(x_packed.grad, x.grad, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(
        wrapped.conv.weight.grad, model.conv.weight.grad, atol=1e-5, rtol=1e-4
    )
    torch.testing.assert_close(
        wrapped.bn.weight.grad, model.bn.weight.grad, atol=1e-5, rtol=1e-4
    )


def test_train_conv_bn_wrapper_keeps_conv_hooks_active():
    torch.manual_seed(0)
    model = _StepBlock().train()
    wrapped = _TrainConvBnWrapper(
        copy.deepcopy(model.conv), copy.deepcopy(model.bn)
    ).train()
    x = torch.randn(4, 2, 3, 16, 16)
    hook_calls = []

    def hook(module, args, output):
        hook_calls.append((args[0].shape, output.shape))

    handle = wrapped.conv.register_forward_hook(hook)
    try:
        wrapped(x)
    finally:
        handle.remove()

    assert hook_calls == [((8, 3, 16, 16), (8, 8, 16, 16))]


def test_pack_conv_bn_train_modules_handles_shared_conv_bn_pairs():
    torch.manual_seed(0)
    model = _SharedTrainConvBnBlock().train()
    packed = pack_conv_bn_train_modules(copy.deepcopy(model))
    x = torch.randn(2, 3, 16, 16, requires_grad=True)
    x_packed = x.detach().clone().requires_grad_(True)

    y_ref = model(x)
    y_packed = packed(x_packed)
    torch.testing.assert_close(y_packed, y_ref, atol=1e-5, rtol=1e-4)

    loss_ref = y_ref.square().mean()
    loss_packed = y_packed.square().mean()
    loss_ref.backward()
    loss_packed.backward()

    torch.testing.assert_close(x_packed.grad, x.grad, atol=1e-5, rtol=1e-4)


def test_pack_conv_bn_train_modules_skips_shared_conv_with_different_bn():
    torch.manual_seed(0)
    model = _SharedConvDifferentBnTrainBlock().train()
    packed = pack_conv_bn_train_modules(copy.deepcopy(model))
    x = torch.randn(2, 3, 16, 16, requires_grad=True)
    x_packed = x.detach().clone().requires_grad_(True)

    y_ref = model(x)
    y_packed = packed(x_packed)
    torch.testing.assert_close(y_packed, y_ref, atol=1e-5, rtol=1e-4)

    loss_ref = y_ref.square().mean()
    loss_packed = y_packed.square().mean()
    loss_ref.backward()
    loss_packed.backward()

    torch.testing.assert_close(x_packed.grad, x.grad, atol=1e-5, rtol=1e-4)
    assert not any(isinstance(m, _TrainConvBnWrapper) for m in packed.modules())


def test_pack_conv_bn_train_modules_skips_partial_conv_bn_callsites():
    torch.manual_seed(0)
    model = _PartialConvBnBlock().train()
    packed = pack_conv_bn_train_modules(copy.deepcopy(model))
    x = torch.randn(2, 3, 16, 16, requires_grad=True)
    x_packed = x.detach().clone().requires_grad_(True)

    y_ref = model(x)
    y_packed = packed(x_packed)
    torch.testing.assert_close(y_packed, y_ref, atol=1e-5, rtol=1e-4)

    loss_ref = y_ref.square().mean()
    loss_packed = y_packed.square().mean()
    loss_ref.backward()
    loss_packed.backward()

    torch.testing.assert_close(x_packed.grad, x.grad, atol=1e-5, rtol=1e-4)
    assert not any(isinstance(m, _TrainConvBnWrapper) for m in packed.modules())

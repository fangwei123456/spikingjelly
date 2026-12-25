import gc
import sys

import pytest
import torch
import torch.nn as nn
import torch.optim as optim

from spikingjelly.activation_based import functional, layer, neuron
from spikingjelly.activation_based.profiler import (
    CategoryMemoryProfiler,
    HookProfiler,
    LayerWiseBPCUDATimeProfiler,
    LayerWiseFPCUDATimeProfiler,
    LayerWiseMemoryProfiler,
)


def _create_test_model():
    net = nn.Sequential(
        layer.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
        neuron.IFNode(),
        layer.MaxPool2d(2, 2),
        layer.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
        neuron.IFNode(),
        layer.AdaptiveAvgPool2d((1, 1)),
        layer.Flatten(),
        layer.Linear(64, 10),
        neuron.IFNode(),
    )
    functional.set_step_mode(net, "m")
    return net


class RecordingHookProfiler(HookProfiler):
    def __init__(self, model, log_path):
        super().__init__(
            (model,),
            model_names=("model",),
            search_mode=("direct_children",),
            instances=(nn.Linear,),
            log_path=log_path,
        )
        self.close_calls = 0
        self.calls = []

    def _register_hooks(self):
        for name, module in self._selected_modules():
            self.hooks.append(
                module.register_forward_hook(
                    lambda module, inputs, output, name=name: self.calls.append(name)
                )
            )

    def export(self):
        return self.calls

    def close(self):
        self.close_calls += 1
        super().close()


def test_hook_profiler_context_owns_hooks_once(tmp_path):
    net = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 1))
    profiler = RecordingHookProfiler(net, tmp_path / "prof.txt")

    with profiler:
        net(torch.ones(1, 2))
        assert profiler.calls == ["model's 0", "model's 2"]
        assert len(profiler.hooks) == 2

    assert profiler.close_calls == 1
    assert profiler.hooks == []
    net(torch.ones(1, 2))
    assert profiler.calls == ["model's 0", "model's 2"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_context_manager_basic(tmp_path):
    net = _create_test_model().cuda()
    optimizer = optim.Adam(net.parameters(), lr=0.001)
    log_path = tmp_path / "category.prof.txt"

    with CategoryMemoryProfiler((net,), (optimizer,), log_path=log_path) as prof:
        x = torch.randn(5, 32, 1, 28, 28).cuda()
        y = net(x)
        loss = y.sum()
        loss.backward()
        optimizer.step()
        functional.reset_net(net)
        prof.export()
    assert log_path.stat().st_size > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_layer_wise_profiling(tmp_path):
    net = _create_test_model().cuda()
    log_path = tmp_path / "memory.prof.txt"
    data_path = tmp_path / "memory.prof.pt"
    with LayerWiseMemoryProfiler(
        (net,),
        model_names=("test_net",),
        search_mode=("submodules",),
        instances=(nn.Module,),
        device="cuda",
        log_path=log_path,
        data_path=data_path,
    ) as prof:
        x = torch.randn(15, 6, 1, 28, 28).cuda()
        y = net(x)
        loss = y.sum()
        loss.backward()
        functional.reset_net(net)
    prof.export(output=True)
    assert log_path.stat().st_size > 0
    assert data_path.stat().st_size > 0
    assert prof.hooks == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_time_profiling(tmp_path):
    net = _create_test_model().cuda()
    log_path = tmp_path / "time.prof.txt"
    with LayerWiseFPCUDATimeProfiler(
        (net,),
        model_names=("test_net",),
        search_mode=("submodules",),
        instances=(nn.Module,),
        warmup=5,
        log_path=log_path,
    ) as prof:
        net.eval()
        with torch.no_grad():
            for _ in range(10):
                x = torch.randn(7, 8, 1, 28, 28).cuda()
                _ = net(x)
                functional.reset_net(net)
    prof.export(output=True)
    assert log_path.stat().st_size > 0
    assert prof.hooks == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_exception_safety(tmp_path):
    net = _create_test_model().cuda()
    profiler = LayerWiseFPCUDATimeProfiler(
        (net,),
        model_names=("test_net",),
        search_mode=("submodules",),
        instances=(nn.Module,),
        warmup=5,
        log_path=tmp_path / "exception.prof.txt",
    )

    with pytest.raises(RuntimeError):
        with profiler:
            x = torch.randn(8, 32, 1, 28, 28).cuda()
            net(x)
            raise RuntimeError("Simulate an exception.")
    assert profiler.hooks == []


@pytest.mark.parametrize(
    "profiler_cls", [LayerWiseFPCUDATimeProfiler, LayerWiseBPCUDATimeProfiler]
)
def test_cuda_time_profiler_export_skips_modules_without_timed_calls(
    tmp_path, profiler_cls
):
    profiler = profiler_cls(
        nn.Sequential(nn.Linear(2, 2), nn.ReLU()),
        instances=nn.Module,
        warmup=2,
        log_path=tmp_path / "p.txt",
    )
    assert [name for name, _ in profiler._selected_modules()] == [
        "net0's 0",
        "net0's 1",
    ]

    # Nothing recorded, then only calls that warmup discards: no rows at all.
    assert profiler.export(output=False) == []
    profiler.result["net0's 0"] = [1.0, 2.0]
    assert profiler.export(output=False) == []

    # A module with a timed call left is exported; the short one is skipped.
    profiler.result["net0's 0"].append(6.0)
    profiler.result["net0's 1"] = [3.0, 4.0]
    assert profiler.export(output=False) == [("net0's 0", 6.0)]
    profiler.export(output=True)
    log = (tmp_path / "p.txt").read_text()
    assert "net0's 0" in log and "net0's 1" not in log

    # warmup=0 keeps every recorded call.
    profiler.warmup = 0
    assert profiler.export(output=False) == [("net0's 1", 3.5), ("net0's 0", 3.0)]


def test_hook_profiler_failed_constructor_does_not_warn_on_collection(tmp_path):
    messages = []
    hook = sys.unraisablehook
    sys.unraisablehook = messages.append
    try:
        with pytest.raises(ValueError, match="search_mode"):
            LayerWiseFPCUDATimeProfiler(
                (nn.Linear(2, 2),),
                search_mode=("self", "self"),
                log_path=tmp_path / "p.txt",
            )
        gc.collect()
    finally:
        sys.unraisablehook = hook

    assert messages == []

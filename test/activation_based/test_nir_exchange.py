import copy
import re
from pathlib import Path

import pytest

nir = pytest.importorskip("nir")
pytest.importorskip("nirtorch")

import numpy as np
import torch
import torch.nn as nn

from spikingjelly.activation_based import base, functional, layer, neuron, nir_exchange
from spikingjelly.activation_based.functional.conv_bn_fusion import (
    fuse_conv_bn_eval_modules,
)


@pytest.mark.parametrize("step_mode", ["s", "m"])
def test_existing_nodes_round_trip(tmp_path: Path, step_mode: str):
    torch.manual_seed(0)
    net = nn.Sequential(
        layer.Conv2d(2, 3, 3, padding=1),
        neuron.IFNode(v_threshold=0.5, v_reset=0.0),
        layer.AvgPool2d(2),
        layer.Flatten(),
        layer.Linear(3 * 4 * 4, 4),
        neuron.ParametricLIFNode(init_tau=2.0, v_reset=0.0),
    )
    functional.set_step_mode(net, step_mode)
    shape = (2, 2, 8, 8) if step_mode == "s" else (3, 2, 2, 8, 8)
    x = torch.rand(shape)
    path = tmp_path / "model.nir"

    nir_exchange.export_to_nir(net, x, path)
    restored = nir_exchange.import_from_nir(path, step_mode=step_mode)

    functional.reset_net(net)
    expected = net(x)
    actual, _ = restored(x)
    torch.testing.assert_close(actual, expected)

    restored_conv = next(m for m in restored.modules() if isinstance(m, layer.Conv2d))
    assert restored_conv.in_channels == 2
    assert restored_conv.out_channels == 3


@pytest.mark.parametrize("step_mode", ["s", "m"])
def test_conv1d_cuba_lif_round_trip(tmp_path: Path, step_mode: str):
    torch.manual_seed(1)
    net = nn.Sequential(
        layer.Conv1d(2, 3, 3, padding=1),
        neuron.CUBALIFNode(
            c_decay=0.5,
            v_decay=0.75,
            v_threshold=0.5,
            v_reset=0.0,
        ),
    )
    functional.set_step_mode(net, step_mode)
    shape = (2, 2, 8) if step_mode == "s" else (4, 2, 2, 8)
    x = torch.rand(shape)

    path = tmp_path / "conv1d-cuba-lif.nir"
    nir_exchange.export_to_nir(net, x, path)
    graph = nir.read(path)
    restored = nir_exchange.import_from_nir(path, step_mode=step_mode)

    functional.reset_net(net)
    expected = net(x)
    actual, _ = restored(x)
    torch.testing.assert_close(actual, expected)
    assert any(isinstance(node, nir.Conv1d) for node in graph.nodes.values())
    assert any(isinstance(node, nir.CubaLIF) for node in graph.nodes.values())


def test_linear_without_bias_round_trip():
    net = nn.Sequential(layer.Linear(3, 2, bias=False))
    x = torch.rand(4, 3)

    graph = nir_exchange.export_to_nir(net, x)
    restored = nir_exchange.import_from_nir(graph)

    actual, _ = restored(x)
    torch.testing.assert_close(actual, net(x))
    assert any(isinstance(node, nir.Linear) for node in graph.nodes.values())


def test_integer_if_parameters_import_as_floats():
    graph = nir.NIRGraph.from_list(
        nir.IF(
            r=np.full(2, 10_000, dtype=np.int64),
            v_threshold=np.ones(2, dtype=np.int64),
            v_reset=np.zeros(2, dtype=np.int64),
        )
    )
    model = nir_exchange.import_from_nir(graph)

    output, _ = model(torch.full((1, 2), 0.6))
    assert torch.count_nonzero(output) == 0


def test_imported_state_is_explicit():
    dt = 1e-4
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input({"input": np.array([2])}),
            "if": nir.IF(
                r=np.full(2, 1.0 / dt),
                v_threshold=np.ones(2),
                v_reset=np.zeros(2),
            ),
            "output": nir.Output({"output": np.array([2])}),
        },
        edges=[("input", "if"), ("if", "if"), ("if", "output")],
        type_check=False,
    )
    model = nir_exchange.import_from_nir(graph, dt=dt, dtype=torch.float64)
    x = torch.full((1, 2), 0.6, dtype=torch.float64)

    first, state = model(x)
    continued, _ = model(x, state)
    fresh, _ = model(x)

    assert torch.count_nonzero(first) == 0
    assert torch.count_nonzero(continued) == continued.numel()
    assert torch.equal(fresh, first)
    assert first.dtype == torch.float64
    assert list(base.memories(model)) == [0.0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_plif_cuda_round_trip():
    net = nn.Sequential(neuron.ParametricLIFNode(v_reset=0.0)).cuda()
    x = torch.rand(2, 3, device="cuda")

    graph = nir_exchange.export_to_nir(net, x)
    restored = nir_exchange.import_from_nir(graph, device="cuda")

    functional.reset_net(net)
    expected = net(x)
    actual, _ = restored(x)
    torch.testing.assert_close(actual, expected)


def test_export_preserves_memories():
    net = nn.Sequential(neuron.LIFNode(tau=2.0, v_reset=0.0))
    x = torch.full((1, 2), 0.75)
    net(x)
    before = [value.clone() for value in base.memories(net)]

    nir_exchange.export_to_nir(net, x)

    after = list(base.memories(net))
    assert all(
        torch.equal(expected, actual)
        for expected, actual in zip(before, after, strict=True)
    )


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("fuse_bn", [False, True])
def test_export_restores_memories_when_tracing_fails(nested: bool, fuse_bn: bool):
    class FailingNet(base.MemoryModule):
        def __init__(self):
            super().__init__()
            self.register_memory("trace_count", torch.tensor(0))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.trace_count.add_(1)
            raise RuntimeError("trace failed")

    net = FailingNet()
    held = net.trace_count
    model = nn.Sequential(nn.ReLU(), net) if nested else net
    if fuse_bn:
        model.eval()
    with pytest.raises(RuntimeError, match="trace failed"):
        nir_exchange.export_to_nir(model, torch.rand(1, 2), fuse_bn=fuse_bn)
    assert net.trace_count is held
    assert torch.equal(held, torch.tensor(0))


@pytest.mark.parametrize("fail_at", [None, 1, 2])
def test_export_releases_shape_trace_constants(fail_at):
    offsets = []
    user_tensor = torch.ones(2)

    class Net(base.MemoryModule):
        def forward(self, x):
            offsets.append(self.offset)
            x = x + self.offset
            if len(offsets) == 1:
                self._tensor_constant_user = user_tensor
            if len(offsets) == fail_at:
                raise RuntimeError("after capture")
            return self.linear(x)

    net = Net()
    net.linear = nn.Linear(2, 2)
    net.eval()
    net._tensor_constant0 = user_tensor
    leaf = torch.ones(2, requires_grad=True)
    net.register_memory("offset", None)
    net.offset = offset = leaf * 2
    x = torch.zeros(1, 2)
    if fail_at is None:
        nir_exchange.export_to_nir(net, x)
    else:
        with pytest.raises(RuntimeError, match="after capture"):
            nir_exchange.export_to_nir(net, x)

    assert len(offsets) == (fail_at or 2)
    assert all(value is not offsets[0] for value in vars(net).values())
    assert net._tensor_constant0 is net._tensor_constant_user is user_tensor
    assert net.offset is offset
    net.offset.sum().backward()
    torch.testing.assert_close(leaf.grad, torch.full_like(leaf, 2.0))


def test_fuse_bn_preserves_memories_traced_by_fusion():
    class CountingNet(base.MemoryModule):
        def __init__(self):
            super().__init__()
            self.register_memory("trace_count", torch.tensor(0))
            self.conv = layer.Conv2d(2, 2, 3, padding=1, bias=False)
            self.bn = layer.BatchNorm2d(2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.trace_count.add_(1)
            return self.bn(self.conv(x))

    net = CountingNet().eval()
    held = net.trace_count
    leaf = torch.zeros(2, requires_grad=True)
    net.register_memory("state", torch.zeros(2))
    net.state = state = leaf * 2

    nir_exchange.export_to_nir(net, torch.rand(1, 2, 8, 8), fuse_bn=True)

    assert net.trace_count is held
    assert torch.equal(held, torch.tensor(0))
    assert net.state is state
    net.state.sum().backward()
    assert torch.equal(leaf.grad, torch.full((2,), 2.0))


@pytest.mark.parametrize("fuse_bn", [False, True])
def test_export_keeps_memory_objects_and_queues(fuse_bn: bool):
    class Net(base.MemoryModule):
        def __init__(self):
            super().__init__()
            self.register_memory("count", torch.tensor(0))
            self.register_memory("queue", base.TensorQueue([torch.zeros(2)]))
            self.conv = layer.Conv2d(2, 2, 3, padding=1, bias=False)
            self.node = neuron.LIFNode(tau=2.0, v_reset=0.0)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.count.add_(1)
            self.queue[0].add_(1)
            self.queue.append(torch.ones(2))
            return self.node(self.conv(x))

    net = Net().eval()
    held_count = net.count
    held_queue = net.queue
    held_item = held_queue[0]

    nir_exchange.export_to_nir(net, torch.rand(1, 2, 8, 8), fuse_bn=fuse_bn)

    assert net.count is held_count
    assert torch.equal(held_count, torch.tensor(0))
    assert net.queue is held_queue
    assert len(held_queue) == 1
    assert held_queue[0] is held_item
    assert torch.equal(held_item, torch.zeros(2))


def test_exports_linear_subclass_with_mapped_child():
    class Net(nn.Linear):
        def __init__(self):
            super().__init__(2, 2)
            self.proj = nn.Linear(2, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x)

    net = Net()
    x = torch.rand(1, 2)
    graph = nir_exchange.export_to_nir(net, x)
    restored = nir_exchange.import_from_nir(graph)
    actual, _ = restored(x)
    torch.testing.assert_close(actual, net(x))


@pytest.mark.parametrize("container", ["root", "block", "step_mode", "recurrent"])
def test_preserves_trace_error_after_discarded_relu(container: str):
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.relu = nn.ReLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.relu(x)
            return x if x.sum() > 0 else -x

    net = Block()
    if container == "block":
        net = nn.Sequential(net)
    elif container == "step_mode":
        net = nn.Sequential(layer.StepModeContainer(False, "s", net))
    elif container == "recurrent":
        net = layer.ElementWiseRecurrentContainer(net, lambda y, x: x)

    with pytest.raises(torch.fx.proxy.TraceError, match="control flow"):
        nir_exchange.export_to_nir(net, torch.rand(1, 2))


def test_preserves_traced_step_module_tuple_output():
    class Pair(nn.Module, base.StepModule):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return x.sin(), x

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.pair = Pair()
            self.relu = nn.ReLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.pair(x)
            return self.relu(y[1]) if isinstance(y, tuple) else x

    with pytest.raises(NotImplementedError, match="'relu' .*ReLU"):
        nir_exchange.export_to_nir(Net(), torch.rand(1, 2))


def test_rejects_unrepresentable_models():
    with pytest.raises(NotImplementedError, match="soft reset"):
        nir_exchange.export_to_nir(
            nn.Sequential(neuron.LIFNode(v_reset=None)), torch.rand(1, 2)
        )

    with pytest.raises(NotImplementedError, match="Grouped convolutions"):
        nir_exchange.export_to_nir(
            nn.Sequential(layer.Conv2d(2, 2, 3, groups=2)),
            torch.rand(1, 2, 5, 5),
        )

    with pytest.raises(NotImplementedError, match="AvgPool2d"):
        nir_exchange.export_to_nir(
            nn.Sequential(layer.AvgPool2d(2, padding=1, count_include_pad=False)),
            torch.rand(1, 2, 5, 5),
        )


@pytest.mark.parametrize(
    "module",
    [
        nn.BatchNorm2d(2),
        nn.MaxPool2d(2),
        nn.ReLU(),
        nn.Identity(),
        layer.BatchNorm2d(2),
        layer.MaxPool2d(2),
        layer.AdaptiveAvgPool2d(1),
        neuron.QIFNode(),
        neuron.LIAFNode(act=nn.ReLU(), threshold_related=False),
    ],
    ids=lambda module: f"{type(module).__module__}.{type(module).__name__}",
)
@pytest.mark.parametrize("step_mode", ["s", "m"])
def test_reports_unsupported_module(module: nn.Module, step_mode: str):
    module = copy.deepcopy(module)
    net = nn.Sequential()
    net.add_module("conv", layer.Conv2d(2, 2, 3, padding=1))
    net.add_module("unsupported", module)
    functional.set_step_mode(net, step_mode)
    shape = (1, 2, 8, 8) if step_mode == "s" else (3, 1, 2, 8, 8)
    expected = f"'unsupported' ({type(module).__module__}.{type(module).__qualname__})"

    with pytest.raises(NotImplementedError, match=re.escape(expected)):
        nir_exchange.export_to_nir(net.eval(), torch.rand(shape))


@pytest.mark.parametrize(
    "net",
    [
        nn.BatchNorm2d(2),
        nn.MaxPool2d(2),
        nn.ReLU(),
        nn.Identity(),
        layer.BatchNorm2d(2),
        layer.MaxPool2d(2),
        neuron.QIFNode(),
        neuron.NonSpikingIFNode(),
        neuron.LIAFNode(act=nn.ReLU(), threshold_related=False),
    ],
    ids=lambda net: f"{type(net).__module__}.{type(net).__name__}",
)
@pytest.mark.parametrize("fuse_bn", [False, True])
def test_reports_unsupported_root_module(net: nn.Module, fuse_bn: bool):
    cls = type(net)
    expected = f"'{cls.__name__}' ({cls.__module__}.{cls.__qualname__})"
    children = dict(net.named_children())

    with pytest.raises(NotImplementedError, match=re.escape(expected)):
        nir_exchange.export_to_nir(net.eval(), torch.rand(1, 2, 8, 8), fuse_bn=fuse_bn)
    assert dict(net.named_children()) == children


@pytest.mark.parametrize(
    "error", [RuntimeError, TypeError, ValueError], ids=lambda error: error.__name__
)
def test_preserves_custom_step_module_error(error: type[Exception]):
    class Failing(nn.Module, base.StepModule):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            raise error("invalid configuration")

    with pytest.raises(error, match="invalid configuration"):
        nir_exchange.export_to_nir(
            nn.Sequential(nn.ReLU(), Failing()), torch.rand(1, 2)
        )

    with pytest.raises(error, match="invalid configuration"):
        nir_exchange.export_to_nir(Failing(), torch.rand(1, 2))


def test_preserves_custom_step_module_length_error():
    class Scale(nn.Module, base.StepModule):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x / len(x)

    with pytest.raises(RuntimeError, match="'len' is not supported"):
        nir_exchange.export_to_nir(
            nn.Sequential(layer.Linear(2, 2), Scale()), torch.rand(1, 2)
        )


def test_preserves_container_tracing_error():
    with pytest.raises(ValueError, match="We cannot vmap over non-Tensor arguments"):
        nir_exchange.export_to_nir(
            layer.TLastSeqToANNContainer(nn.ReLU()), torch.rand(1, 2, 4, 4)
        )


@pytest.mark.parametrize("norm", [nn.BatchNorm2d, layer.BatchNorm2d])
def test_reports_unsupported_modules_until_tracing_fails(norm: type[nn.Module]):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = nn.Sequential(layer.Conv2d(2, 2, 1), norm(2))
            self.pool = layer.MaxPool2d(1)
            self.act = nn.ReLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.act(self.act(self.pool(self.block(x))))

    with pytest.raises(NotImplementedError) as error:
        nir_exchange.export_to_nir(Net().eval(), torch.rand(1, 2, 4, 4))
    message = str(error.value)
    assert message.count("'block.1'") == 1
    for name in ("'pool'", "'act'"):
        assert message.count(name) == (1 if norm is nn.BatchNorm2d else 0)
    assert "'block.0'" not in message


@pytest.mark.parametrize("step_container", [False, True])
def test_exports_unmapped_modules_that_add_no_operation(step_container: bool):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = layer.Conv2d(2, 2, 3)
            if step_container:
                self.conv = layer.StepModeContainer(False, "s", self.conv)
            self.dropout = layer.Dropout(0.5)
            self.unused = nn.BatchNorm2d(2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.dropout(self.conv(x))

    graph = nir_exchange.export_to_nir(Net().eval(), torch.rand(1, 2, 5, 5))
    assert sum(isinstance(node, nir.Conv2d) for node in graph.nodes.values()) == 1
    assert len(graph.nodes) == 3


def test_reports_unsupported_module_when_tracing_fails_later():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = layer.BatchNorm2d(2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.norm(x)
            return x if x.sum() > 0 else -x

    with pytest.raises(NotImplementedError, match="'norm'"):
        nir_exchange.export_to_nir(Net().eval(), torch.rand(1, 2, 4, 4))


def test_rejects_invalid_if_parameters():
    graph = nir.NIRGraph.from_list(
        nir.IF(
            r=np.full(2, 1e4),
            v_threshold=np.array([1.0, 2.0]),
            v_reset=np.zeros(2),
        )
    )
    with pytest.raises(ValueError, match="uniform"):
        nir_exchange.import_from_nir(graph)

    heterogeneous_r = nir.NIRGraph.from_list(
        nir.IF(
            r=np.array([1e4, 1e4 + 0.01]),
            v_threshold=np.ones(2),
            v_reset=np.zeros(2),
        )
    )
    with pytest.raises(ValueError, match=re.escape("nir.IF.r must be uniform")):
        nir_exchange.import_from_nir(heterogeneous_r)

    incompatible_r = nir.NIRGraph.from_list(
        nir.IF(
            r=np.full(2, 1e4 + 0.05),
            v_threshold=np.ones(2),
            v_reset=np.zeros(2),
        )
    )
    with pytest.raises(ValueError, match=re.escape("nir.IF.r must equal")):
        nir_exchange.import_from_nir(incompatible_r)


@pytest.mark.parametrize(
    ("tau", "r", "match"),
    [(0.5e-4, 1.0, "greater than 1"), (np.inf, np.inf, "finite")],
)
def test_rejects_invalid_lif_time_constants(tau: float, r: float, match: str):
    graph = nir.NIRGraph.from_list(
        nir.LIF(
            tau=np.full(2, tau),
            r=np.full(2, r),
            v_leak=np.zeros(2),
            v_threshold=np.ones(2),
            v_reset=np.zeros(2),
        )
    )
    with pytest.raises(ValueError, match=match):
        nir_exchange.import_from_nir(graph)


def test_batch_norm_error_points_to_fuse_bn():
    net = nn.Sequential(
        layer.Conv2d(2, 2, 3, padding=1, bias=False),
        layer.BatchNorm2d(2),
        neuron.LIFNode(tau=2.0),
    ).eval()
    x = torch.rand(1, 2, 8, 8)

    with pytest.raises(NotImplementedError, match="fuse_bn=True"):
        nir_exchange.export_to_nir(net, x)
    with pytest.raises(NotImplementedError) as error:
        nir_exchange.export_to_nir(nn.Sequential(nn.ReLU()).eval(), torch.rand(1, 2))
    assert "fuse_bn" not in str(error.value)


@pytest.mark.parametrize(
    "net", [nn.Linear(4, 3), layer.Linear(4, 3), nn.AvgPool2d(2), layer.AvgPool2d(2)]
)
def test_fuse_bn_preserves_mapped_root(net: nn.Module):
    net.eval()
    x = torch.rand(1, 2, 4, 4)
    expected = nir_exchange.export_to_nir(net, x)
    node = nir_exchange.export_to_nir(net, x, fuse_bn=True)
    assert type(node) is type(expected)
    # A standalone pooling node has no input shape for NIR to infer.
    graph = nir.NIRGraph.from_list(node, type_check=False)
    actual, _ = nir_exchange.import_from_nir(graph)(x)
    torch.testing.assert_close(actual, net(x))


@pytest.mark.parametrize("step_mode", ["s", "m"])
def test_fuse_bn_root_step_mode_container(step_mode: str):
    net = layer.StepModeContainer(
        False, step_mode, nn.Conv2d(2, 3, 1), nn.BatchNorm2d(3)
    ).eval()
    x = torch.rand(1, 2, 4, 4)
    if step_mode == "m":
        with pytest.raises(NotImplementedError, match="BatchNorm2d"):
            nir_exchange.export_to_nir(net, x.unsqueeze(0), fuse_bn=True)
    else:
        graph = nir_exchange.export_to_nir(net, x, fuse_bn=True)
        actual, _ = nir_exchange.import_from_nir(graph)(x)
        torch.testing.assert_close(actual, net(x))


@pytest.mark.parametrize(
    "net",
    [
        nn.Sequential(
            layer.Conv2d(2, 2, 3, padding=1, bias=False), layer.BatchNorm2d(2)
        ),
        nn.AvgPool2d(2),
    ],
)
def test_fuse_bn_requires_an_eval_model(net: nn.Module):
    with pytest.raises(ValueError, match="eval"):
        nir_exchange.export_to_nir(net, torch.rand(1, 2, 8, 8), fuse_bn=True)
    assert net.training


def test_fuse_bn_keeps_unfusable_batch_norm_unsupported():
    linear_bn = nn.Sequential(layer.Linear(4, 4), layer.BatchNorm1d(4)).eval()
    with pytest.raises(NotImplementedError) as error:
        nir_exchange.export_to_nir(linear_bn, torch.rand(1, 4), fuse_bn=True)
    assert "fuse_bn" not in str(error.value)

    no_stats = nn.Sequential(
        nn.Conv2d(2, 2, 3, padding=1, bias=False),
        nn.BatchNorm2d(2, track_running_stats=False),
    ).eval()
    with pytest.raises(ValueError, match="running stats"):
        nir_exchange.export_to_nir(no_stats, torch.rand(1, 2, 8, 8), fuse_bn=True)


@pytest.mark.parametrize("step_container", [False, True])
def test_fuse_bn_matches_explicit_fusion_and_keeps_net(
    tmp_path: Path, step_container: bool
):
    torch.manual_seed(0)
    conv = layer.Conv2d(2, 3, 3, padding=1, bias=False)
    bn = layer.BatchNorm2d(3)
    layers = [conv, bn]
    if step_container:
        layers = [layer.StepModeContainer(False, "s", conv, bn)]
    net = nn.Sequential(
        *layers,
        neuron.LIFNode(tau=2.0, v_reset=0.0),
        layer.Flatten(),
    ).eval()
    with torch.no_grad():
        bn.running_mean.normal_()
        bn.running_var.uniform_(0.5, 1.5)
    x = torch.rand(1, 2, 8, 8) * 4.0
    path = tmp_path / "fused.nir"

    graph = nir_exchange.export_to_nir(net, x, path, fuse_bn=True)
    explicit = nir_exchange.export_to_nir(
        fuse_conv_bn_eval_modules(copy.deepcopy(net)), x
    )

    assert bn in net.modules()
    assert not net.training
    assert sorted(graph.nodes) == sorted(explicit.nodes)
    for name, node in graph.nodes.items():
        other = explicit.nodes[name]
        assert type(node) is type(other)
        if isinstance(node, nir.Conv2d):
            assert np.array_equal(node.weight, other.weight)
            assert np.array_equal(node.bias, other.bias)

    functional.reset_net(net)
    with torch.no_grad():
        expected = net(x)
    actual, _ = nir_exchange.import_from_nir(path, step_mode="s")(x)
    torch.testing.assert_close(actual, expected)


def test_rejects_invalid_public_arguments():
    graph = nir.NIRGraph.from_list(
        nir.IF(
            r=np.full(2, 1e4),
            v_threshold=np.ones(2),
            v_reset=np.zeros(2),
        )
    )
    with pytest.raises(ValueError, match="positive"):
        nir_exchange.import_from_nir(graph, dt=0.0)
    with pytest.raises(ValueError, match="step_mode"):
        nir_exchange.import_from_nir(graph, step_mode="invalid")
    with pytest.raises(ValueError, match="positive"):
        nir_exchange.export_to_nir(nn.Identity(), torch.rand(1, 2), dt=0.0)


def test_rejects_recurrent_multistep():
    node = nir.IF(
        r=np.full(2, 1e4),
        v_threshold=np.ones(2),
        v_reset=np.zeros(2),
    )
    recurrent = nir.NIRGraph(
        nodes={"if": node},
        edges=[("if", "if")],
        type_check=False,
    )
    with pytest.raises(NotImplementedError, match="step_mode='s'"):
        nir_exchange.import_from_nir(recurrent, step_mode="m")


@pytest.mark.parametrize(
    ("field", "values"),
    [
        ("r", np.array([4.0, 4.0 + 1e-6])),
        ("w_in", np.array([2.0, 2.0 + 1e-6])),
        ("v_leak", np.array([0.0, 1e-12])),
    ],
)
def test_rejects_heterogeneous_cuba_lif_parameters(field: str, values: np.ndarray):
    node = nir.CubaLIF(
        tau_syn=np.full(2, 2e-4),
        tau_mem=np.full(2, 4e-4),
        r=np.full(2, 4.0),
        v_leak=np.zeros(2),
        v_threshold=np.ones(2),
        v_reset=np.zeros(2),
        w_in=np.full(2, 2.0),
    )
    setattr(node, field, values)

    with pytest.raises(
        ValueError, match=re.escape(f"nir.CubaLIF.{field} must be uniform")
    ):
        nir_exchange.import_from_nir(nir.NIRGraph.from_list(node))


def test_rejects_incompatible_cuba_lif_parameters():
    incompatible = nir.CubaLIF(
        tau_syn=np.full(2, 2e-4),
        tau_mem=np.full(2, 4e-4),
        r=np.full(2, 4.0 + 2e-5),
        v_leak=np.zeros(2),
        v_threshold=np.ones(2),
        v_reset=np.zeros(2),
        w_in=np.full(2, 2.0),
    )
    with pytest.raises(ValueError, match=re.escape("nir.CubaLIF.r must equal")):
        nir_exchange.import_from_nir(nir.NIRGraph.from_list(incompatible))

    non_finite = nir.CubaLIF(
        tau_syn=np.full(2, np.inf),
        tau_mem=np.full(2, 4e-4),
        r=np.full(2, 4.0),
        v_leak=np.zeros(2),
        v_threshold=np.ones(2),
        v_reset=np.zeros(2),
        w_in=np.full(2, np.inf),
    )
    with pytest.raises(ValueError, match="finite"):
        nir_exchange.import_from_nir(nir.NIRGraph.from_list(non_finite))

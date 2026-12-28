import copy
import operator
import os
import re
from pathlib import Path

import pytest

nir = pytest.importorskip("nir")
pytest.importorskip("nirtorch")

import numpy as np
import torch
import torch.nn as nn

from spikingjelly.activation_based import (
    base,
    functional,
    layer,
    monitor,
    neuron,
    nir_exchange,
    surrogate,
)
from spikingjelly.activation_based.ann2snn.modules import (
    ChannelVoltageScaler,
    VoltageScaler,
)


@pytest.mark.parametrize("delay_steps", [0, 2], ids=["direct", "delayed"])
@torch.no_grad()
def test_linear_lif_100_steps(tmp_path: Path, delay_steps: int):
    # Binary fractions keep threshold decisions independent of reduction order.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(20261224)
        fc = layer.Linear(784, 10, bias=False)
        fc.weight.copy_(torch.randint(-3, 6, (10, 784)) / 16)
        x = (torch.rand(100, 1, 784) < 0.035).float()
    fc.weight[:, 0] = torch.tensor([1, 1.125, 0.75, -0.5, 0, 0, 0, 0, 0, 0])
    x[:2].zero_()
    x[0, 0, 0] = 1
    lif = neuron.LIFNode(tau=2.0, v_threshold=0.5, store_v_seq=True)
    net = nn.Sequential(fc, lif)
    if delay_steps:
        net.append(layer.Delay(delay_steps))
        x = torch.cat([x, torch.zeros_like(x[:delay_steps])])  # Drain the queue.
    net.eval()
    functional.set_step_mode(net, "m")
    path = tmp_path / "readout.nir"
    dt = 0.001
    nir_exchange.export_to_nir(net, x, path, dt=dt)

    graph = nir.read(path)
    (linear,) = [n for n in graph.nodes.values() if isinstance(n, nir.Linear)]
    (name,) = [k for k, n in graph.nodes.items() if isinstance(n, nir.LIF)]
    np.testing.assert_array_equal(linear.weight, fc.weight.numpy())
    np.testing.assert_array_equal(graph.nodes[name].tau, np.full(10, 0.002))
    if delay_steps:
        (delay,) = [n for n in graph.nodes.values() if isinstance(n, nir.Delay)]
        np.testing.assert_array_equal(delay.delay, np.full(10, 2.0))

    # Replay the file one step at a time, independently of SJ's multi-step kernel.
    model = nir_exchange.import_from_nir(graph, dt=dt).eval()
    state = None
    spikes, voltages = [], []
    for step in x:
        y, state = model(step, state)
        spikes.append(y)
        voltages.append(state[name][0])

    currents = x.numpy() @ linear.weight.T
    v = np.zeros_like(currents[0])
    trace = np.empty_like(currents)
    expected = np.zeros_like(currents)
    for t, current in enumerate(currents):
        v = v + (current - v) / 2
        fired = v >= 0.5
        v[fired] = 0
        trace[t] = v
        if t < 100:
            expected[t + delay_steps] = fired
    assert expected[delay_steps, 0, :4].tolist() == [1, 1, 0, 0]
    assert expected[-2:].any()
    np.testing.assert_array_equal(net(x).numpy(), expected)
    np.testing.assert_array_equal(torch.stack(spikes).numpy(), expected)
    np.testing.assert_array_equal(lif.v_seq.numpy(), trace)
    np.testing.assert_array_equal(torch.stack(voltages).numpy(), trace)


class _Feedback(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.project = layer.Linear(weight.shape[1], weight.shape[0], bias=False)
        self.project.weight = nn.Parameter(weight.clone(), requires_grad=False)

    def forward(self, previous, current):
        return current + self.project(previous)


# Fixed-weight connectivity from CRAFT-THU/ActiveN, doc/workloads.md at 0a5d9b1d.
# These tests exercise SJ LIF dynamics, without hardware-specific learning rules.
@torch.no_grad()
def _check_recurrent_population(
    tmp_path: Path,
    inputs: torch.Tensor,
    projection: torch.Tensor,
    feedback: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    size = feedback.shape[0]
    linear = layer.Linear(inputs.shape[-1], size, bias=False)
    linear.weight.copy_(projection)
    lif = neuron.LIFNode(tau=2.0, decay_input=False)
    loop = layer.ElementWiseRecurrentContainer(lif, _Feedback(feedback))
    step = nn.Sequential(linear, loop).eval()
    path = tmp_path / "step.nir"
    nir_exchange.export_to_nir(step, inputs[0], path, dt=dt)
    graph = nir.read(path)
    (source,) = graph.inputs
    (sink,) = graph.outputs
    (key,) = [k for k, n in graph.nodes.items() if isinstance(n, nir.LIF)]
    (project,) = [b for a, b in graph.edges if a == source]
    (back,) = [b for a, b in graph.edges if a == key and b != sink]
    assert set(graph.edges) == {
        (source, project),
        (project, key),
        (key, back),
        (back, key),
        (key, sink),
    }
    np.testing.assert_array_equal(graph.input_type[source], [inputs.shape[-1]])
    np.testing.assert_array_equal(graph.nodes[project].weight, projection.numpy())
    np.testing.assert_array_equal(graph.nodes[back].weight, feedback.numpy())
    np.testing.assert_array_equal(graph.nodes[key].tau, np.full(size, 2 * dt))
    restored = nir_exchange.import_from_nir(graph, dt=dt).eval()

    # Independently import the same topology with the feedback edge inside NIR.
    recurrent = nir.NIRGraph(
        nodes={
            "input": nir.Input(np.array([inputs.shape[-1]])),
            "project": nir.Linear(projection.numpy()),
            "population": nir.LIF(
                tau=np.full(size, 2 * dt),
                r=np.full(size, 2.0),
                v_leak=np.zeros(size),
                v_threshold=np.ones(size),
            ),
            "feedback": nir.Linear(feedback.numpy()),
            "output": nir.Output(np.array([size])),
        },
        edges=[
            ("input", "project"),
            ("project", "population"),
            ("population", "feedback"),
            ("feedback", "population"),
            ("population", "output"),
        ],
    )
    nir.write(tmp_path / "recurrent.nir", recurrent)
    cyclic = nir_exchange.import_from_nir(tmp_path / "recurrent.nir", dt=dt).eval()
    v = np.zeros((1, size), dtype=np.float32)
    delivered = np.zeros_like(v)
    state = cyclic_state = None
    spikes = []
    for t, x in enumerate(inputs):
        v = v / 2 + (x.numpy() @ projection.numpy().T + delivered)
        fired = (v >= 1).astype(np.float32)
        v[fired == 1] = 0
        delivered = fired @ feedback.numpy().T
        previous = step(x)
        replay, state = restored(x, state)
        output, cyclic_state = cyclic(x, cyclic_state)
        for y, voltage in (
            (previous, lif.v),
            (replay, state[key][0]),
            (output, cyclic_state["population"][0]),
        ):
            np.testing.assert_array_equal(y.numpy(), fired, err_msg=f"spikes t={t}")
            np.testing.assert_array_equal(voltage.numpy(), v, err_msg=f"voltage t={t}")
        np.testing.assert_array_equal(
            state[f"{back}_prev_output"].numpy(), delivered, err_msg=f"feedback t={t}"
        )
        spikes.append(previous)
    return torch.stack(spikes).squeeze(1)


def test_activen_mnist_paired_populations(tmp_path: Path):
    # Pixels drive E, each E drives its paired I, and I inhibits all other E.
    projection = torch.zeros(800, 784)
    projection[:400] = 1 / 32
    projection[:400, :400].fill_diagonal_(1.125)
    projection[399, 783] = 1.25
    feedback = torch.zeros(800, 800)
    feedback[400:, :400].fill_diagonal_(1.0)
    feedback[:400, 400:].fill_(-0.5).fill_diagonal_(0.0)
    x = torch.zeros(8, 1, 784)
    x[0, 0, 0] = 1
    x[2, 0, :2] = 1  # I0 suppresses E1 but spares E0.
    x[6, 0, 783] = 1

    spikes = _check_recurrent_population(tmp_path, x, projection, feedback, dt=0.0005)
    assert spikes.nonzero().tolist() == [
        [0, 0],
        [1, 400],
        [2, 0],
        [3, 400],
        [6, 399],
        [7, 799],
    ]


@torch.no_grad()
def test_activen_brunel_subthreshold_transition(tmp_path: Path):
    # Brunel's 0.1 ms free step in datagen/brunel.py. Columns are voltage,
    # E current and drive, I current and drive, then two incoming impulses.
    p11, p21, p33 = 0.73571599, 0.0735716, 0.99004984
    p31, p32 = 1.62854485e-5, 3.42639716e-4
    transition = layer.Linear(7, 5, bias=False)
    transition.weight.copy_(
        torch.tensor(
            [
                [p33, p32, p31, p32, p31, 0, 0],
                [0, p11, p21, 0, 0, 0, 0],
                [0, 0, p11, 0, 0, 1, 0],
                [0, 0, 0, p11, p21, 0, 0],
                [0, 0, 0, 0, p11, 0, 1],
            ]
        )
    )
    path = tmp_path / "alpha.nir"
    nir_exchange.export_to_nir(transition, torch.zeros(2, 7), path, dt=1e-4)
    restored = nir_exchange.import_from_nir(path, dt=1e-4)

    # Opposite impulses isolate the two alpha currents without reaching threshold.
    state = torch.zeros(2, 5)
    state[:, 0] = torch.tensor([-2.0, 2.0])
    replay = reference = state
    for amplitude in [380.50766, 3403.364] + [0.0] * 10:
        incoming = torch.diag(torch.tensor([amplitude, -amplitude]))
        v, exc, de, inh, di = reference.unbind(1)
        reference = torch.stack(
            [
                p33 * v + p32 * (exc + inh) + p31 * (de + di),
                p11 * exc + p21 * de,
                p11 * de + incoming[:, 0],
                p11 * inh + p21 * di,
                p11 * di + incoming[:, 1],
            ],
            dim=1,
        )
        state = transition(torch.cat([state, incoming], dim=1))
        replay, _ = restored(torch.cat([replay, incoming], dim=1))
        torch.testing.assert_close(replay, reference, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(replay, state, rtol=0, atol=0)
    torch.testing.assert_close(replay[:, 0], torch.tensor([-0.5318434, 0.5318434]))


@pytest.mark.parametrize(
    "inh_degree,exc_weight", [(1, 0.375), (2, 0.25)], ids=["brunel", "morrison"]
)
def test_activen_fixed_indegree_feedback(
    tmp_path: Path, inh_degree: int, exc_weight: float
):
    # Scale to 80 E and 20 I cells at 5% or 10% fan-in. Repeat one excitatory
    # source per target while excluding self-connections.
    targets = torch.arange(100)[:, None]
    offsets = torch.tensor([1, 2, 3, 1, 4, 5, 6, 7])
    exc = (targets + offsets[: 4 * inh_degree]) % 80
    inh = 80 + (targets + torch.arange(1, inh_degree + 1)) % 20
    sources = torch.cat([exc, inh], dim=1)
    weights = torch.where(sources < 80, exc_weight, -0.5)
    feedback = torch.zeros(100, 100).scatter_add_(1, sources, weights)
    x = torch.zeros(12, 1, 100)
    x[0, 0, :4] = 1
    x[3, 0, 99] = 1
    x[7, 0, 4:7] = 1
    spikes = _check_recurrent_population(
        tmp_path, x, torch.eye(100), feedback, dt=0.0001
    )
    assert spikes[1, 0] == spikes[1, 80] == 1

    # Compute the reference from the edge list without aggregating duplicate edges.
    v = torch.zeros(100)
    previous = torch.zeros(100)
    for t, drive in enumerate(x[:, 0]):
        v = 0.5 * v + drive + (previous[sources] * weights).sum(1)
        previous = (v >= 1).float()
        v[previous.bool()] = 0
        torch.testing.assert_close(spikes[t], previous, rtol=0, atol=0)


@torch.no_grad()
def test_activen_morrison_parallel_synapses(tmp_path: Path):
    # Keep a separate output per synapse, including two different weights on 0 -> 1.
    send = layer.Linear(4, 5, bias=False, step_mode="m")
    receive = layer.Linear(5, 4, bias=False, step_mode="m")
    source = torch.tensor([0, 0, 1, 2, 3])
    target = torch.tensor([1, 1, 2, 3, 0])
    weights = torch.tensor([0.25, 0.75, 0.5, 1.0, -1.5])
    send.weight.zero_()[torch.arange(5), source] = weights
    receive.weight.zero_()[target, torch.arange(5)] = 1
    net = nn.Sequential(send, receive, layer.Delay(1, step_mode="m"))
    x = torch.eye(4).reshape(4, 1, 4)
    x = torch.cat([x, torch.zeros_like(x[:1])])
    path = tmp_path / "parallel.nir"
    nir_exchange.export_to_nir(net, x, path, dt=1e-4)
    graph = nir.read(path)
    (synapses,) = [
        n
        for n in graph.nodes.values()
        if isinstance(n, nir.Linear) and n.weight.shape == (5, 4)
    ]
    np.testing.assert_array_equal(synapses.weight[:, 0], [0.25, 0.75, 0, 0, 0])
    model = nir_exchange.import_from_nir(graph, dt=1e-4, step_mode="m")
    expected = torch.zeros_like(x)
    expected[torch.arange(1, 5), 0, [1, 2, 3, 0]] = torch.tensor([1.0, 0.5, 1.0, -1.5])
    actual, _ = model(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(net(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("add", [torch.add, operator.add])
@torch.no_grad()
def test_recurrent_self_loop(tmp_path: Path, add):
    net = layer.ElementWiseRecurrentContainer(neuron.IFNode(), add).eval()
    x = torch.tensor([[1.0, 0.0, -1.0, 0.0], [0.25, 0.75, 0.0, 0.0]]).T.unsqueeze(-1)
    path = tmp_path / "self.nir"
    nir_exchange.export_to_nir(net, x[0], path)
    graph = nir.read(path)
    (key,) = [k for k, n in graph.nodes.items() if isinstance(n, nir.IF)]
    assert (key, key) in graph.edges and len(graph.nodes) == 3
    restored = nir_exchange.import_from_nir(graph).eval()
    states = tuple(base.extract_memories(net))
    state = None
    spikes = []
    for step in x:
        (y,), states = net.functional_forward((step,), states)
        actual, state = restored(step, state)
        torch.testing.assert_close(actual, y, rtol=0, atol=0)
        torch.testing.assert_close(state[key][0], states[1], rtol=0, atol=0)
        spikes.append(actual)
    assert torch.stack(spikes).squeeze(-1).T.tolist() == [[1, 1, 0, 0], [0, 1, 1, 1]]
    assert net.y is None and net.sub_module.v == 0.0
    assert not restored(x[1, :1], None)[0].any()


@torch.no_grad()
def test_linear_recurrent_keeps_one_reduction(tmp_path: Path):
    net = layer.LinearRecurrentContainer(neuron.IFNode(), 1, 1).eval()
    net.rc.weight.copy_(torch.tensor([[1.0, 0.1]]))
    net.rc.bias.fill_(0.79999995)
    x = torch.tensor([2.0, 0.1, 0.0]).view(-1, 1, 1)
    path = tmp_path / "linear.nir"
    nir_exchange.export_to_nir(net, x[0], path)
    graph = nir.read(path)
    (rc,) = [n for n in graph.nodes.values() if isinstance(n, nir.Affine)]
    np.testing.assert_array_equal(rc.weight, net.rc.weight.numpy())
    np.testing.assert_array_equal(rc.bias, net.rc.bias.numpy())
    (key,) = [k for k, n in graph.nodes.items() if isinstance(n, nir.IF)]
    restored = nir_exchange.import_from_nir(graph).eval()
    split = neuron.IFNode().eval()
    previous = torch.zeros_like(x[0])
    actual, wrong = [], []
    state = None
    for current in x:
        expected = net(current)
        y, state = restored(current, state)
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
        torch.testing.assert_close(state[key][0], net.sub_module.v, rtol=0, atol=0)
        actual.append(y.item())
        # Adding the bias to the external projection first rounds step two up to 1.
        previous = split((current + net.rc.bias) + 0.1 * previous)
        wrong.append(previous.item())
    assert actual == [1, 0, 1] and wrong == [1, 1, 0]


@torch.no_grad()
def test_recurrent_blocks_with_different_widths_and_delay(tmp_path: Path):
    body = nn.Sequential(nn.Linear(3, 2, bias=False), neuron.IFNode())
    loop = layer.LinearRecurrentContainer(body, 3, 2, bias=False)
    loop.rc.weight.copy_(
        torch.tensor([[1, 0, 0, 0, 1], [0, 1, 0, 1, 0], [0, 0, 1, 0, 0]])
    )
    body[0].weight.copy_(torch.tensor([[1, 0, 1], [0, 1, 0]]))
    second = layer.ElementWiseRecurrentContainer(
        neuron.LIFNode(v_threshold=0.5), torch.add
    )
    net = nn.Sequential(
        layer.Delay(1), nn.Sequential(loop, second), layer.Delay(1)
    ).eval()
    x = torch.zeros(8, 2, 3)
    x[0, 0, 2] = x[0, 1, 1] = 1
    path = tmp_path / "blocks.nir"
    nir_exchange.export_to_nir(net, x[0], path)
    graph = nir.read(path)
    np.testing.assert_array_equal(next(iter(graph.input_type.values())), [3])
    np.testing.assert_array_equal(next(iter(graph.output_type.values())), [2])
    (first,) = [k for k, n in graph.nodes.items() if isinstance(n, nir.IF)]
    (last,) = [k for k, n in graph.nodes.items() if isinstance(n, nir.LIF)]
    restored = nir_exchange.import_from_nir(path).eval()
    state = None
    outputs = []
    for chunk in x.split(3):
        state = copy.deepcopy(state)
        for step in chunk:
            y, state = restored(step, state)
            torch.testing.assert_close(y, net(step), rtol=0, atol=0)
            torch.testing.assert_close(state[first][0], body[1].v, rtol=0, atol=0)
            torch.testing.assert_close(
                state[last][0], second.sub_module.v, rtol=0, atol=0
            )
            outputs.append(y)
    assert torch.stack(outputs).any()


@torch.no_grad()
def test_recurrent_first_step_uses_input_dtype():
    net = layer.LinearRecurrentContainer(neuron.IFNode(), 2, 2, bias=False).eval()
    net.rc.weight.copy_(torch.eye(2).repeat(1, 2))
    x = torch.tensor([[1.0, 0.5]])
    graph = nir_exchange.export_to_nir(net, x)
    model = nir_exchange.import_from_nir(graph).half().eval()
    state = None
    for step in (x, torch.zeros_like(x)):
        y, state = model(step.half(), state)
        torch.testing.assert_close(y, net(step).half(), atol=0, rtol=0)


@torch.no_grad()
def test_recurrent_projection_requires_zero_initial_delivery(tmp_path: Path):
    combine = _Feedback(torch.ones(1, 1))
    combine.project.bias = nn.Parameter(torch.ones(1), requires_grad=False)
    net = nn.Sequential(
        layer.ElementWiseRecurrentContainer(neuron.IFNode(), combine)
    ).eval()
    x = torch.zeros(1, 1)
    assert net(x).item() == 1  # A zero-initialized delivery would miss this spike.
    path = tmp_path / "bias.nir"
    path.write_bytes(b"previous")
    with pytest.raises(
        NotImplementedError, match=r"0.element_wise_function.project.*bias-free"
    ):
        nir_exchange.export_to_nir(net, x, path)
    assert path.read_bytes() == b"previous"


@torch.no_grad()
def test_recurrent_projection_keeps_previous_delivery():
    combine = _Feedback(torch.ones(1, 1))
    net = layer.ElementWiseRecurrentContainer(neuron.IFNode(), combine).eval()
    x = torch.ones(1, 1)
    combine.requires_grad_(True)
    with pytest.raises(NotImplementedError, match="frozen"):
        nir_exchange.export_to_nir(net, x)
    combine.requires_grad_(False)
    graph = nir_exchange.export_to_nir(net, x)
    (back,) = [k for k, n in graph.nodes.items() if isinstance(n, nir.Linear)]
    model = nir_exchange.import_from_nir(graph).eval()
    first, state = model(x)
    assert first.item() == net(x).item() == 1
    # SJ stores a spike. NIRTorch has already projected it with the old weight.
    combine.project.weight.zero_()
    model.get_submodule(back).weight.zero_()
    assert net(torch.zeros_like(x)).item() == 0
    assert model(torch.zeros_like(x), state)[0].item() == 1
    assert graph.nodes[back].weight.item() == 1


@pytest.mark.parametrize("fail", [False, True])
@torch.no_grad()
def test_recurrent_export_preserves_live_state_and_monitor(tmp_path: Path, fail: bool):
    cell = neuron.LIFNode(tau=2.0, decay_input=False, store_v_seq=True)
    combine = _Feedback(torch.eye(2))
    loop = layer.ElementWiseRecurrentContainer(cell, combine)
    delay = layer.Delay(1)
    net = nn.Sequential(delay, loop).eval()
    record = monitor.OutputMonitor(net, neuron.LIFNode)
    x = torch.tensor([[1.0, 0.25], [0.5, 0.0]])
    net(x)
    net(x)
    queue = delay.queue
    original = (loop.y, cell.v, cell.v_seq, queue[0])
    values = tuple(t.clone() for t in original)
    path = tmp_path / "loop.nir"
    path.write_bytes(b"previous")
    if fail:
        combine.project.weight[0, 0] = torch.inf
        with pytest.raises(NotImplementedError, match="finite"):
            nir_exchange.export_to_nir(net, x[:1], path)
        assert path.read_bytes() == b"previous"
        combine.project.weight[0, 0] = 1
    else:
        nir_exchange.export_to_nir(net, x[:1], path)
        restored = nir_exchange.import_from_nir(path).eval()
        y, state = restored(x[:1])
        assert not y.any()
        assert torch.equal(restored(x[:1], state)[0], x[:1].floor())
    assert delay.queue is queue and len(queue) == 1
    for actual, held, expected in zip(
        (loop.y, cell.v, cell.v_seq, queue[0]), original, values
    ):
        assert actual is held
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(record.records) == 2
    net(x)
    assert len(record.records) == 3 and record.records[-1] is loop.y


def test_linear_recurrent_rejects_large_padding(tmp_path: Path):
    net = layer.LinearRecurrentContainer(neuron.IFNode(), 800, 800).eval()
    path = tmp_path / "large.nir"
    with pytest.raises(NotImplementedError, match="dense.*projections"):
        nir_exchange.export_to_nir(net, torch.ones(1, 800), path)
    assert not path.exists()


@pytest.mark.parametrize("source", ["input", "overflow", "weight", "bias"])
@torch.no_grad()
def test_linear_recurrent_rejects_nonfinite_example_or_parameters(tmp_path, source):
    loop = layer.LinearRecurrentContainer(neuron.IFNode(), 2, 2)
    loop.rc.weight.copy_(torch.eye(2).repeat(1, 2))
    loop.rc.bias.zero_()
    net = nn.Sequential(loop)
    x = torch.tensor([[1.0, 0.0]])
    if source == "input":
        x[0, 0] = torch.inf
    elif source == "overflow":
        scale = nn.Linear(2, 2, bias=False)
        scale.weight.copy_(2 * torch.eye(2))
        net = nn.Sequential(scale, loop)
        x[0, 0] = torch.finfo(x.dtype).max
    else:
        getattr(loop.rc, source).fill_(torch.nan)
    path = tmp_path / "nonfinite.nir"
    path.write_bytes(b"previous")
    with pytest.raises(ValueError, match="finite"):
        nir_exchange.export_to_nir(net.eval(), x, path)
    assert path.read_bytes() == b"previous"


def test_recurrent_rejects_unknown_or_stateful_combine(tmp_path: Path):
    class WrongInput(_Feedback):
        def forward(self, previous, current):
            return self.project(current) + previous

    class Stateful(_Feedback):
        def forward(self, previous, current):
            self.total.add_(1)
            return super().forward(previous, current)

    stateful = Stateful(torch.eye(2))
    stateful.register_buffer("total", torch.zeros(()))
    path = tmp_path / "unsupported.nir"
    for combine in (torch.mul, lambda y, x: x, WrongInput(torch.eye(2)), stateful):
        net = nn.Sequential(
            nn.Identity(), layer.ElementWiseRecurrentContainer(neuron.IFNode(), combine)
        ).eval()
        with pytest.raises(
            NotImplementedError, match=r"1\.element_wise_function.*stateless"
        ):
            nir_exchange.export_to_nir(net, torch.ones(1, 2), path)
    assert stateful.total == 0
    assert not path.exists()


@pytest.mark.parametrize(
    "net, reason",
    [
        (layer.ElementWiseRecurrentContainer(neuron.IFNode(), torch.add), "eval"),
        (
            layer.LinearRecurrentContainer(neuron.IFNode(), 2, 2, step_mode="m").eval(),
            "step_mode",
        ),
        (
            layer.ElementWiseRecurrentContainer(
                neuron.IFNode(v_reset=None), torch.add
            ).eval(),
            "hard-reset",
        ),
        (
            layer.ElementWiseRecurrentContainer(
                nn.Sequential(layer.Delay(1), neuron.IFNode()), torch.add
            ).eval(),
            "sub_module",
        ),
    ],
)
def test_recurrent_rejects_unsupported_schedule_or_body(net, reason):
    with pytest.raises(NotImplementedError, match=reason):
        nir_exchange.export_to_nir(net, torch.ones(1, 2))


@pytest.mark.parametrize(
    "spike",
    [
        surrogate.Sigmoid(spiking=False),
        surrogate.MultiLevelSpikeCount(3),
        torch.sigmoid,
    ],
)
def test_recurrent_export_requires_binary_spikes(spike):
    cell = neuron.LIFNode(surrogate_function=spike)
    net = layer.ElementWiseRecurrentContainer(cell, torch.add).eval()
    with pytest.raises(NotImplementedError, match="binary threshold"):
        nir_exchange.export_to_nir(net, torch.ones(1, 2))


@pytest.mark.parametrize("slot", ["y", "v"])
def test_recurrent_export_rejects_custom_initial_state(slot: str):
    net = layer.ElementWiseRecurrentContainer(neuron.IFNode(), torch.add).eval()
    if slot == "y":
        net.set_reset_value("y", torch.ones(1, 2))
    else:
        net.sub_module.set_reset_value("v", 0.75)
    functional.reset_net(net)
    x = torch.full((1, 2), 0.25)
    assert net(x).all()
    with pytest.raises(NotImplementedError, match="initial"):
        nir_exchange.export_to_nir(net, x)


def test_recurrent_export_requires_one_current_input():
    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(2, 2)
            self.loop = layer.ElementWiseRecurrentContainer(neuron.IFNode(), torch.add)

        def forward(self, x):
            return self.loop(x + self.linear(x))

    with pytest.raises(NotImplementedError, match="loop.*single current"):
        nir_exchange.export_to_nir(Residual().eval(), torch.ones(1, 2))


def test_recurrent_export_protects_node_and_history_names(tmp_path: Path):
    net = nn.Sequential()
    net.add_module(
        "loop",
        layer.ElementWiseRecurrentContainer(neuron.IFNode(), _Feedback(torch.eye(2))),
    )
    net.add_module("loop_sub_module_feedback", layer.Delay(1))
    path = tmp_path / "names.nir"
    x = torch.ones(1, 2)
    nir_exchange.export_to_nir(net.eval(), x, path)
    model = nir_exchange.import_from_nir(path).eval()
    y, state = model(x)
    assert not y.any() and model(torch.zeros_like(x), state)[0].all()

    net.add_module("loop_sub_module_prev_output", layer.Delay(1))
    with pytest.raises(NotImplementedError, match="prev_output.*feedback state"):
        nir_exchange.export_to_nir(net.eval(), x, path)


def test_recurrent_serialization_failure_keeps_previous_file(tmp_path, monkeypatch):
    def interrupted_write(path, graph):
        Path(path).write_bytes(b"incomplete")
        raise OSError("interrupted")

    path = tmp_path / "network.nir"
    path.write_bytes(b"previous")
    net = layer.ElementWiseRecurrentContainer(neuron.IFNode(), torch.add).eval()
    monkeypatch.setattr(nir, "write", interrupted_write)
    with pytest.raises(OSError, match="interrupted"):
        nir_exchange.export_to_nir(net, torch.ones(1, 2), path)
    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.skipif(os.name != "posix", reason="POSIX file replacement semantics")
def test_export_replaces_resolved_file_in_writable_directory(tmp_path: Path):
    target = tmp_path / "target.nir"
    target.write_bytes(b"previous")
    link = tmp_path / "link.nir"
    link.symlink_to(target)
    original = tmp_path / "original.nir"
    original.hardlink_to(target)
    target.chmod(0o444)
    with target.open("rb") as reader:
        nir_exchange.export_to_nir(neuron.IFNode(), torch.ones(1, 2), link)
        assert reader.read() == b"previous"
    assert original.read_bytes() == b"previous"
    assert link.is_symlink() and target.stat().st_mode & 0o777 == 0o444
    assert isinstance(nir.read(target), nir.NIRGraph)


@pytest.mark.parametrize("step_mode", ["s", "m"])
def test_existing_nodes_round_trip(tmp_path: Path, step_mode: str):
    torch.manual_seed(0)
    net = nn.Sequential(
        layer.Conv2d(2, 3, 3, padding=1),
        neuron.IFNode(v_threshold=0.5, v_reset=0.0),
        layer.AvgPool2d(2),
        layer.Flatten(),
        layer.Linear(3 * 4 * 4, 4),
        neuron.ParametricLIFNode(init_tau=2.0, v_reset=0.0, v_threshold=0.05),
    )
    functional.set_step_mode(net, step_mode)
    shape = (2, 2, 8, 8) if step_mode == "s" else (3, 2, 2, 8, 8)
    x = torch.rand(shape)
    path = tmp_path / "model.nir"

    nir_exchange.export_to_nir(net, x, path)
    graph = nir.read(path)
    restored = nir_exchange.import_from_nir(graph, step_mode=step_mode)

    functional.reset_net(net)
    expected = net(x)
    actual, state = restored(x)
    assert 0 < expected.count_nonzero() < expected.numel()
    assert torch.equal(actual, expected)
    for kind, original in [(nir.IF, net[1]), (nir.LIF, net[-1])]:
        (key,) = [k for k, n in graph.nodes.items() if isinstance(n, kind)]
        torch.testing.assert_close(state[key][0], original.v, rtol=1e-6, atol=1e-6)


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
    restored = nir_exchange.import_from_nir(graph, step_mode=step_mode)

    functional.reset_net(net)
    expected = net(x)
    actual, state = restored(x)
    assert 0 < expected.count_nonzero() < expected.numel()
    assert torch.equal(actual, expected)
    (key,) = [k for k, n in graph.nodes.items() if isinstance(n, nir.CubaLIF)]
    v, c = state[key]
    torch.testing.assert_close(v, net[1].v, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(c, net[1].c, rtol=1e-6, atol=1e-6)
    assert any(isinstance(node, nir.Conv1d) for node in graph.nodes.values())


@pytest.mark.parametrize("step_mode", ["s", "m"])
def test_voltage_scalers_round_trip(tmp_path: Path, step_mode: str):
    net = nn.Sequential(
        VoltageScaler(0.125),
        ChannelVoltageScaler([0.25, 1.5, 2.0], channel_dim=-2),
    )
    functional.set_step_mode(net, step_mode)
    x = torch.linspace(-3, 2, 24).reshape(2, 3, 4)
    if step_mode == "m":
        x = torch.stack([x, -x])
    path = tmp_path / "scale.nir"
    nir_exchange.export_to_nir(net, x, path)
    graph = nir.read(path)
    scales = [n.scale for n in graph.nodes.values() if isinstance(n, nir.Scale)]
    assert len(scales) == 2 and all(s.shape == (3, 4) for s in scales)
    restored = nir_exchange.import_from_nir(graph, step_mode=step_mode)
    expected = x * 0.125 * torch.tensor([0.25, 1.5, 2.0])[:, None]
    torch.testing.assert_close(net(x), expected)
    torch.testing.assert_close(restored(x)[0], expected)


def test_external_scale_matches_signed_elementwise_product():
    scale = torch.tensor([[0.0, -1.3], [1.25, 0.5]], dtype=torch.float64)
    model = nir_exchange.import_from_nir(nir.Scale(scale.numpy()), dtype=scale.dtype)
    x = torch.arange(8, dtype=scale.dtype).reshape(2, 2, 2).requires_grad_()
    y, _ = model(x)
    torch.testing.assert_close(y, x * scale, atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], scale.expand_as(x))


def test_scale_cannot_depend_on_batch():
    with pytest.raises(NotImplementedError, match="batch"):
        nir_exchange.export_to_nir(
            ChannelVoltageScaler([1.0, 2.0], channel_dim=0), torch.ones(2, 3)
        )


def test_linear_without_bias_round_trip():
    net = nn.Sequential(layer.Linear(3, 2, bias=False))
    x = torch.rand(4, 3)

    graph = nir_exchange.export_to_nir(net, x)
    restored = nir_exchange.import_from_nir(graph)

    actual, _ = restored(x)
    torch.testing.assert_close(actual, net(x))
    assert any(isinstance(node, nir.Linear) for node in graph.nodes.values())


@pytest.mark.parametrize("module", [layer.Linear(3, 2), layer.Conv1d(2, 2, 3)])
@torch.no_grad()
def test_in_memory_exchange_owns_its_weights(module: nn.Module):
    x = torch.ones(1, 3) if isinstance(module, nn.Linear) else torch.ones(1, 2, 4)
    expected = module(x)
    node = nir_exchange.export_to_nir(module, x)
    restored = nir_exchange.import_from_nir(node)
    node.weight.fill(0)
    torch.testing.assert_close(restored(x)[0], expected)
    next(restored.parameters()).fill_(1)
    torch.testing.assert_close(module(x), expected)
    assert not node.weight.any()


@pytest.mark.parametrize("step_mode", ["s", "m"])
def test_delay_round_trip(tmp_path: Path, step_mode: str):
    delay = layer.Delay(2, step_mode=step_mode)
    net = nn.Sequential(delay)
    x = torch.arange(1, 31, dtype=torch.float64).reshape(5, 2, 3)
    chunks = x.unbind() if step_mode == "s" else x.split([1, 4])
    net(chunks[0])
    history = delay.queue[0]
    path = tmp_path / "delay.nir"

    nir_exchange.export_to_nir(net, chunks[0], path, dt=0.00025)
    assert len(delay.queue) == 1 and delay.queue[0] is history
    graph = nir.read(path)
    (key,) = [k for k, n in graph.nodes.items() if isinstance(n, nir.Delay)]
    np.testing.assert_array_equal(
        graph.nodes[key].delay, np.full(3, 0.5)
    )  # milliseconds

    model = nir_exchange.import_from_nir(
        path, dt=0.00025, step_mode=step_mode, dtype=x.dtype
    )
    outputs = []
    state = None
    elapsed = 0
    for chunk in chunks:
        y, state = model(chunk, state)
        outputs.append(y)
        elapsed += 1 if step_mode == "s" else len(chunk)
        assert len(state[key][0]) == min(elapsed, delay.delay_steps)
    actual = torch.stack(outputs) if step_mode == "s" else torch.cat(outputs)
    torch.testing.assert_close(actual, torch.cat([torch.zeros_like(x[:2]), x[:-2]]))
    fresh, fresh_state = model(chunks[0])
    assert torch.count_nonzero(fresh) == 0
    assert len(fresh_state[key][0]) == 1


@pytest.mark.parametrize(
    "dt, delay_ms, steps",
    [
        (1e-4, 0.0, 0),
        (1e-4, np.float32(10.1), 101),
        (1e-4, np.float32(9) * np.float32(0.1), 9),
        (1 / 7000, 55 * 1000 / 7000, 55),
    ],
)
def test_import_nir_delay(dt: float, delay_ms: float, steps: int):
    graph = nir.NIRGraph.from_list(nir.Delay(np.full((2, 2), delay_ms)))
    model = nir_exchange.import_from_nir(graph, dt=dt, step_mode="m")
    x = torch.zeros(steps + 2, 1, 2, 2)
    x[0] = 1
    y, _ = model(x)
    torch.testing.assert_close(y, torch.roll(x, steps, dims=0))


@pytest.mark.parametrize(
    "values",
    [
        [0.1, 0.2],
        [-0.1],
        [0.15],
        [np.float16(1e-7)],
        [np.float16(256.25)],
        [np.float16(100.0625)],
        [np.nan],
        [np.inf],
    ],
)
def test_rejects_unrepresentable_delay(values):
    graph = nir.NIRGraph.from_list(nir.Delay(np.array(values)))
    with pytest.raises(ValueError, match="nir.Delay.delay"):
        nir_exchange.import_from_nir(graph, dt=0.0001)


@pytest.mark.parametrize("dt,delay_ms", [(1e308, 1.0), (1e305, 1.7e308)])
def test_import_rejects_delay_conversion_overflow(dt: float, delay_ms: float):
    node = nir.Delay(np.array([delay_ms]))
    with pytest.raises(ValueError, match="nir.Delay.delay"):
        nir_exchange.import_from_nir(node, dt=dt)


@pytest.mark.parametrize("step_mode", ["s", "m"])
def test_sum_pool_round_trip(tmp_path: Path, step_mode: str):
    pool = layer.AvgPool2d(
        (2, 3),
        stride=(1, 2),
        padding=(0, 1),
        count_include_pad=False,
        divisor_override=1,
        step_mode=step_mode,
    )
    x = torch.tensor([[[[-1.0, 2.0, 3.0], [4.0, -5.0, -6.0]]]])
    expected = torch.tensor([[[[0.0, -6.0]]]])
    if step_mode == "m":
        x = torch.stack([x, -x])
        expected = torch.stack([expected, -expected])
    path = tmp_path / "sum_pool.nir"
    nir_exchange.export_to_nir(nn.Sequential(pool), x, path)

    graph = nir.read(path)
    (node,) = [n for n in graph.nodes.values() if isinstance(n, nir.SumPool2d)]
    np.testing.assert_array_equal(node.input_type["input"], [1, 2, 3])
    np.testing.assert_array_equal(node.output_type["output"], [1, 1, 2])
    np.testing.assert_array_equal(node.padding, [0, 1])
    model = nir_exchange.import_from_nir(graph, step_mode=step_mode)
    torch.testing.assert_close(pool(x), expected)
    torch.testing.assert_close(model(x)[0], expected)


def test_external_pool_delay_readout_gradients_across_chunks(tmp_path: Path):
    weights = torch.arange(-12, 12, dtype=torch.float64).reshape(2, 12)
    graph = nir.NIRGraph.from_list(
        nir.Input(np.array([2, 4, 5])),
        nir.SumPool2d(
            kernel_size=np.array([2, 3]),
            stride=np.array([2, 2]),
            padding=np.array([0, 1]),
        ),
        nir.Delay(np.full((2, 2, 3), 0.5)),
        nir.Flatten(input_type=np.array([2, 2, 3]), start_dim=0),
        nir.Linear(weights.numpy()),
    )
    path = tmp_path / "external.nir"
    nir.write(path, graph)
    model = nir_exchange.import_from_nir(
        path, dt=0.00025, step_mode="m", dtype=weights.dtype
    )
    x = (
        torch.arange(560, dtype=weights.dtype).reshape(7, 2, 2, 4, 5) % 7 - 3
    ).requires_grad_()
    first, state = model(x[:1])
    rest, _ = model(x[1:], state)
    actual = torch.cat([first, rest])

    padded = nn.functional.pad(x, (1, 1, 0, 0))
    sums = padded.unfold(-2, 2, 2).unfold(-2, 3, 2).sum((-2, -1))
    expected = torch.cat([torch.zeros_like(sums[:2]), sums[:-2]]).flatten(2) @ weights.T
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grad = torch.arange(1, actual.numel() + 1, dtype=x.dtype).reshape_as(actual)
    (dx,) = torch.autograd.grad(actual, x, grad)
    (reference_dx,) = torch.autograd.grad(expected, x, grad)
    torch.testing.assert_close(dx, reference_dx, rtol=0, atol=0)
    assert dx[0].any() and not dx[-2:].any()


def test_standalone_layer_writes_readable_graph(tmp_path: Path):
    x = torch.tensor([[[1.0]], [[2.0]], [[3.0]]])
    path = tmp_path / "single.nir"
    node = nir_exchange.export_to_nir(layer.Delay(1, step_mode="m"), x, path)
    assert isinstance(node, nir.Delay)
    assert nir.read(path).check_types()
    for source in (node, path):
        model = nir_exchange.import_from_nir(source, step_mode="m")
        y, _ = model(x)
        torch.testing.assert_close(y, torch.tensor([[[0.0]], [[1.0]], [[2.0]]]))


def test_scalar_features_round_trip(tmp_path: Path):
    net = nn.Sequential(layer.Delay(1), neuron.LIFNode(tau=2.0))
    x = torch.tensor([[2.0, 0.0], [0.0, 2.0], [0.0, 0.0]])
    path = tmp_path / "scalar.nir"
    nir_exchange.export_to_nir(net, x[0], path)
    model = nir_exchange.import_from_nir(path, step_mode="m")
    y, _ = model(x)
    torch.testing.assert_close(y, torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))


@pytest.mark.parametrize("start_dim", [0, -3])
def test_flatten_cannot_merge_the_batch(start_dim: int):
    with pytest.raises(NotImplementedError, match="batch"):
        nir_exchange.export_to_nir(nn.Flatten(start_dim), torch.randn(2, 3, 4))


def test_import_flatten_cannot_include_the_batch():
    node = nir.Flatten(input_type=np.array([3, 4]), start_dim=-3)
    with pytest.raises(ValueError, match="Flatten"):
        nir_exchange.import_from_nir(node)


def test_reused_pool_tracks_each_input_shape(tmp_path: Path):
    pool = nn.AvgPool2d(2)
    net = nn.Sequential(pool, pool)
    x = torch.randn(2, 3, 8, 12)
    path = tmp_path / "pool.nir"
    nir_exchange.export_to_nir(net, x, path)
    restored = nir_exchange.import_from_nir(path)
    torch.testing.assert_close(restored(x)[0], net(x))


@pytest.mark.parametrize("step_mode", ["s", "m"])
@pytest.mark.parametrize(
    "h,w,kernel", [(8, 9, (4, 3)), (9, 10, (5, 4)), (8, 10, (4, 4))]
)
def test_adaptive_pool_exports_fixed_windows(
    tmp_path: Path, step_mode: str, h, w, kernel
):
    pool = layer.AdaptiveAvgPool2d((2, 3), step_mode=step_mode)
    x = torch.randn(2, 3, h, w)
    if step_mode == "m":
        x = torch.stack([x, -x])
    path = tmp_path / "pool.nir"
    node = nir_exchange.export_to_nir(pool, x, path)
    assert isinstance(node, nir.AvgPool2d)
    np.testing.assert_array_equal(node.kernel_size, kernel)
    np.testing.assert_array_equal(node.stride, [4, 3])
    restored = nir_exchange.import_from_nir(path, step_mode=step_mode)
    torch.testing.assert_close(restored(x)[0], pool(x), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("shared", [layer.Delay(1), neuron.IFNode()])
def test_rejects_shared_stateful_layer(shared: nn.Module):
    with pytest.raises(NotImplementedError, match="shared state"):
        nir_exchange.export_to_nir(nn.Sequential(shared, shared), torch.ones(1, 2))


@pytest.mark.parametrize("nested", [False, True])
def test_delay_cannot_be_on_a_feedback_path(nested: bool):
    delay = nir.Delay(np.ones(1))
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(np.array([1])),
            "linear": nir.Linear(np.ones((1, 1))),
            "delay": nir.NIRGraph.from_list(delay) if nested else delay,
            "output": nir.Output(np.array([1])),
        },
        edges=[
            ("input", "linear"),
            ("linear", "delay"),
            ("delay", "linear"),
            ("linear", "output"),
        ],
    )
    with pytest.raises(NotImplementedError, match="Delay.*feedback"):
        nir_exchange.import_from_nir(graph, dt=0.001)

    graph.edges = [
        ("input", "delay"),
        ("delay", "linear"),
        ("linear", "linear"),
        ("linear", "output"),
    ]
    model = nir_exchange.import_from_nir(graph, dt=0.001)
    y, state = model(torch.ones(1, 1))
    assert y.item() == 0.0
    for _ in range(2):
        y, state = model(torch.zeros(1, 1), state)
        assert y.item() == 1.0


@pytest.mark.parametrize("result", ["unused", "tuple", "wrapped"])
def test_rejects_multiple_output_branches(result: str):
    class Fork(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = layer.Delay(1)
            self.second = layer.Delay(0)
            self.identity = nn.Identity()

        def forward(self, x):
            if result == "wrapped":
                return self.identity((x, x))
            a = self.first(x)
            b = self.second(x)
            return (a, b) if result == "tuple" else b

    with pytest.raises(NotImplementedError, match="output"):
        nir_exchange.export_to_nir(Fork(), torch.ones(1, 2))


def test_rejects_external_graph_with_multiple_outputs():
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(np.array([1])),
            "first": nir.Output(np.array([1])),
            "second": nir.Output(np.array([1])),
        },
        edges=[("input", "first"), ("input", "second")],
    )
    with pytest.raises(NotImplementedError, match="output"):
        nir_exchange.import_from_nir(graph)


def test_rejects_external_graph_with_multiple_inputs():
    graph = nir.NIRGraph.from_list(nir.Linear(np.eye(2)))
    graph.nodes["extra"] = nir.Input(np.array([2]))
    graph.edges.append(("extra", "linear"))
    with pytest.raises(NotImplementedError, match="single input"):
        nir_exchange.import_from_nir(graph)


@pytest.mark.parametrize("buffered", [False, True])
def test_export_never_drops_an_offset_branch(tmp_path: Path, buffered: bool):
    class Offset(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("bias", torch.ones(1, 2))
            self.branch = layer.Delay(0)
            self.output_layer = layer.Delay(0)

        def forward(self, x, offset=1.0):
            extra = self.branch(self.bias) if buffered else offset
            return self.output_layer(x + extra)

    path = tmp_path / "offset.nir"
    with pytest.raises(NotImplementedError, match="input"):
        nir_exchange.export_to_nir(Offset(), torch.zeros(1, 2), path)
    assert not path.exists()


@pytest.mark.parametrize("kernel", [(3, 3), (3, 1), (1, 3), (2, 5)])
def test_conv_never_writes_incorrect_shape(tmp_path: Path, kernel: tuple[int, int]):
    conv = layer.Conv2d(2, 4, kernel)
    x = torch.randn(1, 2, 8, 8)
    path = tmp_path / "conv.nir"
    node = nir.Conv2d(
        input_shape=(8, 8),
        weight=conv.weight.detach().numpy(),
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=conv.bias.detach().numpy(),
    )
    expected = conv(x)
    if not np.array_equal(node.output_type["output"], expected.shape[1:]):
        path.write_bytes(b"previous export")
        with pytest.raises(ValueError, match="nir.Conv2d.*shape"):
            nir_exchange.export_to_nir(nn.Sequential(conv), x, path)
        assert path.read_bytes() == b"previous export"
    else:
        nir_exchange.export_to_nir(nn.Sequential(conv), x, path)
        graph = nir.read(path)
        np.testing.assert_array_equal(graph.output_type["output"], expected.shape[1:])
        torch.testing.assert_close(nir_exchange.import_from_nir(graph)(x)[0], expected)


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


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_linear_plif_delay_round_trip(device: str):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    net = nn.Sequential(
        nn.Linear(3, 3, bias=False), neuron.ParametricLIFNode(), layer.Delay(1)
    ).to(device)
    with torch.no_grad():
        net[0].weight.copy_(torch.eye(3, device=device))
    x = torch.tensor([[2.0, 1.0, 3.0]], device=device)

    graph = nir_exchange.export_to_nir(net, x)
    restored = nir_exchange.import_from_nir(graph, device=device)

    functional.reset_net(net)
    first, state = restored(x)
    torch.testing.assert_close(first, net(x))
    second, _ = restored(torch.zeros_like(x), state)
    torch.testing.assert_close(second, net(torch.zeros_like(x)))
    torch.testing.assert_close(second, torch.tensor([[1.0, 0.0, 1.0]], device=device))


@pytest.mark.parametrize("step_mode", ["s", "m"])
def test_export_preserves_memories(step_mode: str):
    net = nn.Sequential(neuron.LIFNode(tau=2.0, store_v_seq=True, step_mode=step_mode))
    x = torch.full((1, 2) if step_mode == "s" else (3, 1, 2), 0.75)
    net(x)
    voltage, history = net[0].v, net[0].v_seq

    nir_exchange.export_to_nir(net, x)

    assert net[0].v is voltage
    assert net[0].v_seq is history
    torch.testing.assert_close(history[-1], voltage)


@pytest.mark.parametrize(
    "nested,fuse_bn", [(False, False), (True, False), (True, True)]
)
def test_export_restores_memories_when_tracing_fails(nested: bool, fuse_bn: bool):
    class FailingNet(base.MemoryModule):
        def __init__(self):
            super().__init__()
            self.register_memory("trace_count", torch.tensor(0))
            self.node = neuron.IFNode(store_v_seq=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.trace_count.add_(1)
            self.node.reset()
            _ = x + self.trace_count  # Capture a tensor constant before failing.
            raise RuntimeError("trace failed")

    net = FailingNet()
    net.node(torch.full((1, 2), 0.5))
    history = net.node.v_seq
    held = net.trace_count
    model = nn.Sequential(nn.ReLU(), net) if nested else net
    model.eval()
    before = set(vars(model))
    with pytest.raises(RuntimeError, match="trace failed"):
        nir_exchange.export_to_nir(model, torch.rand(1, 2), fuse_bn=fuse_bn)
    assert net.node.v_seq is history
    assert set(vars(model)) == before
    assert net.trace_count is held
    assert torch.equal(held, torch.tensor(0))


def test_export_isolates_queue_history_and_releases_shape_constants():
    traced_history = []

    class Net(base.MemoryModule):
        def forward(self, x):
            traced_history.append(self.queue[0])
            self.queue[0].add_(1)
            self.queue.append(torch.zeros(2))
            return self.linear(x + self.queue[0])

    net = Net()
    net.linear = nn.Linear(2, 2)
    net.register_memory("queue", base.TensorQueue())
    source = torch.ones(2, requires_grad=True)
    history = source * 2
    queue = net.queue
    queue.append(history)

    with pytest.raises(NotImplementedError, match="tensor constant"):
        nir_exchange.export_to_nir(net, torch.zeros(1, 2))

    assert all(value is not traced_history[0] for value in vars(net).values())
    assert net.queue is queue and len(queue) == 1
    assert queue[0] is history
    torch.testing.assert_close(history, torch.full_like(source, 2.0))
    history.sum().backward()
    torch.testing.assert_close(source.grad, torch.full_like(source, 2.0))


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
def test_control_flow_diagnostics_after_discarded_relu(container: str):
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
        loop = layer.ElementWiseRecurrentContainer(
            nn.Sequential(net, neuron.IFNode()), torch.add
        )
        with pytest.raises(NotImplementedError, match=r"0\.sub_module.*IFNode"):
            nir_exchange.export_to_nir(nn.Sequential(loop).eval(), torch.rand(1, 2))
        return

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


@pytest.mark.parametrize(
    "pool",
    [
        layer.AvgPool2d(2, padding=1, count_include_pad=False),
        layer.AvgPool2d(2, divisor_override=2),
        nn.AvgPool2d(2, divisor_override=1, ceil_mode=True),
        layer.AdaptiveAvgPool2d((2, 3)),
    ],
)
def test_rejects_unrepresentable_pooling(pool: nn.Module):
    with pytest.raises(NotImplementedError, match="AvgPool2d"):
        nir_exchange.export_to_nir(nn.Sequential(pool), torch.rand(1, 2, 5, 5))


@pytest.mark.parametrize(
    "module",
    [
        nn.BatchNorm2d(2),
        nn.MaxPool2d(2),
        nn.ReLU(),
        layer.BatchNorm2d(2),
        layer.MaxPool2d(2),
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

    with pytest.raises(NotImplementedError, match=re.escape(expected)) as error:
        nir_exchange.export_to_nir(net.eval(), torch.rand(shape))
    assert ("fuse_bn=True" in str(error.value)) == isinstance(module, nn.BatchNorm2d)


@pytest.mark.parametrize(
    "net",
    [
        nn.BatchNorm2d(2),
        nn.MaxPool2d(2),
        nn.ReLU(),
        layer.BatchNorm2d(2),
        layer.MaxPool2d(2),
        neuron.QIFNode(),
        neuron.NonSpikingIFNode(),
        neuron.LIAFNode(act=nn.ReLU(), threshold_related=False),
    ],
    ids=lambda net: f"{type(net).__module__}.{type(net).__name__}",
)
def test_reports_unsupported_root_module(net: nn.Module):
    cls = type(net)
    expected = f"'{cls.__name__}' ({cls.__module__}.{cls.__qualname__})"
    children = dict(net.named_children())

    with pytest.raises(NotImplementedError, match=re.escape(expected)):
        nir_exchange.export_to_nir(net.eval(), torch.rand(1, 2, 8, 8))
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
            self.dropout = nn.Sequential(layer.Dropout(0.5), nn.Dropout2d())
            self.identity = nn.Identity()
            self.unused = nn.BatchNorm2d(2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.dropout(self.conv(self.identity(input=x)))

    net = Net().eval()
    x = torch.rand(1, 2, 5, 5)
    graph = nir_exchange.export_to_nir(net, x)
    assert sum(isinstance(node, nir.Conv2d) for node in graph.nodes.values()) == 1
    assert len(graph.nodes) == 3
    torch.testing.assert_close(nir_exchange.import_from_nir(graph)(x)[0], net(x))


@pytest.mark.parametrize(
    ("net", "shape"),
    [
        (nn.Identity(), (3, 2)),
        (nn.Dropout().eval(), (3, 2)),
        (nn.Sequential(layer.Dropout(step_mode="m")).eval(), (4, 3, 2)),
    ],
)
def test_export_identity_graph(net: nn.Module, shape):
    x = torch.randn(shape)
    graph = nir_exchange.export_to_nir(net, x)
    np.testing.assert_array_equal(graph.output_type["output"], [2])
    torch.testing.assert_close(nir_exchange.import_from_nir(graph)(x)[0], x)


def test_multistep_identity_root_excludes_time_and_batch():
    class MultiStepIdentity(nn.Module, base.StepModule):
        def __init__(self):
            super().__init__()
            self.step_mode = "m"
            self.identity = nn.Identity()

        def forward(self, x):
            return self.identity(x)

    graph = nir_exchange.export_to_nir(MultiStepIdentity(), torch.ones(4, 3, 2))
    np.testing.assert_array_equal(graph.output_type["output"], [2])


def test_eval_dropout_still_validates_input_rank():
    net = nn.Sequential(nn.Dropout1d()).eval()
    with pytest.raises(RuntimeError, match="Dropout1d|dropout1d|ShapeProp"):
        nir_exchange.export_to_nir(net, torch.ones(1, 2, 3, 4))


def test_unused_multistep_layer_does_not_change_identity_shape():
    class Passthrough(nn.Module):
        def __init__(self):
            super().__init__()
            self.unused = layer.Delay(2, step_mode="m")

        def forward(self, x):
            return x

    graph = nir_exchange.export_to_nir(Passthrough(), torch.ones(3, 2))
    np.testing.assert_array_equal(graph.output_type["output"], [2])


def test_export_rejects_training_dropout_in_eval_model():
    net = nn.Sequential(nn.Linear(3, 2), nn.Dropout()).eval()
    net[1].train()
    with pytest.raises(NotImplementedError, match="'1' .*Dropout"):
        nir_exchange.export_to_nir(net, torch.ones(1, 3))


def test_identity_skip_preserves_distinct_inputs():
    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.skip = nn.Identity()
            self.project = nn.Linear(2, 2)
            self.readout = layer.Delay(0)

        def forward(self, x):
            return self.readout(self.project(x) + self.skip(x))

    net = Residual()
    x = torch.ones(1, 2)
    graph = nir_exchange.export_to_nir(net, x)
    torch.testing.assert_close(nir_exchange.import_from_nir(graph)(x)[0], net(x))

    net.readout = nn.Identity()
    with pytest.raises(NotImplementedError, match="output"):
        nir_exchange.export_to_nir(net, x)

    net.readout = layer.Delay(0)
    net.project = nn.Identity()
    with pytest.raises(NotImplementedError, match="distinct"):
        nir_exchange.export_to_nir(net, x)


def test_rejects_duplicate_contributions_through_shared_addition():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b, self.c, self.readout = (layer.Delay(0) for _ in range(4))

        def forward(self, x):
            shared = self.a(x) + self.b(x)
            return self.readout((shared + x) + (shared + self.c(x)))

    with pytest.raises(NotImplementedError, match="distinct"):
        nir_exchange.export_to_nir(Net(), torch.ones(1, 2))


def test_torch_add_preserves_only_unscaled_inputs():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = layer.Delay(0)
            self.readout = layer.Delay(0)
            self.alpha = 1

        def forward(self, x):
            return self.readout(torch.add(x, self.proj(x), alpha=self.alpha))

    net = Net()
    x = torch.ones(1, 2)
    graph = nir_exchange.export_to_nir(net, x)
    torch.testing.assert_close(nir_exchange.import_from_nir(graph)(x)[0], 2 * x)
    net.alpha = 2
    with pytest.raises(NotImplementedError, match="unscaled"):
        nir_exchange.export_to_nir(net, x)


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


@pytest.mark.parametrize(
    "module,dt",
    [
        (neuron.CUBALIFNode(), 1e308),
        (neuron.LIFNode(tau=2.0), 1e308),
        (neuron.IFNode(), 1e-310),
        (layer.Delay(1), 1e308),
    ],
)
def test_export_rejects_timing_overflow(tmp_path: Path, module: nn.Module, dt: float):
    path = tmp_path / "invalid.nir"
    with pytest.raises(ValueError, match="finite"):
        nir_exchange.export_to_nir(module, torch.ones(1, 2), path, dt=dt)
    assert not path.exists()


@pytest.mark.parametrize("w", [-1000.0, 1000.0, float("nan")])
def test_export_rejects_unrepresentable_plif_before_writing(tmp_path: Path, w: float):
    net = neuron.ParametricLIFNode().float()
    with torch.no_grad():
        net.w.fill_(w)
    path = tmp_path / "plif.nir"
    path.write_bytes(b"previous export")
    with pytest.raises(ValueError, match="ParametricLIFNode.*sigmoid"):
        nir_exchange.export_to_nir(net, torch.ones(1, 2), path)
    assert path.read_bytes() == b"previous export"


@pytest.mark.parametrize("decay_input", [True, False])
def test_lif_near_one_step_preserves_threshold_decision(decay_input: bool):
    net = neuron.LIFNode(tau=1.0000005, decay_input=decay_input)
    x = torch.ones(1, 2)
    restored = nir_exchange.import_from_nir(nir_exchange.export_to_nir(net, x))
    output, _ = restored(x)
    assert torch.equal(output, net(x))


def test_external_cuba_lif_one_float32_step():
    node = nir.CubaLIF(
        tau_syn=np.full(2, 1e-4, np.float32),
        tau_mem=np.full(2, 1e-4, np.float32),
        r=np.ones(2),
        v_leak=np.zeros(2),
        v_threshold=np.ones(2),
    )
    model = nir_exchange.import_from_nir(node, dt=1e-4)
    x = torch.tensor([[0.75, 1.0]])
    state = None
    for _ in range(2):
        y, state = model(x, state)
        torch.testing.assert_close(y, torch.tensor([[0.0, 1.0]]))
        v, current = state["cubalif"]
        torch.testing.assert_close(current, x, rtol=0, atol=0)
        torch.testing.assert_close(v, torch.tensor([[0.75, 0.0]]), rtol=0, atol=0)


def test_fuse_bn_preserves_root_layer_mapping():
    net = layer.AvgPool2d(2)
    x = torch.rand(1, 2, 4, 4)
    with pytest.raises(ValueError, match="eval"):
        nir_exchange.export_to_nir(net, x, fuse_bn=True)
    assert net.training
    node = nir_exchange.export_to_nir(net.eval(), x, fuse_bn=True)
    assert isinstance(node, nir.AvgPool2d)


def test_fuse_bn_keeps_unfusable_batch_norm_unsupported():
    net = nn.Sequential(layer.Linear(4, 4), layer.BatchNorm1d(4)).eval()
    with pytest.raises(NotImplementedError, match="BatchNorm1d") as error:
        nir_exchange.export_to_nir(net, torch.rand(1, 4), fuse_bn=True)
    assert "fuse_bn" not in str(error.value)

    with pytest.raises(NotImplementedError, match="'BatchNorm2d'"):
        nir_exchange.export_to_nir(
            nn.BatchNorm2d(2).eval(), torch.rand(1, 2, 4, 4), fuse_bn=True
        )


def test_fuse_bn_root_step_mode_container():
    net = layer.StepModeContainer(
        False, "s", nn.Conv2d(2, 3, 1), nn.BatchNorm2d(3)
    ).eval()
    x = torch.rand(1, 2, 4, 4)
    graph = nir_exchange.export_to_nir(net, x, fuse_bn=True)
    actual, _ = nir_exchange.import_from_nir(graph)(x)
    torch.testing.assert_close(actual, net(x))

    net.step_mode = "m"
    with pytest.raises(NotImplementedError, match="BatchNorm2d"):
        nir_exchange.export_to_nir(net, x.unsqueeze(0), fuse_bn=True)


def test_fuse_bn_round_trip_preserves_model(tmp_path: Path):
    torch.manual_seed(0)
    bn = layer.BatchNorm2d(3)
    net = nn.Sequential(
        layer.Conv2d(2, 3, 3, padding=1, bias=False), bn, neuron.LIFNode(tau=2.0)
    ).eval()
    bn.running_mean.fill_(-1.0)
    bn.running_var.fill_(0.5)
    x = torch.rand(1, 2, 8, 8) * 4.0
    path = tmp_path / "fused.nir"

    expected = net(x)
    functional.reset_net(net)
    nir_exchange.export_to_nir(net, x, path, fuse_bn=True)

    assert net[1] is bn and not net.training
    actual, _ = nir_exchange.import_from_nir(path)(x)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("dt", [0.0, -1.0, np.inf, np.nan])
def test_rejects_invalid_time_step(dt: float):
    graph = nir.NIRGraph.from_list(nir.Delay(np.zeros(2)))
    with pytest.raises(ValueError, match="positive"):
        nir_exchange.import_from_nir(graph, dt=dt)
    with pytest.raises(ValueError, match="positive"):
        nir_exchange.export_to_nir(
            nn.Sequential(layer.Delay(1)), torch.rand(1, 2), dt=dt
        )


def test_rejects_invalid_step_mode():
    graph = nir.NIRGraph.from_list(
        nir.IF(
            r=np.full(2, 1e4),
            v_threshold=np.ones(2),
            v_reset=np.zeros(2),
        )
    )
    with pytest.raises(ValueError, match="step_mode"):
        nir_exchange.import_from_nir(graph, step_mode="invalid")


def test_rejects_recurrent_multistep():
    node = nir.IF(
        r=np.full(2, 1e4),
        v_threshold=np.ones(2),
        v_reset=np.zeros(2),
    )
    recurrent = nir.NIRGraph.from_list(node)
    recurrent.edges.append(("if", "if"))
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

import pytest
import torch
import torch.nn as nn

from spikingjelly.activation_based import functional, layer, neuron, op_counter


class ToyCLIFNode(neuron.BaseNode):
    def __init__(self):
        super().__init__(v_threshold=1.0, v_reset=None, step_mode="s")
        self.register_memory("m", 0.0)

    def neuronal_charge(self, x: torch.Tensor):
        self.v = self.v + x

    def materialize_states(self, inputs, states, step_mode):
        states = super().materialize_states(inputs, states, step_mode)
        m = states[1]
        if isinstance(m, float):
            m = torch.full_like(states[0], m, requires_grad=False)
        return states[0], m

    def single_step_functional_forward(self, inputs, states, **kwargs):
        x = inputs[0]
        v, m = states
        v = v + x
        m = m * torch.sigmoid(v)
        spike = self.surrogate_function(v - self.v_threshold)
        m = m + spike
        v = v - spike * self.v_threshold
        return (spike,), (v, m)


def test_neuron_state_counter_ifnode_multi_step_has_state_metrics():
    node = neuron.IFNode(step_mode="m")
    x = torch.rand(4, 2, 3)
    counter = op_counter.NeuronStateCounter()

    with op_counter.DispatchCounterMode([counter]):
        _ = node(x)

    metrics = counter.get_metric_counts()["Global"]
    projection = counter.get_projection_counts()["Global"]

    assert metrics["state_reads"] > 0
    assert metrics["state_writes"] > 0
    assert metrics["state_adds"] > 0
    assert projection["read_potential"] == metrics["state_reads"]
    assert projection["write_potential"] == metrics["state_writes"]


def test_neuron_state_counter_estimates_opaque_cuda_operator():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from spikingjelly._ops.if_ import _forward

    node = neuron.IFNode(step_mode="m")
    counter = op_counter.NeuronStateCounter()
    with FakeTensorMode() as mode:
        x = mode.from_tensor(torch.empty(4, 2, 3, device="cuda"))
        v = mode.from_tensor(torch.empty(2, 3, device="cuda"))
        args = (x, v, 1.0, 0.0, False, 4.0, False, 1)
        output = _forward(*args)
        count = counter.count(_forward, args, {}, output, {node})
        counter.record("Global", _forward, count)

    metrics = counter.get_metric_counts()["Global"]
    projection = counter.get_projection_counts()["Global"]
    bytes_per_state = v.numel() * v.element_size()
    assert metrics["state_reads"] == 4 * bytes_per_state
    assert metrics["state_writes"] == 4 * bytes_per_state
    assert metrics["neuron_logical_steps"] == x.numel()
    assert projection["potential_buffer_bytes"] == bytes_per_state


def test_neuron_state_counter_lif_projection_tracks_potential_access():
    node = neuron.LIFNode(step_mode="m", decay_input=False)
    x = torch.rand(3, 2, 4)
    counter = op_counter.NeuronStateCounter()

    with op_counter.DispatchCounterMode([counter]):
        _ = node(x)

    projection = counter.get_projection_counts()["Global"]
    assert projection["read_potential"] > 0
    assert projection["write_potential"] > 0
    assert projection["state_mac_like"] > 0


def test_online_pairs_count_initial_voltage_in_each_layer():
    net = nn.Sequential(
        layer.OTTTProjLIF(nn.Linear(4, 3)),
        layer.DPETProjLIF(nn.Linear(3, 2)),
    )
    net[0].register_memory("aux", torch.tensor(0.0))
    counter = op_counter.NeuronStateCounter()
    with op_counter.DispatchCounterMode([counter]):
        net(torch.ones(2, 4))

    # Each of the two samples compares all five voltages to threshold once.
    assert counter.get_metric_counts()["Global"]["state_comps"] == 2 * (3 + 2)


def test_scalar_counter_does_not_turn_scratch_space_into_voltage():
    class WithScratch(neuron.IFNode):
        def single_step_forward(self, x):
            return torch.zeros_like(x) + x

    for initial_voltage in (0.0, torch.ones(2, 3)):
        node = WithScratch()
        node.v = initial_voltage
        node.register_memory("steps", 0)
        node.register_memory("aux", torch.tensor(0.0))
        counter = op_counter.NeuronStateCounter()
        with op_counter.DispatchCounterMode([counter]):
            node(torch.randn(2, 3))
        assert not any(counter.get_total().values())


def test_neuron_state_counter_toy_clif_tracks_state_nonlinearity():
    lif = neuron.LIFNode(step_mode="s", decay_input=False)
    clif = ToyCLIFNode()
    x = torch.rand(2, 5)
    lif.v = torch.zeros_like(x)
    clif.v = torch.zeros_like(x)
    clif.m = torch.zeros_like(x)

    lif_counter = op_counter.NeuronStateCounter()
    with op_counter.DispatchCounterMode([lif_counter]):
        _ = lif(x)

    clif_counter = op_counter.NeuronStateCounter()
    with op_counter.DispatchCounterMode([clif_counter]):
        _ = clif(x)

    lif_metrics = lif_counter.get_metric_counts()["Global"]
    clif_metrics = clif_counter.get_metric_counts()["Global"]
    assert lif_metrics["state_nonlinear_ops"] == 0
    assert clif_metrics["state_nonlinear_ops"] > 0


def test_neuron_state_counter_does_not_change_other_counters_when_neurons_ignored():
    model = nn.Sequential(nn.Linear(6, 6, bias=False), neuron.IFNode())
    x = torch.rand(3, 6)

    def run(include_state: bool):
        mac = op_counter.MACCounter(extra_ignore_modules=[neuron.BaseNode])
        ac = op_counter.ACCounter(extra_ignore_modules=[neuron.BaseNode])
        mem = op_counter.MemoryAccessCounter(extra_ignore_modules=[neuron.BaseNode])
        counters = [mac, ac, mem]
        if include_state:
            counters.append(op_counter.NeuronStateCounter())
        with op_counter.DispatchCounterMode(counters):
            _ = model(x)
        return mac.get_total(), ac.get_total(), mem.get_total()

    assert run(include_state=False) == run(include_state=True)


def test_neuron_state_counter_inplace_nonlinear_counts_state_write():
    class InplaceNonlinearNode(neuron.BaseNode):
        def __init__(self):
            super().__init__(v_threshold=1.0, v_reset=None, step_mode="s")

        def neuronal_charge(self, x: torch.Tensor):
            self.v = self.v + x

        def single_step_forward(self, x: torch.Tensor):
            (self.v,) = self.materialize_states((x,), (self.v,), "s")
            self.neuronal_charge(x)
            self.v = self.v.sigmoid_()
            return self.v

    node = InplaceNonlinearNode()
    counter = op_counter.NeuronStateCounter()

    with op_counter.DispatchCounterMode([counter]):
        _ = node(torch.rand(2, 4))

    metrics = counter.get_metric_counts()["Global"]
    assert metrics["state_nonlinear_ops"] > 0
    assert metrics["state_writes"] > 0


def test_neuron_state_counter_counts_state_access_in_bytes_for_views():
    class ViewStateNode(neuron.BaseNode):
        def __init__(self):
            super().__init__(v_threshold=1.0, v_reset=None, step_mode="s")

        def neuronal_charge(self, x: torch.Tensor):
            self.v = self.v + x

        def single_step_forward(self, x: torch.Tensor):
            (self.v,) = self.materialize_states((x,), (self.v,), "s")
            self.neuronal_charge(x)
            y = self.v.view_as(x)
            self.v = y + 1.0
            return self.v

    x = torch.rand(2, 4, dtype=torch.float32)
    node = ViewStateNode()
    counter = op_counter.NeuronStateCounter()

    with op_counter.DispatchCounterMode([counter]):
        _ = node(x)

    metrics = counter.get_metric_counts()["Global"]
    expected_bytes = x.numel() * x.element_size()
    assert metrics["state_reads"] >= expected_bytes
    assert metrics["state_writes"] >= expected_bytes


def test_neuron_state_counter_uses_runtime_dtype_bytes():
    class HalfStateNode(neuron.BaseNode):
        def __init__(self):
            super().__init__(v_threshold=1.0, v_reset=None, step_mode="s")

        def neuronal_charge(self, x: torch.Tensor):
            self.v = self.v + x

        def single_step_forward(self, x: torch.Tensor):
            (self.v,) = self.materialize_states((x,), (self.v,), "s")
            self.neuronal_charge(x)
            self.v = self.v + 1.0
            return self.v

    x = torch.rand(2, 4, dtype=torch.float16)
    node = HalfStateNode().half()
    counter = op_counter.NeuronStateCounter()

    with op_counter.DispatchCounterMode([counter]):
        _ = node(x)

    metrics = counter.get_metric_counts()["Global"]
    expected_bytes = x.numel() * x.element_size()
    assert metrics["state_reads"] >= expected_bytes
    assert metrics["state_reads"] % x.element_size() == 0
    assert metrics["state_writes"] >= expected_bytes
    assert metrics["state_writes"] % x.element_size() == 0


def test_neuron_state_counter_supports_meta_tensor_storage_keys():
    class MetaFriendlyNode(neuron.BaseNode):
        def __init__(self):
            super().__init__(v_threshold=1.0, v_reset=None, step_mode="s")

        def neuronal_charge(self, x: torch.Tensor):
            self.v = self.v + x

        def single_step_forward(self, x: torch.Tensor):
            (self.v,) = self.materialize_states((x,), (self.v,), "s")
            self.neuronal_charge(x)
            self.v = self.v + 1.0
            return self.v

    node = MetaFriendlyNode()
    x = torch.empty((2, 4), device="meta")
    counter = op_counter.NeuronStateCounter()

    with op_counter.DispatchCounterMode([counter]):
        _ = node(x)

    assert "Global" in counter.get_metric_counts()
    assert counter.get_metric_counts()["Global"]["state_reads"] > 0


def test_neuron_state_counter_projection_does_not_double_count_reset_tags():
    class SpikeGatedAddNode(neuron.BaseNode):
        def __init__(self):
            super().__init__(v_threshold=1.0, v_reset=None, step_mode="s")

        def neuronal_charge(self, x: torch.Tensor):
            self.v = self.v + x

        def single_step_forward(self, x: torch.Tensor):
            (self.v,) = self.materialize_states((x,), (self.v,), "s")
            self.neuronal_charge(x)
            spike = (self.v > 0.5).to(x)
            self.v = self.v + spike
            return self.v

    node = SpikeGatedAddNode()
    counter = op_counter.NeuronStateCounter()

    with op_counter.DispatchCounterMode([counter]):
        _ = node(torch.rand(2, 4))

    metrics = counter.get_metric_counts()["Global"]
    projection = counter.get_projection_counts()["Global"]
    assert metrics["state_adds"] > 0
    assert metrics["state_reset_ops"] > 0
    expected = (
        metrics["state_adds"]
        + metrics["state_comps"]
        + metrics["state_nonlinear_ops"]
        + metrics["state_select_ops"]
    )
    assert projection["state_acc_like"] == expected


def test_neuron_state_counter_non_binary_zero_sparse_gate_reduces_state_bytes():
    class DenseGateNode(neuron.BaseNode):
        def __init__(self):
            super().__init__(v_threshold=1.0, v_reset=None, step_mode="s")

        def neuronal_charge(self, x: torch.Tensor):
            self.v = self.v + x

        def single_step_forward(self, x: torch.Tensor):
            (self.v,) = self.materialize_states((x,), (self.v,), "s")
            self.neuronal_charge(x)
            gate = torch.full_like(x, 0.25)
            self.v = self.v + gate
            return self.v

    class SparseGateNode(neuron.BaseNode):
        def __init__(self):
            super().__init__(v_threshold=1.0, v_reset=None, step_mode="s")

        def neuronal_charge(self, x: torch.Tensor):
            self.v = self.v + x

        def single_step_forward(self, x: torch.Tensor):
            (self.v,) = self.materialize_states((x,), (self.v,), "s")
            self.neuronal_charge(x)
            gate = torch.zeros_like(x)
            gate[:, :2] = 0.25
            self.v = self.v + gate
            return self.v

    x = torch.rand(2, 4)
    dense_counter = op_counter.NeuronStateCounter()
    sparse_counter = op_counter.NeuronStateCounter()

    with op_counter.DispatchCounterMode([dense_counter]):
        _ = DenseGateNode()(x)
    with op_counter.DispatchCounterMode([sparse_counter]):
        _ = SparseGateNode()(x)

    dense_metrics = dense_counter.get_metric_counts()["Global"]
    sparse_metrics = sparse_counter.get_metric_counts()["Global"]
    dense_projection = dense_counter.get_projection_counts()["Global"]
    sparse_projection = sparse_counter.get_projection_counts()["Global"]
    expected_buffer_bytes = x.numel() * x.element_size()
    assert sparse_metrics["state_reads"] < dense_metrics["state_reads"]
    assert sparse_metrics["state_writes"] < dense_metrics["state_writes"]
    assert dense_projection["potential_buffer_bytes"] == expected_buffer_bytes
    assert sparse_projection["potential_buffer_bytes"] == expected_buffer_bytes


def test_neuron_state_counter_clone_counts_state_write():
    class CloneStateNode(neuron.BaseNode):
        def __init__(self):
            super().__init__(v_threshold=1.0, v_reset=None, step_mode="s")

        def neuronal_charge(self, x: torch.Tensor):
            self.v = self.v + x

        def single_step_forward(self, x: torch.Tensor):
            (self.v,) = self.materialize_states((x,), (self.v,), "s")
            self.neuronal_charge(x)
            self.v = self.v.clone()
            return self.v

    x = torch.rand(2, 4)
    counter = op_counter.NeuronStateCounter()

    with op_counter.DispatchCounterMode([counter]):
        _ = CloneStateNode()(x)

    metrics = counter.get_metric_counts()["Global"]
    expected_bytes = x.numel() * x.element_size()
    assert metrics["state_reads"] >= expected_bytes
    assert metrics["state_writes"] >= expected_bytes


def test_neuron_state_counter_copy_does_not_count_state_target_as_read():
    class CopyStateNode(neuron.BaseNode):
        def __init__(self):
            super().__init__(v_threshold=1.0, v_reset=None, step_mode="s")

        def neuronal_charge(self, x: torch.Tensor):
            self.v = self.v + x

        def single_step_forward(self, x: torch.Tensor):
            (self.v,) = self.materialize_states((x,), (self.v,), "s")
            self.v.copy_(torch.zeros_like(x))
            return self.v

    x = torch.rand(2, 4)
    counter = op_counter.NeuronStateCounter()

    with op_counter.DispatchCounterMode([counter]):
        _ = CopyStateNode()(x)

    metrics = counter.get_metric_counts()["Global"]
    expected_bytes = x.numel() * x.element_size()
    assert metrics["state_reads"] == 0
    assert metrics["state_writes"] >= expected_bytes


def test_registered_cpu_neuron_counts_each_state_step_without_noop_casts():
    node = neuron.IFNode(step_mode="m").eval()
    x = torch.rand(3, 2, 5)
    counter = op_counter.NeuronStateCounter()
    with torch.inference_mode(), op_counter.DispatchCounterMode([counter]):
        node(x)
        node(x)
    metrics = counter.get_total()
    assert metrics["state_reads"] == metrics["state_writes"] == 2 * x.nbytes
    assert metrics["neuron_logical_steps"] == 2 * x.numel()
    assert metrics["state_adds"] == 0
    assert (
        counter.get_projection_counts()["Global"]["potential_buffer_bytes"]
        == x[0].nbytes
    )
    counter.reset()
    assert counter.get_projection_counts() == {}


def test_reentrant_neuron_accounts_for_two_executed_updates():
    class Twice(neuron.IFNode):
        def forward(self, x, inner=False):
            if not inner:
                x = self(x, True)
            return super().forward(x)

    x = torch.ones(1, 3)
    size = x.numel() * x.element_size()
    simple = op_counter.estimate_simple_energy(Twice().eval(), x)
    assert simple.counts["neuron_state_read_bytes"] == 2 * size
    assert simple.counts["neuron_state_write_bytes"] == 2 * size
    lemaire = op_counter.estimate_lemaire_energy(Twice().eval(), x)
    assert lemaire.counts["read_potential_bytes"] == 2 * size
    neuromc = op_counter.estimate_neuromc_runtime_energy(Twice().eval(), x)
    assert [event["op_name"] for event in neuromc.mapping_summary] == [
        "soma.forward"
    ] * 2


def test_custom_state_rule_overrides_registered_neuron_estimate():
    def override(module, func, args, kwargs, out, keys):
        if str(func) == "sj_if.forward.default":
            assert keys
            return {"state_reads": 37, "state_adds": 0.5}

    counter = op_counter.NeuronStateCounter(extra_state_rules={neuron.IFNode: override})
    model = neuron.IFNode(step_mode="m").eval()
    with torch.inference_mode(), op_counter.DispatchCounterMode([counter]):
        model(torch.ones(3, 2, 5))
    metrics = counter.get_total()
    assert metrics["state_reads"] == 37
    assert metrics["state_writes"] == 0
    assert counter.get_projection_counts()["Global"]["state_acc_like"] == 0.5


@pytest.mark.parametrize("node_cls", [neuron.IFNode, neuron.LIFNode])
@pytest.mark.parametrize("step_mode, shape", [("s", (2, 4)), ("m", (3, 2, 4))])
def test_neuron_state_counter_excludes_backward_pass(node_cls, step_mode, shape):
    model = nn.Sequential(
        layer.Linear(4, 3, step_mode=step_mode),
        node_cls(step_mode=step_mode, detach_reset=False),
    )
    x = torch.full(shape, 0.75, requires_grad=True)
    fw_only = op_counter.NeuronStateCounter(enable_sparse_memory_estimation=False)
    functional.reset_net(model)
    with op_counter.DispatchCounterMode([fw_only]):
        model(x)

    fw_and_bw = op_counter.NeuronStateCounter(enable_sparse_memory_estimation=False)
    functional.reset_net(model)
    with op_counter.DispatchCounterMode([fw_and_bw]):
        model(x).sum().backward()

    assert fw_and_bw.get_total() == fw_only.get_total()


def test_activation_aware_if_and_functional_forward_scope():
    node = neuron.ActivationAwareIFNode().eval()
    x = torch.randn(2, 4)
    simple = op_counter.estimate_simple_energy(
        node, x, config=op_counter.SimpleEnergyConfig(strict=True)
    )
    assert simple.counts["ac"] == 0
    assert simple.counts["neuron_state_read_bytes"] == x.nbytes
    assert simple.counts["neuron_state_write_bytes"] == x.nbytes

    ff_state = op_counter.NeuronStateCounter()
    with op_counter.DispatchCounterMode([ff_state]):
        neuron.IFNode().eval().functional_forward((torch.ones(2, 3),), (0.0,))
    assert all(v == 0 for v in ff_state.get_total().values())

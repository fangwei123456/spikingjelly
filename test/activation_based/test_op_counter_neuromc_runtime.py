import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from spikingjelly.activation_based import layer, neuron, op_counter, surrogate
from spikingjelly.activation_based.op_counter.neuromc.core import (
    NeuroMCRuntimeEnergyReport,
)
from spikingjelly.activation_based.op_counter.neuromc.utils import _is_spike, _spike_nnz


def test_neuromc_exact_linear_report_fields():
    model = nn.Linear(8, 4, bias=False)
    x = (torch.rand(3, 8) > 0.6).float()

    report = op_counter.estimate_neuromc_runtime_energy(model, x)

    assert report.energy_total_pj > 0.0
    assert (
        report.energy_compute_pj
        == report.energy_mac_pj + report.energy_extra_compute_pj
    )
    assert (
        report.energy_memory_pj
        == report.energy_base_memory_pj + report.energy_extra_memory_pj
    )
    assert report.energy_total_pj == pytest.approx(
        report.energy_compute_pj + report.energy_memory_pj
    )
    assert report.energy_by_core_type["fp_soma"] > 0.0
    assert report.counts_by_core_type["fp_soma"]["mac"] == 3 * 8 * 4
    assert report.primitive_counts["totals"]["mac"] == 3 * 8 * 4
    assert report.model_info.model_id == "neuromc_712c66_runtime_v3"
    assert report.model_info.fidelity == "source-aligned"
    assert report.memory_config.preset_name == "neuromc_like_v1"


def test_neuromc_runtime_report_constructor_remains_backward_compatible():
    report = NeuroMCRuntimeEnergyReport()
    assert report.energy_total_pj == 0.0
    assert report.energy_by_stage == {}
    assert report.warnings == []
    report.energy_by_stage["forward"] = 1.0
    report.warnings.append("warn")

    other = NeuroMCRuntimeEnergyReport()
    assert other.energy_by_stage == {}
    assert other.warnings == []

    source = {"forward": 2.0}
    report = NeuroMCRuntimeEnergyReport(energy_by_stage=source, warnings=None)
    source["forward"] = 3.0
    assert report.energy_by_stage == {"forward": 2.0}
    assert report.warnings == []


def test_neuromc_runtime_report_preserves_legacy_positional_prefix():
    report = NeuroMCRuntimeEnergyReport(
        1.0,
        2.0,
        3.0,
        {"forward": 4.0},
        {"linear": 5.0},
        {"totals": {"mac": 6}},
    )
    assert report.energy_total_pj == 1.0
    assert report.energy_compute_pj == 2.0
    assert report.energy_memory_pj == 3.0
    assert report.energy_by_stage == {"forward": 4.0}
    assert report.energy_by_op == {"linear": 5.0}
    assert report.primitive_counts == {"totals": {"mac": 6}}


def test_neuromc_exact_ifnode_supports_sg_breakdown():
    model = nn.Sequential(nn.Linear(6, 6, bias=False), neuron.IFNode())
    x = (torch.rand(2, 6) > 0.6).float()

    report = op_counter.estimate_neuromc_runtime_energy(model, x)

    assert report.energy_by_process_key["with_sg"] > 0.0
    assert report.counts_by_process_key["with_sg"]["mux"] > 0
    assert report.counts_by_process_key["with_sg"]["comp"] > 0


@pytest.mark.parametrize("lif", [False, True])
@pytest.mark.parametrize(
    "mode, shape, gradient",
    [
        ("s", (3,), surrogate.PiecewiseQuadratic),
        ("m", (3, 2), surrogate.ATan),
        ("m", (3, 2, 4), surrogate.Sigmoid),
    ],
)
def test_soma_training_counts_agree_across_implementations(lif, mode, shape, gradient):
    nodes = (
        (neuron.LIFNode(), neuron.SimpleLIFNode(2.0, True))
        if lif
        else (neuron.IFNode(), neuron.SimpleIFNode())
    )
    x = torch.full(shape, 0.75, requires_grad=True)
    reports = []
    for node in nodes:
        node.step_mode = mode
        node.surrogate_function = gradient()
        reports.append(
            op_counter.estimate_neuromc_runtime_energy(
                node, x, target=torch.zeros_like(x), loss_fn=nn.MSELoss()
            )
        )
    for report in reports:
        counts = report.primitive_counts["by_op"]
        assert counts["soma.forward"]["mux"] == x.numel()
        assert counts["soma.backward"]["mul"] == 4 * x.numel()
    assert reports[0].energy_by_stage == reports[1].energy_by_stage


@pytest.mark.parametrize("state", ["v", "v_seq", "explicit"])
def test_neuromc_counts_one_soma_per_backward_through_spikes_or_voltage(state):
    node = neuron.LIFNode(step_mode="m", store_v_seq=state == "v_seq")
    x = torch.full((3, 2, 4), 0.75, requires_grad=True)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(node)
    with profiler:
        with profiler.stage("forward"):
            if state == "explicit":
                (spike,), (v,) = node.functional_forward((x,), (0.0,))
                assert node.v == 0.0
            else:
                spike = node(x)
                v = getattr(node, state)
        with profiler.stage("stop_at_spike", phase="backward"):
            torch.autograd.grad(spike.sum(), spike, retain_graph=True)
        with profiler.stage("state", phase="backward"):
            v.sum().backward(retain_graph=True)
        with profiler.stage("both", phase="backward"):
            (spike.sum() + v.sum()).backward()
    counts = profiler.get_report().primitive_counts["by_stage"]
    assert counts["forward"]["mux"] == x.numel()
    assert "stop_at_spike" not in counts
    assert counts["state"]["mul"] == counts["both"]["mul"] == 4 * x.numel()


@pytest.mark.parametrize("reentrant", [True, False])
def test_neuromc_checkpointed_functional_soma(reentrant):
    class Step(neuron.IFNode):
        def forward(self, x):
            (spike,), (v,) = self.functional_forward((x,), (0.0,))
            return spike, v

    node = Step()
    x = torch.rand(2, 4, requires_grad=True)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(node)
    with profiler:
        spike, _ = checkpoint(node, x, use_reentrant=reentrant)
        with profiler.stage("backward", phase="backward"):
            spike.sum().backward()
    counts = profiler.get_report().primitive_counts["by_op"]
    assert counts["soma.forward"]["mux"] == counts["soma.backward"]["mux"] == x.numel()


def test_neuromc_soma_does_not_exempt_unrelated_negation():
    class Difference(nn.Module):
        def forward(self, x):
            return 1 - x

    x = torch.rand(2, 3, requires_grad=True)
    with pytest.raises(ValueError, match="aten.neg"):
        op_counter.estimate_neuromc_runtime_energy(
            nn.Sequential(neuron.IFNode(), Difference()),
            x,
            target=torch.zeros_like(x),
            loss_fn=nn.MSELoss(),
        )


@pytest.mark.parametrize(
    "node",
    [
        neuron.ParametricLIFNode(),
        neuron.LIAFNode(torch.sigmoid, False),
        neuron.ILIFNode(step_mode="m"),
        neuron.LIFNode(surrogate_function=surrogate.Sigmoid(spiking=False)),
    ],
)
def test_neuromc_rejects_unsupported_neuron_in_both_call_paths(node):
    x = torch.ones(2, 3)
    with pytest.raises(ValueError, match=type(node).__name__):
        op_counter.estimate_neuromc_runtime_energy(node, x)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(node)
    with profiler, pytest.raises(ValueError, match=type(node).__name__):
        node.functional_forward((x,), (0.0,))


def test_neuromc_exact_batchnorm_supports_bn_breakdown():
    model = nn.Sequential(nn.Linear(8, 8), nn.BatchNorm1d(8))
    x = (torch.rand(4, 8) > 0.5).float()

    report = op_counter.estimate_neuromc_runtime_energy(model, x)

    assert report.energy_by_core_type["ann_bn"] > 0.0
    assert report.energy_by_process_key["with_bn"] > 0.0
    assert report.counts_by_process_key["with_bn"]["sqrt"] > 0
    by_level = report.memory_bits_by_level["by_level_dir"]
    assert by_level["reg"]["rh2l"] == 8192
    # The register sends 256 projection results and 88 BN values, all FP16.
    assert by_level["reg"]["wl2h"] == by_level["reg"]["rl2h"] == (256 + 88) * 16
    assert by_level["reg"]["wh2l"] == 4352
    assert by_level["sram"]["rh2l"] == 4384
    assert by_level["sram"]["wl2h"] == 1920


def test_neuromc_exact_training_uses_bp_wg_and_optimizer():
    model = nn.Sequential(nn.Linear(8, 16), neuron.IFNode(), nn.Linear(16, 4))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    x = (torch.rand(3, 8) > 0.7).float()
    target = torch.randn(3, 4)
    parameters_before = [parameter.detach().clone() for parameter in model.parameters()]
    report = op_counter.estimate_neuromc_runtime_energy(
        model, x, target=target, loss_fn=loss_fn, optimizer=optimizer
    )

    assert report.energy_by_stage["forward"] > 0.0
    assert report.energy_by_stage["backward"] > 0.0
    assert report.energy_by_stage["optimizer"] > 0.0
    assert report.energy_by_core_type["bp_grad"] > 0.0
    assert report.energy_by_core_type["wg"] > 0.0
    assert report.energy_by_core_type["bp_grad_opt"] > 0.0
    assert report.energy_by_process_key["with_opt"] > 0.0
    assert sum(report.energy_by_stage.values()) == pytest.approx(report.energy_total_pj)
    assert all(
        torch.equal(before, after)
        for before, after in zip(parameters_before, model.parameters(), strict=True)
    )


def test_neuromc_retained_soma_hooks_belong_to_their_forward_context():
    model = neuron.IFNode()
    profiler = op_counter.NeuroMCEnergyProfiler()
    x = torch.rand(3, 2, requires_grad=True)
    profiler.bind_model(model)
    with profiler:
        previous = model(x)
    model.reset()
    profiler.bind_model(model)
    with profiler:
        current = model(x)
        with profiler.stage("backward", phase="backward"):
            previous.backward(torch.ones_like(previous))
            current.backward(torch.ones_like(current))
    assert [row["op_name"] for row in profiler.get_report().mapping_summary] == [
        "soma.forward",
        "soma.backward",
    ]


def test_neuromc_square_linear_gradients_survive_context_exit():
    model = nn.Linear(4, 4)
    x = torch.ones(4, 4, requires_grad=True)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(model)
    with profiler:
        with profiler.stage("forward"):
            out = model(x)
        with profiler.stage("backward", phase="backward"):
            out.sum().backward()
        inside = profiler.get_report()
    report = profiler.get_report()

    assert report.energy_by_core_type == inside.energy_by_core_type
    assert {k: v["mac"] for k, v in report.counts_by_core_type.items()} == {
        "fp_soma": 64,
        "bp_grad": 64,
        "wg": 64,
    }


def test_neuromc_runtime_supports_keyword_module_inputs():
    report = op_counter.estimate_neuromc_runtime_energy(
        nn.Linear(4, 3, bias=False), {"input": torch.randn(2, 4)}
    )

    assert report.primitive_counts["totals"]["mac"] == 24


def _optimizer_fragment_totals(profiler, fragments):
    total_add = 0
    total_mul = 0
    total_sqrt = 0
    total_rh2l = 0
    total_wl2h = 0
    for fragment in fragments:
        counts = profiler._extra_counts(fragment)
        bits, _ = profiler._extra_memory_for_fragment(fragment)
        total_add += counts["add"]
        total_mul += counts["mul"]
        total_sqrt += counts["sqrt"]
        total_rh2l += bits["sram"].get("rh2l", 0)
        total_wl2h += bits["sram"].get("wl2h", 0)
    return total_add, total_mul, total_sqrt, total_rh2l, total_wl2h


def test_neuromc_exact_repeated_forward_reuses_weights():
    model = nn.Linear(16, 8, bias=False)
    x = (torch.rand(4, 16) > 0.75).float()

    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(model)
    with profiler:
        with profiler.stage("first"):
            _ = model(x)
        with profiler.stage("reused", reuse_weights=True):
            _ = model(x)
    report = profiler.get_report()

    assert report.energy_by_stage["first"] > report.energy_by_stage["reused"]
    assert any(item["t_type"] == 1 for item in report.mapping_summary)


def test_neuromc_rejects_reused_stage_name_with_different_options():
    model = nn.Linear(4, 2)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(model)

    with profiler:
        with profiler.stage("same"):
            pass
        with pytest.raises(ValueError, match="different options"):
            with profiler.stage("same", reuse_weights=True):
                pass


def test_neuromc_repeated_module_calls_match_backward_inputs():
    model = nn.Linear(4, 2, bias=False)
    spike = torch.tensor([[1.0, 0.0, 1.0, 0.0]], requires_grad=True)
    dense = torch.full((1, 4), 0.5, requires_grad=True)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(model)

    with profiler:
        with profiler.stage("forward"):
            spike_out = model(spike)
            dense_out = model(dense)
        with profiler.stage("backward", phase="backward"):
            (spike_out.sum() + dense_out.sum()).backward()
    report = profiler.get_report()

    assert {k: v["mac"] for k, v in report.counts_by_core_type.items()} == {
        "fp_soma": 8,
        "bp_grad": 8,
        "wg": 8,
        "ann_fe": 8,
        "ann_be": 8,
        "ann_we": 8,
    }


def test_neuromc_selective_backward_uses_the_executed_linear_call():
    model = nn.Linear(4, 2, bias=False)
    spike = torch.tensor([[1.0, 0.0, 1.0, 0.0]], requires_grad=True)
    dense = torch.full((1, 4), 0.5)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(model)

    with profiler:
        with profiler.stage("forward"):
            spike_out = model(spike)
            model(dense)
        with profiler.stage("backward", phase="backward"):
            spike_out.sum().backward()

    report = profiler.get_report()
    assert report.primitive_counts["totals"]["mac"] == 4 * 8
    assert {
        item["core_type"]
        for item in report.mapping_summary
        if item["phase"] == "backward"
    } == {"bp_grad", "wg"}


@pytest.mark.parametrize("reentrant", [True, False])
def test_neuromc_checkpoint_matches_backward_input(reentrant):
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    x = torch.randn(4, 4, requires_grad=True)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(model)

    with profiler:
        with profiler.stage("forward"):
            out = checkpoint(model, x, use_reentrant=reentrant)
        with profiler.stage("backward", phase="backward"):
            out.sum().backward()

    report = profiler.get_report()
    assert {k: v["mac"] for k, v in report.counts_by_core_type.items()} == {
        "ann_fe": 128,
        "ann_be": 128,
        "ann_we": 128,
    }


@pytest.mark.parametrize(
    ("model", "shape"),
    [
        (nn.Conv1d(2, 3, 1, bias=False), (1, 2, 4)),
        (nn.Linear(2, 3, bias=False), (4, 2)),
    ],
)
def test_neuromc_create_graph_counts_both_gradients(model, shape):
    x = torch.randn(shape, requires_grad=True)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(model)
    with profiler:
        with profiler.stage("forward"):
            out = model(x)
        with profiler.stage("backward", phase="backward"):
            dx, dw = torch.autograd.grad(
                out.sum(), (x, model.weight), create_graph=True
            )
    assert dx.requires_grad and dw.requires_grad
    report = profiler.get_report()
    assert {k: v["mac"] for k, v in report.counts_by_core_type.items()} == {
        "ann_fe": 24,
        "ann_be": 24,
        "ann_we": 24,
    }


@pytest.mark.parametrize("create_graph", [False, True])
def test_neuromc_rejects_matrix_gradient_without_profiled_forward(create_graph):
    model = nn.Linear(4, 2)
    x = torch.randn(2, 4, requires_grad=True)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(model)
    with profiler:
        with profiler.stage("forward"):
            model(x)
            with profiler.suspend():
                out = model(x)
        with profiler.stage("backward", phase="backward"):
            torch.autograd.grad(out.sum(), (x, model.weight), create_graph=create_graph)
    with pytest.raises(ValueError, match="without a matching forward"):
        profiler.get_report()


def test_neuromc_loss_matrix_product_only_contributes_backward_cost():
    model = nn.Linear(4, 3, bias=False)
    x = torch.randn(2, 4, requires_grad=True)
    target = torch.randn(3, 5)
    report = op_counter.estimate_neuromc_runtime_energy(
        model, x, target=target, loss_fn=lambda y, t: (y @ t).sum()
    )
    assert {k: v["mac"] for k, v in report.counts_by_core_type.items()} == {
        "ann_fe": 24,
        "ann_be": 24 + 30,
        "ann_we": 24,
    }


def test_neuromc_loss_ignores_detached_5d_batchnorm_target():
    model = nn.Linear(4, 3)
    x = torch.randn(2, 4, requires_grad=True)
    target = torch.randn(2, 3, 1, 1, 1)

    def loss_fn(y, t):
        return F.mse_loss(y, F.batch_norm(t, None, None, training=True).flatten(1))

    report = op_counter.estimate_neuromc_runtime_energy(
        model, x, target=target, loss_fn=loss_fn
    )
    assert report.primitive_counts["totals"]["mac"] == 3 * 2 * 4 * 3
    assert "with_bn" not in report.counts_by_process_key


@pytest.mark.parametrize("model", [nn.Linear(4, 4), nn.BatchNorm1d(4)])
def test_neuromc_gradient_edge_survives_deleted_output(model):
    x = torch.ones(3, 4, requires_grad=True)
    grad = torch.ones_like(x)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(model)
    with profiler:
        with profiler.stage("forward"):
            out = model(x)
            output_ref = weakref.ref(out)
            edge = torch.autograd.graph.get_gradient_edge(out)
            del out
        assert output_ref() is None
        with profiler.stage("backward", phase="backward"):
            torch.autograd.grad(edge, x, grad_outputs=grad)
    assert [f["phase"] for f in profiler.get_report().mapping_summary] == [
        "forward",
        "backward",
    ]


@pytest.mark.parametrize("model", [nn.Linear(4, 4, bias=False), nn.BatchNorm1d(4)])
def test_neuromc_rejects_same_shape_forward_from_another_thread(model):
    spike = torch.ones(3, 4, requires_grad=True)
    dense = torch.full_like(spike, 0.25, requires_grad=True)

    def profile(other):
        profiler = op_counter.NeuroMCEnergyProfiler()
        profiler.bind_model(model)
        with profiler:
            with profiler.stage("forward"):
                tracked = model(dense)
            assert tracked.grad_fn._sequence_nr() == other.grad_fn._sequence_nr()
            with profiler.stage("backward", phase="backward"):
                (tracked + other).sum().backward()
        return profiler.get_report()

    # The first forward in each fresh thread can have the same autograd sequence.
    with ThreadPoolExecutor(1) as producer, ThreadPoolExecutor(1) as consumer:
        other = producer.submit(model, spike).result()
        with pytest.raises(ValueError, match="without a matching forward"):
            consumer.submit(profile, other).result()


def test_neuromc_bmm_selective_gradients_on_retained_graph():
    model = nn.Identity()
    x = torch.ones(2, 4, 4, requires_grad=True)
    w = torch.randn_like(x, requires_grad=True)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(model)
    with profiler:
        with profiler.stage("forward"):
            loss = torch.bmm(x, w).sum()
        with profiler.stage("input", phase="backward"):
            torch.autograd.grad(loss, x, retain_graph=True)
        with profiler.stage("weight", phase="backward"):
            torch.autograd.grad(loss, w)
    assert [
        (f["stage"], f["core_type"], f["mac_count"])
        for f in profiler.get_report().mapping_summary
    ] == [("forward", "fp_soma", 128), ("input", "bp_grad", 128), ("weight", "wg", 128)]


def test_neuromc_interrupted_backward_does_not_leak_into_next_profile():
    def interrupt(*args):
        raise RuntimeError("interrupted")

    model = nn.Linear(4, 2)
    x = torch.randn(2, 4, requires_grad=True)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(model)
    with pytest.raises(RuntimeError, match="interrupted"), profiler:
        with profiler.stage("forward"):
            out = model(x)
        handle = out.grad_fn.register_hook(interrupt)
        with profiler.stage("backward", phase="backward"):
            out.sum().backward(retain_graph=True)
    handle.remove()
    with pytest.raises(ValueError, match="incomplete"):
        profiler.get_report()

    profiler.bind_model(model)
    with profiler:
        model(x)
    out.sum().backward()
    assert profiler.get_report().primitive_counts["totals"]["mac"] == 16


@pytest.mark.parametrize("same_stage", [False, True])
@pytest.mark.parametrize("failure", ["output", "node", "activation", "input"])
def test_neuromc_retry_after_interrupted_matrix_backward(same_stage, failure):
    def interrupt(*args):
        raise RuntimeError("interrupted")

    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    x = torch.randn(2, 4, requires_grad=True)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(model)
    with profiler:
        with profiler.stage("forward"):
            hidden = model[0](x)
            out = model[1](hidden)
        target = {"output": out, "node": out.grad_fn, "activation": hidden, "input": x}[
            failure
        ]
        handle = target.register_hook(interrupt)
        with profiler.stage("backward", phase="backward"):
            with pytest.raises(RuntimeError, match="interrupted"):
                out.sum().backward(retain_graph=True)
            handle.remove()
            with pytest.raises(ValueError, match="incomplete"):
                profiler.get_report()
            if same_stage:
                out.sum().backward()
        if not same_stage:
            with profiler.stage("retry", phase="backward"):
                out.sum().backward()
        assert x.grad is not None
        with pytest.raises(ValueError, match="incomplete"):
            profiler.get_report()


@pytest.mark.parametrize("reverse", [False, True])
def test_neuromc_batchnorm_backward_uses_its_own_input_and_time_steps(reverse):
    model = layer.BatchNorm1d(4, step_mode="m")
    spike = torch.ones(2, 3, 4, requires_grad=True)
    dense = torch.full((3, 5, 4), 0.25, requires_grad=True)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(model)
    with profiler:
        with profiler.stage("forward"):
            calls = [("spike", model(spike)), ("dense", model(dense))]
        for stage, out in reversed(calls) if reverse else calls:
            with profiler.stage(stage, phase="backward"):
                out.sum().backward()
    report = profiler.get_report()
    assert len(report.mapping_summary) == 4
    assert {
        f["stage"]: (f["core_type"], f["loop_dims"]["T"], f["loop_dims"]["B"])
        for f in report.mapping_summary
        if f["phase"] == "backward"
    } == {"spike": ("bp_bn", 2, 3), "dense": ("ann_bn_bp", 3, 5)}


def test_neuromc_selective_and_retained_batchnorm_backward():
    model = nn.BatchNorm1d(4)
    x = torch.ones(2, 4, requires_grad=True)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(model)
    with profiler:
        with profiler.stage("forward"):
            out = model(x)
            model(x * 0.5)
        with profiler.stage("backward", phase="backward"):
            out.sum().backward(retain_graph=True)
            out.sum().backward()
    report = profiler.get_report()
    assert [f["core_type"] for f in report.mapping_summary] == [
        "fp_bn",
        "ann_bn",
        "bp_bn",
        "bp_bn",
    ]


def test_neuromc_rejects_unmatched_functional_batchnorm_backward():
    x = torch.randn(3, 4, requires_grad=True)
    out = F.batch_norm(x, None, None, training=True)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(nn.Identity())
    with profiler:
        with profiler.stage("forward"):
            F.batch_norm(x, None, None, training=True)
        with profiler.stage("backward", phase="backward"):
            out.sum().backward()
    with pytest.raises(
        ValueError, match="BatchNorm backward without a matching forward"
    ):
        profiler.get_report()


def test_neuromc_backward_stage_escaping_before_first_dispatch():
    def interrupt(*args):
        raise RuntimeError("interrupted")

    model = nn.Linear(4, 2)
    x = torch.randn(2, 4, requires_grad=True)
    grad = torch.ones(2, 2)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(model)
    with profiler:
        with profiler.stage("forward"):
            out = model(x)
        with (
            out.register_hook(interrupt),
            pytest.raises(RuntimeError, match="interrupted"),
        ):
            with profiler.stage("backward", phase="backward"):
                out.backward(grad)
    with pytest.raises(ValueError, match="incomplete"):
        profiler.get_report()


def test_neuromc_exact_plain_sgd_optimizer_is_supported():
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_fn = nn.MSELoss()
    x = (torch.rand(2, 4) > 0.5).float()
    target = torch.randn(2, 2)

    report = op_counter.estimate_neuromc_runtime_energy(
        model, x, target=target, loss_fn=loss_fn, optimizer=optimizer
    )

    assert report.energy_by_stage["optimizer"] > 0.0
    assert report.energy_by_core_type["bp_grad_opt"] > 0.0
    assert report.energy_by_process_key["with_opt"] > 0.0
    assert any(
        item["source"] == "optimizer"
        and item["op_name"] == "sgd"
        and item["optimizer_has_momentum"] is False
        and item["optimizer_has_weight_decay"] is False
        for item in report.mapping_summary
    )


def test_neuromc_exact_sgd_with_momentum_and_weight_decay_is_supported():
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.1, momentum=0.9, weight_decay=0.01
    )
    loss_fn = nn.MSELoss()
    x = (torch.rand(2, 4) > 0.5).float()
    target = torch.randn(2, 2)

    report = op_counter.estimate_neuromc_runtime_energy(
        model, x, target=target, loss_fn=loss_fn, optimizer=optimizer
    )

    assert report.energy_by_stage["optimizer"] > 0.0
    assert any(
        item["source"] == "optimizer"
        and item["op_name"] == "sgd"
        and item["optimizer_has_momentum"] is True
        and item["optimizer_has_weight_decay"] is True
        for item in report.mapping_summary
    )


def test_neuromc_exact_online_learning_optimizer_step_each_time_step():
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    loss_fn = nn.MSELoss()
    xs = [torch.randn(3, 4), torch.randn(3, 4)]
    targets = [torch.randn(3, 2), torch.randn(3, 2)]

    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(model)
    profiler.bind_optimizer(optimizer)
    with profiler:
        for t, (x, target) in enumerate(zip(xs, targets, strict=True)):
            with profiler.stage(f"t{t}_forward", reuse_weights=t > 0):
                out = model(x)
            with profiler.suspend():
                loss = loss_fn(out, target)
            with profiler.stage(f"t{t}_backward", phase="backward"):
                loss.backward()
            with profiler.stage(f"t{t}_optimizer", phase="optimizer"):
                profiler.record_optimizer_step(f"t{t}_optimizer")
                with profiler.suspend():
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
        report = profiler.get_report()

    optimizer_items = [
        item for item in report.mapping_summary if item["source"] == "optimizer"
    ]
    assert report.energy_by_stage["t0_optimizer"] > 0.0
    assert report.energy_by_stage["t1_optimizer"] > 0.0
    assert {item["stage"] for item in optimizer_items} == {
        "t0_optimizer",
        "t1_optimizer",
    }
    assert any(
        item["stage"] == "t0_optimizer"
        and item["op_name"] == "sgd"
        and item["optimizer_has_momentum"] is True
        and item["optimizer_has_momentum_buffer"] is False
        for item in optimizer_items
    )
    assert any(
        item["stage"] == "t1_optimizer"
        and item["op_name"] == "sgd"
        and item["optimizer_has_momentum"] is True
        and item["optimizer_has_momentum_buffer"] is True
        for item in optimizer_items
    )


def test_neuromc_exact_sgd_optimizer_rejects_nesterov():
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, nesterov=True)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_optimizer(optimizer)

    with pytest.raises(ValueError, match="nesterov=False"):
        profiler._optimizer_fragments("optimizer")


def test_neuromc_exact_sgd_optimizer_rejects_dampening():
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, dampening=0.1)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_optimizer(optimizer)

    with pytest.raises(ValueError, match="dampening=0"):
        profiler._optimizer_fragments("optimizer")


def test_neuromc_exact_sgd_optimizer_rejects_maximize():
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, maximize=True)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_optimizer(optimizer)

    with pytest.raises(ValueError, match="maximize=False"):
        profiler._optimizer_fragments("optimizer")


def test_neuromc_exact_unsupported_op_raises():
    class UnsupportedModel(nn.Module):
        def forward(self, x):
            return torch.sin(x)

    model = UnsupportedModel()
    x = torch.randn(8, 8)

    with pytest.raises(ValueError, match="does not support"):
        op_counter.estimate_neuromc_runtime_energy(model, x)


def test_neuromc_exact_mixed_supported_and_unsupported_ops_still_raise():
    class MixedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(8, 8)

        def forward(self, x):
            return torch.tanh(self.linear(x))

    model = MixedModel()
    x = (torch.rand(4, 8) > 0.5).float()

    with pytest.raises(ValueError, match="does not support"):
        op_counter.estimate_neuromc_runtime_energy(model, x)


def test_neuromc_exact_frozen_linear_does_not_count_wg():
    model = nn.Linear(4, 3, bias=False)
    model.weight.requires_grad_(False)
    x = (torch.rand(2, 4) > 0.5).float().requires_grad_()
    target = torch.randn(2, 3)
    loss_fn = nn.MSELoss()

    report = op_counter.estimate_neuromc_runtime_energy(
        model, x, target=target, loss_fn=loss_fn
    )

    assert report.energy_by_core_type.get("bp_grad", 0.0) > 0.0
    assert report.energy_by_core_type.get("wg", 0.0) == 0.0


def test_neuromc_exact_functional_mm_backward_has_wg_fragment():
    class FunctionalMM(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(3, 5))

        def forward(self, x):
            return torch.mm(x, self.weight)

    model = FunctionalMM()
    x = (torch.rand(4, 3) > 0.7).float().requires_grad_()
    target = torch.randn(4, 5)
    loss_fn = nn.MSELoss()

    report = op_counter.estimate_neuromc_runtime_energy(
        model, x, target=target, loss_fn=loss_fn
    )

    assert report.energy_by_core_type.get("bp_grad", 0.0) > 0.0
    assert report.energy_by_core_type.get("wg", 0.0) > 0.0


def test_neuromc_exact_dense_functional_mm_backward_uses_ann_paths():
    class FunctionalMM(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(3, 5))

        def forward(self, x):
            return torch.mm(x, self.weight)

    model = FunctionalMM()
    x = torch.randn(4, 3, requires_grad=True)
    target = torch.randn(4, 5)
    loss_fn = nn.MSELoss()

    report = op_counter.estimate_neuromc_runtime_energy(
        model, x, target=target, loss_fn=loss_fn
    )

    assert report.energy_by_core_type.get("ann_be", 0.0) > 0.0
    assert report.energy_by_core_type.get("ann_we", 0.0) > 0.0


def test_neuromc_exact_same_shape_functional_mm_backward_keeps_spike_and_ann_labels():
    class DualFunctionalMM(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight_dense = nn.Parameter(torch.randn(3, 5))
            self.weight_spike = nn.Parameter(torch.randn(3, 5))

        def forward(self, x_dense, x_spike):
            return torch.mm(x_dense, self.weight_dense) + torch.mm(
                x_spike, self.weight_spike
            )

    model = DualFunctionalMM()
    x_dense = torch.randn(4, 3, requires_grad=True)
    x_spike = (torch.rand(4, 3) > 0.7).float().requires_grad_()
    target = torch.randn(4, 5)
    loss_fn = nn.MSELoss()

    report = op_counter.estimate_neuromc_runtime_energy(
        model, (x_dense, x_spike), target=target, loss_fn=loss_fn
    )

    assert report.energy_by_core_type.get("ann_be", 0.0) > 0.0
    assert report.energy_by_core_type.get("bp_grad", 0.0) > 0.0
    assert report.energy_by_core_type.get("ann_we", 0.0) > 0.0
    assert report.energy_by_core_type.get("wg", 0.0) > 0.0


@pytest.mark.parametrize("bias", [False, True])
def test_neuromc_counts_identical_linear_and_functional_calls(bias):
    class MixedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 3, bias=bias)

        def forward(self, x):
            return self.linear(x) + F.linear(x, self.linear.weight, self.linear.bias)

    report = op_counter.estimate_neuromc_runtime_energy(
        MixedModel(),
        torch.ones(2, 5, 4, requires_grad=True),
        target=torch.zeros(2, 5, 3),
        loss_fn=nn.MSELoss(),
    )
    assert {k: v["mac"] for k, v in report.counts_by_core_type.items()} == {
        "fp_soma": 240,
        "bp_grad": 240,
        "wg": 240,
    }
    assert all(item["source"] == "trace" for item in report.mapping_summary)
    assert len(report.mapping_summary) == 6


def test_neuromc_exact_dense_linear_uses_ann_forward_path():
    model = nn.Linear(8, 4, bias=False)
    x = torch.randn(3, 8)

    report = op_counter.estimate_neuromc_runtime_energy(model, x)

    assert report.energy_by_core_type["ann_fe"] > 0.0
    assert report.energy_base_memory_pj > 0.0
    assert any(
        item["op_name"] == "aten.mm.default"
        and item["core_type"] == "ann_fe"
        and item["input_precision_bits"] == 16
        for item in report.mapping_summary
    )


def test_neuromc_exact_dense_conv2d_uses_ann_forward_path():
    model = nn.Conv2d(2, 3, kernel_size=3, padding=1, bias=False)
    x = torch.randn(4, 2, 5, 5)

    report = op_counter.estimate_neuromc_runtime_energy(model, x)

    assert report.energy_by_core_type["ann_fe"] > 0.0
    assert report.energy_base_memory_pj > 0.0
    assert any(
        item["op_name"] == "aten.convolution.default"
        and item["core_type"] == "ann_fe"
        and item["input_precision_bits"] == 16
        for item in report.mapping_summary
    )


def test_neuromc_exact_dense_training_uses_ann_backward_paths():
    model = nn.Linear(8, 4, bias=False)
    x = torch.randn(3, 8, requires_grad=True)
    target = torch.randn(3, 4)
    loss_fn = nn.MSELoss()

    report = op_counter.estimate_neuromc_runtime_energy(
        model, x, target=target, loss_fn=loss_fn
    )

    assert report.energy_by_core_type["ann_fe"] > 0.0
    assert report.energy_by_core_type["ann_be"] > 0.0
    assert report.energy_by_core_type["ann_we"] > 0.0
    assert report.primitive_counts["totals"]["mac"] == 3 * 3 * 8 * 4


@pytest.mark.parametrize(
    "grad_input, grad_weight", [(True, False), (False, True), (True, True)]
)
def test_neuromc_conv1d_backward_counts_requested_gradients(grad_input, grad_weight):
    model = nn.Conv1d(4, 6, 3, groups=2, bias=False)
    model.weight.requires_grad_(grad_weight)
    x = torch.randn(2, 4, 7, requires_grad=grad_input)
    report = op_counter.estimate_neuromc_runtime_energy(
        model, x, target=torch.zeros(2, 6, 5), loss_fn=nn.MSELoss()
    )
    expected = {"ann_fe": 360}
    if grad_input:
        expected["ann_be"] = 360
    if grad_weight:
        expected["ann_we"] = 360
    assert {k: v["mac"] for k, v in report.counts_by_core_type.items()} == expected


def test_neuromc_exact_dense_weight_grad_costs_more_than_spike_weight_grad():
    torch.manual_seed(0)
    model_spike = nn.Linear(8, 4, bias=False)
    x_spike = (torch.rand(3, 8) > 0.6).float().requires_grad_()
    target_spike = torch.randn(3, 4)
    loss_fn = nn.MSELoss()
    spike_report = op_counter.estimate_neuromc_runtime_energy(
        model_spike, x_spike, target=target_spike, loss_fn=loss_fn
    )

    model_dense = nn.Linear(8, 4, bias=False)
    x_dense = torch.randn(3, 8, requires_grad=True)
    target_dense = torch.randn(3, 4)
    dense_report = op_counter.estimate_neuromc_runtime_energy(
        model_dense, x_dense, target=target_dense, loss_fn=loss_fn
    )

    assert spike_report.energy_by_core_type["wg"] > 0.0
    assert dense_report.energy_by_core_type["ann_we"] > 0.0
    assert (
        dense_report.energy_by_core_type["ann_we"]
        > spike_report.energy_by_core_type["wg"]
    )


def test_neuromc_exact_dense_batchnorm_training_uses_ann_bn_labels():
    model = nn.Sequential(nn.Linear(8, 8), nn.BatchNorm1d(8))
    x = torch.randn(4, 8, requires_grad=True)
    target = torch.randn(4, 8)
    loss_fn = nn.MSELoss()

    report = op_counter.estimate_neuromc_runtime_energy(
        model, x, target=target, loss_fn=loss_fn
    )

    assert report.energy_by_core_type["ann_bn"] > 0.0
    assert report.energy_by_core_type["ann_bn_bp"] > 0.0
    assert report.energy_by_process_key["with_bn"] > 0.0


def test_neuromc_exact_dense_batchnorm2d_forward_uses_ann_bn_label():
    model = nn.Sequential(nn.Conv2d(2, 4, kernel_size=3, padding=1), nn.BatchNorm2d(4))
    x = torch.randn(2, 2, 5, 5)

    report = op_counter.estimate_neuromc_runtime_energy(model, x)

    assert report.energy_by_core_type["ann_bn"] > 0.0
    assert any(
        item["op_name"] == "bn.forward" and item["core_type"] == "ann_bn"
        for item in report.mapping_summary
    )


def test_neuromc_exact_mixed_model_dense_bn_keeps_ann_label_before_spike_node():
    model = nn.Sequential(nn.Linear(8, 8), nn.BatchNorm1d(8), neuron.IFNode())
    x = torch.randn(3, 8)

    report = op_counter.estimate_neuromc_runtime_energy(model, x)

    assert report.energy_by_core_type["ann_bn"] > 0.0
    assert not any(
        item["op_name"] == "bn.forward" and item["core_type"] == "fp_bn"
        for item in report.mapping_summary
    )


def test_neuromc_exact_mixed_model_reports_ann_and_snn_paths():
    model = nn.Sequential(nn.Linear(8, 8), neuron.IFNode(), nn.Linear(8, 4))
    x = torch.randn(3, 8)

    report = op_counter.estimate_neuromc_runtime_energy(model, x)

    assert report.energy_by_core_type["ann_fe"] > 0.0
    assert report.energy_by_core_type["fp_soma"] > 0.0
    assert any(
        item["op_name"] == "aten.addmm.default" and item["core_type"] == "ann_fe"
        for item in report.mapping_summary
    )
    assert any(
        item["op_name"] == "aten.addmm.default" and item["core_type"] == "fp_soma"
        for item in report.mapping_summary
    )


def test_neuromc_exact_dense_mixed_linear_and_functional_mm_use_ann_path():
    class MixedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 4, bias=False)
            self.weight = nn.Parameter(torch.randn(4, 3))

        def forward(self, x):
            return self.linear(x)[:, :3] + torch.mm(x, self.weight)

    model = MixedModel()
    x = torch.randn(5, 4)

    report = op_counter.estimate_neuromc_runtime_energy(model, x)

    expected_mac = 5 * 4 * 4 + 5 * 4 * 3
    assert report.primitive_counts["totals"]["mac"] == expected_mac
    assert report.counts_by_core_type["ann_fe"]["mac"] == expected_mac
    assert any(
        item["op_name"] == "aten.mm.default" and item["core_type"] == "ann_fe"
        for item in report.mapping_summary
    )


def test_neuromc_exact_dense_mixed_linear_and_functional_addmm_use_ann_path():
    class MixedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 4, bias=False)
            self.bias = nn.Parameter(torch.randn(3))
            self.weight = nn.Parameter(torch.randn(4, 3))

        def forward(self, x):
            return self.linear(x)[:, :3] + torch.addmm(self.bias, x, self.weight)

    model = MixedModel()
    x = torch.randn(5, 4)

    report = op_counter.estimate_neuromc_runtime_energy(model, x)

    expected_mac = 5 * 4 * 4 + 5 * 4 * 3
    assert report.primitive_counts["totals"]["mac"] == expected_mac
    assert report.counts_by_core_type["ann_fe"]["mac"] == expected_mac
    assert any(
        item["op_name"] == "aten.addmm.default" and item["core_type"] == "ann_fe"
        for item in report.mapping_summary
    )


def test_neuromc_exact_stage_conv_type_controls_bn_backward_counts():
    model = nn.BatchNorm1d(8)
    loss_fn = nn.MSELoss()
    x = torch.randn(3, 8, requires_grad=True)
    target = torch.randn(3, 8)

    def run(stage_name: str):
        model.zero_grad(set_to_none=True)
        profiler = op_counter.NeuroMCEnergyProfiler()
        profiler.bind_model(model)
        with profiler:
            with profiler.stage("forward"):
                out = model(x)
            with profiler.suspend():
                loss = loss_fn(out, target)
            with profiler.stage(
                stage_name,
                phase="backward",
                batch_norm_backward=stage_name == "backward",
            ):
                loss.backward()
        return profiler.get_report()

    report_default = run("backward")
    report_without = run("without_bp_bn_backward")

    assert report_default.counts_by_process_key["with_bn"]["add"] > 0
    assert (
        report_default.counts_by_process_key["with_bn"]["add"]
        > report_without.counts_by_process_key["with_bn"]["add"]
    )


def test_neuromc_exact_bn_backward_counts_scale_with_batch():
    model = nn.BatchNorm2d(8)
    loss_fn = nn.MSELoss()

    def run(batch_size: int):
        x = torch.randn(batch_size, 8, 2, 2, requires_grad=True)
        target = torch.randn(batch_size, 8, 2, 2)
        model.zero_grad(set_to_none=True)
        profiler = op_counter.NeuroMCEnergyProfiler()
        profiler.bind_model(model)
        with profiler:
            with profiler.stage("forward"):
                out = model(x)
            with profiler.suspend():
                loss = loss_fn(out, target)
            with profiler.stage("backward", phase="backward"):
                loss.backward()
        return profiler.get_report()

    report_b1 = run(1)
    report_b4 = run(4)
    assert (
        report_b4.counts_by_process_key["with_bn"]["add"]
        > report_b1.counts_by_process_key["with_bn"]["add"]
    )


def test_neuromc_spike_nnz_empty_tensor_returns_none():
    x = torch.empty(0)
    assert _is_spike(x) is False
    assert _spike_nnz(x) is None


def test_neuromc_profiler_keeps_inputs_off_user_modules():
    model = nn.Linear(4, 3)
    x = (torch.rand(2, 4) > 0.5).float()
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(model)
    with profiler:
        with profiler.stage("forward"):
            _ = model(x)
        assert not hasattr(model, "_neuromc_last_input")


def test_neuromc_exact_conv3d_is_rejected():
    model = nn.Conv3d(2, 4, kernel_size=3, padding=1)
    x = torch.randn(1, 2, 4, 4, 4)
    with pytest.raises(ValueError, match="Conv3d"):
        op_counter.estimate_neuromc_runtime_energy(model, x)


def test_neuromc_rejects_transposed_convolution():
    with pytest.raises(ValueError, match="non-transposed"):
        op_counter.estimate_neuromc_runtime_energy(
            nn.ConvTranspose2d(2, 4, 3), torch.randn(1, 2, 4, 4)
        )


def test_neuromc_bind_model_rejects_conv3d_before_registering_hooks():
    class MixedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 4)
            self.conv3d = nn.Conv3d(1, 1, kernel_size=3, padding=1)

    model = MixedModel()
    profiler = op_counter.NeuroMCEnergyProfiler()
    with pytest.raises(ValueError, match="Conv3d"):
        profiler.bind_model(model)
    assert len(model.linear._forward_hooks) == 0
    assert len(model.linear._backward_hooks) == 0


def test_neuromc_bind_model_rejects_rebinding_different_model():
    profiler = op_counter.NeuroMCEnergyProfiler()
    model1 = nn.Linear(4, 3)
    model2 = nn.Linear(4, 3)
    profiler.bind_model(model1)
    with pytest.raises(RuntimeError, match="already bound"):
        profiler.bind_model(model2)


def test_neuromc_exact_ann_forward_input_is_supported():
    model = nn.Linear(8, 4, bias=False)
    x = torch.randn(3, 8)
    report = op_counter.estimate_neuromc_runtime_energy(model, x)
    assert report.energy_total_pj > 0.0
    assert report.energy_by_core_type["ann_fe"] > 0.0


def test_neuromc_exact_memory_config_api():
    cfg = op_counter.MemoryHierarchyConfig()
    cfg.validate()
    assert cfg.technology_nm == 32
    with pytest.raises(AttributeError):
        cfg.preset_name = "invalid"
    with pytest.raises(AttributeError):
        cfg.technology_nm = 7
    assert "dram" in cfg.memory_instances
    assert cfg.memory_instances["sram_fp_conv_in_w"].size_bits == 4_718_592
    assert cfg.memory_instances["sram_2MB"].size_bits == 16_777_216


def test_neuromc_trace_releases_inputs_before_get_report():
    model = nn.Linear(4, 3, bias=False)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(model)
    x = torch.rand(2, 4)
    ref = weakref.ref(x)
    with profiler:
        model(x).sum()
        del x
        assert ref() is None
    assert profiler.get_report().primitive_counts["totals"]["mac"] == 24


@pytest.mark.parametrize("optimizer_cls", [torch.optim.Adam, torch.optim.AdamW])
def test_neuromc_exact_optimizer_counts_mixed_parameter_shapes(optimizer_cls):
    model = nn.Linear(2, 3, bias=True)
    optimizer = optimizer_cls(model.parameters(), lr=1e-3)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_optimizer(optimizer)

    model.weight.grad = torch.ones_like(model.weight)
    model.bias.grad = torch.ones_like(model.bias)

    (fragment,) = profiler._optimizer_fragments("optimizer")
    counts = profiler._extra_counts(fragment)
    bits, _ = profiler._extra_memory_for_fragment(fragment)

    n = model.weight.numel() + model.bias.numel()
    assert (counts["add"], counts["mul"], counts["sqrt"]) == (4 * n, 11 * n, n)
    for level in ("reg", "sram"):
        assert bits[level]["rh2l"] == n * 6 * 32
        assert bits[level]["wl2h"] == n * 5 * 32
    assert bits["reg"]["wh2l"] == n * 6 * 32
    assert bits["reg"]["rl2h"] == n * 5 * 32


def test_neuromc_exact_sgd_optimizer_counts_plain_step():
    model = nn.Linear(2, 3, bias=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_optimizer(optimizer)

    model.weight.grad = torch.ones_like(model.weight)
    model.bias.grad = torch.ones_like(model.bias)

    fragments = profiler._optimizer_fragments("optimizer")
    add, mul, sqrt, rh2l, wl2h = _optimizer_fragment_totals(profiler, fragments)

    total_params = model.weight.numel() + model.bias.numel()
    assert add == total_params
    assert mul == total_params
    assert sqrt == 0
    assert rh2l == total_params * 2 * 32
    assert wl2h == total_params * 32


def test_neuromc_exact_sgd_optimizer_counts_weight_decay_only_step():
    model = nn.Linear(2, 3, bias=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, weight_decay=0.01)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_optimizer(optimizer)

    model.weight.grad = torch.ones_like(model.weight)
    model.bias.grad = torch.ones_like(model.bias)

    fragments = profiler._optimizer_fragments("optimizer")
    add, mul, sqrt, rh2l, wl2h = _optimizer_fragment_totals(profiler, fragments)

    total_params = model.weight.numel() + model.bias.numel()
    assert add == total_params * 2
    assert mul == total_params * 2
    assert sqrt == 0
    assert rh2l == total_params * 2 * 32
    assert wl2h == total_params * 32


def test_neuromc_exact_sgd_optimizer_counts_momentum_first_step():
    model = nn.Linear(2, 3, bias=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_optimizer(optimizer)

    model.weight.grad = torch.ones_like(model.weight)
    model.bias.grad = torch.ones_like(model.bias)

    fragments = profiler._optimizer_fragments("optimizer")
    add, mul, sqrt, rh2l, wl2h = _optimizer_fragment_totals(profiler, fragments)

    total_params = model.weight.numel() + model.bias.numel()
    assert add == total_params
    assert mul == total_params
    assert sqrt == 0
    assert rh2l == total_params * 2 * 32
    assert wl2h == total_params * 2 * 32
    assert any(
        fragment.op_name == "sgd"
        and fragment.optimizer_has_momentum
        and not fragment.optimizer_has_momentum_buffer
        for fragment in fragments
    )


def test_neuromc_exact_sgd_optimizer_counts_momentum_with_existing_buffer():
    model = nn.Linear(2, 3, bias=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_optimizer(optimizer)

    for param in model.parameters():
        optimizer.state[param]["momentum_buffer"] = torch.ones_like(param)
        param.grad = torch.ones_like(param)

    fragments = profiler._optimizer_fragments("optimizer")
    add, mul, sqrt, rh2l, wl2h = _optimizer_fragment_totals(profiler, fragments)

    total_params = model.weight.numel() + model.bias.numel()
    assert add == total_params * 2
    assert mul == total_params * 2
    assert sqrt == 0
    assert rh2l == total_params * 3 * 32
    assert wl2h == total_params * 2 * 32
    assert all(
        fragment.optimizer_has_momentum_buffer
        for fragment in fragments
        if fragment.op_name == "sgd"
    )


def test_neuromc_exact_sgd_optimizer_counts_momentum_and_weight_decay():
    model = nn.Linear(2, 3, bias=True)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.1, momentum=0.9, weight_decay=0.01
    )
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_optimizer(optimizer)

    for param in model.parameters():
        optimizer.state[param]["momentum_buffer"] = torch.ones_like(param)
        param.grad = torch.ones_like(param)

    fragments = profiler._optimizer_fragments("optimizer")
    add, mul, sqrt, rh2l, wl2h = _optimizer_fragment_totals(profiler, fragments)

    total_params = model.weight.numel() + model.bias.numel()
    assert add == total_params * 3
    assert mul == total_params * 3
    assert sqrt == 0
    assert rh2l == total_params * 3 * 32
    assert wl2h == total_params * 2 * 32


def test_neuromc_exact_sgd_optimizer_counts_mixed_param_groups():
    model = nn.Linear(2, 3, bias=True)
    optimizer = torch.optim.SGD(
        [
            {"params": [model.bias], "lr": 0.1},
            {
                "params": [model.weight],
                "lr": 0.1,
                "momentum": 0.9,
                "weight_decay": 0.01,
            },
        ]
    )
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_optimizer(optimizer)

    model.bias.grad = torch.ones_like(model.bias)
    model.weight.grad = torch.ones_like(model.weight)
    optimizer.state[model.weight]["momentum_buffer"] = torch.ones_like(model.weight)

    fragments = profiler._optimizer_fragments("optimizer")
    add, mul, sqrt, rh2l, wl2h = _optimizer_fragment_totals(profiler, fragments)

    bias_numel = model.bias.numel()
    weight_numel = model.weight.numel()
    assert add == bias_numel + weight_numel * 3
    assert mul == bias_numel + weight_numel * 3
    assert sqrt == 0
    assert rh2l == (bias_numel * 2 + weight_numel * 3) * 32
    assert wl2h == (bias_numel + weight_numel * 2) * 32
    assert len(fragments) == 2


def test_neuromc_default_config_validates():
    cfg = op_counter.MemoryHierarchyConfig()
    cfg.validate()


def test_neuromc_exact_optimizer_skips_params_without_grad():
    model = nn.Linear(2, 3, bias=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_optimizer(optimizer)

    model.weight.grad = torch.ones_like(model.weight)
    model.bias.grad = None

    (fragment,) = profiler._optimizer_fragments("optimizer")
    counts = profiler._extra_counts(fragment)

    assert fragment.input_numel == 0
    assert fragment.weight_numel == model.weight.numel()
    assert counts["add"] == 4 * model.weight.numel()
    assert counts["mul"] == 11 * model.weight.numel()
    assert counts["sqrt"] == model.weight.numel()


def test_neuromc_exact_multi_step_trace_batchnorm_is_rejected():
    class FunctionalBN(nn.Module):
        def forward(self, x):
            return torch.nn.functional.batch_norm(
                x,
                running_mean=None,
                running_var=None,
                weight=None,
                bias=None,
                training=True,
            )

    model = FunctionalBN()
    x = torch.randn(3, 2, 4, 5, 5)

    with pytest.raises(ValueError, match="multi-step or 3D BatchNorm trace fallback"):
        op_counter.estimate_neuromc_runtime_energy(model, x)


def test_neuromc_strided_backward_uses_full_gradient_grid():
    conv = nn.Conv2d(4, 8, 3, padding=1, stride=[2], groups=2, bias=False)
    x = torch.ones(1, 4, 6, 6, requires_grad=True)
    report = op_counter.estimate_neuromc_runtime_energy(
        conv, x, target=torch.zeros(1, 8, 3, 3), loss_fn=nn.MSELoss()
    )
    counts = report.counts_by_core_type
    assert counts["fp_soma"]["mac"] == 3 * 3 * conv.weight.numel()
    assert (
        counts["bp_grad"]["mac"] == counts["wg"]["mac"] == 6 * 6 * conv.weight.numel()
    )


def test_neuromc_multi_step_conv2d_reports_executed_batch():
    model = layer.Conv2d(2, 3, kernel_size=3, padding=1, bias=False, step_mode="m")
    x = (torch.rand(4, 2, 2, 5, 5) > 0.5).float()

    report = op_counter.estimate_neuromc_runtime_energy(model, x)

    expected_mac = 4 * 2 * 2 * 3 * 5 * 5 * 3 * 3
    assert report.primitive_counts["totals"]["mac"] == expected_mac
    assert any(
        item["loop_dims"]["T"] == 1
        and item["loop_dims"]["B"] == 8
        and item["loop_dims"]["C"] == 2
        and item["loop_dims"]["K"] == 3
        for item in report.mapping_summary
        if item["op_name"] == "aten.convolution.default"
    )


@pytest.mark.parametrize(
    ("model", "shape"),
    [
        (nn.Conv1d(4, 6, 3, groups=2), (4, 7)),
        (
            nn.Sequential(
                layer.Conv2d(4, 6, 3, groups=2, padding="same", step_mode="m"),
                layer.BatchNorm2d(6, step_mode="m"),
                layer.Flatten(step_mode="m"),
                layer.Linear(6 * 5 * 5, 8, step_mode="m"),
            ),
            (3, 2, 4, 5, 5),
        ),
    ],
)
def test_neuromc_inference_mode_matches_decomposed_aten(model, shape):
    model.eval()
    x = torch.randn(shape)
    with torch.no_grad():
        reference = op_counter.estimate_neuromc_runtime_energy(model, x)
    with torch.inference_mode():
        report = op_counter.estimate_neuromc_runtime_energy(model, x)
    assert report.counts_by_core_type == reference.counts_by_core_type
    assert report.memory_bits_by_level == reference.memory_bits_by_level
    assert report.energy_by_core_type == reference.energy_by_core_type


@pytest.mark.parametrize(
    "model",
    [
        layer.BatchNorm2d(4, step_mode="m"),
        layer.SeqToANNContainer(nn.BatchNorm2d(4)),
        layer.StepModeContainer(False, "m", layer.BatchNorm2d(4)),
    ],
)
def test_neuromc_exact_multi_step_batchnorm2d_uses_true_channel_dim(model):
    x = torch.randn(3, 2, 4, 5, 5)

    inputs = {"x_seq": x} if isinstance(model, layer.SeqToANNContainer) else x
    report = op_counter.estimate_neuromc_runtime_energy(model, inputs)

    assert report.counts_by_process_key["with_bn"]["sqrt"] == 4 * 3
    assert any(
        item["loop_dims"]["T"] == 3
        and item["loop_dims"]["B"] == 2
        and item["loop_dims"]["K"] == 4
        for item in report.mapping_summary
        if item["op_name"] == "bn.forward"
    )


def test_neuromc_runtime_counts_only_the_executed_branch():
    class BranchModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.left = nn.Linear(4, 3, bias=False)
            self.right = nn.Linear(4, 7, bias=False)

        def forward(self, x, use_left):
            return self.left(x) if use_left else self.right(x)

    model = BranchModel().eval()
    x = torch.zeros(2, 4)
    left = op_counter.estimate_neuromc_runtime_energy(model, (x, True))
    right = op_counter.estimate_neuromc_runtime_energy(model, (x, False))

    assert left.primitive_counts["totals"]["mac"] == 2 * 4 * 3
    assert right.primitive_counts["totals"]["mac"] == 2 * 4 * 7
    assert len(left.mapping_summary) == len(right.mapping_summary) == 1


def test_neuromc_functional_convolution_backward_matches_module():
    class FunctionalConv(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(3, 2, 3, 3))

        def forward(self, x):
            return torch.nn.functional.conv2d(x, self.weight)

    model = FunctionalConv().train()
    x = torch.randn(1, 2, 5, 5, requires_grad=True)

    def profile(module):
        return op_counter.estimate_neuromc_runtime_energy(
            module,
            x,
            target=torch.empty(0),
            loss_fn=lambda output, target: output.sum(),
        )

    report = profile(model)
    reference = profile(nn.Conv2d(2, 3, 3, bias=False))
    assert report.energy_by_core_type == reference.energy_by_core_type
    assert report.memory_bits_by_level == reference.memory_bits_by_level
    assert {
        f["core_type"]: f["mac_count"]
        for f in report.mapping_summary
        if f["op_name"] == "aten.convolution_backward.default"
    } == {"ann_be": 486, "ann_we": 486}


def test_neuromc_forward_mapping_counts_partial_sum_traffic():
    model = nn.Sequential(
        nn.Conv2d(16, 16, 3, bias=False),
        neuron.IFNode(),
    ).eval()
    x = torch.zeros(1, 16, 6, 6)

    report = op_counter.estimate_neuromc_runtime_energy(model, x)
    memory = report.memory_bits_by_level["by_level_dir"]
    output_numel = 16 * 4 * 4
    reduction_chunks = 3 * 3

    assert report.energy_base_memory_pj == pytest.approx(43_398.080536705806)
    assert memory["sram"]["rh2l"] >= output_numel * (reduction_chunks - 1) * 16
    assert memory["sram"]["wl2h"] >= output_numel * reduction_chunks * 16


class _ModuleAndFunctionalConv(nn.Module):
    def __init__(self, conv, weight, stride):
        super().__init__()
        self.conv = conv
        self.weight = nn.Parameter(weight)
        self.stride = stride

    def forward(self, a, b):
        return self.conv(a).sum() + F.conv2d(b, self.weight, stride=self.stride).sum()


@pytest.mark.parametrize(
    ("conv", "weight_shape", "stride", "a_shape", "b_shape"),
    [
        # Same per-group signature as the functional call only because of groups.
        (
            nn.Conv2d(8, 8, 1, groups=2, bias=False),
            (8, 4, 1, 1),
            (1, 2),
            (1, 8, 2, 2),
            (1, 4, 2, 4),
        ),
        (nn.Conv2d(4, 8, 1, bias=False), (8, 4, 1, 1), 1, (1, 4, 2, 2), (1, 4, 2, 2)),
    ],
)
def test_neuromc_counts_functional_conv_matching_a_module_conv(
    conv, weight_shape, stride, a_shape, b_shape
):
    model = _ModuleAndFunctionalConv(conv, torch.randn(weight_shape), stride)
    report = op_counter.estimate_neuromc_runtime_energy(
        model, (torch.randn(a_shape), torch.randn(b_shape))
    )

    assert report.primitive_counts["totals"]["mac"] == 2 * 8 * 2 * 2 * 4


@pytest.mark.parametrize("groups", [1, 4, 32])
@pytest.mark.parametrize("spike", [False, True])
def test_neuromc_weight_gradient_input_reuse_stays_within_groups(groups, spike):
    model = nn.Conv2d(32, 32, 1, groups=groups, bias=False)
    x = torch.ones(1, 32, 2, 2) if spike else torch.randn(1, 32, 2, 2)
    forward = op_counter.estimate_neuromc_runtime_energy(model, x)
    training = op_counter.estimate_neuromc_runtime_energy(
        model, x, target=torch.zeros_like(x), loss_fn=nn.MSELoss()
    )
    reads = training.memory_bits_by_level["by_level_dir"]["sram"]["rh2l"]
    reads -= forward.memory_bits_by_level["by_level_dir"]["sram"]["rh2l"]
    # Both operands span 32 channels. Each can reuse up to 16 within its group.
    elements = 128 * (2 if groups == 1 else 1)
    assert reads == elements * ((1 if spike else 16) + 16)


def test_neuromc_counts_matching_module_and_functional_bn_once_each():
    class MixedBN(nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = nn.BatchNorm1d(4)

        def forward(self, x):
            return self.bn(x) + F.batch_norm(x, None, None, training=True)

    report = op_counter.estimate_neuromc_runtime_energy(
        MixedBN(),
        torch.ones(3, 4, requires_grad=True),
        target=torch.zeros(3, 4),
        loss_fn=nn.MSELoss(),
    )
    assert [f["core_type"] for f in report.mapping_summary].count("fp_bn") == 2
    assert [f["core_type"] for f in report.mapping_summary].count("bp_bn") == 2
    assert len(report.mapping_summary) == 4


def test_neuromc_soma_requires_an_executed_operator():
    class Bypass(neuron.IFNode):
        def forward(self, x):
            return x

    model = nn.Sequential(nn.Linear(4, 3), Bypass())
    with pytest.raises(ValueError, match="soma"):
        op_counter.estimate_neuromc_runtime_energy(model, torch.ones(1, 4))


def test_neuromc_soma_trace_records_one_update_per_forward():
    model = neuron.IFNode(step_mode="m")
    x = torch.ones(3, 2, 4)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(model)
    with profiler, torch.no_grad():
        model(x)
        with profiler.suspend():
            model(x)
        model(x)
    soma = [
        e
        for e in profiler.get_report().mapping_summary
        if e["op_name"] == "soma.forward"
    ]
    assert len(soma) == 2
    assert all(e["source"] == "trace" for e in soma)


@pytest.mark.parametrize(
    "node", [neuron.IFNode(), neuron.SimpleIFNode(), neuron.SimpleLIFNode(2.0, True)]
)
def test_neuromc_soma_inference_matches_no_grad(node):
    node.step_mode = "m"
    node.eval()
    x = torch.rand(3, 2, 4)
    with torch.no_grad():
        reference = op_counter.estimate_neuromc_runtime_energy(node, x)
    node.reset()
    with torch.inference_mode():
        actual = op_counter.estimate_neuromc_runtime_energy(node, x)
    assert actual.counts_by_core_type == reference.counts_by_core_type
    assert actual.memory_bits_by_level == reference.memory_bits_by_level


@pytest.mark.parametrize(
    "loss_fn, target",
    [
        (nn.CrossEntropyLoss(), torch.tensor([0, 1])),
        (nn.L1Loss(), torch.zeros(2, 3)),
    ],
)
def test_neuromc_loss_backward_nodes_are_exempt_without_hiding_model_ops(
    loss_fn, target
):
    x = torch.ones(2, 4, requires_grad=True)
    report = op_counter.estimate_neuromc_runtime_energy(
        nn.Sequential(nn.Linear(4, 3), neuron.LIFNode()),
        x,
        target=target,
        loss_fn=loss_fn,
    )
    assert report.energy_by_stage["backward"] > 0

    class Difference(nn.Module):
        def forward(self, t):
            return 1 - t

    with pytest.raises(ValueError, match="aten.neg"):
        op_counter.estimate_neuromc_runtime_energy(
            nn.Sequential(nn.Linear(4, 3), neuron.IFNode(), Difference()),
            x,
            target=target,
            loss_fn=loss_fn,
        )


@pytest.mark.parametrize(
    "bn_layer",
    [
        layer.ThresholdDependentBatchNorm2d(1.0, 1.0, 8),
        layer.TemporalEffectiveBatchNorm2d(4, 8),
    ],
)
def test_neuromc_preserves_multistep_dims_for_tdbn_and_tebn(bn_layer):
    x = torch.randn(4, 2, 8, 6, 6)
    report = op_counter.estimate_neuromc_runtime_energy(bn_layer.eval(), x)
    bn_entries = [e for e in report.mapping_summary if e["op_name"] == "bn.forward"]
    assert len(bn_entries) == 1
    assert bn_entries[0]["loop_dims"]["T"] == 4
    assert bn_entries[0]["loop_dims"]["B"] == 2


def test_neuromc_profiler_reuses_bound_model_across_contexts():
    model = nn.Linear(4, 3).eval()
    x = torch.ones(2, 4)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(model)
    with profiler:
        model(x)
    first = profiler.get_report()
    with profiler:
        model(x)
    second = profiler.get_report()
    assert second.energy_total_pj == pytest.approx(first.energy_total_pj)
    assert first.energy_total_pj > 0


def test_neuromc_accepts_repeat_input():
    class RepeatConv(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = layer.Conv2d(2, 4, 3, padding=1, step_mode="m")

        def forward(self, x):
            return self.conv(x.unsqueeze(0).repeat(2, 1, 1, 1, 1))

    report = op_counter.estimate_neuromc_runtime_energy(
        RepeatConv().eval(), torch.ones(1, 2, 4, 4)
    )
    assert report.energy_total_pj > 0


def test_neuromc_rejects_partial_report_and_preserves_optimizer_state():
    broken = nn.Sequential(nn.Conv2d(1, 1, 1), nn.ConvTranspose2d(1, 1, 1))
    x_conv = torch.ones(1, 1, 2, 2)
    profiler = op_counter.NeuroMCEnergyProfiler()
    profiler.bind_model(broken)
    with pytest.raises(ValueError, match="non-transposed"):
        with profiler:
            broken(x_conv)
    with pytest.raises(ValueError, match="incomplete"):
        profiler.get_report()

    linear = nn.Linear(2, 3)
    sgd = torch.optim.SGD([linear.weight], lr=0.1, momentum=0.9)
    linear.bias.grad = torch.full_like(linear.bias, 100.0)
    op_counter.estimate_neuromc_runtime_energy(
        linear,
        torch.ones(2, 2),
        target=torch.tensor(0),
        loss_fn=lambda y, _: y.sum(),
        optimizer=sgd,
    )
    assert torch.allclose(linear.bias.grad, torch.full_like(linear.bias, 2.0))
    assert len(sgd.state) == 0

    class BroadcastMatmul(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.full((4, 3, 5), 2.0))

        def forward(self, x):
            return torch.matmul(x, self.w)

    with torch.inference_mode():
        bm_report = op_counter.estimate_neuromc_runtime_energy(
            BroadcastMatmul().eval(), torch.full((1, 2, 3), 2.0)
        )
    assert bm_report.primitive_counts["totals"]["mac"] == 120

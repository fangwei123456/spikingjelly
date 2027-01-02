import math
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
import torch.nn as nn

from spikingjelly.activation_based import layer, neuron, op_counter, surrogate
from spikingjelly.activation_based.op_counter.spikesim.formulas import (
    compute_spikesim_event_energy_breakdown,
)


def _dense_stage_energy(
    *,
    in_channels: int,
    out_channels: int,
    out_shape: tuple[int, int, int, int],
    kernel_size: tuple[int, int],
    config: op_counter.SpikeSimEnergyConfig,
) -> float:
    num_sites = out_shape[0] * out_shape[2] * out_shape[3]
    p_i = math.ceil(in_channels / config.xbar_size)
    q_i = math.ceil(out_channels / config.xbar_size)
    k_h, k_w = kernel_size
    pe_cycle_energy = (
        config.patch_control_energy_pj
        + config.neuron_pj
        + (config.xbar_size / 8.0) * k_h * k_w * config.xbar_array_energy_pj
    )
    return num_sites * p_i * q_i * pe_cycle_energy


def test_spikesim_event_energy_dense_equivalence():
    config = op_counter.SpikeSimEnergyConfig(xbar_size=4)
    model = nn.Conv2d(3, 5, kernel_size=3, padding=0, bias=False).eval()
    x = torch.ones(2, 3, 8, 8)

    report = op_counter.estimate_spikesim_energy(model, x, config=config)

    out = model(x)
    expected = _dense_stage_energy(
        in_channels=3,
        out_channels=5,
        out_shape=tuple(out.shape),
        kernel_size=(3, 3),
        config=config,
    )
    assert len(report.energy_by_stage) == 1
    assert report.energy_total_pj == pytest.approx(expected)
    assert report.model_info.model_id == "spikesim_c2627bc_dense_v1"
    assert report.model_info.fidelity == "reference-code"
    assert report.config.xbar_size == 4


def test_spikesim_reference_code_golden_and_profiler_reuse():
    model = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False).eval()
    x = torch.ones(1, 1, 120, 160)
    profiler = op_counter.SpikeSimEnergyProfiler()

    with profiler, torch.no_grad():
        model(x)
    first = profiler.get_report()
    with profiler, torch.no_grad():
        model(x)
    second = profiler.get_report()

    assert first.counts["dense_pe_cycle_count"] == 19_200
    assert first.energy_total_pj == pytest.approx(15_906_934.02624)
    assert second.energy_total_pj == pytest.approx(first.energy_total_pj)


def test_spikesim_event_energy_dense_xbar_component_equivalence():
    config = op_counter.SpikeSimEnergyConfig(xbar_size=4)
    model = nn.Conv2d(5, 4, kernel_size=3, padding=0, bias=False).eval()
    x = torch.ones(2, 5, 8, 8)

    report = op_counter.estimate_spikesim_energy(model, x, config=config)

    out = model(x)
    stage = next(iter(report.energy_by_stage))
    pe_cycle_pj = report.energy_by_component["by_stage"][stage]["pe_cycle_pj"]
    p_i = math.ceil(5 / config.xbar_size)
    q_i = math.ceil(4 / config.xbar_size)
    num_sites = out.shape[0] * out.shape[2] * out.shape[3]
    expected = p_i * q_i * num_sites * config.pe_cycle_energy_for_kernel_pj((3, 3))
    assert pe_cycle_pj == pytest.approx(expected)


def test_spikesim_event_energy_sparse_counts_hand_checked():
    config = op_counter.SpikeSimEnergyConfig(xbar_size=2, activity_mode="event")
    model = nn.Conv2d(2, 2, kernel_size=2, bias=False).eval()
    x = torch.tensor(
        [
            [
                [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            ]
        ]
    )

    report = op_counter.estimate_spikesim_energy(model, x, config=config)
    stage = next(iter(report.event_stats_by_stage))
    stats = report.event_stats_by_stage[stage]

    assert stats["active_patch_tile_count"] == 2
    assert stats["active_row_count"] == 2
    assert stats["active_output_tile_site_count"] == 2
    assert stats["dense_patch_tile_count"] == 4
    assert stats["dense_row_count"] == 32
    assert stats["dense_output_tile_site_count"] == 4


def test_spikesim_event_energy_multi_step_matches_repeated_single_step():
    config = op_counter.SpikeSimEnergyConfig(xbar_size=4)
    model_m = layer.Conv2d(
        3, 4, kernel_size=3, padding=1, bias=False, step_mode="m"
    ).eval()
    model_s = layer.Conv2d(
        3, 4, kernel_size=3, padding=1, bias=False, step_mode="s"
    ).eval()
    with torch.no_grad():
        model_s.weight.copy_(model_m.weight)

    x_seq = (torch.rand(3, 2, 3, 8, 8) > 0.7).float()
    report_m = op_counter.estimate_spikesim_energy(model_m, x_seq, config=config)

    total_s = 0.0
    for t in range(x_seq.shape[0]):
        total_s += op_counter.estimate_spikesim_energy(
            model_s, x_seq[t], config=config
        ).energy_total_pj

    assert report_m.energy_total_pj == pytest.approx(total_s)


def test_spikesim_event_energy_mixed_dense_and_event_driven_stages():
    config = op_counter.SpikeSimEnergyConfig(xbar_size=4, activity_mode="event")

    class MixedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 4, kernel_size=3, padding=1, bias=False)
            self.conv2 = nn.Conv2d(4, 4, kernel_size=3, padding=1, bias=False)

        def forward(self, x):
            x = self.conv1(x)
            x = (x > 0).float()
            x = self.conv2(x)
            return x

    model = MixedModel().eval()
    x = torch.rand(2, 3, 8, 8)
    report = op_counter.estimate_spikesim_energy(model, x, config=config)

    conv1_stats = report.stage_metadata["MixedModel.conv1"]
    conv2_stats = report.stage_metadata["MixedModel.conv2"]
    assert conv1_stats["dense_fallback_calls"] == 1
    assert conv1_stats["event_driven_calls"] == 0
    assert conv2_stats["dense_fallback_calls"] == 0
    assert conv2_stats["event_driven_calls"] == 1


def test_spikesim_event_energy_repeated_same_scope_accumulates():
    config = op_counter.SpikeSimEnergyConfig(xbar_size=4)

    class ReuseConvModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1, bias=False)

        def forward(self, x):
            y1 = self.conv(x)
            y2 = self.conv(x)
            return y1 + y2

    model = ReuseConvModel().eval()
    x = (torch.rand(2, 3, 8, 8) > 0.5).float()
    report = op_counter.estimate_spikesim_energy(model, x, config=config)

    assert list(report.stage_metadata.keys()) == ["ReuseConvModel.conv"]
    assert report.stage_metadata["ReuseConvModel.conv"]["total_calls"] == 2
    assert not any("merge-like op aten.add.Tensor" in msg for msg in report.warnings)


def test_spikesim_named_counts_match_stage_totals():
    config = op_counter.SpikeSimEnergyConfig(xbar_size=4)
    model = nn.Conv2d(3, 4, kernel_size=3, padding=1, bias=False).eval()
    x = (torch.rand(1, 3, 8, 8) > 0.5).float()

    with torch.no_grad():
        with op_counter.SpikeSimEnergyProfiler(config=config) as profiler:
            _ = model(x)

    records = profiler.counter.get_counts()
    expected_dense_pe_cycles = math.ceil(3 / 4) * math.ceil(4 / 4) * 8 * 8
    counts = records["Global"][torch.ops.aten.convolution.default]
    assert counts["dense_pe_cycle_count"] == expected_dense_pe_cycles
    assert counts == profiler.counter.get_total()
    assert counts["total_calls"] == counts["dense_fallback_calls"] == 1
    report = profiler.get_report()
    assert counts["active_row_count"] == sum(
        report.event_stats_by_stage["Conv2d"]["active_row_count_by_tile"]
    )
    report.stage_metadata["Conv2d"]["input_tile_channels"].clear()
    assert profiler.counter.get_stage_metadata()["Conv2d"]["input_tile_channels"] == [3]


def test_spikesim_counts_cycles_when_the_tile_count_changes():
    config = op_counter.SpikeSimEnergyConfig(xbar_size=4, activity_mode="event")
    counter = op_counter.SpikeSimCounter(config=config, strict=True)
    conv = nn.Conv2d(5, 4, 1).eval()
    x = torch.ones(1, 5, 1, 1)
    with torch.no_grad(), op_counter.DispatchCounterMode([counter]):
        conv(x)
        config.xbar_size = 2
        conv(x)
    assert counter.get_total()["dense_pe_cycle_count"] == 2 * 1 + 3 * 2
    assert counter.get_stage_stats()["Conv2d"]["active_row_count_by_tile"] is None


def test_spikesim_event_energy_config_validation():
    with pytest.raises(ValueError):
        op_counter.SpikeSimEnergyConfig(xbar_size=0).validate()
    with pytest.raises(ValueError):
        op_counter.SpikeSimEnergyConfig(device="foo").validate()
    with pytest.raises(ValueError, match="finite and nonnegative"):
        op_counter.SpikeSimEnergyConfig(neuron_pj=-1.0).validate()
    with pytest.raises(ValueError):
        op_counter.SpikeSimEnergyConfig(activity_mode="foo").validate()


def test_spikesim_event_energy_config_properties_are_defensive():
    with pytest.raises(ValueError):
        _ = op_counter.SpikeSimEnergyConfig(device="foo").xbar_array_energy_pj
    with pytest.raises(ValueError):
        _ = op_counter.SpikeSimEnergyConfig(xbar_size=0).xbar_row_energy_pj(1)


def test_spikesim_event_energy_no_supported_stage_warning():
    model = nn.ReLU().eval()
    x = torch.randn(2, 3)
    report = op_counter.estimate_spikesim_energy(model, x, strict=False)
    assert any(
        "No supported Conv2d forward inference stages" in msg for msg in report.warnings
    )


def test_spikesim_event_energy_shape_mismatch_warns_without_crash():
    config = op_counter.SpikeSimEnergyConfig(xbar_size=4)

    class ShapeMismatchModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1, bias=False)

        def forward(self, x):
            y1 = self.conv(x)
            y2 = self.conv(x[:, :, :-1, :-1])
            return y1, y2

    model = ShapeMismatchModel().eval()
    x = (torch.rand(1, 3, 8, 8) > 0.5).float()
    report = op_counter.estimate_spikesim_energy(model, x, config=config, strict=False)

    assert any("inconsistent shapes" in msg for msg in report.warnings)


def test_spikesim_event_energy_formula_requires_both_tile_inputs():
    config = op_counter.SpikeSimEnergyConfig(xbar_size=4, activity_mode="event")
    stats = {
        "active_patch_tile_count": 1,
        "active_row_count": 1,
        "active_output_tile_site_count": 1,
        "active_row_count_by_tile": [1],
    }
    metadata = {
        "in_channels": 4,
        "out_channel_tiles": 1,
    }

    with pytest.raises(ValueError, match="both be present or both be absent"):
        compute_spikesim_event_energy_breakdown(stats, metadata, config)


def test_failed_spikesim_hook_installation_leaves_no_dispatch_mode(monkeypatch):
    profiler = op_counter.SpikeSimEnergyProfiler()

    def fail(hook):
        raise RuntimeError("hook installation failed")

    monkeypatch.setattr(
        "spikingjelly.activation_based.op_counter.spikesim.core.register_module_forward_pre_hook",
        fail,
    )
    with pytest.raises(RuntimeError, match="hook installation failed"):
        with profiler:
            pass
    with torch.no_grad():
        nn.Conv2d(1, 1, 1).eval()(torch.ones(1, 1, 2, 2))
    assert profiler.counter.get_stage_stats() == {}


def test_spikesim_event_energy_grouped_conv_warns_or_raises():
    config = op_counter.SpikeSimEnergyConfig(xbar_size=4)
    grouped = nn.Conv2d(4, 4, kernel_size=3, padding=1, groups=2, bias=False).eval()
    x = (torch.rand(1, 4, 8, 8) > 0.5).float()

    report = op_counter.estimate_spikesim_energy(
        grouped, x, config=config, strict=False
    )
    assert any("grouped/depthwise" in msg for msg in report.warnings)

    with pytest.raises(NotImplementedError):
        op_counter.estimate_spikesim_energy(grouped, x, config=config, strict=True)

    with torch.no_grad(), op_counter.SpikeSimEnergyProfiler(config=config):
        for _ in range(2):
            with pytest.raises(NotImplementedError):
                grouped(x)


def test_spikesim_event_energy_transposed_conv_and_linear_warn():
    config = op_counter.SpikeSimEnergyConfig(xbar_size=4)
    conv_t = nn.ConvTranspose2d(4, 4, kernel_size=3, padding=1, bias=False).eval()
    x = (torch.rand(1, 4, 8, 8) > 0.5).float()
    report_t = op_counter.estimate_spikesim_energy(
        conv_t, x, config=config, strict=False
    )
    assert any(
        "transposed convolutions are outside scope" in msg for msg in report_t.warnings
    )

    linear = nn.Linear(8, 4, bias=False).eval()
    y = torch.randn(2, 8)
    report_linear = op_counter.estimate_spikesim_energy(
        linear, y, config=config, strict=False
    )
    assert any(
        "No supported Conv2d forward inference stages" in msg
        for msg in report_linear.warnings
    )


def test_spikesim_event_energy_scalar_add_does_not_warn():
    config = op_counter.SpikeSimEnergyConfig(xbar_size=4)

    class ScalarAddModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1, bias=False)

        def forward(self, x):
            return self.conv(x) + 1.5

    model = ScalarAddModel().eval()
    x = (torch.rand(1, 3, 8, 8) > 0.5).float()
    report = op_counter.estimate_spikesim_energy(model, x, config=config, strict=False)

    assert not any("merge-like op" in msg for msg in report.warnings)


def test_spikesim_event_energy_tail_tile_rows_cost_more():
    config = op_counter.SpikeSimEnergyConfig(xbar_size=4, activity_mode="event")
    model = nn.Conv2d(5, 4, kernel_size=1, bias=False).eval()
    x_full_tile = torch.zeros(1, 5, 1, 1)
    x_full_tile[:, 0, 0, 0] = 1.0
    x_tail_tile = torch.zeros(1, 5, 1, 1)
    x_tail_tile[:, 4, 0, 0] = 1.0

    report_full = op_counter.estimate_spikesim_energy(model, x_full_tile, config=config)
    report_tail = op_counter.estimate_spikesim_energy(model, x_tail_tile, config=config)

    stage = next(iter(report_full.energy_by_stage))
    full_xbar = report_full.energy_by_component["by_stage"][stage]["xbar_pj"]
    tail_xbar = report_tail.energy_by_component["by_stage"][stage]["xbar_pj"]
    assert tail_xbar > full_xbar


def test_spikesim_event_energy_monotonic_with_input_sparsity():
    config = op_counter.SpikeSimEnergyConfig(xbar_size=4, activity_mode="event")
    model = nn.Conv2d(3, 4, kernel_size=3, padding=1, bias=False).eval()
    dense_x = (torch.rand(2, 3, 8, 8) > 0.2).float()
    sparse_x = (torch.rand(2, 3, 8, 8) > 0.8).float()

    dense_report = op_counter.estimate_spikesim_energy(model, dense_x, config=config)
    sparse_report = op_counter.estimate_spikesim_energy(model, sparse_x, config=config)

    assert dense_report.energy_total_pj >= sparse_report.energy_total_pj


def test_spikesim_default_dense_mode_ignores_input_sparsity():
    config = op_counter.SpikeSimEnergyConfig(xbar_size=4)
    model = nn.Conv2d(3, 4, kernel_size=3, padding=1, bias=False).eval()
    dense_x = torch.ones(2, 3, 8, 8)
    sparse_x = torch.zeros(2, 3, 8, 8)
    sparse_x[:, :, ::2, ::2] = 1.0

    dense_report = op_counter.estimate_spikesim_energy(model, dense_x, config=config)
    sparse_report = op_counter.estimate_spikesim_energy(model, sparse_x, config=config)

    assert dense_report.energy_total_pj == pytest.approx(sparse_report.energy_total_pj)
    assert (
        dense_report.counts["dense_pe_cycle_count"]
        == sparse_report.counts["dense_pe_cycle_count"]
    )


def test_spikesim_training_scope_warns_or_raises():
    config = op_counter.SpikeSimEnergyConfig(xbar_size=4)
    model = nn.Conv2d(3, 4, kernel_size=3, padding=1, bias=False).train()
    x = torch.randn(1, 3, 8, 8)

    report = op_counter.estimate_spikesim_energy(model, x, config=config, strict=False)
    assert any(
        "No supported Conv2d forward inference stages" in msg for msg in report.warnings
    )

    with pytest.raises(ValueError):
        op_counter.estimate_spikesim_energy(model, x, config=config, strict=True)


def test_spikesim_allows_if_and_lif_neurons():
    config = op_counter.SpikeSimEnergyConfig(xbar_size=4)
    model = nn.Sequential(
        nn.Conv2d(3, 4, kernel_size=3, padding=1, bias=False),
        neuron.IFNode(),
        nn.Conv2d(4, 4, kernel_size=3, padding=1, bias=False),
        neuron.LIFNode(),
    ).eval()
    x = torch.randn(1, 3, 8, 8)

    report = op_counter.estimate_spikesim_energy(model, x, config=config)

    assert report.energy_total_pj > 0.0
    assert not any("Unsupported neuron modules" in msg for msg in report.warnings)


@pytest.mark.parametrize("explicit", [False, True])
def test_spikesim_unsupported_neuron_warns_or_raises(explicit):
    class Model(nn.Sequential):
        def forward(self, x):
            x = self[0](x)
            if explicit:
                (spikes,), _ = self[1].functional_forward((x,), (0.0,))
                return spikes
            return self[1](x)

    config = op_counter.SpikeSimEnergyConfig(xbar_size=4)
    model = Model(
        nn.Conv2d(3, 4, kernel_size=3, padding=1, bias=False),
        neuron.ParametricLIFNode(),
    ).eval()
    x = torch.randn(1, 3, 8, 8)

    report = op_counter.estimate_spikesim_energy(model, x, config=config, strict=False)
    assert any("Unsupported neuron modules" in msg for msg in report.warnings)

    with pytest.raises(ValueError, match="Unsupported neuron modules"):
        op_counter.estimate_spikesim_energy(model, x, config=config, strict=True)

    profiler = op_counter.SpikeSimEnergyProfiler(config=config)
    with pytest.raises(ValueError, match="Unsupported neuron modules"):
        with torch.no_grad(), profiler:
            model(x)

    conv = model[0]
    conv.unused = neuron.ParametricLIFNode().eval()
    with torch.no_grad(), profiler:
        conv(x)
    assert profiler.get_report().warnings == []
    assert op_counter.estimate_spikesim_energy(conv, x, config=config).warnings == []


def test_spikesim_ignores_neurons_on_other_threads():
    x = torch.ones(1, 1, 2, 2)
    conv = nn.Conv2d(1, 1, 1).eval()
    profiler = op_counter.SpikeSimEnergyProfiler()
    with ThreadPoolExecutor(max_workers=1) as pool, torch.no_grad(), profiler:
        pool.submit(neuron.ParametricLIFNode(), x).result()
        conv(x)
    assert profiler.get_report().warnings == []


def test_spikesim_unsupported_neuron_check_can_be_disabled():
    config = op_counter.SpikeSimEnergyConfig(xbar_size=4, require_if_lif_neurons=False)
    model = nn.Sequential(
        nn.Conv2d(3, 4, kernel_size=3, padding=1, bias=False),
        neuron.ParametricLIFNode(),
    ).eval()
    x = torch.randn(1, 3, 8, 8)

    report = op_counter.estimate_spikesim_energy(model, x, config=config)

    assert report.energy_total_pj > 0.0
    assert not any("Unsupported neuron modules" in msg for msg in report.warnings)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_spikesim_event_matches_cpu_counts():
    config = op_counter.SpikeSimEnergyConfig(xbar_size=4, activity_mode="event")
    cpu_model = nn.Conv2d(3, 5, kernel_size=3, padding=1, bias=False).eval()
    cuda_model = nn.Conv2d(3, 5, kernel_size=3, padding=1, bias=False).cuda().eval()
    cuda_model.load_state_dict(cpu_model.state_dict())
    x = (torch.rand(2, 3, 8, 8) > 0.7).float()

    cpu_report = op_counter.estimate_spikesim_energy(cpu_model, x, config=config)
    cuda_report = op_counter.estimate_spikesim_energy(
        cuda_model, x.cuda(), config=config
    )

    assert cuda_report.counts == cpu_report.counts
    assert cuda_report.event_stats_by_stage == cpu_report.event_stats_by_stage
    assert cuda_report.energy_total_pj == pytest.approx(cpu_report.energy_total_pj)


@pytest.mark.parametrize("activity", ["event", "dense"])
def test_spikesim_functional_conv_and_inference_dispatch_match_module(activity):
    m = nn.Conv2d(2, 4, 3, padding=1).eval()

    class Direct(nn.Module):
        def forward(self, x):
            return torch.nn.functional.conv2d(x, m.weight, m.bias, padding=1)

    x = torch.zeros(2, 2, 5, 5)
    x[:, 0, 1, 1] = 1.0
    config = op_counter.SpikeSimEnergyConfig(activity_mode=activity)
    expected = op_counter.estimate_spikesim_energy(m, x, config=config)
    for context in (torch.no_grad(), torch.inference_mode()):
        with context:
            actual = op_counter.estimate_spikesim_energy(
                Direct().eval(), x, config=config
            )
        assert actual.energy_total_pj == pytest.approx(expected.energy_total_pj)
        assert actual.stage_metadata["Direct"]["total_calls"] == 1
        assert (
            actual.event_stats_by_stage["Direct"]
            == expected.event_stats_by_stage["Conv2d"]
        )


@pytest.mark.parametrize("activity", ["dense", "event"])
def test_spikesim_prices_different_functional_geometries_in_one_scope(activity):
    first = nn.Conv2d(2, 3, 1).eval()
    second = nn.Conv2d(3, 4, 3, padding="same").eval()

    class Direct(nn.Module):
        def forward(self, x):
            y = torch.nn.functional.conv2d(x, first.weight, first.bias)
            return torch.nn.functional.conv2d(
                y, second.weight, second.bias, stride=[1], padding="same", dilation=[1]
            )

    x = torch.ones(2, 2, 4, 4)
    config = op_counter.SpikeSimEnergyConfig(activity_mode=activity)
    reference = op_counter.estimate_spikesim_energy(
        nn.Sequential(first, second).eval(), x, config=config
    )
    result = op_counter.estimate_spikesim_energy(Direct().eval(), x, config=config)
    assert result.counts == reference.counts
    assert result.energy_total_pj == pytest.approx(reference.energy_total_pj)


def test_spikesim_separates_same_kernel_with_different_geometry():
    weight = torch.randn(2, 2, 3, 3)

    class Direct(nn.Module):
        def forward(self, x):
            conv = torch.nn.functional.conv2d
            return (
                conv(x, weight, padding=1),
                conv(x, weight, padding=1, stride=2),
                conv(x, weight, padding=1, stride=2),
                conv(x, weight, padding=2, dilation=2),
                conv(x[:, :, :6, :6], weight, padding=1),
            )

    report = op_counter.estimate_spikesim_energy(
        Direct().eval(), torch.ones(1, 2, 8, 8)
    )
    stages = report.stage_metadata.values()
    assert sorted(m["total_calls"] for m in stages) == [1, 1, 1, 2]
    assert report.counts["dense_pe_cycle_count"] == 8**2 + 2 * 4**2 + 8**2 + 6**2
    assert not report.warnings


@pytest.mark.parametrize(
    "make_node",
    [
        lambda: neuron.LIAFNode(torch.relu, False),
        lambda: neuron.ILIFNode(),
        lambda: neuron.LIFNode(surrogate_function=surrogate.Sigmoid(spiking=False)),
    ],
)
def test_spikesim_rejects_non_binary_lif_variants(make_node):
    model = nn.Sequential(nn.Conv2d(2, 4, 3, padding=1), make_node()).eval()
    x = torch.ones(1, 2, 4, 4)
    with pytest.raises(ValueError):
        op_counter.estimate_spikesim_energy(model, x, strict=True)
    assert op_counter.estimate_spikesim_energy(model, x, strict=False).warnings


def test_spikesim_profiler_rejects_reentry():
    profiler = op_counter.SpikeSimEnergyProfiler()
    with profiler:
        with pytest.raises(RuntimeError, match="already active"):
            with profiler:
                pass

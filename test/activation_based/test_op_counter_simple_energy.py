import copy
import math
import warnings

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from spikingjelly.activation_based import (
    encoding,
    functional,
    layer,
    neuron,
    op_counter,
)
from spikingjelly.activation_based.model.sew_resnet import BasicBlock as SEWBlock
from spikingjelly.activation_based.model.sew_resnet import SEWResNet
from spikingjelly.activation_based.model.spikformer import Spikformer
from spikingjelly.activation_based.model.spiking_vggws_ottt import OTTTSpikingVGG


def test_function_counter_mode_accepts_function_rules():
    class AddCounter(op_counter.BaseCounter):
        def __init__(self):
            super().__init__()
            self.rules = {torch.add: lambda args, kwargs, out: 1}

    counter = AddCounter()
    with op_counter.FunctionCounterMode([counter]):
        torch.add(torch.ones(2), torch.ones(2))

    assert counter.get_total() == 1


def test_simple_energy_uses_mac_and_ac_as_authoritative_total():
    class AddModel(nn.Module):
        def forward(self, x, y):
            return x + y

    model = AddModel()
    x = torch.ones(2, 3)
    y = torch.ones(2, 3)

    report = op_counter.estimate_simple_energy(model, (x, y))

    assert report.counts["mac"] == 0
    assert report.counts["ac"] == 12
    assert report.counts["memory_access_bytes"] == 0
    assert report.energy_mac_pj == pytest.approx(0.0)
    assert report.energy_ac_pj == pytest.approx(12 * 0.9)
    assert report.energy_compute_pj == pytest.approx(12 * 0.9)
    assert report.energy_memory_pj == pytest.approx(0.0)
    assert report.energy_total_pj == pytest.approx(
        report.energy_mac_pj + report.energy_ac_pj + report.energy_memory_pj
    )
    assert report.model_info.model_id == "simple_horowitz_step_composite_v1"
    assert report.model_info.fidelity == "spikingjelly-defined"
    assert report.config.cost_config.e_mac_pj == 4.6


def test_simple_energy_spike_linear_counts_synop_as_auxiliary_only():
    model = nn.Linear(4, 3, bias=False)
    x = torch.tensor([[1.0, 0.0, 1.0, 0.0]])

    report = op_counter.estimate_simple_energy(model, x)

    assert report.counts["synop"] == 6
    assert report.counts["ac"] == 6
    assert report.counts["mac"] == 0
    assert report.counts["weight_read_bytes"] == 24
    assert report.counts["memory_access_bytes"] == 24
    assert report.energy_total_pj == pytest.approx(6 * 0.9 + 24 * 24.96)


@pytest.mark.parametrize(
    "values, synops, reads", [([1.0, 0.0], 0, 1), ([0.5, 0.2], 1, 2)]
)
def test_binary_weights_separate_synops_from_weight_reads(values, synops, reads):
    model = nn.Conv2d(2, 1, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([0.0, 1.0]).view_as(model.weight))

    report = op_counter.estimate_simple_energy(
        model,
        torch.tensor(values).reshape(1, 2, 1, 1),
        config=op_counter.SimpleEnergyConfig(strict=True),
    )
    assert report.counts["ac"] == report.counts["synop"] == synops
    assert report.counts["mac"] == 0
    assert report.counts["weight_read_bytes"] == reads * model.weight.element_size()


@pytest.mark.parametrize(
    "dtype, width", [(torch.int8, 128), (torch.bfloat16, 257), (torch.float16, 2049)]
)
def test_binary_linear_counts_hits_before_rounding_or_overflow(dtype, width):
    model = nn.Linear(width, 1, bias=False)
    x = torch.ones(1, width, dtype=dtype)
    model.weight = nn.Parameter(torch.ones_like(x), requires_grad=False)
    report = op_counter.estimate_simple_energy(
        model, x, config=op_counter.SimpleEnergyConfig(strict=True)
    )
    assert report.counts["synop"] == report.counts["ac"] == width
    assert report.counts["weight_read_bytes"] == x.nbytes


@pytest.mark.parametrize("op", [torch.add, torch.Tensor.add_, torch.Tensor.sub_])
def test_binary_residual_counts_input_events_before_broadcast_and_mutation(op):
    class Residual(nn.Module):
        def forward(self, x, skip):
            return op(x, skip)

    x = torch.zeros(8, 3)
    skip = torch.tensor([1.0, 0.0, 1.0])
    counter = op_counter.ACCounter()
    with op_counter.DispatchCounterMode([counter]):
        op(x.clone(), skip)
    report = op_counter.estimate_simple_energy(
        Residual(), (x, skip), config=op_counter.SimpleEnergyConfig(strict=True)
    )
    assert counter.get_total() == report.counts["ac"] == 8 * 2


def test_simple_energy_dense_linear_counts_mac():
    model = nn.Linear(4, 3, bias=False)
    x = torch.full((2, 4), 0.5)

    report = op_counter.estimate_simple_energy(model, x)

    assert report.counts["mac"] == 24
    assert report.counts["ac"] == 0
    assert report.counts["weight_read_bytes"] == 96
    assert report.counts["memory_access_bytes"] == 96
    assert report.energy_total_pj == pytest.approx(24 * 4.6 + 96 * 24.96)


def test_simple_energy_profiler_matches_convenience_function():
    model = nn.Linear(4, 2, bias=False)
    x = torch.tensor([[1.0, 0.0, 1.0, 0.0]])

    profiler = op_counter.SimpleEnergyProfiler()
    profiler.bind_model(model)
    with profiler:
        _ = model(x)

    report_ctx = profiler.get_report()
    report_fn = op_counter.estimate_simple_energy(model, x)

    assert report_ctx.energy_total_pj == pytest.approx(report_fn.energy_total_pj)
    assert report_ctx.counts == report_fn.counts


def test_simple_energy_custom_cost_config_is_applied():
    model = nn.Linear(4, 2, bias=False)
    x = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    cfg = op_counter.SimpleEnergyConfig(
        cost_config=op_counter.SimpleEnergyCostConfig(
            e_mac_pj=10.0,
            e_ac_pj=2.0,
            e_memory_pj_per_byte=0.0,
        )
    )

    report = op_counter.estimate_simple_energy(model, x, config=cfg)

    assert report.counts["ac"] == 4
    assert report.energy_total_pj == pytest.approx(8.0)


def test_simple_energy_custom_memory_cost_is_applied_to_runtime_bytes():
    model = nn.Linear(4, 2, bias=False)
    x = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    cfg = op_counter.SimpleEnergyConfig(
        cost_config=op_counter.SimpleEnergyCostConfig(
            e_mac_pj=0.0,
            e_ac_pj=0.0,
            e_memory_pj_per_byte=2.0,
        )
    )

    report = op_counter.estimate_simple_energy(model, x, config=cfg)

    assert report.counts["memory_access_bytes"] == 16
    assert report.energy_memory_pj == pytest.approx(32.0)
    assert report.energy_total_pj == pytest.approx(32.0)


def test_simple_energy_does_not_treat_bmm_operands_as_neuromorphic_memory():
    class BMMModel(nn.Module):
        def forward(self, x, y):
            return torch.bmm(x, y)

    x = torch.full((2, 3, 4), 0.5)
    y = torch.full((2, 4, 5), 0.5)
    cfg = op_counter.SimpleEnergyConfig(
        cost_config=op_counter.SimpleEnergyCostConfig(
            e_mac_pj=1.0,
            e_ac_pj=0.0,
            e_memory_pj_per_byte=1.0,
        )
    )

    report = op_counter.estimate_simple_energy(BMMModel(), (x, y), config=cfg)

    assert report.counts["mac"] == 120
    assert report.counts["ac"] == 0
    assert report.counts["memory_access_bytes"] == 0
    assert report.energy_total_pj == pytest.approx(120.0)
    assert any("operand roles" in w for w in report.warnings)


def test_simple_energy_cost_config_presets_match_horowitz_reference_table():
    fp32 = op_counter.SimpleEnergyCostConfig.fp32()
    fp16 = op_counter.SimpleEnergyCostConfig.fp16()
    int8 = op_counter.SimpleEnergyCostConfig.int8()

    assert fp32.e_mac_pj == pytest.approx(4.6)
    assert fp32.e_ac_pj == pytest.approx(0.9)
    assert fp32.e_memory_pj_per_byte == pytest.approx(24.96)
    assert fp16.e_mac_pj == pytest.approx(1.5)
    assert fp16.e_ac_pj == pytest.approx(0.4)
    assert int8.e_mac_pj == pytest.approx(0.23)
    assert int8.e_ac_pj == pytest.approx(0.03)
    assert int8.e_memory_pj_per_byte == pytest.approx(24.96)


def test_simple_energy_costs_must_be_finite_and_nonnegative():
    with pytest.raises(ValueError, match="finite and nonnegative"):
        op_counter.SimpleEnergyCostConfig(e_mac_pj=-1.0)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        op_counter.SimpleEnergyCostConfig(e_memory_pj_per_byte=float("nan"))


def test_simple_energy_default_cost_config_matches_fp32_preset():
    cfg = op_counter.SimpleEnergyConfig()
    fp32 = op_counter.SimpleEnergyCostConfig.fp32()

    assert cfg.cost_config.e_mac_pj == pytest.approx(fp32.e_mac_pj)
    assert cfg.cost_config.e_ac_pj == pytest.approx(fp32.e_ac_pj)
    assert cfg.cost_config.e_memory_pj_per_byte == pytest.approx(
        fp32.e_memory_pj_per_byte
    )


def test_simple_energy_fp16_preset_changes_only_comparison_regime():
    model = nn.Linear(4, 2, bias=False)
    x = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    cfg = op_counter.SimpleEnergyConfig(
        cost_config=op_counter.SimpleEnergyCostConfig.fp16()
    )

    report = op_counter.estimate_simple_energy(model, x, config=cfg)

    assert report.counts["ac"] == 4
    assert report.counts["mac"] == 0
    assert report.counts["memory_access_bytes"] == 16
    assert report.energy_total_pj == pytest.approx(4 * 0.4 + 16 * 24.96)


def test_unpriced_operations_can_have_zero_simple_energy():
    class Model(nn.Module):
        def forward(self, x):
            mask = (torch.relu(x * 0.5) / 2 >= 0).type_as(x)
            indices = F.dropout(mask).topk(2).indices
            return (x.gather(1, indices) // 2).argmax(dim=1)

    for context in (torch.no_grad, torch.inference_mode):
        with context():
            report = op_counter.estimate_simple_energy(
                Model(),
                torch.ones(2, 3),
                config=op_counter.SimpleEnergyConfig(strict=True),
            )
        assert report.energy_total_pj == 0
        assert not report.warnings


def test_poisson_sampling_has_no_compute_price():
    x = torch.tensor([[1.0, 0.0]])
    fc = nn.Linear(2, 3)
    config = op_counter.SimpleEnergyConfig(strict=True)
    encoded = op_counter.estimate_simple_energy(
        nn.Sequential(encoding.PoissonEncoder(), fc), x, config=config
    )
    assert encoded.counts == op_counter.estimate_simple_energy(fc, x).counts


def test_simple_energy_strict_allows_zero_work_when_supported_op_matches():
    model = nn.Linear(4, 3, bias=False)
    x = torch.empty(0, 4)
    cfg = op_counter.SimpleEnergyConfig(strict=True)

    report = op_counter.estimate_simple_energy(model, x, config=cfg)

    assert report.counts["mac"] == 0
    assert report.counts["ac"] == 0
    assert report.counts["synop"] == 0
    assert report.counts["memory_access_bytes"] == 0
    assert report.energy_memory_pj == pytest.approx(0.0)
    assert report.warnings == []


def test_simple_energy_supports_dict_inputs_for_keyword_only_models():
    class KeywordOnlyAdd(nn.Module):
        def forward(self, *, x, y):
            return x + y

    model = KeywordOnlyAdd()
    inputs = {
        "x": torch.ones(2, 3),
        "y": torch.ones(2, 3),
    }

    report = op_counter.estimate_simple_energy(model, inputs)

    assert report.counts["mac"] == 0
    assert report.counts["ac"] == 12


def test_simple_energy_supports_keyword_module_inputs():
    model = nn.Linear(4, 3, bias=False)
    x = torch.tensor([[1.0, 0.0, 1.0, 0.0]])

    report = op_counter.estimate_simple_energy(model, {"input": x})

    assert report.counts["weight_read_bytes"] == 6 * 4


@pytest.mark.parametrize("model", (nn.Linear(4, 3), nn.ReLU()))
def test_simple_energy_profiler_rejects_rebinding_while_active(model):
    profiler = op_counter.SimpleEnergyProfiler()
    profiler.bind_model(model)

    with profiler, pytest.raises(RuntimeError, match="while profiling"):
        profiler.bind_model(nn.Linear(4, 3))


@pytest.mark.parametrize("pair", [layer.OTTTProjLIF, layer.DPETProjLIF])
@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("conv", [False, True])
def test_online_pair_counts_projection_reads_once(pair, training, conv):
    projection = nn.Conv2d(2, 3, 1) if conv else nn.Linear(2, 3)
    model = pair(projection).train(training)
    x = torch.tensor([[1.0, 0.0]])
    if conv:
        x = x.view(1, 2, 1, 1)
    counts = op_counter.estimate_simple_energy(model, x).counts
    assert counts["weight_read_bytes"] == 3 * 4
    assert counts["bias_read_bytes"] == 3 * 4
    assert counts["neuron_state_read_bytes"] >= 3 * 4
    assert counts["ac"] == counts["synop"] == 3
    assert counts["mac"] == 0

    config = op_counter.SimpleEnergyConfig(extra_ignore_modules=[type(projection)])
    ignored = op_counter.estimate_simple_energy(model, x, config=config).counts
    assert ignored["weight_read_bytes"] == ignored["bias_read_bytes"] == 0
    assert ignored["neuron_state_read_bytes"] == counts["neuron_state_read_bytes"]
    assert ignored["synop"] == ignored["mac"] == ignored["ac"] == 0


def test_neuromorphic_memory_counter_counts_dense_and_spike_weight_reads():
    model = nn.Linear(4, 3, bias=True)
    counter = op_counter.NeuromorphicMemoryAccessCounter()

    with op_counter.ModuleCounterMode([counter], model=model):
        _ = model(torch.full((2, 4), 0.5))
    dense = counter.get_total()
    assert dense["weight_read_bytes"] == 24 * 4
    assert dense["bias_read_bytes"] == 6 * 4

    counter.reset()
    with op_counter.ModuleCounterMode([counter], model=model):
        _ = model(torch.tensor([[1.0, 0.0, 1.0, 0.0]]))
    spike = counter.get_total()
    assert spike["weight_read_bytes"] == 6 * 4
    assert spike["bias_read_bytes"] == 3 * 4


def test_neuromorphic_memory_counter_uses_actual_conv_spike_fanout():
    model = nn.Conv2d(1, 2, kernel_size=3, padding=1, bias=False)
    x = torch.zeros(1, 1, 3, 3)
    x[0, 0, 0, 0] = 1.0
    counter = op_counter.NeuromorphicMemoryAccessCounter()

    with op_counter.ModuleCounterMode([counter], model=model):
        _ = model(x)

    # A corner spike reaches 2 x 2 positions in each of two output channels.
    assert counter.get_total()["weight_read_bytes"] == 8 * 4


def test_neuromorphic_memory_counter_preserves_large_integer_fanout():
    size = 192
    model = nn.Conv2d(64, 16, kernel_size=3, padding=1, bias=False)
    x = torch.ones(1, 64, size, size)
    x[0, 0, size // 2, size // 2] = 0
    counter = op_counter.NeuromorphicMemoryAccessCounter()

    with op_counter.ModuleCounterMode([counter], model=model):
        model(x)

    expected_weight_uses = (64 * (3 * size - 2) ** 2 - 9) * 16
    assert counter.get_total()["weight_read_bytes"] == (
        expected_weight_uses * model.weight.element_size()
    )


@pytest.mark.parametrize(("padding", "weight_uses"), (("same", 4), ("valid", 1)))
def test_neuromorphic_memory_counter_supports_string_conv_padding(padding, weight_uses):
    model = nn.Conv2d(1, 1, kernel_size=3, padding=padding, bias=False)
    x = torch.zeros(1, 1, 3, 3)
    x[0, 0, 0, 0] = 1.0
    counter = op_counter.NeuromorphicMemoryAccessCounter()

    with op_counter.ModuleCounterMode([counter], model=model):
        _ = model(x)

    assert counter.get_total()["weight_read_bytes"] == weight_uses * 4


def test_neuromorphic_memory_probe_does_not_dispatch_extra_padding():
    model = nn.Conv2d(
        1, 1, kernel_size=3, padding=1, padding_mode="reflect", bias=False
    )
    memory_counter = op_counter.NeuromorphicMemoryAccessCounter()
    pad_counter = op_counter.BaseCounter()
    pad_counter.rules = {
        torch.ops.aten.reflection_pad2d.default: lambda args, kwargs, out: 1
    }

    with (
        op_counter.DispatchCounterMode([pad_counter]),
        op_counter.ModuleCounterMode([memory_counter], model=model),
    ):
        model(torch.ones(1, 1, 3, 3))

    assert pad_counter.get_total() == 1


def test_neuromorphic_memory_counter_empty_reads_do_not_create_scopes():
    counter = op_counter.NeuromorphicMemoryAccessCounter()

    assert counter.get_total() == dict.fromkeys(counter.metric_names, 0)
    assert counter.get_counts() == {}


def test_simple_energy_ignores_module_subtrees():
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 3, bias=False)

        def forward(self, x):
            return self.linear(x)

    report = op_counter.estimate_simple_energy(
        Block(),
        torch.ones(1, 4),
        config=op_counter.SimpleEnergyConfig(extra_ignore_modules=[Block]),
    )

    assert report.counts["mac"] == 0
    assert report.counts["memory_access_bytes"] == 0


@pytest.mark.parametrize(
    "node",
    [
        neuron.IFNode,
        neuron.SimpleIFNode,
        lambda **kw: neuron.SimpleLIFNode(2.0, True, **kw),
    ],
)
def test_neuron_state_and_logical_voltage_traffic(node):
    for mode, shape in (("s", (2, 3)), ("m", (4, 2, 3))):
        model = node(step_mode=mode)
        x = torch.ones(shape)
        state = op_counter.NeuronStateCounter()
        memory = op_counter.NeuromorphicMemoryAccessCounter()
        with (
            op_counter.DispatchCounterMode([state]),
            op_counter.ModuleCounterMode([memory], model=model),
        ):
            model(x)

        assert state.get_total()["state_comps"] == x.numel()
        counts = memory.get_total()
        assert counts["neuron_state_read_bytes"] == x.nbytes
        assert counts["neuron_state_write_bytes"] == x.nbytes


def test_reset_discards_an_unfinished_neuron_update():
    node = neuron.IFNode()
    counter = op_counter.NeuromorphicMemoryAccessCounter()
    with (
        node.register_forward_hook(lambda *_: counter.reset()),
        op_counter.ModuleCounterMode([counter], model=node),
    ):
        node(torch.ones(2))
    assert counter.get_counts() == {}


def test_neuromorphic_memory_counter_supports_multistep_conv_and_runtime_dtype():
    model = layer.Conv2d(1, 2, kernel_size=1, bias=False, step_mode="m").half()
    x = torch.tensor([[[[[1.0]]]], [[[[0.0]]]], [[[[1.0]]]]], dtype=torch.float16)
    counter = op_counter.NeuromorphicMemoryAccessCounter()

    with op_counter.ModuleCounterMode([counter], model=model):
        _ = model(x)

    assert counter.get_total()["weight_read_bytes"] == 4 * 2


def test_simple_energy_breaks_memory_energy_into_parameter_and_state_parts():
    model = nn.Sequential(nn.Linear(3, 3, bias=False), neuron.IFNode())
    x = torch.tensor([[1.0, 0.0, 1.0]])

    report = op_counter.estimate_simple_energy(model, x)

    assert report.counts["weight_read_bytes"] == 6 * 4
    assert report.counts["neuron_state_read_bytes"] == 3 * 4
    assert report.counts["neuron_state_write_bytes"] == 3 * 4
    assert report.breakdown_pj["parameter_memory_pj"] == pytest.approx(24 * 24.96)
    assert report.breakdown_pj["neuron_state_memory_pj"] == pytest.approx(24 * 24.96)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_simple_and_lemaire_match_cpu_counts():
    cpu_model = nn.Linear(8, 4, bias=True).eval()
    cuda_model = nn.Linear(8, 4, bias=True).cuda().eval()
    cuda_model.load_state_dict(cpu_model.state_dict())
    x = (torch.rand(3, 8) > 0.6).float()

    simple_cpu = op_counter.estimate_simple_energy(cpu_model, x)
    simple_cuda = op_counter.estimate_simple_energy(cuda_model, x.cuda())
    lemaire_cpu = op_counter.estimate_lemaire_energy(cpu_model, x)
    lemaire_cuda = op_counter.estimate_lemaire_energy(cuda_model, x.cuda())
    neuromc_cpu = op_counter.estimate_neuromc_runtime_energy(cpu_model, x)
    neuromc_cuda = op_counter.estimate_neuromc_runtime_energy(cuda_model, x.cuda())

    assert simple_cuda.counts == simple_cpu.counts
    assert simple_cuda.energy_total_pj == pytest.approx(simple_cpu.energy_total_pj)
    assert lemaire_cuda.counts == lemaire_cpu.counts
    assert lemaire_cuda.total_pj == pytest.approx(lemaire_cpu.total_pj)
    assert (
        neuromc_cuda.primitive_counts["totals"]
        == neuromc_cpu.primitive_counts["totals"]
    )
    assert neuromc_cuda.energy_total_pj == pytest.approx(neuromc_cpu.energy_total_pj)


@pytest.mark.parametrize(
    "x, bias, weight_bytes, bias_bytes",
    [
        (torch.tensor([[1.0, 0.0]]), True, 12, 12),
        (torch.full((2,), 0.5), False, 24, 0),
        (torch.zeros(2, 1, 2), False, 0, 0),
        (torch.full((2, 1, 2), 0.5), True, 48, 24),
    ],
)
def test_functional_linear_has_same_energy(x, bias, weight_bytes, bias_bytes):
    class Functional(nn.Module):
        def __init__(self, linear):
            super().__init__()
            self.weight, self.bias = linear.weight, linear.bias

        def forward(self, x):
            return F.linear(input=x, weight=self.weight, bias=self.bias)

    linear = nn.Linear(2, 3, bias=bias)
    model = Functional(linear)
    config = op_counter.SimpleEnergyConfig(strict=True)
    expected = op_counter.estimate_simple_energy(linear, x, config=config)
    actual = op_counter.estimate_simple_energy(model, x, config=config)
    assert torch.equal(linear(x), model(x))
    assert actual.counts == expected.counts
    assert actual.counts["weight_read_bytes"] == weight_bytes
    assert actual.counts["bias_read_bytes"] == bias_bytes
    assert actual.energy_total_pj == expected.energy_total_pj
    assert actual.warnings == []


@pytest.mark.parametrize(
    "ndim, dense, bias",
    [(1, False, False), (2, False, True), (2, True, False), (3, True, True)],
)
def test_functional_conv_has_same_energy(ndim, dense, bias):
    conv_fn = (F.conv1d, F.conv2d, F.conv3d)[ndim - 1]

    class Functional(nn.Module):
        def __init__(self, conv):
            super().__init__()
            self.weight, self.bias = conv.weight, conv.bias

        def forward(self, x):
            return conv_fn(x, self.weight, self.bias, padding="same", groups=2)

    conv = (nn.Conv1d, nn.Conv2d, nn.Conv3d)[ndim - 1](
        2, 4, 3, padding="same", groups=2, bias=bias
    )
    x = torch.full((1, 2, *([3] * ndim)), 0.5 if dense else 0.0)
    if not dense:
        x[(0, 0, *([0] * ndim))] = 1
    model = Functional(conv)
    assert torch.equal(conv(x), model(x))
    config = op_counter.SimpleEnergyConfig(strict=True)
    expected = op_counter.estimate_simple_energy(conv, x, config=config)
    actual = op_counter.estimate_simple_energy(model, x, config=config)
    assert actual.counts == expected.counts
    assert actual.energy_total_pj == expected.energy_total_pj
    outputs = 4 * 3**ndim
    # A corner spike reaches two locations per axis and two channels in its group.
    uses = outputs * 3**ndim if dense else (2**ndim) * 2
    assert actual.counts["weight_read_bytes"] == uses * 4
    assert actual.counts["bias_read_bytes"] == (outputs * 4 if bias else 0)


def test_unpriced_tail_preserves_projection_counts():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(2, 3)

        def forward(self, x):
            return torch.cos(torch.exp(self.linear(x))) * 0.5

    model, x = Model(), torch.full((1, 2), 0.5)
    report = op_counter.estimate_simple_energy(model, x)
    assert report.counts["mac"] == 6
    assert report.counts["weight_read_bytes"] == 24
    assert not report.warnings


def test_inference_mode_linear_includes_compute_and_memory():
    with torch.inference_mode():
        report = op_counter.estimate_simple_energy(
            nn.Linear(2, 3),
            torch.ones(1, 2),
            config=op_counter.SimpleEnergyConfig(strict=True),
        )
    assert report.counts["ac"] == 6
    assert report.counts["memory_access_bytes"] == 36
    assert not report.warnings


def test_batchnorm_missing_parameter_memory_is_reported():
    report = op_counter.estimate_simple_energy(
        nn.BatchNorm1d(2).eval(), torch.ones(2, 2)
    )
    assert any("parameter" in w for w in report.warnings)


@pytest.mark.parametrize(
    "op", [torch.add, torch.mul, lambda x, p: x * p.detach().view(1, -1)]
)
def test_parameter_reads_are_checked_independently_of_compute(op):
    class Shift(nn.Module):
        def __init__(self):
            super().__init__()
            self.offset = nn.Parameter(torch.full((2,), 0.5), requires_grad=False)

        def forward(self, x):
            return op(x, self.offset)

    model, x = Shift(), torch.ones(2)
    report = op_counter.estimate_simple_energy(model, x)
    assert report.counts["ac"] == (2 if op is torch.add else 0)
    assert len(report.warnings) == 1
    assert "parameter memory" in report.warnings[0]
    with pytest.raises(RuntimeError, match="parameter memory"):
        op_counter.estimate_simple_energy(
            model, x, config=op_counter.SimpleEnergyConfig(strict=True)
        )


def test_empty_reduction_has_zero_energy():
    class Sum(nn.Module):
        def forward(self, x):
            return x.sum(1)

    report = op_counter.estimate_simple_energy(
        Sum(), torch.empty(3, 0), config=op_counter.SimpleEnergyConfig(strict=True)
    )
    assert report.energy_total_pj == 0
    assert report.warnings == []


def test_unbatched_conv_with_string_padding_preserves_reads_in_inference_mode():
    model = nn.Conv2d(1, 2, 3, padding="same")
    x = torch.zeros(1, 3, 3)
    x[0, 0, 0] = 1
    with torch.inference_mode():
        report = op_counter.estimate_simple_energy(model, x)
    assert report.counts["weight_read_bytes"] == 8 * 4
    assert report.counts["bias_read_bytes"] == 18 * 4
    assert not any("parameter" in w for w in report.warnings)


@pytest.mark.parametrize("weight, max_probes", [(0.5, 1), (1.0, 2)])
def test_simple_energy_shares_probes_and_excludes_them_from_flops(weight, max_probes):
    model = nn.Conv2d(1, 2, 3, padding=1)
    with torch.no_grad():
        model.weight.fill_(weight)
    x = torch.tensor([[[[1.0, 0.0], [0.0, 0.0]]]])
    flops = op_counter.FlopCounter()
    with op_counter.DispatchCounterMode([flops]):
        model(x)
    expected = flops.get_counts()
    flops.reset()
    with (
        torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU], acc_events=True
        ) as trace,
        op_counter.DispatchCounterMode([flops]),
    ):
        report = op_counter.estimate_simple_energy(model, x)
    calls = {event.key: event.count for event in trace.key_averages()}
    assert calls["aten::conv2d"] <= 1 + max_probes
    assert flops.get_counts() == expected
    assert report.counts["ac"] == report.counts["synop"] == 8
    assert report.counts["weight_read_bytes"] == 8 * model.weight.element_size()


@pytest.mark.parametrize(
    "model", [nn.Identity(), nn.Sequential(nn.Flatten(), nn.Unflatten(1, (2, 3)))]
)
def test_layout_only_execution_is_a_valid_zero_report(model):
    with torch.inference_mode():
        report = op_counter.estimate_simple_energy(
            model,
            torch.ones(1, 2, 3),
            config=op_counter.SimpleEnergyConfig(strict=True),
        )
    assert report.energy_total_pj == 0
    assert report.warnings == []


@pytest.mark.parametrize("ignored", [False, True])
def test_shared_module_and_functional_projection_count_per_execution(ignored):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(2, 3)

        def forward(self, x):
            a = self.linear(x)
            b = F.linear(x, self.linear.weight, self.linear.bias)
            c = F.linear(x, self.linear.weight, self.linear.bias)
            return a + b + c

    model = Model()
    config = op_counter.SimpleEnergyConfig(
        strict=True, extra_ignore_modules=[Model] if ignored else None
    )
    report = op_counter.estimate_simple_energy(
        model, torch.tensor([[1.0, 0.0]]), config=config
    )
    assert report.counts["weight_read_bytes"] == (0 if ignored else 36)
    assert report.counts["bias_read_bytes"] == (0 if ignored else 36)
    assert report.warnings == []


@pytest.mark.parametrize(
    "op", [lambda x: x.softmax(-1), lambda x: torch.addcmul(x, x, x)]
)
def test_audit_aggregation_reset_and_exception_cleanup(op):
    class Model(nn.Module):
        def forward(self, x):
            return op(x) + op(x)

    model = Model()
    profiler = op_counter.SimpleEnergyProfiler()
    profiler.bind_model(model)
    with profiler:
        model(torch.ones(2))
    report = profiler.get_report()
    assert len(report.warnings) == 1
    assert "compute" in report.warnings[0]
    assert "calls=2" in report.warnings[0]
    with pytest.raises(RuntimeError, match="compute"):
        op_counter.estimate_simple_energy(
            model, torch.ones(2), config=op_counter.SimpleEnergyConfig(strict=True)
        )
    assert profiler.get_report().warnings == report.warnings
    with pytest.raises(ValueError), profiler:
        raise ValueError("stop")
    assert any("interrupted" in w for w in profiler.get_report().warnings)
    identity = nn.Identity()
    profiler.bind_model(identity)
    with profiler:
        identity(torch.ones(2))
    assert profiler.get_report().warnings == []


def test_state_and_output_match_unprofiled_execution():
    model = nn.Sequential(nn.Linear(2, 3), neuron.LIFNode())
    plain = copy.deepcopy(model)
    x = torch.tensor([[1.0, 0.0]])
    profiler = op_counter.SimpleEnergyProfiler()
    profiler.bind_model(model)
    with profiler, torch.no_grad():
        actual = model(x)
    with torch.no_grad():
        expected = plain(x)
    assert torch.equal(actual, expected)
    assert torch.equal(model[1].v, plain[1].v)
    assert torch.equal(model[0].weight, plain[0].weight)


def test_nondefault_matrix_scaling_is_not_declared_complete():
    class Model(nn.Module):
        def forward(self, x, y, bias):
            return torch.addmm(bias, x, y, alpha=2.0)

    report = op_counter.estimate_simple_energy(
        Model(), (torch.ones(2, 2), torch.ones(2, 2), torch.ones(2))
    )
    assert any("alpha/beta" in w for w in report.warnings)


def test_functional_views_dtype_and_noncontiguous_inputs():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(2, 3, dtype=torch.float64))

        def forward(self, x):
            return F.linear(x, self.weight.T)

    model = Model()
    linear = nn.Linear(2, 3, bias=False).double()
    with torch.no_grad():
        linear.weight.copy_(model.weight.T)
    x = torch.full((2, 3, 2), 0.5, dtype=torch.float64).transpose(0, 1)
    assert not x.is_contiguous()
    actual = op_counter.estimate_simple_energy(model, x)
    expected = op_counter.estimate_simple_energy(linear, x)
    assert actual.counts == expected.counts
    assert actual.warnings == []
    assert actual.counts["weight_read_bytes"] == 6 * 3 * 2 * 8


def test_functional_reference_does_not_inherit_unexecuted_child_ignore():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(2, 3, bias=False)

        def forward(self, x):
            return F.linear(x, self.linear.weight)

    report = op_counter.estimate_simple_energy(
        Model(),
        torch.tensor([[1.0, 0.0]]),
        config=op_counter.SimpleEnergyConfig(
            strict=True, extra_ignore_modules=[nn.Linear]
        ),
    )
    assert report.counts["weight_read_bytes"] == 12
    assert report.warnings == []


def test_embedding_reports_only_missing_parameter_reads():
    report = op_counter.estimate_simple_energy(nn.Embedding(4, 2), torch.tensor([1, 2]))
    assert len(report.warnings) == 1
    assert "parameter memory" in report.warnings[0]


def test_empty_context_is_not_a_zero_work_execution():
    profiler = op_counter.SimpleEnergyProfiler(
        config=op_counter.SimpleEnergyConfig(strict=True)
    )
    profiler.bind_model(nn.Identity())
    with profiler:
        pass
    with pytest.raises(RuntimeError, match="did not observe any execution"):
        profiler.get_report()

    x = torch.ones(2)
    with profiler:
        x.view(1, 2)
    assert profiler.get_total() == 0


@pytest.mark.parametrize("nested", [False, True])
def test_aten_counts_actual_projections_inside_linear_subclasses(nested):
    class Model(nn.Linear):
        def __init__(self):
            super().__init__(2, 3, bias=False)
            self.child = nn.Linear(2, 3, bias=False)

        def forward(self, x):
            if nested:
                return self.child(x)
            return F.linear(x, self.weight) + F.linear(x, self.weight)

    report = op_counter.estimate_simple_energy(
        Model(),
        torch.tensor([[1.0, 0.0]]),
        config=op_counter.SimpleEnergyConfig(strict=True),
    )
    assert report.counts["weight_read_bytes"] == (12 if nested else 24)
    assert report.warnings == []


def test_projection_in_output_hook_uses_actual_weight_bias_and_shape():
    model = nn.Linear(2, 3)
    extra_weight = torch.full((4, 3), 0.5)
    model.register_forward_hook(lambda module, args, out: F.linear(out, extra_weight))
    report = op_counter.estimate_simple_energy(
        model,
        torch.full((1, 2), 0.5),
        config=op_counter.SimpleEnergyConfig(strict=True),
    )
    assert report.counts["weight_read_bytes"] == (6 + 12) * 4
    assert report.counts["bias_read_bytes"] == 3 * 4


@pytest.mark.parametrize(
    "x, reads",
    [
        (torch.tensor([1.0, 0.0]), 1),
        (torch.full((2,), 0.5), 2),
        (torch.tensor([[0.0, 1.0], [1.0, 0.0]]), 2),
        (torch.full((3, 2), 0.5), 6),
    ],
)
def test_vector_weight_reads_without_crashing(x, reads):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.full((2,), 0.5))

        def forward(self, x):
            return F.linear(x, self.weight)

    report = op_counter.estimate_simple_energy(Model(), x)
    assert report.counts["weight_read_bytes"] == reads * 4
    assert report.counts["mac"] + report.counts["ac"] == reads
    assert not report.warnings


def test_caught_forward_failure_invalidates_profile():
    model = nn.Linear(2, 3)
    profiler = op_counter.SimpleEnergyProfiler(
        config=op_counter.SimpleEnergyConfig(strict=True)
    )
    profiler.bind_model(model)
    x = torch.ones(1, 4)
    with profiler, pytest.raises(RuntimeError):
        model(x)
    with pytest.raises(RuntimeError, match="interrupted"):
        profiler.get_report()


def test_multistep_state_counts_match_scoped_memory_after_repeated_calls():
    model = nn.Sequential(nn.Linear(2, 3, bias=False), neuron.IFNode(step_mode="m"))
    profiler = op_counter.SimpleEnergyProfiler()
    profiler.bind_model(model)
    x = torch.tensor([[[1.0, 0.0]], [[0.0, 0.0]]])
    with profiler, torch.no_grad():
        model(x)
        assert profiler.get_counts()["neuron_state_read_bytes"] == 2 * 3 * 4
        model(x)
        snapshot = profiler.get_counts()
    first = profiler.get_report()
    assert first.counts == snapshot
    scoped = profiler.counter.get_counts()
    totals = profiler.counter.get_total()
    state_bytes = 2 * 2 * 3 * x.element_size()
    assert first.counts == {**totals, "memory_access_bytes": 24 + 2 * state_bytes}
    assert sum(op["weight_read_bytes"] for op in scoped["Sequential.0"].values()) == 24
    for key in ("neuron_state_read_bytes", "neuron_state_write_bytes"):
        layer_total = sum(op[key] for op in scoped["Sequential.1"].values())
        assert layer_total == totals[key] == state_bytes
    assert profiler.get_report().counts == first.counts


def test_ignored_neuron_has_no_state_cost_or_missing_state_warning():
    config = op_counter.SimpleEnergyConfig(
        strict=True, extra_ignore_modules=[neuron.IFNode]
    )
    report = op_counter.estimate_simple_energy(
        neuron.IFNode(), torch.ones(2), config=config
    )
    assert report.energy_total_pj == 0
    assert report.warnings == []


def test_interrupted_ignored_scope_does_not_hide_next_run():
    model = nn.Linear(2, 3)
    profiler = op_counter.SimpleEnergyProfiler(
        config=op_counter.SimpleEnergyConfig(extra_ignore_modules=[nn.Linear])
    )
    profiler.bind_model(model)
    with pytest.raises(RuntimeError), profiler:
        model(torch.ones(1, 4))
    embedding = nn.Embedding(4, 2)
    profiler.bind_model(embedding)
    with profiler:
        embedding(torch.tensor([1, 2]))
    assert "aten.embedding" in profiler.get_report().warnings[0]


def test_noncontiguous_linear_counts_separate_bias_once():
    model = nn.Linear(2, 3)
    x = torch.full((2, 4, 2), 0.5).transpose(0, 1)
    report = op_counter.estimate_simple_energy(
        model, x, config=op_counter.SimpleEnergyConfig(strict=True)
    )
    assert report.counts["weight_read_bytes"] == 8 * 2 * 3 * 4
    assert report.counts["bias_read_bytes"] == 8 * 3 * 4


def test_strict_rejects_unmodeled_scaling_even_when_add_is_counted():
    class ScaledAdd(nn.Module):
        def forward(self, x):
            return torch.add(x, x, alpha=2)

    with pytest.raises(RuntimeError, match="alpha"):
        op_counter.estimate_simple_energy(
            ScaledAdd(),
            torch.full((2,), 0.5),
            config=op_counter.SimpleEnergyConfig(strict=True),
        )


def test_standalone_memory_counts_only_executed_projections_in_bound_model():
    class Twice(nn.Linear):
        def forward(self, x):
            return F.linear(x, self.weight) + F.linear(x, self.weight)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = Twice(2, 3)
            self.node = neuron.IFNode()

        def forward(self, x):
            return self.node(
                self.proj(x) + F.linear(x, self.proj.weight, self.proj.bias)
            )

    model = Model()
    outside = nn.Linear(2, 3)
    x = torch.tensor([[1.0, 0.0]])
    counter = op_counter.NeuromorphicMemoryAccessCounter()
    with op_counter.ModuleCounterMode([counter], model=model, strict=True):
        outside(x)
        model(x)
    totals = counter.get_total()
    assert totals["weight_read_bytes"] == 36
    assert totals["bias_read_bytes"] == 12
    assert counter.get_total("Model.proj")["weight_read_bytes"] == 24
    assert counter.get_total("Model.node")["neuron_state_write_bytes"] == 12
    assert sum(totals.values()) == 72


def test_memory_scope_includes_user_output_hooks_and_cleans_up():
    m = nn.Linear(2, 3, bias=False)
    x = torch.full((1, 2), 0.5)
    other = torch.full((4, 3), 0.5)
    handle = m.register_forward_hook(lambda module, args, out: F.linear(out, other))
    try:
        memory = op_counter.NeuromorphicMemoryAccessCounter()
        with op_counter.ModuleCounterMode([memory], model=m):
            m(x)
        assert memory.get_total("Linear")["weight_read_bytes"] == (6 + 12) * 4
        ignored = op_counter.estimate_simple_energy(
            m,
            x,
            config=op_counter.SimpleEnergyConfig(
                strict=True, extra_ignore_modules=[nn.Linear]
            ),
        )
        assert ignored.energy_total_pj == 0
        assert ignored.warnings == []
    finally:
        handle.remove()
    assert not m._forward_hooks


def test_strict_inference_allows_inactive_dropout_and_casts():
    class Identity(nn.Module):
        def forward(self, x):
            return F.dropout(x.float(), training=False)

    x = torch.ones(2)
    with torch.inference_mode():
        report = op_counter.estimate_simple_energy(
            Identity(), x, config=op_counter.SimpleEnergyConfig(strict=True)
        )
        assert report.energy_total_pj == 0
        converted = op_counter.estimate_simple_energy(
            Identity(), x.double(), config=op_counter.SimpleEnergyConfig(strict=True)
        )
        assert converted.energy_total_pj == 0
        assert op_counter.estimate_lemaire_energy(nn.Dropout().eval(), x).total_pj == 0


def test_explicit_linear_overload_preserves_operand_roles_when_decomposed():
    class Direct(nn.Linear):
        def forward(self, x):
            return torch.ops.aten.linear.default(x, self.weight, self.bias)

    m = Direct(2, 3)
    x = torch.tensor([[1.0, 0.0]])
    report = op_counter.estimate_simple_energy(
        m, x, config=op_counter.SimpleEnergyConfig(strict=True)
    )
    assert report.counts["memory_access_bytes"] == 24
    assert op_counter.estimate_lemaire_energy(m, x).counts["read_params_bytes"] == 24


def test_only_an_executed_bias_add_uses_the_declared_bias():
    class NestedLinearInput(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if func is not F.linear:
                return super().__torch_function__(func, types, args, kwargs or {})
            x, weight, bias = args
            x = x.as_subclass(torch.Tensor)
            F.linear(x[:1], weight)
            if x.shape[1] == bias.numel():
                return x + bias
            return bias + F.linear(x, weight)

    model = nn.Linear(2, 3).eval()
    model.bias = nn.Parameter(model.bias.half())
    x = torch.full((8, 2), 0.25).as_subclass(NestedLinearInput)
    simple = op_counter.estimate_simple_energy(
        model, x, config=op_counter.SimpleEnergyConfig(strict=True)
    )
    assert simple.counts["bias_read_bytes"] == 8 * 3 * 2
    paper = op_counter.estimate_lemaire_energy(model, x)
    assert paper.counts["ac"] == 8 * 3
    assert paper.counts["read_params_bytes"] == (9 * 2 * 3 + 8 * 3) * 4

    # An unrelated add must not increase the preceding projection's SRAM cost.
    unrelated = torch.full((8, 3), 0.25).as_subclass(NestedLinearInput)
    with pytest.raises(ValueError, match="aten.add"):
        op_counter.estimate_lemaire_energy(nn.Linear(3, 3), unrelated)


def test_linear_override_cannot_hide_scaled_or_unidentified_bias():
    class Override(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if func is not F.linear:
                return super().__torch_function__(func, types, args, kwargs or {})
            x, weight, bias = args
            x = x.as_subclass(torch.Tensor)
            if x.ndim == 2:
                return F.linear(x, weight).add_(bias, alpha=2)
            return F.linear(x, weight) + torch.ones_like(bias)

    model = nn.Linear(2, 3)
    with pytest.raises(ValueError, match="aten.add_"):
        op_counter.estimate_lemaire_energy(
            model, torch.rand(2, 2).as_subclass(Override)
        )
    x = torch.rand(4, 3, 2).transpose(0, 1).as_subclass(Override)
    report = op_counter.estimate_simple_energy(model, x)
    assert report.counts["bias_read_bytes"] == 0
    assert any("unresolved linear bias" in msg for msg in report.warnings)


@pytest.mark.parametrize("node", [neuron.IFNode, neuron.LIFNode])
def test_state_gradients_stay_inside_neuron(node):
    x = torch.full((3, 2, 4), 0.6, requires_grad=True)
    grad = torch.ones_like(x)
    for step in ("s", "m"):
        cell = node(step_mode=step)
        ac = op_counter.ACCounter()
        with op_counter.DispatchCounterMode([ac]):
            y = cell(x) if step == "m" else torch.stack([cell(t) for t in x])
            torch.autograd.grad(y, x, grad)
        assert ac.get_total() == 0


@pytest.mark.parametrize("node", [neuron.IFNode, neuron.LIFNode])
@pytest.mark.parametrize("reset", [0.0, None])
def test_neuron_updates_only_charge_state_traffic(node, reset):
    x = torch.tensor([[[0.0, 1.0]], [[0.5, 2.0]]])
    for context in (torch.no_grad, torch.inference_mode):
        model = node(step_mode="m", v_reset=reset).eval()
        ac, mac = op_counter.ACCounter(), op_counter.MACCounter()
        state = op_counter.NeuronStateCounter()
        with context():
            with op_counter.DispatchCounterMode([ac, mac, state], strict=True):
                model(x)
            model.reset()
            report = op_counter.estimate_simple_energy(
                model, x, config=op_counter.SimpleEnergyConfig(strict=True)
            )
        assert not report.warnings
        assert ac.get_total() == mac.get_total() == 0
        assert state.get_total()["state_reads"] > 0
        assert (
            report.counts["ac"] == report.counts["mac"] == report.counts["synop"] == 0
        )
        assert report.counts["neuron_state_read_bytes"] == x.nbytes
        assert report.counts["neuron_state_write_bytes"] == x.nbytes
        assert report.energy_total_pj == pytest.approx(2 * x.nbytes * 24.96)


def test_neuron_parameter_reads_are_separate_from_state_arithmetic():
    node = neuron.ParametricLIFNode(step_mode="m").eval()
    x = torch.ones(2, 1, 4)
    report = op_counter.estimate_simple_energy(node, x)
    assert report.energy_compute_pj == 0
    assert report.counts["neuron_state_read_bytes"] == x.nbytes
    assert len(report.warnings) == 1
    assert "parameter memory" in report.warnings[0]


@pytest.mark.parametrize("as_module", [True, False])
def test_projection_in_neuron_hook_keeps_its_synaptic_work(as_module):
    node = neuron.IFNode().eval()
    fc = nn.Linear(2, 3, bias=False)
    nn.init.constant_(fc.weight, 0.5)
    x = torch.ones(1, 2, requires_grad=True)
    synops = op_counter.SynOpCounter()
    macs = op_counter.MACCounter()

    def project(module, args, spikes):
        return fc(spikes) if as_module else F.linear(spikes, fc.weight)

    with node.register_forward_hook(project):
        with op_counter.DispatchCounterMode([synops, macs]):
            y = node(x)
            assert synops.get_total() == 6
            y.backward(torch.full_like(y, 0.25))
        assert macs.get_total() == 6  # input gradient
        assert synops.get_total() == 12  # forward and weight gradient
        node.reset()
        report = op_counter.estimate_simple_energy(
            node, x, config=op_counter.SimpleEnergyConfig(strict=True)
        )
    assert report.counts["synop"] == report.counts["ac"] == 6
    assert report.counts["weight_read_bytes"] == fc.weight.nbytes


def test_projection_and_residual_survive_neuron_update():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(2, 3, bias=False)
            self.node = neuron.LIFNode()
            self.node.register_forward_hook(lambda m, args, out: out + 0.25)

        def forward(self, x):
            return self.node(self.fc(x)) + 0.25

    model = Model().eval()
    x = torch.tensor([[1.0, 0.0]])
    ac, mac = op_counter.ACCounter(), op_counter.MACCounter()
    with op_counter.DispatchCounterMode([ac, mac]):
        model(x)
    model.node.reset()
    r = op_counter.estimate_simple_energy(
        model, x, config=op_counter.SimpleEnergyConfig(strict=True)
    )
    # The hook belongs to the node. Only the projection and outer addition count.
    assert ac.get_total() == r.counts["ac"] == 3 + 3
    assert mac.get_total() == r.counts["mac"] == 0
    assert r.counts["synop"] == 3
    assert r.counts["memory_access_bytes"] == 3 * 4 + 2 * 3 * 4


def test_simple_profiler_excludes_backward_products():
    m = nn.Linear(2, 3)
    x = torch.full((1, 2), 0.25, requires_grad=True)
    expected = op_counter.estimate_simple_energy(m, x).counts
    profiler = op_counter.SimpleEnergyProfiler(
        config=op_counter.SimpleEnergyConfig(strict=True)
    )
    profiler.bind_model(m)
    with profiler:
        m(x).backward(torch.ones(1, 3))
    assert profiler.get_report().counts == expected


def test_failure_after_aborted_backward_uses_current_scope():
    def fail(grad):
        raise RuntimeError("aborted backward")

    model = nn.Linear(2, 3)
    profiler = op_counter.SimpleEnergyProfiler()
    profiler.bind_model(model)
    x, other = torch.ones(1, 2), torch.ones(4, 4)
    with profiler:
        y = model(x)
        y.register_hook(fail)
        with pytest.raises(RuntimeError, match="aborted"):
            y.backward(torch.ones_like(y))
        with pytest.raises(RuntimeError):
            torch.mm(x, other)
    assert any(
        msg.startswith("Global: aten.mm") for msg in profiler.get_report().warnings
    )


@pytest.mark.parametrize("implicit", [False, True])
def test_backward_only_is_an_empty_simple_profile(implicit):
    model = nn.Linear(2, 3)
    loss = model(torch.ones(1, 2)).sum()
    grad = None if implicit else torch.ones_like(loss)
    profiler = op_counter.SimpleEnergyProfiler(
        config=op_counter.SimpleEnergyConfig(strict=True)
    )
    profiler.bind_model(model)
    with profiler:
        loss.backward(grad)
    with pytest.raises(RuntimeError, match="did not observe any execution"):
        profiler.get_report()


@pytest.mark.parametrize("reentrant", [False, True])
def test_checkpoint_replay_does_not_change_forward_energy(reentrant):
    model = neuron.IFNode()
    x = torch.full((2, 2), 0.25, requires_grad=True)
    grad = torch.ones_like(x)
    memory = op_counter.NeuromorphicMemoryAccessCounter()
    simple = op_counter.SimpleEnergyProfiler()
    lemaire = op_counter.LemaireEnergyProfiler()
    simple.bind_model(model)
    lemaire.bind_model(model)
    with (
        simple,
        lemaire,
        op_counter.ModuleCounterMode([memory], model=model, strict=True) as mode,
    ):
        y = checkpoint(model, x, use_reentrant=reentrant)
        forward = simple.get_report()
        y.backward(grad)
    assert mode.get_unsupported(memory) == {}
    assert sum(memory.get_total().values()) == 2 * x.numel() * x.element_size()
    assert simple.get_report().warnings == forward.warnings
    assert simple.get_counts() == forward.counts
    assert lemaire.get_report().counts["read_potential_bytes"] == x.numel() * 4


def _fused_linear_input(x, **scale):
    class Fused(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if func is not F.linear:
                return super().__torch_function__(func, types, args, kwargs or {})
            x, w, b = args
            x = x.as_subclass(torch.Tensor)
            if x.ndim == 1:
                return torch.addmv(b, w, x, **scale)
            if x.ndim == 2:
                return torch.addmm(b, x, w.t(), **scale)
            return torch.baddbmm(b, x, w.t().expand(x.shape[0], -1, -1), **scale)

    return x.as_subclass(Fused)


@pytest.mark.parametrize("shape", [(2,), (2, 2), (2, 2, 2)])
def test_fused_linear_omits_unused_bias(shape):
    model = nn.Linear(2, 3)
    x = _fused_linear_input(torch.tensor([1.0, 0.0]).expand(shape), beta=0)
    active = x.numel() // 2 * 3
    simple = op_counter.estimate_simple_energy(
        model, x, config=op_counter.SimpleEnergyConfig(strict=True)
    )
    assert simple.counts["weight_read_bytes"] == active * 4
    assert simple.counts["bias_read_bytes"] == 0
    paper = op_counter.estimate_lemaire_energy(model, x)
    assert paper.counts["ac"] == active
    assert paper.counts["read_params_bytes"] == active * 4
    assert paper.buffer_sizes_bytes["params_buffer_bytes"] == 2 * 3 * 4


@pytest.mark.parametrize("scale", ["alpha", "beta"])
def test_lemaire_rejects_scaled_fused_linear(scale):
    model = nn.Linear(2, 3)
    x = _fused_linear_input(torch.full((2, 2), 0.5), **{scale: 2})
    with pytest.raises(ValueError, match="aten.addmm"):
        op_counter.estimate_lemaire_energy(model, x)
    with pytest.warns(RuntimeWarning, match="aten.addmm"):
        partial = op_counter.estimate_lemaire_energy(
            model, x, config=op_counter.LemaireEnergyConfig(strict=False)
        )
    assert partial.warnings and partial.total_pj == 0


@pytest.mark.parametrize("step_mode, shape", [("s", (2, 3)), ("m", (4, 2, 3))])
def test_functional_forward_matches_module_call(step_mode, shape):
    class Net(nn.Module):
        def __init__(self, functional_neuron: bool):
            super().__init__()
            self.fc = layer.Linear(3, 3, step_mode=step_mode)
            self.sn = neuron.LIFNode(step_mode=step_mode)
            self.functional_neuron = functional_neuron

        def forward(self, x):
            h = self.fc(x)
            if self.functional_neuron:
                (s,), _ = self.sn.functional_forward((h,), (0.0,))
                return s
            return self.sn(h)

    mod_net, ff_net = Net(False).eval(), Net(True).eval()
    ff_net.load_state_dict(mod_net.state_dict())
    x = (torch.rand(shape) > 0.4).float()
    cfg = op_counter.SimpleEnergyConfig(strict=True)
    s_ref = op_counter.estimate_simple_energy(mod_net, x, config=cfg)
    s_act = op_counter.estimate_simple_energy(ff_net, x, config=cfg)
    assert s_act.counts == s_ref.counts
    assert s_act.counts["ac"] == s_act.counts["synop"]
    assert s_act.counts["neuron_state_read_bytes"] > 0

    mod_net.sn.reset()
    l_ref = op_counter.estimate_lemaire_energy(mod_net, x)
    l_act = op_counter.estimate_lemaire_energy(ff_net, x)
    assert l_act.counts == l_ref.counts
    assert l_act.total_pj == pytest.approx(l_ref.total_pj)


def test_simple_energy_delegating_functional_forward_counts_state():
    class DelegatingNode(neuron.IFNode):
        def forward(self, x):
            (s,), _ = self.functional_forward((x,), (0.0,))
            return s

    x = torch.ones(2, 3)
    cfg = op_counter.SimpleEnergyConfig(strict=True)
    r_del = op_counter.estimate_simple_energy(DelegatingNode().eval(), x, config=cfg)
    r_plain = op_counter.estimate_simple_energy(neuron.IFNode().eval(), x, config=cfg)
    assert r_del.counts == r_plain.counts
    assert r_del.counts["neuron_state_read_bytes"] == x.nbytes


def _make_sew_resnet() -> nn.Module:
    net = SEWResNet(
        SEWBlock, [1, 1, 1, 1], num_classes=5, cnf="ADD", spiking_neuron=neuron.IFNode
    )
    functional.set_step_mode(net, "m")
    return net


@pytest.mark.parametrize(
    "make_net, shape, spikesim_strict",
    [
        (_make_sew_resnet, (2, 1, 3, 16, 16), True),
        (lambda: OTTTSpikingVGG(cfg=[8, "M", 512], num_classes=5), (1, 3, 8, 8), True),
        (
            lambda: Spikformer(
                T=2,
                num_classes=5,
                img_size_h=32,
                img_size_w=32,
                patch_size=4,
                embed_dims=32,
                num_heads=4,
                depths=1,
            ),
            (1, 3, 32, 32),
            False,
        ),
    ],
    ids=["sew_resnet", "ottt_vgg", "spikformer"],
)
def test_real_model_families_match_inference_mode(make_net, shape, spikesim_strict):
    torch.manual_seed(0)
    model = make_net().eval()
    x = torch.rand(shape)

    simple_cfg = op_counter.SimpleEnergyConfig(strict=False)
    lemaire_cfg = op_counter.LemaireEnergyConfig(strict=False)
    spikesim_cfg = op_counter.SpikeSimEnergyConfig(activity_mode="event")

    def run_pair(fn):
        functional.reset_net(model)
        with torch.no_grad():
            ref = fn()
        functional.reset_net(model)
        with torch.inference_mode():
            act = fn()
        return ref, act

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        s_ref, s_act = run_pair(
            lambda: op_counter.estimate_simple_energy(model, x, config=simple_cfg)
        )
        l_ref, l_act = run_pair(
            lambda: op_counter.estimate_lemaire_energy(model, x, config=lemaire_cfg)
        )

    assert math.isfinite(s_ref.energy_total_pj) and s_ref.energy_total_pj > 0
    assert s_act.counts == s_ref.counts
    assert s_act.energy_total_pj == pytest.approx(s_ref.energy_total_pj)

    assert math.isfinite(l_ref.total_pj) and l_ref.total_pj > 0
    assert l_act.counts == l_ref.counts
    assert l_act.total_pj == pytest.approx(l_ref.total_pj)

    k_ref, k_act = run_pair(
        lambda: op_counter.estimate_spikesim_energy(
            model, x, config=spikesim_cfg, strict=spikesim_strict
        )
    )
    assert math.isfinite(k_ref.energy_total_pj) and k_ref.energy_total_pj > 0
    assert k_act.counts == k_ref.counts
    assert k_act.energy_total_pj == pytest.approx(k_ref.energy_total_pj)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("node_cls", [neuron.IFNode, neuron.LIFNode])
def test_cuda_multistep_neurons_match_cpu_across_estimators(node_cls):
    torch.manual_seed(0)
    cpu_net = nn.Sequential(
        layer.Conv2d(2, 4, 3, padding=1, step_mode="m"),
        node_cls(step_mode="m"),
    ).eval()
    cuda_net = copy.deepcopy(cpu_net).cuda()
    x_cpu = (torch.rand(4, 2, 2, 6, 6) > 0.4).float()
    x_cuda = x_cpu.cuda()

    s_cfg = op_counter.SimpleEnergyConfig(strict=True)
    for fn, attr, get_counts in [
        (
            lambda m, x: op_counter.estimate_simple_energy(m, x, config=s_cfg),
            "energy_total_pj",
            lambda r: r.counts,
        ),
        (
            lambda m, x: op_counter.estimate_lemaire_energy(m, x),
            "total_pj",
            lambda r: r.counts,
        ),
        (
            lambda m, x: op_counter.estimate_neuromc_runtime_energy(m, x),
            "energy_total_pj",
            lambda r: r.primitive_counts["totals"],
        ),
    ]:
        functional.reset_net(cpu_net)
        functional.reset_net(cuda_net)
        ref, act = fn(cpu_net, x_cpu), fn(cuda_net, x_cuda)
        assert getattr(act, attr) == pytest.approx(getattr(ref, attr))
        assert get_counts(act) == get_counts(ref)


def test_counter_mode_rejects_reentry():
    for ctx in (
        op_counter.DispatchCounterMode([op_counter.MACCounter()]),
        op_counter.ActiveModuleTracker(),
    ):
        with ctx:
            with pytest.raises(RuntimeError, match="already active"):
                with ctx:
                    pass


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is unavailable")
def test_mps_binary_conv_and_neuromc_linear_backward():
    conv = nn.Conv2d(1, 2, 3, bias=False, device="mps").eval()
    conv.weight.data.fill_(1.0)
    x = torch.ones(1, 1, 4, 4, device="mps")
    assert (
        op_counter.estimate_simple_energy(
            conv, x, config=op_counter.SimpleEnergyConfig(strict=True)
        ).counts["synop"]
        == 72
    )
    assert (
        op_counter.estimate_spikesim_energy(
            conv,
            x,
            config=op_counter.SpikeSimEnergyConfig(activity_mode="event"),
            strict=True,
        ).energy_total_pj
        > 0
    )

    m_cpu = nn.Linear(3, 2)
    m_mps = copy.deepcopy(m_cpu).to("mps")
    r_cpu = op_counter.estimate_neuromc_runtime_energy(
        m_cpu,
        torch.full((2, 3), 2.0, requires_grad=True),
        target=torch.tensor(0),
        loss_fn=lambda y, _: y.sum(),
    )
    r_mps = op_counter.estimate_neuromc_runtime_energy(
        m_mps,
        torch.full((2, 3), 2.0, device="mps", requires_grad=True),
        target=torch.tensor(0),
        loss_fn=lambda y, _: y.sum(),
    )
    assert r_mps.energy_total_pj == pytest.approx(r_cpu.energy_total_pj)

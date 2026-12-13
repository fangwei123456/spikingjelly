import copy
import io

import torch
from torch import nn

from spikingjelly.activation_based.ann2snn import ModuleConverter
from spikingjelly.activation_based.ann2snn.recipes.gated_mlp import GatedMLPRecipe


class GatedMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(4, 8, bias=False)
        self.up_proj = nn.Linear(4, 8, bias=False)
        self.down_proj = nn.Linear(8, 4, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def test_native_gated_mlp_prefix_segment_reset_and_weight_only_reload():
    torch.manual_seed(41)
    source = GatedMLP().eval()
    recipe = GatedMLPRecipe(torch.full((4,), 0.125), torch.full((8,), 0.0625))
    converted = ModuleConverter(recipe, device="cpu").convert(source)
    sequence = torch.randn(32, 1, 3, 4) * 0.25
    expected = torch.stack([converted(x) for x in sequence])
    converted.reset()
    converted.step_mode = "m"
    actual = torch.cat((converted(sequence[:7]), converted(sequence[7:])))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    checkpoint = io.BytesIO()
    torch.save(converted.state_dict(), checkpoint)
    checkpoint.seek(0)
    restored = ModuleConverter(recipe).convert(copy.deepcopy(source))
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    restored.step_mode = "m"
    torch.testing.assert_close(restored(sequence), expected, rtol=0, atol=0)
    converted.reset()
    torch.testing.assert_close(converted(sequence), expected, rtol=0, atol=0)
    assert not any(
        "accumulator" in key or "previous" in key for key in restored.state_dict()
    )


def test_calibration_uses_answer_free_current_maxima_and_rejects_empty_data():
    from spikingjelly.activation_based.ann2snn.recipes.gated_mlp import (
        calibrate_gated_mlp,
    )
    import pytest

    source = GatedMLP().eval()
    for parameter in source.parameters():
        parameter.data.zero_()
    x, product = calibrate_gated_mlp(source, [torch.ones(2, 3, 4)])
    torch.testing.assert_close(x, torch.full((4,), 0.078125), rtol=0, atol=0)
    torch.testing.assert_close(
        product, torch.full((8,), 0.00000078125), rtol=1e-7, atol=0
    )
    with pytest.raises(ValueError, match="empty"):
        calibrate_gated_mlp(source, [])


def test_drained_constant_input_matches_independent_quantized_formula_and_pulse_ports():
    torch.manual_seed(41)
    source = GatedMLP().eval()
    input_scale, product_scale = torch.full((4,), 0.125), torch.full((8,), 0.0625)
    snn = ModuleConverter(GatedMLPRecipe(input_scale, product_scale)).convert(source)
    seen = []
    source.gate_proj.register_forward_pre_hook(
        lambda m, args: seen.append(args[0].clone())
    )
    current = torch.tensor([[[0.2, -0.1, 0.0, 0.3]]])
    for _ in range(64):
        output = snn(current)
    quantized = (current / input_scale + 0.5).floor().clamp(-16, 15) * input_scale
    target = source.act_fn(source.gate_proj(quantized)) * source.up_proj(quantized)
    expected = source.down_proj(
        (target / product_scale + 0.5).floor().clamp(-16, 15) * product_scale
    )
    torch.testing.assert_close(output, expected, atol=1e-6, rtol=1e-6)
    assert all(
        ((x == 0) | (x == input_scale) | (x == -input_scale)).all() for x in seen[:-1]
    )


def test_invalid_calibration_is_rejected_without_modifying_source():
    import pytest

    source = GatedMLP().eval()
    before = {k: v.clone() for k, v in source.state_dict().items()}
    for values in (torch.zeros(4), torch.ones(5), torch.tensor(float("nan"))):
        with pytest.raises(ValueError, match="threshold"):
            ModuleConverter(GatedMLPRecipe(values, torch.ones(8))).convert(source)
    for k, v in source.state_dict().items():
        torch.testing.assert_close(v, before[k], atol=0, rtol=0)


def test_weight_checkpoint_rejects_changed_basis_and_source_precision():
    import pytest

    source = GatedMLP().eval()
    snn = ModuleConverter(GatedMLPRecipe(torch.ones(4), torch.ones(8))).convert(source)
    for field, value in (
        ("format_version", 2),
        ("product_basis", "hadamard4096"),
        ("source_dtype", "torch.bfloat16"),
    ):
        state = copy.deepcopy(snn.state_dict())
        state["_extra_state"][field] = value
        with pytest.raises(ValueError, match="metadata"):
            snn.load_state_dict(state)

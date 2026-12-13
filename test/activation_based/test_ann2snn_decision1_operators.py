import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")

from spikingjelly.activation_based.ann2snn.recipes._decision1.attention import (
    EventAttention,
)
from spikingjelly.activation_based.ann2snn.recipes._decision1.memory import (
    DeltaEventMemory,
)
from spikingjelly.activation_based.ann2snn.recipes._decision1.projections import (
    PulseLinear,
)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("mask_kind", ["causal", "boolean", "additive"])
def test_native_fa_event_products_match_independent_dense_gqa(device, mask_kind):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(41)
    source = SimpleNamespace(
        q_proj=nn.Linear(8, 8, bias=False, device=device),
        q_norm=nn.Identity(),
        k_norm=nn.Identity(),
        head_dim=8,
        layer_idx=3,
        scaling=8**-0.5,
        is_causal=True,
    )
    sq = torch.full((4, 8), 0.25, device=device)
    sv = torch.full((2, 8), 0.125, device=device)
    fa = EventAttention(source, {}, sq, sv)
    q, k, v = [torch.randn(2, h, 7, 8, device=device) for h in (4, 2, 2)]
    valid = torch.ones(2, 1, 7, 7, dtype=torch.bool, device=device).tril()
    mask = None
    if mask_kind != "causal":
        valid[1, :, -1] = False
        mask = (
            valid
            if mask_kind == "boolean"
            else torch.zeros_like(valid, dtype=q.dtype).masked_fill(~valid, -torch.inf)
        )
    query = ((q / sq[None, :, None] + 0.5).floor().clamp(-16, 15)) * sq[None, :, None]
    value = ((v / sv[None, :, None] + 0.5).floor().clamp(-16, 15)) * sv[None, :, None]
    scores = query @ k.repeat_interleave(2, 1).transpose(-2, -1) * source.scaling
    weights = scores.masked_fill(~valid, -torch.inf).softmax(-1).nan_to_num(0)
    expected = (weights @ value.repeat_interleave(2, 1)).transpose(1, 2)
    torch.testing.assert_close(
        fa._events(q, k, v, mask), expected, atol=2e-6, rtol=2e-5
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_native_memory_updates_output_when_query_has_no_new_event(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    core = DeltaEventMemory(
        torch.ones(1, 1, 1, device=device),
        torch.ones(1, 1, device=device),
        torch.ones(1, 1, device=device),
        encoded_roles=(),
    ).eval()
    current = tuple(
        torch.full((1, 1, 1, 1), x, device=device) for x in (1.0, 1.0, 2.0, 1.0, 1.0)
    )
    assert core(current, current).item() == 2
    updated = list(current)
    updated[2] = current[2] + 1
    change = tuple(x - y for x, y in zip(updated, current, strict=True))
    assert not change[0].any()
    assert core(tuple(updated), change).item() == 3
    core.reset()
    assert core(tuple(updated), tuple(updated)).item() == 3


def test_native_attention_projection_rejects_bias_before_encoding():
    with pytest.raises(ValueError, match="bias-free"):
        PulseLinear(nn.Linear(4, 4), torch.ones(4))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_native_delta_block_preserves_pulse_segments_padding_and_reset(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from transformers import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

    from spikingjelly.activation_based.ann2snn.recipes._decision1.linear_attention import (
        DeltaAttentionEvents,
    )
    from spikingjelly.activation_based.ann2snn.recipes._decision1.projections import (
        LINEAR_PROJECTIONS,
        SmoothQuantPulseLinear,
    )

    torch.manual_seed(41)
    config = Qwen3_5TextConfig(
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=3,
        linear_value_head_dim=4,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention"],
    )
    source = (
        Qwen3_5GatedDeltaNet(config, 0)
        .to(device=device, dtype=torch.bfloat16)
        .eval()
        .requires_grad_(False)
    )
    projections = {
        name: SmoothQuantPulseLinear(
            getattr(source, name),
            getattr(source, name).weight,
            [0.125] * getattr(source, name).in_features,
            [1.0] * getattr(source, name).in_features,
        ).eval()
        for name in LINEAR_PROJECTIONS
    }
    theta = 0.125
    scales = dict(
        conv_input=[theta] * source.conv1d.in_channels,
        silu_output=[theta] * source.conv1d.in_channels,
        query=[[theta] * 3],
        key=[[theta] * 3],
        memory=[[[theta] * 4] * 3] * 2,
        residual=[[theta] * 4] * 2,
        innovation=[[theta] * 4] * 2,
        norm=[[theta] * 4] * 2,
        z=[[theta] * 4] * 2,
    )
    step = DeltaAttentionEvents(
        source, projections, scales, "snn", event_groups=("conv", "silu", "value_event")
    ).eval()
    sequence = copy.deepcopy(step)
    hidden = torch.randn(32, 1, 5, 8, device=device, dtype=torch.bfloat16)
    mask = torch.tensor([[1, 1, 1, 0, 0]], device=device)
    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
        expected = torch.stack(
            [step(value, attention_mask=mask).clone() for value in hidden]
        )
        actual = sequence.forward_sequence(hidden, attention_mask=mask)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        sequence.reset()
        parts = [
            sequence.forward_sequence(hidden[:7], attention_mask=mask),
            sequence.forward_sequence(hidden[7:], attention_mask=mask),
        ]
        torch.testing.assert_close(torch.cat(parts), expected, rtol=0, atol=0)

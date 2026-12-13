import copy
import io
import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from spikingjelly.activation_based.ann2snn.recipes._decision1.head import PulseHead


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_temporal_head_preserves_biases_candidate_changes_and_safe_weights(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(41)
    source = nn.Module()
    source.head_dim = 4
    source.candidate_norm, source.query_norm = nn.LayerNorm(6), nn.LayerNorm(6)
    for name, inputs, outputs in (
        ("key", 6, 4),
        ("query", 6, 4),
        ("candidate_mlp", 6, 8),
        ("query_mlp", 6, 8),
        ("scalar", 8, 1),
    ):
        source.add_module(name, nn.Linear(inputs, outputs, bias=True))
    source.to(device).eval()
    scales = [torch.full((n,), 0.125, device=device) for n in (6, 6, 8)]
    head = PulseHead(source, scales, temporal=True).eval()

    def project(value, layer, scale):
        decoded = (value / scale + 0.5).floor().clamp(-16, 15) * scale
        return F.linear(decoded, layer.weight, layer.bias)

    with torch.inference_mode():
        for candidates in (3, 5):
            c, q = (
                torch.randn(2, candidates, 6, device=device),
                torch.randn(2, 6, device=device),
            )
            cn, qn = source.candidate_norm(c), source.query_norm(q)
            key, query = (
                project(cn, source.key, scales[0]),
                project(qn, source.query, scales[1]),
            )
            hidden = F.gelu(
                project(cn, source.candidate_mlp, scales[0])
                + project(qn, source.query_mlp, scales[1])[:, None]
            )
            expected = (key * query[:, None]).sum(-1) / math.sqrt(
                source.head_dim
            ) + project(hidden, source.scalar, scales[2]).squeeze(-1)
            actual = head(c, q)
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        buffer = io.BytesIO()
        torch.save(head.state_dict(), buffer)
        buffer.seek(0)
        restored = PulseHead(copy.deepcopy(source), scales, temporal=True).eval()
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        torch.testing.assert_close(restored(c, q), actual, rtol=0, atol=0)

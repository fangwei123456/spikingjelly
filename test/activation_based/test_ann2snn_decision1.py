from types import SimpleNamespace

import pytest
import torch
from torch import nn

from spikingjelly.activation_based.ann2snn.recipes.decision1 import Decision1SNNModel


class PulseAccumulator(nn.Module):
    def __init__(self):
        super().__init__()
        self.reset()

    def reset(self):
        self.current = None

    def forward(self, x):
        self.current = torch.zeros_like(x) if self.current is None else self.current
        self.current = self.current + (x - self.current).clamp(-1, 1)
        return self.current


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        layer = nn.Module()
        layer.mlp = PulseAccumulator()
        layer.linear_attn = PulseAccumulator()
        self.layers = nn.ModuleList([layer])

    def forward(self, input_ids, attention_mask, use_cache):
        x = input_ids.float()[..., None]
        (layer,) = self.layers
        return SimpleNamespace(last_hidden_state=layer.mlp(layer.linear_attn(x)))


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, candidates, query):
        self.calls += 1
        return candidates[..., 0]


def inputs():
    return (
        torch.tensor([[2, 3, 4]]),
        torch.ones(1, 3, dtype=torch.long),
        torch.tensor([[0, 1]]),
        torch.ones(1, 2, dtype=torch.bool),
        torch.tensor([2]),
    )


def test_request_prefix_segments_reset_and_changed_candidate_rejection():
    model = Decision1SNNModel(Backbone(), Head(), steps=3)
    x = inputs()
    seq = [v.unsqueeze(0).expand(3, *v.shape) for v in x]
    expected = torch.tensor([[[1.0, 1.0]], [[2.0, 2.0]], [[2.0, 3.0]]])
    torch.testing.assert_close(model.multi_step_forward(*seq), expected, atol=0, rtol=0)
    model.reset()
    a = model.multi_step_forward(*(v[:1] for v in seq))
    b = model.multi_step_forward(*(v[1:] for v in seq))
    torch.testing.assert_close(torch.cat([a, b]), expected, atol=0, rtol=0)
    changed = list(x)
    changed[2] = changed[2].flip(-1)
    with pytest.raises(ValueError, match="Reset"):
        model.single_step_forward(*changed)
    model.reset()
    torch.testing.assert_close(model(*x), expected[-1], atol=0, rtol=0)
    assert model.last_event_counts == {"head": 3}
    assert model._request_inputs is None
    assert model.backbone.layers[0].linear_attn.current is None
    assert model.backbone.layers[0].mlp.current is None


def test_exceptional_request_resets_state_before_another_request():
    model = Decision1SNNModel(Backbone(), Head(), steps=3)
    x = list(inputs())
    x[2] = torch.tensor([[0, 9]])
    with pytest.raises(IndexError):
        model(*x)
    torch.testing.assert_close(
        model(*inputs()), torch.tensor([[2.0, 3.0]]), atol=0, rtol=0
    )

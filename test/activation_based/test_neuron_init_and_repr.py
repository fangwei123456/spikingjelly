import pytest
import torch

from spikingjelly.activation_based import layer, neuron


def test_gated_lif_initialization_follows_torch_manual_seed():
    torch.manual_seed(0)
    first = neuron.GatedLIFNode(T=2, inplane=3)
    torch.manual_seed(0)
    second = neuron.GatedLIFNode(T=2, inplane=3)

    for a, b in zip(
        (first.alpha, first.beta, first.gamma),
        (second.alpha, second.beta, second.gamma),
    ):
        assert torch.equal(a, b)


@pytest.mark.parametrize("decay_input", [True, False])
def test_simple_lif_soft_reset_matches_lif_node(decay_input):
    torch.manual_seed(0)
    x = torch.rand(6, 4) * 2.0
    kwargs = dict(tau=2.0, decay_input=decay_input, v_reset=None, step_mode="m")
    simple = neuron.SimpleLIFNode(**kwargs)
    reference = neuron.LIFNode(**kwargs)

    spikes, expected = simple(x), reference(x)
    assert spikes.sum() > 0
    torch.testing.assert_close(spikes, expected)
    torch.testing.assert_close(simple.v, reference.v)


def test_extra_repr_formatting():
    assert (
        layer.LinearRecurrentContainer(neuron.IFNode(), 2, 2).extra_repr()
        == "step_mode=s"
    )
    assert neuron.PSN(T=2).extra_repr() == "T=2"
    assert neuron.DSRIFNode(T=2).extra_repr().startswith("step_mode=m, T=2, ")
    assert neuron.DSRLIFNode(T=2).extra_repr().startswith("step_mode=m, T=2, ")

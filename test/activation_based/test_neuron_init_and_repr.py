import pytest
import torch

from spikingjelly.activation_based import layer, neuron
from spikingjelly.activation_based.neuron.dsr import DSRIFNode, DSRLIFNode
from spikingjelly.activation_based.neuron.psn import PSN


@pytest.mark.parametrize("inplane", [None, 3])
def test_gated_lif_initialization_follows_torch_manual_seed(inplane):
    def gates():
        torch.manual_seed(0)
        node = neuron.GatedLIFNode(T=2, inplane=inplane)
        return [p.detach().clone() for p in (node.alpha, node.beta, node.gamma)]

    first, second = gates(), gates()
    for a, b in zip(first, second):
        assert torch.equal(a, b)
        assert a.dtype == torch.float32
        assert a.shape == (() if inplane is None else (inplane,))
        assert ((a >= -0.1) & (a < 0.1)).all()


@pytest.mark.parametrize("decay_input", [True, False])
@pytest.mark.parametrize("step_mode", ["s", "m"])
def test_simple_lif_soft_reset_matches_lif_node(decay_input, step_mode):
    torch.manual_seed(0)
    x = torch.rand(6, 4) * 2.0
    kwargs = dict(tau=2.0, decay_input=decay_input, v_reset=None, step_mode=step_mode)
    simple = neuron.SimpleLIFNode(**kwargs)
    reference = neuron.LIFNode(**kwargs)

    if step_mode == "m":
        spikes, expected = simple(x), reference(x)
    else:
        spikes = torch.stack([simple(x_t) for x_t in x])
        expected = torch.stack([reference(x_t) for x_t in x])

    assert spikes.sum() > 0
    torch.testing.assert_close(spikes, expected)
    torch.testing.assert_close(simple.v, reference.v)


@pytest.mark.parametrize(
    "module, prefix",
    [
        (layer.LinearRecurrentContainer(neuron.IFNode(), 2, 2), "step_mode=s"),
        (DSRIFNode(T=2), "step_mode=m, T=2, "),
        (DSRLIFNode(T=2), "step_mode=m, T=2, "),
        (PSN(T=2), "T=2"),
    ],
)
def test_extra_repr_has_no_stray_separators(module, prefix):
    text = module.extra_repr()

    assert text.startswith(prefix)
    assert not text.startswith(",")
    assert not text.rstrip().endswith(",")

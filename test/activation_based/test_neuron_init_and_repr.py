import pytest
import torch

from spikingjelly.activation_based import layer, neuron, surrogate


@pytest.mark.parametrize(
    "node_type, kwargs, sg_type",
    [
        (neuron.SimpleIFNode, {}, surrogate.Sigmoid),
        (neuron.IFNode, {}, surrogate.Sigmoid),
        (neuron.ActivationAwareIFNode, {}, surrogate.Sigmoid),
        (neuron.GatedLIFNode, {"T": 2}, surrogate.Sigmoid),
        (neuron.LIFNode, {}, surrogate.Sigmoid),
        (neuron.ParametricLIFNode, {}, surrogate.Sigmoid),
        (neuron.ILIFNode, {}, surrogate.MultiLevelSpikeCount),
        (neuron.ComplementaryLIFNode, {}, surrogate.Rect),
        (neuron.CUBALIFNode, {}, surrogate.Rect),
        (neuron.ILCIFNode, {"act_dim": 2, "dec_pop_dim": 2}, surrogate.Rect),
        (neuron.NoisyCUBALIFNode, {"num_node": 2}, surrogate.Rect),
        (neuron.PSN, {"T": 2}, surrogate.ATan),
        (neuron.MaskedPSN, {"k": 1, "T": 2}, surrogate.ATan),
        (neuron.SlidingPSN, {"k": 1}, surrogate.ATan),
    ],
)
def test_default_surrogate_is_per_neuron(node_type, kwargs, sg_type):
    first = node_type(**kwargs).surrogate_function
    second = node_type(**kwargs).surrogate_function
    assert isinstance(first, sg_type)
    assert first is not second
    assert isinstance(
        node_type(**kwargs, surrogate_function=None).surrogate_function, sg_type
    )
    assert node_type(**kwargs, surrogate_function=first).surrogate_function is first


def test_lif_surrogate_changes_do_not_affect_other_neurons():
    first, second = neuron.LIFNode(), neuron.LIFNode()
    first.surrogate_function.alpha = 1.0
    first.surrogate_function.set_spiking_mode(False)

    for node in (second, neuron.LIFNode()):
        assert node.surrogate_function.alpha == 4.0
        assert node.surrogate_function.spiking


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

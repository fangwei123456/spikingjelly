import pytest
import torch
import torch.nn as nn

from spikingjelly.activation_based import layer


@pytest.mark.parametrize("step_mode", ["s", "m"])
def test_voting_layer_rejects_size_not_multiple_of_voting_size(step_mode):
    voting = layer.VotingLayer(voting_size=10, step_mode=step_mode)
    x = torch.rand(2, 25) if step_mode == "s" else torch.rand(3, 2, 25)

    with pytest.raises(ValueError, match="multiple of voting_size"):
        voting(x)


def test_voting_layer_averages_each_group():
    voting = layer.VotingLayer(voting_size=2)
    x = torch.tensor([[1.0, 3.0, 0.0, 1.0]])

    torch.testing.assert_close(voting(x), torch.tensor([[2.0, 0.5]]))


@pytest.mark.parametrize("step_mode", ["s", "m"])
def test_voting_layer_supports_fx_tracing(step_mode):
    voting = layer.VotingLayer(voting_size=10, step_mode=step_mode)
    x = torch.rand(2, 20) if step_mode == "s" else torch.rand(3, 2, 20)

    traced = torch.fx.symbolic_trace(voting)

    torch.testing.assert_close(traced(x), voting(x))


@pytest.mark.parametrize("shape", [(2, 3, 4), (2, 3)])
@pytest.mark.parametrize("invariant", [False, True])
def test_drop_connect_linear_training_rejects_invalid_input_shape(invariant, shape):
    module = layer.DropConnectLinear(4, 5, invariant=invariant).train()

    with pytest.raises(ValueError, match=r"\[B, in_features=4\]"):
        module(torch.rand(shape))


@pytest.mark.parametrize(
    "conv_cls, spatial",
    [
        (layer.ConvTranspose1d, (5,)),
        (layer.ConvTranspose2d, (5, 4)),
        (layer.ConvTranspose3d, (3, 5, 4)),
    ],
)
@pytest.mark.parametrize("step_mode", ["s", "m"])
def test_conv_transpose_accepts_output_size(conv_cls, spatial, step_mode):
    torch.manual_seed(0)
    conv = conv_cls(2, 3, 3, stride=2, step_mode=step_mode)
    torch_conv = getattr(nn, conv_cls.__name__)(2, 3, 3, stride=2)
    torch_conv.load_state_dict(conv.state_dict())
    x = torch.rand(4, 2, *spatial)
    output_size = [2 * s + 2 for s in spatial]

    expected = torch_conv(x, output_size=output_size)
    if step_mode == "s":
        actual = conv(x, output_size=output_size)
    else:
        actual = conv(x.view(2, 2, 2, *spatial), output_size=output_size)
        actual = actual.flatten(0, 1)

    assert expected.shape[2:] == tuple(output_size)
    torch.testing.assert_close(actual, expected)

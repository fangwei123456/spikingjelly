import pytest
import torch

from spikingjelly.activation_based import layer, lynxi_exchange, neuron


def _neuron_cases():
    for v_reset in (0.0, 0.3, -0.5, None):
        yield pytest.param(neuron.IFNode, {}, v_reset, id=f"IF-{v_reset}")
        for decay_input in (True, False):
            yield pytest.param(
                neuron.LIFNode,
                {"tau": 2.0, "decay_input": decay_input},
                v_reset,
                id=f"LIF-decay_input={decay_input}-{v_reset}",
            )


@pytest.mark.parametrize("node_cls, kwargs, v_reset", list(_neuron_cases()))
def test_lynxi_neurons_match_spikingjelly(node_cls, kwargs, v_reset):
    torch.manual_seed(0)
    T, N, C = 8, 3, 5
    x_seq = torch.rand(T, N, C) * 1.5 - 0.25

    reference = node_cls(v_reset=v_reset, step_mode="m", **kwargs)
    expected = reference(x_seq)
    expected_v = reference.v.clone()

    converted = lynxi_exchange.to_lynxi_supported_module(reference, T)
    converted.return_v = True
    spike_seq, v = converted(x_seq.flatten(0, 1))
    torch.testing.assert_close(spike_seq.reshape(T, N, C), expected)
    torch.testing.assert_close(v, expected_v)

    reference = node_cls(v_reset=v_reset, step_mode="s", **kwargs)
    converted = lynxi_exchange.to_lynxi_supported_module(reference, T)
    converted.return_v = True
    v = None
    for t in range(T):
        spike, v = converted(x_seq[t], v)
        torch.testing.assert_close(spike, reference(x_seq[t]))
        torch.testing.assert_close(v, reference.v)


@pytest.mark.parametrize("affine", [True, False])
@pytest.mark.parametrize("track_running_stats", [True, False])
def test_lynxi_batch_norm_keeps_track_running_stats(affine, track_running_stats):
    bn = layer.BatchNorm2d(4, affine=affine, track_running_stats=track_running_stats)
    converted = lynxi_exchange.to_lynxi_supported_module(bn, T=1)

    assert converted.affine == affine
    assert converted.track_running_stats == track_running_stats
    assert converted.state_dict().keys() == bn.state_dict().keys()

import pytest
import torch

from spikingjelly.activation_based import functional, lava_exchange, layer, neuron
from spikingjelly.activation_based.ann2snn.recipes.sta_transformer import (
    _STASpikeEncoder,
)
from spikingjelly.activation_based.neuron.spikezip import STBIFNode

STATEFUL_MODULES = {
    "SynapseFilter": lambda step_mode: layer.SynapseFilter(step_mode=step_mode),
    "ActivationAwareIFNode": lambda step_mode: neuron.ActivationAwareIFNode(
        step_mode=step_mode
    ),
    "STBIFNode": lambda step_mode: STBIFNode(
        0.25, level=8, sym=True, step_mode=step_mode
    ),
    "CubaLIFNode": lambda step_mode: lava_exchange.CubaLIFNode(
        0.5, 0.5, step_mode=step_mode
    ),
    "_STASpikeEncoder": lambda step_mode: _STASpikeEncoder(
        torch.full((3,), 0.25), step_mode=step_mode
    ),
}


def _inputs(step_mode: str, batch_size: int) -> torch.Tensor:
    shape = (batch_size, 3) if step_mode == "s" else (2, batch_size, 3)
    return torch.rand(shape)


@pytest.mark.parametrize("step_mode", ["s", "m"])
@pytest.mark.parametrize("name", sorted(STATEFUL_MODULES))
def test_stateful_module_rejects_state_shape_change(name, step_mode):
    module = STATEFUL_MODULES[name](step_mode)
    module(_inputs(step_mode, 2))
    states = {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in module._memories.items()
    }

    with pytest.raises(ValueError, match="call reset_net"):
        module(_inputs(step_mode, 4))

    for key, value in states.items():
        current = module._memories[key]
        if isinstance(value, torch.Tensor):
            assert torch.equal(current, value)
        else:
            assert current == value


@pytest.mark.parametrize("step_mode", ["s", "m"])
@pytest.mark.parametrize("name", sorted(STATEFUL_MODULES))
def test_stateful_module_accepts_new_shape_after_reset(name, step_mode):
    module = STATEFUL_MODULES[name](step_mode)
    module(_inputs(step_mode, 2))
    functional.reset_net(module)

    output = module(_inputs(step_mode, 4))

    expected = (4, 3) if step_mode == "s" else (2, 4, 3)
    assert output.shape == expected


def test_sta_spike_encoder_converts_state_dtype_instead_of_resetting():
    encoder = _STASpikeEncoder(torch.full((3,), 0.25), step_mode="s")
    encoder(torch.full((2, 3), 0.1))
    mem = encoder.mem.clone()

    encoder(torch.zeros(2, 3, dtype=torch.float64))

    assert encoder.mem.dtype == torch.float64
    assert torch.allclose(encoder.mem, mem.double())

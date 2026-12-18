import torch

from spikingjelly.activation_based import functional, layer


def test_detach_net_detaches_delay_queue():
    delay = layer.Delay(delay_steps=1, step_mode="s")
    x = torch.tensor([2.0], requires_grad=True)
    delay(x.view(1, 1))
    functional.detach_net(delay)
    y = delay(torch.zeros(1, 1))
    weight = torch.tensor(1.0, requires_grad=True)
    (weight * y).sum().backward()
    assert y.item() == 2.0
    assert weight.grad.item() == 2.0
    assert x.requires_grad
    assert x.grad is None

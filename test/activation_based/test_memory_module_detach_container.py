import torch

from spikingjelly.activation_based import base, functional, layer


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


def test_detach_nested_containers_leaves_caller_tensors_untouched():
    class M(base.MemoryModule):
        def __init__(self):
            super().__init__()
            self.register_memory("a", [])
            self.register_memory("b", {})
            self.register_memory("c", ())

    m = M()
    x = torch.tensor([1.0], requires_grad=True)
    m.a = [x * 2, (x * 3, {"k": x * 4})]
    m.b = {"t": x * 5, "l": [x * 6]}
    m.c = (x * 7, [x * 8])
    m.detach()
    leaves = [
        m.a[0],
        m.a[1][0],
        m.a[1][1]["k"],
        m.b["t"],
        m.b["l"][0],
        m.c[0],
        m.c[1][0],
    ]
    assert all(not t.requires_grad for t in leaves)
    assert isinstance(m.a[1], tuple) and isinstance(m.c, tuple)
    assert x.requires_grad

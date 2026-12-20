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


def test_detach_keeps_namedtuple_and_defaultdict_memories():
    from collections import defaultdict, namedtuple

    State = namedtuple("State", ["voltage", "trace"])

    class M(base.MemoryModule):
        def __init__(self):
            super().__init__()
            self.register_memory("state", State(None, 0.0))
            self.register_memory("counts", defaultdict(float))

    m = M()
    x = torch.tensor([1.0], requires_grad=True)
    m.state = State(x * 2, 1.0)
    m.counts["seen"] = x * 3
    m.detach()
    assert isinstance(m.state, State) and not m.state.voltage.requires_grad
    assert isinstance(m.counts, defaultdict) and m.counts["unseen"] == 0.0
    assert not m.counts["seen"].requires_grad


def test_detach_keeps_tuple_subclass_with_positional_constructor():
    class Pair(tuple):
        def __new__(cls, a, b=None):
            return super().__new__(cls, (a, b))

    class M(base.MemoryModule):
        def __init__(self):
            super().__init__()
            self.register_memory("pair", None)

    m = M()
    x = torch.tensor([1.0], requires_grad=True)
    m.pair = Pair(x * 2, x * 3)
    m.detach()
    assert type(m.pair) is Pair
    assert not m.pair[0].requires_grad and not m.pair[1].requires_grad


def test_detach_handles_self_reference_shared_containers_and_tensor_keys():
    import time

    class M(base.MemoryModule):
        def __init__(self):
            super().__init__()
            self.register_memory("loop", None)
            self.register_memory("shared", None)
            self.register_memory("keyed", None)
            self.register_memory("stamp", None)
            self.register_memory("ring", None)

    m = M()
    x = torch.tensor([1.0], requires_grad=True)
    loop = [x * 2]
    loop.append(loop)
    inner = [x * 3]
    m.loop = loop
    m.shared = [inner, inner]
    key = x * 4
    m.keyed = {key: 1}
    stamp = time.gmtime(0)
    m.stamp = stamp
    holder = [x * 5]
    ring = (holder,)
    holder.append(ring)
    m.ring = ring
    m.detach()
    assert m.loop[1] is m.loop and not m.loop[0].requires_grad
    assert m.shared[0] is m.shared[1] and not m.shared[0][0].requires_grad
    assert not next(iter(m.keyed)).requires_grad and key.requires_grad
    assert m.stamp is stamp
    assert m.ring[0][1] is m.ring and not m.ring[0][0].requires_grad

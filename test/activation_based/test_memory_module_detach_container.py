import pytest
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


@pytest.mark.parametrize("view", [False, True])
def test_detach_leaves_caller_tensor_and_graph_intact(view):
    module = base.MemoryModule()
    module.register_memory("state", torch.zeros(1))
    x = torch.ones(1, requires_grad=True)
    value = x.view(1, 1) if view else x
    module.state = value

    module.detach()

    assert not module.state.requires_grad
    assert module.state.data_ptr() == value.data_ptr()
    value.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))


@pytest.mark.parametrize("invalid", [[], (), {}, [torch.ones(1)], object()])
def test_memory_rejects_unsupported_values_without_partial_updates(invalid):
    module = base.MemoryModule()
    with pytest.raises(TypeError, match="TensorQueue"):
        module.register_memory("state", invalid)
    assert not hasattr(module, "state")

    first, second = torch.tensor(1.0), torch.tensor(2.0)
    module.register_memory("first", first)
    module.register_memory("second", second)
    with pytest.raises(TypeError, match="TensorQueue"):
        module.second = invalid
    with pytest.raises(TypeError, match="TensorQueue"):
        module.set_reset_value("second", invalid)
    with pytest.raises(TypeError, match="TensorQueue"):
        base.load_memories(module, [torch.tensor(3.0), invalid])
    assert module.first is first and module.second is second
    module.reset()
    assert module.second.item() == 2.0


@pytest.mark.parametrize("initial", [None, 0, 0.0, torch.ones(1)])
def test_nonqueue_memory_rejects_queue_without_partial_updates(initial):
    module = base.MemoryModule()
    first = torch.ones(1)
    module.register_memory("first", first)
    module.register_memory("second", initial)
    queue = base.TensorQueue()
    with pytest.raises(TypeError, match="TensorQueue"):
        base.load_memories(module, [torch.zeros(1), queue])
    assert module.first is first and module.second is initial
    with pytest.raises(TypeError, match="TensorQueue"):
        module.second = queue
    with pytest.raises(TypeError, match="TensorQueue"):
        module.set_reset_value("second", queue)
    assert module.second is initial


@pytest.mark.parametrize("invalid", [{"previous": None}, base.TensorQueue()])
def test_functional_commit_rejects_invalid_memory(invalid):
    class InvalidUpdate(base.MemoryModule):
        def single_step_functional_forward(self, inputs, states):
            return inputs, (inputs[0], invalid)

    module = InvalidUpdate()
    original = torch.ones(1)
    module.register_memory("first", original)
    module.register_memory("second", None)
    with pytest.raises(TypeError, match="TensorQueue"):
        module(torch.zeros(1))
    assert module.first is original and module.second is None


@pytest.mark.parametrize("invalid", [torch.ones(1), [1], [[torch.ones(1)]]])
def test_local_functional_forward_rejects_invalid_queue(invalid):
    delay = layer.Delay(1)
    with pytest.raises(TypeError, match="TensorQueue"):
        delay.functional_forward((torch.zeros(1),), (invalid,))
    assert not delay.queue


def test_tensor_queue_checks_all_writes_before_mutating():
    x = torch.ones(1, requires_grad=True)
    with pytest.raises(TypeError, match="TensorQueue"):
        base.TensorQueue([x, [x]])
    queue = base.TensorQueue([x])
    with pytest.raises(TypeError):
        list.append(queue, [x])
    with pytest.raises(TypeError, match="TensorQueue"):
        queue.append([x])
    with pytest.raises(TypeError, match="TensorQueue"):
        queue.insert(0, {"x": x})
    with pytest.raises(TypeError, match="TensorQueue"):
        queue.extend(iter([x, (x,)]))
    with pytest.raises(TypeError, match="TensorQueue"):
        queue += [x, None]
    with pytest.raises(TypeError, match="TensorQueue"):
        queue[0] = [x]
    with pytest.raises(TypeError, match="TensorQueue"):
        queue[:] = [x, queue]
    assert len(queue) == 1 and queue[0] is x


def test_registered_queue_rejects_nested_state_on_restore_and_reset():
    x = torch.ones(1, requires_grad=True)
    module = base.MemoryModule()
    module.register_memory("history", base.TensorQueue([x]))
    for invalid in ([[x]], ({"x": x},), {"x": x}, x, None):
        with pytest.raises(TypeError, match="TensorQueue"):
            base.load_memories(module, [invalid])
        with pytest.raises(TypeError, match="TensorQueue"):
            module.history = invalid
        with pytest.raises(TypeError, match="TensorQueue"):
            module.set_reset_value("history", invalid)
    assert module.history[0] is x
    module.detach()
    assert x.requires_grad and not module.history[0].requires_grad
    module.reset()
    assert isinstance(module.history, base.TensorQueue)
    assert module.history[0].requires_grad and module.history[0] is not x

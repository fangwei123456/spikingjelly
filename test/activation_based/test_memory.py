import copy

import pytest
import torch
import torch.nn as nn

from spikingjelly.activation_based import base, functional, layer, neuron


def _create_test_model():
    net = nn.Sequential(
        layer.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
        neuron.IFNode(),
        layer.MaxPool2d(2, 2),
        layer.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
        neuron.IFNode(),
        layer.AdaptiveAvgPool2d((1, 1)),
        layer.Flatten(),
        layer.Linear(64, 10),
        neuron.IFNode(),
    )
    functional.set_step_mode(net, "m")
    return net


def test_multistep_memory_module_inherits_its_only_supported_mode():
    class Sequence(base.MemoryModule, base.MultiStepModule):
        def multi_step_functional_forward(self, inputs, states):
            return inputs, states

    x = torch.randn(3, 2)
    net = Sequence()
    torch.testing.assert_close(net(x), x)
    with pytest.raises(ValueError, match="step_mode"):
        functional.set_step_mode(net, "s")


def test_direct_assignment_and_set_step_mode_on_nested_modules():
    class Block(nn.Sequential, base.StepModule):
        pass

    class Schedule(nn.Sequential, base.StepModule):
        _set_step_mode_visits_children = False

    child = neuron.IFNode()
    schedule = Schedule(nn.Sequential(child))
    schedule._set_step_mode_visits_children = True  # Instance overrides are ignored.
    net = Block(schedule, neuron.IFNode())
    net.step_mode = "m"
    assert net.step_mode == "m"
    assert schedule.step_mode == net[1].step_mode == "s"

    functional.set_step_mode(net, "m")
    assert schedule.step_mode == net[1].step_mode == "m"
    assert child.step_mode == "s"
    child(torch.full((2,), 0.5, requires_grad=True))
    assert child.v.requires_grad
    functional.detach_net(net)
    assert not child.v.requires_grad
    functional.reset_net(net)
    assert child.v == 0.0


def test_named_memories():
    """Test named_memories function."""
    # Test with simple model
    net = _create_test_model()

    # Get named memories
    named_memory_list = list(base.named_memories(net))
    assert len(named_memory_list) == 3
    for name, _ in named_memory_list:
        assert isinstance(name, str)
        assert "v" in name


def test_named_memories_with_prefix():
    """Test named_memories function with prefix."""
    net = _create_test_model()

    # Test with prefix
    named_memory_list = list(base.named_memories(net, prefix="test_model"))

    # Check that all names start with the prefix
    for name, _ in named_memory_list:
        assert name.startswith("test_model.")


def test_named_memories_nested():
    """Test named_memories with nested modules."""

    # Create a nested model
    class NestedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer1 = neuron.IFNode()
            self.submodule = nn.Sequential(neuron.IFNode(), neuron.IFNode())
            self.layer2 = neuron.IFNode()

        def forward(self, x):
            x = self.layer1(x)
            x = self.submodule(x)
            x = self.layer2(x)
            return x

    model = NestedModel()
    functional.set_step_mode(model, "m")

    named_memory_list = list(base.named_memories(model))
    assert len(named_memory_list) == 4

    # Check nested naming
    names = [name for name, _ in named_memory_list]
    assert any("layer1" in name for name in names)
    assert any("submodule.0" in name for name in names)
    assert any("submodule.1" in name for name in names)
    assert any("layer2" in name for name in names)


def test_memories():
    """Test memories function."""
    net = _create_test_model()
    memory_gen = base.memories(net)
    memory_list = list(memory_gen)

    assert len(memory_list) == 3
    for memory in memory_list:
        assert memory == 0.0


def test_get_reset_value_reports_missing_reset_value():
    class StatefulModule(base.MemoryModule):
        def __init__(self):
            super().__init__()
            self.register_memory("state", 0)

        def single_step_forward(self, x):
            return x

    module = StatefulModule()
    del module._memories_rv["state"]

    with pytest.raises(KeyError, match="state has no reset value"):
        module.get_reset_value("state")


def test_extract_memories():
    """Test extract_memories function."""
    net = _create_test_model()
    memory_list = base.extract_memories(net)

    assert isinstance(memory_list, list)
    assert len(memory_list) == 3
    memory_gen_list = list(base.memories(net))
    assert len(memory_list) == len(memory_gen_list)
    for m1, m2 in zip(memory_list, memory_gen_list):
        assert m1 == m2


def test_load_memories():
    """Test load_memories function."""
    net = _create_test_model()
    original_memories = base.extract_memories(net)
    modified_memories = []
    for _ in original_memories:
        modified_memories.append(torch.tensor([42.0], dtype=torch.float32))
    base.load_memories(net, modified_memories)

    current_memories = base.extract_memories(net)
    for current, modified in zip(current_memories, modified_memories):
        assert torch.equal(current, modified)
        assert torch.all(current == 42.0)


def test_load_memories_length_mismatch():
    net = _create_test_model()
    original_memories = base.extract_memories(net)

    # Try to load with wrong number of memories
    with pytest.raises(ValueError, match="Memory length mismatch"):
        base.load_memories(net, original_memories[:-1])  # One less memory

    with pytest.raises(ValueError, match="Memory length mismatch"):
        base.load_memories(
            net, original_memories + [torch.randn(10)]
        )  # One extra memory


def test_to_functional_forward_stateless():
    """Test to_functional_forward with stateless module."""

    class StatelessModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(10, 5)
            self.act = nn.ReLU()

        def forward(self, x):
            return self.act(self.linear(x))

    module = StatelessModule()
    func_forward = base.to_functional_forward(module)
    x = torch.randn(3, 10)
    outputs, states = func_forward((x,), ())
    result2 = module(x)
    assert states == ()
    assert torch.equal(outputs[0], result2)


def test_to_functional_forward_stateful():
    """Test to_functional_forward with stateful module."""

    class StatefulModule(base.MemoryModule):
        def __init__(self):
            super().__init__()
            self.register_memory("counter", torch.tensor(0.0))
            self.linear = nn.Linear(10, 5)

        def single_step_forward(self, x):
            self.counter = self.counter + 1.0
            return self.linear(x)

    module = StatefulModule()
    func_forward = base.to_functional_forward(module)

    x = torch.randn(3, 10)
    initial_state = torch.tensor(0.0)
    outputs, new_states = func_forward((x,), (initial_state,))
    expected_output = module.linear(x)
    expected_state = initial_state + 1.0

    assert torch.equal(outputs[0], expected_output)
    assert torch.equal(new_states[0], expected_state)


def test_to_functional_forward_nested_stateful():
    """Test to_functional_forward with nested stateful modules."""

    # Create nested stateful model
    class InnerModule(base.MemoryModule):
        def __init__(self):
            super().__init__()
            self.register_memory("inner_counter", 0)

        def single_step_forward(self, x):
            self.inner_counter += 1
            return x

    class OuterModule(base.MemoryModule):
        def __init__(self):
            super().__init__()
            self.register_memory("outer_counter", torch.tensor(0.0))
            self.inner = nn.Sequential(InnerModule())

        def single_step_forward(self, x):
            self.outer_counter = self.outer_counter + 2.0
            return self.inner(x)

    module = OuterModule()
    func_forward = base.to_functional_forward(module)
    with pytest.raises(NotImplementedError):
        module.functional_forward((torch.ones(1),), (0.0, 0))
    assert module.inner[0].inner_counter == 0
    x = torch.randn(3, 10)
    outer_state = torch.tensor(5.0)
    inner_state = 3
    outputs, new_states = func_forward((x,), (outer_state, inner_state))

    assert torch.equal(outputs[0], x)
    assert torch.equal(new_states[0], outer_state + 2.0)
    assert new_states[1] == inner_state + 1


def test_to_functional_forward_state_restoration():
    """Test that to_functional_forward restores original state."""

    class StatefulModule(base.MemoryModule):
        def __init__(self):
            super().__init__()
            self.register_memory("state", torch.tensor(10.0))

        def single_step_forward(self, x):
            self.state = self.state + x.sum()
            return x

    module = StatefulModule()
    original_state = module.state.clone()
    func_forward = base.to_functional_forward(module)
    x = torch.randn(3, 10)
    func_forward((x,), (torch.tensor(5.0),))

    assert torch.equal(module.state, original_state)


def test_to_functional_forward_custom_fn():
    """Test to_functional_forward with custom function."""

    class TestModule(base.MemoryModule):
        def __init__(self):
            super().__init__()
            self.register_memory("state", torch.tensor(0.0))
            self.linear = nn.Linear(10, 5)

        def single_step_forward(self, x):
            self.state = self.state + 1.0
            return self.linear(x)

        def custom_forward(self, x):
            self.state = self.state + 2.0
            return self.linear(x) * 2

    module = TestModule()
    func_forward = base.to_functional_forward(module, module.custom_forward)
    x = torch.randn(3, 10)
    initial_state = torch.tensor(0.0)
    outputs, new_states = func_forward((x,), (initial_state,))

    assert torch.equal(outputs[0], module.linear(x) * 2)
    assert torch.equal(new_states[0], initial_state + 2.0)


def test_memory_module_functional_forward_is_pure_and_backs_regular_forward():
    x = torch.tensor(1.0)
    node = neuron.IFNode()
    initial_v = torch.zeros_like(x)
    outputs, updated_states = node.functional_forward((x,), (initial_v,))
    assert node.v == 0.0
    torch.testing.assert_close(node(x), outputs[0])
    torch.testing.assert_close(node.v, updated_states[0])


def test_memory_module_step_forwards_are_functional_backed():
    class FunctionalOnlyModule(base.MemoryModule):
        def __init__(self):
            super().__init__()
            self.register_memory("left", torch.tensor(2.0))
            self.register_memory("right", torch.tensor(5.0))

        def single_step_functional_forward(self, inputs, states, **kwargs):
            x, y = inputs
            increment = kwargs.get("increment", 1.0)
            left = states[0] + increment
            right = states[1] + increment
            return (x + y + left, x - y + right), (left, right)

    module = FunctionalOnlyModule()
    outputs = module.single_step_forward(
        torch.tensor(1.0), torch.tensor(3.0), increment=2.0
    )
    torch.testing.assert_close(outputs[0], torch.tensor(8.0))
    torch.testing.assert_close(outputs[1], torch.tensor(5.0))
    torch.testing.assert_close(module.left, torch.tensor(4.0))
    torch.testing.assert_close(module.right, torch.tensor(7.0))

    outputs = module.multi_step_forward(
        torch.tensor([1.0, 2.0]),
        torch.tensor([3.0, 4.0]),
        increment=3.0,
    )
    torch.testing.assert_close(outputs[0], torch.tensor([11.0, 16.0]))
    torch.testing.assert_close(outputs[1], torch.tensor([8.0, 11.0]))
    torch.testing.assert_close(module.left, torch.tensor(10.0))
    torch.testing.assert_close(module.right, torch.tensor(13.0))


def test_materialize_states_uses_single_step_shape_for_multistep_forward():
    class MaterializedStateModule(base.MemoryModule):
        def __init__(self):
            super().__init__()
            self.register_memory("state", None)
            self.step_mode = "m"

        def materialize_states(self, inputs, states, step_mode):
            x = inputs[0][0] if step_mode == "m" else inputs[0]
            return (torch.zeros_like(x),)

        def single_step_functional_forward(self, inputs, states, **kwargs):
            state = states[0] + inputs[0]
            return (state,), (state,)

    module = MaterializedStateModule()
    x_seq = torch.randn(4, 2, 3)

    module(x_seq)

    assert module.state.shape == x_seq.shape[1:]


def test_simple_base_node_forward_uses_charge_fire_reset_hooks():
    class SquareIFNode(neuron.SimpleBaseNode):
        def neuronal_charge(self, x):
            self.v = self.v + x.square()

    node = SquareIFNode(v_threshold=10.0)
    x_seq = torch.tensor([[1.0], [2.0], [1.0]])

    node.step_mode = "s"
    spike_steps = torch.stack([node(x) for x in x_seq])
    torch.testing.assert_close(spike_steps, torch.zeros_like(x_seq))
    torch.testing.assert_close(node.v, torch.tensor([6.0]))

    node.reset()
    node.step_mode = "m"
    spike_seq = node(x_seq)
    torch.testing.assert_close(spike_seq, torch.zeros_like(x_seq))
    torch.testing.assert_close(node.v, torch.tensor([6.0]))


@pytest.mark.parametrize(
    ("simple_factory", "production_factory"),
    [
        (neuron.SimpleIFNode, neuron.IFNode),
        (
            lambda **kwargs: neuron.SimpleLIFNode(tau=2.5, decay_input=False, **kwargs),
            lambda **kwargs: neuron.LIFNode(tau=2.5, decay_input=False, **kwargs),
        ),
    ],
)
@pytest.mark.parametrize("step_mode", ["s", "m"])
def test_simple_nodes_match_production_nodes(
    simple_factory, production_factory, step_mode
):
    simple = simple_factory(v_threshold=0.8, v_reset=0.0, step_mode=step_mode)
    production = production_factory(v_threshold=0.8, v_reset=0.0, step_mode=step_mode)
    x = torch.randn(4, 2, 3) if step_mode == "m" else torch.randn(2, 3)
    v = torch.randn_like(x[0] if step_mode == "m" else x)
    simple.v = v.clone()
    production.v = v.clone()

    torch.testing.assert_close(simple(x), production(x))
    torch.testing.assert_close(simple.v, production.v)


@pytest.mark.parametrize("mode", ["s", "m"])
@pytest.mark.parametrize("reset", [None, 0.25])
@pytest.mark.parametrize("detach", [False, True])
@pytest.mark.parametrize("node_type", [neuron.SimpleIFNode, neuron.SimpleLIFNode])
def test_simple_native_states_and_gradients(mode, reset, detach, node_type):
    options = (
        {"tau": 2.5, "decay_input": False} if node_type is neuron.SimpleLIFNode else {}
    )
    node = node_type(step_mode=mode, v_reset=reset, detach_reset=detach, **options)
    x = torch.tensor([[0.4, 1.2], [1.2, 0.4], [0.5, 0.5]], requires_grad=True)
    initial = torch.full_like(x[0] if mode == "m" else x, 0.25, requires_grad=True)
    (actual,), (final,) = node.functional_forward((x,), (initial,))
    assert node.v == 0.0
    node.v = initial
    expected = node(x)
    torch.testing.assert_close((actual, final), (expected, node.v))
    torch.testing.assert_close(
        torch.autograd.grad((actual + final).sum(), (x, initial)),
        torch.autograd.grad((expected + node.v).sum(), (x, initial)),
    )


def test_custom_simple_hooks_cannot_silently_inherit_wrong_transition():
    class SquareIF(neuron.SimpleIFNode):
        def neuronal_charge(self, x):
            self.v = self.v + x.square()

    node = SquareIF()
    with pytest.raises(NotImplementedError, match="single_step_functional_forward"):
        node.functional_forward((torch.ones(1),), (0.0,))
    assert node.v == 0.0


def test_to_functional_forward_converts_simple_node_without_mutating_it():
    class SquareIFNode(neuron.SimpleBaseNode):
        def neuronal_charge(self, x):
            self.v = self.v + x.square()

    node = SquareIFNode(v_threshold=2.0, v_reset=None, step_mode="m")
    node.v = torch.tensor([7.0])
    x_seq = torch.tensor([[0.5], [1.0], [0.5]])
    initial_v = torch.tensor([0.25])

    with pytest.raises(NotImplementedError):
        node.functional_forward((x_seq,), (initial_v,))

    functional_forward = base.to_functional_forward(node)
    outputs, updated_states = functional_forward((x_seq,), (initial_v,))

    torch.testing.assert_close(node.v, torch.tensor([7.0]))
    reference = SquareIFNode(v_threshold=2.0, v_reset=None, step_mode="m")
    reference.v = initial_v
    torch.testing.assert_close(outputs[0], reference(x_seq))
    torch.testing.assert_close(updated_states[0], reference.v)


def test_to_functional_forward_preserves_overridden_simple_forward():
    class NonSpikingLIFNode(neuron.SimpleLIFNode):
        def single_step_forward(self, x):
            self.neuronal_charge(x)
            return self.v

    node = NonSpikingLIFNode(tau=2.0, decay_input=True, step_mode="m")
    node.v = torch.tensor([4.0])
    x_seq = torch.tensor([[1.0], [2.0], [3.0]])
    initial_v = torch.tensor([0.0])

    outputs, states = base.to_functional_forward(node)((x_seq,), (initial_v,))

    reference = NonSpikingLIFNode(tau=2.0, decay_input=True, step_mode="m")
    reference.v = initial_v
    torch.testing.assert_close(outputs[0], reference(x_seq))
    torch.testing.assert_close(states[0], reference.v)
    torch.testing.assert_close(node.v, torch.tensor([4.0]))


@pytest.mark.parametrize("states", [(), (0.0, 0.0)])
@pytest.mark.parametrize("mode", ["s", "m"])
def test_functional_forward_checks_registered_state_count(mode, states):
    node = neuron.IFNode(step_mode=mode)
    x = torch.ones(2, 1)
    with pytest.raises(ValueError, match="expected 1 states"):
        node.functional_forward((x,), states)
    assert node.v == 0.0


def test_integer_voltage_materializes_like_float():
    node = neuron.IFNode()
    x = torch.full((1, 3), 0.625)
    torch.testing.assert_close(
        node.functional_forward((x,), (0,)), node.functional_forward((x,), (0.0,))
    )


def test_nested_missing_voltage_reports_the_invalid_slot():
    inner = layer.ElementWiseRecurrentContainer(neuron.IFNode(), torch.add)
    outer = layer.ElementWiseRecurrentContainer(inner, torch.add)
    with pytest.raises(TypeError, match="IFNode.*v"):
        outer.functional_forward((torch.ones(2),), (None, None, None))
    assert tuple(base.extract_memories(outer)) == (None, None, 0.0)


def test_functional_forward_rejects_incomplete_update():
    class MissingState(neuron.IFNode):
        def single_step_functional_forward(self, inputs, states):
            return inputs, ()

    with pytest.raises(ValueError, match="expected 1 states, but got 0"):
        MissingState().functional_forward((torch.ones(1),), (0.0,))


@pytest.mark.parametrize("flat", [True, False])
def test_explicit_forward_preserves_overrides_and_hooks(flat):
    class ScaledIF(neuron.IFNode):
        def forward(self, x):
            return 3 * super().forward(x)

    node = ScaledIF(store_v_seq=True)
    node(torch.tensor([0.25]))
    voltage, trace = node.v, node.v_seq
    net = nn.Sequential(node) if flat else node
    run = base.to_functional_forward(net)
    node.register_forward_pre_hook(lambda m, args: (args[0] + 0.25,))
    net.register_forward_hook(lambda m, args, out: out * 2)
    for _ in range(2):
        (out,), (v,) = run((torch.tensor([0.5]),), (0.375,))
        torch.testing.assert_close(out, torch.tensor([6.0]))
        torch.testing.assert_close(v, torch.zeros(1))
        assert node.v is voltage and node.v_seq is trace


def test_explicit_forward_uses_sequential_tuple_input():
    class Split(nn.Module):
        def forward(self, x):
            return x, x + 1

    class Combine(nn.Module):
        def forward(self, pair):
            return pair[0] + pair[1]

    net = nn.Sequential(Split(), Combine(), neuron.IFNode())
    x = torch.tensor([0.25])
    (out,), states = base.to_functional_forward(net)((x,), (0.0,))
    torch.testing.assert_close(out, net(x))
    torch.testing.assert_close(states, (net[-1].v,))


@pytest.mark.parametrize("same_parent", [True, False])
def test_explicit_forward_rejects_aliased_state_owners(same_parent):
    shared = neuron.IFNode()
    left = shared if same_parent else nn.Sequential(shared)
    net = nn.Sequential(nn.Sequential(neuron.IFNode()), left, shared)
    for operation in (
        lambda: list(base.named_memories(net)),
        lambda: base.extract_memories(net),
        lambda: base.load_memories(net, [1.0, 1.0]),
        lambda: base.to_functional_forward(net),
    ):
        with pytest.raises(ValueError, match="1.*2.*share"):
            operation()
    assert net[0][0].v == shared.v == 0.0
    functional.reset_net(net)


def test_explicit_forward_accepts_shared_parameters_and_stateless_layers():
    a, b = nn.Linear(2, 2), nn.Linear(2, 2)
    b.weight = a.weight
    activation = nn.ReLU()
    net = nn.Sequential(a, activation, neuron.IFNode(), b, activation, neuron.IFNode())
    x = torch.randn(3, 2)
    (out,), states = base.to_functional_forward(net)((x,), (0.0, 0.0))
    torch.testing.assert_close(out, net(x))
    torch.testing.assert_close(states, tuple(base.extract_memories(net)))


@pytest.mark.parametrize(
    "container_factory",
    [
        layer.MultiStepContainer,
        lambda cell: layer.StepModeContainer(True, "m", cell),
    ],
    ids=["multi_step", "step_mode"],
)
def test_to_functional_forward_preserves_temporal_container_forward(
    container_factory,
):
    module = container_factory(neuron.LIFNode(tau=2.0, decay_input=True, step_mode="s"))
    x = torch.full((2, 1, 2), 1.5)
    initial_states = tuple(base.extract_memories(module))

    outputs, states = base.to_functional_forward(module)((x,), initial_states)
    assert tuple(base.extract_memories(module)) == initial_states
    expected = module(x)

    torch.testing.assert_close(outputs[0], expected)
    torch.testing.assert_close(states[0], base.extract_memories(module)[0])


def test_to_functional_forward_multiple_inputs_states_outputs_and_kwargs():
    class Accumulator(base.MemoryModule):
        def __init__(self):
            super().__init__()
            self.register_memory("left", torch.tensor(10.0))
            self.register_memory("right", torch.tensor(20.0))

        def single_step_forward(self, x, y, *, scale=1.0):
            self.left = self.left + x * scale
            self.right = self.right + y * scale
            return self.left, self.right

    module = Accumulator()
    functional_forward = base.to_functional_forward(module)
    outputs, states = functional_forward(
        (torch.tensor(2.0), torch.tensor(3.0)),
        (torch.tensor(1.0), torch.tensor(4.0)),
        scale=2.0,
    )

    torch.testing.assert_close(outputs[0], torch.tensor(5.0))
    torch.testing.assert_close(outputs[1], torch.tensor(10.0))
    torch.testing.assert_close(states[0], torch.tensor(5.0))
    torch.testing.assert_close(states[1], torch.tensor(10.0))
    torch.testing.assert_close(module.left, torch.tensor(10.0))
    torch.testing.assert_close(module.right, torch.tensor(20.0))


def test_to_functional_forward_restores_state_after_error():
    class FailingModule(base.MemoryModule):
        def __init__(self):
            super().__init__()
            self.register_memory("state", torch.tensor(7.0))
            self.register_memory("history", base.TensorQueue())

        def single_step_forward(self, x):
            self.state = self.state + x
            self.history.append(x)
            raise RuntimeError("expected failure")

    module = FailingModule()
    history = module.history
    functional_forward = base.to_functional_forward(module)

    with pytest.raises(RuntimeError, match="expected failure"):
        functional_forward((torch.tensor(1.0),), (torch.tensor(3.0), []))

    torch.testing.assert_close(module.state, torch.tensor(7.0))
    assert module.history is history and not history


def test_apply_moves_tensor_reset_values_dtype():
    """.half()/.double() must move tensor reset values too, so a later
    reset() restores the state in the module's current dtype rather than
    the dtype the reset value had when it was registered."""

    class Node(base.MemoryModule):
        def __init__(self):
            super().__init__()
            self.register_memory("s", torch.zeros(4))

        def single_step_forward(self, x):
            self.s = self.s + x
            return self.s

    net = Node().double()
    net.reset()
    assert net.s.dtype == torch.float64

    net = Node()
    net.set_reset_value("s", torch.zeros(4))
    net.half()
    net.reset()
    assert net.s.dtype == torch.float16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_apply_moves_tensor_reset_values_device():
    class Node(base.MemoryModule):
        def __init__(self):
            super().__init__()
            self.register_memory("s", torch.zeros(4))

        def single_step_forward(self, x):
            self.s = self.s + x
            return self.s

    net = Node().cuda()
    net.reset()
    assert net.s.is_cuda
    net(torch.ones(4, device="cuda"))  # no cross-device RuntimeError


@pytest.fixture(
    params=[
        lambda: layer.Delay(2),
        lambda: neuron.MaskedPSN(k=3, T=4, lambda_init=1.0),
        lambda: neuron.SlidingPSN(k=3),
    ],
    ids=["delay", "masked_psn", "sliding_psn"],
)
def queue_module(request):
    return request.param()


def test_queue_functional_states_and_gradients_match_managed_steps(queue_module):
    x = torch.randn(4, 2, 3, requires_grad=True)
    forward = base.to_functional_forward(queue_module)
    states = tuple(base.extract_memories(queue_module))
    assert isinstance(queue_module.queue, base.TensorQueue)
    assert type(states[-1]) is list and not states[-1]
    outputs = []
    for step in x:
        (output,), states = forward((step,), states)
        assert type(states[-1]) is list
        outputs.append(output)
    assert not queue_module.queue

    expected = torch.stack(outputs)
    actual = torch.stack([queue_module(step) for step in x])
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(tuple(base.extract_memories(queue_module)), states)
    inputs = (x, *queue_module.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), inputs),
        torch.autograd.grad(expected.sum(), inputs),
    )


def test_queue_conversion_and_detach_preserve_caller_graph(queue_module):
    x = torch.randn(2, 3, requires_grad=True)
    queue_module(x)
    queue_module(x * 2)
    history = tuple(queue_module.queue)
    queue_module.double()
    converted = tuple(queue_module.queue)
    for actual, original in zip(converted, history, strict=True):
        torch.testing.assert_close(actual, original.double())
        assert actual.requires_grad

    functional.detach_net(queue_module)
    for actual, original in zip(queue_module.queue, converted, strict=True):
        torch.testing.assert_close(actual, original)
        assert original.requires_grad and not actual.requires_grad
    current = torch.randn_like(x, dtype=torch.float64, requires_grad=True)
    output = queue_module(current)
    (output * current).sum().backward()
    assert x.grad is None
    (grad,) = torch.autograd.grad(converted[1].sum(), x)
    torch.testing.assert_close(grad, torch.full_like(x, 2))

    queue_module.to("meta")
    assert queue_module.queue and all(item.is_meta for item in queue_module.queue)
    functional.reset_net(queue_module)
    assert not queue_module.queue


def test_multi_step_advances_delay_and_sliding_psn_queues(queue_module):
    first = torch.randn(2, 3)
    queue_module(first)
    queue = queue_module.queue
    states = tuple(base.extract_memories(queue_module))
    x = torch.randn(4, 2, 3)
    queue_module.step_mode = "m"
    (expected,), updated = queue_module.functional_forward((x,), states)
    assert type(updated[-1]) is list and updated[-1] is not states[-1]
    torch.testing.assert_close(queue_module(x), expected)
    torch.testing.assert_close(tuple(base.extract_memories(queue_module)), updated)
    if isinstance(queue_module, layer.Delay):
        torch.testing.assert_close(updated[-1], tuple(x[-queue_module.delay_steps :]))
    elif isinstance(queue_module, neuron.SlidingPSN):
        torch.testing.assert_close(updated[-1], list(x[-queue_module.k :].flatten(1)))
        queue_module.reset()
        queue_module.step_mode = "s"
        steps = [queue_module(step) for step in (first, *x)]
        torch.testing.assert_close(expected, torch.stack(steps[1:]))
    else:
        assert queue_module.queue is queue
        torch.testing.assert_close(updated, states)
        assert updated[-1][0] is states[-1][0]


def test_queue_replication_and_reset_values_are_independent():
    module = layer.Delay(1)
    x = torch.randn(2, requires_grad=True)
    module(x * 2)
    replica = module._replicate_for_data_parallel()
    replica(torch.zeros_like(x)).sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 2))
    torch.testing.assert_close(module.queue[0], x * 2)
    replica.get_reset_value("queue").append(torch.ones_like(x))
    module.reset()
    assert not module.queue

    module.set_reset_value("queue", base.TensorQueue([x]))
    module.double().reset()
    assert module.queue[0].is_leaf and module.queue[0].requires_grad
    torch.testing.assert_close(module.queue[0], x.double())


def test_deepcopy_of_live_queue_clones_shared_tensors_once():
    module = layer.Delay(2)
    x = torch.ones(2, requires_grad=True)
    history = x * 2
    module(history)
    module(history)
    other = copy.deepcopy(module)
    assert other.queue[0] is other.queue[1]
    other.queue[0].sum().backward()
    assert x.grad is None
    other.queue[0].detach().zero_()
    torch.testing.assert_close(module.queue[0], x * 2)


def test_loading_delay_queue_isolates_explicit_state():
    module = layer.Delay(1)
    previous, current = torch.randn(2, 3)
    forward = base.to_functional_forward(module, fn=module.forward)
    _, (supplied,) = forward((previous,), ([],))
    assert not module.queue
    (output,), (updated,) = forward((current,), (supplied,))
    assert output is previous and updated[0] is current
    assert not module.queue
    base.load_memories(module, [supplied])
    states = base.extract_memories(module)
    module.reset()
    assert not module.queue
    base.load_memories(module, states)
    assert supplied[0] is states[0][0] is module.queue[0] is previous
    module.step_mode = "m"
    torch.testing.assert_close(module(current[None])[0], previous)
    assert states[0][0] is previous
    module.double()
    assert module.queue[0].dtype == torch.float64


def test_loading_queues_copies_containers_and_preserves_tensor_history():
    class History(base.TensorQueue):
        pass

    module = base.MemoryModule()
    module.register_memory("queue", base.TensorQueue())
    module.register_memory("other", base.TensorQueue())
    x = torch.ones(2, requires_grad=True)
    history = x * 2
    supplied = [History([history]), base.TensorQueue([history])]
    base.load_memories(module, supplied)
    for queue in supplied:
        queue.clear()
    assert module.queue[0] is module.other[0] is history
    module.other[0].sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 2))


def test_delay_snapshots_keep_tensor_references_and_isolate_list_updates():
    source, target = layer.Delay(1), layer.Delay(1)
    x = torch.tensor([2.0], requires_grad=True)
    z = torch.tensor([5.0], requires_grad=True)
    source(x)
    saved = base.extract_memories(source)
    assert type(saved[0]) is list and saved[0][0] is x
    base.load_memories(target, saved)
    source(z)
    assert saved[0][0] is x
    saved[0].clear()
    assert source.queue[0] is z and target.queue[0] is x
    target(z).sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))

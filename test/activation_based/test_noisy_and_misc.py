import copy

import pytest
import torch

from spikingjelly.activation_based import functional, layer, neuron, quantize
from spikingjelly.activation_based.functional.misc import (
    delay,
    first_spike_index,
    redundant_one_hot,
)
from spikingjelly.activation_based.layer.container import StepModeContainer
from spikingjelly.activation_based.layer.dropout import Dropout
from spikingjelly.activation_based.neuron.inter_layer_connection import (
    ILCCUBALIFNode,
    ILCIFNode,
    ILCLIFNode,
)
from spikingjelly.activation_based.neuron.lif_variants import (
    CUBALIFNode,
    GatedLIFNode,
    KLIFNode,
)
from spikingjelly.activation_based.neuron.noisy import (
    NoisyCUBALIFNode,
    NoisyILCCUBALIFNode,
    NoisyNonSpikingIFNode,
)


def test_loaded_zero_noise_uses_the_same_cubalif_dynamics_as_evaluation():
    training_node = NoisyCUBALIFNode(num_node=3, is_training=True, T=4)
    evaluation_node = NoisyCUBALIFNode(num_node=3, is_training=False, T=4)
    training_node.load_colored_noise(torch.zeros(2, 4, 6))
    x = torch.randn(4, 2, 3)

    torch.testing.assert_close(training_node(x.clone()), evaluation_node(x.clone()))


def test_zero_recurrent_connection_reduces_ilc_node_to_cubalif_node():
    ilc = NoisyILCCUBALIFNode(
        act_dim=2,
        dec_pop_dim=3,
        is_training=False,
        T=4,
    )
    plain = NoisyCUBALIFNode(num_node=6, is_training=False, T=4, v_threshold=1.0)
    with torch.no_grad():
        ilc.conn.weight.zero_()
        ilc.conn.bias.zero_()
    x = torch.randn(4, 2, 6)

    torch.testing.assert_close(ilc(x.clone()), plain(x.clone()))


def test_ilc_recurrence_does_not_modify_input_sequence():
    node = NoisyILCCUBALIFNode(
        act_dim=1,
        dec_pop_dim=1,
        c_decay=0.0,
        v_decay=0.0,
        is_training=False,
        T=2,
        v_threshold=0.5,
    )
    with torch.no_grad():
        node.conn.weight.fill_(2.0)
        node.conn.bias.zero_()
    x = torch.tensor([[[1.0]], [[0.0]]])
    original = x.clone()

    torch.testing.assert_close(node(x), torch.ones_like(x))
    assert torch.equal(x, original)


@pytest.mark.parametrize("node_type", [ILCIFNode, ILCLIFNode, ILCCUBALIFNode])
def test_ilc_node_recurrence_does_not_modify_input_sequence(node_type):
    node = node_type(act_dim=1, dec_pop_dim=1, v_threshold=0.5)
    with torch.no_grad():
        node.conn.weight.fill_(2.0)
        node.conn.bias.zero_()
    x = torch.tensor([[[1.0]], [[0.0]]])
    original = x.clone()

    torch.testing.assert_close(node(x), torch.ones_like(x))
    assert torch.equal(x, original)
    torch.testing.assert_close(node(x), torch.ones_like(x))


@pytest.mark.parametrize("node_type", [ILCIFNode, ILCLIFNode, ILCCUBALIFNode])
def test_ilc_node_accepts_a_differentiable_leaf_input(node_type):
    node = node_type(act_dim=2, dec_pop_dim=3)
    x = torch.rand(4, 5, 6, requires_grad=True)

    expected = node(x.detach().clone())
    actual = node(x)
    actual.sum().backward()

    torch.testing.assert_close(actual, expected)
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_nonspiking_max_abs_decode_selects_the_largest_magnitude_membrane():
    node = NoisyNonSpikingIFNode(
        num_node=1, is_training=False, T=3, decode="max-abs-mem"
    )
    x = torch.tensor([[[-2.0]], [[3.0]], [[-5.0]]])

    torch.testing.assert_close(node(x), torch.tensor([[-4.0]]))


def test_nonspiking_last_mem_decode_returns_the_last_membrane_potential():
    x = torch.randn(4, 2, 3)

    lif = neuron.NonSpikingLIFNode(tau=2.0, decode="last-mem")
    sequence = neuron.NonSpikingLIFNode(tau=2.0, decode=None)(x)
    torch.testing.assert_close(lif(x), sequence[-1])

    noisy = NoisyNonSpikingIFNode(num_node=3, is_training=False, T=4, decode="last-mem")
    noisy_sequence = NoisyNonSpikingIFNode(
        num_node=3, is_training=False, T=4, decode=None
    )(x)
    torch.testing.assert_close(noisy(x), noisy_sequence[-1])


def test_nonspiking_none_decode_returns_the_whole_membrane_potential_sequence():
    x = torch.randn(4, 2, 3)

    for node in (
        neuron.NonSpikingLIFNode(tau=2.0, decode=None),
        NoisyNonSpikingIFNode(num_node=3, is_training=False, T=4, decode=None),
    ):
        out = node(x)
        assert isinstance(out, list) and len(out) == 4


@pytest.mark.parametrize(
    "make_node",
    [
        lambda decode: neuron.NonSpikingLIFNode(tau=2.0, decode=decode),
        lambda decode: NoisyNonSpikingIFNode(num_node=3, T=4, decode=decode),
    ],
)
@pytest.mark.parametrize("decode", ["last_mem", "last-me"])
def test_nonspiking_unknown_decode_raises(make_node, decode):
    with pytest.raises(ValueError, match="decode must be None or one of"):
        make_node(decode)


def test_neuron_parameters_keep_float32_when_default_dtype_changes():
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        nodes = [GatedLIFNode(T=3), NoisyNonSpikingIFNode(num_node=2, T=3)]
    finally:
        torch.set_default_dtype(default_dtype)

    assert all(
        parameter.dtype == torch.float32
        for node in nodes
        for parameter in node.parameters()
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_gated_lif_output_and_state_follow_the_input_dtype(dtype):
    node = GatedLIFNode(T=3, inplane=2).to(dtype)
    x_seq = torch.rand(3, 2, 2, 4, 4, dtype=dtype)

    out = node(x_seq)

    assert out.dtype == dtype
    assert node.v.dtype == dtype


@pytest.mark.parametrize("steps", [0, 2, 4])
def test_gated_lif_rejects_a_sequence_length_different_from_t(steps):
    node = GatedLIFNode(T=3, inplane=2)
    x_seq = torch.rand(steps, 2, 2)
    pattern = f"T=3.*{steps}"

    with pytest.raises(ValueError, match=pattern):
        node(x_seq)
    with pytest.raises(ValueError, match=pattern):
        node.functional_forward((x_seq,), (0.0, 0.0))
    with pytest.raises(ValueError, match=pattern):
        node.multi_step_functional_forward((x_seq,), (torch.zeros(2, 2), 0.0))


@pytest.mark.parametrize("node_type", [NoisyCUBALIFNode, NoisyNonSpikingIFNode])
@pytest.mark.parametrize("steps", [0, 3])
def test_noisy_nodes_reject_sequences_shorter_than_t(node_type, steps):
    node = node_type(num_node=3, is_training=False, T=4)

    with pytest.raises(ValueError, match=f"T=4.*{steps}"):
        node(torch.randn(steps, 2, 3))


@pytest.mark.parametrize("spatial_shape", [(), (5,)])
@pytest.mark.parametrize("channel_wise", [False, True])
def test_gated_lif_layout_matches_image_sequence_values_and_gradients(
    spatial_shape, channel_wise
):
    node = GatedLIFNode(T=3, inplane=4 if channel_wise else None)
    image_node = copy.deepcopy(node)
    x = torch.randn(
        3,
        2,
        4,
        *spatial_shape,
        dtype=torch.float32,
        generator=torch.Generator().manual_seed(0),
    ).requires_grad_()
    # The image path represents the same independent neurons.
    image_x = x.detach().reshape(3, 2, 4, -1, 1).clone().requires_grad_()

    result = node(x)
    reference = image_node(image_x)

    assert result.shape == x.shape
    assert node.v.shape == node.u.shape == x.shape[1:]
    torch.testing.assert_close(result, reference.reshape_as(x))
    torch.testing.assert_close(node.v, image_node.v.reshape_as(node.v))
    torch.testing.assert_close(node.u, image_node.u.reshape_as(node.u))

    (result.square().mean() + node.v.square().mean()).backward()
    (reference.square().mean() + image_node.v.square().mean()).backward()
    torch.testing.assert_close(x.grad, image_x.grad.reshape_as(x))
    for parameter, image_parameter in zip(node.parameters(), image_node.parameters()):
        assert parameter.grad is not None
        torch.testing.assert_close(parameter.grad, image_parameter.grad)


def test_vectorized_misc_helpers_preserve_values_and_gradients():
    labels = torch.tensor([0, 2])
    torch.testing.assert_close(
        redundant_one_hot(labels, num_classes=3, n=2),
        torch.tensor(
            [
                [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
            ]
        ),
    )

    spikes = torch.tensor([[0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    assert torch.equal(
        first_spike_index(spikes),
        torch.tensor([[False, True, False, False], [False, False, False, False]]),
    )

    x = torch.arange(6.0).view(3, 2).requires_grad_()
    shifted = delay(x, 1)
    torch.testing.assert_close(
        shifted, torch.tensor([[0.0, 0.0], [0.0, 1.0], [2.0, 3.0]])
    )
    shifted.sum().backward()
    torch.testing.assert_close(
        x.grad, torch.tensor([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
    )
    torch.testing.assert_close(delay(x.detach(), 0), x.detach())
    torch.testing.assert_close(delay(x.detach(), 4), torch.zeros_like(x))


def test_dropout_reuses_one_mask_across_time_until_reset():
    torch.manual_seed(1)
    dropout = Dropout(p=0.5, step_mode="m")
    x = torch.ones(4, 3, 5)

    output = dropout(x)
    for t in range(1, x.shape[0]):
        torch.testing.assert_close(output[t], output[0])
    dropout.reset()
    assert dropout.mask is None


def test_step_mode_container_constructs_and_flattens_stateless_sequences():
    inner = StepModeContainer(False, "s", torch.nn.Linear(3, 2))
    container = StepModeContainer(False, "s", inner)
    functional.set_step_mode(container, "m")
    x = torch.randn(4, 5, 3)

    assert inner.step_mode == "s"
    torch.testing.assert_close(
        container(x),
        inner[0](x.flatten(0, 1)).view(4, 5, 2),
    )


def test_fixed_rank_wrappers_reject_single_step_inputs_in_multi_step_mode():
    wrappers = [
        (layer.Conv1d(2, 2, 1, step_mode="m"), (2, 2, 4)),
        (layer.Conv2d(2, 2, 1, step_mode="m"), (2, 2, 4, 4)),
        (layer.Conv3d(2, 2, 1, step_mode="m"), (2, 2, 4, 4, 4)),
        (layer.ConvTranspose1d(2, 2, 1, step_mode="m"), (2, 2, 4)),
        (layer.ConvTranspose2d(2, 2, 1, step_mode="m"), (2, 2, 4, 4)),
        (layer.ConvTranspose3d(2, 2, 1, step_mode="m"), (2, 2, 4, 4, 4)),
        (layer.MaxPool1d(1, step_mode="m"), (2, 2, 4)),
        (layer.MaxPool2d(1, step_mode="m"), (2, 2, 4, 4)),
        (layer.MaxPool3d(1, step_mode="m"), (2, 2, 4, 4, 4)),
        (layer.AvgPool1d(1, step_mode="m"), (2, 2, 4)),
        (layer.AvgPool2d(1, step_mode="m"), (2, 2, 4, 4)),
        (layer.AvgPool3d(1, step_mode="m"), (2, 2, 4, 4, 4)),
        (layer.AdaptiveAvgPool1d(1, step_mode="m"), (2, 2, 4)),
        (layer.AdaptiveAvgPool2d(1, step_mode="m"), (2, 2, 4, 4)),
        (layer.AdaptiveAvgPool3d(1, step_mode="m"), (2, 2, 4, 4, 4)),
        (layer.WSConv2d(2, 2, 1, step_mode="m"), (2, 2, 4, 4)),
    ]

    for wrapper, shape in wrappers:
        with pytest.raises(ValueError, match=r"expected x with shape \[T, N, C"):
            wrapper(torch.randn(shape))


def test_multi_step_max_pool_with_indices_matches_per_timestep_reference():
    torch.manual_seed(0)
    pool = layer.MaxPool2d(2, return_indices=True, step_mode="m")
    reference = torch.nn.MaxPool2d(2, return_indices=True)
    x = torch.randn(3, 2, 1, 4, 4)

    pooled, indices = pool(x)
    expected = [reference(x[t]) for t in range(x.shape[0])]

    assert pooled.shape == (3, 2, 1, 2, 2)
    assert indices.shape == (3, 2, 1, 2, 2)
    torch.testing.assert_close(pooled, torch.stack([values for values, _ in expected]))
    assert torch.equal(indices, torch.stack([index for _, index in expected]))


def test_multi_step_max_unpool2d_matches_per_timestep_reference():
    torch.manual_seed(0)
    pool = layer.MaxPool2d(2, return_indices=True, step_mode="m")
    unpool = layer.MaxUnpool2d(2, step_mode="m")
    reference = torch.nn.MaxUnpool2d(2)
    x = torch.randn(3, 2, 1, 4, 4, requires_grad=True)

    pooled, indices = pool(x)
    restored = unpool(pooled, indices)
    expected = torch.stack(
        [reference(pooled[t], indices[t]) for t in range(x.shape[0])]
    )

    assert torch.equal(restored, expected)
    assert torch.equal(unpool(pooled, indices, output_size=(4, 4)), expected)
    full_output_size = (x.shape[0] * x.shape[1], *x.shape[2:])
    assert torch.equal(unpool(pooled, indices, output_size=full_output_size), expected)

    restored.sum().backward()
    assert x.grad is not None
    assert x.grad.shape == x.shape


def test_multi_step_max_unpool1d_and_3d_match_per_timestep_reference():
    torch.manual_seed(0)
    cases = [
        (layer.MaxPool1d, layer.MaxUnpool1d, torch.nn.MaxUnpool1d, (2, 2, 1, 4)),
        (layer.MaxPool3d, layer.MaxUnpool3d, torch.nn.MaxUnpool3d, (2, 2, 1, 4, 4, 4)),
    ]
    for pool_cls, unpool_cls, reference_cls, shape in cases:
        pool = pool_cls(2, return_indices=True, step_mode="m")
        unpool = unpool_cls(2, step_mode="m")
        reference = reference_cls(2)
        x = torch.randn(shape)

        pooled, indices = pool(x)
        expected = torch.stack(
            [reference(pooled[t], indices[t]) for t in range(shape[0])]
        )

        assert torch.equal(unpool(pooled, indices), expected)


def test_single_step_max_unpool_matches_torch_module():
    torch.manual_seed(0)
    x = torch.randn(2, 1, 4, 4)
    pooled, indices = torch.nn.MaxPool2d(2, return_indices=True)(x)

    wrapper = layer.MaxUnpool2d(2)
    assert wrapper.step_mode == "s"
    assert "step_mode=s" in repr(wrapper)
    assert torch.equal(
        wrapper(pooled, indices), torch.nn.MaxUnpool2d(2)(pooled, indices)
    )
    assert torch.equal(
        wrapper(pooled, indices, output_size=(4, 4)),
        torch.nn.MaxUnpool2d(2)(pooled, indices, output_size=(4, 4)),
    )


def test_multi_step_max_unpool_rejects_bad_ranks_and_mismatched_indices():
    unpools = [
        (layer.MaxUnpool1d(1, step_mode="m"), (2, 2, 4)),
        (layer.MaxUnpool2d(1, step_mode="m"), (2, 2, 4, 4)),
        (layer.MaxUnpool3d(1, step_mode="m"), (2, 2, 4, 4, 4)),
    ]
    for wrapper, shape in unpools:
        with pytest.raises(ValueError, match=r"expected x with shape \[T, N, C"):
            wrapper(torch.randn(shape), torch.zeros(shape, dtype=torch.int64))

    unpool = layer.MaxUnpool2d(1, step_mode="m")
    with pytest.raises(ValueError, match="indices with the same shape"):
        unpool(
            torch.randn(2, 2, 1, 4, 4),
            torch.zeros(2, 2, 1, 2, 2, dtype=torch.int64),
        )


def test_quantizers_keep_their_straight_through_gradients():
    x = torch.tensor([-0.1, 0.26, 0.74, 1.1], requires_grad=True)
    step_output = quantize.step_quantize(x, 0.25)
    bit_output = quantize.k_bit_quantize(x.clamp(0, 1), 2)

    torch.testing.assert_close(step_output, torch.tensor([0.0, 0.25, 0.75, 1.0]))
    torch.testing.assert_close(
        bit_output,
        torch.tensor([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]),
    )
    (step_output.sum() + bit_output.sum()).backward()
    torch.testing.assert_close(x.grad, torch.tensor([1.0, 2.0, 2.0, 1.0]))


@pytest.mark.parametrize(
    ("dtype", "value"),
    [
        (torch.float32, 256.0),
        (torch.float16, 1.0),
        (torch.bfloat16, 1.0),
    ],
)
def test_clamp_by_linear_maps_constant_input_to_zero(dtype, value):
    x = torch.full((3,), value, dtype=dtype)

    assert torch.equal(quantize.clamp_by_linear(x), torch.zeros_like(x))


def test_clamp_by_linear_does_not_overflow_small_integers():
    x = torch.tensor([-128, -127, 0, 127], dtype=torch.int8)

    torch.testing.assert_close(
        quantize.clamp_by_linear(x), quantize.clamp_by_linear(x.float())
    )


def test_multi_level_spike_count_quantizer_uses_windowed_gradient():
    x = torch.tensor([[-0.25, 0.5, 4.25]], requires_grad=True)

    y = quantize.multi_level_spike_count(x, max_spike_count=4)
    y.sum().backward()

    assert torch.equal(y.detach(), torch.tensor([[0.0, 0.0, 4.0]]))
    torch.testing.assert_close(x.grad, torch.tensor([[0.0, 1.0, 0.0]]))

    x.grad = None
    y = quantize.multi_level_spike_count(
        x,
        max_spike_count=4,
        grad_window=(-0.5, 4.5),
    )
    y.sum().backward()

    torch.testing.assert_close(x.grad, torch.tensor([[1.0, 1.0, 1.0]]))


def test_cubalif_inherited_multi_step_matches_repeated_single_steps():
    multi_step_node = CUBALIFNode()
    single_step_node = CUBALIFNode()
    x_seq = torch.randn(5, 2, 3)

    multi_step_output = multi_step_node.multi_step_forward(x_seq)
    single_step_output = torch.stack(
        [single_step_node.single_step_forward(x) for x in x_seq]
    )

    torch.testing.assert_close(multi_step_output, single_step_output)
    torch.testing.assert_close(multi_step_node.v, single_step_node.v)
    torch.testing.assert_close(multi_step_node.c, single_step_node.c)


def test_klif_scaled_reset_matches_documented_equations():
    v_charged = torch.tensor([0.5, 1.5])

    soft_reset = KLIFNode(scale_reset=True, decay_input=False, v_reset=None)
    with torch.no_grad():
        soft_reset.k.fill_(2.0)
    _, soft_states = soft_reset.single_step_functional_forward(
        (v_charged / soft_reset.k,), (torch.zeros(2),)
    )
    torch.testing.assert_close(soft_states[0], torch.tensor([0.25, 0.25]))

    hard_reset = KLIFNode(scale_reset=True, decay_input=False, v_reset=0.1)
    with torch.no_grad():
        hard_reset.k.fill_(2.0)
    initial_v = torch.full((2,), hard_reset.v_reset)
    _, hard_states = hard_reset.single_step_functional_forward(
        (v_charged / hard_reset.k - initial_v,), (initial_v,)
    )
    torch.testing.assert_close(hard_states[0], torch.tensor([0.25, 0.1]))

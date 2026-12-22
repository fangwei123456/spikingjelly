import copy
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from spikingjelly.activation_based import (
    base,
    functional,
    layer,
    neuron,
    surrogate,
)
from spikingjelly.activation_based.model.masnn import MASNN, AttMSResNet
from spikingjelly.activation_based.model.maxformer import MaxFormer, maxformer_cifar
from spikingjelly.activation_based.model.ms_resnet import MaxResNet, MSResNet
from spikingjelly.activation_based.model.qkformer import QKFormer
from spikingjelly.activation_based.model.spike_dhs import SpikeDHS
from spikingjelly.activation_based.model.spike_driven_transformer import (
    SpikeDrivenTransformer,
)
from spikingjelly.activation_based.model.spikformer import Spikformer
from spikingjelly.activation_based.model import spiking_vggws_ottt


def _train_step(model):
    model.train()
    output = model(torch.randn(2, 3, 32, 32))
    assert output.shape == (2, 5)
    output.mean().backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_spike_driven_self_attention_preserves_feature_shape():
    attention = layer.SpikeDrivenSelfAttention(dim=8, num_heads=2)
    assert not isinstance(attention, base.StepModule)
    assert isinstance(attention.q_lif, base.StepModule)
    x = torch.randn(2, 2, 8, 4, 4)
    y = attention(x)
    assert y.shape == x.shape
    y.mean().backward()
    assert any(parameter.grad is not None for parameter in attention.parameters())


def test_qkformer_tiny_forward_and_backward():
    model = QKFormer(
        T=2,
        num_classes=5,
        embed_dims=32,
        num_heads=(1, 2, 4),
        depths=(1, 1, 1),
    )
    assert isinstance(model.stage1[0].attn, layer.QKAttention)
    assert not isinstance(model.stage1[0].attn, base.StepModule)
    assert not isinstance(model.stage3[0].attn, base.StepModule)
    _train_step(model)


def test_ms_resnet_and_max_resnet_tiny_forward_and_backward():
    kwargs = dict(
        T=2,
        in_channels=3,
        num_classes=5,
        layers=(1, 1, 1, 1),
        base_channels=8,
        stem_kernel_size=3,
        stem_stride=1,
        stem_pool=False,
    )
    ms_resnet = MSResNet(**kwargs)
    max_resnet = MaxResNet(**kwargs)
    assert not hasattr(ms_resnet.layer2[0], "max_pool")
    assert hasattr(max_resnet.layer2[0], "max_pool")
    assert ms_resnet.layer1[0].conv1.stride == (2, 2)
    assert max_resnet.layer1[0].conv1.stride == (1, 1)
    assert ms_resnet.layer1[0].spike1.v_threshold == 0.5
    assert not ms_resnet.layer1[0].spike1.decay_input
    assert isinstance(ms_resnet.layer1[0].spike1.surrogate_function, surrogate.Rect)
    assert max_resnet.layer1[0].spike1.v_threshold == 1.0
    assert max_resnet.layer1[0].spike1.decay_input
    _train_step(ms_resnet)
    _train_step(max_resnet)


def test_maxformer_tiny_forward_and_backward():
    model = MaxFormer(
        T=2,
        num_classes=5,
        embed_dims=32,
        depths=(1, 1, 1),
    )
    assert isinstance(model.stage3[0].attn, layer.SpikingSelfAttention)
    stage = copy.deepcopy(model.patch_embed2).eval()
    x = torch.randn(2, 2, 8, 8, 8)
    spiked = stage.lif1(x)
    expected = stage.pool(stage.bn1(stage.conv1(spiked)))
    expected = stage.bn2(stage.conv2(stage.lif2(expected))) + stage.shortcut(spiked)

    torch.testing.assert_close(model.patch_embed2.eval()(x), expected)
    functional.reset_net(model)
    _train_step(model)


def test_maxformer_cifar_preserves_resolution_and_paper_neurons():
    model = maxformer_cifar(T=2, num_classes=100)
    assert sum(p.numel() for p in model.parameters()) == 6602932
    assert tuple(map(len, (model.stage1, model.stage2, model.stage3))) == (1, 1, 2)
    assert model.stage3[0].attn.num_heads == 8
    assert model.stage3[0].attn.attn_lif.v_threshold == 0.5
    assert all(
        n.detach_reset for n in model.modules() if isinstance(n, neuron.BaseNode)
    )
    with torch.no_grad():
        stem = model.patch_embed1(torch.randn(2, 2, 3, 32, 32))
    assert stem.shape == (2, 2, 96, 32, 32)


def test_maxformer_cifar_attention_output_and_gradient():
    model = MaxFormer(T=2, embed_dims=32, depths=(1, 1, 1), cifar=True)
    attention = model.stage3[0].attn.double()
    reference = copy.deepcopy(attention)
    x = torch.randn(2, 2, 32, 5, dtype=torch.float64, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    actual = attention(x)
    q, k, v = reference.qkv_lif(reference.qkv(reference.input_lif(y))).chunk(3, 2)
    q, k, v = [z.reshape(2, 2, 8, 4, 5) for z in (q, k, v)]
    expected = (v @ k.transpose(-1, -2)) @ q * 0.125
    expected = reference.proj(reference.attn_lif(expected.reshape(2, 2, 32, 5)))
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(x.grad, y.grad, rtol=1e-10, atol=1e-12)
    for p, q in zip(attention.parameters(), reference.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-10, atol=1e-12)
    functional.reset_net(attention)
    torch.testing.assert_close(attention(x.detach()), actual.detach(), rtol=0, atol=0)


def test_spike_driven_transformer_tiny_forward_and_backward():
    model = SpikeDrivenTransformer(
        T=2,
        num_classes=5,
        embed_dims=32,
        num_heads=4,
        depths=1,
        pooling_stat="1010",
    )
    reference = copy.deepcopy(model.patch_embed).eval()
    x = torch.randn(2, 2, 3, 32, 32)
    expected = x
    for stage in reference.stages:
        expected = stage(expected)
    expected = reference.final_stage(expected)
    identity = expected
    expected = reference.rpe_bn(reference.rpe_conv(reference.final_lif(expected)))
    expected = expected + identity
    features = model.patch_embed.eval()(x)

    torch.testing.assert_close(features, expected)
    assert features.shape[-2:] == (8, 8)
    functional.reset_net(model)
    _train_step(model)


@pytest.mark.parametrize(
    "factory",
    [
        partial(
            MSResNet,
            in_channels=3,
            layers=(1, 1, 1),
            base_channels=8,
            stem_kernel_size=3,
            stem_stride=1,
        ),
        partial(
            MaxResNet,
            in_channels=3,
            layers=(1, 1, 1),
            base_channels=8,
            stem_kernel_size=3,
            stem_stride=1,
        ),
        partial(
            MaxFormer,
            embed_dims=32,
            depths=(1, 1, 1),
        ),
        partial(MaxFormer, embed_dims=32, depths=(1, 1, 1), cifar=True),
        partial(
            QKFormer,
            embed_dims=32,
            num_heads=(1, 2, 4),
            depths=(1, 1, 1),
        ),
        partial(
            SpikeDrivenTransformer,
            embed_dims=32,
            num_heads=4,
            depths=1,
            pooling_stat="1010",
        ),
        partial(
            Spikformer,
            img_size_h=32,
            img_size_w=32,
            patch_size=4,
            embed_dims=32,
            num_heads=4,
            depths=1,
        ),
    ],
)
def test_paper_models_apply_custom_neuron_arguments_to_every_site(factory):
    model = factory(
        T=2,
        num_classes=5,
        spiking_neuron=neuron.IFNode,
        v_threshold=0.7,
        surrogate_function=surrogate.Rect(alpha=1.5),
    ).eval()
    nodes = [
        module for module in model.modules() if isinstance(module, neuron.BaseNode)
    ]

    assert nodes
    assert all(type(node) is neuron.IFNode for node in nodes)
    assert all(node.v_threshold == 0.7 for node in nodes)
    assert all(node.step_mode == "m" for node in nodes)
    assert all(node.surrogate_function.alpha == 1.5 for node in nodes)
    assert len({id(node.surrogate_function) for node in nodes}) == len(nodes)


@pytest.mark.parametrize(
    ("attention_class", "shape"),
    [
        (layer.SpikingSelfAttention, (2, 1, 8, 4)),
        (layer.QKAttention, (2, 1, 8, 4)),
        (layer.SpikeDrivenSelfAttention, (2, 1, 8, 2, 2)),
    ],
)
def test_public_attention_layers_apply_custom_neuron_arguments(attention_class, shape):
    attention = attention_class(
        dim=8, num_heads=2, spiking_neuron=neuron.IFNode, v_threshold=0.7
    ).eval()
    nodes = [
        module for module in attention.modules() if isinstance(module, neuron.BaseNode)
    ]

    assert nodes
    assert all(type(node) is neuron.IFNode for node in nodes)
    assert all(node.v_threshold == 0.7 for node in nodes)
    assert attention(torch.randn(*shape)).shape == shape


def test_masnn_tiny_forward_and_backward():
    net = MASNN(
        T=4,
        in_channels=2,
        num_classes=5,
        input_size=(16, 16),
        channels=(8, 16, 16),
        pools=(1, 2, 2),
        fc_hidden=12,
        reduction_t=2,
        reduction_c=4,
    )
    conv_block = net.conv_blocks[0]
    assert isinstance(conv_block.attn, layer.MultiDimensionalAttention)
    assert conv_block.attn.ta is not None
    assert conv_block.attn.ca is not None
    assert conv_block.attn.sa is not None
    assert net.conv_blocks[0].pool is None
    assert isinstance(net.conv_blocks[1].pool, layer.AvgPool2d)
    assert isinstance(net.fc_blocks[0].attn, layer.TemporalWiseAttention)
    cell = conv_block.cell
    assert isinstance(cell, neuron.LIFNode)
    assert cell.tau == 10.0 / 7.0
    assert cell.v_threshold == 0.3
    assert not cell.decay_input
    assert cell.v_reset == 0.0
    assert isinstance(cell.surrogate_function, surrogate.Rect)
    assert cell.surrogate_function.alpha == 2.0

    net.train()
    output = net(torch.randn(2, 2, 16, 16))
    assert output.shape == (2, 5)
    output.mean().backward()
    assert any(parameter.grad is not None for parameter in net.parameters())

    functional.reset_net(net)
    with pytest.raises(ValueError):
        net(torch.randn(3, 2, 2, 16, 16))


def test_att_ms_resnet_tiny_forward_and_backward():
    kwargs = dict(
        T=2,
        in_channels=3,
        num_classes=5,
        layers=(1, 1, 1, 1),
        base_channels=8,
        stem_kernel_size=3,
        stem_stride=1,
        stem_pool=False,
        reduction_c=4,
    )
    net = AttMSResNet(**kwargs)
    block = net.layer2[0]
    assert isinstance(block.attention, layer.MultiDimensionalAttention)
    assert block.attention.ta is None
    assert block.attention.ca is not None
    assert block.attention.sa is not None
    assert isinstance(block.downsample[0], layer.AvgPool2d)
    assert torch.all(block.bn2.weight == 0.1)
    assert block.spike1.v_threshold == 0.5
    assert not block.spike1.decay_input
    assert isinstance(block.spike1.surrogate_function, surrogate.Rect)
    assert block.spike1.surrogate_function.alpha == 1.0

    ms_kwargs = {k: v for k, v in kwargs.items() if k != "reduction_c"}
    assert not hasattr(MSResNet(**ms_kwargs).layer2[0], "attention")
    _train_step(net)


def test_att_ms_resnet_matches_branch_shapes_for_odd_inputs():
    net = AttMSResNet(
        T=1,
        num_classes=5,
        layers=(1, 1, 1, 1),
        base_channels=8,
        stem_kernel_size=3,
        stem_stride=1,
        stem_pool=False,
        reduction_c=4,
    ).eval()

    with torch.no_grad():
        odd = net(torch.randn(2, 3, 33, 33))

    assert odd.shape == (2, 5)


def test_masnn_models_accept_a_custom_spiking_neuron():
    masnn = MASNN(
        T=4,
        in_channels=2,
        num_classes=5,
        input_size=(16, 16),
        channels=(8, 16),
        pools=(1, 2),
        fc_hidden=12,
        reduction_t=2,
        reduction_c=4,
        spiking_neuron=neuron.IFNode,
        v_threshold=0.8,
    )
    cells = [masnn.conv_blocks[0].cell, masnn.fc_blocks[0].cell]
    assert all(isinstance(cell, neuron.IFNode) for cell in cells)
    assert all(cell.v_threshold == 0.8 for cell in cells)
    assert all(cell.step_mode == "m" for cell in cells)
    assert cells[0] is not cells[1]

    resnet = AttMSResNet(
        T=2,
        num_classes=5,
        layers=(1, 1, 1),
        base_channels=8,
        stem_kernel_size=3,
        stem_stride=1,
        reduction_c=4,
        spiking_neuron=neuron.IFNode,
        v_threshold=0.8,
    )
    for module in (resnet.layer1[0].spike1, resnet.layer1[0].spike2, resnet.head_lif):
        assert isinstance(module, neuron.IFNode)
        assert module.v_threshold == 0.8
        assert module.step_mode == "m"

    masnn(torch.randn(2, 2, 16, 16)).mean().backward()
    functional.reset_net(masnn)
    _train_step(resnet)


def test_masnn_custom_spiking_neuron_uses_automatic_dispatch():
    net = MASNN(
        T=4,
        in_channels=2,
        num_classes=5,
        input_size=(16, 16),
        channels=(8,),
        pools=(1,),
        fc_hidden=12,
        reduction_t=2,
        reduction_c=4,
        spiking_neuron=neuron.IFNode,
    )
    resnet = AttMSResNet(
        T=2,
        num_classes=5,
        layers=(1, 1, 1),
        base_channels=8,
        stem_kernel_size=3,
        stem_stride=1,
        reduction_c=4,
        spiking_neuron=neuron.IFNode,
    )

    for built in (net, resnet):
        cells = [m for m in built.modules() if isinstance(m, neuron.BaseNode)]
        assert cells
        assert all(isinstance(cell, neuron.IFNode) for cell in cells)
        assert all(not hasattr(cell, "backend") for cell in cells)


def test_masnn_keyword_arguments_override_the_paper_neuron():
    net = MASNN(
        T=4,
        in_channels=2,
        num_classes=5,
        input_size=(16, 16),
        channels=(8,),
        pools=(1,),
        fc_hidden=12,
        reduction_t=2,
        reduction_c=4,
        v_threshold=0.9,
    )
    cell = net.conv_blocks[0].cell

    assert isinstance(cell, neuron.LIFNode)
    assert cell.v_threshold == 0.9
    assert cell.tau == 10.0 / 7.0


@pytest.mark.parametrize("depth", [11, 13, 16, 19])
def test_weight_standardized_ottt_vgg_factory_shapes(depth):
    with torch.device("meta"):
        net = getattr(spiking_vggws_ottt, f"ottt_spiking_vgg{depth}_ws")(num_classes=10)
        output = net(torch.randn(2, 3, 32, 32))
    assert output.shape == (2, 10)
    assert isinstance(net.classifier[2], layer.WSLinear)


def test_ottt_vgg_fc_hw_only_sizes_the_lightweight_classifier():
    with pytest.raises(ValueError, match="fc_hw"):
        spiking_vggws_ottt.ottt_spiking_vgg11(fc_hw=2)

    net = spiking_vggws_ottt.ottt_spiking_vggws(fc_hw=2, num_classes=10)
    assert net.classifier[2].in_features == 512 * 2 * 2


def test_spike_dhs_get_params_separates_batch_norm_parameters():
    args = SimpleNamespace(
        fea_step=3, fea_num_layers=8, fea_block_multiplier=3, fea_filter_multiplier=48
    )
    feature = SpikeDHS(init_channels=3, args=args).feature

    bn_params, non_bn_params = feature.get_params()

    names = {id(p): name for name, p in feature.named_parameters()}

    def is_bn(p):
        return "bn" in names[id(p)] or "downsample.1" in names[id(p)]

    assert len(bn_params) + len(non_bn_params) == len(names)
    assert bn_params and non_bn_params
    assert all(is_bn(p) for p in bn_params)
    assert not any(is_bn(p) for p in non_bn_params)

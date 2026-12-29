import torch

from spikingjelly.activation_based import base, functional, neuron
from spikingjelly.activation_based.model import (
    Spikformer,
    spikformer_cifar10,
    spikformer_ti,
)
from spikingjelly.activation_based.model.spiking_resnet import spiking_resnet18
from spikingjelly.activation_based.model.spiking_vggws_ottt import ottt_spiking_vggws


def _reset_net(net):
    functional.reset_net(net)


def test_spikformer_forward_accepts_image_and_sequence_inputs():
    model = Spikformer(
        T=2,
        in_channels=3,
        img_size_h=64,
        img_size_w=64,
        num_classes=11,
        embed_dims=64,
        num_heads=4,
        depths=2,
    ).eval()

    assert not isinstance(model, base.StepModule)
    assert not isinstance(model.patch_embed, base.StepModule)
    assert not isinstance(model.patch_embed.stages[0], base.StepModule)
    assert not isinstance(model.blocks[0], base.StepModule)
    assert not isinstance(model.blocks[0].mlp, base.StepModule)
    assert isinstance(model.patch_embed.stages[0].neuron, base.StepModule)
    functional.set_step_mode(model, "m")
    assert model.patch_embed.stages[0].neuron.step_mode == "m"

    x_img = torch.randn(3, 3, 64, 64)
    x_seq = torch.randn(4, 3, 3, 64, 64)
    with torch.no_grad():
        for x in (x_img, x_seq):
            _reset_net(model)
            assert model(x).shape == (3, 11)

    model.train()
    target = torch.tensor([0, 1, 2])
    for x in (x_img, x_seq):
        x.requires_grad_()
        inputs = (x, *model.parameters())
        _reset_net(model)
        sequence = x if x.ndim == 5 else x.unsqueeze(0).repeat(model.T, 1, 1, 1, 1)
        per_step = model.head(model.forward_features(sequence))
        expected = per_step.mean(0)
        expected_loss = torch.nn.functional.cross_entropy(expected, target)
        expected_grads = torch.autograd.grad(expected_loss, inputs)

        _reset_net(model)
        logits = model(x)
        torch.testing.assert_close(logits, expected)
        loss = torch.nn.functional.cross_entropy(logits, target)
        torch.testing.assert_close(loss, expected_loss)
        torch.testing.assert_close(torch.autograd.grad(loss, inputs), expected_grads)


def test_spikformer_ti_factory_builds_trainable_model():
    model = spikformer_ti(
        T=2,
        img_size_h=64,
        img_size_w=64,
        num_classes=7,
    ).train()
    x = torch.randn(2, 3, 64, 64)
    target = torch.randint(0, 7, (2,))

    _reset_net(model)
    y = model(x)
    loss = torch.nn.functional.cross_entropy(y, target)
    loss.backward()

    assert y.shape == (2, 7)
    assert any(p.grad is not None for p in model.parameters())


def test_spikformer_keeps_tau_and_detach_reset_keyword_behavior():
    model = Spikformer(
        T=1,
        img_size_h=32,
        img_size_w=32,
        embed_dims=32,
        num_heads=4,
        depths=1,
        tau=3.5,
        detach_reset=False,
    )

    assert model.patch_embed.stages[0].neuron.tau == 3.5
    assert model.patch_embed.stages[0].neuron.detach_reset is False
    assert model.blocks[0].mlp.neuron1.tau == 3.5
    assert model.blocks[0].mlp.neuron1.detach_reset is False
    assert model.blocks[0].attn.qkv_lif.tau == 2.0
    assert model.blocks[0].attn.qkv_lif.detach_reset is True
    assert model.blocks[0].attn.attn_lif.tau == 2.0
    assert model.blocks[0].attn.attn_lif.detach_reset is True


def test_spikformer_cifar10_factory_runs_official_shape():
    model = spikformer_cifar10(T=1).eval()

    output = model(torch.randn(1, 3, 32, 32))

    assert output.shape == (1, 10)
    assert model.patch_embed.grid_size == (8, 8)
    assert len(model.blocks) == 4


def test_spiking_resnet_family_runs_multistep_forward_and_backward():
    model = spiking_resnet18(
        spiking_neuron=neuron.IFNode,
        num_classes=5,
        step_mode="m",
    ).train()
    functional.set_step_mode(model, "m")
    x = torch.randn(1, 2, 3, 32, 32)

    output = model(x)
    output.sum().backward()

    assert output.shape == (1, 2, 5)
    assert model.conv1.weight.grad is not None


def test_ottt_vgg_family_factory_runs_forward_and_backward():
    model = ottt_spiking_vggws(num_classes=5, fc_hw=2).train()
    x = torch.randn(1, 3, 32, 32)

    output = model(x)
    output.sum().backward()

    assert output.shape == (1, 5)
    assert model.features[0].projection.weight.grad is not None

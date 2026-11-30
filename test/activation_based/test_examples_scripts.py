import pytest
import torch

pytest.importorskip("tensorboard")

from spikingjelly.activation_based.examples import train_flexsn_compile


def test_train_flexsn_compile_builds_its_model():
    trainer = train_flexsn_compile._FlexSNTrainer()
    args = trainer.get_args_parser().parse_args(
        ["--device", "cpu", "--model", "spiking_vgg11"]
    )
    model = trainer.load_model(args, num_classes=7)
    with torch.no_grad():
        y = model(torch.rand(2, 1, 3, 32, 32))
    assert y.shape == (2, 1, 7)

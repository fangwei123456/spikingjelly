import torch

from spikingjelly.activation_based.encoding import I2EEncoder


def test_flat_image_produces_no_spikes():
    encoder = I2EEncoder().eval()

    out = encoder(torch.full((1, 3, 8, 8), 0.5))

    assert out.sum() == 0


def test_threshold_uses_the_range_of_the_unpadded_image():
    encoder = I2EEncoder(padding_mode="constant").eval()
    img = torch.full((1, 3, 8, 8), 0.5)
    img[:, :, 3:5, 3:5] = 0.55

    out = encoder(img)

    assert out.sum() > 0


def test_evaluation_mode_is_deterministic_and_keeps_the_input_dtype():
    encoder = I2EEncoder().eval()
    img = torch.rand(2, 3, 8, 8, dtype=torch.float64)

    first = encoder(img)

    assert torch.equal(first, encoder(img))
    assert first.dtype == img.dtype

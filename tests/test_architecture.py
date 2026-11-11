import torch
from src.models.architecture import UNetGenerator, PatchDiscriminator
from src.models.losses import generator_objective, discriminator_objective


def test_generator_forward_shapes_and_bounds():
    torch.manual_seed(0)
    model = UNetGenerator(base_channels=8).eval()
    with torch.no_grad():
        out = model(torch.zeros(2, 1, 64, 64))
    assert out.shape == (2, 2, 64, 64)
    assert out.min().item() >= -1 and out.max().item() <= 1


def test_generator_rejects_wrong_size():
    import pytest
    with pytest.raises(ValueError):
        UNetGenerator(8)(torch.zeros(2, 1, 63, 63))


def test_patchgan_and_losses():
    d = PatchDiscriminator(8, spectral=True).eval()
    fake = torch.rand(2, 2, 64, 64)
    src = torch.zeros(2, 1, 64, 64)
    with torch.no_grad():
        logits = d(src, fake)
        assert logits.shape[0:2] == (2, 1)
        g, adv, l1 = generator_objective(logits, fake, fake)
        loss_d = discriminator_objective(logits, -logits)
    assert all(torch.isfinite(x) for x in [g, adv, l1, loss_d])

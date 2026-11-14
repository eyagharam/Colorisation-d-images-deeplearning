import pytest
import torch

from src.models.losses import reconstruction_loss


def test_zero_chroma_weight_preserves_l1_values_and_gradients():
    target = torch.rand(2, 2, 8, 8)
    prediction = torch.rand_like(target, requires_grad=True)
    expected = torch.nn.functional.l1_loss(prediction, target)
    actual = reconstruction_loss(prediction, target)
    assert torch.equal(actual, expected)
    expected_grad = torch.autograd.grad(expected, prediction, retain_graph=True)[0]
    assert torch.equal(torch.autograd.grad(actual, prediction)[0], expected_grad)


def test_weighted_loss_prioritizes_colored_targets_without_scaling_constant_error():
    target = torch.zeros(1, 2, 1, 2)
    target[:, 0, :, 1] = 0.5  # C*=64; the weight is capped at three.
    prediction = (target + 0.2).requires_grad_()
    loss = reconstruction_loss(prediction, target, chroma_weight=2.0)
    assert loss.item() == pytest.approx(0.2)
    loss.backward()
    assert torch.isfinite(prediction.grad).all()
    ratio = prediction.grad[0, 0, 0, 1] / prediction.grad[0, 0, 0, 0]
    assert ratio.item() == pytest.approx(3.0)


@pytest.mark.parametrize('weight,scale', [(-1, 40), (float('nan'), 40),
                                        (2, 0), (2, float('inf'))])
def test_reconstruction_rejects_invalid_weights(weight, scale):
    image = torch.zeros(1, 2, 2, 2)
    with pytest.raises(ValueError):
        reconstruction_loss(image, image, weight, scale)

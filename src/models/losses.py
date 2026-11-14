"""Reconstruction objectives and Pix2Pix adversarial losses."""
import math
import torch
from torch import nn


bce_logits = nn.BCEWithLogitsLoss()


def reconstruction_loss(generated: torch.Tensor, target: torch.Tensor,
                        chroma_weight: float = 0.0, chroma_scale: float = 40.0):
    """Optional target-chroma weighted L1; zero weight preserves baseline L1.

    C* = 128 * ||ab_normalized||. Pixel weights are bounded by
    [1, 1 + chroma_weight] and normalized by their mean. This is a local
    regression ablation, not the quantized classification method of Zhang et al.
    """
    if not math.isfinite(chroma_weight) or chroma_weight < 0:
        raise ValueError('chroma_weight must be finite and nonnegative')
    if not math.isfinite(chroma_scale) or chroma_scale <= 0:
        raise ValueError('chroma_scale must be finite and positive')
    if chroma_weight == 0:
        return nn.functional.l1_loss(generated, target)
    chroma = torch.linalg.vector_norm(target.detach(), dim=1, keepdim=True) * 128.0
    weights = 1.0 + chroma_weight * (chroma / chroma_scale).clamp(0.0, 1.0)
    return ((generated - target).abs() * weights).mean() / weights.mean()


def generator_objective(fake_logits: torch.Tensor, generated: torch.Tensor,
                        target: torch.Tensor, lambda_l1: float = 100.0):
    adversarial = bce_logits(fake_logits, torch.ones_like(fake_logits))
    reconstruction = nn.functional.l1_loss(generated, target)
    return adversarial + lambda_l1 * reconstruction, adversarial, reconstruction


def discriminator_objective(real_logits: torch.Tensor, fake_logits: torch.Tensor):
    real = bce_logits(real_logits, torch.ones_like(real_logits))
    fake = bce_logits(fake_logits, torch.zeros_like(fake_logits))
    return (real + fake) * 0.5

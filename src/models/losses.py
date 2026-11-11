"""Pix2Pix adversarial and reconstruction objectives."""
import torch
from torch import nn


bce_logits = nn.BCEWithLogitsLoss()


def generator_objective(fake_logits: torch.Tensor, generated: torch.Tensor,
                        target: torch.Tensor, lambda_l1: float = 100.0):
    adversarial = bce_logits(fake_logits, torch.ones_like(fake_logits))
    reconstruction = nn.functional.l1_loss(generated, target)
    return adversarial + lambda_l1 * reconstruction, adversarial, reconstruction


def discriminator_objective(real_logits: torch.Tensor, fake_logits: torch.Tensor):
    real = bce_logits(real_logits, torch.ones_like(real_logits))
    fake = bce_logits(fake_logits, torch.zeros_like(fake_logits))
    return (real + fake) * 0.5

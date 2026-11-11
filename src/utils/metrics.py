"""Reliable paired colorization metrics; FID and LPIPS are opt-in."""
from __future__ import annotations

import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.data.color import normalized_lab_to_rgb


def image_metrics(l: np.ndarray, pred_ab: np.ndarray, true_ab: np.ndarray) -> dict[str, float]:
    rgb_pred = normalized_lab_to_rgb(l, pred_ab)
    rgb_true = normalized_lab_to_rgb(l, true_ab)
    return {
        'psnr': float(peak_signal_noise_ratio(rgb_true, rgb_pred, data_range=1.0)),
        'ssim': float(structural_similarity(rgb_true, rgb_pred, data_range=1.0, channel_axis=2)),
        'delta_e00': float(np.mean(deltaE_ciede2000(rgb2lab(rgb_true), rgb2lab(rgb_pred)))),
        'mae_ab': float(np.mean(np.abs(pred_ab - true_ab))),
    }


def mean_metrics(samples: list[dict[str, float]]) -> dict[str, float]:
    if not samples:
        raise ValueError('No samples for metric aggregation')
    return {k: float(np.mean([s[k] for s in samples])) for k in samples[0]}

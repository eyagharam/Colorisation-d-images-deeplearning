"""RGB <-> normalized CIELAB conversions for grayscale-to-color prediction.

L_norm in [-1, 1], ab_norm nominally in [-1, 1]. All model and
metric pipelines MUST share the same normalization/inverse conversion.
"""

import numpy as np
from skimage.color import lab2rgb, rgb2lab


def rgb_to_normalized_lab(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert float RGB HWC in [0,1] to L (1,H,W), ab (2,H,W)."""
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("RGB input must have shape (H, W, 3)")
    if not np.isfinite(rgb).all() or np.min(rgb) < 0 or np.max(rgb) > 1:
        raise ValueError("RGB values must be finite and within [0, 1]")
    lab = rgb2lab(rgb)
    l = (lab[..., 0] / 50.0) - 1.0
    ab = lab[..., 1:] / 128.0
    return l[None].astype(np.float32), np.moveaxis(ab, -1, 0).astype(np.float32)


def normalized_lab_to_rgb(l: np.ndarray, ab: np.ndarray) -> np.ndarray:
    """Convert normalized L (1,H,W), ab (2,H,W) to float RGB HWC."""
    l = np.asarray(l, dtype=np.float32)
    ab = np.asarray(ab, dtype=np.float32)
    if l.ndim != 3 or ab.ndim != 3 or l.shape[0] != 1 or ab.shape[0] != 2:
        raise ValueError("Expected L (1,H,W) and ab (2,H,W)")
    if l.shape[1:] != ab.shape[1:]:
        raise ValueError("L and ab spatial dimensions differ")
    lab = np.concatenate([(l + 1.0) * 50.0, ab * 128.0], axis=0)
    return np.clip(lab2rgb(np.moveaxis(lab, 0, -1)), 0.0, 1.0).astype(np.float32)

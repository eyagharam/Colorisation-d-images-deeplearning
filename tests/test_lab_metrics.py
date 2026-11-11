import numpy as np
from src.data.color import rgb_to_normalized_lab, normalized_lab_to_rgb
from src.utils.metrics import image_metrics


def test_cielab_roundtrip():
    img = np.random.default_rng(42).random((64, 64, 3)).astype('float32')
    l, ab = rgb_to_normalized_lab(img)
    assert l.shape == (1, 64, 64) and ab.shape == (2, 64, 64)
    recovered = normalized_lab_to_rgb(l, ab)
    assert float(np.abs(img - recovered).max()) < 0.003


def test_metrics_exact_match():
    img = np.full((64,64,3), [0.1, 0.6, 0.7], dtype='float32')
    l, ab = rgb_to_normalized_lab(img)
    metrics = image_metrics(l, ab, ab)
    assert metrics['mae_ab'] == 0
    assert metrics['delta_e00'] < 1e-4
    assert metrics['ssim'] > 0.9999

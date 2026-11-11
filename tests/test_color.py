import numpy as np
import pytest

from src.data.color import normalized_lab_to_rgb, rgb_to_normalized_lab


def test_lab_shapes_and_ranges():
    rgb = np.full((16, 20, 3), 0.5, dtype=np.float32)
    l, ab = rgb_to_normalized_lab(rgb)
    assert l.shape == (1, 16, 20)
    assert ab.shape == (2, 16, 20)
    assert -1 <= l.min() <= l.max() <= 1
    reconstructed = normalized_lab_to_rgb(l, ab)
    assert np.max(np.abs(reconstructed - rgb)) < 0.01


def test_lab_rejects_invalid_input():
    with pytest.raises(ValueError):
        rgb_to_normalized_lab(np.ones((20, 20)))
    with pytest.raises(ValueError):
        rgb_to_normalized_lab(np.full((4, 4, 3), 999))

import numpy as np
import pytest

from src.models.fid_comparison import frechet_distance, inception_score


def test_fid_identity_translation_and_symmetry():
    rng = np.random.default_rng(42)
    real = rng.normal(size=(60, 8))
    assert frechet_distance(real, real.copy()) == pytest.approx(0, abs=1e-10)
    translated = real + 2
    assert frechet_distance(real, translated) == pytest.approx(32, abs=1e-9)
    other = rng.normal(size=(60, 8)) * 1.5
    assert frechet_distance(real, other) == pytest.approx(frechet_distance(other, real))


def test_fid_singular_covariances_and_bad_inputs():
    assert frechet_distance(np.ones((10, 4)), np.zeros((10, 4))) == pytest.approx(4)
    with pytest.raises(ValueError):
        frechet_distance(np.zeros((1, 4)), np.zeros((1, 4)))
    with pytest.raises(ValueError):
        frechet_distance(np.full((3, 4), np.nan), np.zeros((3, 4)))


def test_inception_score_uniform_and_distinct_classes():
    assert inception_score(np.full((40, 4), 0.25), splits=1)['mean'] == pytest.approx(1)
    assert inception_score(np.tile(np.eye(4), (10, 1)), splits=1)['mean'] == pytest.approx(4)
    with pytest.raises(ValueError):
        inception_score(np.full((40, 4), 0.5))

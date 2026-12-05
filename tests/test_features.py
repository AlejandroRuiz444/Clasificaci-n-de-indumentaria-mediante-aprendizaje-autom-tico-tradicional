import numpy as np
import pytest

from src.features import FEATURE_DIM, HOG_DIM, HSV_DIM, extract_features, feature_dim, to_square


@pytest.mark.parametrize("shape", [(40, 90, 3), (300, 120, 3), (128, 128, 3), (5, 700, 3)])
def test_dimension_and_finite(shape):
    img = np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)
    f = extract_features(img)
    assert f.shape == (FEATURE_DIM,) and f.dtype == np.float32
    assert np.isfinite(f).all()


def test_dimensions_match_formula():
    assert FEATURE_DIM == HOG_DIM + HSV_DIM == feature_dim(8) == 8612
    assert feature_dim(16) == 2276
    img = np.zeros((60, 60, 3), np.uint8)
    assert extract_features(img, ppc=16).shape == (2276,)


def test_hsv_block_is_a_distribution():
    img = np.random.default_rng(1).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    hsv = extract_features(img)[HOG_DIM:]
    assert hsv.min() >= 0 and abs(hsv.sum() - 1.0) < 1e-4


def test_to_square_keeps_aspect_and_size():
    out = to_square(np.full((20, 100, 3), 200, np.uint8))
    assert out.shape == (128, 128, 3)
    assert (out[0] == 128).all() and (out[-1] == 128).all()  # relleno arriba y abajo
    assert (out[64] == 200).all()  # franja de imagen en el centro


@pytest.mark.parametrize("bad", [None, np.zeros((0, 0, 3), np.uint8), np.zeros((10, 10), np.uint8)])
def test_invalid_image_raises(bad):
    with pytest.raises(ValueError):
        extract_features(bad)

import numpy as np

from fruitgrade.generate import LIGHTING, apply_lighting
from fruitgrade.transforms import augment_image, preprocess_image


def _img(seed=0):
    return np.random.default_rng(seed).integers(30, 220, (96, 96, 3), dtype=np.uint8)


def test_augment_keeps_shape_and_dtype():
    out = augment_image(_img(), np.random.default_rng(1))
    assert out.shape == (96, 96, 3) and out.dtype == np.uint8


def test_preprocess_keeps_shape_and_dtype():
    out = preprocess_image(_img())
    assert out.shape == (96, 96, 3) and out.dtype == np.uint8


def test_preprocess_reduces_colour_cast():
    base = np.full((96, 96, 3), 120, np.float32)
    warm = apply_lighting(base, LIGHTING["warm_low"], np.random.default_rng(0))
    warm = np.clip(warm * 1.5, 0, 255).astype(np.uint8)
    before = np.ptp(warm.reshape(-1, 3).mean(axis=0))
    after = np.ptp(preprocess_image(warm).reshape(-1, 3).mean(axis=0))
    assert after < before

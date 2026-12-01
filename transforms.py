"""Image augmentation and OpenCV pre-processing (no PyTorch dependency)."""
from __future__ import annotations

import cv2
import numpy as np


def augment_image(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Training-time augmentation on a uint8 BGR image.

    Lighting jitter ranges are deliberately narrower than the unseen test
    lighting (e.g. gain 0.7-1.4 vs. 0.40 for 'dim'), so the unseen set stays a
    genuine, if partly overlapping, test of robustness.
    """
    out = img.astype(np.float32)
    if rng.random() < 0.5:
        out = out[:, ::-1]
    if rng.random() < 0.5:
        out = out[::-1, :]
    size = out.shape[0]

    out = out * rng.uniform(0.7, 1.4) * rng.uniform(0.8, 1.2, 3).astype(np.float32)[None, None, :]

    strength = rng.uniform(0.0, 0.4)
    ang = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    proj = ((xx - size / 2) * np.cos(ang) + (yy - size / 2) * np.sin(ang)) / (size / 2)
    out = out * (1.0 + strength * proj)[..., None]

    if rng.random() < 0.3:
        out = cv2.GaussianBlur(np.ascontiguousarray(out, dtype=np.float32), (0, 0),
                               float(rng.uniform(0.5, 1.5)))
    out = out + rng.normal(0, rng.uniform(0.0, 6.0), out.shape).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def preprocess_image(img: np.ndarray) -> np.ndarray:
    """Illumination-normalising pre-processing for a uint8 BGR image.

    1. Gray-world white balance (removes colour casts such as warm lighting).
    2. CLAHE on the lightness channel (evens out brightness and local contrast).
    """
    f = img.astype(np.float32)
    channel_means = f.reshape(-1, 3).mean(axis=0) + 1e-6
    f *= channel_means.mean() / channel_means[None, None, :]
    balanced = np.clip(f, 0, 255).astype(np.uint8)

    lab = cv2.cvtColor(balanced, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

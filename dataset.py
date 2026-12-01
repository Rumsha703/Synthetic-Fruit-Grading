"""PyTorch dataset for the synthetic conveyor images."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .transforms import augment_image, preprocess_image


class FruitDataset(Dataset):
    """Loads one split of the synthetic dataset into memory.

    Args:
        root: dataset directory containing labels.csv and images/.
        split: one of train, val, test_in, test_unseen.
        augment: apply random lighting/blur/noise augmentation (training only).
        preprocess: apply gray-world white balance + CLAHE (OpenCV).
    """

    def __init__(self, root, split: str, augment: bool = False, preprocess: bool = False,
                 seed: int = 0):
        root = Path(root)
        meta = pd.read_csv(root / "labels.csv")
        self.meta = meta[meta["split"] == split].reset_index(drop=True)
        if self.meta.empty:
            raise ValueError(f"No rows for split '{split}' in {root / 'labels.csv'}")
        self.images = np.stack([cv2.imread(str(root / f)) for f in self.meta["filename"]])
        self.labels = self.meta["label"].to_numpy(dtype=np.int64)
        self.augment = augment
        self.preprocess = preprocess
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        img = self.images[i]
        if self.augment:
            img = augment_image(img, self.rng)
        if self.preprocess:
            img = preprocess_image(img)
        x = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)
        x = (x - 0.5) / 0.5
        return x, int(self.labels[i])

"""The eight experiment configurations compared in this project."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    widths: tuple
    dropout: float = 0.0
    augment: bool = False
    preprocess: bool = False
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 20
    batch_size: int = 64


EXPERIMENTS = [
    ExperimentConfig("c1_small_baseline",       (16, 32, 64)),
    ExperimentConfig("c2_small_dropout",        (16, 32, 64), dropout=0.3),
    ExperimentConfig("c3_wide_baseline",        (32, 64, 128)),
    ExperimentConfig("c4_deep_baseline",        (16, 32, 64, 128)),
    ExperimentConfig("c5_small_augment",        (16, 32, 64), augment=True),
    ExperimentConfig("c6_small_preprocess",     (16, 32, 64), preprocess=True),
    ExperimentConfig("c7_small_aug_preprocess", (16, 32, 64), augment=True, preprocess=True),
    ExperimentConfig("c8_wide_aug_preprocess",  (32, 64, 128), dropout=0.3, augment=True, preprocess=True),
]

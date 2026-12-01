"""Evaluation helpers (NumPy only)."""
from __future__ import annotations

import numpy as np


def confusion_matrix(y_true, y_pred, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def accuracy(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float((y_true == y_pred).mean()) if len(y_true) else float("nan")


def per_class_recall(cm: np.ndarray) -> list[float]:
    totals = cm.sum(axis=1)
    return [float(cm[i, i] / totals[i]) if totals[i] else float("nan") for i in range(len(cm))]

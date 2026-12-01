import numpy as np

from fruitgrade.metrics import accuracy, confusion_matrix, per_class_recall


def test_confusion_and_recall():
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]
    cm = confusion_matrix(y_true, y_pred, 3)
    assert cm.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert per_class_recall(cm) == [0.5, 1.0, 0.5]
    assert abs(accuracy(y_true, y_pred) - 4 / 6) < 1e-9

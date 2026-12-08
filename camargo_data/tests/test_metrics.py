from __future__ import annotations

import numpy as np

from evaluation.metrics import classification_metrics, ece_score


def test_classification_metrics_keys() -> None:
    y_true = [0, 1, 2, 2]
    y_pred = [0, 1, 1, 2]
    m = classification_metrics(y_true, y_pred, n_classes=3)
    assert "macro_f1" in m
    assert len(m["per_class_f1"]) == 3


def test_classification_metrics_macro_f1_uses_fixed_label_space() -> None:
    y_true = [0, 1, 2]
    y_pred = [-100, 1, 2]
    m = classification_metrics(y_true, y_pred, n_classes=3)
    assert abs(m["macro_f1"] - (2.0 / 3.0)) < 1e-9


def test_ece_score_range() -> None:
    probs = np.array([[0.8, 0.2], [0.2, 0.8], [0.6, 0.4]], dtype=float)
    y = np.array([0, 1, 1], dtype=int)
    e = ece_score(probs, y)
    assert 0.0 <= e <= 1.0

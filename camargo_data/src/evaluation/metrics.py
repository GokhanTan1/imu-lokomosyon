from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)


def _safe(fn, y_true, y_pred, default: float = 0.0, **kw) -> float:
    try:
        return float(fn(y_true, y_pred, **kw))
    except Exception:
        return float(default)


def classification_metrics(y_true: Iterable[int], y_pred: Iterable[int], n_classes: int) -> dict:
    yt = np.asarray(list(y_true), dtype=int)
    yp = np.asarray(list(y_pred), dtype=int)
    labels = list(range(n_classes))
    out = {
        "accuracy": _safe(accuracy_score, yt, yp),
        "macro_f1": _safe(f1_score, yt, yp, average="macro", labels=labels, zero_division=0),
        "weighted_f1": _safe(f1_score, yt, yp, average="weighted", labels=labels, zero_division=0),
        "precision_macro": _safe(precision_score, yt, yp, average="macro", labels=labels, zero_division=0),
        "recall_macro": _safe(recall_score, yt, yp, average="macro", labels=labels, zero_division=0),
        "balanced_accuracy": _safe(balanced_accuracy_score, yt, yp),
        "kappa": _safe(cohen_kappa_score, yt, yp),
        "mcc": _safe(matthews_corrcoef, yt, yp),
    }
    p = precision_score(yt, yp, average=None, labels=labels, zero_division=0)
    r = recall_score(yt, yp, average=None, labels=labels, zero_division=0)
    f = f1_score(yt, yp, average=None, labels=labels, zero_division=0)
    out["per_class_precision"] = p.tolist()
    out["per_class_recall"] = r.tolist()
    out["per_class_f1"] = f.tolist()
    cm = confusion_matrix(yt, yp, labels=labels)
    out["confusion_matrix"] = cm.tolist()
    out["support_per_class"] = cm.sum(axis=1).astype(int).tolist()
    out["pred_count_per_class"] = cm.sum(axis=0).astype(int).tolist()
    cmn = cm.astype(float) / np.clip(cm.sum(axis=1, keepdims=True), 1.0, None)
    out["confusion_matrix_normalized"] = cmn.tolist()
    return out


def ece_score(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y_true)
    ece = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if not np.any(m):
            continue
        ece += (m.sum() / n) * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def brier_multiclass(probs: np.ndarray, y_true: np.ndarray) -> float:
    n, c = probs.shape
    onehot = np.zeros((n, c), dtype=float)
    onehot[np.arange(n), y_true] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))

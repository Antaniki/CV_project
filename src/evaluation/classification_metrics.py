"""Multi-label classification metrics and validation threshold tuning."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float = 0.5,
    class_names: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Compute Macro/Micro F1, Precision, Recall and per-class F1."""
    y_true_bin = (np.asarray(y_true) >= 0.5).astype(np.int32)
    y_pred_bin = (np.asarray(y_prob) >= threshold).astype(np.int32)

    macro_f1 = float(f1_score(y_true_bin, y_pred_bin, average="macro", zero_division=0))
    micro_f1 = float(f1_score(y_true_bin, y_pred_bin, average="micro", zero_division=0))
    macro_prec = float(
        precision_score(y_true_bin, y_pred_bin, average="macro", zero_division=0)
    )
    macro_rec = float(
        recall_score(y_true_bin, y_pred_bin, average="macro", zero_division=0)
    )
    micro_prec = float(
        precision_score(y_true_bin, y_pred_bin, average="micro", zero_division=0)
    )
    micro_rec = float(
        recall_score(y_true_bin, y_pred_bin, average="micro", zero_division=0)
    )

    per_class_f1 = f1_score(y_true_bin, y_pred_bin, average=None, zero_division=0)
    per_class_prec = precision_score(
        y_true_bin, y_pred_bin, average=None, zero_division=0
    )
    per_class_rec = recall_score(y_true_bin, y_pred_bin, average=None, zero_division=0)
    supports = y_true_bin.sum(axis=0)

    num_classes = y_true_bin.shape[1]
    names = list(class_names) if class_names is not None else [str(i) for i in range(num_classes)]
    per_class = {
        names[i]: {
            "f1": float(per_class_f1[i]),
            "precision": float(per_class_prec[i]),
            "recall": float(per_class_rec[i]),
            "support": int(supports[i]),
        }
        for i in range(num_classes)
    }

    return {
        "threshold": float(threshold),
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "micro_precision": micro_prec,
        "micro_recall": micro_rec,
        "per_class": per_class,
    }


def tune_threshold_on_validation(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    candidates: Sequence[float] = (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6),
    class_names: Optional[Sequence[str]] = None,
) -> tuple[float, dict[str, Any]]:
    """Select global probability threshold maximizing Macro F1 on validation set."""
    best_thresh = float(candidates[0])
    best_metrics: Optional[dict[str, Any]] = None
    best_score = -1.0

    for thresh in candidates:
        metrics = compute_multilabel_metrics(
            y_true, y_prob, threshold=float(thresh), class_names=class_names
        )
        if metrics["macro_f1"] > best_score:
            best_score = metrics["macro_f1"]
            best_thresh = float(thresh)
            best_metrics = metrics

    assert best_metrics is not None
    return best_thresh, best_metrics

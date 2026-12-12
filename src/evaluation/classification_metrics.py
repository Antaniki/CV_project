"""Multi-label classification metrics and validation threshold tuning."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float | Sequence[float] | np.ndarray = 0.5,
    class_names: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Compute Macro/Micro F1, Precision, Recall and per-class F1."""
    y_true_bin = (np.asarray(y_true) >= 0.5).astype(np.int32)
    y_prob_arr = np.asarray(y_prob)
    if isinstance(threshold, (int, float)):
        thresh_val: float | list[float] = float(threshold)
        y_pred_bin = (y_prob_arr >= float(threshold)).astype(np.int32)
    else:
        thresh_arr = np.asarray(threshold, dtype=np.float32).reshape(1, -1)
        thresh_val = [float(x) for x in thresh_arr.ravel()]
        y_pred_bin = (y_prob_arr >= thresh_arr).astype(np.int32)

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
        "threshold": thresh_val,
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


def tune_per_class_thresholds_on_validation(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    candidates: Sequence[float] = (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7),
    min_support: int = 5,
    class_names: Optional[Sequence[str]] = None,
) -> tuple[list[float], dict[str, Any]]:
    """Select per-class thresholds on validation set, falling back to global for rare classes."""
    global_thresh, _ = tune_threshold_on_validation(
        y_true, y_prob, candidates=candidates, class_names=class_names
    )
    y_true_bin = (np.asarray(y_true) >= 0.5).astype(np.int32)
    y_prob_arr = np.asarray(y_prob)
    num_classes = y_true_bin.shape[1]

    thresholds: list[float] = []
    for c in range(num_classes):
        yt = y_true_bin[:, c]
        if int(yt.sum()) < min_support:
            thresholds.append(global_thresh)
            continue

        best_c_t = global_thresh
        best_c_f1 = -1.0
        for t in candidates:
            yp = (y_prob_arr[:, c] >= float(t)).astype(np.int32)
            f1 = float(f1_score(yt, yp, zero_division=0))
            if f1 > best_c_f1:
                best_c_f1 = f1
                best_c_t = float(t)
        thresholds.append(best_c_t)

    metrics = compute_multilabel_metrics(
        y_true_bin, y_prob_arr, threshold=thresholds, class_names=class_names
    )
    return thresholds, metrics

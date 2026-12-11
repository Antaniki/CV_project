"""Multi-output nutrition regression metrics in original target units."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

DEFAULT_TARGETS = ("calories", "total_mass", "protein", "carbohydrate", "fat")


def compute_nutrition_metrics(
    y_true_raw: np.ndarray,
    y_pred_raw: np.ndarray,
    *,
    target_names: Sequence[str] = DEFAULT_TARGETS,
) -> dict[str, Any]:
    """Compute per-target MAE and RMSE on inverse-transformed nutrition values."""
    y_true = np.asarray(y_true_raw, dtype=np.float64)
    y_pred = np.asarray(y_pred_raw, dtype=np.float64)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")

    errors = y_pred - y_true
    abs_errors = np.abs(errors)
    sq_errors = errors ** 2

    per_target: dict[str, dict[str, float]] = {}
    maes: list[float] = []
    rmses: list[float] = []

    for idx, name in enumerate(target_names):
        mae = float(abs_errors[:, idx].mean())
        rmse = float(np.sqrt(sq_errors[:, idx].mean()))
        per_target[name] = {"mae": mae, "rmse": rmse}
        maes.append(mae)
        rmses.append(rmse)

    return {
        "mean_mae": float(np.mean(maes)),
        "mean_rmse": float(np.mean(rmses)),
        "per_target": per_target,
    }

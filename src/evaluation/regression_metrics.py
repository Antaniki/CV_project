"""Multi-output nutrition regression metrics in original target units."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

DEFAULT_TARGETS = ("calories", "total_mass", "protein", "carbohydrate", "fat")
TARGET_UNITS = {
    "calories": "kcal",
    "total_mass": "g",
    "protein": "g",
    "carbohydrate": "g",
    "fat": "g",
}
RELATIVE_MAE_DENOMINATOR_DESC = "mean(|y_true|) across evaluated split (WAPE; safe when targets contain 0)"


def compute_nutrition_metrics(
    y_true_raw: np.ndarray,
    y_pred_raw: np.ndarray,
    *,
    target_names: Sequence[str] = DEFAULT_TARGETS,
    y_true_scaled: Optional[np.ndarray] = None,
    y_pred_scaled: Optional[np.ndarray] = None,
    include_extended: bool = True,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Compute per-target MAE, RMSE, R^2, Relative MAE, and bias on inverse-transformed values."""
    y_true = np.asarray(y_true_raw, dtype=np.float64)
    y_pred = np.asarray(y_pred_raw, dtype=np.float64)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")
    if y_true.ndim != 2 or y_true.shape[1] != len(target_names):
        raise ValueError(
            f"Expected shape (N, {len(target_names)}) for target_names={tuple(target_names)}, got {y_true.shape}"
        )

    errors = y_pred - y_true
    abs_errors = np.abs(errors)
    sq_errors = errors ** 2

    per_target: dict[str, dict[str, Any]] = {}
    maes: list[float] = []
    rmses: list[float] = []
    r2s: list[float] = []

    for idx, name in enumerate(target_names):
        yt = y_true[:, idx]
        yp = y_pred[:, idx]
        mae = float(abs_errors[:, idx].mean())
        rmse = float(np.sqrt(sq_errors[:, idx].mean()))
        maes.append(mae)
        rmses.append(rmse)

        entry: dict[str, Any] = {"mae": mae, "rmse": rmse}
        if include_extended:
            yt_mean = float(np.mean(yt))
            yp_mean = float(np.mean(yp))
            ss_res = float(np.sum((yt - yp) ** 2))
            ss_tot = float(np.sum((yt - yt_mean) ** 2))
            r2 = None if ss_tot <= 1e-12 else float(1.0 - (ss_res / ss_tot))
            if r2 is not None:
                r2s.append(r2)

            denom = float(np.mean(np.abs(yt)))
            rel_mae = None if denom <= eps else float(mae / denom)
            rel_mae_pct = None if rel_mae is None else float(100.0 * rel_mae)
            bias = float(np.mean(yp - yt))

            entry.update(
                {
                    "unit": TARGET_UNITS.get(name, ""),
                    "r2": r2,
                    "relative_mae": rel_mae,
                    "relative_mae_pct": rel_mae_pct,
                    "bias": bias,
                    "y_true_mean": yt_mean,
                    "y_pred_mean": yp_mean,
                }
            )
        per_target[name] = entry

    result: dict[str, Any] = {
        "mean_mae": float(np.mean(maes)),
        "mean_rmse": float(np.mean(rmses)),
        "per_target": per_target,
    }
    if include_extended:
        result["mean_r2"] = float(np.mean(r2s)) if len(r2s) == len(target_names) else None
        result["relative_mae_denominator"] = RELATIVE_MAE_DENOMINATOR_DESC

    if y_true_scaled is not None and y_pred_scaled is not None:
        yt_s = np.asarray(y_true_scaled, dtype=np.float64)
        yp_s = np.asarray(y_pred_scaled, dtype=np.float64)
        if yt_s.shape != yp_s.shape or yt_s.shape != y_true.shape:
            raise ValueError(
                f"Scaled shape mismatch: scaled=({yt_s.shape}, {yp_s.shape}) vs raw={y_true.shape}"
            )
        s_err = yp_s - yt_s
        result["scaled_mean_mae"] = float(np.abs(s_err).mean())
        result["scaled_mean_rmse"] = float(np.sqrt((s_err ** 2).mean()))

    return result

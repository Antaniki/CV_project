"""Controlled evaluation and comparison for Nutrition Estimation models (N0, N1, N2, N3)."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.datasets import NutritionTargetScaler
from src.evaluation.compare_recognition import _df_to_md
from src.evaluation.regression_metrics import (
    DEFAULT_TARGETS,
    RELATIVE_MAE_DENOMINATOR_DESC,
    TARGET_UNITS,
    compute_nutrition_metrics,
)
from src.nutrition.model import build_nutrition_model
from src.nutrition.trainer import _weighted_smooth_l1_loss
from src.nutrition.trainer_experiments import _build_amp_autocast_context, _extract_nutrition_output
from src.training.common import detect_runtime_environment


def _read_training_summary_or_history(
    report_dir: Optional[Path],
    ckpt: dict[str, Any],
) -> dict[str, Any]:
    training_seconds: Optional[float] = None
    best_epoch: Optional[int] = int(ckpt["epoch"]) if ckpt.get("epoch") is not None else None
    best_val_mae: Optional[float] = (
        float(ckpt["best_metric"]) if ckpt.get("best_metric") is not None else None
    )

    if report_dir is not None:
        summary_path = report_dir / "training_summary.json"
        if summary_path.is_file():
            try:
                payload = json.loads(summary_path.read_text(encoding="utf-8"))
                if payload.get("total_training_seconds") is not None:
                    training_seconds = float(payload["total_training_seconds"])
                if best_epoch is None and payload.get("best_epoch") is not None:
                    best_epoch = int(payload["best_epoch"])
                if best_val_mae is None and payload.get("best_val_mean_mae") is not None:
                    best_val_mae = float(payload["best_val_mean_mae"])
            except Exception:  # noqa: BLE001
                pass

        if training_seconds is None:
            hist_csv = report_dir / "history.csv"
            if hist_csv.is_file():
                try:
                    df = pd.read_csv(hist_csv)
                    if "epoch_seconds" in df.columns:
                        training_seconds = round(float(df["epoch_seconds"].sum()), 2)
                except Exception:  # noqa: BLE001
                    pass

    return {
        "training_time_seconds": training_seconds,
        "best_epoch": best_epoch,
        "best_val_mean_mae": best_val_mae,
    }


def validate_nutrition_checkpoint_compatibility(
    ckpt: dict[str, Any],
    *,
    checkpoint_path: Path,
    model_cfg: dict[str, Any],
    scaler: NutritionTargetScaler,
    expected_input_size: int = 224,
    expected_mean: Sequence[float] = (0.485, 0.456, 0.406),
    expected_std: Sequence[float] = (0.229, 0.224, 0.225),
) -> None:
    """Verify checkpoint metadata, target columns, target scaler, and preprocessing match config."""
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError(
            f"Incompatible nutrition checkpoint {checkpoint_path}: missing 'model_state_dict'."
        )

    extra = ckpt.get("extra", {}) if isinstance(ckpt.get("extra"), dict) else {}
    ckpt_cfg = ckpt.get("config", {}) if isinstance(ckpt.get("config"), dict) else {}
    ckpt_model_cfg = ckpt_cfg.get("model", {}) if isinstance(ckpt_cfg.get("model"), dict) else {}
    ckpt_img_cfg = ckpt_cfg.get("image", {}) if isinstance(ckpt_cfg.get("image"), dict) else {}

    exp_arch = str(model_cfg.get("architecture", "")).strip()
    ckpt_arch = extra.get("architecture_name") or ckpt_model_cfg.get("architecture")
    if exp_arch and ckpt_arch is not None and str(ckpt_arch) != exp_arch:
        raise ValueError(
            f"Checkpoint architecture mismatch in {checkpoint_path}: "
            f"expected {exp_arch!r}, got {ckpt_arch!r}."
        )

    exp_backbone = str(model_cfg.get("backbone", "")).strip()
    ckpt_backbone = extra.get("backbone_name") or ckpt_model_cfg.get("backbone")
    if exp_backbone and ckpt_backbone is not None and str(ckpt_backbone) != exp_backbone:
        raise ValueError(
            f"Checkpoint backbone mismatch in {checkpoint_path}: "
            f"expected {exp_backbone!r}, got {ckpt_backbone!r}."
        )

    exp_targets = tuple(model_cfg.get("target_columns", scaler.target_columns))
    ckpt_targets = extra.get("target_columns") or ckpt_model_cfg.get("target_columns")
    if ckpt_targets is not None and tuple(ckpt_targets) != exp_targets:
        raise ValueError(
            f"Checkpoint target_columns mismatch in {checkpoint_path}: "
            f"expected {exp_targets}, got {tuple(ckpt_targets)}."
        )

    ckpt_scaler = extra.get("target_scaler")
    if isinstance(ckpt_scaler, dict):
        ckpt_mean = ckpt_scaler.get("mean")
        ckpt_std = ckpt_scaler.get("std")
        ckpt_log1p = bool(ckpt_scaler.get("use_log1p", False))
        if ckpt_log1p != bool(scaler.use_log1p):
            raise ValueError(
                f"Checkpoint target_scaler `use_log1p` mismatch in {checkpoint_path}: "
                f"expected {scaler.use_log1p}, got {ckpt_log1p}."
            )
        if ckpt_mean is not None and not np.allclose(ckpt_mean, scaler.mean, atol=1e-4):
            raise ValueError(
                f"Checkpoint target_scaler `mean` mismatch in {checkpoint_path}: "
                f"expected {scaler.mean}, got {ckpt_mean}."
            )
        if ckpt_std is not None and not np.allclose(ckpt_std, scaler.std, atol=1e-4):
            raise ValueError(
                f"Checkpoint target_scaler `std` mismatch in {checkpoint_path}: "
                f"expected {scaler.std}, got {ckpt_std}."
            )

    ckpt_preproc = extra.get("preprocessing", {}) if isinstance(extra.get("preprocessing"), dict) else {}
    ckpt_img_size = extra.get("image_size") or ckpt_preproc.get("input_size") or ckpt_img_cfg.get("input_size")
    if ckpt_img_size is not None and int(ckpt_img_size) != int(expected_input_size):
        raise ValueError(
            f"Checkpoint image_size mismatch in {checkpoint_path}: "
            f"expected {expected_input_size}, got {ckpt_img_size}."
        )

    for key, exp_vals in (("imagenet_mean", expected_mean), ("imagenet_std", expected_std)):
        ckpt_vals = ckpt_preproc.get(key) or ckpt_img_cfg.get(key)
        if ckpt_vals is not None and not np.allclose(
            np.asarray(ckpt_vals, dtype=np.float64),
            np.asarray(exp_vals, dtype=np.float64),
            atol=1e-5,
        ):
            raise ValueError(
                f"Checkpoint preprocessing `{key}` mismatch in {checkpoint_path}: "
                f"expected {list(exp_vals)}, got {list(ckpt_vals)}."
            )


def load_nutrition_model_for_eval(
    *,
    config: dict[str, Any],
    checkpoint_path: Path,
    scaler: NutritionTargetScaler,
    device: str = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Instantiate model offline (pretrained=False), validate compatibility, and load weights strictly."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Nutrition checkpoint not found: {path}")

    ckpt = torch.load(path, map_location=device, weights_only=False)
    model_cfg = config.get("model", {})
    image_cfg = config.get("image", {})
    validate_nutrition_checkpoint_compatibility(
        ckpt,
        checkpoint_path=path,
        model_cfg=model_cfg,
        scaler=scaler,
        expected_input_size=int(image_cfg.get("input_size", 224)),
        expected_mean=image_cfg.get("imagenet_mean", (0.485, 0.456, 0.406)),
        expected_std=image_cfg.get("imagenet_std", (0.229, 0.224, 0.225)),
    )

    model = build_nutrition_model(model_cfg, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model, ckpt


@torch.inference_mode()
def evaluate_nutrition_model_on_test(
    model: nn.Module,
    test_loader: DataLoader,
    scaler: NutritionTargetScaler,
    *,
    device: str = "cpu",
    loss_weights: Sequence[float] = (1.0, 1.0, 1.0, 1.0, 1.0),
    smooth_l1_beta: float = 1.0,
    amp_dtype: Optional[torch.dtype] = None,
) -> dict[str, Any]:
    """Run one-shot test evaluation with synchronized inference timing and inverse transform."""
    model.eval()
    weights_t = torch.tensor(list(loss_weights), dtype=torch.float32, device=device)

    total_loss = 0.0
    total_samples = 0
    all_raw_true: list[np.ndarray] = []
    all_raw_pred: list[np.ndarray] = []
    all_scaled_true: list[np.ndarray] = []
    all_scaled_pred: list[np.ndarray] = []
    all_ids: list[str] = []

    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for batch in test_loader:
        images = batch["image"].to(device, non_blocking=True)
        scaled_targets = batch["targets"].to(device, non_blocking=True)
        raw_targets = batch["raw_targets"].cpu().numpy()

        with _build_amp_autocast_context(device, amp_dtype):
            scaled_preds = _extract_nutrition_output(model(images))
        scaled_preds_fp32 = scaled_preds.float()
        loss = _weighted_smooth_l1_loss(
            scaled_preds_fp32, scaled_targets.float(), weights_t.float(), beta=smooth_l1_beta
        )
        raw_preds = scaler.inverse_transform_tensor(scaled_preds_fp32.detach().cpu()).numpy()

        bs = images.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
        all_raw_true.append(raw_targets)
        all_raw_pred.append(raw_preds)
        all_scaled_true.append(scaled_targets.detach().cpu().numpy())
        all_scaled_pred.append(scaled_preds_fp32.detach().cpu().numpy())
        all_ids.extend(list(batch["dish_id"]))

    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_sec = time.perf_counter() - t0

    y_true_raw = np.concatenate(all_raw_true, axis=0)
    y_pred_raw = np.concatenate(all_raw_pred, axis=0)
    y_true_scaled = np.concatenate(all_scaled_true, axis=0)
    y_pred_scaled = np.concatenate(all_scaled_pred, axis=0)

    metrics = compute_nutrition_metrics(
        y_true_raw,
        y_pred_raw,
        target_names=scaler.target_columns,
        y_true_scaled=y_true_scaled,
        y_pred_scaled=y_pred_scaled,
        include_extended=True,
    )
    metrics["test_loss_scaled"] = round(total_loss / max(total_samples, 1), 5)

    return {
        "metrics": metrics,
        "y_true_raw": y_true_raw,
        "y_pred_raw": y_pred_raw,
        "dish_ids": all_ids,
        "num_samples": total_samples,
        "test_inference_seconds": round(elapsed_sec, 4),
        "ms_per_image": round((elapsed_sec / max(total_samples, 1)) * 1000.0, 3),
    }


def plot_nutrition_comparison_charts(
    per_target_df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """Create grouped bar charts comparing MAE, RMSE, and R^2 across targets and models."""
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = list(dict.fromkeys(per_target_df["target"].tolist()))
    models = list(dict.fromkeys(per_target_df["model"].tolist()))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    metrics_spec = [
        ("mae", "Per-Target MAE (Real Units, Lower Better)"),
        ("rmse", "Per-Target RMSE (Real Units, Lower Better)"),
        ("r2", "Per-Target R² (Higher Better)"),
    ]

    x = np.arange(len(targets))
    width = 0.8 / max(len(models), 1)

    for ax, (col, title) in zip(axes, metrics_spec):
        for m_idx, model_name in enumerate(models):
            sub = per_target_df[per_target_df["model"] == model_name].set_index("target")
            vals = [
                float(sub.loc[t, col]) if pd.notna(sub.loc[t, col]) else 0.0
                for t in targets
            ]
            offset = (m_idx - (len(models) - 1) / 2.0) * width
            ax.bar(x + offset, vals, width=width, label=model_name)

        ax.set_xticks(x)
        ax.set_xticklabels(targets, rotation=20, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)

    plt.tight_layout()
    chart_path = output_dir / "nutrition_mae_rmse_r2_comparison.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return chart_path


def run_nutrition_model_comparison(
    *,
    model_specs: Sequence[dict[str, Any]],
    scaler: NutritionTargetScaler,
    output_dir: Path,
    device: str = "cpu",
    save_chart: bool = True,
) -> dict[str, Any]:
    """Compare N0, N1, N2, and N3 on the exact same test split and export CSV/MD/JSON reports.

    Each item in `model_specs` must contain:
      - `label`: display name (e.g. "N0_EfficientNet-B0", "N1_ConvNeXt-Tiny", ...)
      - `config`: parsed YAML config dict for that model
      - `checkpoint`: Path to `best.pt`
      - `test_loader`: DataLoader for test split (identical dish_ids across all models)
      - `report_dir` (optional): Path to training report dir for training time lookup
      - `notes` (optional): short note describing controlled difference
    """
    if not model_specs:
        raise ValueError("`model_specs` must not be empty.")

    output_dir.mkdir(parents=True, exist_ok=True)
    target_names = scaler.target_columns
    reference_test_ids: Optional[list[str]] = None

    summary_rows: list[dict[str, Any]] = []
    per_target_rows: list[dict[str, Any]] = []
    predictions_by_model: dict[str, dict[str, Any]] = {}
    timing_batch_sizes: dict[str, int] = {}

    for spec in model_specs:
        label = str(spec["label"])
        cfg = spec["config"]
        ckpt_path = Path(spec["checkpoint"])
        test_loader: DataLoader = spec["test_loader"]
        rep_dir = Path(spec["report_dir"]) if spec.get("report_dir") else None
        notes = str(spec.get("notes", ""))

        model, ckpt = load_nutrition_model_for_eval(
            config=cfg,
            checkpoint_path=ckpt_path,
            scaler=scaler,
            device=device,
        )
        num_params = sum(p.numel() for p in model.parameters())
        train_meta = _read_training_summary_or_history(rep_dir, ckpt)
        train_cfg = cfg.get("training", {})
        eval_amp_dtype = (
            detect_runtime_environment(request_amp=bool(train_cfg.get("amp", True))).torch_dtype()
            if str(device).startswith("cuda")
            else None
        )

        eval_out = evaluate_nutrition_model_on_test(
            model,
            test_loader,
            scaler,
            device=device,
            loss_weights=train_cfg.get("loss_weights", [1.0] * len(target_names)),
            smooth_l1_beta=float(train_cfg.get("smooth_l1_beta", 1.0)),
            amp_dtype=eval_amp_dtype,
        )

        if reference_test_ids is None:
            reference_test_ids = eval_out["dish_ids"]
        elif eval_out["dish_ids"] != reference_test_ids:
            raise ValueError(
                f"Test split dish_id mismatch for {label}: all models must be evaluated on the exact same test set."
            )

        timing_batch_sizes[label] = int(getattr(test_loader, "batch_size", 0) or 0)
        m = eval_out["metrics"]
        model_cfg = cfg.get("model", {})

        summary_row: dict[str, Any] = {
            "model": label,
            "architecture": getattr(model, "architecture_name", type(model).__name__),
            "backbone": getattr(model, "backbone_name", model_cfg.get("backbone")),
            "num_parameters": int(num_params),
            "best_epoch": train_meta["best_epoch"],
            "best_val_mean_mae": (
                round(train_meta["best_val_mean_mae"], 4)
                if train_meta["best_val_mean_mae"] is not None
                else None
            ),
            "best_checkpoint": str(ckpt_path),
            "test_mean_mae_real_units": round(m["mean_mae"], 4),
            "test_mean_rmse_real_units": round(m["mean_rmse"], 4),
            "test_mean_r2": round(m["mean_r2"], 4) if m.get("mean_r2") is not None else None,
            "test_scaled_mean_mae_supp": (
                round(m["scaled_mean_mae"], 5) if m.get("scaled_mean_mae") is not None else None
            ),
            "test_scaled_mean_rmse_supp": (
                round(m["scaled_mean_rmse"], 5) if m.get("scaled_mean_rmse") is not None else None
            ),
            "training_time_seconds": train_meta["training_time_seconds"],
            "test_inference_seconds": eval_out["test_inference_seconds"],
            "ms_per_image": eval_out["ms_per_image"],
            "notes": notes,
        }
        for t in target_names:
            pt = m["per_target"][t]
            summary_row[f"{t}_mae"] = round(pt["mae"], 4)
            summary_row[f"{t}_rmse"] = round(pt["rmse"], 4)
            summary_row[f"{t}_r2"] = round(pt["r2"], 4) if pt["r2"] is not None else None
        summary_rows.append(summary_row)

        for t in target_names:
            pt = m["per_target"][t]
            per_target_rows.append(
                {
                    "model": label,
                    "target": t,
                    "unit": TARGET_UNITS.get(t, ""),
                    "mae": round(pt["mae"], 4),
                    "rmse": round(pt["rmse"], 4),
                    "r2": round(pt["r2"], 4) if pt["r2"] is not None else None,
                    "relative_mae": (
                        round(pt["relative_mae"], 6) if pt["relative_mae"] is not None else None
                    ),
                    "relative_mae_pct": (
                        round(pt["relative_mae_pct"], 2)
                        if pt["relative_mae_pct"] is not None
                        else None
                    ),
                    "relative_mae_denominator": RELATIVE_MAE_DENOMINATOR_DESC,
                    "bias": round(pt["bias"], 4),
                    "y_true_mean": round(pt["y_true_mean"], 4),
                    "y_pred_mean": round(pt["y_pred_mean"], 4),
                }
            )

        predictions_by_model[label] = {
            "y_true_raw": eval_out["y_true_raw"],
            "y_pred_raw": eval_out["y_pred_raw"],
            "metrics": m,
        }

    summary_df = pd.DataFrame(summary_rows)
    per_target_df = pd.DataFrame(per_target_rows)

    summary_csv = output_dir / "nutrition_comparison_summary.csv"
    per_target_csv = output_dir / "nutrition_per_target_comparison.csv"
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8")
    per_target_df.to_csv(per_target_csv, index=False, encoding="utf-8")

    chart_path = None
    if save_chart:
        chart_path = plot_nutrition_comparison_charts(per_target_df, output_dir)

    timing_method = (
        f"device={device}, torch.inference_mode(), eval() mode, "
        f"CUDA synchronize before/after full test loop (when CUDA), "
        f"wall-clock via time.perf_counter(), batch_sizes={timing_batch_sizes}, "
        f"num_test_samples={len(reference_test_ids or [])}"
    )

    md_lines = [
        "# So sánh Nutrition Estimation: N0 vs N1 vs N2 vs N3",
        "",
        "## 1. Quy chuẩn đánh giá công bằng",
        "",
        f"- **Số mẫu Test dùng chung:** `{len(reference_test_ids or [])}` ảnh RGB Cafe 1 (khớp thứ tự `dish_id` 100%).",
        f"- **Chuẩn hóa target:** `NutritionTargetScaler` fit chỉ trên `train` (`use_log1p={scaler.use_log1p}`); mọi MAE/RMSE/R²/Bias đều tính **sau khi `inverse_transform` về đơn vị gốc** (`kcal`, `g`).",
        f"- **Định nghĩa Relative MAE:** `{RELATIVE_MAE_DENOMINATOR_DESC}` (tránh chia cho 0 khi `carbohydrate` hoặc `fat` bằng 0).",
        "- **Chỉ số chuẩn hóa bổ sung:** `test_scaled_mean_mae_supp` và `test_scaled_mean_rmse_supp` chỉ mang tính tham khảo bổ sung, không thay thế chỉ số theo đơn vị thực.",
        f"- **Phương pháp đo Test Inference Time:** `{timing_method}`.",
        "",
        "## 2. Điểm khác biệt có chủ đích giữa các mô hình",
        "",
        "- **N0 (Baseline hiện có):** `EfficientNetB0Nutrition` (`efficientnet_b0`, giữ nguyên checkpoint hiện có, `lr=3e-4`).",
        "- **N1 (Backbone ConvNeXt):** `ConvNeXtTinyNutrition` (`convnext_tiny`, direct RGB $\\rightarrow$ 5 targets, `lr=1.5e-4`, `grad_clip_norm=1.0`, T4-safe grad accum).",
        "- **N2 (Backbone EfficientNetV2-S):** `EfficientNetV2SNutrition` (`tf_efficientnetv2_s`, cùng protocol với N1).",
        "- **N3 (Nghiên cứu chính — Multi-task):** `ConvNeXtTinyMultitaskNutrition` (`convnext_tiny` + 89-class Recognition head + 5 Nutrition heads, khởi tạo backbone từ ConvNeXt-Tiny Recognition nếu tương thích, train có masked BCE loss trên tập train, cùng split/resolution/scaler/regression loss với N1).",
        "",
        "## 3. Bảng tổng hợp (Test Split)",
        "",
        _df_to_md(summary_df),
        "",
        "## 4. Kết quả chi tiết theo từng target (đơn vị thực)",
        "",
        _df_to_md(
            per_target_df[
                ["model", "target", "unit", "mae", "rmse", "r2", "relative_mae_pct", "bias"]
            ]
        ),
        "",
    ]
    report_md_path = output_dir / "nutrition_comparison_report.md"
    report_md_path.write_text("\n".join(md_lines), encoding="utf-8")

    summary_json_payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "num_test_samples": len(reference_test_ids or []),
        "relative_mae_denominator": RELATIVE_MAE_DENOMINATOR_DESC,
        "inference_timing_method": timing_method,
        "summary": summary_rows,
        "per_target": per_target_rows,
        "artifacts": {
            "summary_csv": str(summary_csv),
            "per_target_csv": str(per_target_csv),
            "comparison_report_md": str(report_md_path),
            "comparison_chart_png": str(chart_path) if chart_path is not None else None,
        },
    }
    summary_json_path = output_dir / "nutrition_comparison_summary.json"
    summary_json_path.write_text(json.dumps(summary_json_payload, indent=2), encoding="utf-8")
    summary_json_payload["artifacts"]["comparison_summary_json"] = str(summary_json_path)

    return {
        "summary_df": summary_df,
        "per_target_df": per_target_df,
        "predictions_by_model": predictions_by_model,
        "test_dish_ids": reference_test_ids,
        "artifacts": summary_json_payload["artifacts"],
    }

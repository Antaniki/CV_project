"""Controlled evaluation and comparison for Recognition B0 vs B2 (no retraining).

Evaluates existing `best.pt` checkpoints on the exact same validation split with:
- Global threshold tuning on validation
- Per-class threshold tuning on validation (testing min_support = 5, 15, 20)

Selects the best configuration per model strictly on validation Macro F1, then
evaluates the test set ONCE and exports comparison CSVs and a Markdown report
without overwriting any existing checkpoint or experiment metrics.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.evaluation.classification_metrics import (
    compute_multilabel_metrics,
    tune_per_class_thresholds_on_validation,
    tune_threshold_on_validation,
)
from src.recognition.model import EfficientNetB0Recognition, EfficientNetB2Recognition


@torch.no_grad()
def predict_probabilities(
    model: nn.Module,
    loader: DataLoader,
    device: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Run inference and return (y_true, y_prob, dish_ids)."""
    model.eval()
    all_true: list[np.ndarray] = []
    all_prob: list[np.ndarray] = []
    all_ids: list[str] = []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        logits = model(images)
        all_prob.append(torch.sigmoid(logits).cpu().numpy())
        all_true.append(batch["labels"].cpu().numpy())
        all_ids.extend(list(batch["dish_id"]))

    return (
        np.concatenate(all_true, axis=0),
        np.concatenate(all_prob, axis=0),
        all_ids,
    )


def evaluate_threshold_configs_on_val(
    val_true: np.ndarray,
    val_prob: np.ndarray,
    *,
    model_label: str,
    candidates: Sequence[float] = (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7),
    min_supports: Sequence[int] = (5, 15, 20),
    class_names: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate global and per-class thresholds on val; return ablation rows and best config."""
    configs_evaluated: list[dict[str, Any]] = []

    # 1. Global threshold
    g_thresh, g_metrics = tune_threshold_on_validation(
        val_true, val_prob, candidates=candidates, class_names=class_names
    )
    configs_evaluated.append(
        {
            "model": model_label,
            "strategy": "global",
            "min_support": None,
            "threshold_summary": f"global={g_thresh:.2f}",
            "threshold_value": g_thresh,
            "val_macro_f1": g_metrics["macro_f1"],
            "val_micro_f1": g_metrics["micro_f1"],
            "val_macro_precision": g_metrics["macro_precision"],
            "val_macro_recall": g_metrics["macro_recall"],
            "val_micro_precision": g_metrics["micro_precision"],
            "val_micro_recall": g_metrics["micro_recall"],
            "metrics": g_metrics,
        }
    )

    # 2. Per-class thresholds across min_supports
    for ms in min_supports:
        pc_thresh, pc_metrics = tune_per_class_thresholds_on_validation(
            val_true,
            val_prob,
            candidates=candidates,
            min_support=int(ms),
            class_names=class_names,
        )
        configs_evaluated.append(
            {
                "model": model_label,
                "strategy": f"per_class_min_sup_{ms}",
                "min_support": int(ms),
                "threshold_summary": f"per_class(min_sup={ms}, med={float(np.median(pc_thresh)):.2f})",
                "threshold_value": pc_thresh,
                "val_macro_f1": pc_metrics["macro_f1"],
                "val_micro_f1": pc_metrics["micro_f1"],
                "val_macro_precision": pc_metrics["macro_precision"],
                "val_macro_recall": pc_metrics["macro_recall"],
                "val_micro_precision": pc_metrics["micro_precision"],
                "val_micro_recall": pc_metrics["micro_recall"],
                "metrics": pc_metrics,
            }
        )

    best_cfg = max(configs_evaluated, key=lambda r: r["val_macro_f1"])
    return configs_evaluated, best_cfg


def build_per_class_comparison_df(
    b0_metrics: dict[str, Any],
    b2_metrics: dict[str, Any],
) -> pd.DataFrame:
    """Create per-class F1/Precision/Recall comparison DataFrame between B0 and B2."""
    b0_pc = b0_metrics["per_class"]
    b2_pc = b2_metrics["per_class"]
    rows = []
    for cls_name, m0 in b0_pc.items():
        m2 = b2_pc[cls_name]
        rows.append(
            {
                "class_name": cls_name,
                "support": int(m0["support"]),
                "b0_f1": round(float(m0["f1"]), 6),
                "b0_precision": round(float(m0["precision"]), 6),
                "b0_recall": round(float(m0["recall"]), 6),
                "b2_f1": round(float(m2["f1"]), 6),
                "b2_precision": round(float(m2["precision"]), 6),
                "b2_recall": round(float(m2["recall"]), 6),
                "delta_f1": round(float(m2["f1"]) - float(m0["f1"]), 6),
            }
        )
    return pd.DataFrame(rows).sort_values("delta_f1", ascending=False).reset_index(drop=True)


def run_recognition_comparison(
    *,
    b0_checkpoint: Path,
    b2_checkpoint: Path,
    b0_val_loader: DataLoader,
    b0_test_loader: DataLoader,
    b2_val_loader: DataLoader,
    b2_test_loader: DataLoader,
    class_names: Sequence[str],
    output_dir: Path,
    device: str = "cpu",
    b0_pretrained: bool = False,
    b2_pretrained: bool = False,
    min_supports: Sequence[int] = (5, 15, 20),
) -> dict[str, Any]:
    """Load B0 & B2 best.pt checkpoints, tune thresholds on val, test ONCE, export CSVs."""
    output_dir.mkdir(parents=True, exist_ok=True)

    b0_model = EfficientNetB0Recognition(
        num_classes=len(class_names), pretrained=b0_pretrained
    ).to(device)
    b0_ckpt = torch.load(b0_checkpoint, map_location=device)
    b0_model.load_state_dict(b0_ckpt["model_state_dict"])

    b2_model = EfficientNetB2Recognition(
        num_classes=len(class_names), pretrained=b2_pretrained
    ).to(device)
    b2_ckpt = torch.load(b2_checkpoint, map_location=device)
    b2_model.load_state_dict(b2_ckpt["model_state_dict"])

    # 1. Validation inference (identical val dish_ids)
    b0_val_true, b0_val_prob, b0_val_ids = predict_probabilities(b0_model, b0_val_loader, device)
    b2_val_true, b2_val_prob, b2_val_ids = predict_probabilities(b2_model, b2_val_loader, device)
    assert b0_val_ids == b2_val_ids, "Validation split dish_id mismatch between B0 and B2!"

    b0_ablation, b0_best = evaluate_threshold_configs_on_val(
        b0_val_true,
        b0_val_prob,
        model_label="EfficientNet-B0",
        min_supports=min_supports,
        class_names=class_names,
    )
    b2_ablation, b2_best = evaluate_threshold_configs_on_val(
        b2_val_true,
        b2_val_prob,
        model_label="EfficientNet-B2",
        min_supports=min_supports,
        class_names=class_names,
    )

    # 2. One-shot Test evaluation using validation-selected configs
    b0_test_true, b0_test_prob, b0_test_ids = predict_probabilities(b0_model, b0_test_loader, device)
    b2_test_true, b2_test_prob, b2_test_ids = predict_probabilities(b2_model, b2_test_loader, device)
    assert b0_test_ids == b2_test_ids, "Test split dish_id mismatch between B0 and B2!"

    b0_test_metrics = compute_multilabel_metrics(
        b0_test_true,
        b0_test_prob,
        threshold=b0_best["threshold_value"],
        class_names=class_names,
    )
    b2_test_metrics = compute_multilabel_metrics(
        b2_test_true,
        b2_test_prob,
        threshold=b2_best["threshold_value"],
        class_names=class_names,
    )

    # 3. Export CSVs and Markdown report
    val_ablation_df = pd.DataFrame(
        [
            {
                k: v
                for k, v in row.items()
                if k not in {"metrics", "threshold_value"}
            }
            for row in (b0_ablation + b2_ablation)
        ]
    )
    val_ablation_path = output_dir / "val_threshold_ablation.csv"
    val_ablation_df.to_csv(val_ablation_path, index=False, encoding="utf-8")

    test_comp_df = pd.DataFrame(
        [
            {
                "model": "EfficientNet-B0",
                "selected_strategy": b0_best["strategy"],
                "val_macro_f1": round(b0_best["val_macro_f1"], 6),
                "test_macro_f1": round(b0_test_metrics["macro_f1"], 6),
                "test_micro_f1": round(b0_test_metrics["micro_f1"], 6),
                "test_macro_precision": round(b0_test_metrics["macro_precision"], 6),
                "test_macro_recall": round(b0_test_metrics["macro_recall"], 6),
                "test_micro_precision": round(b0_test_metrics["micro_precision"], 6),
                "test_micro_recall": round(b0_test_metrics["micro_recall"], 6),
                "zero_f1_classes": sum(
                    1 for c in b0_test_metrics["per_class"].values() if c["f1"] == 0
                ),
            },
            {
                "model": "EfficientNet-B2",
                "selected_strategy": b2_best["strategy"],
                "val_macro_f1": round(b2_best["val_macro_f1"], 6),
                "test_macro_f1": round(b2_test_metrics["macro_f1"], 6),
                "test_micro_f1": round(b2_test_metrics["micro_f1"], 6),
                "test_macro_precision": round(b2_test_metrics["macro_precision"], 6),
                "test_macro_recall": round(b2_test_metrics["macro_recall"], 6),
                "test_micro_precision": round(b2_test_metrics["micro_precision"], 6),
                "test_micro_recall": round(b2_test_metrics["micro_recall"], 6),
                "zero_f1_classes": sum(
                    1 for c in b2_test_metrics["per_class"].values() if c["f1"] == 0
                ),
            },
        ]
    )
    test_comp_path = output_dir / "test_model_comparison.csv"
    test_comp_df.to_csv(test_comp_path, index=False, encoding="utf-8")

    per_class_df = build_per_class_comparison_df(b0_test_metrics, b2_test_metrics)
    per_class_path = output_dir / "per_class_f1_comparison.csv"
    per_class_df.to_csv(per_class_path, index=False, encoding="utf-8")

    report_md = _render_comparison_markdown(val_ablation_df, test_comp_df, per_class_df)
    report_path = output_dir / "recognition_comparison_report.md"
    report_path.write_text(report_md, encoding="utf-8")

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "b0_selected_strategy": b0_best["strategy"],
        "b2_selected_strategy": b2_best["strategy"],
        "b0_test_metrics": b0_test_metrics,
        "b2_test_metrics": b2_test_metrics,
        "artifacts": {
            "val_threshold_ablation_csv": str(val_ablation_path),
            "test_model_comparison_csv": str(test_comp_path),
            "per_class_f1_comparison_csv": str(per_class_path),
            "comparison_report_md": str(report_path),
        },
    }
    summary_path = output_dir / "comparison_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["artifacts"]["comparison_summary_json"] = str(summary_path)
    return summary


def _df_to_md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def _render_comparison_markdown(
    val_ablation_df: pd.DataFrame,
    test_comp_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
) -> str:
    lines = [
        "# Báo cáo so sánh Recognition: EfficientNet-B0 vs EfficientNet-B2",
        "",
        "## 1. Validation Threshold Ablation (chọn cấu hình trên tập Val)",
        "",
        _df_to_md(val_ablation_df),
        "",
        "## 2. Đánh giá Test một lần (theo cấu hình tối ưu trên Val)",
        "",
        _df_to_md(test_comp_df),
        "",
        "## 3. Top 10 lớp cải thiện mạnh nhất (B2 vs B0 trên Test)",
        "",
        _df_to_md(per_class_df.head(10)),
        "",
        "## 4. Top 10 lớp giảm nhiều nhất (B2 vs B0 trên Test)",
        "",
        _df_to_md(per_class_df.tail(10)),
        "",
    ]
    return "\n".join(lines)

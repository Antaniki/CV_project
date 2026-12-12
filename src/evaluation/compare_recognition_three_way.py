"""Three-way controlled evaluation and comparison: EfficientNet-B0 vs EfficientNet-B2 vs ConvNeXt-Tiny.

Kept separate from `src/evaluation/compare_recognition.py` so existing B0-vs-B2
comparison code and historical reports remain completely untouched.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.evaluation.classification_metrics import compute_multilabel_metrics
from src.evaluation.compare_recognition import (
    _df_to_md,
    evaluate_threshold_configs_on_val,
    predict_probabilities,
)
from src.recognition.model import (
    ConvNeXtTinyRecognition,
    EfficientNetB0Recognition,
    EfficientNetB2Recognition,
)
from src.recognition.trainer_convnext import compute_multilabel_map


def _read_training_seconds(report_dir: Optional[Path]) -> Optional[float]:
    if report_dir is None:
        return None
    summary_path = report_dir / "training_summary.json"
    if summary_path.is_file():
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            if payload.get("total_training_seconds") is not None:
                return float(payload["total_training_seconds"])
        except Exception:  # noqa: BLE001
            pass
    hist_csv = report_dir / "history.csv"
    if hist_csv.is_file():
        try:
            df = pd.read_csv(hist_csv)
            if "epoch_seconds" in df.columns:
                return round(float(df["epoch_seconds"].sum()), 2)
        except Exception:  # noqa: BLE001
            pass
    return None


def _load_model_for_eval(
    *,
    arch_key: str,
    checkpoint_path: Path,
    num_classes: int,
    device: str,
    pretrained: bool = False,
) -> nn.Module:
    if arch_key == "efficientnet_b0":
        model: nn.Module = EfficientNetB0Recognition(
            num_classes=num_classes, pretrained=pretrained
        ).to(device)
    elif arch_key == "efficientnet_b2":
        model = EfficientNetB2Recognition(
            num_classes=num_classes, pretrained=pretrained
        ).to(device)
    elif arch_key == "convnext_tiny":
        model = ConvNeXtTinyRecognition(
            num_classes=num_classes, pretrained=pretrained
        ).to(device)
    else:
        raise ValueError(f"Unsupported arch_key: {arch_key!r}")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model


def run_three_way_recognition_comparison(
    *,
    model_specs: Sequence[dict[str, Any]],
    class_names: Sequence[str],
    output_dir: Path,
    device: str = "cpu",
    min_supports: Sequence[int] = (5, 15, 20),
) -> dict[str, Any]:
    """Compare EfficientNet-B0, EfficientNet-B2, and ConvNeXt-Tiny on identical val/test splits.

    Each item in `model_specs` must contain:
      - `label`: display name (e.g. "EfficientNet-B0", "EfficientNet-B2", "ConvNeXt-Tiny")
      - `arch_key`: "efficientnet_b0" | "efficientnet_b2" | "convnext_tiny"
      - `checkpoint`: Path to `best.pt`
      - `val_loader`: DataLoader for validation split
      - `test_loader`: DataLoader for test split
      - `report_dir` (optional): Path to training report dir for training_seconds lookup
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    num_classes = len(class_names)

    all_ablation_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    per_class_metrics_by_model: dict[str, dict[str, Any]] = {}
    reference_val_ids: Optional[list[str]] = None
    reference_test_ids: Optional[list[str]] = None

    for spec in model_specs:
        label = str(spec["label"])
        arch_key = str(spec["arch_key"])
        ckpt_path = Path(spec["checkpoint"])
        val_loader: DataLoader = spec["val_loader"]
        test_loader: DataLoader = spec["test_loader"]
        rep_dir = Path(spec["report_dir"]) if spec.get("report_dir") else None

        model = _load_model_for_eval(
            arch_key=arch_key,
            checkpoint_path=ckpt_path,
            num_classes=num_classes,
            device=device,
            pretrained=False,
        )
        num_params = sum(p.numel() for p in model.parameters())

        val_true, val_prob, val_ids = predict_probabilities(model, val_loader, device)
        if reference_val_ids is None:
            reference_val_ids = val_ids
        else:
            assert val_ids == reference_val_ids, f"Validation dish_id mismatch for {label}"

        ablation, best_cfg = evaluate_threshold_configs_on_val(
            val_true,
            val_prob,
            model_label=label,
            min_supports=min_supports,
            class_names=class_names,
        )
        all_ablation_rows.extend(ablation)

        t_inf0 = time.time()
        test_true, test_prob, test_ids = predict_probabilities(model, test_loader, device)
        inference_seconds = round(time.time() - t_inf0, 3)
        if reference_test_ids is None:
            reference_test_ids = test_ids
        else:
            assert test_ids == reference_test_ids, f"Test dish_id mismatch for {label}"

        test_m = compute_multilabel_metrics(
            test_true,
            test_prob,
            threshold=best_cfg["threshold_value"],
            class_names=class_names,
        )
        map_scores = compute_multilabel_map(test_true, test_prob)
        per_class_metrics_by_model[label] = test_m

        comparison_rows.append(
            {
                "model": label,
                "selected_strategy": best_cfg["strategy"],
                "val_macro_f1": round(float(best_cfg["val_macro_f1"]), 6),
                "test_macro_f1": round(float(test_m["macro_f1"]), 6),
                "test_micro_f1": round(float(test_m["micro_f1"]), 6),
                "test_macro_precision": round(float(test_m["macro_precision"]), 6),
                "test_macro_recall": round(float(test_m["macro_recall"]), 6),
                "test_micro_precision": round(float(test_m["micro_precision"]), 6),
                "test_micro_recall": round(float(test_m["micro_recall"]), 6),
                "test_macro_map": map_scores["macro_map"],
                "zero_f1_classes": sum(
                    1 for c in test_m["per_class"].values() if c["f1"] == 0
                ),
                "num_parameters": int(num_params),
                "training_time_seconds": _read_training_seconds(rep_dir),
                "test_inference_seconds": inference_seconds,
            }
        )

    ablation_df = pd.DataFrame(
        [
            {k: v for k, v in row.items() if k not in {"metrics", "threshold_value"}}
            for row in all_ablation_rows
        ]
    )
    ablation_csv = output_dir / "three_way_val_threshold_ablation.csv"
    ablation_df.to_csv(ablation_csv, index=False, encoding="utf-8")

    comp_df = pd.DataFrame(comparison_rows)
    comp_csv = output_dir / "three_way_test_comparison.csv"
    comp_df.to_csv(comp_csv, index=False, encoding="utf-8")

    # Per-class F1 table across all compared models
    per_class_rows = []
    first_label = str(model_specs[0]["label"])
    for cls_name in class_names:
        row: dict[str, Any] = {
            "class_name": cls_name,
            "support": int(per_class_metrics_by_model[first_label]["per_class"][cls_name]["support"]),
        }
        for spec in model_specs:
            lbl = str(spec["label"])
            slug = lbl.lower().replace("-", "_").replace(" ", "_")
            pc = per_class_metrics_by_model[lbl]["per_class"][cls_name]
            row[f"{slug}_f1"] = round(float(pc["f1"]), 6)
            row[f"{slug}_precision"] = round(float(pc["precision"]), 6)
            row[f"{slug}_recall"] = round(float(pc["recall"]), 6)
        per_class_rows.append(row)

    per_class_df = pd.DataFrame(per_class_rows)
    per_class_csv = output_dir / "three_way_per_class_f1.csv"
    per_class_df.to_csv(per_class_csv, index=False, encoding="utf-8")

    md_lines = [
        "# So sánh Recognition: EfficientNet-B0 vs EfficientNet-B2 vs ConvNeXt-Tiny",
        "",
        "## 1. Validation Threshold Ablation (chọn cấu hình trên tập Val)",
        "",
        _df_to_md(ablation_df),
        "",
        "## 2. Đánh giá Test một lần (theo cấu hình tối ưu trên Val)",
        "",
        _df_to_md(comp_df),
        "",
    ]
    report_md_path = output_dir / "three_way_comparison_report.md"
    report_md_path.write_text("\n".join(md_lines), encoding="utf-8")

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "comparison": comparison_rows,
        "artifacts": {
            "val_threshold_ablation_csv": str(ablation_csv),
            "test_comparison_csv": str(comp_csv),
            "per_class_f1_csv": str(per_class_csv),
            "comparison_report_md": str(report_md_path),
        },
    }
    summary_json = output_dir / "three_way_comparison_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["artifacts"]["comparison_summary_json"] = str(summary_json)
    return summary

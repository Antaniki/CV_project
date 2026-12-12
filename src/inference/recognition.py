"""Inference, threshold reconstruction, visualization, and export for Food Ingredient Recognition."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader

from src.data.datasets import resolve_dish_image_path
from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD, build_rgb_transforms
from src.evaluation.compare_recognition import evaluate_threshold_configs_on_val, predict_probabilities
from src.recognition.model import EfficientNetB0Recognition, EfficientNetB2Recognition

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def load_taxonomy(taxonomy_json: Path) -> tuple[list[str], dict[str, int]]:
    """Load ordered ingredient class names and name->index mapping from taxonomy JSON."""
    if not taxonomy_json.is_file():
        raise FileNotFoundError(f"Recognition taxonomy JSON not found: {taxonomy_json}")

    payload = json.loads(taxonomy_json.read_text(encoding="utf-8"))
    classes = sorted(payload["classes"], key=lambda item: int(item["index"]))
    expected_indices = list(range(len(classes)))
    actual_indices = [int(item["index"]) for item in classes]
    if actual_indices != expected_indices:
        raise ValueError(
            f"Taxonomy indices must be contiguous 0..{len(classes) - 1}, got {actual_indices[:10]}..."
        )

    expected_num = payload.get("num_classes")
    if expected_num is not None and int(expected_num) != len(classes):
        raise ValueError(
            f"Taxonomy num_classes={expected_num} does not match len(classes)={len(classes)}"
        )

    class_names = [str(item["name"]) for item in classes]
    class_to_idx = {str(item["name"]): int(item["index"]) for item in classes}
    return class_names, class_to_idx


def resolve_eval_input_size(
    model_name: str,
    dataloader_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
) -> int:
    """Resolve exact evaluation input resolution matching the model's training config."""
    if "image" in model_cfg and "input_size" in model_cfg["image"]:
        return int(model_cfg["image"]["input_size"])
    if model_name == "efficientnet_b2":
        return 260
    return int(dataloader_cfg["image"]["input_size"])


def build_recognition_eval_transform(
    model_name: str,
    dataloader_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
) -> tuple[Callable[[Image.Image], torch.Tensor], int]:
    """Build deterministic eval/inference RGB preprocessing matching training."""
    input_size = resolve_eval_input_size(model_name, dataloader_cfg, model_cfg)
    image_cfg = dataloader_cfg.get("image", {})
    mean = tuple(float(x) for x in image_cfg.get("imagenet_mean", IMAGENET_MEAN))
    std = tuple(float(x) for x in image_cfg.get("imagenet_std", IMAGENET_STD))
    transform = build_rgb_transforms(
        "eval",
        input_size=input_size,
        mean=mean,
        std=std,
    )
    return transform, input_size


def _state_dict_looks_like_timm(state_dict: dict[str, Any]) -> bool:
    return any(
        k.startswith("backbone.conv_stem.") or k.startswith("backbone.blocks.")
        for k in state_dict
    )


def load_recognition_model_from_checkpoint(
    checkpoint_path: Path,
    *,
    model_name: str,
    num_classes: int,
    device: str = "cpu",
    dropout: Optional[float] = None,
    allow_fallback: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load trained recognition model strictly; never silently use a fallback backbone."""
    if model_name not in {"efficientnet_b0", "efficientnet_b2"}:
        raise ValueError(f"Unsupported model_name: {model_name!r}")

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. "
            "Please verify the path or mount Google Drive before running inference."
        )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if "model_state_dict" not in checkpoint:
        raise KeyError(f"Checkpoint {checkpoint_path} is missing 'model_state_dict'.")

    state_dict = checkpoint["model_state_dict"]
    ckpt_cfg = checkpoint.get("config", {})
    ckpt_model_cfg = ckpt_cfg.get("model", {}) if isinstance(ckpt_cfg, dict) else {}

    ckpt_backbone = ckpt_model_cfg.get("backbone")
    if ckpt_backbone is not None and ckpt_backbone != model_name:
        raise ValueError(
            f"Checkpoint backbone mismatch for {checkpoint_path}: "
            f"expected {model_name!r}, found {ckpt_backbone!r}."
        )

    ckpt_num_classes = ckpt_model_cfg.get("num_classes")
    if ckpt_num_classes is not None and int(ckpt_num_classes) != num_classes:
        raise ValueError(
            f"Checkpoint num_classes mismatch for {checkpoint_path}: "
            f"expected {num_classes}, found {ckpt_num_classes}."
        )

    head_weight = state_dict.get("head.1.weight")
    if head_weight is not None and int(head_weight.shape[0]) != num_classes:
        raise ValueError(
            f"Checkpoint head output dim mismatch: expected {num_classes}, "
            f"found {int(head_weight.shape[0])}."
        )

    if not allow_fallback and _state_dict_looks_like_timm(state_dict):
        try:
            import timm  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                f"Cannot load trained {model_name} checkpoint ({checkpoint_path}) because `timm` "
                "is not installed. Install `timm` (`pip install timm`) — silent fallback "
                "backbone is disabled."
            ) from exc

    resolved_dropout = (
        float(dropout)
        if dropout is not None
        else float(ckpt_model_cfg.get("dropout", 0.3 if model_name == "efficientnet_b2" else 0.2))
    )

    if model_name == "efficientnet_b2":
        model: nn.Module = EfficientNetB2Recognition(
            num_classes=num_classes,
            pretrained=False,
            dropout=resolved_dropout,
        )
    else:
        model = EfficientNetB0Recognition(
            num_classes=num_classes,
            pretrained=False,
            dropout=resolved_dropout,
        )

    backbone_source = getattr(model, "backbone_source", "")
    if not allow_fallback and backbone_source.startswith("fallback:"):
        raise RuntimeError(
            f"Refusing to use fallback backbone ({backbone_source}) for checkpoint {checkpoint_path}. "
            "Install `timm` or `torchvision` matching the trained architecture."
        )

    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Architecture/state_dict mismatch when loading {checkpoint_path} into {model_name} "
            f"(backbone_source={backbone_source}): {exc}"
        ) from exc

    model.to(device)
    model.eval()
    return model, checkpoint


def resolve_validation_thresholds(
    *,
    model: Optional[nn.Module],
    model_name: str,
    model_label: str,
    val_loader: Optional[DataLoader],
    class_names: Sequence[str],
    candidates: Sequence[float],
    min_supports: Sequence[int] = (5, 15, 20),
    device: str = "cpu",
    threshold_cache_path: Optional[Path] = None,
    force_recompute: bool = False,
) -> dict[str, Any]:
    """Load cached validation-tuned thresholds or reconstruct them strictly on the val split."""
    if (
        threshold_cache_path is not None
        and threshold_cache_path.is_file()
        and not force_recompute
    ):
        cached = json.loads(threshold_cache_path.read_text(encoding="utf-8"))
        cached_thresholds = cached.get("thresholds", [])
        if (
            cached.get("model_name") == model_name
            and len(cached_thresholds) == len(class_names)
        ):
            return cached

    if model is None or val_loader is None:
        raise RuntimeError(
            f"Threshold vector for {model_label} is not cached at {threshold_cache_path} and "
            "validation DataLoader is unavailable. Cannot reconstruct thresholds without val split "
            "(test/demo images must never be used to tune thresholds)."
        )

    val_true, val_prob, _ = predict_probabilities(model, val_loader, device)
    ablation_rows, best_cfg = evaluate_threshold_configs_on_val(
        val_true,
        val_prob,
        model_label=model_label,
        candidates=candidates,
        min_supports=min_supports,
        class_names=class_names,
    )

    thresh_val = best_cfg["threshold_value"]
    if isinstance(thresh_val, (int, float)):
        thresholds = [float(thresh_val)] * len(class_names)
    else:
        thresholds = [float(x) for x in thresh_val]

    payload: dict[str, Any] = {
        "model_name": model_name,
        "model_label": model_label,
        "strategy": str(best_cfg["strategy"]),
        "threshold_summary": str(best_cfg["threshold_summary"]),
        "val_macro_f1": float(best_cfg["val_macro_f1"]),
        "val_micro_f1": float(best_cfg["val_micro_f1"]),
        "thresholds": thresholds,
        "ablation": [
            {k: v for k, v in row.items() if k not in {"metrics", "threshold_value"}}
            for row in ablation_rows
        ],
    }

    if threshold_cache_path is not None:
        threshold_cache_path.parent.mkdir(parents=True, exist_ok=True)
        threshold_cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


def select_test_samples(
    index_csv: Path,
    *,
    dish_ids: Optional[Sequence[str]] = None,
    num_random: int = 4,
    seed: int = 42,
    image_root: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Select test-set dishes by explicit dish_id list or reproducible random sampling."""
    if not index_csv.is_file():
        raise FileNotFoundError(f"Recognition index CSV not found: {index_csv}")

    df = pd.read_csv(index_csv)
    test_df = df[df["prepared_split"] == "test"].reset_index(drop=True)
    if test_df.empty:
        raise ValueError(f"No rows with prepared_split == 'test' in {index_csv}")

    if dish_ids:
        requested = [str(d).strip() for d in dish_ids if str(d).strip()]
        available = set(test_df["dish_id"].astype(str))
        missing = [d for d in requested if d not in available]
        if missing:
            raise ValueError(f"Requested dish_id(s) not found in test split: {missing}")
        order_map = {d: i for i, d in enumerate(requested)}
        selected_df = test_df[test_df["dish_id"].astype(str).isin(requested)].copy()
        selected_df["_order"] = selected_df["dish_id"].astype(str).map(order_map)
        selected_df = selected_df.sort_values("_order").drop(columns=["_order"])
    else:
        n = min(max(1, int(num_random)), len(test_df))
        selected_df = test_df.sample(n=n, random_state=int(seed)).reset_index(drop=True)

    samples: list[dict[str, Any]] = []
    for row in selected_df.itertuples(index=False):
        dish_id = str(row.dish_id)
        img_path = resolve_dish_image_path(dish_id, str(row.image_path), image_root=image_root)
        if not img_path.is_file():
            raise FileNotFoundError(f"Test RGB image not found: {img_path}")
        gt_labels = json.loads(str(row.recognition_labels_json))
        samples.append(
            {
                "image_name": dish_id,
                "image_path": img_path,
                "source": "test_set",
                "ground_truth": [str(x) for x in gt_labels],
            }
        )
    return samples


def prepare_external_samples(image_paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Validate and wrap external JPG/JPEG/PNG image paths for inference."""
    samples: list[dict[str, Any]] = []
    for raw_path in image_paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Uploaded/external image not found: {path}")
        if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(
                f"Unsupported image format {path.suffix!r} for {path.name}. "
                f"Supported formats: {sorted(SUPPORTED_IMAGE_EXTENSIONS)}"
            )
        samples.append(
            {
                "image_name": path.name,
                "image_path": path,
                "source": "external_upload",
                "ground_truth": None,
            }
        )
    return samples


def predict_single_image(
    *,
    model: nn.Module,
    image_path: Path,
    transform: Callable[[Image.Image], torch.Tensor],
    class_names: Sequence[str],
    thresholds: Sequence[float] | float,
    device: str = "cpu",
    top_k: int = 10,
    image_name: Optional[str] = None,
    source: str = "unknown",
    ground_truth: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Run eval-mode inference on one RGB image and return uncalibrated sigmoid scores."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    with Image.open(image_path) as img:
        rgb_image = img.convert("RGB")

    input_tensor = transform(rgb_image).unsqueeze(0).to(device)
    model.eval()
    with torch.inference_mode():
        logits = model(input_tensor)
        scores = torch.sigmoid(logits).squeeze(0).detach().cpu().numpy()

    if isinstance(thresholds, (int, float)):
        thresh_vec = np.full(len(class_names), float(thresholds), dtype=np.float32)
    else:
        thresh_vec = np.asarray(thresholds, dtype=np.float32)
        if thresh_vec.shape[0] != len(class_names):
            raise ValueError(
                f"Threshold vector length {thresh_vec.shape[0]} != num_classes {len(class_names)}"
            )

    order = np.argsort(-scores)
    predicted: list[dict[str, Any]] = []
    top_k_items: list[dict[str, Any]] = []

    for rank, idx in enumerate(order):
        score_val = float(scores[idx])
        thresh_val = float(thresh_vec[idx])
        above = score_val >= thresh_val
        entry = {
            "label": str(class_names[idx]),
            "score": score_val,
            "threshold": thresh_val,
            "above_threshold": bool(above),
        }
        if above:
            predicted.append(entry)
        if rank < top_k:
            top_k_items.append(entry)

    result: dict[str, Any] = {
        "image_name": image_name or image_path.name,
        "image_path": str(image_path),
        "source": source,
        "rgb_image": rgb_image,
        "predicted": predicted,
        "top_k": top_k_items,
        "ground_truth": list(ground_truth) if ground_truth is not None else None,
        "tp": None,
        "fp": None,
        "fn": None,
    }

    if ground_truth is not None:
        gt_set = {str(x) for x in ground_truth}
        pred_set = {item["label"] for item in predicted}
        result["tp"] = sorted(pred_set & gt_set)
        result["fp"] = sorted(pred_set - gt_set)
        result["fn"] = sorted(gt_set - pred_set)

    return result


def visualize_predictions(
    results: Sequence[dict[str, Any]],
    *,
    model_label: str,
    threshold_strategy: str,
    output_path: Optional[Path] = None,
    show: bool = True,
) -> Optional[Path]:
    """Render original images, predicted ingredients, Top-10 sigmoid scores, and TP/FP/FN."""
    if not results:
        raise ValueError("Cannot visualize empty results list.")

    n = len(results)
    fig, axes = plt.subplots(
        nrows=n,
        ncols=2,
        figsize=(15, 5.2 * n),
        gridspec_kw={"width_ratios": [1.05, 1.35]},
    )
    if n == 1:
        axes = np.asarray([axes])

    for row_idx, res in enumerate(results):
        ax_img = axes[row_idx, 0]
        ax_bar = axes[row_idx, 1]

        ax_img.imshow(res["rgb_image"])
        ax_img.axis("off")

        pred_str = (
            ", ".join(f"{p['label']} ({p['score']:.2f})" for p in res["predicted"])
            if res["predicted"]
            else "(không có nhãn nào vượt ngưỡng)"
        )
        title_lines = [
            f"{res['image_name']} [{res['source']}]",
            f"Predicted ingredients: {pred_str}",
        ]
        if res["ground_truth"] is not None:
            tp_str = ", ".join(res["tp"]) if res["tp"] else "—"
            fp_str = ", ".join(res["fp"]) if res["fp"] else "—"
            fn_str = ", ".join(res["fn"]) if res["fn"] else "—"
            title_lines.append(f"TP: {tp_str}")
            title_lines.append(f"FP: {fp_str} | FN: {fn_str}")
        else:
            title_lines.append(
                "Note: External image (outside Nutrition5k; domain shift possible)"
            )
        ax_img.set_title("\n".join(title_lines), fontsize=9.5, loc="left", pad=8)

        top_k = list(reversed(res["top_k"]))
        labels = [item["label"] for item in top_k]
        scores = [item["score"] for item in top_k]
        thresholds = [item["threshold"] for item in top_k]
        gt_set = set(res["ground_truth"]) if res["ground_truth"] is not None else None

        colors = []
        for item in top_k:
            if gt_set is not None:
                if item["above_threshold"] and item["label"] in gt_set:
                    colors.append("#2ca02c")  # TP
                elif item["above_threshold"]:
                    colors.append("#d62728")  # FP
                elif item["label"] in gt_set:
                    colors.append("#ff7f0e")  # FN (in top-10)
                else:
                    colors.append("#aec7e8")  # Below threshold, not in GT
            else:
                colors.append("#1f77b4" if item["above_threshold"] else "#c7c7c7")

        y_pos = np.arange(len(labels))
        ax_bar.barh(y_pos, scores, color=colors, edgecolor="none", height=0.68)
        ax_bar.scatter(
            thresholds,
            y_pos,
            color="#111111",
            marker="|",
            s=180,
            linewidths=2.0,
            zorder=4,
            label="Threshold",
        )
        for y, sc, th in zip(y_pos, scores, thresholds):
            ax_bar.text(
                min(sc + 0.015, 0.98),
                y,
                f"{sc:.3f} (th={th:.2f})",
                va="center",
                fontsize=8.5,
            )

        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(labels, fontsize=9)
        ax_bar.set_xlim(0.0, 1.18)
        ax_bar.set_xlabel("Model score (sigmoid, uncalibrated)", fontsize=9)
        ax_bar.set_title(
            f"Top {len(top_k)} Ingredient Scores — {model_label} ({threshold_strategy})",
            fontsize=10,
        )
        ax_bar.grid(axis="x", linestyle="--", alpha=0.35)
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)

    fig.suptitle(
        f"Multi-Label Food Ingredient Recognition ({model_label}) — Model Scores (Not Calibrated Probabilities)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()

    saved_path: Optional[Path] = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        saved_path = output_path

    if show:
        plt.show()
    else:
        plt.close(fig)

    return saved_path


def export_results_csv(
    results: Sequence[dict[str, Any]],
    output_csv: Path,
    *,
    model_label: str,
    threshold_strategy: str,
) -> Path:
    """Export per-image predictions, top-10 scores, thresholds, and GT comparison to CSV."""
    rows = []
    for res in results:
        rows.append(
            {
                "image_name": res["image_name"],
                "source": res["source"],
                "model": model_label,
                "threshold_strategy": threshold_strategy,
                "num_predicted": len(res["predicted"]),
                "predicted_labels": "; ".join(p["label"] for p in res["predicted"]),
                "predicted_scores": "; ".join(f"{p['score']:.4f}" for p in res["predicted"]),
                "predicted_thresholds": "; ".join(
                    f"{p['threshold']:.2f}" for p in res["predicted"]
                ),
                "top_10_scores": "; ".join(
                    f"{item['label']}:{item['score']:.4f}(th={item['threshold']:.2f})"
                    for item in res["top_k"]
                ),
                "ground_truth_labels": (
                    "; ".join(res["ground_truth"]) if res["ground_truth"] is not None else ""
                ),
                "true_positives": "; ".join(res["tp"]) if res["tp"] is not None else "",
                "false_positives": "; ".join(res["fp"]) if res["fp"] is not None else "",
                "false_negatives": "; ".join(res["fn"]) if res["fn"] is not None else "",
            }
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False, encoding="utf-8")
    return output_csv

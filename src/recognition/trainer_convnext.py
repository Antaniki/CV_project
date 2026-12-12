"""Training, validation threshold ablation, and one-shot test evaluation for ConvNeXt-Tiny."""

from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from src.evaluation.classification_metrics import compute_multilabel_metrics
from src.evaluation.compare_recognition import evaluate_threshold_configs_on_val
from src.recognition.model import ConvNeXtTinyRecognition
from src.recognition.trainer import _compute_pos_weights, predict_recognition
from src.recognition.trainer_b2 import resolve_batch_and_grad_accum
from src.training.common import (
    detect_runtime_environment,
    load_existing_history,
    resolve_pretrained_flag,
    save_checkpoint,
    save_training_artifacts,
    seed_everything,
)


def compute_multilabel_map(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Optional[float]]:
    """Compute Macro and Micro mAP safely, ignoring classes with zero positive support."""
    y_true_bin = (np.asarray(y_true) >= 0.5).astype(np.int32)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)

    valid_aps: list[float] = []
    for c in range(y_true_bin.shape[1]):
        if y_true_bin[:, c].sum() > 0:
            valid_aps.append(float(average_precision_score(y_true_bin[:, c], y_prob_arr[:, c])))

    macro_map = float(np.mean(valid_aps)) if valid_aps else None
    micro_map = (
        float(average_precision_score(y_true_bin, y_prob_arr, average="micro"))
        if y_true_bin.sum() > 0
        else None
    )
    return {
        "macro_map": round(macro_map, 6) if macro_map is not None else None,
        "micro_map": round(micro_map, 6) if micro_map is not None else None,
        "num_classes_with_support": len(valid_aps),
    }


def _build_checkpoint_metadata(
    *,
    model: ConvNeXtTinyRecognition,
    config: dict[str, Any],
    class_names: Optional[Sequence[str]],
    no_improve: int,
) -> dict[str, Any]:
    image_cfg = config.get("image", {})
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})
    return {
        "architecture_name": model.architecture_name,
        "backbone_name": model.backbone_name,
        "backbone_source": model.backbone_source,
        "num_classes": model.num_classes,
        "class_mapping": (
            {str(name): idx for idx, name in enumerate(class_names)}
            if class_names is not None
            else None
        ),
        "taxonomy_reference": "data/prepared/recognition_taxonomy.json",
        "image_size": int(image_cfg.get("input_size", 224)),
        "preprocessing": {
            "input_size": int(image_cfg.get("input_size", 224)),
            "imagenet_mean": list(image_cfg.get("imagenet_mean", [0.485, 0.456, 0.406])),
            "imagenet_std": list(image_cfg.get("imagenet_std", [0.229, 0.224, 0.225])),
        },
        "training_config": dict(train_cfg),
        "model_config": dict(model_cfg),
        "no_improve": int(no_improve),
    }


def _load_and_validate_resume_checkpoint(
    resume_path: Path,
    *,
    device: str,
    expected_backbone: str,
    expected_num_classes: int,
) -> dict[str, Any]:
    """Load and validate a resume checkpoint strictly before model initialization."""
    path = Path(resume_path)
    if not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")

    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Failed to load resume checkpoint {path}: {exc}") from exc

    if not isinstance(ckpt, dict):
        raise ValueError(f"Invalid resume checkpoint {path}: expected dict, got {type(ckpt).__name__}")

    required_keys = ("epoch", "model_state_dict", "optimizer_state_dict")
    missing_keys = [k for k in required_keys if k not in ckpt]
    if missing_keys:
        raise ValueError(
            f"Invalid resume checkpoint {path}: missing required key(s) {missing_keys}"
        )

    ckpt_cfg_model = (
        ckpt.get("config", {}).get("model", {}) if isinstance(ckpt.get("config"), dict) else {}
    )
    ckpt_extra = ckpt.get("extra", {}) if isinstance(ckpt.get("extra"), dict) else {}

    ckpt_backbone = ckpt_extra.get("backbone_name") or ckpt_cfg_model.get("backbone")
    if ckpt_backbone is not None and ckpt_backbone != expected_backbone:
        raise ValueError(
            f"Resume checkpoint backbone mismatch in {path}: "
            f"expected {expected_backbone!r}, got {ckpt_backbone!r}"
        )

    ckpt_num_classes = ckpt_extra.get("num_classes") or ckpt_cfg_model.get("num_classes")
    if ckpt_num_classes is not None and int(ckpt_num_classes) != expected_num_classes:
        raise ValueError(
            f"Resume checkpoint num_classes mismatch in {path}: "
            f"expected {expected_num_classes}, got {ckpt_num_classes}"
        )

    return ckpt


def train_recognition_convnext_tiny(
    config: dict[str, Any],
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: Optional[DataLoader] = None,
    *,
    checkpoint_dir: Optional[Path] = None,
    report_dir: Optional[Path] = None,
    resume_path: Optional[Path] = None,
    class_names: Optional[list[str]] = None,
    grad_accum_steps: Optional[int] = None,
) -> dict[str, Any]:
    """Train ConvNeXt-Tiny with BCEWithLogitsLoss, tune threshold on val, evaluate test once."""
    exp_cfg = config.get("experiment", {})
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})
    eval_cfg = config.get("evaluation", {})
    paths_cfg = config.get("paths", {})

    seed_everything(int(exp_cfg.get("seed", 42)))
    env = detect_runtime_environment(request_amp=bool(train_cfg.get("amp", True)))
    _, auto_accum = resolve_batch_and_grad_accum(env, train_cfg)
    accum_steps = grad_accum_steps if grad_accum_steps is not None else auto_accum

    ckpt_dir = checkpoint_dir or Path(paths_cfg["checkpoint_dir"])
    rep_dir = report_dir or Path(paths_cfg["report_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    num_classes = int(model_cfg.get("num_classes", 89))
    backbone_name = str(model_cfg.get("backbone", "convnext_tiny"))

    resume_ckpt: Optional[dict[str, Any]] = None
    if resume_path is not None:
        resume_ckpt = _load_and_validate_resume_checkpoint(
            Path(resume_path),
            device=env.device,
            expected_backbone=backbone_name,
            expected_num_classes=num_classes,
        )

    use_pretrained = resolve_pretrained_flag(model_cfg, resume_path)
    model = ConvNeXtTinyRecognition(
        num_classes=num_classes,
        pretrained=use_pretrained,
        dropout=float(model_cfg.get("dropout", 0.2)),
        backbone_name=backbone_name,
    ).to(env.device)

    pos_weight = None
    if bool(train_cfg.get("use_pos_weight", False)):
        pos_weight = _compute_pos_weights(
            train_loader.dataset,
            max_pos_weight=float(train_cfg.get("max_pos_weight", 20.0)),
        ).to(env.device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    epochs = int(train_cfg.get("epochs", 20))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 1.5e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    grad_scaler = torch.amp.GradScaler("cuda") if env.use_grad_scaler else None
    grad_clip_norm = float(train_cfg.get("grad_clip_norm", 1.0))

    start_epoch = 1
    best_val_f1 = -1.0
    no_improve = 0
    history: list[dict[str, Any]] = []
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        if scheduler is not None and resume_ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
        if grad_scaler is not None and resume_ckpt.get("grad_scaler_state_dict") is not None:
            grad_scaler.load_state_dict(resume_ckpt["grad_scaler_state_dict"])
        start_epoch = int(resume_ckpt["epoch"]) + 1
        best_val_f1 = float(resume_ckpt.get("best_metric", -1.0))
        no_improve = int(resume_ckpt.get("extra", {}).get("no_improve", 0))
        history = load_existing_history(rep_dir, start_epoch)

    default_thresh = float(eval_cfg.get("default_threshold", 0.5))
    patience = int(train_cfg.get("early_stopping_patience", 5))
    best_ckpt_path = ckpt_dir / "best.pt"
    latest_ckpt_path = ckpt_dir / "latest.pt"

    train_start_wall = time.time()
    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        model.train()
        train_loss_sum = 0.0
        train_samples = 0
        optimizer.zero_grad(set_to_none=True)

        num_batches = len(train_loader)
        for step_idx, batch in enumerate(train_loader, start=1):
            images = batch["image"].to(env.device, non_blocking=True)
            targets = batch["labels"].to(env.device, non_blocking=True)

            amp_ctx = (
                torch.amp.autocast("cuda", dtype=env.torch_dtype())
                if env.amp_enabled
                else contextlib.nullcontext()
            )
            with amp_ctx:
                logits = model(images)
                loss = criterion(logits, targets)
                scaled_loss = loss / accum_steps

            if grad_scaler is not None:
                grad_scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if (step_idx % accum_steps == 0) or (step_idx == num_batches):
                if grad_clip_norm > 0:
                    if grad_scaler is not None:
                        grad_scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)

                if grad_scaler is not None:
                    grad_scaler.step(optimizer)
                    grad_scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            bs = images.size(0)
            train_loss_sum += float(loss.item()) * bs
            train_samples += bs

        scheduler.step()
        train_loss = train_loss_sum / max(train_samples, 1)

        val_loss, val_true, val_prob = predict_recognition(
            model, val_loader, criterion, env.device
        )
        val_m = compute_multilabel_metrics(
            val_true, val_prob, threshold=default_thresh, class_names=class_names
        )

        epoch_sec = round(time.time() - t0, 2)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_macro_f1": round(val_m["macro_f1"], 5),
                "val_micro_f1": round(val_m["micro_f1"], 5),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "grad_accum_steps": accum_steps,
                "epoch_seconds": epoch_sec,
            }
        )

        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            no_improve = 0
            save_checkpoint(
                best_ckpt_path,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                best_metric=best_val_f1,
                config=config,
                grad_scaler=grad_scaler,
                extra=_build_checkpoint_metadata(
                    model=model, config=config, class_names=class_names, no_improve=no_improve
                ),
            )
        else:
            no_improve += 1

        save_checkpoint(
            latest_ckpt_path,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            best_metric=best_val_f1,
            config=config,
            grad_scaler=grad_scaler,
            extra=_build_checkpoint_metadata(
                model=model, config=config, class_names=class_names, no_improve=no_improve
            ),
        )

        if no_improve >= patience:
            break

    total_training_seconds = round(time.time() - train_start_wall, 2)

    # Load best checkpoint and run validation threshold ablation (same protocol as notebook 08)
    best_ckpt = torch.load(best_ckpt_path, map_location=env.device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"], strict=True)
    _, val_true_best, val_prob_best = predict_recognition(
        model, val_loader, criterion, env.device
    )

    candidates = eval_cfg.get(
        "threshold_candidates", (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7)
    )
    min_supports = tuple(int(x) for x in eval_cfg.get("min_supports", (5, 15, 20)))
    ablation_rows, best_val_cfg = evaluate_threshold_configs_on_val(
        val_true_best,
        val_prob_best,
        model_label="ConvNeXt-Tiny",
        candidates=candidates,
        min_supports=min_supports,
        class_names=class_names,
    )
    tuned_threshold = best_val_cfg["threshold_value"]
    best_val_metrics = best_val_cfg["metrics"]

    val_ablation_df = pd.DataFrame(
        [
            {k: v for k, v in row.items() if k not in {"metrics", "threshold_value"}}
            for row in ablation_rows
        ]
    )
    val_ablation_path = rep_dir / "val_threshold_ablation.csv"
    val_ablation_df.to_csv(val_ablation_path, index=False, encoding="utf-8")

    thresholds_payload = {
        "strategy": best_val_cfg["strategy"],
        "threshold_summary": best_val_cfg["threshold_summary"],
        "val_macro_f1": float(best_val_cfg["val_macro_f1"]),
        "thresholds": (
            [float(tuned_threshold)] * num_classes
            if isinstance(tuned_threshold, (int, float))
            else [float(x) for x in tuned_threshold]
        ),
    }
    thresholds_path = rep_dir / "selected_thresholds.json"
    thresholds_path.write_text(json.dumps(thresholds_payload, indent=2), encoding="utf-8")

    test_metrics = None
    test_inference_seconds = None
    per_class_csv_path = None
    if test_loader is not None:
        t_inf0 = time.time()
        test_loss, test_true, test_prob = predict_recognition(
            model, test_loader, criterion, env.device
        )
        test_inference_seconds = round(time.time() - t_inf0, 3)

        test_metrics = compute_multilabel_metrics(
            test_true, test_prob, threshold=tuned_threshold, class_names=class_names
        )
        test_metrics["test_loss"] = round(test_loss, 5)
        test_metrics["zero_f1_classes"] = sum(
            1 for c in test_metrics["per_class"].values() if c["f1"] == 0
        )
        test_metrics.update(compute_multilabel_map(test_true, test_prob))

        per_class_rows = [
            {
                "class_name": cls_name,
                "support": int(vals["support"]),
                "precision": round(float(vals["precision"]), 6),
                "recall": round(float(vals["recall"]), 6),
                "f1": round(float(vals["f1"]), 6),
            }
            for cls_name, vals in test_metrics["per_class"].items()
        ]
        per_class_csv_path = rep_dir / "per_class_metrics.csv"
        pd.DataFrame(per_class_rows).to_csv(per_class_csv_path, index=False, encoding="utf-8")

    artifacts = save_training_artifacts(
        report_dir=rep_dir,
        config=config,
        runtime_env=env,
        history=history,
        val_metrics=best_val_metrics,
        test_metrics=test_metrics,
    )
    artifacts["val_threshold_ablation_csv"] = str(val_ablation_path)
    artifacts["selected_thresholds_json"] = str(thresholds_path)
    if per_class_csv_path is not None:
        artifacts["per_class_metrics_csv"] = str(per_class_csv_path)

    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    summary_payload = {
        "architecture_name": model.architecture_name,
        "backbone_name": model.backbone_name,
        "backbone_source": model.backbone_source,
        "num_parameters": int(num_params),
        "num_trainable_parameters": int(num_trainable),
        "total_training_seconds": total_training_seconds,
        "test_inference_seconds": test_inference_seconds,
        "selected_threshold_strategy": best_val_cfg["strategy"],
        "best_val_macro_f1": float(best_val_cfg["val_macro_f1"]),
        "test_summary": (
            {
                k: v
                for k, v in test_metrics.items()
                if k not in {"per_class", "threshold"}
            }
            if test_metrics is not None
            else None
        ),
        "best_checkpoint": str(best_ckpt_path),
        "latest_checkpoint": str(latest_ckpt_path),
    }
    summary_path = rep_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    artifacts["training_summary_json"] = str(summary_path)

    return {
        "backbone_source": model.backbone_source,
        "num_parameters": int(num_params),
        "total_training_seconds": total_training_seconds,
        "test_inference_seconds": test_inference_seconds,
        "best_checkpoint": str(best_ckpt_path),
        "latest_checkpoint": str(latest_ckpt_path),
        "best_val_macro_f1": float(best_val_cfg["val_macro_f1"]),
        "selected_threshold_strategy": best_val_cfg["strategy"],
        "tuned_val_threshold": tuned_threshold,
        "val_ablation_df": val_ablation_df,
        "val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "history": history,
        "artifacts": artifacts,
    }

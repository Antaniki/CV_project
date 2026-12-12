"""Training and evaluation pipeline for EfficientNet-B2 multi-label recognition."""

from __future__ import annotations

import contextlib
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.evaluation.classification_metrics import (
    compute_multilabel_metrics,
    tune_per_class_thresholds_on_validation,
    tune_threshold_on_validation,
)
from src.recognition.losses import AsymmetricLoss
from src.recognition.model import EfficientNetB2Recognition
from src.recognition.trainer import _compute_pos_weights, predict_recognition
from src.training.common import (
    RuntimeEnvironment,
    detect_runtime_environment,
    load_existing_history,
    save_checkpoint,
    save_training_artifacts,
    seed_everything,
)


def resolve_batch_and_grad_accum(
    env: RuntimeEnvironment,
    train_cfg: dict[str, Any],
) -> tuple[int, int]:
    """Select micro-batch size and gradient accumulation steps for T4 16GB safety."""
    effective_bs = int(train_cfg.get("effective_batch_size", 32))
    t4_thresh = float(train_cfg.get("t4_vram_threshold_gb", 16.5))
    t4_micro_bs = int(train_cfg.get("t4_micro_batch_size", 16))

    if env.device == "cuda" and env.vram_gb is not None and env.vram_gb <= t4_thresh:
        micro_bs = min(effective_bs, t4_micro_bs)
        accum_steps = max(1, effective_bs // micro_bs)
        return micro_bs, accum_steps

    return effective_bs, 1


def _build_loss_fn(train_cfg: dict[str, Any], train_dataset: Any, device: str) -> nn.Module:
    loss_type = str(train_cfg.get("loss_type", "asymmetric")).lower()
    if loss_type == "asymmetric":
        asl_cfg = train_cfg.get("asymmetric_loss", {})
        return AsymmetricLoss(
            gamma_neg=float(asl_cfg.get("gamma_neg", 4.0)),
            gamma_pos=float(asl_cfg.get("gamma_pos", 1.0)),
            clip=float(asl_cfg.get("clip", 0.05)),
        )
    if loss_type == "bce_weighted":
        pos_w = _compute_pos_weights(
            train_dataset,
            max_pos_weight=float(train_cfg.get("max_pos_weight", 20.0)),
        ).to(device)
        return nn.BCEWithLogitsLoss(pos_weight=pos_w)
    if loss_type == "bce":
        return nn.BCEWithLogitsLoss()
    raise ValueError(f"Unsupported loss_type: {loss_type!r}")


def train_recognition_effb2(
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
    """Train EfficientNet-B2 recognition model with ASL/weighted-BCE & grad accumulation."""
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

    model = EfficientNetB2Recognition(
        num_classes=int(model_cfg.get("num_classes", 89)),
        pretrained=bool(model_cfg.get("pretrained", True)),
        dropout=float(model_cfg.get("dropout", 0.3)),
    ).to(env.device)

    criterion = _build_loss_fn(train_cfg, train_loader.dataset, env.device)
    epochs = int(train_cfg.get("epochs", 25))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 2.5e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    grad_scaler = torch.amp.GradScaler("cuda") if env.use_grad_scaler else None

    start_epoch = 1
    best_val_f1 = -1.0
    history: list[dict[str, Any]] = []
    if resume_path is not None and resume_path.is_file():
        ckpt = torch.load(resume_path, map_location=env.device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if grad_scaler is not None and ckpt.get("grad_scaler_state_dict") is not None:
            grad_scaler.load_state_dict(ckpt["grad_scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_f1 = float(ckpt.get("best_metric", -1.0))
        history = load_existing_history(rep_dir, start_epoch)

    default_thresh = float(eval_cfg.get("default_threshold", 0.5))
    patience = int(train_cfg.get("early_stopping_patience", 6))
    no_improve = 0
    best_ckpt_path = ckpt_dir / "best.pt"
    latest_ckpt_path = ckpt_dir / "latest.pt"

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
        )

        if no_improve >= patience:
            break

    # Load best checkpoint and tune threshold(s) on validation set ONLY
    best_ckpt = torch.load(best_ckpt_path, map_location=env.device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    _, val_true_best, val_prob_best = predict_recognition(
        model, val_loader, criterion, env.device
    )

    candidates = eval_cfg.get(
        "threshold_candidates", (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7)
    )
    thresh_mode = str(eval_cfg.get("threshold_mode", "per_class")).lower()
    if thresh_mode == "per_class":
        tuned_threshold, best_val_metrics = tune_per_class_thresholds_on_validation(
            val_true_best,
            val_prob_best,
            candidates=candidates,
            min_support=int(eval_cfg.get("min_val_support_for_per_class", 5)),
            class_names=class_names,
        )
    else:
        tuned_threshold, best_val_metrics = tune_threshold_on_validation(
            val_true_best, val_prob_best, candidates=candidates, class_names=class_names
        )

    test_metrics = None
    if test_loader is not None:
        test_loss, test_true, test_prob = predict_recognition(
            model, test_loader, criterion, env.device
        )
        test_metrics = compute_multilabel_metrics(
            test_true, test_prob, threshold=tuned_threshold, class_names=class_names
        )
        test_metrics["test_loss"] = round(test_loss, 5)

    artifacts = save_training_artifacts(
        report_dir=rep_dir,
        config=config,
        runtime_env=env,
        history=history,
        val_metrics=best_val_metrics,
        test_metrics=test_metrics,
    )

    return {
        "backbone_source": model.backbone_source,
        "best_checkpoint": str(best_ckpt_path),
        "latest_checkpoint": str(latest_ckpt_path),
        "best_val_macro_f1": best_val_f1,
        "tuned_val_threshold": tuned_threshold,
        "val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "history": history,
        "artifacts": artifacts,
    }

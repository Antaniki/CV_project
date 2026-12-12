"""Training and evaluation pipeline for EfficientNet-B0 multi-task nutrition estimation."""

from __future__ import annotations

import contextlib
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.datasets import NutritionTargetScaler
from src.evaluation.regression_metrics import compute_nutrition_metrics
from src.nutrition.model import DEFAULT_TARGETS, EfficientNetB0Nutrition
from src.training.common import (
    detect_runtime_environment,
    load_existing_history,
    save_checkpoint,
    save_training_artifacts,
    seed_everything,
)


def _weighted_smooth_l1_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    beta: float = 1.0,
) -> torch.Tensor:
    per_elem = nn.functional.smooth_l1_loss(preds, targets, reduction="none", beta=beta)
    weighted = per_elem * weights.view(1, -1)
    return weighted.mean()


@torch.no_grad()
def predict_nutrition(
    model: nn.Module,
    loader: DataLoader,
    scaler: NutritionTargetScaler,
    loss_weights: torch.Tensor,
    beta: float,
    device: str,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_raw_true: list[np.ndarray] = []
    all_raw_pred: list[np.ndarray] = []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        scaled_targets = batch["targets"].to(device, non_blocking=True)
        raw_targets = batch["raw_targets"].cpu().numpy()

        scaled_preds = model(images)
        loss = _weighted_smooth_l1_loss(scaled_preds, scaled_targets, loss_weights, beta=beta)

        raw_preds = scaler.inverse_transform_tensor(scaled_preds.detach().cpu()).numpy()
        bs = images.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
        all_raw_true.append(raw_targets)
        all_raw_pred.append(raw_preds)

    avg_loss = total_loss / max(total_samples, 1)
    return avg_loss, np.concatenate(all_raw_true, axis=0), np.concatenate(all_raw_pred, axis=0)


def train_nutrition_baseline(
    config: dict[str, Any],
    train_loader: DataLoader,
    val_loader: DataLoader,
    scaler: NutritionTargetScaler,
    test_loader: Optional[DataLoader] = None,
    *,
    checkpoint_dir: Optional[Path] = None,
    report_dir: Optional[Path] = None,
    resume_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Train EfficientNet-B0 nutrition baseline and evaluate inverse-transformed MAE/RMSE."""
    exp_cfg = config.get("experiment", {})
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})
    paths_cfg = config.get("paths", {})

    seed_everything(int(exp_cfg.get("seed", 42)))
    env = detect_runtime_environment(request_amp=bool(train_cfg.get("amp", True)))

    ckpt_dir = checkpoint_dir or Path(paths_cfg["checkpoint_dir"])
    rep_dir = report_dir or Path(paths_cfg["report_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    target_names = tuple(model_cfg.get("target_columns", DEFAULT_TARGETS))
    model = EfficientNetB0Nutrition(
        target_names=target_names,
        pretrained=bool(model_cfg.get("pretrained", True)),
        dropout=float(model_cfg.get("dropout", 0.2)),
        head_hidden_dim=int(model_cfg.get("head_hidden_dim", 256)),
    ).to(env.device)

    loss_weights = torch.tensor(
        train_cfg.get("loss_weights", [1.0] * len(target_names)),
        dtype=torch.float32,
        device=env.device,
    )
    beta = float(train_cfg.get("smooth_l1_beta", 1.0))

    epochs = int(train_cfg.get("epochs", 25))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 3e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    grad_scaler = torch.amp.GradScaler("cuda") if env.use_grad_scaler else None

    start_epoch = 1
    best_val_mae = float("inf")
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
        best_val_mae = float(ckpt.get("best_metric", float("inf")))
        history = load_existing_history(rep_dir, start_epoch)

    patience = int(train_cfg.get("early_stopping_patience", 6))
    no_improve = 0
    best_ckpt_path = ckpt_dir / "best.pt"
    latest_ckpt_path = ckpt_dir / "latest.pt"

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        model.train()
        train_loss_sum = 0.0
        train_samples = 0

        for batch in train_loader:
            images = batch["image"].to(env.device, non_blocking=True)
            targets = batch["targets"].to(env.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            amp_ctx = (
                torch.amp.autocast("cuda", dtype=env.torch_dtype())
                if env.amp_enabled
                else contextlib.nullcontext()
            )
            with amp_ctx:
                preds = model(images)
                loss = _weighted_smooth_l1_loss(preds, targets, loss_weights, beta=beta)

            if grad_scaler is not None:
                grad_scaler.scale(loss).backward()
                grad_scaler.step(optimizer)
                grad_scaler.update()
            else:
                loss.backward()
                optimizer.step()

            bs = images.size(0)
            train_loss_sum += float(loss.item()) * bs
            train_samples += bs

        scheduler.step()
        train_loss = train_loss_sum / max(train_samples, 1)

        val_loss, val_true_raw, val_pred_raw = predict_nutrition(
            model, val_loader, scaler, loss_weights, beta, env.device
        )
        val_m = compute_nutrition_metrics(val_true_raw, val_pred_raw, target_names=target_names)

        epoch_sec = round(time.time() - t0, 2)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_mean_mae": round(val_m["mean_mae"], 4),
                "val_calories_mae": round(val_m["per_target"]["calories"]["mae"], 4),
                "val_mass_mae": round(val_m["per_target"]["total_mass"]["mae"], 4),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "epoch_seconds": epoch_sec,
            }
        )

        if val_m["mean_mae"] < best_val_mae:
            best_val_mae = val_m["mean_mae"]
            no_improve = 0
            save_checkpoint(
                best_ckpt_path,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                best_metric=best_val_mae,
                config=config,
                grad_scaler=grad_scaler,
                extra={"target_scaler": {"mean": scaler.mean, "std": scaler.std}},
            )
        else:
            no_improve += 1

        save_checkpoint(
            latest_ckpt_path,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            best_metric=best_val_mae,
            config=config,
            grad_scaler=grad_scaler,
            extra={"target_scaler": {"mean": scaler.mean, "std": scaler.std}},
        )

        if no_improve >= patience:
            break

    # Load best checkpoint for final validation & test evaluation
    best_ckpt = torch.load(best_ckpt_path, map_location=env.device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    _, val_true_best, val_pred_best = predict_nutrition(
        model, val_loader, scaler, loss_weights, beta, env.device
    )
    best_val_metrics = compute_nutrition_metrics(
        val_true_best, val_pred_best, target_names=target_names
    )

    test_metrics = None
    if test_loader is not None:
        test_loss, test_true_raw, test_pred_raw = predict_nutrition(
            model, test_loader, scaler, loss_weights, beta, env.device
        )
        test_metrics = compute_nutrition_metrics(
            test_true_raw, test_pred_raw, target_names=target_names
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
        "best_val_mean_mae": best_val_mae,
        "val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "history": history,
        "artifacts": artifacts,
    }

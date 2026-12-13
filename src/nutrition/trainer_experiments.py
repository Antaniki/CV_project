"""Training and evaluation pipeline for Nutrition experiments N1, N2, and N3."""

from __future__ import annotations

import contextlib
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.datasets import NutritionTargetScaler
from src.evaluation.regression_metrics import compute_nutrition_metrics
from src.nutrition.model import (
    ConvNeXtTinyMultitaskNutrition,
    DEFAULT_TARGETS,
    build_nutrition_model,
)
from src.nutrition.trainer import _weighted_smooth_l1_loss
from src.recognition.trainer_b2 import resolve_batch_and_grad_accum
from src.training.common import (
    detect_runtime_environment,
    load_existing_history,
    resolve_pretrained_flag,
    save_checkpoint,
    save_training_artifacts,
    seed_everything,
)


def _unwrap_dataset(dataset: Any) -> Any:
    while hasattr(dataset, "dataset"):
        dataset = dataset.dataset
    return dataset


def _extract_nutrition_output(output: torch.Tensor | dict[str, torch.Tensor]) -> torch.Tensor:
    if isinstance(output, dict):
        return output["nutrition"]
    return output


def compute_masked_recognition_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    criterion: nn.Module,
) -> tuple[torch.Tensor, int]:
    """Compute BCEWithLogitsLoss strictly on samples with valid recognition labels."""
    valid_mask = mask.bool()
    valid_count = int(valid_mask.sum().item())
    if valid_count == 0:
        return logits.sum() * 0.0, 0

    valid_targets = targets[valid_mask]
    if bool(torch.any(valid_targets < 0.0)) or bool(torch.any(valid_targets > 1.0)):
        raise ValueError(
            "Invalid recognition label value (<0 or >1) found in sample marked as valid."
        )
    loss = criterion(logits[valid_mask], valid_targets)
    return loss, valid_count


def load_compatible_recognition_backbone(
    model: ConvNeXtTinyMultitaskNutrition,
    checkpoint_path: Path,
    *,
    expected_backbone: str = "convnext_tiny",
    expected_num_classes: int = 89,
    expected_class_names: Optional[Sequence[str]] = None,
    expected_image_size: int = 224,
    expected_mean: Sequence[float] = (0.485, 0.456, 0.406),
    expected_std: Sequence[float] = (0.229, 0.224, 0.225),
    device: str = "cpu",
) -> dict[str, Any]:
    """Validate Recognition checkpoint compatibility and load ONLY backbone weights into N3."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Recognition checkpoint not found: {path}")

    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Failed to load recognition checkpoint {path}: {exc}") from exc

    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError(
            f"Incompatible recognition checkpoint {path}: expected dict with 'model_state_dict'."
        )

    extra = ckpt.get("extra", {}) if isinstance(ckpt.get("extra"), dict) else {}
    ckpt_cfg = ckpt.get("config", {}) if isinstance(ckpt.get("config"), dict) else {}
    ckpt_model_cfg = ckpt_cfg.get("model", {}) if isinstance(ckpt_cfg.get("model"), dict) else {}
    ckpt_img_cfg = ckpt_cfg.get("image", {}) if isinstance(ckpt_cfg.get("image"), dict) else {}

    # 1. Metadata compatibility verification
    ckpt_backbone = extra.get("backbone_name") or ckpt_model_cfg.get("backbone")
    if ckpt_backbone is not None and str(ckpt_backbone) != expected_backbone:
        raise ValueError(
            f"Recognition checkpoint backbone mismatch in {path}: "
            f"expected {expected_backbone!r}, got {ckpt_backbone!r}."
        )

    ckpt_num_classes = extra.get("num_classes") or ckpt_model_cfg.get("num_classes")
    if ckpt_num_classes is not None and int(ckpt_num_classes) != int(expected_num_classes):
        raise ValueError(
            f"Recognition checkpoint num_classes mismatch in {path}: "
            f"expected {expected_num_classes}, got {ckpt_num_classes}."
        )

    ckpt_class_mapping = extra.get("class_mapping")
    if ckpt_class_mapping is not None and expected_class_names is not None:
        expected_mapping = {str(name): idx for idx, name in enumerate(expected_class_names)}
        normalized_ckpt_map = {str(k): int(v) for k, v in ckpt_class_mapping.items()}
        if normalized_ckpt_map != expected_mapping:
            raise ValueError(
                f"Recognition checkpoint class_mapping mismatch in {path}: "
                "checkpoint taxonomy does not match current recognition_taxonomy.json."
            )

    ckpt_preproc = extra.get("preprocessing", {}) if isinstance(extra.get("preprocessing"), dict) else {}
    ckpt_img_size = extra.get("image_size") or ckpt_preproc.get("input_size") or ckpt_img_cfg.get("input_size")
    if ckpt_img_size is not None and int(ckpt_img_size) != int(expected_image_size):
        raise ValueError(
            f"Recognition checkpoint image_size mismatch in {path}: "
            f"expected {expected_image_size}, got {ckpt_img_size}."
        )

    for key, exp_vals in (("imagenet_mean", expected_mean), ("imagenet_std", expected_std)):
        ckpt_vals = ckpt_preproc.get(key) or ckpt_img_cfg.get(key)
        if ckpt_vals is not None:
            if len(ckpt_vals) != len(exp_vals) or not np.allclose(
                np.asarray(ckpt_vals, dtype=np.float64),
                np.asarray(exp_vals, dtype=np.float64),
                atol=1e-5,
            ):
                raise ValueError(
                    f"Recognition checkpoint preprocessing `{key}` mismatch in {path}: "
                    f"expected {list(exp_vals)}, got {list(ckpt_vals)}."
                )

    # 2. Separate backbone weights vs classifier head weights explicitly (no silent strict=False)
    state_dict = ckpt["model_state_dict"]
    if not isinstance(state_dict, dict):
        raise ValueError(f"Incompatible recognition checkpoint {path}: invalid `model_state_dict`.")

    backbone_sd: dict[str, torch.Tensor] = {}
    excluded_keys: list[str] = []
    unexpected_keys: list[str] = []
    for k, v in state_dict.items():
        if k.startswith("backbone."):
            backbone_sd[k[len("backbone."):]] = v
        elif k.startswith("head.") or k.startswith("classifier.") or k.startswith("fc."):
            excluded_keys.append(k)
        else:
            unexpected_keys.append(k)

    if unexpected_keys:
        raise ValueError(
            f"Incompatible recognition checkpoint {path}: unexpected non-backbone/non-head keys: "
            f"{unexpected_keys[:10]}."
        )
    if not backbone_sd:
        raise ValueError(
            f"Incompatible recognition checkpoint {path}: no `backbone.*` parameters found."
        )

    # 3. Verify exact key & tensor shape compatibility with model.backbone
    target_backbone_sd = model.backbone.state_dict()
    ckpt_keys = set(backbone_sd.keys())
    target_keys = set(target_backbone_sd.keys())
    missing_in_ckpt = sorted(target_keys - ckpt_keys)
    extra_in_ckpt = sorted(ckpt_keys - target_keys)
    if missing_in_ckpt or extra_in_ckpt:
        raise ValueError(
            f"Backbone parameter key mismatch between {path} and {model.backbone_name!r}: "
            f"missing_in_ckpt={missing_in_ckpt[:10]}, extra_in_ckpt={extra_in_ckpt[:10]}."
        )

    shape_mismatches: list[str] = []
    for k in sorted(target_keys):
        if tuple(backbone_sd[k].shape) != tuple(target_backbone_sd[k].shape):
            shape_mismatches.append(
                f"{k}: ckpt={tuple(backbone_sd[k].shape)} vs model={tuple(target_backbone_sd[k].shape)}"
            )
    if shape_mismatches:
        raise ValueError(
            f"Backbone tensor shape mismatch (feature dimension / architecture mismatch) in {path}: "
            f"{shape_mismatches[:10]}."
        )

    model.backbone.load_state_dict(backbone_sd, strict=True)

    loaded_keys = [f"backbone.{k}" for k in sorted(backbone_sd.keys())]
    newly_initialized_keys = [
        k for k in model.state_dict().keys() if not k.startswith("backbone.")
    ]

    return {
        "source_checkpoint": str(path),
        "source_epoch": ckpt.get("epoch"),
        "source_best_metric": ckpt.get("best_metric"),
        "expected_backbone": expected_backbone,
        "loaded_backbone_param_count": len(loaded_keys),
        "loaded_backbone_keys": loaded_keys,
        "excluded_checkpoint_keys": sorted(excluded_keys),
        "newly_initialized_model_keys": sorted(newly_initialized_keys),
        "metadata_checks": {
            "backbone_name": ckpt_backbone,
            "num_classes": ckpt_num_classes,
            "class_mapping_verified": bool(ckpt_class_mapping is not None and expected_class_names is not None),
            "image_size": ckpt_img_size,
        },
    }


def _load_and_validate_nutrition_resume_checkpoint(
    resume_path: Path,
    *,
    device: str,
    expected_architecture: str,
    expected_backbone: str,
    expected_targets: Sequence[str],
    scaler: NutritionTargetScaler,
) -> dict[str, Any]:
    path = Path(resume_path)
    if not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")

    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Failed to load resume checkpoint {path}: {exc}") from exc

    if not isinstance(ckpt, dict):
        raise ValueError(f"Invalid resume checkpoint {path}: expected dict, got {type(ckpt).__name__}")

    required = ("epoch", "model_state_dict", "optimizer_state_dict")
    missing = [k for k in required if k not in ckpt]
    if missing:
        raise ValueError(f"Invalid resume checkpoint {path}: missing required key(s) {missing}")

    extra = ckpt.get("extra", {}) if isinstance(ckpt.get("extra"), dict) else {}
    ckpt_model_cfg = (
        ckpt.get("config", {}).get("model", {}) if isinstance(ckpt.get("config"), dict) else {}
    )

    ckpt_arch = extra.get("architecture_name") or ckpt_model_cfg.get("architecture")
    if ckpt_arch is not None and str(ckpt_arch) != expected_architecture:
        raise ValueError(
            f"Resume checkpoint architecture mismatch in {path}: "
            f"expected {expected_architecture!r}, got {ckpt_arch!r}"
        )

    ckpt_backbone = extra.get("backbone_name") or ckpt_model_cfg.get("backbone")
    if ckpt_backbone is not None and str(ckpt_backbone) != expected_backbone:
        raise ValueError(
            f"Resume checkpoint backbone mismatch in {path}: "
            f"expected {expected_backbone!r}, got {ckpt_backbone!r}"
        )

    ckpt_targets = extra.get("target_columns") or ckpt_model_cfg.get("target_columns")
    if ckpt_targets is not None and tuple(ckpt_targets) != tuple(expected_targets):
        raise ValueError(
            f"Resume checkpoint target_columns mismatch in {path}: "
            f"expected {tuple(expected_targets)}, got {tuple(ckpt_targets)}"
        )

    ckpt_scaler = extra.get("target_scaler")
    if isinstance(ckpt_scaler, dict):
        if not np.allclose(ckpt_scaler.get("mean", []), scaler.mean, atol=1e-5) or not np.allclose(
            ckpt_scaler.get("std", []), scaler.std, atol=1e-5
        ):
            raise ValueError(f"Resume checkpoint target_scaler mismatch in {path}.")

    return ckpt


def _build_nutrition_checkpoint_metadata(
    *,
    model: nn.Module,
    config: dict[str, Any],
    scaler: NutritionTargetScaler,
    target_names: Sequence[str],
    no_improve: int,
    recognition_init_report: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    image_cfg = config.get("image", {})
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})
    meta: dict[str, Any] = {
        "architecture_name": getattr(model, "architecture_name", type(model).__name__),
        "backbone_name": getattr(model, "backbone_name", model_cfg.get("backbone")),
        "backbone_source": getattr(model, "backbone_source", None),
        "target_columns": list(target_names),
        "target_scaler": {
            "mean": list(scaler.mean),
            "std": list(scaler.std),
            "use_log1p": bool(scaler.use_log1p),
        },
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
    if hasattr(model, "num_classes"):
        meta["num_classes"] = int(getattr(model, "num_classes"))
    if recognition_init_report is not None:
        meta["recognition_init_report"] = {
            "source_checkpoint": recognition_init_report["source_checkpoint"],
            "source_epoch": recognition_init_report["source_epoch"],
            "loaded_backbone_param_count": recognition_init_report["loaded_backbone_param_count"],
            "excluded_checkpoint_keys": recognition_init_report["excluded_checkpoint_keys"],
        }
    return meta


def _build_amp_autocast_context(device: str, amp_dtype: Optional[torch.dtype]) -> Any:
    if amp_dtype is not None and str(device).startswith("cuda"):
        return torch.amp.autocast("cuda", dtype=amp_dtype)
    return contextlib.nullcontext()


@torch.no_grad()
def predict_nutrition_experiment(
    model: nn.Module,
    loader: DataLoader,
    scaler: NutritionTargetScaler,
    loss_weights: torch.Tensor,
    beta: float,
    device: str,
    *,
    amp_dtype: Optional[torch.dtype] = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Evaluate nutrition regression head using the active precision, returning FP32 metrics."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_raw_true: list[np.ndarray] = []
    all_raw_pred: list[np.ndarray] = []
    all_scaled_true: list[np.ndarray] = []
    all_scaled_pred: list[np.ndarray] = []
    all_ids: list[str] = []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        scaled_targets = batch["targets"].to(device, non_blocking=True)
        raw_targets = batch["raw_targets"].cpu().numpy()

        with _build_amp_autocast_context(device, amp_dtype):
            scaled_preds = _extract_nutrition_output(model(images))
        scaled_preds_fp32 = scaled_preds.float()
        loss = _weighted_smooth_l1_loss(
            scaled_preds_fp32, scaled_targets.float(), loss_weights.float(), beta=beta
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

    avg_loss = total_loss / max(total_samples, 1)
    return (
        avg_loss,
        np.concatenate(all_raw_true, axis=0),
        np.concatenate(all_raw_pred, axis=0),
        np.concatenate(all_scaled_true, axis=0),
        np.concatenate(all_scaled_pred, axis=0),
        all_ids,
    )


def train_nutrition_experiment(
    config: dict[str, Any],
    train_loader: DataLoader,
    val_loader: DataLoader,
    scaler: NutritionTargetScaler,
    test_loader: Optional[DataLoader] = None,
    *,
    checkpoint_dir: Optional[Path] = None,
    report_dir: Optional[Path] = None,
    resume_path: Optional[Path] = None,
    recognition_checkpoint_path: Optional[Path] = None,
    class_names: Optional[Sequence[str]] = None,
    grad_accum_steps: Optional[int] = None,
) -> dict[str, Any]:
    """Train and evaluate N1 (ConvNeXt-Tiny), N2 (EfficientNetV2-S), or N3 (Multitask)."""
    exp_cfg = config.get("experiment", {})
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})
    image_cfg = config.get("image", {})
    paths_cfg = config.get("paths", {})

    target_transform = str(train_cfg.get("target_transform", "zscore")).lower()
    if target_transform != "zscore" or scaler.use_log1p:
        raise ValueError(
            "Controlled comparison experiments N1/N2/N3 require `target_transform: 'zscore'` "
            "with `scaler.use_log1p == False`."
        )

    seed_everything(int(exp_cfg.get("seed", 42)))
    env = detect_runtime_environment(request_amp=bool(train_cfg.get("amp", True)))
    _, auto_accum = resolve_batch_and_grad_accum(env, train_cfg)
    accum_steps = grad_accum_steps if grad_accum_steps is not None else auto_accum

    ckpt_dir = checkpoint_dir or Path(paths_cfg["checkpoint_dir"])
    rep_dir = report_dir or Path(paths_cfg["report_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    target_names = tuple(model_cfg.get("target_columns", DEFAULT_TARGETS))
    expected_arch = str(model_cfg.get("architecture", ""))
    expected_backbone = str(model_cfg.get("backbone", ""))
    is_multitask = expected_arch == "ConvNeXtTinyMultitaskNutrition"

    if is_multitask:
        # Enforce anti-leakage: val and test datasets must NEVER expose ground-truth recognition labels
        for split_name, loader in (("val", val_loader), ("test", test_loader)):
            if loader is not None and getattr(_unwrap_dataset(loader.dataset), "expose_recognition_labels", False):
                raise ValueError(
                    f"Data leakage guard triggered: `{split_name}` dataset has "
                    "`expose_recognition_labels=True`. Only train split may expose recognition labels."
                )
        if "nutrition_loss_weight" not in train_cfg or "recognition_loss_weight" not in train_cfg:
            raise KeyError(
                "Multitask training requires explicit `nutrition_loss_weight` and "
                "`recognition_loss_weight` in config['training']."
            )
        nutrition_loss_weight = float(train_cfg["nutrition_loss_weight"])
        recognition_loss_weight = float(train_cfg["recognition_loss_weight"])
    else:
        nutrition_loss_weight = 1.0
        recognition_loss_weight = 0.0

    resume_ckpt: Optional[dict[str, Any]] = None
    if resume_path is not None:
        resume_ckpt = _load_and_validate_nutrition_resume_checkpoint(
            Path(resume_path),
            device=env.device,
            expected_architecture=expected_arch,
            expected_backbone=expected_backbone,
            expected_targets=target_names,
            scaler=scaler,
        )

    use_pretrained = resolve_pretrained_flag(model_cfg, resume_path)
    model = build_nutrition_model(model_cfg, pretrained=use_pretrained).to(env.device)

    recognition_init_report: Optional[dict[str, Any]] = None
    if is_multitask and resume_ckpt is None and bool(model_cfg.get("init_from_recognition_checkpoint", False)):
        assert isinstance(model, ConvNeXtTinyMultitaskNutrition)
        raw_recog_ckpt = recognition_checkpoint_path or (
            Path(paths_cfg["recognition_checkpoint"]) if paths_cfg.get("recognition_checkpoint") else None
        )
        require_recog_ckpt = bool(model_cfg.get("require_recognition_checkpoint", False))
        if raw_recog_ckpt is not None and Path(raw_recog_ckpt).is_file():
            recognition_init_report = load_compatible_recognition_backbone(
                model,
                Path(raw_recog_ckpt),
                expected_backbone=expected_backbone,
                expected_num_classes=int(model_cfg.get("num_classes", 89)),
                expected_class_names=class_names,
                expected_image_size=int(image_cfg.get("input_size", 224)),
                expected_mean=image_cfg.get("imagenet_mean", (0.485, 0.456, 0.406)),
                expected_std=image_cfg.get("imagenet_std", (0.229, 0.224, 0.225)),
                device=env.device,
            )
        elif require_recog_ckpt:
            raise FileNotFoundError(
                f"Required recognition checkpoint for N3 initialization not found: {raw_recog_ckpt}"
            )
        else:
            recognition_init_report = {
                "source_checkpoint": str(raw_recog_ckpt) if raw_recog_ckpt is not None else None,
                "status": "skipped_missing_checkpoint_using_imagenet_pretrained",
                "loaded_backbone_param_count": 0,
                "excluded_checkpoint_keys": [],
            }

        init_rep_path = rep_dir / "checkpoint_init_report.json"
        init_rep_path.write_text(json.dumps(recognition_init_report, indent=2), encoding="utf-8")

    loss_weights = torch.tensor(
        train_cfg.get("loss_weights", [1.0] * len(target_names)),
        dtype=torch.float32,
        device=env.device,
    )
    beta = float(train_cfg.get("smooth_l1_beta", 1.0))
    recog_criterion = nn.BCEWithLogitsLoss()

    epochs = int(train_cfg.get("epochs", 25))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 1.5e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    grad_scaler = torch.amp.GradScaler("cuda") if env.use_grad_scaler else None
    grad_clip_norm = float(train_cfg.get("grad_clip_norm", 1.0))

    start_epoch = 1
    best_val_mae = float("inf")
    best_epoch = 0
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
        best_val_mae = float(resume_ckpt.get("best_metric", float("inf")))
        no_improve = int(resume_ckpt.get("extra", {}).get("no_improve", 0))
        history = load_existing_history(rep_dir, start_epoch)
        if history:
            best_row = min(history, key=lambda r: float(r.get("val_mean_mae", float("inf"))))
            best_epoch = int(best_row.get("epoch", 0))

    patience = int(train_cfg.get("early_stopping_patience", 6))
    best_ckpt_path = ckpt_dir / "best.pt"
    latest_ckpt_path = ckpt_dir / "latest.pt"

    train_start_wall = time.time()
    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        model.train()
        train_total_loss_sum = 0.0
        train_nutr_loss_sum = 0.0
        train_recog_loss_sum = 0.0
        train_samples = 0
        train_recog_valid_samples = 0
        optimizer.zero_grad(set_to_none=True)

        num_batches = len(train_loader)
        for step_idx, batch in enumerate(train_loader, start=1):
            images = batch["image"].to(env.device, non_blocking=True)
            targets = batch["targets"].to(env.device, non_blocking=True)

            amp_ctx = _build_amp_autocast_context(
                env.device, env.torch_dtype() if env.amp_enabled else None
            )
            with amp_ctx:
                out = model(images)
                nutr_preds = _extract_nutrition_output(out).float()
                nutr_loss = _weighted_smooth_l1_loss(
                    nutr_preds, targets.float(), loss_weights.float(), beta=beta
                )
                if is_multitask:
                    assert isinstance(out, dict)
                    recog_targets = batch["recognition_labels"].to(env.device, non_blocking=True)
                    recog_mask = batch["recognition_mask"].to(env.device, non_blocking=True)
                    recog_loss, valid_cnt = compute_masked_recognition_loss(
                        out["recognition_logits"].float(),
                        recog_targets,
                        recog_mask,
                        recog_criterion,
                    )
                    total_loss = (
                        nutrition_loss_weight * nutr_loss + recognition_loss_weight * recog_loss
                    )
                else:
                    recog_loss = nutr_loss.new_zeros(())
                    valid_cnt = 0
                    total_loss = nutr_loss

                if not torch.isfinite(total_loss):
                    raise RuntimeError(f"Non-finite training loss encountered at epoch {epoch}, step {step_idx}.")
                scaled_loss = total_loss / accum_steps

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
            train_total_loss_sum += float(total_loss.item()) * bs
            train_nutr_loss_sum += float(nutr_loss.item()) * bs
            if valid_cnt > 0:
                train_recog_loss_sum += float(recog_loss.item()) * valid_cnt
                train_recog_valid_samples += valid_cnt
            train_samples += bs

        scheduler.step()
        train_loss = train_total_loss_sum / max(train_samples, 1)
        train_nutr_loss = train_nutr_loss_sum / max(train_samples, 1)
        train_recog_loss = (
            train_recog_loss_sum / train_recog_valid_samples if train_recog_valid_samples > 0 else None
        )

        val_amp_dtype = env.torch_dtype() if env.amp_enabled else None
        val_loss, val_true_raw, val_pred_raw, val_true_scaled, val_pred_scaled, _ = (
            predict_nutrition_experiment(
                model,
                val_loader,
                scaler,
                loss_weights,
                beta,
                env.device,
                amp_dtype=val_amp_dtype,
            )
        )
        val_m = compute_nutrition_metrics(
            val_true_raw,
            val_pred_raw,
            target_names=target_names,
            y_true_scaled=val_true_scaled,
            y_pred_scaled=val_pred_scaled,
            include_extended=True,
        )

        epoch_sec = round(time.time() - t0, 2)
        hist_row: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_nutrition_loss": round(train_nutr_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_mean_mae": round(val_m["mean_mae"], 4),
            "val_calories_mae": round(val_m["per_target"]["calories"]["mae"], 4),
            "val_mass_mae": round(val_m["per_target"]["total_mass"]["mae"], 4),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "grad_accum_steps": accum_steps,
            "epoch_seconds": epoch_sec,
        }
        if is_multitask:
            hist_row["train_recognition_loss"] = (
                round(train_recog_loss, 5) if train_recog_loss is not None else None
            )
            hist_row["train_recognition_valid_samples"] = train_recog_valid_samples
        history.append(hist_row)

        if val_m["mean_mae"] < best_val_mae:
            best_val_mae = val_m["mean_mae"]
            best_epoch = epoch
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
                extra=_build_nutrition_checkpoint_metadata(
                    model=model,
                    config=config,
                    scaler=scaler,
                    target_names=target_names,
                    no_improve=no_improve,
                    recognition_init_report=recognition_init_report,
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
            best_metric=best_val_mae,
            config=config,
            grad_scaler=grad_scaler,
            extra=_build_nutrition_checkpoint_metadata(
                model=model,
                config=config,
                scaler=scaler,
                target_names=target_names,
                no_improve=no_improve,
                recognition_init_report=recognition_init_report,
            ),
        )

        if no_improve >= patience:
            break

    total_training_seconds = round(time.time() - train_start_wall, 2)

    # Load best checkpoint for final validation & optional test evaluation
    eval_amp_dtype = env.torch_dtype() if env.amp_enabled else None
    best_ckpt = torch.load(best_ckpt_path, map_location=env.device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"], strict=True)
    _, val_true_best, val_pred_best, val_true_s_best, val_pred_s_best, _ = (
        predict_nutrition_experiment(
            model, val_loader, scaler, loss_weights, beta, env.device, amp_dtype=eval_amp_dtype
        )
    )
    best_val_metrics = compute_nutrition_metrics(
        val_true_best,
        val_pred_best,
        target_names=target_names,
        y_true_scaled=val_true_s_best,
        y_pred_scaled=val_pred_s_best,
        include_extended=True,
    )

    test_metrics = None
    test_inference_seconds = None
    if test_loader is not None:
        if env.device == "cuda":
            torch.cuda.synchronize()
        t_inf0 = time.perf_counter()
        test_loss, test_true_raw, test_pred_raw, test_true_s, test_pred_s, _ = (
            predict_nutrition_experiment(
                model, test_loader, scaler, loss_weights, beta, env.device, amp_dtype=eval_amp_dtype
            )
        )
        if env.device == "cuda":
            torch.cuda.synchronize()
        test_inference_seconds = round(time.perf_counter() - t_inf0, 4)
        test_metrics = compute_nutrition_metrics(
            test_true_raw,
            test_pred_raw,
            target_names=target_names,
            y_true_scaled=test_true_s,
            y_pred_scaled=test_pred_s,
            include_extended=True,
        )
        test_metrics["test_loss"] = round(test_loss, 5)
        test_metrics["test_inference_seconds"] = test_inference_seconds

    artifacts = save_training_artifacts(
        report_dir=rep_dir,
        config=config,
        runtime_env=env,
        history=history,
        val_metrics=best_val_metrics,
        test_metrics=test_metrics,
    )

    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    summary_payload = {
        "experiment_name": exp_cfg.get("name"),
        "architecture_name": getattr(model, "architecture_name", type(model).__name__),
        "backbone_name": getattr(model, "backbone_name", expected_backbone),
        "backbone_source": getattr(model, "backbone_source", None),
        "num_parameters": int(num_params),
        "num_trainable_parameters": int(num_trainable),
        "best_epoch": int(best_ckpt.get("epoch", best_epoch)),
        "best_val_mean_mae": float(best_val_mae),
        "total_training_seconds": total_training_seconds,
        "test_inference_seconds": test_inference_seconds,
        "best_checkpoint": str(best_ckpt_path),
        "latest_checkpoint": str(latest_ckpt_path),
        "recognition_init_report": recognition_init_report,
    }
    summary_path = rep_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    artifacts["training_summary_json"] = str(summary_path)
    if recognition_init_report is not None and (rep_dir / "checkpoint_init_report.json").is_file():
        artifacts["checkpoint_init_report_json"] = str(rep_dir / "checkpoint_init_report.json")

    return {
        "backbone_source": getattr(model, "backbone_source", None),
        "num_parameters": int(num_params),
        "best_epoch": int(best_ckpt.get("epoch", best_epoch)),
        "best_checkpoint": str(best_ckpt_path),
        "latest_checkpoint": str(latest_ckpt_path),
        "best_val_mean_mae": float(best_val_mae),
        "total_training_seconds": total_training_seconds,
        "test_inference_seconds": test_inference_seconds,
        "val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "history": history,
        "recognition_init_report": recognition_init_report,
        "artifacts": artifacts,
    }


def run_nutrition_gpu_smoke_test(
    config: dict[str, Any],
    train_loader: DataLoader,
    val_loader: DataLoader,
    scaler: NutritionTargetScaler,
) -> dict[str, Any]:
    """Run a 1-batch train + checkpoint roundtrip + 1-batch val smoke test without writing real artifacts."""
    exp_cfg = config.get("experiment", {})
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})

    seed_everything(int(exp_cfg.get("seed", 42)))
    env = detect_runtime_environment(request_amp=bool(train_cfg.get("amp", True)))
    if env.device == "cuda" and env.gpu_name and "t4" in env.gpu_name.lower():
        assert env.amp_enabled is True, "Tesla T4 must enable AMP when amp=True."
        assert env.amp_dtype == "float16", f"Tesla T4 must use float16 AMP, got {env.amp_dtype!r}."
        assert env.use_grad_scaler is True, "Tesla T4 FP16 AMP must enable GradScaler."

    target_names = tuple(model_cfg.get("target_columns", DEFAULT_TARGETS))
    model = build_nutrition_model(
        model_cfg, pretrained=bool(model_cfg.get("pretrained", True))
    ).to(env.device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 1.5e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(int(train_cfg.get("epochs", 25)), 1)
    )
    grad_scaler = torch.amp.GradScaler("cuda") if env.use_grad_scaler else None
    loss_weights = torch.tensor(
        train_cfg.get("loss_weights", [1.0] * len(target_names)),
        dtype=torch.float32,
        device=env.device,
    )
    beta = float(train_cfg.get("smooth_l1_beta", 1.0))
    grad_clip_norm = float(train_cfg.get("grad_clip_norm", 1.0))
    amp_dtype = env.torch_dtype() if env.amp_enabled else None

    # 1. Single training batch: forward, loss, backward, unscale, clip, optimizer step
    train_batch = next(iter(train_loader))
    images = train_batch["image"].to(env.device, non_blocking=True)
    targets = train_batch["targets"].to(env.device, non_blocking=True)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    with _build_amp_autocast_context(env.device, amp_dtype):
        preds = _extract_nutrition_output(model(images)).float()
        loss = _weighted_smooth_l1_loss(preds, targets.float(), loss_weights, beta=beta)

    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite smoke-test training loss: {loss.item()}")

    if grad_scaler is not None:
        grad_scaler.scale(loss).backward()
        grad_scaler.unscale_(optimizer)
    else:
        loss.backward()

    non_finite_grads = [
        name
        for name, param in model.named_parameters()
        if param.grad is not None and not bool(torch.isfinite(param.grad).all())
    ]
    if non_finite_grads:
        raise RuntimeError(
            f"Non-finite gradients found after unscale in parameters: {non_finite_grads[:5]}"
        )

    grad_norm = (
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
        if grad_clip_norm > 0
        else torch.tensor(0.0)
    )
    if not torch.isfinite(grad_norm):
        raise RuntimeError(f"Non-finite gradient norm in smoke test: {grad_norm}")

    if grad_scaler is not None:
        grad_scaler.step(optimizer)
        grad_scaler.update()
    else:
        optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)

    non_finite_params = [
        name
        for name, param in model.named_parameters()
        if not bool(torch.isfinite(param).all())
    ]
    if non_finite_params:
        raise RuntimeError(
            f"Non-finite model parameters after optimizer step: {non_finite_params[:5]}"
        )

    # 2. Temporary checkpoint save & strict reload (never touches real checkpoint dirs)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_ckpt = Path(tmpdir) / "smoke_test.pt"
        save_checkpoint(
            tmp_ckpt,
            epoch=1,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            best_metric=float("inf"),
            config=config,
            grad_scaler=grad_scaler,
            extra=_build_nutrition_checkpoint_metadata(
                model=model,
                config=config,
                scaler=scaler,
                target_names=target_names,
                no_improve=0,
            ),
        )
        loaded_ckpt = torch.load(tmp_ckpt, map_location=env.device, weights_only=False)
        reloaded_model = build_nutrition_model(model_cfg, pretrained=False).to(env.device)
        reloaded_model.load_state_dict(loaded_ckpt["model_state_dict"], strict=True)
        reloaded_model.eval()

    # 3. Single validation batch under matching AMP precision
    val_batch = next(iter(val_loader))
    val_images = val_batch["image"].to(env.device, non_blocking=True)
    val_targets = val_batch["targets"].to(env.device, non_blocking=True)
    with torch.inference_mode(), _build_amp_autocast_context(env.device, amp_dtype):
        val_preds = _extract_nutrition_output(reloaded_model(val_images)).float()
        val_loss = _weighted_smooth_l1_loss(
            val_preds, val_targets.float(), loss_weights, beta=beta
        )

    if not torch.isfinite(val_loss) or not bool(torch.isfinite(val_preds).all()):
        raise RuntimeError("Non-finite validation output/loss during smoke test.")

    val_raw_preds = scaler.inverse_transform_tensor(val_preds.detach().cpu()).numpy()
    if not bool(np.isfinite(val_raw_preds).all()):
        raise RuntimeError("Non-finite inverse-transformed validation predictions.")

    return {
        "device": env.device,
        "gpu_name": env.gpu_name,
        "vram_gb": env.vram_gb,
        "amp_enabled": env.amp_enabled,
        "amp_dtype": env.amp_dtype,
        "use_grad_scaler": env.use_grad_scaler,
        "architecture": getattr(model, "architecture_name", type(model).__name__),
        "backbone": getattr(model, "backbone_name", model_cfg.get("backbone")),
        "train_batch_size": int(images.size(0)),
        "train_loss": round(float(loss.item()), 6),
        "grad_norm": round(float(grad_norm), 6),
        "val_batch_size": int(val_images.size(0)),
        "val_loss": round(float(val_loss.item()), 6),
        "val_output_shape": tuple(val_preds.shape),
        "checkpoint_roundtrip_ok": True,
    }

"""Factory functions to build PyTorch DataLoaders for Nutrition5k tasks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

import pandas as pd
from torch.utils.data import DataLoader

from src.data.datasets import (
    DEFAULT_NUTRITION_TARGETS,
    Nutrition5kMultitaskDataset,
    Nutrition5kRecognitionDataset,
    Nutrition5kRegressionDataset,
    NutritionTargetScaler,
)
from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD, build_rgb_transforms
from src.utils.paths import resolve_project_paths


def _dataloader_kwargs(dl_cfg: dict[str, Any], is_train: bool) -> dict[str, Any]:
    return {
        "batch_size": int(dl_cfg.get("batch_size", 32)),
        "shuffle": is_train,
        "num_workers": int(dl_cfg.get("num_workers", 2)),
        "pin_memory": bool(dl_cfg.get("pin_memory", True)),
        "drop_last": bool(dl_cfg.get("drop_last_train", False)) if is_train else False,
    }


def create_recognition_dataloaders(
    config: dict[str, Any],
    prepared_dir: Path,
    *,
    image_root: Optional[Path] = None,
    splits: Sequence[str] = ("train", "val", "test"),
) -> tuple[dict[str, Nutrition5kRecognitionDataset], dict[str, DataLoader]]:
    """Create Recognition datasets and DataLoaders strictly using `prepared_split`."""
    img_cfg = config.get("image", {})
    aug_cfg = config.get("augmentation", {})
    dl_cfg = config.get("dataloader", {})

    input_size = int(img_cfg.get("input_size", 224))
    mean = img_cfg.get("imagenet_mean", IMAGENET_MEAN)
    std = img_cfg.get("imagenet_std", IMAGENET_STD)
    resolved_image_root = image_root or Path(
        config.get("paths", {}).get("rgb_dir") or resolve_project_paths().rgb_dir
    )

    index_csv = prepared_dir / "recognition_cafe1_index.csv"
    taxonomy_json = prepared_dir / "recognition_taxonomy.json"

    datasets: dict[str, Nutrition5kRecognitionDataset] = {}
    loaders: dict[str, DataLoader] = {}

    for split in splits:
        tfm = build_rgb_transforms(
            split,
            input_size=input_size,
            mean=mean,
            std=std,
            aug_config=aug_cfg if split == "train" else None,
        )
        ds = Nutrition5kRecognitionDataset(
            index_csv=index_csv,
            taxonomy_json=taxonomy_json,
            split=split,
            transform=tfm,
            image_root=resolved_image_root,
        )
        datasets[split] = ds
        loaders[split] = DataLoader(ds, **_dataloader_kwargs(dl_cfg, is_train=(split == "train")))

    return datasets, loaders


def create_nutrition_dataloaders(
    config: dict[str, Any],
    prepared_dir: Path,
    *,
    image_root: Optional[Path] = None,
    scaler_save_path: Optional[Path] = None,
    splits: Sequence[str] = ("train", "val", "test"),
) -> tuple[
    dict[str, Nutrition5kRegressionDataset],
    dict[str, DataLoader],
    NutritionTargetScaler,
]:
    """Create Nutrition Regression DataLoaders with target scaler fit ONLY on train."""
    img_cfg = config.get("image", {})
    aug_cfg = config.get("augmentation", {})
    dl_cfg = config.get("dataloader", {})
    nutr_cfg = config.get("nutrition", {})

    input_size = int(img_cfg.get("input_size", 224))
    mean = img_cfg.get("imagenet_mean", IMAGENET_MEAN)
    std = img_cfg.get("imagenet_std", IMAGENET_STD)
    target_cols = tuple(nutr_cfg.get("target_columns", DEFAULT_NUTRITION_TARGETS))
    resolved_image_root = image_root or Path(
        config.get("paths", {}).get("rgb_dir") or resolve_project_paths().rgb_dir
    )

    index_csv = prepared_dir / "nutrition_cafe1_index.csv"
    full_df = pd.read_csv(index_csv)
    train_df = full_df[full_df["prepared_split"] == "train"]
    scaler = NutritionTargetScaler.fit(train_df, target_columns=target_cols)

    if scaler_save_path is not None:
        scaler.save(scaler_save_path)

    datasets: dict[str, Nutrition5kRegressionDataset] = {}
    loaders: dict[str, DataLoader] = {}

    for split in splits:
        tfm = build_rgb_transforms(
            split,
            input_size=input_size,
            mean=mean,
            std=std,
            aug_config=aug_cfg if split == "train" else None,
        )
        ds = Nutrition5kRegressionDataset(
            index_csv=index_csv,
            split=split,
            scaler=scaler,
            target_columns=target_cols,
            transform=tfm,
            image_root=resolved_image_root,
        )
        datasets[split] = ds
        loaders[split] = DataLoader(ds, **_dataloader_kwargs(dl_cfg, is_train=(split == "train")))

    return datasets, loaders, scaler


def create_multitask_nutrition_dataloaders(
    config: dict[str, Any],
    prepared_dir: Path,
    *,
    image_root: Optional[Path] = None,
    scaler_save_path: Optional[Path] = None,
    splits: Sequence[str] = ("train", "val", "test"),
) -> tuple[
    dict[str, Nutrition5kMultitaskDataset],
    dict[str, DataLoader],
    NutritionTargetScaler,
]:
    """Create aligned Nutrition + Recognition DataLoaders with anti-leakage guarantees."""
    img_cfg = config.get("image", {})
    aug_cfg = config.get("augmentation", {})
    dl_cfg = config.get("dataloader", {})
    nutr_cfg = config.get("nutrition", {})

    input_size = int(img_cfg.get("input_size", 224))
    mean = img_cfg.get("imagenet_mean", IMAGENET_MEAN)
    std = img_cfg.get("imagenet_std", IMAGENET_STD)
    target_cols = tuple(nutr_cfg.get("target_columns", DEFAULT_NUTRITION_TARGETS))
    resolved_image_root = image_root or Path(
        config.get("paths", {}).get("rgb_dir") or resolve_project_paths().rgb_dir
    )

    nutrition_index_csv = prepared_dir / "nutrition_cafe1_index.csv"
    recognition_index_csv = prepared_dir / "recognition_cafe1_index.csv"
    taxonomy_json = prepared_dir / "recognition_taxonomy.json"

    full_df = pd.read_csv(nutrition_index_csv)
    train_df = full_df[full_df["prepared_split"] == "train"]
    scaler = NutritionTargetScaler.fit(train_df, target_columns=target_cols)

    if scaler_save_path is not None:
        scaler.save(scaler_save_path)

    datasets: dict[str, Nutrition5kMultitaskDataset] = {}
    loaders: dict[str, DataLoader] = {}

    for split in splits:
        tfm = build_rgb_transforms(
            split,
            input_size=input_size,
            mean=mean,
            std=std,
            aug_config=aug_cfg if split == "train" else None,
        )
        ds = Nutrition5kMultitaskDataset(
            nutrition_index_csv=nutrition_index_csv,
            recognition_index_csv=recognition_index_csv,
            taxonomy_json=taxonomy_json,
            split=split,
            scaler=scaler,
            target_columns=target_cols,
            transform=tfm,
            image_root=resolved_image_root,
            expose_recognition_labels=(split == "train"),
        )
        datasets[split] = ds
        loaders[split] = DataLoader(ds, **_dataloader_kwargs(dl_cfg, is_train=(split == "train")))

    return datasets, loaders, scaler

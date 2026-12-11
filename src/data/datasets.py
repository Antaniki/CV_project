"""PyTorch Dataset classes and target scaler for Nutrition5k (RGB-only MVP)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

DEFAULT_NUTRITION_TARGETS = (
    "calories",
    "total_mass",
    "protein",
    "carbohydrate",
    "fat",
)


def resolve_dish_image_path(
    dish_id: str,
    raw_image_path: str,
    image_root: Optional[Path] = None,
    filename: str = "rgb.png",
) -> Path:
    """Resolve image path using configurable `image_root` or index `image_path`."""
    if image_root is not None:
        return Path(image_root) / dish_id / filename
    return Path(raw_image_path)


def _load_rgb_image(path: Path) -> Image.Image:
    if not path.is_file():
        raise FileNotFoundError(f"Missing Nutrition5k RGB image: {path}")
    with Image.open(path) as img:
        return img.convert("RGB")


@dataclass
class NutritionTargetScaler:
    """Standardizes multi-output nutrition targets using training-set statistics only."""

    target_columns: tuple[str, ...]
    mean: list[float]
    std: list[float]

    @classmethod
    def fit(
        cls,
        df: pd.DataFrame,
        target_columns: Sequence[str] = DEFAULT_NUTRITION_TARGETS,
        eps: float = 1e-8,
    ) -> "NutritionTargetScaler":
        if df.empty:
            raise ValueError("Cannot fit NutritionTargetScaler on an empty DataFrame.")
        values = df[list(target_columns)].to_numpy(dtype=np.float64)
        mean = values.mean(axis=0)
        std = np.maximum(values.std(axis=0, ddof=0), eps)
        return cls(
            target_columns=tuple(target_columns),
            mean=[float(x) for x in mean],
            std=[float(x) for x in std],
        )

    def transform_tensor(self, targets: torch.Tensor) -> torch.Tensor:
        mean_t = torch.tensor(self.mean, dtype=targets.dtype, device=targets.device)
        std_t = torch.tensor(self.std, dtype=targets.dtype, device=targets.device)
        return (targets - mean_t) / std_t

    def inverse_transform_tensor(self, scaled_targets: torch.Tensor) -> torch.Tensor:
        mean_t = torch.tensor(
            self.mean, dtype=scaled_targets.dtype, device=scaled_targets.device
        )
        std_t = torch.tensor(
            self.std, dtype=scaled_targets.dtype, device=scaled_targets.device
        )
        return scaled_targets * std_t + mean_t

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "target_columns": list(self.target_columns),
            "mean": self.mean,
            "std": self.std,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "NutritionTargetScaler":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            target_columns=tuple(payload["target_columns"]),
            mean=[float(x) for x in payload["mean"]],
            std=[float(x) for x in payload["std"]],
        )


class Nutrition5kRecognitionDataset(Dataset):
    """Multi-label ingredient recognition dataset for Nutrition5k RGB images."""

    def __init__(
        self,
        index_csv: Path,
        taxonomy_json: Path,
        *,
        split: Optional[str] = None,
        transform: Optional[Callable[[Image.Image], torch.Tensor]] = None,
        image_root: Optional[Path] = None,
    ) -> None:
        if not index_csv.is_file():
            raise FileNotFoundError(f"Recognition index CSV not found: {index_csv}")
        if not taxonomy_json.is_file():
            raise FileNotFoundError(f"Recognition taxonomy JSON not found: {taxonomy_json}")

        df = pd.read_csv(index_csv)
        if split is not None:
            if "prepared_split" not in df.columns:
                raise KeyError(
                    f"Split filtering requested ({split!r}) but `prepared_split` column missing in {index_csv}"
                )
            df = df[df["prepared_split"] == split].reset_index(drop=True)

        taxonomy = json.loads(taxonomy_json.read_text(encoding="utf-8"))
        self.class_names: list[str] = [c["name"] for c in taxonomy["classes"]]
        self.class_to_idx: dict[str, int] = {
            c["name"]: int(c["index"]) for c in taxonomy["classes"]
        }
        self.num_classes = len(self.class_names)
        self.split = split or "eval"
        self.transform = transform
        self.image_root = image_root
        self.df = df

        self._records: list[tuple[str, str, list[int]]] = []
        for row in df.itertuples(index=False):
            labels = json.loads(str(row.recognition_labels_json))
            indices = [self.class_to_idx[name] for name in labels if name in self.class_to_idx]
            self._records.append((str(row.dish_id), str(row.image_path), indices))

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        dish_id, raw_path, label_indices = self._records[idx]
        img_path = resolve_dish_image_path(dish_id, raw_path, self.image_root)
        img = _load_rgb_image(img_path)
        img_tensor = self.transform(img) if self.transform is not None else img

        target = torch.zeros(self.num_classes, dtype=torch.float32)
        if label_indices:
            target[label_indices] = 1.0

        return {
            "image": img_tensor,
            "labels": target,
            "dish_id": dish_id,
            "split": self.split,
        }


class Nutrition5kRegressionDataset(Dataset):
    """Multi-task nutrition regression dataset for Nutrition5k RGB images."""

    def __init__(
        self,
        index_csv: Path,
        *,
        split: str,
        scaler: Optional[NutritionTargetScaler] = None,
        target_columns: Sequence[str] = DEFAULT_NUTRITION_TARGETS,
        transform: Optional[Callable[[Image.Image], torch.Tensor]] = None,
        image_root: Optional[Path] = None,
    ) -> None:
        if not index_csv.is_file():
            raise FileNotFoundError(f"Nutrition index CSV not found: {index_csv}")

        df = pd.read_csv(index_csv)
        if "prepared_split" not in df.columns:
            raise KeyError(f"`prepared_split` column missing in {index_csv}")
        df = df[df["prepared_split"] == split].reset_index(drop=True)

        self.df = df
        self.split = split
        self.scaler = scaler
        self.target_columns = tuple(target_columns)
        self.transform = transform
        self.image_root = image_root

        raw_matrix = df[list(self.target_columns)].to_numpy(dtype=np.float32)
        self._dish_ids = df["dish_id"].astype(str).tolist()
        self._raw_paths = df["image_path"].astype(str).tolist()
        self._raw_targets = torch.from_numpy(raw_matrix)

    def __len__(self) -> int:
        return len(self._dish_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        dish_id = self._dish_ids[idx]
        raw_path = self._raw_paths[idx]
        img_path = resolve_dish_image_path(dish_id, raw_path, self.image_root)
        img = _load_rgb_image(img_path)
        img_tensor = self.transform(img) if self.transform is not None else img

        raw_target = self._raw_targets[idx].clone()
        target = (
            self.scaler.transform_tensor(raw_target)
            if self.scaler is not None
            else raw_target.clone()
        )

        return {
            "image": img_tensor,
            "targets": target,
            "raw_targets": raw_target,
            "dish_id": dish_id,
            "split": self.split,
        }

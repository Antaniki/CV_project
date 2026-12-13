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
    use_log1p: bool = False

    @classmethod
    def fit(
        cls,
        df: pd.DataFrame,
        target_columns: Sequence[str] = DEFAULT_NUTRITION_TARGETS,
        eps: float = 1e-8,
        use_log1p: bool = False,
    ) -> "NutritionTargetScaler":
        if df.empty:
            raise ValueError("Cannot fit NutritionTargetScaler on an empty DataFrame.")
        values = df[list(target_columns)].to_numpy(dtype=np.float64)
        if use_log1p:
            if np.any(values < 0):
                raise ValueError("Cannot apply log1p target transform to negative values.")
            values = np.log1p(values)
        mean = values.mean(axis=0)
        std = np.maximum(values.std(axis=0, ddof=0), eps)
        return cls(
            target_columns=tuple(target_columns),
            mean=[float(x) for x in mean],
            std=[float(x) for x in std],
            use_log1p=bool(use_log1p),
        )

    def transform_tensor(self, targets: torch.Tensor) -> torch.Tensor:
        work = torch.log1p(torch.clamp(targets, min=0.0)) if self.use_log1p else targets
        mean_t = torch.tensor(self.mean, dtype=work.dtype, device=work.device)
        std_t = torch.tensor(self.std, dtype=work.dtype, device=work.device)
        return (work - mean_t) / std_t

    def inverse_transform_tensor(self, scaled_targets: torch.Tensor) -> torch.Tensor:
        mean_t = torch.tensor(
            self.mean, dtype=scaled_targets.dtype, device=scaled_targets.device
        )
        std_t = torch.tensor(
            self.std, dtype=scaled_targets.dtype, device=scaled_targets.device
        )
        unscaled = scaled_targets * std_t + mean_t
        if self.use_log1p:
            return torch.expm1(unscaled)
        return unscaled

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "target_columns": list(self.target_columns),
            "mean": self.mean,
            "std": self.std,
            "use_log1p": self.use_log1p,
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
            use_log1p=bool(payload.get("use_log1p", False)),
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


MISSING_RECOGNITION_SENTINEL = -1.0


def align_nutrition_and_recognition_frames(
    nutrition_df: pd.DataFrame,
    recognition_df: pd.DataFrame,
    class_to_idx: dict[str, int],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Join nutrition and recognition DataFrames strictly by `dish_id` with integrity checks."""
    if "dish_id" not in nutrition_df.columns:
        raise KeyError("`dish_id` column missing in nutrition index DataFrame.")
    if "dish_id" not in recognition_df.columns:
        raise KeyError("`dish_id` column missing in recognition index DataFrame.")

    nutr = nutrition_df.copy()
    recog = recognition_df.copy()
    nutr["dish_id"] = nutr["dish_id"].astype(str)
    recog["dish_id"] = recog["dish_id"].astype(str)

    nutr_dups = nutr[nutr["dish_id"].duplicated()]["dish_id"].tolist()
    if nutr_dups:
        raise ValueError(f"Duplicate dish_id(s) found in nutrition index: {nutr_dups[:10]}")

    recog_dups = recog[recog["dish_id"].duplicated()]["dish_id"].tolist()
    if recog_dups:
        raise ValueError(f"Duplicate dish_id(s) found in recognition index: {recog_dups[:10]}")

    nutr_ids = set(nutr["dish_id"])
    recog_ids = set(recog["dish_id"])
    unmatched_recog = sorted(recog_ids - nutr_ids)
    if unmatched_recog:
        raise ValueError(
            f"Found {len(unmatched_recog)} recognition dish_id(s) absent from nutrition index: "
            f"{unmatched_recog[:10]}"
        )

    recog_cols = ["dish_id", "recognition_labels_json"]
    if "prepared_split" in recog.columns:
        recog_cols.append("prepared_split")
    if "image_path" in recog.columns:
        recog_cols.append("image_path")

    merged = nutr.merge(
        recog[recog_cols],
        on="dish_id",
        how="left",
        suffixes=("", "_recog"),
        validate="one_to_one",
    )

    if "prepared_split_recog" in merged.columns and "prepared_split" in merged.columns:
        has_recog = merged["prepared_split_recog"].notna()
        split_mismatch = merged[
            has_recog & (merged["prepared_split"].astype(str) != merged["prepared_split_recog"].astype(str))
        ]
        if not split_mismatch.empty:
            bad = split_mismatch[["dish_id", "prepared_split", "prepared_split_recog"]].head(5).to_dict("records")
            raise ValueError(f"Split mismatch between nutrition and recognition indices: {bad}")

    if "image_path_recog" in merged.columns and "image_path" in merged.columns:
        has_recog = merged["image_path_recog"].notna()
        path_mismatch = merged[
            has_recog & (merged["image_path"].astype(str) != merged["image_path_recog"].astype(str))
        ]
        if not path_mismatch.empty:
            bad = path_mismatch[["dish_id", "image_path", "image_path_recog"]].head(5).to_dict("records")
            raise ValueError(f"image_path mismatch between nutrition and recognition indices: {bad}")

    # Validate taxonomy labels on all matched rows
    unknown_labels: set[str] = set()
    for raw_json in merged["recognition_labels_json"].dropna():
        parsed = json.loads(str(raw_json))
        for name in parsed:
            if name not in class_to_idx:
                unknown_labels.add(str(name))
    if unknown_labels:
        raise ValueError(
            f"Recognition labels contain class(es) absent from taxonomy: {sorted(unknown_labels)[:10]}"
        )

    stats = {
        "total_nutrition_rows": int(len(merged)),
        "matched_recognition_rows": int(merged["recognition_labels_json"].notna().sum()),
        "missing_recognition_rows": int(merged["recognition_labels_json"].isna().sum()),
    }
    return merged, stats


class Nutrition5kMultitaskDataset(Dataset):
    """Joint Nutrition + Recognition dataset aligned by `dish_id` with missing-label mask.

    Anti-leakage rule:
    - When `expose_recognition_labels=False` (default for `val` and `test`), ground-truth
      recognition labels are NOT exposed (`recognition_mask=False`, sentinel `-1.0`),
      guaranteeing validation/test recognition annotations are never used during training
      or model selection.
    """

    def __init__(
        self,
        nutrition_index_csv: Path,
        recognition_index_csv: Path,
        taxonomy_json: Path,
        *,
        split: str,
        scaler: Optional[NutritionTargetScaler] = None,
        target_columns: Sequence[str] = DEFAULT_NUTRITION_TARGETS,
        transform: Optional[Callable[[Image.Image], torch.Tensor]] = None,
        image_root: Optional[Path] = None,
        expose_recognition_labels: Optional[bool] = None,
    ) -> None:
        if not nutrition_index_csv.is_file():
            raise FileNotFoundError(f"Nutrition index CSV not found: {nutrition_index_csv}")
        if not recognition_index_csv.is_file():
            raise FileNotFoundError(f"Recognition index CSV not found: {recognition_index_csv}")
        if not taxonomy_json.is_file():
            raise FileNotFoundError(f"Recognition taxonomy JSON not found: {taxonomy_json}")

        nutr_all = pd.read_csv(nutrition_index_csv)
        recog_all = pd.read_csv(recognition_index_csv)
        if "prepared_split" not in nutr_all.columns:
            raise KeyError(f"`prepared_split` column missing in {nutrition_index_csv}")

        taxonomy = json.loads(taxonomy_json.read_text(encoding="utf-8"))
        self.class_names: list[str] = [c["name"] for c in taxonomy["classes"]]
        self.class_to_idx: dict[str, int] = {
            c["name"]: int(c["index"]) for c in taxonomy["classes"]
        }
        self.num_classes = len(self.class_names)

        # Validate alignment across the full indices before filtering by split
        aligned_all, _ = align_nutrition_and_recognition_frames(
            nutr_all, recog_all, self.class_to_idx
        )
        df = aligned_all[aligned_all["prepared_split"] == split].reset_index(drop=True)

        self.df = df
        self.split = split
        self.scaler = scaler
        self.target_columns = tuple(target_columns)
        self.transform = transform
        self.image_root = image_root
        self.expose_recognition_labels = (
            (split == "train") if expose_recognition_labels is None else bool(expose_recognition_labels)
        )

        raw_matrix = df[list(self.target_columns)].to_numpy(dtype=np.float32)
        self._dish_ids = df["dish_id"].astype(str).tolist()
        self._raw_paths = df["image_path"].astype(str).tolist()
        self._raw_targets = torch.from_numpy(raw_matrix)

        self._has_recognition_annotation: list[bool] = []
        self._recognition_indices: list[Optional[list[int]]] = []
        for raw_json in df["recognition_labels_json"].tolist():
            if pd.isna(raw_json):
                self._has_recognition_annotation.append(False)
                self._recognition_indices.append(None)
            else:
                parsed = json.loads(str(raw_json))
                indices = [self.class_to_idx[name] for name in parsed]
                self._has_recognition_annotation.append(True)
                self._recognition_indices.append(indices)

        self.alignment_stats = {
            "split": split,
            "total_samples": len(self._dish_ids),
            "with_recognition_annotation": int(sum(self._has_recognition_annotation)),
            "missing_recognition_annotation": int(
                len(self._has_recognition_annotation) - sum(self._has_recognition_annotation)
            ),
            "recognition_labels_exposed": self.expose_recognition_labels,
        }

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

        has_annotation = self._has_recognition_annotation[idx]
        can_expose = self.expose_recognition_labels and has_annotation
        if can_expose:
            recog_target = torch.zeros(self.num_classes, dtype=torch.float32)
            indices = self._recognition_indices[idx] or []
            if indices:
                recog_target[indices] = 1.0
            recog_mask = torch.tensor(True, dtype=torch.bool)
        else:
            # Distinct sentinel (-1.0) ensures missing/masked labels are never mistaken for valid all-zero vectors.
            recog_target = torch.full(
                (self.num_classes,), MISSING_RECOGNITION_SENTINEL, dtype=torch.float32
            )
            recog_mask = torch.tensor(False, dtype=torch.bool)

        return {
            "image": img_tensor,
            "targets": target,
            "raw_targets": raw_target,
            "recognition_labels": recog_target,
            "recognition_mask": recog_mask,
            "has_recognition_annotation": torch.tensor(has_annotation, dtype=torch.bool),
            "dish_id": dish_id,
            "split": self.split,
        }

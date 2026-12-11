"""Unit and smoke tests for Nutrition5k PyTorch Datasets and DataLoaders."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataloaders import (
    create_nutrition_dataloaders,
    create_recognition_dataloaders,
)
from src.data.datasets import (
    Nutrition5kRecognitionDataset,
    Nutrition5kRegressionDataset,
    NutritionTargetScaler,
)
from src.data.transforms import build_rgb_transforms


def _write_dummy_rgb(root: Path, dish_id: str, size: tuple[int, int] = (256, 256)) -> None:
    dish_dir = root / dish_id
    dish_dir.mkdir(parents=True, exist_ok=True)
    arr = np.random.randint(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(dish_dir / "rgb.png")


class TestNutrition5kDataLoaders(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.prepared_dir = REPO_ROOT / "data" / "prepared"
        cls.cfg = yaml.safe_load(
            (REPO_ROOT / "configs" / "dataloader.yaml").read_text(encoding="utf-8")
        )
        cls.cfg["dataloader"]["num_workers"] = 0
        cls.cfg["dataloader"]["pin_memory"] = False
        cls.cfg["dataloader"]["batch_size"] = 4

    def test_split_counts_and_disjointness(self) -> None:
        recog_ds, _ = create_recognition_dataloaders(self.cfg, self.prepared_dir)
        self.assertEqual(len(recog_ds["train"]), 2260)
        self.assertEqual(len(recog_ds["val"]), 395)
        self.assertEqual(len(recog_ds["test"]), 474)

        r_train = set(recog_ds["train"].df["dish_id"])
        r_val = set(recog_ds["val"].df["dish_id"])
        r_test = set(recog_ds["test"].df["dish_id"])
        self.assertTrue(r_train.isdisjoint(r_val))
        self.assertTrue(r_train.isdisjoint(r_test))
        self.assertTrue(r_val.isdisjoint(r_test))

        nutr_ds, _, scaler = create_nutrition_dataloaders(self.cfg, self.prepared_dir)
        self.assertEqual(len(nutr_ds["train"]), 2334)
        self.assertEqual(len(nutr_ds["val"]), 420)
        self.assertEqual(len(nutr_ds["test"]), 506)

        n_train = set(nutr_ds["train"].df["dish_id"])
        n_val = set(nutr_ds["val"].df["dish_id"])
        n_test = set(nutr_ds["test"].df["dish_id"])
        self.assertTrue(n_train.isdisjoint(n_val))
        self.assertTrue(n_train.isdisjoint(n_test))
        self.assertTrue(n_val.isdisjoint(n_test))

        # Verify scaler was fit ONLY on train (mean ~ 0, std ~ 1 on train raw targets)
        train_raw = nutr_ds["train"]._raw_targets
        train_scaled = scaler.transform_tensor(train_raw)
        self.assertTrue(torch.allclose(train_scaled.mean(dim=0), torch.zeros(5), atol=1e-4))
        self.assertTrue(
            torch.allclose(train_scaled.std(dim=0, unbiased=False), torch.ones(5), atol=1e-4)
        )

    def test_recognition_batch_shape_dtype_and_multihot(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rgb_root = Path(tmpdir)
            recog_ds, _ = create_recognition_dataloaders(
                self.cfg, self.prepared_dir, image_root=rgb_root
            )
            for split in ("train", "val", "test"):
                ds = recog_ds[split]
                self.assertEqual(ds.num_classes, 89)
                for idx in range(4):
                    did = ds.df.iloc[idx]["dish_id"]
                    _write_dummy_rgb(rgb_root, did)

                loader = DataLoader(Subset(ds, [0, 1, 2, 3]), batch_size=4, shuffle=False)
                batch = next(iter(loader))
                self.assertEqual(batch["image"].shape, (4, 3, 224, 224))
                self.assertEqual(batch["image"].dtype, torch.float32)
                self.assertEqual(batch["labels"].shape, (4, 89))
                self.assertEqual(batch["labels"].dtype, torch.float32)

                unique_vals = set(batch["labels"].unique().tolist())
                self.assertTrue(unique_vals.issubset({0.0, 1.0}))
                self.assertTrue((batch["labels"].sum(dim=1) >= 1).all())

                # Verify label alignment against taxonomy & JSON
                row0_labels = json.loads(ds.df.iloc[0]["recognition_labels_json"])
                expected_idxs = sorted(ds.class_to_idx[name] for name in row0_labels)
                actual_idxs = sorted(torch.nonzero(batch["labels"][0]).squeeze(-1).tolist())
                self.assertEqual(actual_idxs, expected_idxs)

    def test_nutrition_batch_shape_dtype_and_scaler_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            rgb_root = tmp_path / "rgb"
            scaler_path = tmp_path / "nutrition_scaler.json"

            nutr_ds, _, scaler = create_nutrition_dataloaders(
                self.cfg,
                self.prepared_dir,
                image_root=rgb_root,
                scaler_save_path=scaler_path,
            )
            self.assertTrue(scaler_path.is_file())
            loaded_scaler = NutritionTargetScaler.load(scaler_path)
            self.assertEqual(loaded_scaler.mean, scaler.mean)
            self.assertEqual(loaded_scaler.std, scaler.std)

            val_ds = nutr_ds["val"]
            for idx in range(4):
                _write_dummy_rgb(rgb_root, val_ds.df.iloc[idx]["dish_id"])

            loader = DataLoader(Subset(val_ds, [0, 1, 2, 3]), batch_size=4, shuffle=False)
            batch = next(iter(loader))
            self.assertEqual(batch["image"].shape, (4, 3, 224, 224))
            self.assertEqual(batch["image"].dtype, torch.float32)
            self.assertEqual(batch["targets"].shape, (4, 5))
            self.assertEqual(batch["targets"].dtype, torch.float32)
            self.assertEqual(batch["raw_targets"].shape, (4, 5))

            recovered = loaded_scaler.inverse_transform_tensor(batch["targets"])
            self.assertTrue(torch.allclose(recovered, batch["raw_targets"], atol=1e-3))

    def test_missing_image_raises_file_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            empty_rgb_root = Path(tmpdir)
            recog_ds, _ = create_recognition_dataloaders(
                self.cfg, self.prepared_dir, image_root=empty_rgb_root
            )
            with self.assertRaises(FileNotFoundError):
                _ = recog_ds["train"][0]

            nutr_ds, _, _ = create_nutrition_dataloaders(
                self.cfg, self.prepared_dir, image_root=empty_rgb_root
            )
            with self.assertRaises(FileNotFoundError):
                _ = nutr_ds["val"][0]

    def test_train_augments_and_val_is_deterministic(self) -> None:
        img = Image.fromarray(
            np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8), mode="RGB"
        )
        train_tfm = build_rgb_transforms("train", aug_config=self.cfg["augmentation"])
        val_tfm = build_rgb_transforms("val")

        v1 = val_tfm(img)
        v2 = val_tfm(img)
        self.assertTrue(torch.allclose(v1, v2))

        t1 = train_tfm(img)
        t2 = train_tfm(img)
        self.assertFalse(torch.allclose(t1, t2))


if __name__ == "__main__":
    unittest.main()

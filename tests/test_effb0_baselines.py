"""Smoke tests for EfficientNet-B0 Recognition and Nutrition Estimation baselines."""

from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataloaders import create_nutrition_dataloaders, create_recognition_dataloaders
from src.nutrition.model import EfficientNetB0Nutrition
from src.nutrition.trainer import train_nutrition_baseline
from src.recognition.model import EfficientNetB0Recognition
from src.recognition.trainer import train_recognition_baseline


def _write_dummy_rgb(root: Path, dish_id: str) -> None:
    d = root / dish_id
    d.mkdir(parents=True, exist_ok=True)
    arr = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    Image.fromarray(arr).save(d / "rgb.png")


class TestEffB0Baselines(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.prepared_dir = REPO_ROOT / "data" / "prepared"
        cls.dl_cfg = yaml.safe_load(
            (REPO_ROOT / "configs" / "dataloader.yaml").read_text(encoding="utf-8")
        )
        cls.dl_cfg["dataloader"]["num_workers"] = 0
        cls.dl_cfg["dataloader"]["pin_memory"] = False
        cls.dl_cfg["dataloader"]["batch_size"] = 2

        cls.recog_cfg = yaml.safe_load(
            (REPO_ROOT / "configs" / "recognition_effb0.yaml").read_text(encoding="utf-8")
        )
        cls.nutr_cfg = yaml.safe_load(
            (REPO_ROOT / "configs" / "nutrition_effb0.yaml").read_text(encoding="utf-8")
        )

    def test_single_batch_forward_backward(self) -> None:
        x = torch.randn(2, 3, 224, 224)

        recog_model = EfficientNetB0Recognition(num_classes=89, pretrained=False)
        logits = recog_model(x)
        self.assertEqual(logits.shape, (2, 89))
        loss_r = torch.nn.BCEWithLogitsLoss()(logits, torch.zeros(2, 89))
        loss_r.backward()

        nutr_model = EfficientNetB0Nutrition(pretrained=False)
        preds = nutr_model(x)
        self.assertEqual(preds.shape, (2, 5))
        loss_n = torch.nn.SmoothL1Loss()(preds, torch.zeros(2, 5))
        loss_n.backward()

    def test_recognition_one_epoch_smoke_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rgb_root = tmp / "rgb"
            ckpt_dir = tmp / "ckpts"
            rep_dir = tmp / "reports"

            datasets, _ = create_recognition_dataloaders(
                self.dl_cfg, self.prepared_dir, image_root=rgb_root
            )
            mini_loaders = {}
            for sp in ("train", "val", "test"):
                for idx in range(4):
                    _write_dummy_rgb(rgb_root, datasets[sp].df.iloc[idx]["dish_id"])
                mini_loaders[sp] = DataLoader(
                    Subset(datasets[sp], [0, 1, 2, 3]), batch_size=2, shuffle=False
                )

            cfg = copy.deepcopy(self.recog_cfg)
            cfg["model"]["pretrained"] = False
            cfg["training"]["epochs"] = 1
            cfg["training"]["amp"] = False

            res = train_recognition_baseline(
                cfg,
                mini_loaders["train"],
                mini_loaders["val"],
                mini_loaders["test"],
                checkpoint_dir=ckpt_dir,
                report_dir=rep_dir,
                class_names=datasets["train"].class_names,
            )
            self.assertTrue((ckpt_dir / "best.pt").is_file())
            self.assertTrue((ckpt_dir / "latest.pt").is_file())
            self.assertTrue((rep_dir / "history.json").is_file())
            self.assertTrue((rep_dir / "val_metrics.json").is_file())
            self.assertTrue((rep_dir / "test_metrics.json").is_file())
            self.assertEqual(len(res["history"]), 1)
            self.assertIn("macro_f1", res["test_metrics"])
            self.assertIn("per_class", res["test_metrics"])
            self.assertEqual(len(res["test_metrics"]["per_class"]), 89)

            # Resume for epoch 2 from latest.pt
            cfg["training"]["epochs"] = 2
            res2 = train_recognition_baseline(
                cfg,
                mini_loaders["train"],
                mini_loaders["val"],
                mini_loaders["test"],
                checkpoint_dir=ckpt_dir,
                report_dir=rep_dir,
                resume_path=ckpt_dir / "latest.pt",
                class_names=datasets["train"].class_names,
            )
            self.assertEqual([r["epoch"] for r in res2["history"]], [1, 2])

    def test_nutrition_one_epoch_smoke_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rgb_root = tmp / "rgb"
            ckpt_dir = tmp / "ckpts"
            rep_dir = tmp / "reports"

            datasets, _, scaler = create_nutrition_dataloaders(
                self.dl_cfg, self.prepared_dir, image_root=rgb_root
            )
            mini_loaders = {}
            for sp in ("train", "val", "test"):
                for idx in range(4):
                    _write_dummy_rgb(rgb_root, datasets[sp].df.iloc[idx]["dish_id"])
                mini_loaders[sp] = DataLoader(
                    Subset(datasets[sp], [0, 1, 2, 3]), batch_size=2, shuffle=False
                )

            cfg = copy.deepcopy(self.nutr_cfg)
            cfg["model"]["pretrained"] = False
            cfg["training"]["epochs"] = 1
            cfg["training"]["amp"] = False

            res = train_nutrition_baseline(
                cfg,
                mini_loaders["train"],
                mini_loaders["val"],
                scaler,
                mini_loaders["test"],
                checkpoint_dir=ckpt_dir,
                report_dir=rep_dir,
            )
            self.assertTrue((ckpt_dir / "best.pt").is_file())
            self.assertTrue((ckpt_dir / "latest.pt").is_file())
            self.assertTrue((rep_dir / "history.json").is_file())
            self.assertTrue((rep_dir / "val_metrics.json").is_file())
            self.assertTrue((rep_dir / "test_metrics.json").is_file())
            self.assertEqual(len(res["history"]), 1)
            for t in ("calories", "total_mass", "protein", "carbohydrate", "fat"):
                self.assertIn(t, res["test_metrics"]["per_target"])
                self.assertIn("mae", res["test_metrics"]["per_target"][t])
                self.assertIn("rmse", res["test_metrics"]["per_target"][t])


if __name__ == "__main__":
    unittest.main()

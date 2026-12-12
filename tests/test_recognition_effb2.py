"""Unit and smoke tests for EfficientNet-B2 Recognition (v2)."""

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

from src.data.dataloaders import create_recognition_dataloaders
from src.evaluation.classification_metrics import tune_per_class_thresholds_on_validation
from src.recognition.losses import AsymmetricLoss
from src.recognition.model import EfficientNetB2Recognition
from src.recognition.trainer_b2 import resolve_batch_and_grad_accum, train_recognition_effb2
from src.training.common import RuntimeEnvironment


def _write_dummy_rgb(root: Path, dish_id: str, size: int = 260) -> None:
    d = root / dish_id
    d.mkdir(parents=True, exist_ok=True)
    arr = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
    Image.fromarray(arr).save(d / "rgb.png")


class TestRecognitionEffB2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.prepared_dir = REPO_ROOT / "data" / "prepared"
        cls.dl_cfg = yaml.safe_load(
            (REPO_ROOT / "configs" / "dataloader.yaml").read_text(encoding="utf-8")
        )
        cls.b2_cfg = yaml.safe_load(
            (REPO_ROOT / "configs" / "recognition_effb2.yaml").read_text(encoding="utf-8")
        )
        cls.dl_cfg["dataloader"]["num_workers"] = 0
        cls.dl_cfg["dataloader"]["pin_memory"] = False
        cls.dl_cfg["dataloader"]["batch_size"] = 2
        cls.dl_cfg["image"]["input_size"] = cls.b2_cfg["image"]["input_size"]
        cls.dl_cfg["augmentation"] = cls.b2_cfg["augmentation"]

    def test_asymmetric_loss_and_b2_forward_backward(self) -> None:
        x = torch.randn(2, 3, 260, 260)
        y = torch.zeros(2, 89)
        y[0, [0, 3]] = 1.0
        y[1, [5]] = 1.0

        model = EfficientNetB2Recognition(num_classes=89, pretrained=False, dropout=0.3)
        logits = model(x)
        self.assertEqual(logits.shape, (2, 89))

        loss_fn = AsymmetricLoss(gamma_neg=4.0, gamma_pos=1.0, clip=0.05)
        loss = loss_fn(logits, y)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss.item()), 0.0)
        loss.backward()

    def test_t4_batch_and_grad_accum_resolution(self) -> None:
        t4_env = RuntimeEnvironment("cuda", "Tesla T4", 15.0, True, "float16", True)
        micro_bs, accum = resolve_batch_and_grad_accum(t4_env, self.b2_cfg["training"])
        self.assertEqual((micro_bs, accum), (16, 2))

        a100_env = RuntimeEnvironment("cuda", "NVIDIA A100", 40.0, True, "bfloat16", False)
        micro_bs_a, accum_a = resolve_batch_and_grad_accum(a100_env, self.b2_cfg["training"])
        self.assertEqual((micro_bs_a, accum_a), (32, 1))

    def test_per_class_threshold_tuning_with_rare_fallback(self) -> None:
        rng = np.random.default_rng(0)
        y_true = np.zeros((30, 5), dtype=np.int32)
        y_true[:10, 0] = 1
        y_true[:2, 1] = 1  # below min_support=5 -> should use global threshold
        y_prob = rng.uniform(0.1, 0.9, size=(30, 5))
        y_prob[:10, 0] = 0.85

        thresholds, metrics = tune_per_class_thresholds_on_validation(
            y_true, y_prob, candidates=(0.25, 0.5, 0.75), min_support=5
        )
        self.assertEqual(len(thresholds), 5)
        self.assertIn("macro_f1", metrics)
        self.assertIsInstance(metrics["threshold"], list)

    def test_effb2_one_epoch_smoke_grad_accum_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rgb_root = tmp / "rgb"
            ckpt_dir = tmp / "ckpts_b2"
            rep_dir = tmp / "reports_b2"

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

            cfg = copy.deepcopy(self.b2_cfg)
            cfg["model"]["pretrained"] = False
            cfg["training"]["epochs"] = 1
            cfg["training"]["amp"] = False

            res = train_recognition_effb2(
                cfg,
                mini_loaders["train"],
                mini_loaders["val"],
                mini_loaders["test"],
                checkpoint_dir=ckpt_dir,
                report_dir=rep_dir,
                class_names=datasets["train"].class_names,
                grad_accum_steps=2,
            )
            self.assertTrue((ckpt_dir / "best.pt").is_file())
            self.assertTrue((ckpt_dir / "latest.pt").is_file())
            self.assertTrue((rep_dir / "history.json").is_file())
            self.assertTrue((rep_dir / "val_metrics.json").is_file())
            self.assertTrue((rep_dir / "test_metrics.json").is_file())
            self.assertEqual(res["history"][0]["grad_accum_steps"], 2)
            self.assertEqual(len(res["tuned_val_threshold"]), 89)
            self.assertEqual(len(res["test_metrics"]["per_class"]), 89)

            # Resume epoch 2 from latest.pt
            cfg["training"]["epochs"] = 2
            res2 = train_recognition_effb2(
                cfg,
                mini_loaders["train"],
                mini_loaders["val"],
                mini_loaders["test"],
                checkpoint_dir=ckpt_dir,
                report_dir=rep_dir,
                resume_path=ckpt_dir / "latest.pt",
                class_names=datasets["train"].class_names,
                grad_accum_steps=2,
            )
            self.assertEqual([r["epoch"] for r in res2["history"]], [1, 2])


if __name__ == "__main__":
    unittest.main()

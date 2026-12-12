"""Unit and smoke tests for ConvNeXt-Tiny Recognition and three-way comparison."""

from __future__ import annotations

import contextlib
import copy
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataloaders import create_recognition_dataloaders
from src.evaluation.compare_recognition_three_way import run_three_way_recognition_comparison
from src.recognition.model import ConvNeXtTinyRecognition, EfficientNetB0Recognition, EfficientNetB2Recognition
from src.recognition.trainer_convnext import compute_multilabel_map, train_recognition_convnext_tiny


class _StubConvNeXtBackbone(nn.Module):
    def __init__(self, num_features: int = 768) -> None:
        super().__init__()
        self.num_features = num_features
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=4, stride=4),
            nn.GELU(),
            nn.Conv2d(16, num_features, kernel_size=1),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)


@contextlib.contextmanager
def _stub_timm_module():
    """Provide a lightweight `timm` stub without disturbing other `sys.modules` entries."""
    created_calls: list[dict[str, object]] = []
    stub_timm = types.ModuleType("timm")

    def create_model(model_name: str, *, pretrained: bool = True, num_classes: int = 0, global_pool: str = "avg"):
        created_calls.append(
            {
                "model_name": model_name,
                "pretrained": pretrained,
                "num_classes": num_classes,
                "global_pool": global_pool,
            }
        )
        return _StubConvNeXtBackbone(num_features=768)

    stub_timm.create_model = create_model  # type: ignore[attr-defined]
    had_timm = "timm" in sys.modules
    orig_timm = sys.modules.get("timm")
    sys.modules["timm"] = stub_timm
    try:
        yield created_calls
    finally:
        if had_timm:
            sys.modules["timm"] = orig_timm  # type: ignore[assignment]
        else:
            sys.modules.pop("timm", None)


def _write_dummy_rgb(root: Path, dish_id: str, size: int = 224) -> None:
    d = root / dish_id
    d.mkdir(parents=True, exist_ok=True)
    arr = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
    Image.fromarray(arr).save(d / "rgb.png")


class TestRecognitionConvNeXtTiny(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.prepared_dir = REPO_ROOT / "data" / "prepared"
        cls.dl_cfg = yaml.safe_load(
            (REPO_ROOT / "configs" / "dataloader.yaml").read_text(encoding="utf-8")
        )
        cls.cnx_cfg = yaml.safe_load(
            (REPO_ROOT / "configs" / "recognition_convnext_tiny.yaml").read_text(encoding="utf-8")
        )
        cls.dl_cfg["dataloader"]["num_workers"] = 0
        cls.dl_cfg["dataloader"]["pin_memory"] = False
        cls.dl_cfg["dataloader"]["batch_size"] = 2

    def test_no_fallback_when_timm_missing(self) -> None:
        had_timm = "timm" in sys.modules
        orig_timm = sys.modules.get("timm")
        sys.modules["timm"] = None  # type: ignore[assignment]
        try:
            with self.assertRaises(ImportError):
                ConvNeXtTinyRecognition(num_classes=89, pretrained=False)
        finally:
            if had_timm:
                sys.modules["timm"] = orig_timm  # type: ignore[assignment]
            else:
                sys.modules.pop("timm", None)

    def test_forward_shape_sigmoid_range_and_bce_backward(self) -> None:
        with _stub_timm_module() as calls:
            model = ConvNeXtTinyRecognition(num_classes=89, pretrained=True, dropout=0.2)
            self.assertEqual(calls[0]["model_name"], "convnext_tiny")
            self.assertTrue(calls[0]["pretrained"])
            self.assertEqual(model.backbone_source, "timm:convnext_tiny")

            x = torch.randn(3, 3, 224, 224)
            logits = model(x)
            self.assertEqual(tuple(logits.shape), (3, 89))

            probs = torch.sigmoid(logits)
            self.assertTrue(bool(torch.all(probs >= 0.0)))
            self.assertTrue(bool(torch.all(probs <= 1.0)))

            targets = torch.zeros(3, 89)
            targets[0, [1, 4]] = 1.0
            targets[1, [10]] = 1.0
            loss = nn.BCEWithLogitsLoss()(logits, targets)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()

    def test_map_computation_handles_zero_support_classes(self) -> None:
        y_true = np.zeros((6, 4), dtype=np.int32)
        y_true[:3, 0] = 1
        y_true[2:5, 1] = 1
        # classes 2 and 3 have 0 positive support
        y_prob = np.full((6, 4), 0.2)
        y_prob[:3, 0] = 0.9
        y_prob[2:5, 1] = 0.8
        res = compute_multilabel_map(y_true, y_prob)
        self.assertEqual(res["num_classes_with_support"], 2)
        self.assertIsNotNone(res["macro_map"])
        self.assertIsNotNone(res["micro_map"])

    def test_smoke_train_checkpoint_metadata_resume_and_three_way_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rgb_root = tmp / "rgb"
            ckpt_dir = tmp / "ckpts_cnx"
            rep_dir = tmp / "reports_cnx"
            comp_dir = tmp / "three_way"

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

            cfg = copy.deepcopy(self.cnx_cfg)
            cfg["training"]["epochs"] = 1
            cfg["training"]["amp"] = False

            with _stub_timm_module() as calls:
                res1 = train_recognition_convnext_tiny(
                    cfg,
                    mini_loaders["train"],
                    mini_loaders["val"],
                    mini_loaders["test"],
                    checkpoint_dir=ckpt_dir,
                    report_dir=rep_dir,
                    class_names=datasets["val"].class_names,
                    grad_accum_steps=1,
                )
                self.assertTrue(calls[0]["pretrained"])
                best_ckpt = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
                self.assertEqual(best_ckpt["extra"]["architecture_name"], "ConvNeXtTinyRecognition")
                self.assertEqual(best_ckpt["extra"]["backbone_name"], "convnext_tiny")
                self.assertEqual(best_ckpt["extra"]["num_classes"], 89)
                self.assertEqual(len(best_ckpt["extra"]["class_mapping"]), 89)
                self.assertEqual(best_ckpt["extra"]["image_size"], 224)
                self.assertIn("preprocessing", best_ckpt["extra"])
                self.assertIn("training_config", best_ckpt["extra"])

                self.assertTrue((rep_dir / "val_threshold_ablation.csv").is_file())
                self.assertTrue((rep_dir / "per_class_metrics.csv").is_file())
                self.assertTrue((rep_dir / "training_summary.json").is_file())
                self.assertEqual(len(res1["val_ablation_df"]), 4)

                # Resume to epoch 2 -> must set pretrained=False
                cfg["training"]["epochs"] = 2
                calls.clear()
                res2 = train_recognition_convnext_tiny(
                    cfg,
                    mini_loaders["train"],
                    mini_loaders["val"],
                    mini_loaders["test"],
                    checkpoint_dir=ckpt_dir,
                    report_dir=rep_dir,
                    resume_path=ckpt_dir / "latest.pt",
                    class_names=datasets["val"].class_names,
                    grad_accum_steps=1,
                )
                self.assertFalse(calls[0]["pretrained"])
                self.assertEqual(len(res2["history"]), 2)

                # Three-way comparison compatibility check
                b0_ckpt = tmp / "b0_best.pt"
                b2_ckpt = tmp / "b2_best.pt"
                torch.save(
                    {"model_state_dict": EfficientNetB0Recognition(89, pretrained=False).state_dict()},
                    b0_ckpt,
                )
                torch.save(
                    {"model_state_dict": EfficientNetB2Recognition(89, pretrained=False).state_dict()},
                    b2_ckpt,
                )

                comp = run_three_way_recognition_comparison(
                    model_specs=[
                        {
                            "label": "EfficientNet-B0",
                            "arch_key": "efficientnet_b0",
                            "checkpoint": b0_ckpt,
                            "val_loader": mini_loaders["val"],
                            "test_loader": mini_loaders["test"],
                        },
                        {
                            "label": "EfficientNet-B2",
                            "arch_key": "efficientnet_b2",
                            "checkpoint": b2_ckpt,
                            "val_loader": mini_loaders["val"],
                            "test_loader": mini_loaders["test"],
                        },
                        {
                            "label": "ConvNeXt-Tiny",
                            "arch_key": "convnext_tiny",
                            "checkpoint": ckpt_dir / "best.pt",
                            "val_loader": mini_loaders["val"],
                            "test_loader": mini_loaders["test"],
                            "report_dir": rep_dir,
                        },
                    ],
                    class_names=datasets["val"].class_names,
                    output_dir=comp_dir,
                    device="cpu",
                    min_supports=(5, 15, 20),
                )
                comp_df = pd.read_csv(comp["artifacts"]["test_comparison_csv"])
                self.assertEqual(list(comp_df["model"]), ["EfficientNet-B0", "EfficientNet-B2", "ConvNeXt-Tiny"])
                self.assertEqual(len(pd.read_csv(comp["artifacts"]["val_threshold_ablation_csv"])), 12)

    def test_pretrained_false_fresh_train_and_invalid_resume_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rgb_root = tmp / "rgb"
            ckpt_dir = tmp / "ckpts_cnx"
            rep_dir = tmp / "reports_cnx"

            datasets, _ = create_recognition_dataloaders(
                self.dl_cfg, self.prepared_dir, image_root=rgb_root
            )
            mini_loaders = {}
            for sp in ("train", "val"):
                for idx in range(4):
                    _write_dummy_rgb(rgb_root, datasets[sp].df.iloc[idx]["dish_id"])
                mini_loaders[sp] = DataLoader(
                    Subset(datasets[sp], [0, 1, 2, 3]), batch_size=2, shuffle=False
                )

            cfg = copy.deepcopy(self.cnx_cfg)
            cfg["model"]["pretrained"] = False
            cfg["training"]["epochs"] = 1
            cfg["training"]["amp"] = False

            with _stub_timm_module() as calls:
                # 1. Fresh train with pretrained=false
                train_recognition_convnext_tiny(
                    cfg,
                    mini_loaders["train"],
                    mini_loaders["val"],
                    checkpoint_dir=ckpt_dir,
                    report_dir=rep_dir,
                    resume_path=None,
                    class_names=datasets["val"].class_names,
                    grad_accum_steps=1,
                )
                self.assertFalse(calls[0]["pretrained"])

                # 2. Resume with non-existent path -> FileNotFoundError
                with self.assertRaises(FileNotFoundError):
                    train_recognition_convnext_tiny(
                        cfg,
                        mini_loaders["train"],
                        mini_loaders["val"],
                        checkpoint_dir=ckpt_dir,
                        report_dir=rep_dir,
                        resume_path=tmp / "missing_latest.pt",
                        class_names=datasets["val"].class_names,
                        grad_accum_steps=1,
                    )

                # 3. Resume with corrupt bytes -> RuntimeError
                corrupt_ckpt = tmp / "corrupt.pt"
                corrupt_ckpt.write_bytes(b"not a valid torch checkpoint")
                with self.assertRaises(RuntimeError):
                    train_recognition_convnext_tiny(
                        cfg,
                        mini_loaders["train"],
                        mini_loaders["val"],
                        checkpoint_dir=ckpt_dir,
                        report_dir=rep_dir,
                        resume_path=corrupt_ckpt,
                        class_names=datasets["val"].class_names,
                        grad_accum_steps=1,
                    )

                # 4. Resume with missing required keys -> ValueError
                incomplete_ckpt = tmp / "incomplete.pt"
                torch.save({"epoch": 1}, incomplete_ckpt)
                with self.assertRaises(ValueError):
                    train_recognition_convnext_tiny(
                        cfg,
                        mini_loaders["train"],
                        mini_loaders["val"],
                        checkpoint_dir=ckpt_dir,
                        report_dir=rep_dir,
                        resume_path=incomplete_ckpt,
                        class_names=datasets["val"].class_names,
                        grad_accum_steps=1,
                    )

                # 5. Resume with wrong backbone metadata -> ValueError
                wrong_backbone_ckpt = tmp / "wrong_backbone.pt"
                torch.save(
                    {
                        "epoch": 1,
                        "model_state_dict": {},
                        "optimizer_state_dict": {},
                        "extra": {"backbone_name": "efficientnet_b0", "num_classes": 89},
                    },
                    wrong_backbone_ckpt,
                )
                with self.assertRaises(ValueError):
                    train_recognition_convnext_tiny(
                        cfg,
                        mini_loaders["train"],
                        mini_loaders["val"],
                        checkpoint_dir=ckpt_dir,
                        report_dir=rep_dir,
                        resume_path=wrong_backbone_ckpt,
                        class_names=datasets["val"].class_names,
                        grad_accum_steps=1,
                    )

                # 6. Resume with mismatched state_dict keys -> RuntimeError (strict=True)
                bad_sd_ckpt = tmp / "bad_state_dict.pt"
                torch.save(
                    {
                        "epoch": 1,
                        "model_state_dict": {"nonexistent.weight": torch.zeros(1)},
                        "optimizer_state_dict": {},
                        "extra": {"backbone_name": "convnext_tiny", "num_classes": 89},
                    },
                    bad_sd_ckpt,
                )
                with self.assertRaises(RuntimeError):
                    train_recognition_convnext_tiny(
                        cfg,
                        mini_loaders["train"],
                        mini_loaders["val"],
                        checkpoint_dir=ckpt_dir,
                        report_dir=rep_dir,
                        resume_path=bad_sd_ckpt,
                        class_names=datasets["val"].class_names,
                        grad_accum_steps=1,
                    )


if __name__ == "__main__":
    unittest.main()

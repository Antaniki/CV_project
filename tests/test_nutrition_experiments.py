"""Unit and smoke tests for Nutrition N1, N2, N3 experiments and 4-way comparison."""

from __future__ import annotations

import ast
import contextlib
import copy
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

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

from src.data.dataloaders import (
    create_multitask_nutrition_dataloaders,
    create_nutrition_dataloaders,
)
from src.data.datasets import (
    MISSING_RECOGNITION_SENTINEL,
    Nutrition5kMultitaskDataset,
    NutritionTargetScaler,
    align_nutrition_and_recognition_frames,
)
from src.evaluation.compare_nutrition_models import run_nutrition_model_comparison
from src.evaluation.regression_metrics import compute_nutrition_metrics
from src.nutrition.model import (
    ConvNeXtTinyMultitaskNutrition,
    ConvNeXtTinyNutrition,
    EfficientNetB0Nutrition,
    EfficientNetV2SNutrition,
)
from src.nutrition.trainer_experiments import (
    compute_masked_recognition_loss,
    load_compatible_recognition_backbone,
    run_nutrition_gpu_smoke_test,
    train_nutrition_experiment,
)
from src.recognition.model import ConvNeXtTinyRecognition
from src.recognition.trainer import train_recognition_baseline
from src.recognition.trainer_convnext import train_recognition_convnext_tiny
from src.training.common import RuntimeEnvironment, detect_runtime_environment


class _StubBackbone(nn.Module):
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
def _stub_timm_module(supported_models: dict[str, int] | None = None):
    """Stub `timm` with configurable supported model names and feature dims."""
    supported = supported_models or {
        "efficientnet_b0": 1280,
        "convnext_tiny": 768,
        "tf_efficientnetv2_s": 1280,
    }
    created_calls: list[dict[str, object]] = []
    stub_timm = types.ModuleType("timm")
    stub_timm.__version__ = "1.0.0-stub"

    def list_models(pattern: str = "*"):
        return [name for name in supported if name == pattern or pattern == "*"]

    def create_model(
        model_name: str,
        *,
        pretrained: bool = True,
        num_classes: int = 0,
        global_pool: str = "avg",
    ):
        created_calls.append(
            {
                "model_name": model_name,
                "pretrained": pretrained,
                "num_classes": num_classes,
                "global_pool": global_pool,
            }
        )
        return _StubBackbone(num_features=supported[model_name])

    stub_timm.list_models = list_models  # type: ignore[attr-defined]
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


class TestNutritionExperiments(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.prepared_dir = REPO_ROOT / "data" / "prepared"
        cls.dl_cfg = yaml.safe_load(
            (REPO_ROOT / "configs" / "dataloader.yaml").read_text(encoding="utf-8")
        )
        cls.dl_cfg["dataloader"]["num_workers"] = 0
        cls.dl_cfg["dataloader"]["pin_memory"] = False
        cls.dl_cfg["dataloader"]["batch_size"] = 2

        cls.cfg_n0 = yaml.safe_load(
            (REPO_ROOT / "configs" / "nutrition_effb0.yaml").read_text(encoding="utf-8")
        )
        cls.cfg_n1 = yaml.safe_load(
            (REPO_ROOT / "configs" / "nutrition_convnext_tiny.yaml").read_text(encoding="utf-8")
        )
        cls.cfg_n2 = yaml.safe_load(
            (REPO_ROOT / "configs" / "nutrition_efficientnetv2_s.yaml").read_text(encoding="utf-8")
        )
        cls.cfg_n3 = yaml.safe_load(
            (REPO_ROOT / "configs" / "nutrition_convnext_multitask.yaml").read_text(encoding="utf-8")
        )

    def test_n1_n2_n3_forward_shapes_and_backward_finite_loss(self) -> None:
        x = torch.randn(3, 3, 224, 224)
        targets = torch.randn(3, 5)

        with _stub_timm_module() as calls:
            n1 = ConvNeXtTinyNutrition(pretrained=True)
            out1 = n1(x)
            self.assertEqual(tuple(out1.shape), (3, 5))
            loss1 = nn.SmoothL1Loss()(out1, targets)
            self.assertTrue(torch.isfinite(loss1))
            loss1.backward()

            n2 = EfficientNetV2SNutrition(pretrained=True)
            out2 = n2(x)
            self.assertEqual(tuple(out2.shape), (3, 5))
            loss2 = nn.SmoothL1Loss()(out2, targets)
            self.assertTrue(torch.isfinite(loss2))
            loss2.backward()

            n3 = ConvNeXtTinyMultitaskNutrition(num_classes=89, pretrained=True)
            out3 = n3(x)
            self.assertIsInstance(out3, dict)
            self.assertEqual(tuple(out3["nutrition"].shape), (3, 5))
            self.assertEqual(tuple(out3["recognition_logits"].shape), (3, 89))

            recog_targets = torch.tensor(
                [[0.0] * 89, [MISSING_RECOGNITION_SENTINEL] * 89, [1.0] + [0.0] * 88],
                dtype=torch.float32,
            )
            recog_mask = torch.tensor([True, False, True], dtype=torch.bool)
            recog_loss, valid_cnt = compute_masked_recognition_loss(
                out3["recognition_logits"], recog_targets, recog_mask, nn.BCEWithLogitsLoss()
            )
            self.assertEqual(valid_cnt, 2)
            nutr_loss = nn.SmoothL1Loss()(out3["nutrition"], targets)
            total_loss = 1.0 * nutr_loss + 0.5 * recog_loss
            self.assertTrue(torch.isfinite(total_loss))
            total_loss.backward()

            self.assertEqual(
                [c["model_name"] for c in calls],
                ["convnext_tiny", "tf_efficientnetv2_s", "convnext_tiny"],
            )

    def test_no_silent_fallback_when_timm_missing_or_unsupported_identifier(self) -> None:
        had_timm = "timm" in sys.modules
        orig_timm = sys.modules.get("timm")
        sys.modules["timm"] = None  # type: ignore[assignment]
        try:
            with self.assertRaises(ImportError):
                ConvNeXtTinyNutrition(pretrained=False)
            with self.assertRaises(ImportError):
                EfficientNetV2SNutrition(pretrained=False)
        finally:
            if had_timm:
                sys.modules["timm"] = orig_timm  # type: ignore[assignment]
            else:
                sys.modules.pop("timm", None)

        with _stub_timm_module({"convnext_tiny": 768}):
            with self.assertRaises(ValueError):
                EfficientNetV2SNutrition(pretrained=True)

    def test_masked_recognition_loss_handles_all_missing_and_distinguishes_all_zero(self) -> None:
        logits = torch.randn(2, 89, requires_grad=True)
        # All missing (-1.0 sentinel) -> mask all False -> loss == 0.0 and finite
        missing_targets = torch.full((2, 89), MISSING_RECOGNITION_SENTINEL)
        mask_none = torch.tensor([False, False], dtype=torch.bool)
        loss_none, cnt_none = compute_masked_recognition_loss(
            logits, missing_targets, mask_none, nn.BCEWithLogitsLoss()
        )
        self.assertEqual(cnt_none, 0)
        self.assertEqual(float(loss_none.item()), 0.0)
        self.assertTrue(torch.isfinite(loss_none))

        # Valid all-zero vector with mask True -> non-zero BCE loss
        zero_targets = torch.zeros((2, 89), dtype=torch.float32)
        mask_all = torch.tensor([True, True], dtype=torch.bool)
        loss_valid, cnt_valid = compute_masked_recognition_loss(
            logits, zero_targets, mask_all, nn.BCEWithLogitsLoss()
        )
        self.assertEqual(cnt_valid, 2)
        self.assertGreater(float(loss_valid.item()), 0.0)

        # Guard against negative sentinel slipping into masked-in row
        with self.assertRaises(ValueError):
            compute_masked_recognition_loss(
                logits, missing_targets, mask_all, nn.BCEWithLogitsLoss()
            )

    def test_real_dataset_alignment_anti_leakage_and_missing_vs_zero_distinction(self) -> None:
        datasets, _, scaler = create_multitask_nutrition_dataloaders(
            self.dl_cfg, self.prepared_dir, splits=("train", "val", "test")
        )
        self.assertEqual(datasets["train"].alignment_stats["total_samples"], 2334)
        self.assertEqual(datasets["train"].alignment_stats["with_recognition_annotation"], 2260)
        self.assertEqual(datasets["train"].alignment_stats["missing_recognition_annotation"], 74)
        self.assertTrue(datasets["train"].expose_recognition_labels)

        self.assertEqual(datasets["val"].alignment_stats["total_samples"], 420)
        self.assertEqual(datasets["val"].alignment_stats["with_recognition_annotation"], 395)
        self.assertEqual(datasets["val"].alignment_stats["missing_recognition_annotation"], 25)
        self.assertFalse(datasets["val"].expose_recognition_labels)

        self.assertEqual(datasets["test"].alignment_stats["total_samples"], 506)
        self.assertEqual(datasets["test"].alignment_stats["with_recognition_annotation"], 474)
        self.assertEqual(datasets["test"].alignment_stats["missing_recognition_annotation"], 32)
        self.assertFalse(datasets["test"].expose_recognition_labels)

        # Verify train missing-label sample uses sentinel (-1.0) and mask=False, not all-zero
        with tempfile.TemporaryDirectory() as tmpdir:
            rgb_root = Path(tmpdir)
            train_ds = datasets["train"]
            missing_idx = next(
                i for i, has_ann in enumerate(train_ds._has_recognition_annotation) if not has_ann
            )
            valid_idx = next(
                i for i, has_ann in enumerate(train_ds._has_recognition_annotation) if has_ann
            )
            _write_dummy_rgb(rgb_root, train_ds._dish_ids[missing_idx])
            _write_dummy_rgb(rgb_root, train_ds._dish_ids[valid_idx])

            train_ds_tmp = Nutrition5kMultitaskDataset(
                self.prepared_dir / "nutrition_cafe1_index.csv",
                self.prepared_dir / "recognition_cafe1_index.csv",
                self.prepared_dir / "recognition_taxonomy.json",
                split="train",
                scaler=scaler,
                image_root=rgb_root,
                expose_recognition_labels=True,
            )
            item_miss = train_ds_tmp[missing_idx]
            self.assertFalse(bool(item_miss["recognition_mask"]))
            self.assertFalse(bool(item_miss["has_recognition_annotation"]))
            self.assertTrue(torch.all(item_miss["recognition_labels"] == MISSING_RECOGNITION_SENTINEL))

            item_ok = train_ds_tmp[valid_idx]
            self.assertTrue(bool(item_ok["recognition_mask"]))
            self.assertTrue(bool(item_ok["has_recognition_annotation"]))
            self.assertGreaterEqual(float(item_ok["recognition_labels"].sum().item()), 1.0)

            # On val, even samples WITH recognition annotation must remain masked/hidden!
            val_ds_tmp = Nutrition5kMultitaskDataset(
                self.prepared_dir / "nutrition_cafe1_index.csv",
                self.prepared_dir / "recognition_cafe1_index.csv",
                self.prepared_dir / "recognition_taxonomy.json",
                split="val",
                scaler=scaler,
                image_root=rgb_root,
            )
            _write_dummy_rgb(rgb_root, val_ds_tmp._dish_ids[0])
            val_item = val_ds_tmp[0]
            self.assertFalse(bool(val_item["recognition_mask"]))
            self.assertTrue(torch.all(val_item["recognition_labels"] == MISSING_RECOGNITION_SENTINEL))

    def test_alignment_by_id_handles_shuffled_rows_and_rejects_bad_ids(self) -> None:
        nutr_df = pd.DataFrame(
            {
                "dish_id": ["d2", "d1", "d3"],
                "prepared_split": ["train", "train", "train"],
                "image_path": ["p2", "p1", "p3"],
            }
        )
        # Reversed row order in recognition_df, d2 missing
        recog_df = pd.DataFrame(
            {
                "dish_id": ["d3", "d1"],
                "prepared_split": ["train", "train"],
                "image_path": ["p3", "p1"],
                "recognition_labels_json": ['["apple"]', '["almonds"]'],
            }
        )
        class_to_idx = {"almonds": 0, "apple": 1}

        aligned, stats = align_nutrition_and_recognition_frames(nutr_df, recog_df, class_to_idx)
        self.assertEqual(stats["matched_recognition_rows"], 2)
        self.assertEqual(stats["missing_recognition_rows"], 1)
        row_d1 = aligned[aligned["dish_id"] == "d1"].iloc[0]
        row_d2 = aligned[aligned["dish_id"] == "d2"].iloc[0]
        self.assertEqual(row_d1["recognition_labels_json"], '["almonds"]')
        self.assertTrue(pd.isna(row_d2["recognition_labels_json"]))

        # Duplicate dish_id
        dup_recog = pd.concat([recog_df, recog_df.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            align_nutrition_and_recognition_frames(nutr_df, dup_recog, class_to_idx)

        # Unmatched dish_id in recognition
        extra_recog = pd.concat(
            [
                recog_df,
                pd.DataFrame(
                    {
                        "dish_id": ["d999"],
                        "prepared_split": ["train"],
                        "image_path": ["p999"],
                        "recognition_labels_json": ['["apple"]'],
                    }
                ),
            ],
            ignore_index=True,
        )
        with self.assertRaises(ValueError):
            align_nutrition_and_recognition_frames(nutr_df, extra_recog, class_to_idx)

        # Split mismatch (leakage check)
        bad_split_recog = recog_df.copy()
        bad_split_recog.loc[0, "prepared_split"] = "val"
        with self.assertRaises(ValueError):
            align_nutrition_and_recognition_frames(nutr_df, bad_split_recog, class_to_idx)

        # Unknown class label
        bad_cls_recog = recog_df.copy()
        bad_cls_recog.loc[0, "recognition_labels_json"] = '["unknown_food"]'
        with self.assertRaises(ValueError):
            align_nutrition_and_recognition_frames(nutr_df, bad_cls_recog, class_to_idx)

    def test_recognition_checkpoint_backbone_init_and_incompatibility_rejection(self) -> None:
        taxonomy = json.loads(
            (self.prepared_dir / "recognition_taxonomy.json").read_text(encoding="utf-8")
        )
        class_names = [c["name"] for c in taxonomy["classes"]]
        class_mapping = {name: idx for idx, name in enumerate(class_names)}

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with _stub_timm_module():
                recog_model = ConvNeXtTinyRecognition(num_classes=89, pretrained=False)
                # Mutate weights uniquely to verify exact transfer
                with torch.no_grad():
                    for p in recog_model.backbone.parameters():
                        p.fill_(0.1234)
                valid_ckpt = tmp / "recog_best.pt"
                torch.save(
                    {
                        "epoch": 7,
                        "best_metric": 0.55,
                        "model_state_dict": recog_model.state_dict(),
                        "extra": {
                            "architecture_name": "ConvNeXtTinyRecognition",
                            "backbone_name": "convnext_tiny",
                            "num_classes": 89,
                            "class_mapping": class_mapping,
                            "image_size": 224,
                            "preprocessing": {
                                "input_size": 224,
                                "imagenet_mean": [0.485, 0.456, 0.406],
                                "imagenet_std": [0.229, 0.224, 0.225],
                            },
                        },
                    },
                    valid_ckpt,
                )

                n3 = ConvNeXtTinyMultitaskNutrition(num_classes=89, pretrained=False)
                report = load_compatible_recognition_backbone(
                    n3,
                    valid_ckpt,
                    expected_backbone="convnext_tiny",
                    expected_num_classes=89,
                    expected_class_names=class_names,
                )
                self.assertGreater(report["loaded_backbone_param_count"], 0)
                self.assertIn("head.1.weight", report["excluded_checkpoint_keys"])
                self.assertIn("head.1.bias", report["excluded_checkpoint_keys"])
                self.assertTrue(
                    any(k.startswith("nutrition_heads.") for k in report["newly_initialized_model_keys"])
                )
                self.assertTrue(
                    any(k.startswith("recognition_head.") for k in report["newly_initialized_model_keys"])
                )
                for p in n3.backbone.parameters():
                    self.assertTrue(torch.allclose(p, torch.full_like(p, 0.1234)))

                # 1. Wrong backbone metadata -> ValueError
                bad_backbone = tmp / "bad_backbone.pt"
                torch.save(
                    {
                        "model_state_dict": recog_model.state_dict(),
                        "extra": {"backbone_name": "efficientnet_b2", "num_classes": 89},
                    },
                    bad_backbone,
                )
                with self.assertRaises(ValueError):
                    load_compatible_recognition_backbone(n3, bad_backbone)

                # 2. Wrong class_mapping -> ValueError
                bad_map = dict(class_mapping)
                bad_map["almonds"] = 88
                bad_map_ckpt = tmp / "bad_map.pt"
                torch.save(
                    {
                        "model_state_dict": recog_model.state_dict(),
                        "extra": {"backbone_name": "convnext_tiny", "num_classes": 89, "class_mapping": bad_map},
                    },
                    bad_map_ckpt,
                )
                with self.assertRaises(ValueError):
                    load_compatible_recognition_backbone(
                        n3, bad_map_ckpt, expected_class_names=class_names
                    )

                # 3. Shape mismatch in backbone weights (no strict=False fallback!) -> ValueError
                bad_shape_sd = copy.deepcopy(recog_model.state_dict())
                first_bb_key = next(k for k in bad_shape_sd if k.startswith("backbone."))
                bad_shape_sd[first_bb_key] = torch.zeros(1)
                bad_shape_ckpt = tmp / "bad_shape.pt"
                torch.save(
                    {
                        "model_state_dict": bad_shape_sd,
                        "extra": {"backbone_name": "convnext_tiny", "num_classes": 89},
                    },
                    bad_shape_ckpt,
                )
                with self.assertRaises(ValueError):
                    load_compatible_recognition_backbone(n3, bad_shape_ckpt)

    def test_inverse_transform_and_real_unit_metrics(self) -> None:
        scaler = NutritionTargetScaler(
            target_columns=("calories", "total_mass", "protein", "carbohydrate", "fat"),
            mean=[200.0, 150.0, 15.0, 20.0, 10.0],
            std=[100.0, 50.0, 10.0, 10.0, 5.0],
        )
        y_true_raw = np.array(
            [
                [100.0, 100.0, 5.0, 0.0, 5.0],
                [300.0, 200.0, 25.0, 40.0, 15.0],
            ],
            dtype=np.float32,
        )
        y_pred_raw = np.array(
            [
                [110.0, 110.0, 5.0, 2.0, 5.0],
                [290.0, 190.0, 25.0, 38.0, 15.0],
            ],
            dtype=np.float32,
        )
        yt_scaled = scaler.transform_tensor(torch.from_numpy(y_true_raw)).numpy()
        yp_scaled = scaler.transform_tensor(torch.from_numpy(y_pred_raw)).numpy()
        recovered = scaler.inverse_transform_tensor(torch.from_numpy(yt_scaled)).numpy()
        self.assertTrue(np.allclose(recovered, y_true_raw, atol=1e-4))

        m = compute_nutrition_metrics(
            y_true_raw, y_pred_raw, y_true_scaled=yt_scaled, y_pred_scaled=yp_scaled
        )
        self.assertAlmostEqual(m["per_target"]["calories"]["mae"], 10.0, places=5)
        self.assertAlmostEqual(m["per_target"]["calories"]["relative_mae"], 10.0 / 200.0, places=5)
        self.assertAlmostEqual(m["per_target"]["carbohydrate"]["mae"], 2.0, places=5)
        self.assertAlmostEqual(m["per_target"]["carbohydrate"]["relative_mae"], 2.0 / 20.0, places=5)
        self.assertAlmostEqual(m["per_target"]["protein"]["r2"], 1.0, places=6)
        self.assertIn("scaled_mean_mae", m)

    def test_smoke_train_resume_n1_n2_n3_anti_leakage_and_four_way_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rgb_root = tmp / "rgb"

            nutr_datasets, _, scaler = create_nutrition_dataloaders(
                self.dl_cfg, self.prepared_dir, image_root=rgb_root
            )
            mt_datasets, _, _ = create_multitask_nutrition_dataloaders(
                self.dl_cfg, self.prepared_dir, image_root=rgb_root
            )

            nutr_mini = {}
            mt_mini = {}
            for sp in ("train", "val", "test"):
                # Pick first 4 samples; in train also include 1 missing-recognition sample to exercise masking
                indices = [0, 1, 2, 3]
                if sp == "train":
                    miss_idx = next(
                        i for i, ok in enumerate(mt_datasets["train"]._has_recognition_annotation) if not ok
                    )
                    indices = [0, 1, 2, miss_idx]
                for idx in indices:
                    _write_dummy_rgb(rgb_root, nutr_datasets[sp].df.iloc[idx]["dish_id"])
                nutr_mini[sp] = DataLoader(Subset(nutr_datasets[sp], indices), batch_size=2, shuffle=False)
                mt_mini[sp] = DataLoader(Subset(mt_datasets[sp], indices), batch_size=2, shuffle=False)

            with _stub_timm_module() as calls:
                # Save a compatible ConvNeXt-Tiny recognition checkpoint for N3 init
                recog_model = ConvNeXtTinyRecognition(num_classes=89, pretrained=False)
                recog_ckpt = tmp / "recog_cnx_best.pt"
                class_names = mt_datasets["train"].class_names
                torch.save(
                    {
                        "epoch": 3,
                        "best_metric": 0.5,
                        "model_state_dict": recog_model.state_dict(),
                        "extra": {
                            "backbone_name": "convnext_tiny",
                            "num_classes": 89,
                            "class_mapping": {n: i for i, n in enumerate(class_names)},
                            "image_size": 224,
                        },
                    },
                    recog_ckpt,
                )

                # N1 train + resume
                c1 = copy.deepcopy(self.cfg_n1)
                c1["training"]["epochs"] = 1
                c1["training"]["amp"] = False
                res_n1 = train_nutrition_experiment(
                    c1,
                    nutr_mini["train"],
                    nutr_mini["val"],
                    scaler,
                    nutr_mini["test"],
                    checkpoint_dir=tmp / "ckpt_n1",
                    report_dir=tmp / "rep_n1",
                    grad_accum_steps=1,
                )
                self.assertEqual(len(res_n1["history"]), 1)

                c1["training"]["epochs"] = 2
                calls.clear()
                res_n1_resumed = train_nutrition_experiment(
                    c1,
                    nutr_mini["train"],
                    nutr_mini["val"],
                    scaler,
                    nutr_mini["test"],
                    checkpoint_dir=tmp / "ckpt_n1",
                    report_dir=tmp / "rep_n1",
                    resume_path=tmp / "ckpt_n1" / "latest.pt",
                    grad_accum_steps=1,
                )
                self.assertFalse(calls[0]["pretrained"])
                self.assertEqual([r["epoch"] for r in res_n1_resumed["history"]], [1, 2])

                # N2 train
                c2 = copy.deepcopy(self.cfg_n2)
                c2["training"]["epochs"] = 1
                c2["training"]["amp"] = False
                train_nutrition_experiment(
                    c2,
                    nutr_mini["train"],
                    nutr_mini["val"],
                    scaler,
                    nutr_mini["test"],
                    checkpoint_dir=tmp / "ckpt_n2",
                    report_dir=tmp / "rep_n2",
                    grad_accum_steps=1,
                )

                # N3 train (with recognition checkpoint init & masked missing label in train)
                c3 = copy.deepcopy(self.cfg_n3)
                c3["training"]["epochs"] = 1
                c3["training"]["amp"] = False
                res_n3 = train_nutrition_experiment(
                    c3,
                    mt_mini["train"],
                    mt_mini["val"],
                    scaler,
                    mt_mini["test"],
                    checkpoint_dir=tmp / "ckpt_n3",
                    report_dir=tmp / "rep_n3",
                    recognition_checkpoint_path=recog_ckpt,
                    class_names=class_names,
                    grad_accum_steps=1,
                )
                self.assertEqual(res_n3["history"][0]["train_recognition_valid_samples"], 3)
                self.assertTrue((tmp / "rep_n3" / "checkpoint_init_report.json").is_file())

                # Anti-leakage guard: val dataset with expose_recognition_labels=True must raise ValueError
                leaking_val_ds = Nutrition5kMultitaskDataset(
                    self.prepared_dir / "nutrition_cafe1_index.csv",
                    self.prepared_dir / "recognition_cafe1_index.csv",
                    self.prepared_dir / "recognition_taxonomy.json",
                    split="val",
                    scaler=scaler,
                    transform=mt_datasets["val"].transform,
                    image_root=rgb_root,
                    expose_recognition_labels=True,
                )
                leaking_val_loader = DataLoader(Subset(leaking_val_ds, [0, 1]), batch_size=2)
                with self.assertRaises(ValueError):
                    train_nutrition_experiment(
                        c3,
                        mt_mini["train"],
                        leaking_val_loader,
                        scaler,
                        checkpoint_dir=tmp / "ckpt_leak",
                        report_dir=tmp / "rep_leak",
                        recognition_checkpoint_path=recog_ckpt,
                        class_names=class_names,
                        grad_accum_steps=1,
                    )

                # N0 synthetic checkpoint (matching actual checkpoints/nutrition_effb0/best.pt format)
                n0_model = EfficientNetB0Nutrition(pretrained=False)
                n0_ckpt = tmp / "ckpt_n0_best.pt"
                torch.save(
                    {
                        "epoch": 12,
                        "best_metric": 23.65,
                        "model_state_dict": n0_model.state_dict(),
                        "config": self.cfg_n0,
                        "extra": {
                            "target_scaler": {
                                "mean": list(scaler.mean),
                                "std": list(scaler.std),
                            }
                        },
                    },
                    n0_ckpt,
                )

                comp = run_nutrition_model_comparison(
                    model_specs=[
                        {
                            "label": "N0_EfficientNet-B0",
                            "config": self.cfg_n0,
                            "checkpoint": n0_ckpt,
                            "test_loader": nutr_mini["test"],
                        },
                        {
                            "label": "N1_ConvNeXt-Tiny",
                            "config": self.cfg_n1,
                            "checkpoint": tmp / "ckpt_n1" / "best.pt",
                            "test_loader": nutr_mini["test"],
                            "report_dir": tmp / "rep_n1",
                        },
                        {
                            "label": "N2_EfficientNetV2-S",
                            "config": self.cfg_n2,
                            "checkpoint": tmp / "ckpt_n2" / "best.pt",
                            "test_loader": nutr_mini["test"],
                            "report_dir": tmp / "rep_n2",
                        },
                        {
                            "label": "N3_ConvNeXt-Tiny_Multitask",
                            "config": self.cfg_n3,
                            "checkpoint": tmp / "ckpt_n3" / "best.pt",
                            "test_loader": mt_mini["test"],
                            "report_dir": tmp / "rep_n3",
                        },
                    ],
                    scaler=scaler,
                    output_dir=tmp / "comparison",
                    device="cpu",
                )
                self.assertEqual(len(comp["summary_df"]), 4)
                self.assertEqual(len(comp["per_target_df"]), 20)
                for key in (
                    "summary_csv",
                    "per_target_csv",
                    "comparison_report_md",
                    "comparison_chart_png",
                    "comparison_summary_json",
                ):
                    self.assertTrue(Path(comp["artifacts"][key]).is_file())

    def test_notebook_11_json_and_python_ast_valid(self) -> None:
        nb_path = REPO_ROOT / "notebooks" / "11_nutrition_model_comparison.ipynb"
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 5)
        for c in code_cells:
            ast.parse("".join(c["source"]))

    def test_amp_precision_selection_t4_bf16_gpu_and_cpu(self) -> None:
        # 1. CPU -> FP32 (amp disabled)
        with mock.patch("torch.cuda.is_available", return_value=False):
            cpu_env = detect_runtime_environment(request_amp=True)
            self.assertEqual(cpu_env.device, "cpu")
            self.assertFalse(cpu_env.amp_enabled)
            self.assertIsNone(cpu_env.amp_dtype)
            self.assertIsNone(cpu_env.torch_dtype())
            self.assertFalse(cpu_env.use_grad_scaler)

        # 2. Tesla T4 (SM 7.5) -> MUST select FP16 + GradScaler even if is_bf16_supported() is True
        t4_props = types.SimpleNamespace(total_memory=int(14.56 * (1024 ** 3)))
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.get_device_name", return_value="Tesla T4"),
            mock.patch("torch.cuda.get_device_properties", return_value=t4_props),
            mock.patch("torch.cuda.get_device_capability", return_value=(7, 5)),
            mock.patch("torch.cuda.is_bf16_supported", return_value=True),
        ):
            t4_env = detect_runtime_environment(request_amp=True)
            self.assertEqual(t4_env.device, "cuda")
            self.assertEqual(t4_env.gpu_name, "Tesla T4")
            self.assertTrue(t4_env.amp_enabled)
            self.assertEqual(t4_env.amp_dtype, "float16")
            self.assertEqual(t4_env.torch_dtype(), torch.float16)
            self.assertTrue(t4_env.use_grad_scaler)

            t4_fp32_env = detect_runtime_environment(request_amp=False)
            self.assertFalse(t4_fp32_env.amp_enabled)
            self.assertIsNone(t4_fp32_env.amp_dtype)
            self.assertFalse(t4_fp32_env.use_grad_scaler)

        # 3. Pre-Ampere SM 7.0 (e.g., V100) -> FP16 + GradScaler
        v100_props = types.SimpleNamespace(total_memory=16 * (1024 ** 3))
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.get_device_name", return_value="Tesla V100-SXM2-16GB"),
            mock.patch("torch.cuda.get_device_properties", return_value=v100_props),
            mock.patch("torch.cuda.get_device_capability", return_value=(7, 0)),
            mock.patch("torch.cuda.is_bf16_supported", return_value=True),
        ):
            v100_env = detect_runtime_environment(request_amp=True)
            self.assertEqual(v100_env.amp_dtype, "float16")
            self.assertTrue(v100_env.use_grad_scaler)

        # 4. Native BF16 GPU (A100 SM 8.0 / L4 SM 8.9) with including_emulation=False -> BF16, no GradScaler
        a100_props = types.SimpleNamespace(total_memory=40 * (1024 ** 3))

        def _bf16_no_emul(*, including_emulation: bool = True) -> bool:
            return not including_emulation or True

        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.get_device_name", return_value="NVIDIA A100-SXM4-40GB"),
            mock.patch("torch.cuda.get_device_properties", return_value=a100_props),
            mock.patch("torch.cuda.get_device_capability", return_value=(8, 0)),
            mock.patch("torch.cuda.is_bf16_supported", side_effect=_bf16_no_emul),
        ):
            a100_env = detect_runtime_environment(request_amp=True)
            self.assertTrue(a100_env.amp_enabled)
            self.assertEqual(a100_env.amp_dtype, "bfloat16")
            self.assertEqual(a100_env.torch_dtype(), torch.bfloat16)
            self.assertFalse(a100_env.use_grad_scaler)

        # 5. Ampere GPU where including_emulation=False returns False -> safely falls back to FP16
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.get_device_name", return_value="NVIDIA L4"),
            mock.patch("torch.cuda.get_device_properties", return_value=a100_props),
            mock.patch("torch.cuda.get_device_capability", return_value=(8, 9)),
            mock.patch(
                "torch.cuda.is_bf16_supported",
                side_effect=lambda including_emulation=True: bool(including_emulation),
            ),
        ):
            l4_emul_env = detect_runtime_environment(request_amp=True)
            self.assertEqual(l4_emul_env.amp_dtype, "float16")
            self.assertTrue(l4_emul_env.use_grad_scaler)

    def test_training_and_validation_use_fp16_amp_and_grad_scaler_on_mocked_t4(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rgb_root = tmp / "rgb"
            nutr_datasets, _, scaler = create_nutrition_dataloaders(
                self.dl_cfg, self.prepared_dir, image_root=rgb_root
            )
            mini_loaders = {}
            for sp in ("train", "val"):
                for idx in range(4):
                    _write_dummy_rgb(rgb_root, nutr_datasets[sp].df.iloc[idx]["dish_id"])
                mini_loaders[sp] = DataLoader(
                    Subset(nutr_datasets[sp], [0, 1, 2, 3]), batch_size=2, shuffle=False
                )

            cfg = copy.deepcopy(self.cfg_n1)
            cfg["training"]["epochs"] = 1
            cfg["training"]["amp"] = True

            # Simulate Tesla T4 RuntimeEnvironment (with device="cpu" tensors so it runs without GPU)
            # while spying on autocast & GradScaler calls via src.nutrition.trainer_experiments.
            mock_t4_env = RuntimeEnvironment(
                device="cpu",
                gpu_name="Tesla T4",
                vram_gb=14.56,
                amp_enabled=True,
                amp_dtype="float16",
                use_grad_scaler=True,
            )

            autocast_calls: list[tuple[str, object]] = []
            scaler_events: list[str] = []

            class _SpyGradScaler:
                def __init__(self, device_type: str) -> None:
                    scaler_events.append(f"init:{device_type}")

                def scale(self, loss: torch.Tensor) -> torch.Tensor:
                    scaler_events.append("scale")
                    return loss

                def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
                    scaler_events.append("unscale_")

                def step(self, optimizer: torch.optim.Optimizer) -> None:
                    scaler_events.append("step")
                    optimizer.step()

                def update(self) -> None:
                    scaler_events.append("update")

                def state_dict(self) -> dict[str, object]:
                    return {"scale": 65536.0}

            def _spy_autocast_ctx(device: str, amp_dtype: object):
                autocast_calls.append((device, amp_dtype))
                return contextlib.nullcontext()

            with (
                _stub_timm_module(),
                mock.patch(
                    "src.nutrition.trainer_experiments.detect_runtime_environment",
                    return_value=mock_t4_env,
                ),
                mock.patch("torch.amp.GradScaler", side_effect=_SpyGradScaler),
                mock.patch(
                    "src.nutrition.trainer_experiments._build_amp_autocast_context",
                    side_effect=_spy_autocast_ctx,
                ),
            ):
                res = train_nutrition_experiment(
                    cfg,
                    mini_loaders["train"],
                    mini_loaders["val"],
                    scaler,
                    checkpoint_dir=tmp / "ckpt_t4",
                    report_dir=tmp / "rep_t4",
                    grad_accum_steps=1,
                )

            self.assertTrue(len(autocast_calls) >= 4)  # 2 train steps + val steps
            self.assertTrue(all(dt == torch.float16 for _, dt in autocast_calls))
            self.assertIn("init:cuda", scaler_events)
            self.assertIn("scale", scaler_events)
            self.assertIn("unscale_", scaler_events)
            self.assertIn("step", scaler_events)
            self.assertIn("update", scaler_events)
            runtime_env_saved = json.loads(
                Path(res["artifacts"]["runtime_env"]).read_text(encoding="utf-8")
            )
            self.assertEqual(runtime_env_saved["amp_dtype"], "float16")
            self.assertTrue(runtime_env_saved["use_grad_scaler"])

    def test_run_nutrition_gpu_smoke_test_mocked_t4_does_not_touch_real_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rgb_root = tmp / "rgb"
            nutr_datasets, _, scaler = create_nutrition_dataloaders(
                self.dl_cfg, self.prepared_dir, image_root=rgb_root
            )
            mini_loaders = {}
            for sp in ("train", "val"):
                for idx in range(2):
                    _write_dummy_rgb(rgb_root, nutr_datasets[sp].df.iloc[idx]["dish_id"])
                mini_loaders[sp] = DataLoader(
                    Subset(nutr_datasets[sp], [0, 1]), batch_size=2, shuffle=False
                )

            cfg = copy.deepcopy(self.cfg_n1)
            cfg["model"]["pretrained"] = False
            cfg["paths"]["checkpoint_dir"] = str(tmp / "should_not_be_created_ckpt")
            cfg["paths"]["report_dir"] = str(tmp / "should_not_be_created_rep")

            mock_t4_env = RuntimeEnvironment(
                device="cpu",
                gpu_name="Tesla T4",
                vram_gb=14.56,
                amp_enabled=True,
                amp_dtype="float16",
                use_grad_scaler=True,
            )

            autocast_dtypes: list[object] = []
            scaler_events: list[str] = []

            class _SpyGradScaler:
                def __init__(self, device_type: str) -> None:
                    scaler_events.append(f"init:{device_type}")

                def scale(self, loss: torch.Tensor) -> torch.Tensor:
                    scaler_events.append("scale")
                    return loss

                def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
                    scaler_events.append("unscale_")

                def step(self, optimizer: torch.optim.Optimizer) -> None:
                    scaler_events.append("step")
                    optimizer.step()

                def update(self) -> None:
                    scaler_events.append("update")

                def state_dict(self) -> dict[str, object]:
                    return {"scale": 65536.0}

            def _spy_autocast(device: str, amp_dtype: object):
                autocast_dtypes.append(amp_dtype)
                return contextlib.nullcontext()

            with (
                _stub_timm_module(),
                mock.patch(
                    "src.nutrition.trainer_experiments.detect_runtime_environment",
                    return_value=mock_t4_env,
                ),
                mock.patch("torch.amp.GradScaler", side_effect=_SpyGradScaler),
                mock.patch(
                    "src.nutrition.trainer_experiments._build_amp_autocast_context",
                    side_effect=_spy_autocast,
                ),
            ):
                res = run_nutrition_gpu_smoke_test(
                    cfg, mini_loaders["train"], mini_loaders["val"], scaler
                )

            self.assertEqual(res["amp_dtype"], "float16")
            self.assertTrue(res["use_grad_scaler"])
            self.assertTrue(res["checkpoint_roundtrip_ok"])
            self.assertEqual(res["val_output_shape"], (2, 5))
            self.assertEqual(autocast_dtypes, [torch.float16, torch.float16])
            self.assertEqual(scaler_events, ["init:cuda", "scale", "unscale_", "step", "update"])
            self.assertFalse(Path(cfg["paths"]["checkpoint_dir"]).exists())
            self.assertFalse(Path(cfg["paths"]["report_dir"]).exists())

    def test_recognition_trainers_compatible_with_updated_runtime_env_on_t4_and_a100(self) -> None:
        from src.data.dataloaders import create_recognition_dataloaders

        recog_effb0_cfg = yaml.safe_load(
            (REPO_ROOT / "configs" / "recognition_effb0.yaml").read_text(encoding="utf-8")
        )
        recog_cnx_cfg = yaml.safe_load(
            (REPO_ROOT / "configs" / "recognition_convnext_tiny.yaml").read_text(encoding="utf-8")
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rgb_root = tmp / "rgb"
            recog_ds, _ = create_recognition_dataloaders(
                self.dl_cfg, self.prepared_dir, image_root=rgb_root
            )
            mini = {}
            for sp in ("train", "val"):
                for idx in range(2):
                    _write_dummy_rgb(rgb_root, recog_ds[sp].df.iloc[idx]["dish_id"])
                mini[sp] = DataLoader(Subset(recog_ds[sp], [0, 1]), batch_size=2, shuffle=False)

            mock_t4_env = RuntimeEnvironment(
                device="cpu",
                gpu_name="Tesla T4",
                vram_gb=14.56,
                amp_enabled=True,
                amp_dtype="float16",
                use_grad_scaler=True,
            )

            class _SpyGradScaler:
                def __init__(self, device_type: str) -> None:
                    self.device_type = device_type

                def scale(self, loss: torch.Tensor) -> torch.Tensor:
                    return loss

                def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
                    pass

                def step(self, optimizer: torch.optim.Optimizer) -> None:
                    optimizer.step()

                def update(self) -> None:
                    pass

                def state_dict(self) -> dict[str, object]:
                    return {"scale": 65536.0}

            b0_cfg = copy.deepcopy(recog_effb0_cfg)
            b0_cfg["model"]["pretrained"] = False
            b0_cfg["training"]["epochs"] = 1

            cnx_cfg = copy.deepcopy(recog_cnx_cfg)
            cnx_cfg["model"]["pretrained"] = False
            cnx_cfg["training"]["epochs"] = 1

            with (
                _stub_timm_module(),
                mock.patch("src.recognition.trainer.detect_runtime_environment", return_value=mock_t4_env),
                mock.patch("src.recognition.trainer_convnext.detect_runtime_environment", return_value=mock_t4_env),
                mock.patch("torch.amp.GradScaler", side_effect=_SpyGradScaler),
                mock.patch("torch.amp.autocast", side_effect=lambda *a, **kw: contextlib.nullcontext()),
            ):
                r_b0 = train_recognition_baseline(
                    b0_cfg,
                    mini["train"],
                    mini["val"],
                    checkpoint_dir=tmp / "rec_b0_ckpt",
                    report_dir=tmp / "rec_b0_rep",
                    class_names=recog_ds["val"].class_names,
                )
                r_cnx = train_recognition_convnext_tiny(
                    cnx_cfg,
                    mini["train"],
                    mini["val"],
                    checkpoint_dir=tmp / "rec_cnx_ckpt",
                    report_dir=tmp / "rec_cnx_rep",
                    class_names=recog_ds["val"].class_names,
                    grad_accum_steps=1,
                )
            self.assertEqual(len(r_b0["history"]), 1)
            self.assertEqual(len(r_cnx["history"]), 1)


if __name__ == "__main__":
    unittest.main()

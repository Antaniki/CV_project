"""Unit tests for recognition inference, preprocessing, threshold reconstruction, and export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")

from src.inference.recognition import (
    build_recognition_eval_transform,
    export_results_csv,
    load_recognition_model_from_checkpoint,
    load_taxonomy,
    predict_single_image,
    prepare_external_samples,
    resolve_validation_thresholds,
    select_test_samples,
    visualize_predictions,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class _DummyLogitsModel(nn.Module):
    def __init__(self, fixed_logits: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("fixed_logits", fixed_logits)
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        assert not torch.is_grad_enabled(), "Inference must run inside torch.inference_mode()"
        assert not self.training, "Model must be in eval() mode"
        return self.fixed_logits.unsqueeze(0).expand(x.shape[0], -1)


class _DictBatchLoader:
    def __init__(self, images: torch.Tensor, labels: torch.Tensor, dish_ids: list[str]) -> None:
        self.images = images
        self.labels = labels
        self.dish_ids = dish_ids

    def __iter__(self):
        yield {
            "image": self.images,
            "labels": self.labels,
            "dish_id": self.dish_ids,
        }


class RecognitionInferenceTests(unittest.TestCase):
    def test_load_taxonomy_89_classes(self) -> None:
        taxonomy_path = REPO_ROOT / "data" / "prepared" / "recognition_taxonomy.json"
        class_names, class_to_idx = load_taxonomy(taxonomy_path)
        self.assertEqual(len(class_names), 89)
        self.assertEqual(len(class_to_idx), 89)
        self.assertEqual(class_to_idx[class_names[0]], 0)
        self.assertEqual(class_to_idx[class_names[-1]], 88)

    def test_eval_transform_resolution_matches_training(self) -> None:
        dl_cfg = yaml.safe_load((REPO_ROOT / "configs" / "dataloader.yaml").read_text(encoding="utf-8"))
        b2_cfg = yaml.safe_load((REPO_ROOT / "configs" / "recognition_effb2.yaml").read_text(encoding="utf-8"))
        b0_cfg = yaml.safe_load((REPO_ROOT / "configs" / "recognition_effb0.yaml").read_text(encoding="utf-8"))

        tf_b2, size_b2 = build_recognition_eval_transform("efficientnet_b2", dl_cfg, b2_cfg)
        tf_b0, size_b0 = build_recognition_eval_transform("efficientnet_b0", dl_cfg, b0_cfg)
        self.assertEqual(size_b2, 260)
        self.assertEqual(size_b0, 224)

        img = Image.new("RGB", (320, 240), color=(120, 180, 90))
        self.assertEqual(tuple(tf_b2(img).shape), (3, 260, 260))
        self.assertEqual(tuple(tf_b0(img).shape), (3, 224, 224))

    def test_strict_checkpoint_errors_and_no_silent_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                load_recognition_model_from_checkpoint(
                    tmp_dir / "missing.pt",
                    model_name="efficientnet_b2",
                    num_classes=89,
                )

            mismatch_ckpt = tmp_dir / "wrong_backbone.pt"
            torch.save(
                {
                    "model_state_dict": {"head.1.weight": torch.zeros(89, 1280)},
                    "config": {"model": {"backbone": "efficientnet_b0", "num_classes": 89}},
                },
                mismatch_ckpt,
            )
            with self.assertRaises(ValueError):
                load_recognition_model_from_checkpoint(
                    mismatch_ckpt,
                    model_name="efficientnet_b2",
                    num_classes=89,
                )

        real_b2_ckpt = REPO_ROOT / "checkpoints" / "recognition_effb2" / "best.pt"
        if real_b2_ckpt.is_file():
            try:
                import timm  # noqa: F401
                has_timm = True
            except ImportError:
                has_timm = False

            if not has_timm:
                with self.assertRaises(ImportError):
                    load_recognition_model_from_checkpoint(
                        real_b2_ckpt,
                        model_name="efficientnet_b2",
                        num_classes=89,
                        device="cpu",
                    )

    def test_select_test_samples_and_external_validation(self) -> None:
        index_csv = REPO_ROOT / "data" / "prepared" / "recognition_cafe1_index.csv"
        rgb_dir = REPO_ROOT / "dataset" / "nutrition5k" / "rgb"
        if rgb_dir.is_dir():
            samples = select_test_samples(
                index_csv,
                dish_ids=["dish_1556575327"],
                image_root=rgb_dir,
            )
            self.assertEqual(len(samples), 1)
            self.assertEqual(samples[0]["image_name"], "dish_1556575327")
            self.assertEqual(samples[0]["source"], "test_set")
            self.assertIsInstance(samples[0]["ground_truth"], list)

            with self.assertRaises(ValueError):
                select_test_samples(
                    index_csv,
                    dish_ids=["dish_1556572657"],  # train split dish
                    image_root=rgb_dir,
                )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            jpg_path = tmp_dir / "sample.jpg"
            png_path = tmp_dir / "sample.png"
            txt_path = tmp_dir / "notes.txt"
            Image.new("RGB", (64, 64), color=(200, 100, 50)).save(jpg_path)
            Image.new("RGB", (64, 64), color=(50, 100, 200)).save(png_path)
            txt_path.write_text("not an image", encoding="utf-8")

            ext_samples = prepare_external_samples([jpg_path, png_path])
            self.assertEqual(len(ext_samples), 2)
            self.assertIsNone(ext_samples[0]["ground_truth"])

            with self.assertRaises(ValueError):
                prepare_external_samples([txt_path])

    def test_predict_visualize_export_and_val_thresholds(self) -> None:
        class_names = [f"ing_{i}" for i in range(12)]
        logits = torch.tensor(
            [2.0, 1.0, -0.5, 0.4, -2.0, -3.0, 0.1, 0.2, 0.3, -1.0, -1.5, -2.5],
            dtype=torch.float32,
        )
        model = _DummyLogitsModel(logits)
        dl_cfg = yaml.safe_load((REPO_ROOT / "configs" / "dataloader.yaml").read_text(encoding="utf-8"))
        b2_cfg = yaml.safe_load((REPO_ROOT / "configs" / "recognition_effb2.yaml").read_text(encoding="utf-8"))
        transform, _ = build_recognition_eval_transform("efficientnet_b2", dl_cfg, b2_cfg)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            img_path = tmp_dir / "plate.png"
            Image.new("RGB", (260, 260), color=(150, 120, 90)).save(img_path)

            thresholds = [0.5] * 12
            res = predict_single_image(
                model=model,
                image_path=img_path,
                transform=transform,
                class_names=class_names,
                thresholds=thresholds,
                device="cpu",
                top_k=10,
                image_name="plate_01",
                source="test_set",
                ground_truth=["ing_0", "ing_2"],
            )
            self.assertEqual(len(res["top_k"]), 10)
            self.assertEqual([p["label"] for p in res["predicted"]], ["ing_0", "ing_1", "ing_3", "ing_8", "ing_7", "ing_6"])
            self.assertEqual(res["tp"], ["ing_0"])
            self.assertEqual(res["fp"], ["ing_1", "ing_3", "ing_6", "ing_7", "ing_8"])
            self.assertEqual(res["fn"], ["ing_2"])

            fig_path = tmp_dir / "viz.png"
            saved_fig = visualize_predictions(
                [res],
                model_label="EfficientNet-B2",
                threshold_strategy="per_class_min_sup_5",
                output_path=fig_path,
                show=False,
            )
            self.assertIsNotNone(saved_fig)
            self.assertTrue(fig_path.is_file())

            csv_path = tmp_dir / "results.csv"
            export_results_csv(
                [res],
                csv_path,
                model_label="EfficientNet-B2",
                threshold_strategy="per_class_min_sup_5",
            )
            df = pd.read_csv(csv_path)
            self.assertEqual(len(df), 1)
            self.assertEqual(df.loc[0, "image_name"], "plate_01")
            self.assertIn("ing_0", df.loc[0, "true_positives"])

            # Validation threshold reconstruction + caching
            val_images = torch.zeros(6, 3, 260, 260)
            val_labels = torch.zeros(6, 12)
            val_labels[:, 0] = 1.0
            val_labels[:5, 1] = 1.0
            val_loader = _DictBatchLoader(val_images, val_labels, [f"d{i}" for i in range(6)])
            cache_path = tmp_dir / "val_thresh.json"
            th_info = resolve_validation_thresholds(
                model=model,
                model_name="efficientnet_b2",
                model_label="EfficientNet-B2",
                val_loader=val_loader,  # type: ignore[arg-type]
                class_names=class_names,
                candidates=[0.2, 0.5, 0.7],
                min_supports=(5,),
                device="cpu",
                threshold_cache_path=cache_path,
            )
            self.assertEqual(len(th_info["thresholds"]), 12)
            self.assertTrue(cache_path.is_file())

            # Reloading from cache without val_loader succeeds
            th_cached = resolve_validation_thresholds(
                model=None,
                model_name="efficientnet_b2",
                model_label="EfficientNet-B2",
                val_loader=None,
                class_names=class_names,
                candidates=[0.2, 0.5, 0.7],
                threshold_cache_path=cache_path,
            )
            self.assertEqual(th_cached["thresholds"], th_info["thresholds"])


if __name__ == "__main__":
    unittest.main()

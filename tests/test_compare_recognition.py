"""Unit tests for controlled Recognition B0 vs B2 comparison and history resume."""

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

from src.data.dataloaders import create_recognition_dataloaders
from src.evaluation.compare_recognition import (
    evaluate_threshold_configs_on_val,
    run_recognition_comparison,
)
from src.recognition.model import EfficientNetB0Recognition, EfficientNetB2Recognition
from src.training.common import load_existing_history


def _write_dummy_rgb(root: Path, dish_id: str, size: int = 260) -> None:
    d = root / dish_id
    d.mkdir(parents=True, exist_ok=True)
    arr = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
    Image.fromarray(arr).save(d / "rgb.png")


class TestCompareRecognition(unittest.TestCase):
    def test_val_ablation_global_and_min_supports(self) -> None:
        rng = np.random.default_rng(7)
        y_true = (rng.uniform(0, 1, size=(60, 10)) > 0.75).astype(np.int32)
        y_prob = np.clip(y_true * 0.65 + rng.uniform(0.0, 0.35, size=(60, 10)), 0.0, 1.0)

        rows, best = evaluate_threshold_configs_on_val(
            y_true, y_prob, model_label="TestModel", min_supports=(5, 15, 20)
        )
        self.assertEqual(len(rows), 4)
        strategies = [r["strategy"] for r in rows]
        self.assertEqual(
            strategies,
            ["global", "per_class_min_sup_5", "per_class_min_sup_15", "per_class_min_sup_20"],
        )
        self.assertEqual(best["val_macro_f1"], max(r["val_macro_f1"] for r in rows))

    def test_load_existing_history_preserves_prior_epochs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rep = Path(tmpdir)
            prior = [{"epoch": 1, "train_loss": 0.5}, {"epoch": 2, "train_loss": 0.3}]
            (rep / "history.json").write_text(json.dumps(prior), encoding="utf-8")
            loaded = load_existing_history(rep, start_epoch=3)
            self.assertEqual([r["epoch"] for r in loaded], [1, 2])

    def test_run_recognition_comparison_end_to_end(self) -> None:
        prepared_dir = REPO_ROOT / "data" / "prepared"
        dl_cfg = yaml.safe_load(
            (REPO_ROOT / "configs" / "dataloader.yaml").read_text(encoding="utf-8")
        )
        dl_cfg["dataloader"]["num_workers"] = 0
        dl_cfg["dataloader"]["pin_memory"] = False
        dl_cfg["dataloader"]["batch_size"] = 2

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rgb_root = tmp / "rgb"
            out_dir = tmp / "comparison"

            ds_dict, _ = create_recognition_dataloaders(
                dl_cfg, prepared_dir, image_root=rgb_root, splits=("val", "test")
            )
            for sp in ("val", "test"):
                for idx in range(4):
                    _write_dummy_rgb(rgb_root, ds_dict[sp].df.iloc[idx]["dish_id"])

            val_loader = DataLoader(Subset(ds_dict["val"], [0, 1, 2, 3]), batch_size=2)
            test_loader = DataLoader(Subset(ds_dict["test"], [0, 1, 2, 3]), batch_size=2)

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

            summary = run_recognition_comparison(
                b0_checkpoint=b0_ckpt,
                b2_checkpoint=b2_ckpt,
                b0_val_loader=val_loader,
                b0_test_loader=test_loader,
                b2_val_loader=val_loader,
                b2_test_loader=test_loader,
                class_names=ds_dict["val"].class_names,
                output_dir=out_dir,
                device="cpu",
                min_supports=(5, 15, 20),
            )
            for key in (
                "val_threshold_ablation_csv",
                "test_model_comparison_csv",
                "per_class_f1_comparison_csv",
                "comparison_report_md",
            ):
                self.assertTrue(Path(summary["artifacts"][key]).is_file())

            ablation_df = pd.read_csv(summary["artifacts"]["val_threshold_ablation_csv"])
            self.assertEqual(len(ablation_df), 8)  # 4 strategies x 2 models


if __name__ == "__main__":
    unittest.main()

"""Unit tests for environment/path resolution and offline checkpoint loading."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import yaml

from src.nutrition.model import EfficientNetB0Nutrition
from src.recognition.model import EfficientNetB0Recognition, EfficientNetB2Recognition
from src.training.common import (
    load_model_from_checkpoint,
    resolve_pretrained_flag,
    save_checkpoint,
)
from src.utils.paths import (
    ENV_COLAB,
    ENV_KAGGLE,
    ENV_LOCAL,
    apply_runtime_paths,
    detect_environment,
    resolve_project_paths,
)


class TestEnvironmentAndPaths(unittest.TestCase):
    def test_detect_environment_overrides_and_markers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            k_dir = tmp_path / "kaggle_input"
            c_dir = tmp_path / "colab_drive"

            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("CV_ENV", None)
                os.environ.pop("KAGGLE_KERNEL_RUN_TYPE", None)
                self.assertEqual(
                    detect_environment(kaggle_input_dir=k_dir, colab_drive_dir=c_dir),
                    ENV_LOCAL,
                )

                c_dir.mkdir()
                self.assertEqual(
                    detect_environment(kaggle_input_dir=k_dir, colab_drive_dir=c_dir),
                    ENV_COLAB,
                )

                k_dir.mkdir()
                self.assertEqual(
                    detect_environment(kaggle_input_dir=k_dir, colab_drive_dir=c_dir),
                    ENV_KAGGLE,
                )

                os.environ["CV_ENV"] = "local"
                self.assertEqual(
                    detect_environment(kaggle_input_dir=k_dir, colab_drive_dir=c_dir),
                    ENV_LOCAL,
                )

                os.environ["CV_ENV"] = "invalid_env"
                with self.assertRaises(ValueError):
                    detect_environment(kaggle_input_dir=k_dir, colab_drive_dir=c_dir)

    def test_kaggle_paths_separate_inputs_and_outputs_and_allow_env_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            custom_in = tmp_path / "kaggle_in"
            custom_out = tmp_path / "kaggle_out"
            (custom_in / "dataset" / "nutrition5k" / "rgb").mkdir(parents=True)
            (custom_in / "data" / "prepared").mkdir(parents=True)
            (custom_in / "checkpoints").mkdir(parents=True)

            env_patch = {
                "CV_ENV": "kaggle",
                "CV_INPUT_ROOT": str(custom_in),
                "CV_OUTPUT_ROOT": str(custom_out),
            }
            with mock.patch.dict(os.environ, env_patch, clear=False):
                resolved = resolve_project_paths(repo_dir=tmp_path)
                self.assertEqual(resolved.env, ENV_KAGGLE)
                self.assertEqual(resolved.input_root, custom_in)
                self.assertEqual(resolved.output_root, custom_out)
                self.assertEqual(resolved.rgb_dir, custom_in / "dataset" / "nutrition5k" / "rgb")
                self.assertEqual(resolved.prepared_dir, custom_in / "data" / "prepared")
                self.assertEqual(resolved.input_checkpoints_dir, custom_in / "checkpoints")
                self.assertEqual(resolved.output_checkpoints_dir, custom_out / "checkpoints")
                self.assertEqual(resolved.output_reports_dir, custom_out / "reports")
                self.assertIsNone(resolved.drive_mount_point)

                base_cfg = yaml.safe_load(
                    Path("configs/recognition_effb0.yaml").read_text(encoding="utf-8")
                )
                updated = apply_runtime_paths(base_cfg, repo_dir=tmp_path, force_env="kaggle")
                self.assertEqual(
                    Path(updated["paths"]["checkpoint_dir"]),
                    custom_out / "checkpoints" / "recognition_effb0",
                )
                self.assertEqual(
                    Path(updated["paths"]["input_checkpoint_dir"]),
                    custom_in / "checkpoints" / "recognition_effb0",
                )

    def test_colab_paths_remain_backward_compatible(self) -> None:
        with mock.patch.dict(os.environ, {"CV_ENV": "colab"}, clear=False):
            resolved = resolve_project_paths(repo_dir=Path("."))
            self.assertEqual(resolved.env, ENV_COLAB)
            self.assertEqual(resolved.drive_mount_point, Path("/content/drive"))
            self.assertEqual(resolved.input_root, Path("/content/drive/MyDrive/CV_project"))
            self.assertEqual(resolved.cache_dir, Path("/content/cache/nutrition5k"))


class TestOfflineCheckpointInitialization(unittest.TestCase):
    def test_resolve_pretrained_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            existing_ckpt = Path(tmp) / "latest.pt"
            existing_ckpt.write_bytes(b"stub")
            missing_ckpt = Path(tmp) / "missing.pt"

            self.assertTrue(resolve_pretrained_flag({"pretrained": True}, None))
            self.assertFalse(resolve_pretrained_flag({"pretrained": False}, None))
            self.assertTrue(resolve_pretrained_flag({"pretrained": True}, missing_ckpt))
            self.assertFalse(resolve_pretrained_flag({"pretrained": True}, existing_ckpt))

    def test_load_model_from_checkpoint_uses_pretrained_false(self) -> None:
        cases = [
            (EfficientNetB0Recognition, {"num_classes": 5, "dropout": 0.2}, (1, 3, 64, 64), (1, 5)),
            (EfficientNetB2Recognition, {"num_classes": 5, "dropout": 0.3}, (1, 3, 64, 64), (1, 5)),
            (EfficientNetB0Nutrition, {"dropout": 0.2, "head_hidden_dim": 64}, (1, 3, 64, 64), (1, 5)),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for idx, (cls, kwargs, in_shape, out_shape) in enumerate(cases):
                model = cls(pretrained=False, **kwargs)
                opt = torch.optim.SGD(model.parameters(), lr=0.01)
                ckpt_path = Path(tmp) / f"model_{idx}.pt"
                save_checkpoint(
                    ckpt_path,
                    epoch=3,
                    model=model,
                    optimizer=opt,
                    scheduler=None,
                    best_metric=0.5,
                    config={"model": {"pretrained": True}},
                )
                loaded, ckpt = load_model_from_checkpoint(
                    ckpt_path,
                    model_cls=cls,
                    model_kwargs={**kwargs, "pretrained": True},
                    device="cpu",
                )
                self.assertEqual(ckpt["epoch"], 3)
                with torch.no_grad():
                    out = loaded(torch.randn(*in_shape))
                self.assertEqual(tuple(out.shape), out_shape)


if __name__ == "__main__":
    unittest.main()

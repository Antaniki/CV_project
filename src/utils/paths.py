"""Environment detection and unified path resolution for Kaggle, Colab, and Local."""

from __future__ import annotations

import os
import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

ENV_KAGGLE = "kaggle"
ENV_COLAB = "colab"
ENV_LOCAL = "local"
VALID_ENVS = {ENV_KAGGLE, ENV_COLAB, ENV_LOCAL}


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved input (read-only on Kaggle) and output (writable) paths."""

    env: str
    repo_dir: Path
    input_root: Path
    output_root: Path
    dataset_dir: Path
    rgb_dir: Path
    prepared_dir: Path
    cache_dir: Path
    cache_rgb_dir: Path
    input_checkpoints_dir: Path
    output_checkpoints_dir: Path
    output_reports_dir: Path
    drive_mount_point: Optional[Path] = None

    def experiment_paths(self, experiment_name: str) -> dict[str, Path]:
        """Return separated input vs writable output paths for an experiment."""
        return {
            "prepared_dir": self.prepared_dir,
            "rgb_dir": self.rgb_dir,
            "cache_rgb_dir": self.cache_rgb_dir,
            "input_checkpoint_dir": self.input_checkpoints_dir / experiment_name,
            "checkpoint_dir": self.output_checkpoints_dir / experiment_name,
            "report_dir": self.output_reports_dir / experiment_name,
        }


def detect_environment(
    force_env: Optional[str] = None,
    *,
    kaggle_input_dir: Path = Path("/kaggle/input"),
    colab_drive_dir: Path = Path("/content/drive"),
) -> str:
    """Detect active runtime environment: 'kaggle', 'colab', or 'local'."""
    candidate = (force_env or os.environ.get("CV_ENV", "")).strip().lower()
    if candidate:
        if candidate not in VALID_ENVS:
            raise ValueError(f"Unsupported CV_ENV={candidate!r}; expected one of {sorted(VALID_ENVS)}")
        return candidate

    if kaggle_input_dir.exists() or os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return ENV_KAGGLE

    if "google.colab" in sys.modules or colab_drive_dir.exists():
        return ENV_COLAB

    return ENV_LOCAL


def find_repo_root(start_dir: Optional[Path] = None) -> Path:
    """Locate CV_project repository root without hardcoding a single platform."""
    env_root = os.environ.get("CV_REPO_DIR")
    if env_root:
        return Path(env_root).resolve()

    candidates: list[Path] = []
    if start_dir is not None:
        candidates.append(Path(start_dir))
    cwd = Path.cwd()
    candidates.extend([cwd, cwd.parent, Path(__file__).resolve().parent.parent.parent])
    candidates.extend([Path("/kaggle/working/CV_project"), Path("/content/CV_project")])

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        candidates.extend(sorted(p for p in kaggle_input.iterdir() if p.is_dir()))

    for candidate in candidates:
        if (candidate / "src").is_dir() and (candidate / "configs").is_dir():
            return candidate.resolve()

    return Path(__file__).resolve().parent.parent.parent


def _discover_kaggle_input_root(repo_dir: Path, kaggle_input_dir: Path = Path("/kaggle/input")) -> Path:
    """Find the mounted Kaggle input directory containing dataset/ or data/prepared/."""
    override = os.environ.get("CV_INPUT_ROOT")
    if override:
        return Path(override)

    if kaggle_input_dir.is_dir():
        subdirs = sorted(p for p in kaggle_input_dir.iterdir() if p.is_dir())
        for sub in subdirs:
            if (sub / "dataset" / "nutrition5k").is_dir() or (sub / "data" / "prepared").is_dir():
                return sub
        if subdirs:
            return subdirs[0]

    return repo_dir


def _pick_first_existing(candidates: list[Path], default: Path) -> Path:
    for path in candidates:
        if path.exists():
            return path
    return default


def resolve_project_paths(
    *,
    repo_dir: Optional[Path] = None,
    force_env: Optional[str] = None,
    paths_config: Optional[dict[str, Any]] = None,
) -> ProjectPaths:
    """Resolve all project paths for Kaggle, Colab, or Local with env var overrides."""
    env = detect_environment(force_env=force_env)
    resolved_repo = (repo_dir or find_repo_root()).resolve()
    cfg_section = (paths_config or {}).get("environments", {}).get(env, {})

    if env == ENV_KAGGLE:
        input_root = _discover_kaggle_input_root(resolved_repo)
        output_root = Path(os.environ.get("CV_OUTPUT_ROOT", cfg_section.get("output_root", "/kaggle/working/outputs")))
        cache_dir = Path(os.environ.get("CV_CACHE_DIR", cfg_section.get("cache_dir", "/kaggle/working/cache/nutrition5k")))
        drive_mount: Optional[Path] = None
    elif env == ENV_COLAB:
        drive_mount = Path(cfg_section.get("drive_mount_point", "/content/drive"))
        colab_project = Path(cfg_section.get("project_dir", "/content/drive/MyDrive/CV_project"))
        input_root = Path(os.environ.get("CV_INPUT_ROOT", str(colab_project)))
        output_root = Path(os.environ.get("CV_OUTPUT_ROOT", str(colab_project)))
        cache_dir = Path(os.environ.get("CV_CACHE_DIR", cfg_section.get("cache_dir", "/content/cache/nutrition5k")))
    else:
        drive_mount = None
        input_root = Path(os.environ.get("CV_INPUT_ROOT", str(resolved_repo)))
        output_root = Path(os.environ.get("CV_OUTPUT_ROOT", str(resolved_repo)))
        cache_dir = Path(os.environ.get("CV_CACHE_DIR", str(resolved_repo / "data_local" / "cache" / "nutrition5k")))

    dataset_default = input_root / "dataset" / "nutrition5k"
    dataset_dir = Path(
        os.environ.get("CV_DATASET_DIR")
        or _pick_first_existing(
            [
                input_root / "dataset" / "nutrition5k",
                input_root / "nutrition5k",
                resolved_repo / "dataset" / "nutrition5k",
                resolved_repo / "data_local" / "nutrition5k",
            ],
            dataset_default,
        )
    )
    rgb_dir = Path(os.environ.get("CV_RGB_DIR", str(dataset_dir / "rgb")))

    prepared_default = resolved_repo / "data" / "prepared"
    prepared_dir = Path(
        os.environ.get("CV_PREPARED_DIR")
        or _pick_first_existing(
            [
                resolved_repo / "data" / "prepared",
                input_root / "data" / "prepared",
                dataset_dir / "prepared",
            ],
            prepared_default,
        )
    )

    input_checkpoints_dir = Path(
        os.environ.get("CV_INPUT_CHECKPOINTS_DIR")
        or _pick_first_existing(
            [input_root / "checkpoints", resolved_repo / "checkpoints"],
            output_root / "checkpoints",
        )
    )
    output_checkpoints_dir = Path(os.environ.get("CV_OUTPUT_CHECKPOINTS_DIR", str(output_root / "checkpoints")))
    output_reports_dir = Path(os.environ.get("CV_OUTPUT_REPORTS_DIR", str(output_root / "reports")))

    return ProjectPaths(
        env=env,
        repo_dir=resolved_repo,
        input_root=input_root,
        output_root=output_root,
        dataset_dir=dataset_dir,
        rgb_dir=rgb_dir,
        prepared_dir=prepared_dir,
        cache_dir=cache_dir,
        cache_rgb_dir=cache_dir / "rgb",
        input_checkpoints_dir=input_checkpoints_dir,
        output_checkpoints_dir=output_checkpoints_dir,
        output_reports_dir=output_reports_dir,
        drive_mount_point=drive_mount,
    )


def load_shared_paths_config(repo_dir: Optional[Path] = None) -> dict[str, Any]:
    """Load configs/paths.yaml if present."""
    root = repo_dir or find_repo_root()
    paths_yaml = root / "configs" / "paths.yaml"
    if not paths_yaml.is_file():
        return {}
    with paths_yaml.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def apply_runtime_paths(
    config: dict[str, Any],
    *,
    experiment_name: Optional[str] = None,
    repo_dir: Optional[Path] = None,
    force_env: Optional[str] = None,
) -> dict[str, Any]:
    """Return a copy of config with `paths` resolved for the active environment."""
    updated = deepcopy(config)
    paths_cfg = load_shared_paths_config(repo_dir)
    resolved = resolve_project_paths(repo_dir=repo_dir, force_env=force_env, paths_config=paths_cfg)

    exp_name = experiment_name or str(updated.get("experiment", {}).get("name", ""))
    exp_map = {
        "recognition_effb0_baseline": "recognition_effb0",
        "recognition_effb2_asl": "recognition_effb2",
        "nutrition_effb0_baseline": "nutrition_effb0",
    }
    ckpt_folder = exp_map.get(exp_name, exp_name)

    target_paths = dict(updated.get("paths", {}))
    target_paths.update(
        {
            "environment": resolved.env,
            "repo_dir": str(resolved.repo_dir),
            "dataset_dir": str(resolved.dataset_dir),
            "rgb_dir": str(resolved.rgb_dir),
            "prepared_dir": str(resolved.prepared_dir),
            "cache_rgb_dir": str(resolved.cache_rgb_dir),
            "input_checkpoint_dir": str(
                resolved.input_checkpoints_dir / ckpt_folder if ckpt_folder else resolved.input_checkpoints_dir
            ),
            "checkpoint_dir": str(
                resolved.output_checkpoints_dir / ckpt_folder if ckpt_folder else resolved.output_checkpoints_dir
            ),
            "report_dir": str(
                resolved.output_reports_dir / ckpt_folder if ckpt_folder else resolved.output_reports_dir
            ),
        }
    )
    if resolved.drive_mount_point is not None:
        target_paths["drive_mount_point"] = str(resolved.drive_mount_point)
    updated["paths"] = target_paths
    return updated

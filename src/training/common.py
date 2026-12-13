"""Shared device detection, AMP setup, seeding, and checkpoint helpers."""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import yaml

_NON_BF16_GPU_NAME_RE = re.compile(
    r"\b(?:tesla\s+)?(?:t4|v100|p100|p40|p4|k80|k40|m60|titan\s+v|t400|t600|t1000)\b"
)


@dataclass(frozen=True)
class RuntimeEnvironment:
    device: str
    gpu_name: Optional[str]
    vram_gb: Optional[float]
    amp_enabled: bool
    amp_dtype: Optional[str]
    use_grad_scaler: bool

    def torch_dtype(self) -> Optional[torch.dtype]:
        if self.amp_dtype == "bfloat16":
            return torch.bfloat16
        if self.amp_dtype == "float16":
            return torch.float16
        return None


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _supports_native_bf16(gpu_name: str) -> bool:
    """Return True only when the CUDA device natively supports BF16 Tensor Cores (SM >= 8.0).

    Explicitly excludes Turing/older GPUs such as Tesla T4 (SM 7.5), where
    `torch.cuda.is_bf16_supported()` on PyTorch 2.x + CUDA 13 may return True via
    emulation while cuDNN fails at runtime with engine-not-found errors.
    """
    if _NON_BF16_GPU_NAME_RE.search(gpu_name.lower()):
        return False

    get_cap = getattr(torch.cuda, "get_device_capability", None)
    if callable(get_cap):
        try:
            major, _minor = get_cap(0)
            if int(major) < 8:
                return False
        except Exception:  # noqa: BLE001
            pass

    bf16_fn = getattr(torch.cuda, "is_bf16_supported", None)
    if not callable(bf16_fn):
        return False

    try:
        return bool(bf16_fn(including_emulation=False))
    except TypeError:
        return bool(bf16_fn())


def detect_runtime_environment(request_amp: bool = True) -> RuntimeEnvironment:
    """Detect actual GPU/CPU and select safe AMP dtype (FP16 on T4, BF16 only on native SM >= 8.0)."""
    if not torch.cuda.is_available():
        return RuntimeEnvironment(
            device="cpu",
            gpu_name=None,
            vram_gb=None,
            amp_enabled=False,
            amp_dtype=None,
            use_grad_scaler=False,
        )

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    if not request_amp:
        return RuntimeEnvironment(
            device="cuda",
            gpu_name=gpu_name,
            vram_gb=vram_gb,
            amp_enabled=False,
            amp_dtype=None,
            use_grad_scaler=False,
        )

    bf16_ok = _supports_native_bf16(gpu_name)
    amp_dtype = "bfloat16" if bf16_ok else "float16"
    return RuntimeEnvironment(
        device="cuda",
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        amp_enabled=True,
        amp_dtype=amp_dtype,
        use_grad_scaler=(amp_dtype == "float16"),
    )


def resolve_pretrained_flag(
    model_cfg: dict[str, Any],
    resume_path: Optional[Path] = None,
) -> bool:
    """Disable remote pretrained weight downloads when resuming from a local checkpoint."""
    if resume_path is not None and Path(resume_path).is_file():
        return False
    return bool(model_cfg.get("pretrained", True))


def load_model_from_checkpoint(
    checkpoint_path: Path,
    *,
    model_cls: type[torch.nn.Module],
    model_kwargs: Optional[dict[str, Any]] = None,
    device: str = "cpu",
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Instantiate model with pretrained=False and load checkpoint weights offline."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    kwargs = dict(model_kwargs or {})
    kwargs["pretrained"] = False
    model = model_cls(**kwargs).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model, ckpt


def save_checkpoint(
    path: Path,
    *,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    best_metric: float,
    config: dict[str, Any],
    grad_scaler: Optional[Any] = None,
    extra: Optional[dict[str, Any]] = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "grad_scaler_state_dict": (
            grad_scaler.state_dict() if grad_scaler is not None else None
        ),
        "best_metric": best_metric,
        "config": config,
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, path)
    return path


def load_existing_history(report_dir: Path, start_epoch: int) -> list[dict[str, Any]]:
    """Load prior epochs (< start_epoch) from history.json when resuming."""
    hist_path = report_dir / "history.json"
    if not hist_path.is_file():
        return []
    try:
        rows = json.loads(hist_path.read_text(encoding="utf-8"))
        return [r for r in rows if int(r.get("epoch", 0)) < start_epoch]
    except Exception:  # noqa: BLE001
        return []


def save_training_artifacts(
    *,
    report_dir: Path,
    config: dict[str, Any],
    runtime_env: RuntimeEnvironment,
    history: list[dict[str, Any]],
    val_metrics: dict[str, Any],
    test_metrics: Optional[dict[str, Any]] = None,
) -> dict[str, str]:
    report_dir.mkdir(parents=True, exist_ok=True)

    cfg_path = report_dir / "config_used.yaml"
    cfg_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    env_path = report_dir / "runtime_env.json"
    env_path.write_text(json.dumps(asdict(runtime_env), indent=2), encoding="utf-8")

    hist_json_path = report_dir / "history.json"
    hist_json_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    hist_csv_path = report_dir / "history.csv"
    pd.DataFrame(history).to_csv(hist_csv_path, index=False, encoding="utf-8")

    val_path = report_dir / "val_metrics.json"
    val_path.write_text(json.dumps(val_metrics, indent=2), encoding="utf-8")

    artifacts = {
        "config_used": str(cfg_path),
        "runtime_env": str(env_path),
        "history_json": str(hist_json_path),
        "history_csv": str(hist_csv_path),
        "val_metrics": str(val_path),
    }

    if test_metrics is not None:
        test_path = report_dir / "test_metrics.json"
        test_path.write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
        artifacts["test_metrics"] = str(test_path)

    return artifacts

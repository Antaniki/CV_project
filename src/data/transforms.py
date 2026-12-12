"""Image preprocessing and augmentation pipelines for Nutrition5k RGB images."""

from __future__ import annotations

import math
import random
from typing import Any, Callable, Sequence

import numpy as np
import torch
from PIL import Image, ImageEnhance

try:
    from torchvision import transforms as _tv_transforms

    HAS_TORCHVISION = True
except ImportError:  # pragma: no cover - fallback for environments without torchvision
    _tv_transforms = None
    HAS_TORCHVISION = False

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class _Compose:
    def __init__(self, ops: Sequence[Callable[[Any], Any]]) -> None:
        self.ops = list(ops)

    def __call__(self, x: Any) -> Any:
        for op in self.ops:
            x = op(x)
        return x


class _Resize:
    def __init__(self, size: tuple[int, int]) -> None:
        self.size = (size[1], size[0])  # PIL expects (width, height)

    def __call__(self, img: Image.Image) -> Image.Image:
        return img.resize(self.size, Image.Resampling.BILINEAR)


class _RandomResizedCrop:
    def __init__(self, size: int, scale: tuple[float, float] = (0.85, 1.0)) -> None:
        self.size = size
        self.scale = scale

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        area = w * h
        target_area = random.uniform(self.scale[0], self.scale[1]) * area
        aspect = random.uniform(3.0 / 4.0, 4.0 / 3.0)
        crop_w = min(w, max(1, int(round(math.sqrt(target_area * aspect)))))
        crop_h = min(h, max(1, int(round(math.sqrt(target_area / aspect)))))
        left = random.randint(0, w - crop_w)
        top = random.randint(0, h - crop_h)
        cropped = img.crop((left, top, left + crop_w, top + crop_h))
        return cropped.resize((self.size, self.size), Image.Resampling.BILINEAR)


class _RandomHorizontalFlip:
    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        return img.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if random.random() < self.p else img


class _RandomRotation:
    def __init__(self, degrees: float) -> None:
        self.degrees = degrees

    def __call__(self, img: Image.Image) -> Image.Image:
        angle = random.uniform(-self.degrees, self.degrees)
        return img.rotate(angle, resample=Image.Resampling.BILINEAR)


class _ColorJitter:
    def __init__(self, brightness: float = 0.15, contrast: float = 0.15, saturation: float = 0.15) -> None:
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.brightness > 0:
            img = ImageEnhance.Brightness(img).enhance(
                random.uniform(max(0.0, 1 - self.brightness), 1 + self.brightness)
            )
        if self.contrast > 0:
            img = ImageEnhance.Contrast(img).enhance(
                random.uniform(max(0.0, 1 - self.contrast), 1 + self.contrast)
            )
        if self.saturation > 0:
            img = ImageEnhance.Color(img).enhance(
                random.uniform(max(0.0, 1 - self.saturation), 1 + self.saturation)
            )
        return img


class _ToTensorAndNormalize:
    def __init__(self, mean: Sequence[float], std: Sequence[float]) -> None:
        self.mean = torch.tensor(list(mean), dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(list(std), dtype=torch.float32).view(3, 1, 1)

    def __call__(self, img: Image.Image) -> torch.Tensor:
        arr = np.asarray(img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        return (tensor - self.mean) / self.std


def build_rgb_transforms(
    split: str,
    *,
    input_size: int = 224,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    aug_config: dict[str, Any] | None = None,
) -> Callable[[Image.Image], torch.Tensor]:
    """Build RGB transform pipeline for `train`, `val`, or `test`.

    Augmentation is applied ONLY when `split == "train"`.
    Uses `torchvision.transforms` when installed, with a pure PIL/PyTorch fallback.
    """
    norm_split = split.strip().lower()
    if norm_split not in {"train", "val", "test", "eval"}:
        raise ValueError(f"Unsupported split for transforms: {split!r}")

    cfg = aug_config or {}
    scale = tuple(cfg.get("random_resized_crop_scale", (0.85, 1.0)))
    flip_p = float(cfg.get("horizontal_flip_prob", 0.5))
    vflip_p = float(cfg.get("vertical_flip_prob", 0.0))
    rot_deg = float(cfg.get("rotation_degrees", 15.0))
    cj = cfg.get("color_jitter", {})

    if HAS_TORCHVISION:
        if norm_split == "train":
            ops: list[Any] = [
                _tv_transforms.RandomResizedCrop(input_size, scale=scale),
                _tv_transforms.RandomHorizontalFlip(p=flip_p),
            ]
            if vflip_p > 0:
                ops.append(_tv_transforms.RandomVerticalFlip(p=vflip_p))
            if rot_deg > 0:
                ops.append(_tv_transforms.RandomRotation(degrees=rot_deg))
            if cj:
                ops.append(
                    _tv_transforms.ColorJitter(
                        brightness=float(cj.get("brightness", 0.15)),
                        contrast=float(cj.get("contrast", 0.15)),
                        saturation=float(cj.get("saturation", 0.15)),
                        hue=float(cj.get("hue", 0.03)),
                    )
                )
            ops.extend(
                [
                    _tv_transforms.ToTensor(),
                    _tv_transforms.Normalize(mean=list(mean), std=list(std)),
                ]
            )
            return _tv_transforms.Compose(ops)

        return _tv_transforms.Compose(
            [
                _tv_transforms.Resize((input_size, input_size)),
                _tv_transforms.ToTensor(),
                _tv_transforms.Normalize(mean=list(mean), std=list(std)),
            ]
        )

    if norm_split == "train":
        ops_fb: list[Callable[[Any], Any]] = [
            _RandomResizedCrop(input_size, scale=scale),
            _RandomHorizontalFlip(p=flip_p),
        ]
        if vflip_p > 0:
            ops_fb.append(
                lambda img, p=vflip_p: img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                if random.random() < p
                else img
            )
        if rot_deg > 0:
            ops_fb.append(_RandomRotation(degrees=rot_deg))
        if cj:
            ops_fb.append(
                _ColorJitter(
                    brightness=float(cj.get("brightness", 0.15)),
                    contrast=float(cj.get("contrast", 0.15)),
                    saturation=float(cj.get("saturation", 0.15)),
                )
            )
        ops_fb.append(_ToTensorAndNormalize(mean=mean, std=std))
        return _Compose(ops_fb)

    return _Compose(
        [
            _Resize((input_size, input_size)),
            _ToTensorAndNormalize(mean=mean, std=std),
        ]
    )

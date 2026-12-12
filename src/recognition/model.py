"""EfficientNet baseline and B2 models for multi-label food/ingredient recognition."""

from __future__ import annotations

import torch
import torch.nn as nn


class _FallbackBackbone(nn.Module):
    """Lightweight pure-PyTorch feature extractor for offline smoke tests only."""

    def __init__(self, feat_dim: int = 1280) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, feat_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(feat_dim),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_efficientnet_backbone(
    model_name: str = "efficientnet_b0",
    *,
    pretrained: bool = True,
) -> tuple[nn.Module, int, str]:
    """Create an EfficientNet feature extractor returning pooled embeddings."""
    supported = {
        "efficientnet_b0": 1280,
        "efficientnet_b2": 1408,
    }
    if model_name not in supported:
        raise ValueError(f"Unsupported EfficientNet backbone: {model_name!r}")

    try:
        import timm

        backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )
        feat_dim = int(getattr(backbone, "num_features", supported[model_name]))
        return backbone, feat_dim, f"timm:{model_name}"
    except ImportError:
        pass

    try:
        from torchvision import models as tv_models

        if model_name == "efficientnet_b0":
            weights = tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            tv_model = tv_models.efficientnet_b0(weights=weights)
        else:
            weights = tv_models.EfficientNet_B2_Weights.IMAGENET1K_V1 if pretrained else None
            tv_model = tv_models.efficientnet_b2(weights=weights)

        feat_dim = int(tv_model.classifier[1].in_features)
        backbone = nn.Sequential(
            tv_model.features,
            tv_model.avgpool,
            nn.Flatten(1),
        )
        return backbone, feat_dim, f"torchvision:{model_name}"
    except ImportError as exc:
        if pretrained:
            raise ImportError(
                f"Pretrained {model_name} requires `timm` or `torchvision`."
            ) from exc
        feat_dim = supported[model_name]
        return _FallbackBackbone(feat_dim=feat_dim), feat_dim, f"fallback:{model_name}:smoke_only"


def build_efficientnet_b0_backbone(pretrained: bool = True) -> tuple[nn.Module, int, str]:
    """Backward-compatible helper for EfficientNet-B0."""
    return build_efficientnet_backbone("efficientnet_b0", pretrained=pretrained)


class EfficientNetB0Recognition(nn.Module):
    """EfficientNet-B0 multi-label classifier outputting raw logits for `num_classes`."""

    def __init__(
        self,
        num_classes: int = 89,
        *,
        pretrained: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone, feat_dim, self.backbone_source = build_efficientnet_backbone(
            "efficientnet_b0", pretrained=pretrained
        )
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feat_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)


class EfficientNetB2Recognition(nn.Module):
    """EfficientNet-B2 multi-label classifier outputting raw logits for `num_classes`."""

    def __init__(
        self,
        num_classes: int = 89,
        *,
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.backbone, feat_dim, self.backbone_source = build_efficientnet_backbone(
            "efficientnet_b2", pretrained=pretrained
        )
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feat_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)


def build_convnext_tiny_backbone(
    model_name: str = "convnext_tiny",
    *,
    pretrained: bool = True,
) -> tuple[nn.Module, int, str]:
    """Create a ConvNeXt-Tiny feature extractor via `timm` without any fallback."""
    if model_name != "convnext_tiny":
        raise ValueError(f"Unsupported ConvNeXt backbone: {model_name!r}; expected 'convnext_tiny'")

    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "ConvNeXt-Tiny requires `timm` (`pip install timm`). "
            "Silent fallback backbone is disabled."
        ) from exc

    try:
        backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Failed to initialize `timm` backbone {model_name!r} (pretrained={pretrained}): {exc}"
        ) from exc

    feat_dim = int(getattr(backbone, "num_features", 768))
    return backbone, feat_dim, f"timm:{model_name}"


class ConvNeXtTinyRecognition(nn.Module):
    """ConvNeXt-Tiny multi-label classifier outputting raw logits for `num_classes`."""

    architecture_name: str = "ConvNeXtTinyRecognition"

    def __init__(
        self,
        num_classes: int = 89,
        *,
        pretrained: bool = True,
        dropout: float = 0.2,
        backbone_name: str = "convnext_tiny",
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = int(num_classes)
        self.backbone, feat_dim, self.backbone_source = build_convnext_tiny_backbone(
            backbone_name, pretrained=pretrained
        )
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feat_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)

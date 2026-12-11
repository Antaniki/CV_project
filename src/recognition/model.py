"""EfficientNet-B0 baseline model for multi-label food/ingredient recognition."""

from __future__ import annotations

import torch
import torch.nn as nn


class _FallbackBackbone(nn.Module):
    """Lightweight pure-PyTorch 1280-dim feature extractor for offline smoke tests only."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 1280, kernel_size=1, bias=False),
            nn.BatchNorm2d(1280),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_efficientnet_b0_backbone(pretrained: bool = True) -> tuple[nn.Module, int, str]:
    """Create an EfficientNet-B0 feature extractor returning pooled 1280-d embeddings."""
    try:
        import timm

        backbone = timm.create_model(
            "efficientnet_b0",
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )
        feat_dim = int(getattr(backbone, "num_features", 1280))
        return backbone, feat_dim, "timm:efficientnet_b0"
    except ImportError:
        pass

    try:
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        tv_model = efficientnet_b0(weights=weights)
        feat_dim = int(tv_model.classifier[1].in_features)
        backbone = nn.Sequential(
            tv_model.features,
            tv_model.avgpool,
            nn.Flatten(1),
        )
        return backbone, feat_dim, "torchvision:efficientnet_b0"
    except ImportError as exc:
        if pretrained:
            raise ImportError(
                "Pretrained EfficientNet-B0 requires `timm` or `torchvision`."
            ) from exc
        return _FallbackBackbone(), 1280, "fallback:smoke_only"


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
        self.backbone, feat_dim, self.backbone_source = build_efficientnet_b0_backbone(
            pretrained=pretrained
        )
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feat_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)

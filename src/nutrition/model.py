"""Baseline and experimental models for multi-task nutrition estimation."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import torch
import torch.nn as nn

from src.recognition.model import build_efficientnet_b0_backbone

DEFAULT_TARGETS = ("calories", "total_mass", "protein", "carbohydrate", "fat")


def _build_regression_heads(
    target_names: Sequence[str],
    feat_dim: int,
    head_hidden_dim: int,
    dropout: float,
) -> nn.ModuleDict:
    """Create independent 2-layer MLP regression heads for each nutrition target."""
    return nn.ModuleDict(
        {
            name: nn.Sequential(
                nn.Linear(feat_dim, head_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout),
                nn.Linear(head_hidden_dim, 1),
            )
            for name in target_names
        }
    )


def build_timm_nutrition_backbone(
    model_name: str,
    *,
    pretrained: bool = True,
) -> tuple[nn.Module, int, str]:
    """Create a `timm` pooled feature extractor strictly without silent fallbacks."""
    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            f"Backbone {model_name!r} requires `timm` (`pip install timm`). "
            "Silent fallback backbone is disabled."
        ) from exc

    list_models_fn = getattr(timm, "list_models", None)
    if callable(list_models_fn):
        matched = list_models_fn(model_name)
        if model_name not in matched:
            timm_ver = getattr(timm, "__version__", "unknown")
            raise ValueError(
                f"Model identifier {model_name!r} is not supported by installed timm=={timm_ver}. "
                f"Exact matches found: {matched}. Silent fallback to another backbone is disabled."
            )

    try:
        backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Failed to initialize `timm` backbone {model_name!r} (pretrained={pretrained}): {exc}. "
            "Silent fallback to unpretrained or alternative backbone is disabled."
        ) from exc

    feat_dim = getattr(backbone, "num_features", None)
    if feat_dim is None or int(feat_dim) <= 0:
        raise RuntimeError(
            f"Invalid `num_features` ({feat_dim!r}) returned by `timm` backbone {model_name!r}."
        )
    return backbone, int(feat_dim), f"timm:{model_name}"


class EfficientNetB0Nutrition(nn.Module):
    """Shared EfficientNet-B0 backbone with 5 independent regression heads (N0 baseline)."""

    architecture_name: str = "EfficientNetB0Nutrition"

    def __init__(
        self,
        target_names: Sequence[str] = DEFAULT_TARGETS,
        *,
        pretrained: bool = True,
        dropout: float = 0.2,
        head_hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.backbone_name = "efficientnet_b0"
        self.target_names = tuple(target_names)
        self.backbone, self.feat_dim, self.backbone_source = build_efficientnet_b0_backbone(
            pretrained=pretrained
        )
        self.shared_dropout = nn.Dropout(p=dropout)
        self.heads = _build_regression_heads(
            self.target_names, self.feat_dim, head_hidden_dim, dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.shared_dropout(self.backbone(x))
        outputs = [self.heads[name](features) for name in self.target_names]
        return torch.cat(outputs, dim=1)


class _TimmDirectNutritionModel(nn.Module):
    """Shared `timm` backbone with 5 independent regression heads (direct RGB -> nutrition)."""

    architecture_name: str = "TimmDirectNutrition"
    default_backbone: str = ""

    def __init__(
        self,
        target_names: Sequence[str] = DEFAULT_TARGETS,
        *,
        backbone_name: Optional[str] = None,
        pretrained: bool = True,
        dropout: float = 0.2,
        head_hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        resolved_backbone = backbone_name or self.default_backbone
        if not resolved_backbone:
            raise ValueError("`backbone_name` must be specified.")
        self.backbone_name = resolved_backbone
        self.target_names = tuple(target_names)
        self.backbone, self.feat_dim, self.backbone_source = build_timm_nutrition_backbone(
            resolved_backbone, pretrained=pretrained
        )
        self.shared_dropout = nn.Dropout(p=dropout)
        self.heads = _build_regression_heads(
            self.target_names, self.feat_dim, head_hidden_dim, dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.shared_dropout(self.backbone(x))
        outputs = [self.heads[name](features) for name in self.target_names]
        return torch.cat(outputs, dim=1)


class ConvNeXtTinyNutrition(_TimmDirectNutritionModel):
    """N1: ConvNeXt-Tiny backbone with 5 independent nutrition regression heads."""

    architecture_name: str = "ConvNeXtTinyNutrition"
    default_backbone: str = "convnext_tiny"


class EfficientNetV2SNutrition(_TimmDirectNutritionModel):
    """N2: EfficientNetV2-S (`tf_efficientnetv2_s`) with 5 independent nutrition regression heads."""

    architecture_name: str = "EfficientNetV2SNutrition"
    default_backbone: str = "tf_efficientnetv2_s"


class ConvNeXtTinyMultitaskNutrition(nn.Module):
    """N3: Ingredient-informed ConvNeXt-Tiny with 89-class recognition + 5 nutrition heads."""

    architecture_name: str = "ConvNeXtTinyMultitaskNutrition"

    def __init__(
        self,
        target_names: Sequence[str] = DEFAULT_TARGETS,
        *,
        num_classes: int = 89,
        backbone_name: str = "convnext_tiny",
        pretrained: bool = True,
        dropout: float = 0.2,
        head_hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = int(num_classes)
        self.target_names = tuple(target_names)
        self.backbone, self.feat_dim, self.backbone_source = build_timm_nutrition_backbone(
            backbone_name, pretrained=pretrained
        )
        self.shared_dropout = nn.Dropout(p=dropout)
        self.recognition_head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.feat_dim, self.num_classes),
        )
        self.nutrition_heads = _build_regression_heads(
            self.target_names, self.feat_dim, head_hidden_dim, dropout
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        pooled = self.backbone(x)
        recog_logits = self.recognition_head(pooled)
        shared_features = self.shared_dropout(pooled)
        nutrition_outputs = [self.nutrition_heads[name](shared_features) for name in self.target_names]
        return {
            "nutrition": torch.cat(nutrition_outputs, dim=1),
            "recognition_logits": recog_logits,
        }


def build_nutrition_model(
    model_cfg: dict[str, Any],
    *,
    pretrained: bool,
) -> nn.Module:
    """Instantiate N0, N1, N2, or N3 nutrition model from config dictionary."""
    arch = str(model_cfg.get("architecture", "")).strip()
    backbone = str(model_cfg.get("backbone", "")).strip()
    target_names = tuple(model_cfg.get("target_columns", DEFAULT_TARGETS))
    dropout = float(model_cfg.get("dropout", 0.2))
    head_hidden_dim = int(model_cfg.get("head_hidden_dim", 256))

    if arch == "EfficientNetB0Nutrition" or (not arch and backbone == "efficientnet_b0"):
        return EfficientNetB0Nutrition(
            target_names=target_names,
            pretrained=pretrained,
            dropout=dropout,
            head_hidden_dim=head_hidden_dim,
        )
    if arch == "ConvNeXtTinyNutrition" or (not arch and backbone == "convnext_tiny"):
        return ConvNeXtTinyNutrition(
            target_names=target_names,
            backbone_name=backbone or "convnext_tiny",
            pretrained=pretrained,
            dropout=dropout,
            head_hidden_dim=head_hidden_dim,
        )
    if arch == "EfficientNetV2SNutrition" or (not arch and backbone == "tf_efficientnetv2_s"):
        return EfficientNetV2SNutrition(
            target_names=target_names,
            backbone_name=backbone or "tf_efficientnetv2_s",
            pretrained=pretrained,
            dropout=dropout,
            head_hidden_dim=head_hidden_dim,
        )
    if arch == "ConvNeXtTinyMultitaskNutrition":
        return ConvNeXtTinyMultitaskNutrition(
            target_names=target_names,
            num_classes=int(model_cfg.get("num_classes", 89)),
            backbone_name=backbone or "convnext_tiny",
            pretrained=pretrained,
            dropout=dropout,
            head_hidden_dim=head_hidden_dim,
        )
    raise ValueError(f"Unsupported nutrition model architecture={arch!r}, backbone={backbone!r}")

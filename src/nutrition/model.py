"""EfficientNet-B0 baseline model for multi-task nutrition estimation."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from src.recognition.model import build_efficientnet_b0_backbone

DEFAULT_TARGETS = ("calories", "total_mass", "protein", "carbohydrate", "fat")


class EfficientNetB0Nutrition(nn.Module):
    """Shared EfficientNet-B0 backbone with 5 independent regression heads."""

    def __init__(
        self,
        target_names: Sequence[str] = DEFAULT_TARGETS,
        *,
        pretrained: bool = True,
        dropout: float = 0.2,
        head_hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.target_names = tuple(target_names)
        self.backbone, feat_dim, self.backbone_source = build_efficientnet_b0_backbone(
            pretrained=pretrained
        )
        self.shared_dropout = nn.Dropout(p=dropout)
        self.heads = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(feat_dim, head_hidden_dim),
                    nn.ReLU(inplace=True),
                    nn.Dropout(p=dropout),
                    nn.Linear(head_hidden_dim, 1),
                )
                for name in self.target_names
            }
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.shared_dropout(self.backbone(x))
        outputs = [self.heads[name](features) for name in self.target_names]
        return torch.cat(outputs, dim=1)

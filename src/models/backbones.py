"""Visual classification backbones supporting two-stage differential fine-tuning."""

from __future__ import annotations

from typing import Any, Final

import timm
import torch
from torch import Tensor, nn

from src.config import NUM_CLASSES
from src.data.dataset import canonicalize_backbone_name

CORE_BACKBONES: Final[tuple[str, ...]] = (
    "efficientnet_b0",
    "convnext_tiny",
    "resnet50",
)


class VisualLesionClassifier(nn.Module):
    """Pretrained timm visual backbone with dropout linear head and two-stage fine-tuning helpers."""

    def __init__(
        self,
        *,
        backbone_name: str = "efficientnet_b0",
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        head_dropout: float = 0.2,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}.")
        if not (0.0 <= head_dropout < 1.0):
            raise ValueError(f"head_dropout must be in [0.0, 1.0), got {head_dropout}.")
        if not (0.0 <= drop_path_rate < 1.0):
            raise ValueError(f"drop_path_rate must be in [0.0, 1.0), got {drop_path_rate}.")

        self.backbone_name = canonicalize_backbone_name(backbone_name)
        self.num_classes = int(num_classes)

        create_kwargs: dict[str, Any] = {
            "pretrained": pretrained,
            "num_classes": 0,
            "global_pool": "avg",
        }
        if drop_path_rate > 0.0:
            create_kwargs["drop_path_rate"] = float(drop_path_rate)

        self.backbone: nn.Module = timm.create_model(self.backbone_name, **create_kwargs)
        # Prefer head_hidden_size because MobileNetV3 outputs 1280-d features when num_classes=0 while num_features=960.
        visual_dim_raw = getattr(self.backbone, "head_hidden_size", None) or getattr(
            self.backbone, "num_features", None
        )
        if not isinstance(visual_dim_raw, int) or visual_dim_raw < 1:
            raise ValueError(
                f"Backbone {self.backbone_name!r} did not expose a positive integer visual feature dimension."
            )
        self.visual_dim = int(visual_dim_raw)

        self.classifier = nn.Sequential(
            nn.Dropout(p=float(head_dropout)),
            nn.Linear(self.visual_dim, self.num_classes),
        )

    def freeze_backbone(self) -> None:
        """Freeze visual backbone weights for Stage 1 classifier head warm-up."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreeze all visual backbone weights for Stage 2 differential fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def get_param_groups(
        self,
        *,
        lr_backbone: float,
        lr_head: float,
        weight_decay: float = 1e-2,
    ) -> list[dict[str, Any]]:
        """Return differential learning-rate parameter groups for backbone vs classification head."""
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params = [p for p in self.classifier.parameters() if p.requires_grad]

        groups: list[dict[str, Any]] = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": float(lr_backbone), "weight_decay": float(weight_decay)})
        if head_params:
            groups.append({"params": head_params, "lr": float(lr_head), "weight_decay": float(weight_decay)})
        if not groups:
            raise ValueError("No trainable parameters found when building optimizer parameter groups.")
        return groups

    def forward_features(self, images: Tensor) -> Tensor:
        """Extract pooled backbone feature embeddings of shape (B, visual_dim)."""
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"Expected images tensor of shape (B, 3, H, W), got {tuple(images.shape)}.")
        feats: Tensor = self.backbone(images)
        if feats.ndim > 2:
            feats = torch.flatten(feats, 1)
        return feats

    def forward(self, images: Tensor) -> Tensor:
        """Compute raw 8-class logits from RGB dermoscopy images."""
        feats = self.forward_features(images)
        logits: Tensor = self.classifier(feats)
        return logits


def build_visual_classifier(
    backbone_name: str = "efficientnet_b0",
    *,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    head_dropout: float = 0.2,
    drop_path_rate: float = 0.0,
) -> VisualLesionClassifier:
    """Instantiate a VisualLesionClassifier for two-stage fine-tuning."""
    return VisualLesionClassifier(
        backbone_name=backbone_name,
        num_classes=num_classes,
        pretrained=pretrained,
        head_dropout=head_dropout,
        drop_path_rate=drop_path_rate,
    )

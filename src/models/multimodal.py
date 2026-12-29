"""Two-branch multimodal skin lesion classifier with Gated Fusion and Modality Dropout."""

from __future__ import annotations

from typing import Any, Final, Literal

import numpy as np
import timm
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from src.config import NUM_CLASSES
from src.data.dataset import canonicalize_backbone_name

FusionMode = Literal["gated", "concat"]

DEFAULT_META_HIDDEN_DIM: Final[int] = 64
DEFAULT_META_DROPOUT: Final[float] = 0.2
DEFAULT_MODALITY_DROPOUT_P: Final[float] = 0.3
DEFAULT_HEAD_DROPOUT: Final[float] = 0.2


class MetadataMLP(nn.Module):
    """Two-layer clinical metadata encoder projecting preprocessed features to a 64-dim embedding."""

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = DEFAULT_META_HIDDEN_DIM,
        dropout: float = DEFAULT_META_DROPOUT,
    ) -> None:
        super().__init__()
        if in_features < 1:
            raise ValueError(f"in_features must be >= 1, got {in_features}.")
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}.")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")

        self.in_features = in_features
        self.out_features = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(self, metadata: Tensor) -> Tensor:
        """Encode (B, d_meta) clinical vectors into (B, hidden_dim) embeddings."""
        out: Tensor = self.net(metadata)
        return out


class MultimodalLesionClassifier(nn.Module):
    """Visual backbone + clinical metadata MLP with Gated Fusion and train-only Modality Dropout."""

    missing_metadata_vector: Tensor

    def __init__(
        self,
        *,
        backbone_name: str = "efficientnet_b0",
        metadata_dim: int,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        meta_hidden_dim: int = DEFAULT_META_HIDDEN_DIM,
        meta_dropout: float = DEFAULT_META_DROPOUT,
        head_dropout: float = DEFAULT_HEAD_DROPOUT,
        modality_dropout_p: float = DEFAULT_MODALITY_DROPOUT_P,
        fusion_mode: FusionMode = "gated",
        drop_path_rate: float = 0.0,
        missing_metadata_vector: NDArray[np.float32] | Tensor | None = None,
    ) -> None:
        super().__init__()
        if metadata_dim < 1:
            raise ValueError(f"metadata_dim must be >= 1, got {metadata_dim}.")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}.")
        if not (0.0 <= modality_dropout_p <= 1.0):
            raise ValueError(f"modality_dropout_p must be in [0.0, 1.0], got {modality_dropout_p}.")
        if not (0.0 <= head_dropout < 1.0):
            raise ValueError(f"head_dropout must be in [0.0, 1.0), got {head_dropout}.")
        if fusion_mode not in ("gated", "concat"):
            raise ValueError(f"Expected fusion_mode in ('gated', 'concat'), got {fusion_mode!r}.")

        self.backbone_name = canonicalize_backbone_name(backbone_name)
        self.metadata_dim = int(metadata_dim)
        self.num_classes = int(num_classes)
        self.modality_dropout_p = float(modality_dropout_p)
        self.fusion_mode: FusionMode = fusion_mode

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

        self.meta_mlp = MetadataMLP(
            in_features=self.metadata_dim,
            hidden_dim=meta_hidden_dim,
            dropout=meta_dropout,
        )

        fused_dim = self.visual_dim + self.meta_mlp.out_features
        self.gate_proj: nn.Linear | None = (
            nn.Linear(fused_dim, self.meta_mlp.out_features) if fusion_mode == "gated" else None
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=head_dropout),
            nn.Linear(fused_dim, self.num_classes),
        )

        # Register canonical train-imputed all-missing vector used during modality dropout or omitted metadata.
        if missing_metadata_vector is None:
            default_missing = torch.zeros(self.metadata_dim, dtype=torch.float32)
        elif isinstance(missing_metadata_vector, Tensor):
            default_missing = missing_metadata_vector.detach().to(dtype=torch.float32).clone()
        else:
            default_missing = torch.as_tensor(
                np.asarray(missing_metadata_vector, dtype=np.float32), dtype=torch.float32
            )

        if default_missing.ndim != 1 or default_missing.shape[0] != self.metadata_dim:
            raise ValueError(
                f"missing_metadata_vector must have shape ({self.metadata_dim},), got {tuple(default_missing.shape)}."
            )
        if not torch.isfinite(default_missing).all():
            raise ValueError("missing_metadata_vector contains NaN or Inf values.")
        self.register_buffer("missing_metadata_vector", default_missing)

    def freeze_backbone(self) -> None:
        """Freeze visual backbone weights for Stage 1 head and MLP warm-up."""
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
        """Build differential learning-rate parameter groups for backbone vs multimodal head."""
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_modules: list[nn.Module] = [self.meta_mlp, self.classifier]
        if self.gate_proj is not None:
            head_modules.append(self.gate_proj)
        head_params = [p for mod in head_modules for p in mod.parameters() if p.requires_grad]

        groups: list[dict[str, Any]] = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": float(lr_backbone), "weight_decay": float(weight_decay)})
        if head_params:
            groups.append({"params": head_params, "lr": float(lr_head), "weight_decay": float(weight_decay)})
        if not groups:
            raise ValueError("No trainable parameters found when building optimizer parameter groups.")
        return groups

    def _prepare_metadata_batch(self, batch_size: int, metadata: Tensor | None, device: torch.device) -> Tensor:
        """Resolve optional metadata and apply train-only Modality Dropout."""
        fallback_vec = self.missing_metadata_vector.to(device=device, dtype=torch.float32)
        if metadata is None:
            return fallback_vec.unsqueeze(0).expand(batch_size, -1).clone()

        if metadata.ndim != 2 or metadata.shape[0] != batch_size or metadata.shape[1] != self.metadata_dim:
            raise ValueError(
                f"Expected metadata shape ({batch_size}, {self.metadata_dim}), got {tuple(metadata.shape)}."
            )
        meta = metadata.to(device=device, dtype=torch.float32)

        # Modality Dropout runs strictly during training so inference remains deterministic.
        if self.training and self.modality_dropout_p > 0.0:
            drop_mask = torch.rand(batch_size, device=device) < self.modality_dropout_p
            if bool(drop_mask.any()):
                meta = meta.clone()
                meta[drop_mask] = fallback_vec
        return meta

    def forward_features(self, images: Tensor, metadata: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        """Extract fused visual-clinical representation and optional gate activations."""
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"Expected images tensor of shape (B, 3, H, W), got {tuple(images.shape)}.")

        v_img: Tensor = self.backbone(images)
        if v_img.ndim > 2:
            v_img = torch.flatten(v_img, 1)

        meta_batch = self._prepare_metadata_batch(v_img.shape[0], metadata, v_img.device)
        v_meta: Tensor = self.meta_mlp(meta_batch)

        concat_raw = torch.cat([v_img, v_meta], dim=1)
        if self.gate_proj is not None:
            gate = torch.sigmoid(self.gate_proj(concat_raw))
            fused = torch.cat([v_img, gate * v_meta], dim=1)
            return fused, gate
        return concat_raw, None

    def forward(self, images: Tensor, metadata: Tensor | None = None) -> Tensor:
        """Compute raw 8-class logits from RGB dermoscopy images and optional clinical metadata."""
        fused, _gate = self.forward_features(images, metadata=metadata)
        logits: Tensor = self.classifier(fused)
        return logits

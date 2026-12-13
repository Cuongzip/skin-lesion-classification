"""Grad-CAM visual attribution and H5 error-analysis grid helpers for visual and multimodal models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from src.config import CLASS_NAMES, IMAGE_SIZE, NUM_CLASSES
from src.data.dataset import build_transforms
from src.evaluation.calibration import apply_temperature_scaling
from src.utils import ensure_dir

DEFAULT_GRADCAM_ALPHA: Final[float] = 0.45
DEFAULT_BORDER_FRAC: Final[float] = 0.15


@dataclass(frozen=True)
class GradCAMResult:
    """Single-image Grad-CAM attribution output for Streamlit and error analysis."""

    heatmap: NDArray[np.float32]
    overlay_rgb: NDArray[np.uint8]
    target_class: int
    target_class_name: str
    predicted_class: int
    predicted_class_name: str
    logits: NDArray[np.float32]
    probs: NDArray[np.float32]
    target_layer_name: str
    border_focus_ratio: float


@dataclass(frozen=True)
class GradCAMGridItem:
    """H5 handoff item for plotting paired Original | Grad-CAM tiles in error analysis."""

    image_id: str
    image_rgb: NDArray[np.uint8]
    overlay_rgb: NDArray[np.uint8]
    true_label: str
    pred_label: str
    pred_confidence: float
    p_refer: float | None = None
    border_focus_ratio: float | None = None
    note: str = ""


def resolve_gradcam_target_layer(model: nn.Module) -> tuple[nn.Module, str]:
    """Resolve the final spatial feature layer for ConvNeXt, EfficientNet, ResNet, or fallback Conv2d."""
    backbone = cast(nn.Module, getattr(model, "backbone", model))
    backbone_name = str(getattr(model, "backbone_name", "")).lower()

    # ConvNeXt-Tiny: last stage final block outputs (B, 768, 7, 7) right before global average pool.
    if "convnext" in backbone_name or hasattr(backbone, "stages"):
        stages = getattr(backbone, "stages", None)
        if stages is not None and len(stages) > 0:
            last_stage = stages[-1]
            blocks = getattr(last_stage, "blocks", None)
            if blocks is not None and len(blocks) > 0:
                return cast(nn.Module, blocks[-1]), "backbone.stages[-1].blocks[-1]"
            return cast(nn.Module, last_stage), "backbone.stages[-1]"

    # MobileNetV3: conv_head sits after global_pool (1x1), so select backbone.blocks[-1] (7x7 spatial map).
    if "mobilenetv3" in backbone_name:
        blocks = getattr(backbone, "blocks", None)
        if blocks is not None and len(blocks) > 0:
            return cast(nn.Module, blocks[-1]), "backbone.blocks[-1]"

    # EfficientNet: bn2 / conv_head outputs (B, C, 7, 7) right before global pool.
    if hasattr(backbone, "bn2") and isinstance(backbone.bn2, nn.Module):
        return backbone.bn2, "backbone.bn2"
    if hasattr(backbone, "conv_head") and isinstance(backbone.conv_head, nn.Module):
        return backbone.conv_head, "backbone.conv_head"

    # ResNet family: layer4[-1] outputs (B, 2048, 7, 7).
    layer4 = getattr(backbone, "layer4", None)
    if isinstance(layer4, nn.Sequential) and len(layer4) > 0:
        return layer4[-1], "backbone.layer4[-1]"

    # Generic fallback: last Conv2d layer inside the visual backbone.
    last_conv_name = ""
    last_conv_mod: nn.Module | None = None
    for name, module in backbone.named_modules():
        if isinstance(module, nn.Conv2d):
            last_conv_name = name
            last_conv_mod = module
    if last_conv_mod is not None:
        return last_conv_mod, f"backbone.{last_conv_name}"

    raise ValueError(f"Could not find a spatial Conv2d/feature layer for Grad-CAM on {type(model).__name__}.")


def compute_border_focus_ratio(
    heatmap: NDArray[np.floating[Any]],
    *,
    border_frac: float = DEFAULT_BORDER_FRAC,
) -> float:
    """Measure fraction of Grad-CAM attribution mass located inside the outer border band (shortcut check)."""
    hm = np.asarray(heatmap, dtype=np.float64)
    if hm.ndim != 2 or hm.size == 0:
        raise ValueError(f"heatmap must be a non-empty 2D array, got shape {hm.shape}.")
    if not (0.0 < border_frac < 0.5):
        raise ValueError(f"border_frac must lie in (0, 0.5), got {border_frac}.")

    hm_pos = np.maximum(hm, 0.0)
    total = float(hm_pos.sum())
    if total <= 1e-12:
        return 0.0

    h, w = hm_pos.shape
    bh = max(1, int(round(h * border_frac)))
    bw = max(1, int(round(w * border_frac)))
    inner = hm_pos[bh : h - bh, bw : w - bw]
    border_mass = total - float(inner.sum())
    return float(np.clip(border_mass / total, 0.0, 1.0))


def overlay_gradcam(
    image_rgb: NDArray[np.uint8],
    heatmap: NDArray[np.floating[Any]],
    *,
    alpha: float = DEFAULT_GRADCAM_ALPHA,
    colormap: int = cv2.COLORMAP_JET,
) -> NDArray[np.uint8]:
    """Blend a normalized [0, 1] Grad-CAM heatmap onto an RGB uint8 dermoscopy image."""
    if (
        not isinstance(image_rgb, np.ndarray)
        or image_rgb.ndim != 3
        or image_rgb.shape[2] != 3
        or image_rgb.dtype != np.uint8
    ):
        raise ValueError(
            "image_rgb must be an (H, W, 3) uint8 RGB array; "
            f"got shape={getattr(image_rgb, 'shape', None)}, dtype={getattr(image_rgb, 'dtype', None)}."
        )
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must lie in [0, 1], got {alpha}.")

    hm = np.asarray(heatmap, dtype=np.float32)
    if hm.ndim != 2:
        raise ValueError(f"heatmap must be 2D, got shape {hm.shape}.")
    h, w = image_rgb.shape[:2]
    if hm.shape != (h, w):
        hm = np.asarray(cv2.resize(hm, (w, h), interpolation=cv2.INTER_LINEAR), dtype=np.float32)
    hm_clipped = np.clip(hm, 0.0, 1.0)
    hm_u8 = np.round(hm_clipped * 255.0).astype(np.uint8)

    colored_bgr = cv2.applyColorMap(hm_u8, colormap)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    blended = (1.0 - alpha) * image_rgb.astype(np.float32) + alpha * colored_rgb
    return np.ascontiguousarray(np.clip(np.round(blended), 0.0, 255.0).astype(np.uint8))


def compute_gradcam_heatmap(
    model: nn.Module,
    image_tensor: Tensor,
    *,
    metadata: Tensor | None = None,
    target_class: int | None = None,
    target_layer: nn.Module | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32], int, str]:
    """Compute a normalized [0, 1] Grad-CAM map via PyTorch forward/backward hooks (visual or multimodal)."""
    if image_tensor.ndim != 4 or image_tensor.shape[0] != 1 or image_tensor.shape[1] != 3:
        raise ValueError(f"Expected image_tensor of shape (1, 3, H, W), got {tuple(image_tensor.shape)}.")

    resolved_layer, layer_name = (
        (target_layer, type(target_layer).__name__) if target_layer is not None else resolve_gradcam_target_layer(model)
    )

    was_training = model.training
    model.eval()

    captured_acts: list[Tensor] = []
    captured_grads: list[Tensor] = []

    def _forward_hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
        act = output[0] if isinstance(output, tuple) else output
        if isinstance(act, Tensor):
            captured_acts.append(act)

            def _grad_hook(grad: Tensor) -> None:
                captured_grads.append(grad.detach())

            cast(Any, act).register_hook(_grad_hook)

    handle = resolved_layer.register_forward_hook(_forward_hook)
    try:
        model_device = next(model.parameters()).device
        model.zero_grad(set_to_none=True)
        # Exit any outer torch.inference_mode() cleanly and clone tensors before enabling autograd.
        with torch.inference_mode(False), torch.enable_grad():
            inp = image_tensor.detach().clone().to(device=model_device, dtype=torch.float32).requires_grad_(True)
            meta_in = (
                metadata.detach().clone().to(device=model_device, dtype=torch.float32) if metadata is not None else None
            )
            is_multimodal = hasattr(model, "meta_mlp")
            logits: Tensor = model(inp, meta_in) if is_multimodal else model(inp)
            if logits.ndim != 2 or logits.shape[1] != NUM_CLASSES:
                raise ValueError(f"Expected logits shape (1, {NUM_CLASSES}), got {tuple(logits.shape)}.")

            pred_idx = int(torch.argmax(logits, dim=1).item())
            chosen_idx = pred_idx if target_class is None else int(target_class)
            if not (0 <= chosen_idx < NUM_CLASSES):
                raise ValueError(f"target_class must lie in [0, {NUM_CLASSES - 1}], got {chosen_idx}.")

            score = logits[0, chosen_idx]
            cast(Any, score).backward()

        if not captured_acts or not captured_grads:
            raise RuntimeError(
                f"Grad-CAM hooks did not capture activations/gradients at layer {layer_name!r}. "
                "Ensure backbone weights are not detached from autograd."
            )

        acts = captured_acts[-1].detach().float()
        grads = captured_grads[-1].detach().float()
        if acts.ndim != 4 or grads.ndim != 4:
            raise RuntimeError(f"Expected 4D spatial tensors (1, C, h, w), got acts={acts.shape}, grads={grads.shape}.")

        # Standard Selvaraju et al. (2017) Grad-CAM: channel weights = global average of gradients.
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=1, keepdim=False)).squeeze(0)
        cam_np = cam.cpu().numpy().astype(np.float32)

        cam_min = float(cam_np.min())
        cam_max = float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_norm = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_norm = np.zeros_like(cam_np, dtype=np.float32)

        h_out, w_out = int(image_tensor.shape[2]), int(image_tensor.shape[3])
        heatmap = np.asarray(cv2.resize(cam_norm, (w_out, h_out), interpolation=cv2.INTER_LINEAR), dtype=np.float32)
        heatmap = np.clip(heatmap, 0.0, 1.0)
        logits_np = logits.detach().float().squeeze(0).cpu().numpy().astype(np.float32)
        return heatmap, logits_np, chosen_idx, layer_name
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()


def compute_gradcam_for_rgb(
    model: nn.Module,
    image_rgb: NDArray[np.uint8],
    *,
    backbone_name: str | None = None,
    metadata: NDArray[np.floating[Any]] | Tensor | None = None,
    target_class: int | None = None,
    target_layer: nn.Module | None = None,
    temperature: float = 1.0,
    device: torch.device | str | None = None,
    alpha: float = DEFAULT_GRADCAM_ALPHA,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> GradCAMResult:
    """End-to-end Grad-CAM attribution on a raw RGB uint8 image with calibrated probabilities."""
    if (
        not isinstance(image_rgb, np.ndarray)
        or image_rgb.ndim != 3
        or image_rgb.shape[2] != 3
        or image_rgb.dtype != np.uint8
    ):
        raise ValueError("image_rgb must be an (H, W, 3) uint8 RGB array.")

    resolved_backbone = backbone_name or str(getattr(model, "backbone_name", "convnext_tiny"))
    val_transform = build_transforms(
        split="val", backbone_name=resolved_backbone, aug_level="none", image_size=image_size
    )
    tensor_chw = cast(Tensor, val_transform(image=image_rgb)["image"]).unsqueeze(0)

    meta_tensor: Tensor | None = None
    if metadata is not None:
        if isinstance(metadata, Tensor):
            meta_tensor = metadata.detach().float()
        else:
            meta_tensor = torch.as_tensor(np.asarray(metadata, dtype=np.float32), dtype=torch.float32)
        if meta_tensor.ndim == 1:
            meta_tensor = meta_tensor.unsqueeze(0)

    if device is not None:
        model = model.to(torch.device(device))

    heatmap_small, logits_1d, chosen_cls, layer_name = compute_gradcam_heatmap(
        model,
        tensor_chw,
        metadata=meta_tensor,
        target_class=target_class,
        target_layer=target_layer,
    )

    orig_h, orig_w = int(image_rgb.shape[0]), int(image_rgb.shape[1])
    if heatmap_small.shape != (orig_h, orig_w):
        heatmap_full = np.asarray(
            cv2.resize(heatmap_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR),
            dtype=np.float32,
        )
        heatmap_full = np.clip(heatmap_full, 0.0, 1.0)
    else:
        heatmap_full = heatmap_small

    probs_1d = apply_temperature_scaling(logits_1d[None, :], temperature)[0].astype(np.float32)
    pred_cls = int(np.argmax(logits_1d))
    overlay = overlay_gradcam(image_rgb, heatmap_full, alpha=alpha)
    border_ratio = compute_border_focus_ratio(heatmap_full)

    return GradCAMResult(
        heatmap=heatmap_full,
        overlay_rgb=overlay,
        target_class=chosen_cls,
        target_class_name=CLASS_NAMES[chosen_cls],
        predicted_class=pred_cls,
        predicted_class_name=CLASS_NAMES[pred_cls],
        logits=logits_1d,
        probs=probs_1d,
        target_layer_name=layer_name,
        border_focus_ratio=border_ratio,
    )


def plot_gradcam_grid(
    items: Sequence[GradCAMGridItem],
    output_path: Path,
    *,
    title: str = "Lưới kiểm định Grad-CAM (Ảnh gốc vs Bản đồ chú ý)",
    ncols_pairs: int = 2,
    dpi: int = 300,
) -> Path:
    """Render paired Original | Grad-CAM tiles into a high-resolution grid figure (H5 contract for 04_error_analysis)."""
    if len(items) == 0:
        raise ValueError("items must contain at least one GradCAMGridItem.")
    if ncols_pairs < 1:
        raise ValueError(f"ncols_pairs must be >= 1, got {ncols_pairs}.")

    n_items = len(items)
    nrows = int(np.ceil(n_items / ncols_pairs))
    ncols = ncols_pairs * 2

    target = Path(output_path)
    ensure_dir(target.parent)

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.1 * nrows), dpi=dpi)
    axes_2d = np.atleast_2d(axes).reshape(nrows, ncols)

    for idx in range(nrows * ncols_pairs):
        r = idx // ncols_pairs
        c_pair = idx % ncols_pairs
        ax_orig = axes_2d[r, c_pair * 2]
        ax_cam = axes_2d[r, c_pair * 2 + 1]

        if idx >= n_items:
            ax_orig.axis("off")
            ax_cam.axis("off")
            continue

        item = items[idx]
        ax_orig.imshow(item.image_rgb)
        ax_orig.set_title(f"{item.image_id} | True: {item.true_label}", fontsize=8.6, fontweight="bold")
        ax_orig.set_xticks([])
        ax_orig.set_yticks([])

        ax_cam.imshow(item.overlay_rgb)
        is_correct = item.true_label == item.pred_label
        title_color = "#0D7A73" if is_correct else "#B91C1C"
        cam_title = f"Pred: {item.pred_label} ({item.pred_confidence:.1%})"
        if item.p_refer is not None:
            cam_title += f" | p_ref={item.p_refer:.2f}"
        ax_cam.set_title(cam_title, fontsize=8.5, fontweight="bold", color=title_color)

        footer_parts: list[str] = []
        if item.border_focus_ratio is not None:
            footer_parts.append(f"Viền 15%: {item.border_focus_ratio:.1%}")
        if item.note:
            footer_parts.append(item.note)
        if footer_parts:
            ax_cam.set_xlabel(" | ".join(footer_parts), fontsize=7.9, color="#334155")
        ax_cam.set_xticks([])
        ax_cam.set_yticks([])

    fig.suptitle(title, fontsize=11.4, fontweight="bold", y=0.995)
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(target, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return target

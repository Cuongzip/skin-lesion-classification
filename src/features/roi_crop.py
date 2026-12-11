"""Mask-guided lesion ROI cropping with morphological filtering and safe full-image fallback."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import cv2
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError

from src.config import IMAGE_SIZE, RAW_DATA_DIR
from src.data.dataset import RoiCropFn
from src.utils import format_display_path, resolve_relative_path

DEFAULT_MIN_AREA_RATIO: Final[float] = 0.03
DEFAULT_MAX_AREA_RATIO: Final[float] = 0.92
DEFAULT_PADDING_RATIO: Final[float] = 0.15
DEFAULT_MORPH_KERNEL_SIZE: Final[int] = 5
CENTER_TIE_AREA_TOLERANCE: Final[float] = 0.85


@dataclass(frozen=True)
class RoiCropConfig:
    """Configuration for mask-guided lesion ROI cropping."""

    min_area_ratio: float = DEFAULT_MIN_AREA_RATIO
    max_area_ratio: float = DEFAULT_MAX_AREA_RATIO
    padding_ratio: float = DEFAULT_PADDING_RATIO
    morph_kernel_size: int = DEFAULT_MORPH_KERNEL_SIZE
    output_size: tuple[int, int] = IMAGE_SIZE

    def __post_init__(self) -> None:
        if not (0.0 < self.min_area_ratio < self.max_area_ratio < 1.0):
            raise ValueError(
                "Area ratio thresholds must satisfy 0 < min_area_ratio < max_area_ratio < 1; "
                f"got ({self.min_area_ratio}, {self.max_area_ratio})."
            )
        if not (0.0 <= self.padding_ratio <= 0.50):
            raise ValueError(f"padding_ratio must be in [0.0, 0.50], got {self.padding_ratio}.")
        if self.morph_kernel_size < 0 or (self.morph_kernel_size > 0 and self.morph_kernel_size % 2 == 0):
            raise ValueError(f"morph_kernel_size must be 0 or a positive odd integer, got {self.morph_kernel_size}.")
        height, width = int(self.output_size[0]), int(self.output_size[1])
        if height < 1 or width < 1:
            raise ValueError(f"output_size must contain positive integers, got {self.output_size}.")


@dataclass(frozen=True)
class RoiCropResult:
    """Output RGB image and diagnostic metadata from ROI cropping."""

    image: NDArray[np.uint8]
    used_fallback: bool
    fallback_reason: str | None
    raw_area_ratio: float
    clean_area_ratio: float
    bbox: tuple[int, int, int, int]


def _validate_image_and_mask(
    image: NDArray[np.uint8], mask: NDArray[np.uint8]
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Validate RGB image and 2D mask shapes and normalize mask to binary {0, 1} uint8."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(
            "image must be a 3D RGB uint8 array of shape (H, W, 3); "
            f"got type={type(image).__name__}, shape={getattr(image, 'shape', None)}, dtype={getattr(image, 'dtype', None)}."
        )
    if image.shape[0] < 1 or image.shape[1] < 1:
        raise ValueError(f"image must be non-empty, got shape {image.shape}.")

    if not isinstance(mask, np.ndarray) or mask.ndim != 2:
        raise ValueError(
            f"mask must be a 2D array of shape (H, W); got type={type(mask).__name__}, shape={getattr(mask, 'shape', None)}."
        )
    if mask.shape != image.shape[:2]:
        raise ValueError(f"mask shape {mask.shape} does not match image spatial shape {image.shape[:2]}.")

    binary_mask = (mask > 0).astype(np.uint8)
    return image, binary_mask


def _resize_rgb(image: NDArray[np.uint8], output_size: tuple[int, int]) -> NDArray[np.uint8]:
    """Resize an RGB uint8 image to (height, width) using bilinear interpolation."""
    target_h, target_w = int(output_size[0]), int(output_size[1])
    if image.shape[0] == target_h and image.shape[1] == target_w:
        return np.ascontiguousarray(image.copy(), dtype=np.uint8)
    resized = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(resized, dtype=np.uint8)


def _select_primary_component(binary_mask: NDArray[np.uint8]) -> tuple[int, tuple[int, int, int, int]] | None:
    """Select the largest connected component, breaking near-ties in favor of the centermost lesion."""
    num_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    if num_labels <= 1:
        return None

    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max())
    if max_area <= 0:
        return None

    img_h, img_w = binary_mask.shape
    center_x = (img_w - 1) / 2.0
    center_y = (img_h - 1) / 2.0

    # Consider components within 85% of the largest area and prefer the one nearest image center.
    min_candidate_area = max(1.0, max_area * CENTER_TIE_AREA_TOLERANCE)
    best_label = 1
    best_key: tuple[float, int] | None = None
    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < min_candidate_area:
            continue
        cx = float(centroids[label_idx, 0])
        cy = float(centroids[label_idx, 1])
        dist_sq = (cx - center_x) ** 2 + (cy - center_y) ** 2
        candidate_key = (dist_sq, -area)
        if best_key is None or candidate_key < best_key:
            best_key = candidate_key
            best_label = label_idx

    x = int(stats[best_label, cv2.CC_STAT_LEFT])
    y = int(stats[best_label, cv2.CC_STAT_TOP])
    w = int(stats[best_label, cv2.CC_STAT_WIDTH])
    h = int(stats[best_label, cv2.CC_STAT_HEIGHT])
    selected_area = int(stats[best_label, cv2.CC_STAT_AREA])
    return selected_area, (x, y, x + w, y + h)


def _inspect_mask_roi(
    binary_mask: NDArray[np.uint8],
    cfg: RoiCropConfig,
) -> tuple[bool, str | None, float, float, tuple[int, int, int, int]]:
    """Inspect a binary mask and compute fallback status, ratios, and padded ROI bbox without RGB resizing."""
    img_h, img_w = binary_mask.shape
    total_pixels = float(img_h * img_w)
    full_bbox = (0, 0, img_w, img_h)

    raw_area_ratio = float(binary_mask.sum()) / total_pixels
    if raw_area_ratio <= 0.0:
        return True, "empty_mask", 0.0, 0.0, full_bbox
    if raw_area_ratio < cfg.min_area_ratio:
        return True, "raw_area_below_min", raw_area_ratio, raw_area_ratio, full_bbox
    if raw_area_ratio > cfg.max_area_ratio:
        return True, "raw_area_above_max", raw_area_ratio, raw_area_ratio, full_bbox

    cleaned_mask = binary_mask
    if cfg.morph_kernel_size >= 3:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.morph_kernel_size, cfg.morph_kernel_size))
        opened = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
        cleaned_mask = np.asarray(cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel), dtype=np.uint8)

    selected = _select_primary_component(cleaned_mask)
    if selected is None:
        return True, "empty_after_morphology", raw_area_ratio, 0.0, full_bbox

    selected_area, (x1, y1, x2, y2) = selected
    clean_area_ratio = float(selected_area) / total_pixels
    if clean_area_ratio < cfg.min_area_ratio:
        return True, "clean_area_below_min", raw_area_ratio, clean_area_ratio, full_bbox
    if clean_area_ratio > cfg.max_area_ratio:
        return True, "clean_area_above_max", raw_area_ratio, clean_area_ratio, full_bbox

    box_w = x2 - x1
    box_h = y2 - y1
    pad_x = int(round(box_w * cfg.padding_ratio))
    pad_y = int(round(box_h * cfg.padding_ratio))

    px1 = max(0, x1 - pad_x)
    py1 = max(0, y1 - pad_y)
    px2 = min(img_w, x2 + pad_x)
    py2 = min(img_h, y2 + pad_y)
    return False, None, raw_area_ratio, clean_area_ratio, (px1, py1, px2, py2)


def crop_lesion_roi_with_info(
    image: NDArray[np.uint8],
    mask: NDArray[np.uint8],
    config: RoiCropConfig | None = None,
) -> RoiCropResult:
    """Crop a padded lesion ROI from an RGB dermoscopy image or fall back safely to the full image."""
    cfg = config if config is not None else RoiCropConfig()
    rgb, binary_mask = _validate_image_and_mask(image, mask)
    used_fallback, reason, raw_ratio, clean_ratio, bbox = _inspect_mask_roi(binary_mask, cfg)
    if used_fallback:
        return RoiCropResult(
            image=_resize_rgb(rgb, cfg.output_size),
            used_fallback=True,
            fallback_reason=reason,
            raw_area_ratio=raw_ratio,
            clean_area_ratio=clean_ratio,
            bbox=bbox,
        )

    px1, py1, px2, py2 = bbox
    cropped = rgb[py1:py2, px1:px2]
    return RoiCropResult(
        image=_resize_rgb(cropped, cfg.output_size),
        used_fallback=False,
        fallback_reason=None,
        raw_area_ratio=raw_ratio,
        clean_area_ratio=clean_ratio,
        bbox=bbox,
    )


def crop_lesion_roi(
    image: NDArray[np.uint8],
    mask: NDArray[np.uint8],
    config: RoiCropConfig | None = None,
) -> NDArray[np.uint8]:
    """Crop a lesion ROI and return only the resized RGB uint8 image."""
    return crop_lesion_roi_with_info(image, mask, config=config).image


def make_roi_crop_fn(config: RoiCropConfig | None = None) -> RoiCropFn:
    """Create an ISICDataset-compatible roi_crop_fn closure bound to a validated RoiCropConfig."""
    cfg = config if config is not None else RoiCropConfig()

    def _apply_roi_crop(image: NDArray[np.uint8], mask: NDArray[np.uint8]) -> NDArray[np.uint8]:
        return crop_lesion_roi(image, mask, config=cfg)

    return _apply_roi_crop


def audit_roi_fallback_rates(
    labels_df: pd.DataFrame,
    *,
    raw_dir: Path = RAW_DATA_DIR,
    splits: Sequence[str] = ("train", "val"),
    config: RoiCropConfig | None = None,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Measure per-image ROI cropping fallback behavior across selected splits without touching RGB pixels."""
    cfg = config if config is not None else RoiCropConfig()
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}.")
    required_cols = {"image", "label", "split", "mask_path"}
    missing_cols = sorted(required_cols - set(labels_df.columns))
    if missing_cols:
        raise ValueError(f"labels_df missing required columns for ROI audit: {missing_cols}")

    selected_splits = tuple(splits)
    if not selected_splits:
        raise ValueError("splits must be a non-empty sequence.")
    subset = labels_df.loc[labels_df["split"].isin(selected_splits)].reset_index(drop=True)
    if subset.empty:
        raise ValueError(f"No rows found for splits={selected_splits}.")

    resolved_root = Path(raw_dir).resolve()
    items: list[tuple[str, str, str, Path]] = []
    for row in subset.itertuples(index=False):
        image_id = str(row.image)
        mask_rel = str(row.mask_path).strip()
        mask_path = resolve_relative_path(mask_rel, root=resolved_root)
        items.append((image_id, str(row.label), str(row.split), mask_path))

    def _audit_one(item: tuple[str, str, str, Path]) -> dict[str, object]:
        image_id, label, split, mask_path = item
        display_path = format_display_path(mask_path, root=resolved_root)
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing mask for image_id={image_id!r} at '{display_path}'.")
        try:
            with Image.open(mask_path) as mask_img:
                mask_arr = np.asarray(mask_img.convert("L"), dtype=np.uint8)
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            raise ValueError(f"Failed to read mask for image_id={image_id!r} at '{display_path}': {exc}") from exc

        binary_mask = (mask_arr > 0).astype(np.uint8)
        used_fallback, reason, raw_ratio, clean_ratio, _bbox = _inspect_mask_roi(binary_mask, cfg)
        return {
            "image": image_id,
            "label": label,
            "split": split,
            "raw_area_ratio": round(raw_ratio, 6),
            "clean_area_ratio": round(clean_ratio, 6),
            "used_fallback": used_fallback,
            "fallback_reason": reason or "cropped_roi",
        }

    if max_workers == 1 or len(items) < 64:
        records = [_audit_one(item) for item in items]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            records = list(executor.map(_audit_one, items))

    return pd.DataFrame(records)

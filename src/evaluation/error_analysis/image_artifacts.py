"""Leaf dermoscopy image artifact metrics, evaluation mask sanitization, and Grad-CAM overlap helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from src.config import IMAGE_SIZE
from src.utils import resolve_relative_path


@dataclass(frozen=True)
class ImageArtifactCues:
    """Quantitative dermoscopy image and ground-truth mask quality cues."""

    mask_area_ratio: float
    border_touch_ratio: float
    dark_corner_ratio: float
    hair_score: float
    ruler_score: float
    glare_score: float
    blur_laplacian_var: float
    ink_marker_score: float


def _detect_dark_vignette_mask(image_rgb: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Detect border-connected circular dark lens vignette without touching dark central lesions."""
    h, w = image_rgb.shape[:2]
    max_ch = np.max(image_rgb, axis=2)
    dark_seed = (max_ch < 45).astype(np.uint8)
    _num_labels, lbls = cv2.connectedComponents(dark_seed, connectivity=8)
    border_labels = (
        set(np.unique(lbls[0, :]))
        | set(np.unique(lbls[-1, :]))
        | set(np.unique(lbls[:, 0]))
        | set(np.unique(lbls[:, -1]))
    )
    border_labels.discard(0)
    if not border_labels:
        return np.zeros((h, w), dtype=np.uint8)

    vignette = np.isin(lbls, list(border_labels)).astype(np.uint8)
    # Include the narrow anti-aliased lens-rim transition touching the border-connected dark frame.
    k_rim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    near_vig = cv2.dilate(vignette, k_rim, iterations=1)
    vignette = np.where((near_vig > 0) & (max_ch < 85), 1, vignette).astype(np.uint8)
    k_pad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return np.asarray(cv2.dilate(vignette, k_pad, iterations=1), dtype=np.uint8)


def _fast_masked_blur(
    field: NDArray[np.float32],
    weight: NDArray[np.float32],
    *,
    sigma: float = 32.0,
) -> NDArray[np.float32]:
    """Normalized Gaussian convolution at 1/4 scale for fast radial illumination detrending."""
    h, w = field.shape
    sh, sw = max(16, h // 4), max(16, w // 4)
    f_small = cv2.resize(field * weight, (sw, sh), interpolation=cv2.INTER_AREA)
    w_small = cv2.resize(weight, (sw, sh), interpolation=cv2.INTER_AREA)
    s_sig = max(2.0, sigma / 4.0)
    num = cv2.GaussianBlur(f_small, (0, 0), s_sig)
    den = np.maximum(cv2.GaussianBlur(w_small, (0, 0), s_sig), 1e-4)
    return np.asarray(cv2.resize(num / den, (w, h), interpolation=cv2.INTER_LINEAR), dtype=np.float32)


def _resegment_interior_lesion(
    image_rgb: NDArray[np.uint8],
    valid_aperture: NDArray[np.uint8],
) -> NDArray[np.uint8]:
    """Recover the primary interior lesion mask inside the bright non-vignette aperture."""
    h, w = image_rgb.shape[:2]
    total = float(h * w)
    dist_ap = cv2.distanceTransform(valid_aperture, cv2.DIST_L2, 5)
    max_d = float(dist_ap.max())
    if max_d < 5.0:
        return np.zeros((h, w), dtype=np.uint8)

    rim_margin = min(9.0, max(3.0, 0.09 * max_d))
    inner_ap = (dist_ap >= rim_margin).astype(np.uint8)
    if int(inner_ap.sum()) < int(0.05 * total):
        inner_ap = valid_aperture

    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    ink_px = (hsv[:, :, 0] >= 105) & (hsv[:, :, 0] <= 165) & (hsv[:, :, 1] >= 65) & (hsv[:, :, 2] >= 35)
    glare_px = (hsv[:, :, 2] > 235) & (hsv[:, :, 1] < 35)
    valid_bool = (inner_ap > 0) & (~ink_px) & (~glare_px)
    if int(valid_bool.sum()) < int(0.03 * total):
        valid_bool = inner_ap > 0

    lab = cv2.cvtColor(cv2.GaussianBlur(image_rgb, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
    w_ap = valid_bool.astype(np.float32)
    bg_l = _fast_masked_blur(lab[:, :, 0], w_ap, sigma=32.0)
    bg_a = _fast_masked_blur(lab[:, :, 1], w_ap, sigma=32.0)
    bg_b = _fast_masked_blur(lab[:, :, 2], w_ap, sigma=32.0)

    l_vals = lab[:, :, 0][valid_bool]
    bright_skin = valid_bool & (lab[:, :, 0] >= float(np.percentile(l_vals, 55)))
    if int(bright_skin.sum()) < 25:
        bright_skin = valid_bool
    g_l = float(np.median(lab[:, :, 0][bright_skin]))
    g_a = float(np.median(lab[:, :, 1][bright_skin]))
    g_b = float(np.median(lab[:, :, 2][bright_skin]))

    local_score = np.hypot(
        np.maximum(bg_l - lab[:, :, 0], 0.0),
        1.2 * np.hypot(lab[:, :, 1] - bg_a, lab[:, :, 2] - bg_b),
    )
    global_score = np.hypot(
        np.maximum(g_l - lab[:, :, 0], 0.0),
        1.2 * np.hypot(lab[:, :, 1] - g_a, lab[:, :, 2] - g_b),
    )

    bh, bw = max(2, int(round(h * 0.06))), max(2, int(round(w * 0.06)))
    frame_in = np.zeros((h, w), dtype=bool)
    frame_in[bh : h - bh, bw : w - bw] = True
    cand_bool = valid_bool & frame_in
    if int(cand_bool.sum()) < int(0.03 * total):
        cand_bool = valid_bool

    score = np.where(cand_bool, 0.65 * local_score + 0.35 * global_score, 0.0)
    vals = score[cand_bool]
    if vals.size == 0 or float(vals.max() - vals.min()) < 1e-4:
        return np.zeros((h, w), dtype=np.uint8)

    lo, hi = float(np.percentile(vals, 8)), float(np.percentile(vals, 93))
    if hi - lo < 1e-4:
        lo, hi = float(vals.min()), float(vals.max())
    u8 = np.clip((score - lo) / max(hi - lo, 1e-4) * 255.0, 0, 255).astype(np.uint8)
    otsu_thr, _ = cv2.threshold(u8[cand_bool], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(int(round(otsu_thr * 0.80)), 25)
    seg = ((u8 >= thr) & cand_bool).astype(np.uint8)

    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    seg = np.asarray(cv2.morphologyEx(seg, cv2.MORPH_OPEN, k5), dtype=np.uint8)
    # Close slightly wider gaps to bridge specular glare holes inside pigmented lesions.
    seg = np.asarray(cv2.morphologyEx(seg, cv2.MORPH_CLOSE, k9), dtype=np.uint8)

    nl, lbls, stats, centroids = cv2.connectedComponentsWithStats(seg, connectivity=8)
    if nl <= 1:
        return seg
    ys, xs = np.where(inner_ap > 0)
    acx, acy = float(xs.mean()), float(ys.mean())
    best_lbl = 0
    best_val = -1.0
    for k in range(1, nl):
        area = float(stats[k, cv2.CC_STAT_AREA])
        if area < 0.008 * total:
            continue
        dr = np.hypot(float(centroids[k, 0]) - acx, float(centroids[k, 1]) - acy) / max(max_d, 1.0)
        val = area * np.exp(-2.0 * dr)
        if val > best_val:
            best_val = val
            best_lbl = k
    if best_lbl == 0:
        best_lbl = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1

    out = np.asarray(lbls == best_lbl, dtype=np.uint8)
    cnts, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(out, dtype=np.uint8)
    cv2.drawContours(filled, cnts, -1, 1, thickness=cv2.FILLED)
    return np.asarray(filled, dtype=np.uint8)


def sanitize_evaluation_lesion_mask(
    image_rgb: NDArray[np.uint8],
    raw_mask: NDArray[np.uint8],
) -> NDArray[np.uint8]:
    """Strip dark lens-vignette artifacts from evaluation masks and recover degenerate interior lesions."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
        raise ValueError(f"Expected (H, W, 3) uint8 RGB image, got shape={image_rgb.shape}, dtype={image_rgb.dtype}.")
    mask_u8 = (np.asarray(raw_mask) > 0).astype(np.uint8)
    if mask_u8.shape != image_rgb.shape[:2]:
        raise ValueError(f"mask shape {mask_u8.shape} does not match image shape {image_rgb.shape[:2]}.")

    h, w = image_rgb.shape[:2]
    total = float(h * w)
    vignette = _detect_dark_vignette_mask(image_rgb)
    valid_ap = (1 - vignette).astype(np.uint8)
    vig_ratio = float(vignette.sum()) / total
    raw_sum = float(mask_u8.sum())
    raw_ratio = raw_sum / total

    # Keep valid non-vignette masks untouched so clean dark central lesions retain exact IoU = 1.0.
    if vig_ratio < 0.005:
        if 0.01 <= raw_ratio <= 0.92:
            return mask_u8
        reseg = _resegment_interior_lesion(image_rgb, np.ones((h, w), dtype=np.uint8))
        return reseg if float(reseg.sum()) / total >= 0.01 else mask_u8

    cleaned = (mask_u8 & valid_ap).astype(np.uint8)
    clean_sum = float(cleaned.sum())
    removed_frac = (raw_sum - clean_sum) / max(raw_sum, 1.0)
    clean_ratio = clean_sum / total
    ap_area = max(float(valid_ap.sum()), 1.0)
    ap_fill = clean_sum / ap_area

    if clean_ratio < 0.01 or ap_fill > 0.90 or (removed_frac >= 0.45 and clean_ratio < 0.04):
        reseg = _resegment_interior_lesion(image_rgb, valid_ap)
        if float(reseg.sum()) / total >= 0.01:
            return reseg
    if removed_frac > 0.05:
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        opened = np.asarray(cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, k5), dtype=np.uint8)
        if float(opened.sum()) / total >= 0.01 and float(opened.sum()) / ap_area <= 0.90:
            return opened
        reseg = _resegment_interior_lesion(image_rgb, valid_ap)
        if float(reseg.sum()) / total >= 0.01:
            return reseg
    return mask_u8


def compute_image_artifact_cues(
    image_rgb: NDArray[np.uint8],
    binary_mask: NDArray[np.uint8],
    *,
    sanitize_mask: bool = True,
) -> ImageArtifactCues:
    """Measure quantitative lesion-size, border, dark-corner, hair, ruler, glare, blur, and ink cues."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
        raise ValueError(f"Expected (H, W, 3) uint8 RGB image, got shape={image_rgb.shape}, dtype={image_rgb.dtype}.")
    mask_u8 = (np.asarray(binary_mask) > 0).astype(np.uint8)
    if mask_u8.shape != image_rgb.shape[:2]:
        raise ValueError(f"mask shape {mask_u8.shape} does not match image shape {image_rgb.shape[:2]}.")
    if sanitize_mask:
        mask_u8 = sanitize_evaluation_lesion_mask(image_rgb, mask_u8)

    h, w = image_rgb.shape[:2]
    total_px = float(h * w)
    mask_sum = float(mask_u8.sum())
    mask_area_ratio = mask_sum / total_px

    # Fraction of lesion mask located inside the outer 10% frame band.
    bh10 = max(1, int(round(h * 0.10)))
    bw10 = max(1, int(round(w * 0.10)))
    inner10 = float(mask_u8[bh10 : h - bh10, bw10 : w - bw10].sum())
    border_touch_ratio = (mask_sum - inner10) / mask_sum if mask_sum > 0.0 else 0.0

    # Circular black dermatoscope vignetting concentrated in the outer 15% frame ring.
    bh15 = max(1, int(round(h * 0.15)))
    bw15 = max(1, int(round(w * 0.15)))
    ring_mask = np.ones((h, w), dtype=bool)
    ring_mask[bh15 : h - bh15, bw15 : w - bw15] = False
    dark_px = np.max(image_rgb, axis=2) < 28
    dark_corner_ratio = float(np.mean(dark_px[ring_mask]))

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    hair_score = float(np.mean(blackhat > 22))

    # Straight high-contrast linear ticks/borders capture millimeter rulers and lens markers.
    bh_bin = ((blackhat > 26) & (~(dark_px & ring_mask))).astype(np.uint8) * 255
    lines = cv2.HoughLinesP(bh_bin, rho=1.0, theta=np.pi / 180.0, threshold=22, minLineLength=18, maxLineGap=3)
    ruler_px = 0.0
    if lines is not None and len(lines) > 0:
        for x1, y1, x2, y2 in np.asarray(lines, dtype=np.float64).reshape(-1, 4):
            ruler_px += float(np.hypot(x2 - x1, y2 - y1))
    ruler_score = float(np.clip(ruler_px / (2.0 * (h + w)), 0.0, 1.0))

    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    glare_score = float(np.mean((hsv[:, :, 2] > 235) & (hsv[:, :, 1] < 35)))
    blur_laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Purple/blue surgical skin markings outside the lesion occupy HSV hue [105, 165].
    ink_mask = (
        (hsv[:, :, 0] >= 105) & (hsv[:, :, 0] <= 165) & (hsv[:, :, 1] >= 65) & (hsv[:, :, 2] >= 35) & (mask_u8 == 0)
    )
    ink_marker_score = float(np.mean(ink_mask))

    return ImageArtifactCues(
        mask_area_ratio=round(mask_area_ratio, 6),
        border_touch_ratio=round(float(np.clip(border_touch_ratio, 0.0, 1.0)), 6),
        dark_corner_ratio=round(dark_corner_ratio, 6),
        hair_score=round(hair_score, 6),
        ruler_score=round(ruler_score, 6),
        glare_score=round(glare_score, 6),
        blur_laplacian_var=round(blur_laplacian_var, 2),
        ink_marker_score=round(ink_marker_score, 6),
    )


def compute_gradcam_lesion_overlap(
    heatmap: NDArray[np.floating[Any]],
    binary_mask: NDArray[np.uint8],
    *,
    dilation_px: int = 11,
    image_rgb: NDArray[np.uint8] | None = None,
) -> float:
    """Measure fraction of positive Grad-CAM attribution inside lesion + perilesional border."""
    hm = np.maximum(np.asarray(heatmap, dtype=np.float64), 0.0)
    mask_u8 = (np.asarray(binary_mask) > 0).astype(np.uint8)
    if image_rgb is not None:
        mask_u8 = sanitize_evaluation_lesion_mask(image_rgb, mask_u8)
    if hm.shape != mask_u8.shape:
        mask_u8 = np.asarray(
            cv2.resize(mask_u8, (hm.shape[1], hm.shape[0]), interpolation=cv2.INTER_NEAREST),
            dtype=np.uint8,
        )
    total_mass = float(hm.sum())
    if total_mass <= 1e-12 or int(mask_u8.sum()) == 0:
        return 0.0

    if dilation_px >= 3:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_px, dilation_px))
        perilesional = cv2.dilate(mask_u8, kernel, iterations=1)
    else:
        perilesional = mask_u8
    lesion_mass = float(hm[perilesional > 0].sum())
    return float(np.clip(lesion_mass / total_mass, 0.0, 1.0))


def crop_mask_to_bbox(
    binary_mask: NDArray[np.uint8],
    bbox: tuple[int, int, int, int],
    output_size: tuple[int, int] = IMAGE_SIZE,
) -> NDArray[np.uint8]:
    """Crop and nearest-resize a ground-truth lesion mask to match an ROI bounding box."""
    x1, y1, x2, y2 = bbox
    cropped = binary_mask[y1:y2, x1:x2]
    if cropped.size == 0:
        cropped = binary_mask
    resized = cv2.resize(cropped, (output_size[1], output_size[0]), interpolation=cv2.INTER_NEAREST)
    return np.asarray((resized > 0).astype(np.uint8), dtype=np.uint8)


def resolve_raw_asset_path(relative_path: str | Path, *, raw_dir: Path) -> Path:
    """Resolve raw image/mask paths strictly inside raw_dir or its linked images/masks subdir."""
    if isinstance(relative_path, str) and not relative_path.strip():
        raise ValueError("Expected a non-empty relative path.")
    candidate = Path(relative_path)
    if candidate.is_absolute() or candidate.drive or candidate.root or ".." in candidate.parts:
        raise ValueError(f"Expected a safe path relative to {raw_dir}, got: {candidate}")
    try:
        return resolve_relative_path(candidate, root=raw_dir)
    except ValueError:
        if len(candidate.parts) >= 2 and candidate.parts[0] in {"images", "masks"}:
            subdir = raw_dir / candidate.parts[0]
            if subdir.exists():
                return resolve_relative_path(Path(*candidate.parts[1:]), root=subdir)
        raise


_crop_mask_to_bbox = crop_mask_to_bbox
_resolve_raw_asset_path = resolve_raw_asset_path

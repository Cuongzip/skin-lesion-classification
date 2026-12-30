"""Offline unit tests for mask-guided ROI cropping, fallback boundaries, and ISICDataset integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.data.dataset import ISICDataset
from src.features.roi_crop import (
    RoiCropConfig,
    audit_roi_fallback_rates,
    crop_lesion_roi,
    crop_lesion_roi_with_info,
    make_roi_crop_fn,
)


def _make_patterned_rgb(height: int = 224, width: int = 224) -> np.ndarray:
    """Create a deterministic RGB image with distinct colors for background and lesion region."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :, 2] = 40  # Dark blue background.
    return img


def test_roi_crop_config_validation() -> None:
    cfg = RoiCropConfig(min_area_ratio=0.03, max_area_ratio=0.92, padding_ratio=0.15, morph_kernel_size=5)
    assert cfg.output_size == (224, 224)

    with pytest.raises(ValueError, match="Area ratio"):
        RoiCropConfig(min_area_ratio=0.95, max_area_ratio=0.92)
    with pytest.raises(ValueError, match="padding_ratio"):
        RoiCropConfig(padding_ratio=-0.05)
    with pytest.raises(ValueError, match="morph_kernel_size"):
        RoiCropConfig(morph_kernel_size=4)
    with pytest.raises(ValueError, match="output_size"):
        RoiCropConfig(output_size=(0, 224))


def test_roi_crop_empty_too_small_and_too_large_masks_trigger_fallback() -> None:
    img = _make_patterned_rgb()
    img[5:20, 5:20, 0] = 220

    # 1. Empty mask -> fallback.
    empty_mask = np.zeros((224, 224), dtype=np.uint8)
    res_empty = crop_lesion_roi_with_info(img, empty_mask)
    assert res_empty.used_fallback is True
    assert res_empty.fallback_reason == "empty_mask"
    assert np.array_equal(res_empty.image, img)

    # 2. Mask area < 3% (~1.0% = 22x22 pixels out of 50176) -> fallback.
    small_mask = np.zeros((224, 224), dtype=np.uint8)
    small_mask[100:122, 100:122] = 255
    res_small = crop_lesion_roi_with_info(img, small_mask)
    assert res_small.used_fallback is True
    assert res_small.fallback_reason == "raw_area_below_min"
    assert res_small.raw_area_ratio < 0.03
    assert np.array_equal(res_small.image, img)

    # 3. Mask area > 92% (~96.5%) -> fallback.
    huge_mask = np.zeros((224, 224), dtype=np.uint8)
    huge_mask[2:222, 2:222] = 1
    res_huge = crop_lesion_roi_with_info(img, huge_mask)
    assert res_huge.used_fallback is True
    assert res_huge.fallback_reason == "raw_area_above_max"
    assert res_huge.raw_area_ratio > 0.92
    assert np.array_equal(res_huge.image, img)


def test_roi_crop_normal_lesion_applies_padding_and_zooms_in() -> None:
    img = _make_patterned_rgb()
    # Bright red lesion in [80:140, 80:140] (60x60 = 3600 px ~ 7.17% area).
    img[80:140, 80:140, 0] = 250
    img[80:140, 80:140, 2] = 0

    mask = np.zeros((224, 224), dtype=np.uint8)
    mask[80:140, 80:140] = 1

    cfg = RoiCropConfig(padding_ratio=0.15, morph_kernel_size=5)
    res = crop_lesion_roi_with_info(img, mask, config=cfg)

    assert res.used_fallback is False
    assert res.fallback_reason is None
    assert res.image.shape == (224, 224, 3)
    assert res.image.dtype == np.uint8
    # Padding 15% of 60 px = 9 px -> bbox [71, 71, 149, 149].
    assert res.bbox == (71, 71, 149, 149)
    # Zoomed ROI should contain a far higher red-channel mean than the full image.
    assert float(res.image[:, :, 0].mean()) > float(img[:, :, 0].mean()) * 4.0


def test_roi_crop_keeps_largest_or_centermost_component_and_clamps_border_padding() -> None:
    img = _make_patterned_rgb()
    # Two components: small corner noise + large lesion touching top-left edge.
    mask = np.zeros((224, 224), dtype=np.uint8)
    mask[0:60, 0:60] = 255  # 3600 px touching (0, 0).
    mask[190:215, 190:215] = 255  # 625 px noise artifact.

    res_large = crop_lesion_roi_with_info(img, mask, config=RoiCropConfig(padding_ratio=0.15))
    assert res_large.used_fallback is False
    assert res_large.bbox[0] == 0 and res_large.bbox[1] == 0
    assert res_large.bbox[2] == 69 and res_large.bbox[3] == 69

    # Two identical components: one centered, one near corner -> prefer centermost.
    mask_tie = np.zeros((224, 224), dtype=np.uint8)
    mask_tie[82:142, 82:142] = 1  # Centered 60x60.
    mask_tie[5:65, 5:65] = 1  # Off-center 60x60.
    res_tie = crop_lesion_roi_with_info(img, mask_tie, config=RoiCropConfig(padding_ratio=0.15))
    assert res_tie.used_fallback is False
    assert res_tie.bbox == (73, 73, 151, 151)


def test_roi_crop_thin_noise_eroded_by_morphology_falls_back_cleanly() -> None:
    img = _make_patterned_rgb()
    # Scatter 1-pixel horizontal lines summing to >3% raw area but destroyed by 5x5 opening.
    mask = np.zeros((224, 224), dtype=np.uint8)
    mask[::12, :] = 1  # 19 rows * 224 = 4256 px (~8.5% raw area), thickness 1 px.

    res = crop_lesion_roi_with_info(img, mask, config=RoiCropConfig(morph_kernel_size=5))
    assert res.used_fallback is True
    assert res.fallback_reason == "empty_after_morphology"
    assert np.array_equal(res.image, img)


def test_roi_crop_validation_errors() -> None:
    img = _make_patterned_rgb()
    mask = np.zeros((224, 224), dtype=np.uint8)

    with pytest.raises(ValueError, match="3D RGB uint8"):
        crop_lesion_roi(img.astype(np.float32), mask)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mask shape"):
        crop_lesion_roi(img, np.zeros((100, 100), dtype=np.uint8))


def test_make_roi_crop_fn_integrates_with_isic_dataset_and_audit(tmp_path: Path) -> None:
    img_dir = tmp_path / "images" / "val" / "MEL"
    mask_dir = tmp_path / "masks" / "val" / "MEL"
    img_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)

    rgb_valid = _make_patterned_rgb()
    rgb_valid[70:150, 70:150, 0] = 240
    mask_valid = np.zeros((224, 224), dtype=np.uint8)
    mask_valid[70:150, 70:150] = 255

    rgb_tiny = _make_patterned_rgb()
    mask_tiny = np.zeros((224, 224), dtype=np.uint8)
    mask_tiny[100:110, 100:110] = 255  # < 3%.

    Image.fromarray(rgb_valid).save(img_dir / "ISIC_0001.jpg")
    Image.fromarray(mask_valid).save(mask_dir / "ISIC_0001.png")
    Image.fromarray(rgb_tiny).save(img_dir / "ISIC_0002.jpg")
    Image.fromarray(mask_tiny).save(mask_dir / "ISIC_0002.png")

    df = pd.DataFrame(
        {
            "image": ["ISIC_0001", "ISIC_0002"],
            "label": ["MEL", "MEL"],
            "split": ["val", "val"],
            "image_path": ["images/val/MEL/ISIC_0001.jpg", "images/val/MEL/ISIC_0002.jpg"],
            "mask_path": ["masks/val/MEL/ISIC_0001.png", "masks/val/MEL/ISIC_0002.png"],
        }
    )

    roi_fn = make_roi_crop_fn(RoiCropConfig(padding_ratio=0.15))
    ds = ISICDataset(df, split="val", raw_dir=tmp_path, roi_crop_fn=roi_fn)
    sample0 = ds[0]
    sample1 = ds[1]
    assert sample0["image"].shape == (3, 224, 224)
    assert sample1["image"].shape == (3, 224, 224)
    assert sample0["image_id"] == "ISIC_0001"

    audit_df = audit_roi_fallback_rates(df, raw_dir=tmp_path, splits=("val",))
    assert len(audit_df) == 2
    assert list(audit_df["used_fallback"]) == [False, True]
    assert list(audit_df["fallback_reason"]) == ["cropped_roi", "raw_area_below_min"]

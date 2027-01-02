"""Unit tests for the ISIC 2019 320x320 lossless dataset builder, verifier, swapper, and ZIP packer."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import config
from src.data import build_isic320_raw as builder


def _make_jpeg_bytes(
    rgb: np.ndarray,
    *,
    exif_orientation: int | None = None,
    quality: int = 95,
) -> bytes:
    buf = io.BytesIO()
    img = Image.fromarray(rgb, mode="RGB")
    if exif_orientation is not None:
        exif = img.getexif()
        exif[274] = exif_orientation
        img.save(buf, format="JPEG", quality=quality, exif=exif.tobytes())
    else:
        img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _make_synthetic_lesion_rgb(
    height: int = 400,
    width: int = 500,
    *,
    with_vignette: bool = False,
    with_pale_center: bool = False,
) -> np.ndarray:
    rgb = np.full((height, width, 3), (220, 195, 180), dtype=np.uint8)
    cy, cx = height // 2, width // 2
    yy, xx = np.ogrid[:height, :width]
    lesion = ((yy - cy) ** 2) / (85.0**2) + ((xx - cx) ** 2) / (105.0**2) <= 1.0
    rgb[lesion] = (75, 45, 35)
    if with_pale_center:
        inner = ((yy - cy) ** 2) / (25.0**2) + ((xx - cx) ** 2) / (25.0**2) <= 1.0
        rgb[inner] = (210, 185, 170)
    if with_vignette:
        aperture = ((yy - cy) ** 2) + ((xx - cx) ** 2) <= (min(height, width) * 0.48) ** 2
        rgb[~aperture] = (0, 0, 0)
    return rgb


def _create_mini_source(
    tmp_path: Path,
    *,
    lesion_ids: tuple[str, str, str] = ("HAM_1", "HAM_2", ""),
) -> tuple[Path, Path, Path, Path]:
    specs = [
        ("ISIC_0001_downsampled", "MEL", "train", lesion_ids[0], "65", "male", "posterior torso"),
        ("ISIC_0002", "NV", "val", lesion_ids[1], "30", "female", "lower extremity"),
        ("ISIC_0003", "BCC", "test", lesion_ids[2], "", "", ""),
    ]
    rows = []
    zip_path = tmp_path / "ISIC_2019_Training_Input.zip"
    with zipfile.ZipFile(zip_path, mode="w") as zf:
        zf.writestr("ISIC_2019_Training_Input/ATTRIBUTION.txt", "ISIC attribution test")
        zf.writestr("ISIC_2019_Training_Input/LICENSE.txt", "CC BY-NC 4.0 test")
        for idx, (img_id, label, split, lesion_id, age, sex, site) in enumerate(specs):
            rgb = _make_synthetic_lesion_rgb(with_vignette=(idx == 0))
            zf.writestr(f"ISIC_2019_Training_Input/{img_id}.jpg", _make_jpeg_bytes(rgb))
            rows.append(
                {
                    "image": img_id,
                    "label": label,
                    "split": split,
                    "image_path": f"images/{split}/{label}/{img_id}.jpg",
                    "mask_path": f"masks/{split}/{label}/{img_id}.png",
                    "lesion_id": lesion_id,
                    "age_approx": age,
                    "sex": sex,
                    "anatom_site_general": site,
                }
            )

    ledger_csv = tmp_path / "ledger_labels.csv"
    pd.DataFrame(rows, columns=list(config.LABELS_COLUMNS)).to_csv(ledger_csv, index=False)

    meta_rows = [
        {
            "image": r["image"],
            "age_approx": r["age_approx"],
            "anatom_site_general": r["anatom_site_general"],
            "lesion_id": r["lesion_id"],
            "sex": r["sex"],
        }
        for r in rows
    ]
    meta_csv = tmp_path / "ISIC_2019_Training_Metadata.csv"
    pd.DataFrame(meta_rows).to_csv(meta_csv, index=False)

    gt_rows = []
    for r in rows:
        item: dict[str, object] = {"image": r["image"], "UNK": 0.0}
        for cls in config.CLASS_NAMES:
            item[cls] = 1.0 if cls == r["label"] else 0.0
        gt_rows.append(item)
    gt_csv = tmp_path / "ISIC_2019_Training_GroundTruth.csv"
    pd.DataFrame(gt_rows).to_csv(gt_csv, index=False)
    return zip_path, ledger_csv, meta_csv, gt_csv


def test_validate_safe_image_id_and_zip_member_traversal() -> None:
    assert builder.validate_safe_image_id("ISIC_0000123_downsampled") == "ISIC_0000123_downsampled"
    for bad_id in ("", "   ", "../evil", "a/b", "a\\b", "C:evil", "a.jpg", "bad\x00id"):
        with pytest.raises(ValueError, match="Unsafe"):
            builder.validate_safe_image_id(bad_id)

    assert builder.validate_zip_member_path("ISIC_2019_Training_Input/ISIC_0000001.jpg").name == "ISIC_0000001.jpg"
    for bad_member in ("", "/etc/passwd", "C:/foo.jpg", "a/../b.jpg", "a\\b.jpg", "dir/./file.jpg", "a\x00.jpg"):
        with pytest.raises(ValueError):
            builder.validate_zip_member_path(bad_member)


def test_build_ordered_zip_member_map_rejects_duplicates_and_collisions(tmp_path: Path) -> None:
    dup_zip = tmp_path / "dup.zip"
    with zipfile.ZipFile(dup_zip, mode="w") as zf:
        zf.writestr("a/ISIC_0001.jpg", b"x")
        zf.writestr("b/ISIC_0001.jpg", b"y")
    with pytest.raises(ValueError, match="Duplicate image stems"):
        builder.build_ordered_zip_member_map(dup_zip, ["ISIC_0001"])

    coll_zip = tmp_path / "coll.zip"
    with zipfile.ZipFile(coll_zip, mode="w") as zf:
        zf.writestr("a/ISIC_0001.jpg", b"x")
        zf.writestr("a/ISIC_0001_downsampled.jpg", b"y")
    with pytest.raises(ValueError, match="collisions"):
        builder.build_ordered_zip_member_map(coll_zip, ["ISIC_0001", "ISIC_0001_downsampled"])


def test_resize_rgb_bytes_applies_exif_transpose_and_lossless_png_roundtrip() -> None:
    # Asymmetric red top stripe rotated 90 deg CW in pixel buffer with EXIF orientation 6 (or 8).
    base = np.full((320, 400, 3), 20, dtype=np.uint8)
    base[:, :80] = (250, 10, 10)  # Left stripe becomes top stripe after EXIF transpose(6).
    raw_bytes = _make_jpeg_bytes(base, exif_orientation=6, quality=98)

    resized, rotated = builder.resize_rgb_bytes(raw_bytes, target_size=(320, 320))
    assert rotated is True
    assert resized.shape == (320, 320, 3)
    assert resized.dtype == np.uint8
    # Top band must hold the red stripe after orientation correction.
    assert float(resized[:40, :, 0].mean()) > float(resized[-40:, :, 0].mean()) + 150.0

    encoded = builder.encode_lossless_png(resized, compression=6)
    decoded_bgr = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded_bgr is not None
    decoded_rgb = cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB)
    assert np.array_equal(decoded_rgb, resized)


def test_generate_pseudo_mask_excludes_vignette_fills_hole_and_does_not_mutate_rgb() -> None:
    rgb = _make_synthetic_lesion_rgb(320, 320, with_vignette=True, with_pale_center=True)
    rgb_copy = rgb.copy()

    mask = builder.generate_pseudo_mask_u8(rgb)
    assert np.array_equal(rgb, rgb_copy)
    assert mask.shape == (320, 320)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask).tolist()).issubset({0, 255})

    # Optical black corners must stay background (0), while lesion center must be filled (255).
    assert int(mask[:12, :12].max()) == 0
    assert int(mask[:12, -12:].max()) == 0
    assert int(mask[-12:, :12].max()) == 0
    assert int(mask[-12:, -12:].max()) == 0
    assert int(mask[160, 160]) == 255

    flat_rgb = np.full((320, 320, 3), 120, dtype=np.uint8)
    flat_mask = builder.generate_pseudo_mask_u8(flat_rgb)
    assert set(np.unique(flat_mask).tolist()).issubset({0, 255})


def test_build_verify_preview_pack_and_swap_end_to_end_synthetic(tmp_path: Path) -> None:
    zip_path, ledger_csv, meta_csv, gt_csv = _create_mini_source(tmp_path)
    expected_splits = {"train": 1, "val": 1, "test": 1}
    expected_classes = {cls: (1 if cls in {"MEL", "NV", "BCC"} else 0) for cls in config.CLASS_NAMES}

    staging = tmp_path / "staging_320"
    active_raw = tmp_path / "data" / "raw"
    active_raw.mkdir(parents=True)
    (active_raw / "legacy_marker.txt").write_text("old 224", encoding="utf-8")
    backup = tmp_path / "backup_224"

    manifest = builder.build_isic320_staging(
        zip_path=zip_path,
        ledger_csv=ledger_csv,
        staging_dir=staging,
        active_raw_dir=active_raw,
        official_train_metadata_csv=meta_csv,
        official_train_groundtruth_csv=gt_csv,
        max_workers=2,
        expected_total=3,
        expected_splits=expected_splits,
        expected_classes=expected_classes,
        estimate_gib=0.01,
        min_free_gib_after=0.01,
    )
    assert manifest["total_rows"] == 3
    assert manifest["dataset_format"] == config.RAW_DATASET_FORMAT_ISIC_320
    assert (staging / "ATTRIBUTION.txt").is_file()
    assert (staging / "LICENSE.txt").is_file()
    assert (staging / "README.md").is_file()
    assert (staging / "labels.csv").is_file()

    # Exact age formatting ("65", not "65.0") and column order must be preserved.
    built_labels = pd.read_csv(staging / "labels.csv", dtype=str, keep_default_na=False)
    assert tuple(built_labels.columns) == config.LABELS_COLUMNS
    assert built_labels.loc[0, "age_approx"] == "65"
    assert built_labels.loc[0, "image_path"] == "images/train/MEL/ISIC_0001_downsampled.png"

    report = builder.verify_raw_320_dir(
        staging,
        ledger_csv=ledger_csv,
        official_train_metadata_csv=meta_csv,
        official_train_groundtruth_csv=gt_csv,
        zip_path=zip_path,
        expected_total=3,
        expected_splits=expected_splits,
        expected_classes=expected_classes,
        train_pixel_sample_per_class=1,
        max_workers=2,
    )
    assert report["train_pixel_parity_checked"] == 1
    assert report["train_max_rgb_diff"] == 0
    assert report["train_max_mask_diff"] == 0

    # Non-binary mask pixels and stray JPG files must fail verification.
    bad_mask_path = staging / "masks/train/MEL/ISIC_0001_downsampled.png"
    orig_mask_bytes = bad_mask_path.read_bytes()
    Image.new("L", (320, 320), color=128).save(bad_mask_path, format="PNG")
    with pytest.raises(RuntimeError, match="Non-binary mask"):
        builder.verify_raw_320_dir(
            staging,
            expected_total=3,
            expected_splits=expected_splits,
            expected_classes=expected_classes,
            max_workers=2,
        )
    bad_mask_path.write_bytes(orig_mask_bytes)

    stray_jpg = staging / "images/train/MEL/leftover.jpg"
    stray_jpg.write_bytes(b"224")
    with pytest.raises(RuntimeError, match="Orphan or missing files"):
        builder.verify_raw_320_dir(
            staging,
            expected_total=3,
            expected_splits=expected_splits,
            expected_classes=expected_classes,
            max_workers=2,
        )
    stray_jpg.unlink()

    swap_res = builder.swap_raw_safely(staging, active_raw, backup_dir=backup)
    assert swap_res["backup"] == str(backup)
    assert (backup / "legacy_marker.txt").is_file()
    assert (active_raw / "build_manifest.json").is_file()
    assert not staging.exists()

    # Refusing to overwrite an existing backup directory.
    staging2 = tmp_path / "staging_second"
    staging2.mkdir()
    (staging2 / "labels.csv").write_text("x", encoding="utf-8")
    (staging2 / config.RAW_BUILD_MANIFEST_NAME).write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="backup"):
        builder.swap_raw_safely(staging2, active_raw, backup_dir=backup)

    # Preview writes only outside raw_dir.
    previews = builder.generate_train_previews(active_raw, tmp_path / "previews", n_per_class=1, seed=42)
    assert previews["grid"].is_file()
    assert previews["histogram"].is_file()

    # Pack local ZIP with ZIP_STORED for PNGs, excluding stray files in root, verifying hashes and no-overwrite.
    (active_raw / "secrets.env").write_text("DO_NOT_PACK", encoding="utf-8")
    out_zip = tmp_path / "raw_isic2019_320.zip"
    zip_info = builder.pack_raw_zip(active_raw, out_zip, min_free_gib_after=0.01)
    assert zip_info["crc_passed"] is True
    assert zip_info["image_entries"] == 3
    assert zip_info["mask_entries"] == 3
    assert zip_info["sha256"] == hashlib.sha256(out_zip.read_bytes()).hexdigest()
    assert zip_info["md5"] == hashlib.md5(out_zip.read_bytes()).hexdigest()

    with zipfile.ZipFile(out_zip, mode="r") as zf:
        names = zf.namelist()
        assert "raw/secrets.env" not in names
        assert "raw/labels.csv" in names
        assert "raw/ATTRIBUTION.txt" in names
        png_infos = [i for i in zf.infolist() if i.filename.endswith(".png")]
        assert all(i.compress_type == zipfile.ZIP_STORED for i in png_infos)

    with pytest.raises(FileExistsError, match="existing ZIP"):
        builder.pack_raw_zip(active_raw, out_zip, min_free_gib_after=0.01)


def test_swap_raw_safely_rolls_back_when_staging_rename_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "labels.csv").write_text("new", encoding="utf-8")
    (staging / config.RAW_BUILD_MANIFEST_NAME).write_text(
        json.dumps({"dataset_format": config.RAW_DATASET_FORMAT_ISIC_320}), encoding="utf-8"
    )
    target = tmp_path / "raw"
    target.mkdir()
    (target / "labels.csv").write_text("old", encoding="utf-8")
    backup = tmp_path / "backup"

    real_rename = builder.os.rename
    calls = 0

    def _flaky_rename(src: Path, dst: Path) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("Simulated promotion failure")
        real_rename(src, dst)

    monkeypatch.setattr(builder.os, "rename", _flaky_rename)
    with pytest.raises(OSError, match="promotion failure"):
        builder.swap_raw_safely(staging, target, backup_dir=backup)

    assert (target / "labels.csv").read_text(encoding="utf-8") == "old"
    assert not backup.exists()
    assert staging.exists()

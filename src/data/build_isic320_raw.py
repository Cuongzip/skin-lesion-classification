"""Build, verify, preview, swap, and pack the lossless ISIC 2019 320x320 raw dataset."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import re
import shutil
import time
import zipfile
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Final

import cv2
import matplotlib
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from PIL import Image, ImageOps, UnidentifiedImageError

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import (
    CLASS_NAMES,
    DEFAULT_SEED,
    EXPECTED_CLASS_COUNTS,
    EXPECTED_SPLIT_COUNTS,
    EXPECTED_TOTAL_IMAGES,
    FORBIDDEN_LESION_PLACEHOLDERS,
    LABELS_COLUMNS,
    RAW_BUILD_MANIFEST_NAME,
    RAW_DATA_DIR,
    RAW_DATASET_FORMAT_ISIC_320,
    RAW_IMAGE_EXT,
    RAW_IMAGE_SIZE,
    SPLIT_NAMES,
)
from src.data.leakage_check import assign_cluster_ids, verify_zero_leakage
from src.io_utils import save_json_atomically
from src.utils import ensure_dir, get_logger, seed_everything

logger = get_logger("src.data.build_isic320_raw")

SAFE_IMAGE_ID_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
DOWNSAMPLED_SUFFIX_PATTERN: Final[re.Pattern[str]] = re.compile(r"_downsampled$")

DEFAULT_PNG_COMPRESSION: Final[int] = 6
DEFAULT_MIN_FREE_GIB_FLOOR: Final[float] = 1.5
ESTIMATED_RAW_320_PNG_GIB: Final[float] = 3.4

# Automatic pseudo-mask defaults selected strictly on stratified train samples (50/class).
MASK_GAUSSIAN_KERNEL: Final[tuple[int, int]] = (5, 5)
MASK_VIGNETTE_GRAY_THRESHOLD: Final[int] = 35
MASK_VIGNETTE_MAX_RGB_MARGIN: Final[int] = 10
MASK_VIGNETTE_DILATE_KERNEL: Final[int] = 9
MASK_MIN_VALID_RATIO: Final[float] = 0.05
MASK_MORPH_KERNEL: Final[int] = 7
MASK_MORPH_ITERATIONS: Final[int] = 2
MASK_CENTER_TIE_AREA_TOLERANCE: Final[float] = 0.85

ROI_FALLBACK_LOW_RATIO: Final[float] = 0.03
ROI_FALLBACK_HIGH_RATIO: Final[float] = 0.92

MASK_ALGO_VERSION: Final[str] = "otsu_vignette35_dilate9_closeopen7x2_lcc85_holefill_v1"
RESIZE_ALGO_NAME: Final[str] = "pil_exif_transpose_rgb_cv2_inter_area_full_frame_no_pad_no_crop"
OFFICIAL_LICENSE_FILENAMES: Final[tuple[str, ...]] = ("ATTRIBUTION.txt", "LICENSE.txt")
ALLOWED_ROOT_FILES_IN_ZIP: Final[tuple[str, ...]] = (
    "labels.csv",
    "README.md",
    RAW_BUILD_MANIFEST_NAME,
    *OFFICIAL_LICENSE_FILENAMES,
)
DEFAULT_OFFICIAL_CACHE_DIR: Final[Path] = Path.home() / ".cache" / "isic2019_official"
DEFAULT_RAW_ZIP_NAME: Final[str] = "raw_isic2019_320.zip"
RAW_README_TEMPLATE: Final[str] = """# Bộ dữ liệu ISIC 2019 gốc 320x320 và pseudo-mask tự động

Thư mục này chứa 25.331 cặp ảnh soi da RGB 320x320 lossless PNG và mặt nạ nhị phân 0/255 kích thước 320x320, giữ nguyên phân hoạch chống rò rỉ theo tổn thương gốc từ Kaggle (`train = 20.308`, `val = 2.448`, `test = 2.575`).

## Cấu trúc tệp

- `images/<split>/<class>/<image>.png`: ảnh soi da gốc từ `ISIC_2019_Training_Input.zip`, xoay EXIF, chuyển RGB và thu phóng toàn khung về 320x320 bằng `cv2.INTER_AREA`, không padding, không crop, không CLAHE, không xóa lông.
- `masks/<split>/<class>/<image>.png`: mặt nạ nhị phân `L` (chỉ giá trị `0` và `255`) tạo tự động từ bản sao xám của từng ảnh RGB 320x320.
- `labels.csv`: đúng 9 cột và giữ nguyên thứ tự dòng của bảng phân hoạch gốc (`image,label,split,image_path,mask_path,lesion_id,age_approx,sex,anatom_site_general`).
- `build_manifest.json`: thông số tái tạo, thống kê số lượng, cảnh báo mặt nạ và dấu vân tay phân hoạch.
- `ATTRIBUTION.txt`, `LICENSE.txt`: thông tin nguồn và giấy phép trích từ gói ISIC 2019 chính thức.

## Thuật toán pseudo-mask và giới hạn

Mặt nạ trong `masks/` là pseudo-mask tự động chưa có bác sĩ da liễu gán nhãn. Quy trình xử lý trên bản sao ảnh riêng gồm: chuyển xám, làm mờ Gauss 5x5, loại viền đen ống soi nối cạnh ảnh (`gray <= 35`, `max(RGB) <= 45`, giãn elip 9x9, giữ bảo vệ tối thiểu 5% diện tích hợp lệ), phân ngưỡng Otsu vùng tối trên vùng hợp lệ, đóng và mở hình thái học elip 7x7 (2 lượt mỗi bước), xóa lại vùng viền, giữ thành phần liên thông 8 hướng lớn nhất (ưu tiên gần tâm trong biên 85% diện tích) và lấp lỗ kín bên trong.

Một số ảnh vẫn có thể bắt bóng tối sát rìa ống soi, miếng dán màu hoặc bỏ sót tổn thương ít sắc tố. Pipeline cắt ROI giữ quy tắc quay về ảnh đủ khung khi diện tích mặt nạ dưới 3% hoặc trên 92%.

## Giấy phép và trích dẫn

Dữ liệu tuân theo giấy phép CC BY-NC 4.0 cho mục đích học thuật phi thương mại, kèm ghi công ISIC 2019 Challenge, HAM10000 (`10.1038/sdata.2018.161`), BCN20000 (`arXiv:1908.02288`) và MSK (`arXiv:1710.05006`). Thông tin nguồn phân hoạch được kế thừa từ bộ Kaggle `sudarsan007r/isic-2019-preprocessed-leakage-free-split`.
"""


@dataclass(frozen=True)
class Raw320Stats:
    """Aggregate statistics captured while building or verifying the 320x320 dataset."""

    total_rows: int
    split_counts: dict[str, int]
    class_counts: dict[str, int]
    missing_counts: dict[str, int]
    unique_non_null_lesions: int
    rgb_total_bytes: int
    mask_total_bytes: int
    exif_rotated_count: int
    mask_warnings_by_split: dict[str, dict[str, Any]]
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary metrics into a plain mapping."""
        return asdict(self)


def strip_downsampled_suffix(image_id: str) -> str:
    """Remove a trailing '_downsampled' suffix from an ISIC image identifier."""
    return DOWNSAMPLED_SUFFIX_PATTERN.sub("", str(image_id).strip())


def validate_safe_image_id(image_id: str) -> str:
    """Ensure image_id is a strict single path token free of traversal characters."""
    cleaned = str(image_id).strip()
    if not cleaned or not SAFE_IMAGE_ID_PATTERN.fullmatch(cleaned):
        raise ValueError(f"Unsafe or empty image ID: {image_id!r}")
    return cleaned


def validate_zip_member_path(member_name: str) -> PurePosixPath:
    """Validate a ZIP member path against traversal, absolute paths, and drive prefixes."""
    if not member_name or "\x00" in member_name or ":" in member_name:
        raise ValueError(f"Unsafe ZIP member path: {member_name!r}")
    if member_name.startswith(("/", "\\")) or "\\" in member_name:
        raise ValueError(f"Non-POSIX or rooted ZIP member path: {member_name!r}")
    raw_segments = member_name.split("/")
    if any(part in ("", ".", "..") for part in raw_segments):
        raise ValueError(f"Traversal segment in ZIP member path: {member_name!r}")
    pure = PurePosixPath(member_name)
    if pure.is_absolute():
        raise ValueError(f"Absolute ZIP member path: {member_name!r}")
    return pure


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    return ((info.external_attr >> 16) & 0o170000) == 0o120000


def _is_filesystem_link_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    isjunction = getattr(path, "is_junction", None)
    return bool(callable(isjunction) and isjunction())


def _paths_overlap(path_a: Path, path_b: Path) -> bool:
    ra = path_a.resolve()
    rb = path_b.resolve()
    return ra == rb or ra.is_relative_to(rb) or rb.is_relative_to(ra)


def check_disk_free_gib(path: Path, *, min_free_gib: float = DEFAULT_MIN_FREE_GIB_FLOOR) -> float:
    """Return free GiB on the volume holding path and fail if below min_free_gib."""
    probe = path if path.exists() else (path.parent if path.parent.exists() else Path(path.anchor or "."))
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    free_gib = float(usage.free) / float(1024**3)
    if free_gib < float(min_free_gib):
        raise RuntimeError(
            f"Insufficient free disk space on volume for {path.name}: "
            f"{free_gib:.2f} GiB free, required >= {min_free_gib:.2f} GiB."
        )
    return free_gib


def compute_file_hashes(path: Path) -> dict[str, str]:
    """Compute SHA-256 and MD5 hex digests with streaming 1 MiB reads."""
    sha256 = hashlib.sha256()
    md5 = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            sha256.update(chunk)
            md5.update(chunk)
    return {"sha256": sha256.hexdigest(), "md5": md5.hexdigest()}


def compute_partition_fingerprint(df: pd.DataFrame) -> str:
    """Hash ordered (image, label, split) tuples to detect any partition drift."""
    hasher = hashlib.sha256()
    for img_id, label, split in zip(
        df["image"].astype(str).tolist(),
        df["label"].astype(str).tolist(),
        df["split"].astype(str).tolist(),
        strict=True,
    ):
        hasher.update(f"{split}|{label}|{img_id}\n".encode())
    return hasher.hexdigest()


def _detect_border_vignette(gray_blur: NDArray[np.uint8], rgb: NDArray[np.uint8]) -> NDArray[np.bool_]:
    """Find near-black dermatoscope optical border regions connected to image edges."""
    dark = (
        (gray_blur <= MASK_VIGNETTE_GRAY_THRESHOLD)
        & (rgb.max(axis=2) <= MASK_VIGNETTE_GRAY_THRESHOLD + MASK_VIGNETTE_MAX_RGB_MARGIN)
    ).astype(np.uint8)
    num_labels, labels, _stats, _centroids = cv2.connectedComponentsWithStats(dark, connectivity=8)
    if num_labels <= 1:
        return np.zeros(gray_blur.shape, dtype=bool)
    edge_labels = set(np.unique(labels[0, :]).tolist())
    edge_labels.update(np.unique(labels[-1, :]).tolist())
    edge_labels.update(np.unique(labels[:, 0]).tolist())
    edge_labels.update(np.unique(labels[:, -1]).tolist())
    edge_labels.discard(0)
    if not edge_labels:
        return np.zeros(gray_blur.shape, dtype=bool)
    return np.asarray(np.isin(labels, list(edge_labels)), dtype=bool)


def generate_pseudo_mask_u8(rgb_image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Generate a binary 0/255 automatic pseudo-mask from a separate copy of an RGB image."""
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3 or rgb_image.dtype != np.uint8:
        raise ValueError(f"Expected (H, W, 3) uint8 RGB image, got {rgb_image.shape} {rgb_image.dtype}.")
    if rgb_image.shape[0] < 1 or rgb_image.shape[1] < 1:
        raise ValueError(f"Expected non-empty RGB image, got shape {rgb_image.shape}.")

    # Grayscale conversion allocates a separate buffer so input RGB pixels are never mutated.
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    blur = np.asarray(cv2.GaussianBlur(gray, MASK_GAUSSIAN_KERNEL, 0), dtype=np.uint8)

    vignette = _detect_border_vignette(blur, rgb_image)
    if vignette.any():
        dilate_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (MASK_VIGNETTE_DILATE_KERNEL, MASK_VIGNETTE_DILATE_KERNEL)
        )
        vig_dilated = cv2.dilate(vignette.astype(np.uint8), dilate_kernel) > 0
    else:
        vig_dilated = vignette

    min_valid_pixels = int(MASK_MIN_VALID_RATIO * blur.size)
    valid = ~vig_dilated
    apply_vig_exclusion = True
    if int(valid.sum()) < min_valid_pixels:
        vig_dilated = vignette
        valid = ~vig_dilated
    if int(valid.sum()) < min_valid_pixels:
        apply_vig_exclusion = False
        _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        valid_pixels = blur[valid].reshape(-1, 1)
        otsu_t, _ = cv2.threshold(valid_pixels, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        thresh = np.zeros_like(blur, dtype=np.uint8)
        thresh[(blur <= otsu_t) & valid] = 255

    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MASK_MORPH_KERNEL, MASK_MORPH_KERNEL))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, morph_kernel, iterations=MASK_MORPH_ITERATIONS)
    opened = np.asarray(
        cv2.morphologyEx(closed, cv2.MORPH_OPEN, morph_kernel, iterations=MASK_MORPH_ITERATIONS),
        dtype=np.uint8,
    )
    if apply_vig_exclusion and vig_dilated.any():
        # Clear border ring again after closing so lesions near the edge cannot merge the rim back.
        opened[vig_dilated] = 0

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(opened, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(opened, dtype=np.uint8)

    max_area = int(stats[1:, cv2.CC_STAT_AREA].max())
    if max_area <= 0:
        return np.zeros_like(opened, dtype=np.uint8)

    center_x = (opened.shape[1] - 1) / 2.0
    center_y = (opened.shape[0] - 1) / 2.0
    min_candidate_area = max(1.0, max_area * MASK_CENTER_TIE_AREA_TOLERANCE)

    best_label = 1
    best_key: tuple[float, int] | None = None
    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < min_candidate_area:
            continue
        dist_sq = (float(centroids[label_idx, 0]) - center_x) ** 2 + (float(centroids[label_idx, 1]) - center_y) ** 2
        candidate_key = (dist_sq, -area)
        if best_key is None or candidate_key < best_key:
            best_key = candidate_key
            best_label = label_idx

    out = np.zeros_like(opened, dtype=np.uint8)
    out[labels == best_label] = 255

    contours, _hierarchy = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(out, contours, -1, (255,), thickness=cv2.FILLED)
    return out


def resize_rgb_bytes(
    raw_bytes: bytes,
    target_size: tuple[int, int] = RAW_IMAGE_SIZE,
) -> tuple[NDArray[np.uint8], bool]:
    """Decode image bytes, apply EXIF orientation, convert to RGB, and resize full frame with INTER_AREA."""
    target_h, target_w = int(target_size[0]), int(target_size[1])
    if target_h < 1 or target_w < 1:
        raise ValueError(f"target_size must contain positive integers, got {target_size}.")

    with Image.open(io.BytesIO(raw_bytes)) as img:
        exif = img.getexif()
        orientation = int(exif.get(274, 1)) if exif else 1
        exif_rotated = orientation != 1
        oriented = ImageOps.exif_transpose(img)
        rgb = np.asarray(oriented.convert("RGB"), dtype=np.uint8)

    if rgb.shape[0] == target_h and rgb.shape[1] == target_w:
        return np.ascontiguousarray(rgb.copy(), dtype=np.uint8), exif_rotated
    resized = np.asarray(cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA), dtype=np.uint8)
    return np.ascontiguousarray(resized, dtype=np.uint8), exif_rotated


def encode_lossless_png(image_array: NDArray[np.uint8], *, compression: int = DEFAULT_PNG_COMPRESSION) -> bytes:
    """Encode an RGB (H, W, 3) or grayscale (H, W) uint8 array as lossless PNG bytes."""
    if not (0 <= compression <= 9):
        raise ValueError(f"PNG compression must be in [0, 9], got {compression}.")
    if image_array.ndim == 3 and image_array.shape[2] == 3:
        payload = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
    elif image_array.ndim == 2:
        payload = image_array
    else:
        raise ValueError(f"Unsupported image shape for PNG encoding: {image_array.shape}.")

    ok, buf = cv2.imencode(".png", payload, [cv2.IMWRITE_PNG_COMPRESSION, int(compression)])
    if not ok:
        raise RuntimeError("OpenCV failed to encode lossless PNG buffer.")
    return buf.tobytes()


def load_partition_ledger(
    ledger_csv: Path,
    *,
    official_train_metadata_csv: Path | None = None,
    official_train_groundtruth_csv: Path | None = None,
    expected_total: int | None = EXPECTED_TOTAL_IMAGES,
    expected_splits: Mapping[str, int] | None = EXPECTED_SPLIT_COUNTS,
    expected_classes: Mapping[str, int] | None = EXPECTED_CLASS_COUNTS,
) -> pd.DataFrame:
    """Load the 9-column partition ledger preserving exact row order and cell formatting."""
    ledger_path = Path(ledger_csv)
    if not ledger_path.is_file():
        raise FileNotFoundError(f"Missing partition ledger CSV: {ledger_path}")

    # Read as strings first so age formatting (e.g. "75") and blank cells survive intact.
    raw_df = pd.read_csv(ledger_path, dtype=str, keep_default_na=False)
    if tuple(raw_df.columns) != LABELS_COLUMNS:
        raise ValueError(f"Ledger columns mismatch: expected {LABELS_COLUMNS}, got {tuple(raw_df.columns)}")
    if expected_total is not None and len(raw_df) != expected_total:
        raise ValueError(f"Ledger row count mismatch: expected {expected_total}, got {len(raw_df)}")

    for col in ("image", "label", "split", "image_path", "mask_path"):
        if (raw_df[col].str.strip() == "").any():
            raise ValueError(f"Ledger column '{col}' contains empty values.")

    image_ids = raw_df["image"].map(validate_safe_image_id)
    if not image_ids.is_unique:
        raise ValueError(f"Ledger contains {int(image_ids.duplicated().sum())} duplicate image IDs.")

    stripped_ids = image_ids.map(strip_downsampled_suffix)
    if len(stripped_ids) != int(stripped_ids.nunique()):
        raise ValueError("Stripping '_downsampled' caused image ID collisions in ledger.")

    raw_df = raw_df.copy()
    raw_df["image"] = image_ids
    raw_df["label"] = raw_df["label"].str.strip()
    raw_df["split"] = raw_df["split"].str.strip()

    # Validate zero lesion leakage using NA-aware view without altering string formatting in raw_df.
    audit_df = raw_df.replace({"": pd.NA})
    verify_zero_leakage(audit_df, expected_splits=expected_splits)

    if expected_classes is not None:
        actual_classes = {cls: int((raw_df["label"] == cls).sum()) for cls in CLASS_NAMES}
        if actual_classes != dict(expected_classes):
            raise ValueError(f"Ledger class counts mismatch: expected {dict(expected_classes)}, got {actual_classes}")

    for split_name in SPLIT_NAMES:
        vals = raw_df.loc[raw_df["split"] == split_name, "lesion_id"].str.strip()
        bad = sorted({v for v in vals if v and v.lower() in FORBIDDEN_LESION_PLACEHOLDERS})
        if bad:
            raise ValueError(f"Forbidden placeholder lesion_id in '{split_name}': {bad[:5]}")

    if official_train_metadata_csv is not None:
        _verify_against_official_metadata(raw_df, Path(official_train_metadata_csv))
    if official_train_groundtruth_csv is not None:
        _verify_against_official_groundtruth(raw_df, Path(official_train_groundtruth_csv))

    raw_df["image_path"] = "images/" + raw_df["split"] + "/" + raw_df["label"] + "/" + raw_df["image"] + RAW_IMAGE_EXT
    raw_df["mask_path"] = "masks/" + raw_df["split"] + "/" + raw_df["label"] + "/" + raw_df["image"] + ".png"
    return raw_df


def _verify_against_official_metadata(ledger_df: pd.DataFrame, metadata_csv: Path) -> None:
    if not metadata_csv.is_file():
        raise FileNotFoundError(f"Missing official training metadata CSV: {metadata_csv}")
    meta_df = pd.read_csv(metadata_csv, dtype=str, keep_default_na=False)
    required = {"image", "lesion_id", "age_approx", "sex", "anatom_site_general"}
    missing = sorted(required - set(meta_df.columns))
    if missing:
        raise ValueError(f"Official metadata CSV missing columns: {missing}")

    ledger_ids = set(ledger_df["image"].tolist())
    meta_ids = meta_df["image"].str.strip()
    if len(meta_ids) != int(meta_ids.nunique()):
        raise ValueError("Official metadata CSV contains duplicate image IDs.")
    meta_stripped = meta_ids.map(strip_downsampled_suffix)
    if len(meta_stripped) != int(meta_stripped.nunique()):
        raise ValueError("Stripping '_downsampled' caused collisions in official metadata CSV.")
    if set(meta_ids.tolist()) != ledger_ids:
        raise ValueError("Ledger image IDs do not match official training metadata CSV 1-to-1.")

    merged = ledger_df[["image", "lesion_id", "age_approx", "sex", "anatom_site_general"]].merge(
        meta_df.assign(image=meta_ids)[["image", "lesion_id", "age_approx", "sex", "anatom_site_general"]],
        on="image",
        suffixes=("_ledger", "_official"),
        how="inner",
    )
    for col in ("lesion_id", "age_approx", "sex", "anatom_site_general"):
        if col == "age_approx":
            a = pd.to_numeric(merged[f"{col}_ledger"].replace("", pd.NA), errors="coerce")
            b = pd.to_numeric(merged[f"{col}_official"].replace("", pd.NA), errors="coerce")
            mismatch = int(((a.isna() != b.isna()) | (a.notna() & b.notna() & (a != b))).sum())
        else:
            a_s = merged[f"{col}_ledger"].str.strip()
            b_s = merged[f"{col}_official"].str.strip()
            mismatch = int((a_s != b_s).sum())
        if mismatch > 0:
            raise ValueError(f"Column '{col}' differs from official metadata in {mismatch} rows.")


def _verify_against_official_groundtruth(ledger_df: pd.DataFrame, gt_csv: Path) -> None:
    if not gt_csv.is_file():
        raise FileNotFoundError(f"Missing official training ground-truth CSV: {gt_csv}")
    gt_df = pd.read_csv(gt_csv, keep_default_na=False, na_values=[""])
    if "image" not in gt_df.columns:
        raise ValueError("Official ground-truth CSV missing 'image' column.")
    label_cols = [c for c in gt_df.columns if c != "image"]
    missing_classes = sorted(set(CLASS_NAMES) - set(label_cols))
    if missing_classes:
        raise ValueError(f"Official ground-truth CSV missing class columns: {missing_classes}")

    gt_ids = gt_df["image"].astype(str).str.strip()
    if len(gt_ids) != int(gt_ids.nunique()):
        raise ValueError("Official ground-truth CSV contains duplicate image IDs.")
    gt_stripped = gt_ids.map(strip_downsampled_suffix)
    if len(gt_stripped) != int(gt_stripped.nunique()):
        raise ValueError("Stripping '_downsampled' caused collisions in official ground-truth CSV.")
    if set(gt_ids.tolist()) != set(ledger_df["image"].tolist()):
        raise ValueError("Ledger image IDs do not match official training ground-truth CSV 1-to-1.")

    if "UNK" in gt_df.columns and int((gt_df["UNK"] > 0).sum()) > 0:
        raise ValueError("Official ground-truth CSV contains non-zero UNK rows.")
    row_sums = gt_df[label_cols].sum(axis=1)
    if int((row_sums != 1.0).sum()) > 0:
        raise ValueError("Official ground-truth CSV contains non-one-hot label rows.")

    gt_map = dict(zip(gt_ids.tolist(), gt_df[label_cols].idxmax(axis=1).tolist(), strict=True))
    mismatches = int((ledger_df["image"].map(gt_map) != ledger_df["label"]).sum())
    if mismatches > 0:
        raise ValueError(f"Found {mismatches} label mismatches between ledger and official ground truth.")


def build_ordered_zip_member_map(
    zip_path: Path,
    expected_image_ids: Sequence[str],
) -> tuple[list[tuple[str, str]], dict[str, str]]:
    """Map image IDs 1-to-1 to safe ZIP members ordered by header_offset for sequential reads."""
    archive = Path(zip_path).resolve()
    if not archive.is_file():
        raise FileNotFoundError(f"Missing official ISIC ZIP archive: {archive}")

    expected_set = {validate_safe_image_id(img_id) for img_id in expected_image_ids}
    if len(expected_set) != len(expected_image_ids):
        raise ValueError("expected_image_ids contains duplicate identifiers.")

    found_images: dict[str, tuple[int, str]] = {}
    license_members: dict[str, str] = {}
    duplicate_stems: list[str] = []

    with zipfile.ZipFile(archive, mode="r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            if _is_zip_symlink(info):
                raise ValueError(f"ZIP archive contains unsafe symlink entry: {info.filename!r}")
            pure = validate_zip_member_path(info.filename)
            suffix = pure.suffix.lower()
            if pure.name in OFFICIAL_LICENSE_FILENAMES:
                if pure.name in license_members:
                    raise ValueError(f"Duplicate license metadata entry in ZIP: {pure.name}")
                license_members[pure.name] = info.filename
                continue
            if suffix not in (".jpg", ".jpeg"):
                continue

            stem = validate_safe_image_id(pure.stem)
            if stem in found_images:
                duplicate_stems.append(stem)
                continue
            found_images[stem] = (int(info.header_offset), info.filename)

    if duplicate_stems:
        raise ValueError(f"Duplicate image stems inside ZIP archive: {duplicate_stems[:5]}")

    missing = sorted(expected_set - set(found_images))
    if missing:
        raise ValueError(f"ZIP archive missing {len(missing)} expected image IDs (sample: {missing[:5]}).")

    stripped = {strip_downsampled_suffix(img_id) for img_id in expected_set}
    if len(stripped) != len(expected_set):
        raise ValueError("Stripping '_downsampled' caused collisions across mapped ZIP IDs.")

    ordered = sorted(
        [(found_images[img_id][0], img_id, found_images[img_id][1]) for img_id in expected_set],
        key=lambda item: item[0],
    )
    return [(img_id, member) for _offset, img_id, member in ordered], license_members


def _summarize_mask_warnings(area_ratios_by_split: Mapping[str, list[float]]) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for split_name in SPLIT_NAMES:
        vals = area_ratios_by_split.get(split_name, [])
        if not vals:
            summary[split_name] = {
                "count": 0,
                "empty_count": 0,
                "lt_3pct_count": 0,
                "lt_3pct_pct": 0.0,
                "gt_92pct_count": 0,
                "gt_92pct_pct": 0.0,
                "fallback_count": 0,
                "fallback_pct": 0.0,
                "p10_pct": 0.0,
                "median_pct": 0.0,
                "p90_pct": 0.0,
            }
            continue
        arr = np.asarray(vals, dtype=np.float64)
        empty = int((arr == 0.0).sum())
        lt3 = int((arr < ROI_FALLBACK_LOW_RATIO).sum())
        gt92 = int((arr > ROI_FALLBACK_HIGH_RATIO).sum())
        fb = lt3 + gt92
        n = len(arr)
        summary[split_name] = {
            "count": n,
            "empty_count": empty,
            "lt_3pct_count": lt3,
            "lt_3pct_pct": round(100.0 * lt3 / n, 2),
            "gt_92pct_count": gt92,
            "gt_92pct_pct": round(100.0 * gt92 / n, 2),
            "fallback_count": fb,
            "fallback_pct": round(100.0 * fb / n, 2),
            "p10_pct": round(float(np.percentile(arr * 100.0, 10)), 2),
            "median_pct": round(float(np.median(arr * 100.0)), 2),
            "p90_pct": round(float(np.percentile(arr * 100.0, 90)), 2),
        }
    return summary


def _process_and_write_one(
    raw_bytes: bytes,
    img_out_path: Path,
    mask_out_path: Path,
    *,
    split: str,
    target_size: tuple[int, int],
    png_compression: int,
) -> tuple[str, float, int, int, bool]:
    rgb320, exif_rotated = resize_rgb_bytes(raw_bytes, target_size=target_size)
    mask320 = generate_pseudo_mask_u8(rgb320)
    mask_area_ratio = float((mask320 > 0).mean())

    rgb_png = encode_lossless_png(rgb320, compression=png_compression)
    mask_png = encode_lossless_png(mask320, compression=png_compression)

    img_out_path.write_bytes(rgb_png)
    mask_out_path.write_bytes(mask_png)
    return split, mask_area_ratio, len(rgb_png), len(mask_png), exif_rotated


def build_isic320_staging(
    *,
    zip_path: Path,
    ledger_csv: Path,
    staging_dir: Path,
    active_raw_dir: Path = RAW_DATA_DIR,
    official_train_metadata_csv: Path | None = None,
    official_train_groundtruth_csv: Path | None = None,
    target_size: tuple[int, int] = RAW_IMAGE_SIZE,
    png_compression: int = DEFAULT_PNG_COMPRESSION,
    max_workers: int = 6,
    expected_total: int | None = EXPECTED_TOTAL_IMAGES,
    expected_splits: Mapping[str, int] | None = EXPECTED_SPLIT_COUNTS,
    expected_classes: Mapping[str, int] | None = EXPECTED_CLASS_COUNTS,
    min_free_gib_after: float = DEFAULT_MIN_FREE_GIB_FLOOR,
    estimate_gib: float = ESTIMATED_RAW_320_PNG_GIB,
) -> dict[str, Any]:
    """Stream official ISIC ZIP sequentially into a fresh staging directory as lossless 320x320 PNGs."""
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}.")

    staging = Path(staging_dir)
    if _paths_overlap(staging, Path(active_raw_dir)):
        raise ValueError("staging_dir must be separate from active raw directory.")
    if staging.exists() and any(staging.iterdir()):
        raise FileExistsError(f"Refusing to write into non-empty staging directory: {staging}")

    check_disk_free_gib(staging, min_free_gib=estimate_gib + min_free_gib_after)

    start_time = time.perf_counter()
    ledger_df = load_partition_ledger(
        ledger_csv,
        official_train_metadata_csv=official_train_metadata_csv,
        official_train_groundtruth_csv=official_train_groundtruth_csv,
        expected_total=expected_total,
        expected_splits=expected_splits,
        expected_classes=expected_classes,
    )
    ordered_members, license_members = build_ordered_zip_member_map(zip_path, ledger_df["image"].tolist())

    row_lookup = {
        str(row.image): (str(row.split), str(row.label), str(row.image_path), str(row.mask_path))
        for row in ledger_df.itertuples(index=False)
    }

    ensure_dir(staging)
    for split_name in SPLIT_NAMES:
        for cls_name in CLASS_NAMES:
            ensure_dir(staging / "images" / split_name / cls_name)
            ensure_dir(staging / "masks" / split_name / cls_name)

    area_ratios_by_split: dict[str, list[float]] = {s: [] for s in SPLIT_NAMES}
    rgb_total_bytes = 0
    mask_total_bytes = 0
    exif_rotated_count = 0
    max_pending = max_workers * 4
    pending: deque[concurrent.futures.Future[tuple[str, float, int, int, bool]]] = deque()
    completed = 0

    def _drain_one(fut: concurrent.futures.Future[tuple[str, float, int, int, bool]]) -> None:
        nonlocal rgb_total_bytes, mask_total_bytes, exif_rotated_count, completed
        split_name, ratio, rgb_len, mask_len, rotated = fut.result()
        area_ratios_by_split[split_name].append(ratio)
        rgb_total_bytes += rgb_len
        mask_total_bytes += mask_len
        if rotated:
            exif_rotated_count += 1
        completed += 1
        if completed % 5000 == 0 or completed == len(ordered_members):
            logger.info(
                "Converted %d / %d images (RGB %.2f GiB, mask %.3f GiB).",
                completed,
                len(ordered_members),
                rgb_total_bytes / (1024**3),
                mask_total_bytes / (1024**3),
            )

    archive = Path(zip_path).resolve()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
    try:
        with zipfile.ZipFile(archive, mode="r") as zf:
            for license_name, member_name in sorted(license_members.items()):
                (staging / license_name).write_bytes(zf.read(member_name))

            for img_id, member_name in ordered_members:
                split_name, _label, img_rel, mask_rel = row_lookup[img_id]
                raw_bytes = zf.read(member_name)
                fut = pool.submit(
                    _process_and_write_one,
                    raw_bytes,
                    staging / img_rel,
                    staging / mask_rel,
                    split=split_name,
                    target_size=target_size,
                    png_compression=png_compression,
                )
                pending.append(fut)
                if len(pending) >= max_pending:
                    _drain_one(pending.popleft())

        while pending:
            _drain_one(pending.popleft())
    except Exception:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    # Write README and labels.csv last so incomplete runs never look complete.
    (staging / "README.md").write_text(RAW_README_TEMPLATE, encoding="utf-8")
    labels_dst = staging / "labels.csv"
    labels_tmp = staging / ".labels.csv.tmp"
    ledger_df.to_csv(labels_tmp, index=False, lineterminator="\n")
    os.replace(labels_tmp, labels_dst)

    labels_hashes = compute_file_hashes(labels_dst)
    audit_df = ledger_df.replace({"": pd.NA})
    clusters = assign_cluster_ids(audit_df)
    split_counts = {s: int((ledger_df["split"] == s).sum()) for s in SPLIT_NAMES}
    class_counts = {c: int((ledger_df["label"] == c).sum()) for c in CLASS_NAMES}
    missing_counts = {col: int((ledger_df[col].str.strip() == "").sum()) for col in LABELS_COLUMNS}
    unique_lesions = int(audit_df["lesion_id"].dropna().nunique())
    mask_warnings = _summarize_mask_warnings(area_ratios_by_split)
    elapsed = round(time.perf_counter() - start_time, 2)

    manifest: dict[str, Any] = {
        "dataset_format": RAW_DATASET_FORMAT_ISIC_320,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_zip_filename": archive.name,
        "source_zip_size_bytes": int(archive.stat().st_size),
        "split_provenance": "kaggle_sudarsan007r_isic_2019_leakage_free_split",
        "ledger_filename": Path(ledger_csv).name,
        "image_size": [int(target_size[0]), int(target_size[1])],
        "image_format": "png_lossless",
        "image_ext": RAW_IMAGE_EXT,
        "png_compression": int(png_compression),
        "resize_algorithm": RESIZE_ALGO_NAME,
        "mask_algorithm_version": MASK_ALGO_VERSION,
        "mask_is_pseudo_label": True,
        "mask_params": {
            "gaussian_kernel": list(MASK_GAUSSIAN_KERNEL),
            "vignette_gray_threshold": MASK_VIGNETTE_GRAY_THRESHOLD,
            "vignette_max_rgb_margin": MASK_VIGNETTE_MAX_RGB_MARGIN,
            "vignette_dilate_kernel": MASK_VIGNETTE_DILATE_KERNEL,
            "min_valid_ratio": MASK_MIN_VALID_RATIO,
            "morph_kernel": MASK_MORPH_KERNEL,
            "morph_iterations": MASK_MORPH_ITERATIONS,
            "center_tie_area_tolerance": MASK_CENTER_TIE_AREA_TOLERANCE,
            "roi_fallback_low_ratio": ROI_FALLBACK_LOW_RATIO,
            "roi_fallback_high_ratio": ROI_FALLBACK_HIGH_RATIO,
        },
        "total_rows": int(len(ledger_df)),
        "split_counts": split_counts,
        "class_counts": class_counts,
        "missing_counts": missing_counts,
        "unique_non_null_lesions": unique_lesions,
        "unique_clusters": int(clusters.nunique()),
        "partition_fingerprint_sha256": compute_partition_fingerprint(ledger_df),
        "labels_csv_sha256": labels_hashes["sha256"],
        "labels_csv_md5": labels_hashes["md5"],
        "rgb_total_bytes": int(rgb_total_bytes),
        "mask_total_bytes": int(mask_total_bytes),
        "exif_rotated_count": int(exif_rotated_count),
        "mask_warnings_by_split": mask_warnings,
        "elapsed_seconds": elapsed,
    }
    save_json_atomically(manifest, staging / RAW_BUILD_MANIFEST_NAME)
    return manifest


def _verify_one_pair_strict(
    img_path: Path,
    mask_path: Path,
    split: str,
    target_size: tuple[int, int],
) -> tuple[str, float, int, int]:
    if not img_path.is_file():
        raise RuntimeError(f"Missing RGB image file: {img_path.name}")
    if not mask_path.is_file():
        raise RuntimeError(f"Missing mask file: {mask_path.name}")

    expected_wh = (int(target_size[1]), int(target_size[0]))
    try:
        with Image.open(img_path) as img:
            img.load()
            if img.size != expected_wh or img.mode != "RGB":
                raise RuntimeError(
                    f"Invalid RGB image {img_path.name}: expected {expected_wh} RGB, got {img.size} {img.mode}"
                )
    except (OSError, UnidentifiedImageError) as exc:
        raise RuntimeError(f"Corrupt RGB image {img_path.name}: {exc}") from exc

    try:
        with Image.open(mask_path) as mask:
            if mask.size != expected_wh or mask.mode != "L":
                raise RuntimeError(
                    f"Invalid mask {mask_path.name}: expected {expected_wh} L, got {mask.size} {mask.mode}"
                )
            arr = np.asarray(mask, dtype=np.uint8)
    except (OSError, UnidentifiedImageError) as exc:
        raise RuntimeError(f"Corrupt mask {mask_path.name}: {exc}") from exc

    unique_vals = set(np.unique(arr).tolist())
    if not unique_vals.issubset({0, 255}):
        raise RuntimeError(f"Non-binary mask values in {mask_path.name}: {sorted(unique_vals)[:10]}")

    return split, float((arr > 0).mean()), int(img_path.stat().st_size), int(mask_path.stat().st_size)


def verify_raw_320_dir(
    raw_dir: Path,
    *,
    ledger_csv: Path | None = None,
    official_train_metadata_csv: Path | None = None,
    official_train_groundtruth_csv: Path | None = None,
    zip_path: Path | None = None,
    target_size: tuple[int, int] = RAW_IMAGE_SIZE,
    expected_total: int | None = EXPECTED_TOTAL_IMAGES,
    expected_splits: Mapping[str, int] | None = EXPECTED_SPLIT_COUNTS,
    expected_classes: Mapping[str, int] | None = EXPECTED_CLASS_COUNTS,
    train_pixel_sample_per_class: int = 4,
    max_workers: int = 8,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Verify every RGB image, binary 0/255 mask, labels row, orphan absence, and train pixel parity."""
    start_time = time.perf_counter()
    root = Path(raw_dir).resolve()
    labels_path = root / "labels.csv"
    images_root = root / "images"
    masks_root = root / "masks"
    if not labels_path.is_file() or not images_root.is_dir() or not masks_root.is_dir():
        raise FileNotFoundError(f"Incomplete raw directory (missing labels.csv, images/, or masks/): {root}")

    df = load_partition_ledger(
        labels_path,
        official_train_metadata_csv=official_train_metadata_csv,
        official_train_groundtruth_csv=official_train_groundtruth_csv,
        expected_total=expected_total,
        expected_splits=expected_splits,
        expected_classes=expected_classes,
    )

    if ledger_csv is not None:
        ref_df = load_partition_ledger(
            ledger_csv,
            expected_total=expected_total,
            expected_splits=expected_splits,
            expected_classes=expected_classes,
        )
        # Preserve exact row order and every column except image_path extension swap.
        if not df.equals(ref_df):
            diffs = [col for col in LABELS_COLUMNS if not df[col].equals(ref_df[col])]
            raise ValueError(f"Staged labels.csv differs from reference ledger in columns: {diffs}")

    # Enforce strict canonical relative paths pointing to .png RGB and .png masks.
    raw_labels_on_disk = pd.read_csv(labels_path, dtype=str, keep_default_na=False)
    expected_img_paths = "images/" + df["split"] + "/" + df["label"] + "/" + df["image"] + RAW_IMAGE_EXT
    expected_mask_paths = "masks/" + df["split"] + "/" + df["label"] + "/" + df["image"] + ".png"
    if not raw_labels_on_disk["image_path"].equals(expected_img_paths):
        raise ValueError("labels.csv contains non-canonical or non-PNG image_path entries.")
    if not raw_labels_on_disk["mask_path"].equals(expected_mask_paths):
        raise ValueError("labels.csv contains non-canonical mask_path entries.")

    pairs = [
        (root / str(img_rel), root / str(mask_rel), str(split_name))
        for img_rel, mask_rel, split_name in zip(df["image_path"], df["mask_path"], df["split"], strict=True)
    ]

    area_ratios_by_split: dict[str, list[float]] = {s: [] for s in SPLIT_NAMES}
    rgb_total_bytes = 0
    mask_total_bytes = 0
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
    try:
        futures = [pool.submit(_verify_one_pair_strict, img_p, mask_p, sp, target_size) for img_p, mask_p, sp in pairs]
        for fut in concurrent.futures.as_completed(futures):
            sp, ratio, rgb_len, mask_len = fut.result()
            area_ratios_by_split[sp].append(ratio)
            rgb_total_bytes += rgb_len
            mask_total_bytes += mask_len
    except Exception:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    disk_img_files = [p for p in images_root.rglob("*") if p.is_file() and p.name != ".gitkeep"]
    disk_mask_files = [p for p in masks_root.rglob("*") if p.is_file() and p.name != ".gitkeep"]
    if len(disk_img_files) != len(df):
        raise RuntimeError(f"Orphan or missing files in images/: expected {len(df)}, found {len(disk_img_files)}")
    if len(disk_mask_files) != len(df):
        raise RuntimeError(f"Orphan or missing files in masks/: expected {len(df)}, found {len(disk_mask_files)}")
    bad_img_exts = sorted({p.suffix.lower() for p in disk_img_files if p.suffix.lower() != RAW_IMAGE_EXT})
    if bad_img_exts:
        raise RuntimeError(f"Unexpected extensions in images/ (possible leftover 224 JPGs): {bad_img_exts}")
    bad_mask_exts = sorted({p.suffix.lower() for p in disk_mask_files if p.suffix.lower() != ".png"})
    if bad_mask_exts:
        raise RuntimeError(f"Unexpected extensions in masks/: {bad_mask_exts}")

    pixel_checks = 0
    max_rgb_diff = 0
    max_mask_diff = 0
    if zip_path is not None and train_pixel_sample_per_class > 0:
        train_df = df.loc[df["split"] == "train"].copy()
        rng = np.random.default_rng(seed)
        sampled_rows: list[pd.Series] = []
        for cls in CLASS_NAMES:
            sub = train_df.loc[train_df["label"] == cls].sort_values("image").reset_index(drop=True)
            if sub.empty:
                continue
            take = min(int(train_pixel_sample_per_class), len(sub))
            picks = np.sort(rng.choice(len(sub), size=take, replace=False))
            for idx in picks.tolist():
                sampled_rows.append(sub.iloc[int(idx)])
        if sampled_rows:
            sample_ids = [str(r["image"]) for r in sampled_rows]
            member_list, _ = build_ordered_zip_member_map(zip_path, sample_ids)
            member_lookup = dict(member_list)
            with zipfile.ZipFile(Path(zip_path).resolve(), mode="r") as zf:
                for row in sampled_rows:
                    img_id = str(row["image"])
                    expected_rgb, _rot = resize_rgb_bytes(zf.read(member_lookup[img_id]), target_size=target_size)
                    expected_mask = generate_pseudo_mask_u8(expected_rgb)
                    with Image.open(root / str(row["image_path"])) as im_disk:
                        disk_rgb = np.asarray(im_disk, dtype=np.uint8)
                    with Image.open(root / str(row["mask_path"])) as mk_disk:
                        disk_mask = np.asarray(mk_disk, dtype=np.uint8)
                    rgb_diff = int(np.abs(disk_rgb.astype(np.int16) - expected_rgb.astype(np.int16)).max())
                    mask_diff = int(np.abs(disk_mask.astype(np.int16) - expected_mask.astype(np.int16)).max())
                    max_rgb_diff = max(max_rgb_diff, rgb_diff)
                    max_mask_diff = max(max_mask_diff, mask_diff)
                    pixel_checks += 1
            if max_rgb_diff != 0 or max_mask_diff != 0:
                raise RuntimeError(
                    f"Lossless parity check failed on train sample: max_rgb_diff={max_rgb_diff}, max_mask_diff={max_mask_diff}"
                )

    labels_hashes = compute_file_hashes(labels_path)
    return {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_rows": int(len(df)),
        "split_counts": {s: int((df["split"] == s).sum()) for s in SPLIT_NAMES},
        "class_counts": {c: int((df["label"] == c).sum()) for c in CLASS_NAMES},
        "missing_counts": {col: int((df[col].str.strip() == "").sum()) for col in LABELS_COLUMNS},
        "unique_non_null_lesions": int(df.replace({"": pd.NA})["lesion_id"].dropna().nunique()),
        "partition_fingerprint_sha256": compute_partition_fingerprint(df),
        "labels_csv_sha256": labels_hashes["sha256"],
        "labels_csv_md5": labels_hashes["md5"],
        "image_size": [int(target_size[0]), int(target_size[1])],
        "rgb_total_bytes": int(rgb_total_bytes),
        "mask_total_bytes": int(mask_total_bytes),
        "mask_warnings_by_split": _summarize_mask_warnings(area_ratios_by_split),
        "train_pixel_parity_checked": pixel_checks,
        "train_max_rgb_diff": max_rgb_diff,
        "train_max_mask_diff": max_mask_diff,
        "elapsed_seconds": round(time.perf_counter() - start_time, 2),
    }


def _overlay_mask(rgb: NDArray[np.uint8], mask: NDArray[np.uint8]) -> NDArray[np.uint8]:
    blended = rgb.astype(np.float32).copy()
    fg = mask > 0
    tint = np.array([30.0, 220.0, 130.0], dtype=np.float32)
    blended[fg] = blended[fg] * 0.65 + tint * 0.35
    out = np.clip(blended, 0, 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 255, 0), 1)
    return out


def generate_train_previews(
    raw_dir: Path,
    preview_dir: Path,
    *,
    n_per_class: int = 6,
    seed: int = DEFAULT_SEED,
) -> dict[str, Path]:
    """Generate train-only RGB and pseudo-mask overlay preview grids in an ignored directory."""
    root = Path(raw_dir).resolve()
    out_dir = Path(preview_dir)
    if _paths_overlap(out_dir, root):
        raise ValueError("preview_dir must not overlap raw_dir.")
    ensure_dir(out_dir)

    df = pd.read_csv(root / "labels.csv", dtype=str, keep_default_na=False)
    # Strictly filter to train; never inspect validation or test images.
    train_df = df.loc[df["split"] == "train"].reset_index(drop=True)
    if train_df.empty:
        raise ValueError("No train rows available to generate previews.")

    rng = np.random.default_rng(seed)
    grid_path = out_dir / "train_8class_rgb_overlay_grid.png"
    fig, axes = plt.subplots(len(CLASS_NAMES), n_per_class * 2, figsize=(n_per_class * 3.1, 16.5), dpi=130)
    for row_idx, cls_name in enumerate(CLASS_NAMES):
        sub = train_df.loc[train_df["label"] == cls_name].sort_values("image").reset_index(drop=True)
        take = min(int(n_per_class), len(sub))
        picks = np.sort(rng.choice(len(sub), size=take, replace=False)) if take > 0 else np.array([], dtype=int)
        for j in range(n_per_class):
            ax_rgb = axes[row_idx, j * 2]
            ax_ov = axes[row_idx, j * 2 + 1]
            if j < len(picks):
                row = sub.iloc[int(picks[j])]
                with Image.open(root / str(row["image_path"])) as im:
                    rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
                with Image.open(root / str(row["mask_path"])) as mk:
                    mask = np.asarray(mk.convert("L"), dtype=np.uint8)
                area_pct = 100.0 * float((mask > 0).mean())
                ax_rgb.imshow(rgb)
                ax_rgb.set_title(f"{cls_name} {str(row['image'])[-6:]}", fontsize=6.5)
                ax_ov.imshow(_overlay_mask(rgb, mask))
                ax_ov.set_title(f"Mask {area_pct:.1f}%", fontsize=6.5)
            ax_rgb.axis("off")
            ax_ov.axis("off")
    plt.suptitle("Mau train 8 lop: RGB 320x320 lossless va pseudo-mask tu dong (chua co bac si gan nhan)", fontsize=10)
    plt.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(grid_path)
    plt.close(fig)

    # Scan train masks only to plot area histogram and show edge cases (<3%, >92%, vignette).
    ratios: list[float] = []
    tiny_cases: list[tuple[str, str, str, str, float]] = []
    huge_cases: list[tuple[str, str, str, str, float]] = []
    for row in train_df.itertuples(index=False):
        mask_p = root / str(row.mask_path)
        with Image.open(mask_p) as mk:
            arr = np.asarray(mk.convert("L"), dtype=np.uint8)
        r = float((arr > 0).mean())
        ratios.append(r)
        if r < ROI_FALLBACK_LOW_RATIO and len(tiny_cases) < 6:
            tiny_cases.append((str(row.image), str(row.label), str(row.image_path), str(row.mask_path), r))
        elif r > ROI_FALLBACK_HIGH_RATIO and len(huge_cases) < 6:
            huge_cases.append((str(row.image), str(row.label), str(row.image_path), str(row.mask_path), r))

    hist_path = out_dir / "train_mask_area_hist.png"
    fig_h, ax_h = plt.subplots(figsize=(8, 4), dpi=130)
    pcts = np.asarray(ratios, dtype=np.float64) * 100.0
    ax_h.hist(pcts, bins=50, range=(0, 100), color="#2B6CB0", edgecolor="#1A365D", alpha=0.85)
    ax_h.axvline(3.0, color="#C53030", linestyle="--", linewidth=1.2, label="Fallback thap (3%)")
    ax_h.axvline(92.0, color="#B7791F", linestyle="--", linewidth=1.2, label="Fallback cao (92%)")
    ax_h.set_title("Phan bo dien tich pseudo-mask tren tap train (20.308 anh)")
    ax_h.set_xlabel("Ty le dien tich mask (%)")
    ax_h.set_ylabel("So luong anh train")
    ax_h.legend()
    plt.tight_layout()
    fig_h.savefig(hist_path)
    plt.close(fig_h)

    edge_cases = tiny_cases[:4] + huge_cases[:4]
    edge_path = out_dir / "train_mask_warnings_grid.png"
    if edge_cases:
        n_cols = 4
        n_rows = (len(edge_cases) + 1) // 2
        fig_e, axes_e = plt.subplots(n_rows, n_cols, figsize=(10, 2.5 * n_rows), dpi=130)
        axes_grid = np.atleast_2d(axes_e)
        for ax in axes_grid.ravel():
            ax.axis("off")
        for idx, (img_id, cls_name, img_rel, mask_rel, area_r) in enumerate(edge_cases):
            rr = idx // 2
            cc = (idx % 2) * 2
            with Image.open(root / img_rel) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            with Image.open(root / mask_rel) as mk:
                mask = np.asarray(mk.convert("L"), dtype=np.uint8)
            tag = "<3%" if area_r < ROI_FALLBACK_LOW_RATIO else ">92%"
            axes_grid[rr, cc].imshow(rgb)
            axes_grid[rr, cc].set_title(f"{img_id[-6:]} ({cls_name}) {tag}", fontsize=7)
            axes_grid[rr, cc + 1].imshow(_overlay_mask(rgb, mask))
            axes_grid[rr, cc + 1].set_title(f"Mask {area_r * 100:.2f}%", fontsize=7)
        plt.suptitle("Canh bao pseudo-mask tren train (<3% hoac >92%, ROI tu quay ve full frame)", fontsize=9)
        plt.tight_layout(rect=(0, 0, 1, 0.96))
        fig_e.savefig(edge_path)
        plt.close(fig_e)
        return {"grid": grid_path, "histogram": hist_path, "warnings": edge_path}

    return {"grid": grid_path, "histogram": hist_path}


def _same_volume(path_a: Path, path_b: Path) -> bool:
    def _existing_anchor(p: Path) -> Path:
        cur = p
        while not cur.exists() and cur.parent != cur:
            cur = cur.parent
        return cur

    return os.stat(_existing_anchor(path_a)).st_dev == os.stat(_existing_anchor(path_b)).st_dev


def swap_raw_safely(staging_dir: Path, target_dir: Path, backup_dir: Path | None = None) -> dict[str, str | None]:
    """Atomically promote staging_dir to target_dir on the same volume with rollback."""
    staging = Path(staging_dir)
    target = Path(target_dir)
    if (
        not staging.is_dir()
        or not (staging / "labels.csv").is_file()
        or not (staging / RAW_BUILD_MANIFEST_NAME).is_file()
    ):
        raise ValueError(f"Staging directory is incomplete and cannot be swapped: {staging}")
    if _is_filesystem_link_or_junction(staging):
        raise ValueError(f"Refusing to swap symlink/junction staging_dir: {staging}")
    if _is_filesystem_link_or_junction(target):
        raise ValueError(f"Refusing to swap over symlink/junction target_dir: {target}")
    if not _same_volume(staging, target):
        raise ValueError("staging_dir and target_dir must reside on the same volume for atomic rename.")

    if not target.exists():
        ensure_dir(target.parent)
        os.rename(staging, target)
        return {"target": str(target), "backup": None}

    if backup_dir is None:
        raise ValueError("backup_dir is required when target_dir already exists.")
    backup = Path(backup_dir)
    if backup.exists():
        raise FileExistsError(f"Refusing to overwrite existing backup directory: {backup}")
    if not _same_volume(target, backup):
        raise ValueError("target_dir and backup_dir must reside on the same volume for atomic rename.")
    if _paths_overlap(backup, target) or _paths_overlap(backup, staging):
        raise ValueError("backup_dir must not overlap target_dir or staging_dir.")

    ensure_dir(backup.parent)
    os.rename(target, backup)
    try:
        os.rename(staging, target)
    except Exception:
        # Restore original data/raw immediately if promoting staging fails.
        os.rename(backup, target)
        raise
    return {"target": str(target), "backup": str(backup)}


def pack_raw_zip(
    raw_dir: Path,
    output_zip_path: Path,
    *,
    min_free_gib_after: float = DEFAULT_MIN_FREE_GIB_FLOOR,
) -> dict[str, Any]:
    """Pack only the clean raw/ tree into a ZIP64 archive using ZIP_STORED for PNGs and verify CRC/hashes."""
    root = Path(raw_dir).resolve()
    out_zip = Path(output_zip_path)
    if out_zip.exists():
        raise FileExistsError(f"Refusing to overwrite existing ZIP file: {out_zip}")
    if _paths_overlap(out_zip, root):
        raise ValueError("output_zip_path must be outside raw_dir.")
    if not (root / "labels.csv").is_file() or not (root / "images").is_dir() or not (root / "masks").is_dir():
        raise FileNotFoundError(f"Raw directory is missing required entries: {root}")

    selected_files: list[tuple[str, Path]] = []
    seen_arcnames: set[str] = set()
    for name in ALLOWED_ROOT_FILES_IN_ZIP:
        candidate = root / name
        if candidate.is_file():
            arcname = f"raw/{name}"
            selected_files.append((arcname, candidate))
            seen_arcnames.add(arcname)

    for subdir in ("images", "masks"):
        sub_root = root / subdir
        for file_path in sorted(sub_root.rglob("*")):
            if not file_path.is_file() or file_path.name == ".gitkeep":
                continue
            rel = file_path.relative_to(root).as_posix()
            arcname = f"raw/{rel}"
            validate_zip_member_path(arcname)
            if file_path.suffix.lower() != ".png":
                raise ValueError(f"Unexpected non-PNG file under {subdir}/: {rel}")
            if arcname in seen_arcnames:
                raise ValueError(f"Duplicate archive entry detected: {arcname}")
            selected_files.append((arcname, file_path))
            seen_arcnames.add(arcname)

    total_uncompressed_bytes = sum(path.stat().st_size for _arc, path in selected_files)
    est_zip_gib = float(total_uncompressed_bytes) / float(1024**3)
    ensure_dir(out_zip.parent)
    check_disk_free_gib(out_zip.parent, min_free_gib=est_zip_gib + min_free_gib_after)

    tmp_zip = out_zip.parent / f".{out_zip.name}.tmp"
    if tmp_zip.exists():
        raise FileExistsError(f"Refusing to overwrite existing temporary file: {tmp_zip}")

    start_time = time.perf_counter()
    try:
        with zipfile.ZipFile(tmp_zip, mode="w", allowZip64=True) as zf:
            for arcname, file_path in selected_files:
                compress_type = zipfile.ZIP_STORED if file_path.suffix.lower() == ".png" else zipfile.ZIP_DEFLATED
                zf.write(file_path, arcname=arcname, compress_type=compress_type)

        # Full CRC integrity verification before publishing the archive atomically.
        with zipfile.ZipFile(tmp_zip, mode="r") as zf_check:
            bad_member = zf_check.testzip()
            if bad_member is not None:
                raise zipfile.BadZipFile(f"CRC check failed for archive member: {bad_member}")
            names = zf_check.namelist()
            if len(names) != len(selected_files) or len(set(names)) != len(names):
                raise RuntimeError("Packed ZIP entry list does not match expected file count.")
            img_entries = sum(1 for n in names if n.startswith("raw/images/"))
            mask_entries = sum(1 for n in names if n.startswith("raw/masks/"))
            root_entries = sorted(n for n in names if not n.startswith(("raw/images/", "raw/masks/")))

        os.replace(tmp_zip, out_zip)
    except Exception:
        tmp_zip.unlink(missing_ok=True)
        raise

    hashes = compute_file_hashes(out_zip)
    return {
        "zip_path": str(out_zip),
        "zip_size_bytes": int(out_zip.stat().st_size),
        "total_entries": len(selected_files),
        "image_entries": img_entries,
        "mask_entries": mask_entries,
        "root_entries": root_entries,
        "total_uncompressed_bytes": int(total_uncompressed_bytes),
        "crc_passed": True,
        "zip64_enabled": True,
        "sha256": hashes["sha256"],
        "md5": hashes["md5"],
        "elapsed_seconds": round(time.perf_counter() - start_time, 2),
    }


def _is_verified_isic_320_dir(path: Path) -> bool:
    manifest_path = path / RAW_BUILD_MANIFEST_NAME
    if not manifest_path.is_file() or not (path / "labels.csv").is_file():
        return False
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(payload, dict) and payload.get("dataset_format") == RAW_DATASET_FORMAT_ISIC_320


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for building, verifying, swapping, previewing, and packing ISIC 320 raw data."""
    parser = argparse.ArgumentParser(description="Build lossless ISIC 2019 320x320 raw dataset with pseudo-masks.")
    parser.add_argument("--zip-path", type=Path, default=DEFAULT_OFFICIAL_CACHE_DIR / "ISIC_2019_Training_Input.zip")
    parser.add_argument("--ledger-csv", type=Path, default=None, help="Existing 9-column Kaggle labels.csv ledger.")
    parser.add_argument("--official-cache-dir", type=Path, default=DEFAULT_OFFICIAL_CACHE_DIR)
    parser.add_argument("--staging-dir", type=Path, default=None)
    parser.add_argument("--target-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--backup-dir", type=Path, default=None)
    parser.add_argument("--preview-dir", type=Path, default=None)
    parser.add_argument("--pack-zip", type=Path, default=None, help="Optional local raw_isic2019_320.zip output path.")
    parser.add_argument("--swap", action="store_true", help="Atomically swap verified staging_dir into target_dir.")
    parser.add_argument("--verify-only", action="store_true", help="Verify target_dir without rebuilding.")
    parser.add_argument("--png-compression", type=int, default=DEFAULT_PNG_COMPRESSION)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if not (0 <= args.png_compression <= 9):
        parser.error("--png-compression must be in [0, 9]")
    return args


def main(argv: list[str] | None = None) -> int:
    """Execute reproducible ISIC 320 staging, verification, optional swap, previews, and local ZIP packing."""
    seed_everything(DEFAULT_SEED)
    args = parse_args(argv)

    official_meta = args.official_cache_dir / "ISIC_2019_Training_Metadata.csv"
    official_gt = args.official_cache_dir / "ISIC_2019_Training_GroundTruth.csv"
    meta_arg = official_meta if official_meta.is_file() else None
    gt_arg = official_gt if official_gt.is_file() else None

    if args.verify_only:
        report = verify_raw_320_dir(
            args.target_dir,
            ledger_csv=args.ledger_csv,
            official_train_metadata_csv=meta_arg,
            official_train_groundtruth_csv=gt_arg,
            zip_path=args.zip_path if args.zip_path.is_file() else None,
            max_workers=args.workers,
            seed=args.seed,
        )
        logger.info("Verification passed: %s", json.dumps(report, ensure_ascii=False))
        if args.preview_dir is not None:
            generate_train_previews(args.target_dir, args.preview_dir, seed=args.seed)
        if args.pack_zip is not None:
            zip_report = pack_raw_zip(args.target_dir, args.pack_zip)
            logger.info("Packed ZIP: %s", json.dumps(zip_report, ensure_ascii=False))
        return 0

    # Rerun safety: if target_dir already holds a valid ISIC 320 build, verify without modifying it.
    if _is_verified_isic_320_dir(args.target_dir) and args.staging_dir is None:
        logger.info("Target directory already holds ISIC 320 dataset; running verify-only safely.")
        report = verify_raw_320_dir(
            args.target_dir,
            ledger_csv=args.ledger_csv,
            official_train_metadata_csv=meta_arg,
            official_train_groundtruth_csv=gt_arg,
            zip_path=args.zip_path if args.zip_path.is_file() else None,
            max_workers=args.workers,
            seed=args.seed,
        )
        logger.info("Existing ISIC 320 verification passed: %s", json.dumps(report, ensure_ascii=False))
        if args.preview_dir is not None:
            generate_train_previews(args.target_dir, args.preview_dir, seed=args.seed)
        if args.pack_zip is not None:
            zip_report = pack_raw_zip(args.target_dir, args.pack_zip)
            logger.info("Packed ZIP: %s", json.dumps(zip_report, ensure_ascii=False))
        return 0

    if args.ledger_csv is None:
        fallback_ledger = args.target_dir / "labels.csv"
        if not fallback_ledger.is_file():
            raise ValueError("--ledger-csv is required when target_dir does not contain an existing labels.csv.")
        ledger_path = fallback_ledger
    else:
        ledger_path = args.ledger_csv

    staging_dir = args.staging_dir or (args.target_dir.parent / "raw_staging_320")
    logger.info("Building ISIC 320 staging at %s...", staging_dir)
    manifest = build_isic320_staging(
        zip_path=args.zip_path,
        ledger_csv=ledger_path,
        staging_dir=staging_dir,
        active_raw_dir=args.target_dir,
        official_train_metadata_csv=meta_arg,
        official_train_groundtruth_csv=gt_arg,
        png_compression=args.png_compression,
        max_workers=args.workers,
    )
    logger.info("Staging build finished in %.2fs.", manifest["elapsed_seconds"])

    verify_report = verify_raw_320_dir(
        staging_dir,
        ledger_csv=ledger_path,
        official_train_metadata_csv=meta_arg,
        official_train_groundtruth_csv=gt_arg,
        zip_path=args.zip_path,
        max_workers=args.workers,
        seed=args.seed,
    )
    manifest["verification"] = verify_report
    save_json_atomically(manifest, staging_dir / RAW_BUILD_MANIFEST_NAME)
    logger.info("Staging verification passed: %s", json.dumps(verify_report, ensure_ascii=False))

    active_dir = staging_dir
    if args.swap:
        backup_dir = args.backup_dir
        if args.target_dir.exists() and backup_dir is None:
            backup_dir = args.target_dir.parent / "raw_kaggle224_backup"
        swap_result = swap_raw_safely(staging_dir, args.target_dir, backup_dir=backup_dir)
        logger.info("Swap completed: %s", json.dumps(swap_result, ensure_ascii=False))
        active_dir = args.target_dir

    if args.preview_dir is not None:
        previews = generate_train_previews(active_dir, args.preview_dir, seed=args.seed)
        logger.info("Generated train previews: %s", {k: str(v) for k, v in previews.items()})

    if args.pack_zip is not None:
        zip_report = pack_raw_zip(active_dir, args.pack_zip)
        logger.info("Packed ZIP: %s", json.dumps(zip_report, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

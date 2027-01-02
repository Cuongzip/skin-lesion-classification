"""Download and verify the leakage-free ISIC 2019 preprocessed dataset."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import subprocess
import tempfile
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

from src.config import (
    CLASS_NAMES,
    DEFAULT_SEED,
    EXPECTED_CLASS_COUNTS,
    EXPECTED_SPLIT_COUNTS,
    EXPECTED_TOTAL_IMAGES,
    FORBIDDEN_LESION_PLACEHOLDERS,
    IMAGE_SIZE,
    KAGGLE_DATASET_SLUG,
    LABELS_COLUMNS,
    RAW_BUILD_MANIFEST_NAME,
    RAW_DATA_DIR,
    RAW_DATASET_FORMAT_ISIC_320,
    RAW_IMAGE_EXT,
    RAW_IMAGE_SIZE,
    SPLIT_NAMES,
)
from src.utils import (
    ensure_dir,
    format_display_path,
    get_logger,
    seed_everything,
)

logger = get_logger("src.data.download_data")


class DatasetVerificationError(RuntimeError):
    """Raised when the raw dataset violates schema, count, dimension, or split invariants."""


@dataclass(frozen=True)
class DatasetVerificationReport:
    """Summary metrics emitted after verifying labels.csv, images, and masks."""

    raw_dir: str
    total_rows: int
    split_counts: dict[str, int]
    class_counts: dict[str, int]
    missing_counts: dict[str, int]
    unique_non_null_lesions: int
    checked_dimensions: bool
    image_size: tuple[int, int]
    mask_modes: tuple[str, ...]
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize verification metrics to a plain dictionary."""
        return asdict(self)


def _has_dataset_markers(directory: Path) -> bool:
    return (directory / "labels.csv").is_file() and (directory / "images").is_dir() and (directory / "masks").is_dir()


def is_isic_320_raw_dir(directory: Path) -> bool:
    """Return True when directory holds an ISIC 320 lossless PNG dataset rather than legacy Kaggle 224."""
    manifest_path = directory / RAW_BUILD_MANIFEST_NAME
    if manifest_path.is_file():
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return True
        if isinstance(payload, dict) and payload.get("dataset_format") == RAW_DATASET_FORMAT_ISIC_320:
            return True

    labels_path = directory / "labels.csv"
    if labels_path.is_file():
        try:
            sample = pd.read_csv(labels_path, dtype=str, keep_default_na=False, nrows=5)
        except (OSError, ValueError):
            return False
        if (
            "image_path" in sample.columns
            and not sample.empty
            and sample["image_path"].str.strip().str.lower().str.endswith(RAW_IMAGE_EXT).any()
        ):
            return True
    return False


def _locate_extracted_root(search_root: Path) -> Path:
    if _has_dataset_markers(search_root):
        return search_root

    for child in sorted(search_root.rglob("labels.csv")):
        candidate = child.parent
        if _has_dataset_markers(candidate):
            return candidate

    raise FileNotFoundError(f"Downloaded archive under {search_root} does not contain labels.csv, images/, and masks/.")


def _stage_dataset_files(source_root: Path, target_dir: Path, force: bool = False) -> None:
    if source_root.resolve() == target_dir.resolve():
        return

    ensure_dir(target_dir)
    labels_dst = target_dir / "labels.csv"
    # Stage labels.csv last so any mid-copy interruption leaves dataset markers incomplete for recovery.
    if labels_dst.exists():
        labels_dst.unlink()

    for name in ("images", "masks", "README.md", "sample_grid.png"):
        src_item = source_root / name
        if not src_item.exists():
            continue
        dst_item = target_dir / name
        if dst_item.exists() and force:
            if dst_item.is_dir():
                shutil.rmtree(dst_item)
            else:
                dst_item.unlink()

        if src_item.is_dir():
            shutil.copytree(src_item, dst_item, dirs_exist_ok=True)
        else:
            shutil.copy2(src_item, dst_item)

    labels_src = source_root / "labels.csv"
    if labels_src.is_file():
        tmp_labels = target_dir / ".labels.csv.tmp"
        shutil.copy2(labels_src, tmp_labels)
        tmp_labels.replace(labels_dst)


def _download_with_kagglehub(dataset_slug: str) -> Path:
    import kagglehub

    logger.info("Downloading %s via kagglehub...", dataset_slug)
    cached_path = Path(kagglehub.dataset_download(dataset_slug))
    return _locate_extracted_root(cached_path)


def _download_with_kaggle_cli(dataset_slug: str, staging_dir: Path) -> Path:
    kaggle_bin = shutil.which("kaggle")
    if kaggle_bin is None:
        raise FileNotFoundError("Kaggle CLI executable was not found on PATH.")

    logger.info("Downloading %s via Kaggle CLI...", dataset_slug)
    cmd = [
        kaggle_bin,
        "datasets",
        "download",
        "-d",
        dataset_slug,
        "-p",
        str(staging_dir),
        "--unzip",
    ]
    subprocess.run(cmd, check=True)
    return _locate_extracted_root(staging_dir)


def download_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    dataset_slug: str = KAGGLE_DATASET_SLUG,
    method: str = "auto",
    force: bool = False,
) -> Path:
    """Fetch the legacy Kaggle 224 dataset while refusing to overwrite an ISIC 320 raw directory."""
    if method not in {"auto", "kagglehub", "cli"}:
        raise ValueError(f"Unsupported download method: {method}")

    if is_isic_320_raw_dir(raw_dir):
        raise RuntimeError(
            f"Refusing to overwrite ISIC 320 raw dataset at {raw_dir} with legacy Kaggle 224 archive. "
            "Use 'python -m scripts.build_isic320_raw' to rebuild or verify the 320x320 dataset."
        )

    if _has_dataset_markers(raw_dir) and not force:
        logger.info("Dataset markers already present at %s; skipping download.", raw_dir)
        return raw_dir

    if method == "kagglehub":
        extracted = _download_with_kagglehub(dataset_slug)
        _stage_dataset_files(extracted, raw_dir, force=force)
        return raw_dir

    if method == "cli":
        with tempfile.TemporaryDirectory(prefix="isic2019_dl_") as tmp_dir:
            extracted = _download_with_kaggle_cli(dataset_slug, Path(tmp_dir))
            _stage_dataset_files(extracted, raw_dir, force=force)
        return raw_dir

    try:
        extracted = _download_with_kagglehub(dataset_slug)
    except Exception as hub_err:
        logger.warning(
            "kagglehub download failed (%s); falling back to Kaggle CLI.",
            hub_err,
        )
        with tempfile.TemporaryDirectory(prefix="isic2019_dl_") as tmp_dir:
            try:
                extracted = _download_with_kaggle_cli(dataset_slug, Path(tmp_dir))
            except Exception as cli_err:
                raise RuntimeError(
                    f"kagglehub failed ({hub_err}) and Kaggle CLI fallback failed ({cli_err})."
                ) from cli_err
            _stage_dataset_files(extracted, raw_dir, force=force)
        return raw_dir

    _stage_dataset_files(extracted, raw_dir, force=force)
    return raw_dir


def _validate_labels_schema_and_counts(
    df: pd.DataFrame,
    expected_total: int,
    target_splits: Mapping[str, int],
    target_classes: Mapping[str, int],
) -> tuple[dict[str, int], dict[str, int]]:
    actual_columns = tuple(df.columns)
    if actual_columns != LABELS_COLUMNS:
        raise DatasetVerificationError(f"labels.csv columns mismatch: expected {LABELS_COLUMNS}, got {actual_columns}")

    if len(df) != expected_total:
        raise DatasetVerificationError(f"Row count mismatch: expected {expected_total}, got {len(df)}")

    for col in ("image", "label", "split", "image_path", "mask_path"):
        null_count = int(df[col].isna().sum())
        if null_count > 0:
            raise DatasetVerificationError(f"Column '{col}' contains {null_count} missing values.")

    images = df["image"].astype(str).str.strip()
    if (images == "").any():
        raise DatasetVerificationError("Column 'image' contains empty or whitespace-only IDs.")
    if images.str.contains(r"[/\\:]|\.\.", regex=True).any():
        bad_id = images[images.str.contains(r"[/\\:]|\.\.", regex=True)].iloc[0]
        raise DatasetVerificationError(f"Unsafe image ID containing path tokens: {bad_id}")
    if not images.is_unique:
        dup_count = int(images.duplicated().sum())
        raise DatasetVerificationError(f"Found {dup_count} duplicate image IDs in labels.csv.")

    invalid_splits = set(df["split"].unique()) - set(SPLIT_NAMES)
    if invalid_splits:
        raise DatasetVerificationError(f"Unexpected split names: {sorted(invalid_splits)}")

    split_counts = {split_name: int((df["split"] == split_name).sum()) for split_name in SPLIT_NAMES}
    if split_counts != dict(target_splits):
        raise DatasetVerificationError(f"Split counts mismatch: expected {dict(target_splits)}, got {split_counts}")

    invalid_labels = set(df["label"].unique()) - set(CLASS_NAMES)
    if invalid_labels:
        raise DatasetVerificationError(f"Unexpected class labels: {sorted(invalid_labels)}")

    class_counts = {cls_name: int((df["label"] == cls_name).sum()) for cls_name in CLASS_NAMES}
    if class_counts != dict(target_classes):
        raise DatasetVerificationError(f"Class counts mismatch: expected {dict(target_classes)}, got {class_counts}")

    return split_counts, class_counts


def _validate_canonical_paths(
    df: pd.DataFrame,
    raw_dir: Path,
    image_ext: str = ".jpg",
) -> list[tuple[Path, Path]]:
    expected_img_paths = "images/" + df["split"] + "/" + df["label"] + "/" + df["image"] + image_ext
    expected_mask_paths = "masks/" + df["split"] + "/" + df["label"] + "/" + df["image"] + ".png"

    if not (df["image_path"] == expected_img_paths).all():
        bad_row = df.loc[df["image_path"] != expected_img_paths, "image_path"].iloc[0]
        raise DatasetVerificationError(f"Non-canonical or non-relative image_path detected: {bad_row}")
    if not (df["mask_path"] == expected_mask_paths).all():
        bad_row = df.loc[df["mask_path"] != expected_mask_paths, "mask_path"].iloc[0]
        raise DatasetVerificationError(f"Non-canonical or non-relative mask_path detected: {bad_row}")

    # Resolve root directories once; canonical format plus image-ID checks rule out traversal without 50k+ syscalls.
    raw_root = raw_dir.resolve()
    for subdir_name in ("images", "masks"):
        subdir = (raw_root / subdir_name).resolve()
        try:
            subdir.relative_to(raw_root)
        except ValueError as exc:
            raise DatasetVerificationError(f"Dataset subdirectory escapes raw_dir: {subdir_name}") from exc

    return [
        (raw_root / str(img_rel), raw_root / str(mask_rel))
        for img_rel, mask_rel in zip(df["image_path"], df["mask_path"], strict=True)
    ]


def _verify_disjoint_lesion_ids(df: pd.DataFrame) -> int:
    split_lesions: dict[str, set[str]] = {}
    for split_name in SPLIT_NAMES:
        series = df.loc[df["split"] == split_name, "lesion_id"].dropna().astype(str).str.strip()
        non_empty = [val for val in series if val]
        bad_placeholders = sorted({val for val in non_empty if val.lower() in FORBIDDEN_LESION_PLACEHOLDERS})
        if bad_placeholders:
            raise DatasetVerificationError(
                f"Forbidden placeholder lesion_id detected in '{split_name}': {bad_placeholders[:5]}"
            )
        split_lesions[split_name] = set(non_empty)

    for split_a, split_b in (("train", "val"), ("train", "test"), ("val", "test")):
        if not split_lesions[split_a].isdisjoint(split_lesions[split_b]):
            overlap = sorted(split_lesions[split_a] & split_lesions[split_b])[:5]
            raise DatasetVerificationError(f"{split_a.capitalize()}/{split_b} lesion_id leakage detected: {overlap}")

    return len(split_lesions["train"] | split_lesions["val"] | split_lesions["test"])


def _inspect_pair_headers(
    pair: tuple[Path, Path],
    expected_size: tuple[int, int],
    check_binary_mask: bool = False,
) -> str:
    img_path, mask_path = pair
    if not img_path.is_file():
        raise DatasetVerificationError(f"Missing image file: {img_path}")
    if not mask_path.is_file():
        raise DatasetVerificationError(f"Missing mask file: {mask_path}")

    try:
        with Image.open(img_path) as img:
            if img.size != expected_size or img.mode != "RGB":
                raise DatasetVerificationError(
                    f"Invalid image {img_path.name}: expected {expected_size} RGB, got {img.size} {img.mode}"
                )
    except (OSError, UnidentifiedImageError) as exc:
        raise DatasetVerificationError(f"Corrupted image {img_path.name}: {exc}") from exc

    try:
        with Image.open(mask_path) as mask:
            if mask.size != expected_size or mask.mode != "L":
                raise DatasetVerificationError(
                    f"Invalid mask {mask_path.name}: expected {expected_size} L, got {mask.size} {mask.mode}"
                )
            if check_binary_mask:
                vals = set(np.unique(np.asarray(mask, dtype=np.uint8)).tolist())
                if not vals.issubset({0, 255}):
                    raise DatasetVerificationError(f"Non-binary mask values in {mask_path.name}: {sorted(vals)[:5]}")
            return str(mask.mode)
    except (OSError, UnidentifiedImageError) as exc:
        raise DatasetVerificationError(f"Corrupted mask {mask_path.name}: {exc}") from exc


def _verify_image_mask_pairs(
    pairs: list[tuple[Path, Path]],
    images_root: Path,
    masks_root: Path,
    expected_total: int,
    check_dimensions: bool,
    max_workers: int,
    expected_size: tuple[int, int] = IMAGE_SIZE,
    check_binary_mask: bool = False,
) -> tuple[str, ...]:
    mask_modes_seen: set[str] = set()
    if check_dimensions:
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
        try:
            futures = [pool.submit(_inspect_pair_headers, pair, expected_size, check_binary_mask) for pair in pairs]
            for future in concurrent.futures.as_completed(futures):
                mask_modes_seen.add(future.result())
        except Exception:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=True)
    else:
        for img_path, mask_path in pairs:
            if not img_path.is_file():
                raise DatasetVerificationError(f"Missing image file: {img_path}")
            if not mask_path.is_file():
                raise DatasetVerificationError(f"Missing mask file: {mask_path}")

    disk_image_count = sum(1 for path in images_root.rglob("*") if path.is_file() and path.name != ".gitkeep")
    disk_mask_count = sum(1 for path in masks_root.rglob("*") if path.is_file() and path.name != ".gitkeep")
    if disk_image_count != expected_total:
        raise DatasetVerificationError(
            f"Disk image count mismatch: expected {expected_total}, found {disk_image_count}"
        )
    if disk_mask_count != expected_total:
        raise DatasetVerificationError(f"Disk mask count mismatch: expected {expected_total}, found {disk_mask_count}")

    return tuple(sorted(mask_modes_seen))


def verify_raw_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    expected_total: int = EXPECTED_TOTAL_IMAGES,
    expected_splits: Mapping[str, int] | None = None,
    expected_classes: Mapping[str, int] | None = None,
    check_dimensions: bool = True,
    max_workers: int = 8,
    expected_size: tuple[int, int] | None = None,
    expected_image_ext: str | None = None,
    check_binary_mask: bool | None = None,
) -> DatasetVerificationReport:
    """Validate schema, split/class counts, zero lesion_id overlap, and 1-to-1 image/mask pairs."""
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")

    start_time = time.perf_counter()
    target_splits = EXPECTED_SPLIT_COUNTS if expected_splits is None else expected_splits
    target_classes = EXPECTED_CLASS_COUNTS if expected_classes is None else expected_classes
    is_320 = is_isic_320_raw_dir(raw_dir)
    target_size = (RAW_IMAGE_SIZE if is_320 else IMAGE_SIZE) if expected_size is None else expected_size
    target_ext = (RAW_IMAGE_EXT if is_320 else ".jpg") if expected_image_ext is None else expected_image_ext
    enforce_binary = is_320 if check_binary_mask is None else check_binary_mask

    labels_path = raw_dir / "labels.csv"
    images_root = raw_dir / "images"
    masks_root = raw_dir / "masks"

    if not labels_path.is_file():
        raise DatasetVerificationError(f"Missing labels.csv at {labels_path}")
    if not images_root.is_dir():
        raise DatasetVerificationError(f"Missing images directory at {images_root}")
    if not masks_root.is_dir():
        raise DatasetVerificationError(f"Missing masks directory at {masks_root}")

    # Keep literal placeholder strings like "nan"/"null" intact so lesion_id validation catches them.
    df = pd.read_csv(labels_path, keep_default_na=False, na_values=[""])
    split_counts, class_counts = _validate_labels_schema_and_counts(
        df,
        expected_total=expected_total,
        target_splits=target_splits,
        target_classes=target_classes,
    )
    pairs = _validate_canonical_paths(df, raw_dir, image_ext=target_ext)
    unique_lesions = _verify_disjoint_lesion_ids(df)
    mask_modes = _verify_image_mask_pairs(
        pairs=pairs,
        images_root=images_root,
        masks_root=masks_root,
        expected_total=expected_total,
        check_dimensions=check_dimensions,
        max_workers=max_workers,
        expected_size=target_size,
        check_binary_mask=enforce_binary,
    )

    missing_counts = {col: int(df[col].isna().sum()) for col in LABELS_COLUMNS}
    elapsed = round(time.perf_counter() - start_time, 3)

    return DatasetVerificationReport(
        raw_dir=format_display_path(raw_dir),
        total_rows=len(df),
        split_counts=split_counts,
        class_counts=class_counts,
        missing_counts=missing_counts,
        unique_non_null_lesions=unique_lesions,
        checked_dimensions=check_dimensions,
        image_size=target_size,
        mask_modes=mask_modes,
        elapsed_seconds=elapsed,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and validate CLI flags for dataset download and integrity checks."""
    parser = argparse.ArgumentParser(description="Download and verify the ISIC 2019 preprocessed leakage-free dataset.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help="Target directory containing labels.csv, images/, and masks/.",
    )
    parser.add_argument(
        "--method",
        choices=("auto", "kagglehub", "cli"),
        default="auto",
        help="Download backend when dataset files are not yet present.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip downloading and only run integrity checks on existing files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing raw dataset files when downloading.",
    )
    parser.add_argument(
        "--skip-dimensions",
        action="store_true",
        help="Check file existence without opening image and mask headers.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Thread pool size for concurrent image and mask header verification.",
    )
    parser.add_argument(
        "--allow-legacy-kaggle",
        action="store_true",
        help="Explicitly allow downloading legacy Kaggle 224 data into a non-ISIC-320 directory.",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    return args


def main(argv: list[str] | None = None) -> int:
    """Run optional legacy Kaggle download (explicit opt-in) followed by raw dataset verification."""
    seed_everything(DEFAULT_SEED)
    args = parse_args(argv)

    if not args.verify_only:
        if not args.allow_legacy_kaggle:
            raise RuntimeError(
                "Legacy Kaggle 224 download is disabled by default to protect data/raw (ISIC 320). "
                "Use 'python -m scripts.build_isic320_raw' for ISIC 320, pass --verify-only to verify, "
                "or pass --allow-legacy-kaggle for a separate legacy directory."
            )
        download_dataset(
            raw_dir=args.raw_dir,
            dataset_slug=KAGGLE_DATASET_SLUG,
            method=args.method,
            force=args.force,
        )

    report = verify_raw_dataset(
        raw_dir=args.raw_dir,
        check_dimensions=not args.skip_dimensions,
        max_workers=args.workers,
    )
    dim_label = f"{report.image_size[0]}x{report.image_size[1]}" if report.checked_dimensions else "dimensions skipped"
    logger.info(
        "Verified %d image-mask pairs (%s) across splits %s in %.2fs.",
        report.total_rows,
        dim_label,
        report.split_counts,
        report.elapsed_seconds,
    )
    logger.info(
        "Unique non-null lesions: %d | Missing counts: %s",
        report.unique_non_null_lesions,
        report.missing_counts,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

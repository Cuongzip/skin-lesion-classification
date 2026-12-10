"""Download and verify the leakage-free ISIC 2019 preprocessed dataset."""

from __future__ import annotations

import argparse
import concurrent.futures
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, UnidentifiedImageError

from src.config import (
    CLASS_NAMES,
    DEFAULT_SEED,
    EXPECTED_CLASS_COUNTS,
    EXPECTED_SPLIT_COUNTS,
    EXPECTED_TOTAL_IMAGES,
    IMAGE_SIZE,
    KAGGLE_DATASET_SLUG,
    LABELS_COLUMNS,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    SPLIT_NAMES,
)
from src.utils import ensure_dir, get_logger, seed_everything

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
        return asdict(self)


def _has_dataset_markers(directory: Path) -> bool:
    return (
        (directory / "labels.csv").is_file()
        and (directory / "images").is_dir()
        and (directory / "masks").is_dir()
    )


def _locate_extracted_root(search_root: Path) -> Path:
    if _has_dataset_markers(search_root):
        return search_root

    for child in sorted(search_root.rglob("labels.csv")):
        candidate = child.parent
        if _has_dataset_markers(candidate):
            return candidate

    raise FileNotFoundError(
        f"Downloaded archive under {search_root} does not contain labels.csv, images/, and masks/."
    )


def _stage_dataset_files(source_root: Path, target_dir: Path, force: bool = False) -> None:
    if source_root.resolve() == target_dir.resolve():
        return

    ensure_dir(target_dir)
    items_to_copy = ("labels.csv", "images", "masks", "README.md", "sample_grid.png")

    for name in items_to_copy:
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
            # Merge into partial directories so interrupted copies recover without --force.
            shutil.copytree(src_item, dst_item, dirs_exist_ok=True)
        else:
            shutil.copy2(src_item, dst_item)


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
    """Fetch the dataset via kagglehub or Kaggle CLI and stage it into raw_dir."""
    if method not in {"auto", "kagglehub", "cli"}:
        raise ValueError(f"Unsupported download method: {method}")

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
            "kagglehub download failed (%s); falling back to Kaggle CLI.", hub_err
        )
        with tempfile.TemporaryDirectory(prefix="isic2019_dl_") as tmp_dir:
            extracted = _download_with_kaggle_cli(dataset_slug, Path(tmp_dir))
            _stage_dataset_files(extracted, raw_dir, force=force)
        return raw_dir

    _stage_dataset_files(extracted, raw_dir, force=force)
    return raw_dir


def _verify_disjoint_lesion_ids(df: pd.DataFrame) -> int:
    split_lesions: dict[str, set[str]] = {}
    for split_name in SPLIT_NAMES:
        series = df.loc[df["split"] == split_name, "lesion_id"].dropna().astype(str).str.strip()
        split_lesions[split_name] = {val for val in series if val}

    train_ids = split_lesions["train"]
    val_ids = split_lesions["val"]
    test_ids = split_lesions["test"]

    # Non-null lesion IDs must not overlap across splits.
    if not train_ids.isdisjoint(val_ids):
        overlap = sorted(train_ids & val_ids)[:5]
        raise DatasetVerificationError(f"Train/val lesion_id leakage detected: {overlap}")
    if not train_ids.isdisjoint(test_ids):
        overlap = sorted(train_ids & test_ids)[:5]
        raise DatasetVerificationError(f"Train/test lesion_id leakage detected: {overlap}")
    if not val_ids.isdisjoint(test_ids):
        overlap = sorted(val_ids & test_ids)[:5]
        raise DatasetVerificationError(f"Val/test lesion_id leakage detected: {overlap}")

    return len(train_ids | val_ids | test_ids)


def _inspect_pair_headers(
    pair: tuple[Path, Path],
    expected_size: tuple[int, int],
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
                    f"Invalid image {img_path.name}: expected {expected_size} RGB, "
                    f"got {img.size} {img.mode}"
                )
    except (OSError, UnidentifiedImageError) as exc:
        raise DatasetVerificationError(f"Corrupted image {img_path.name}: {exc}") from exc

    try:
        with Image.open(mask_path) as mask:
            if mask.size != expected_size or mask.mode != "L":
                raise DatasetVerificationError(
                    f"Invalid mask {mask_path.name}: expected {expected_size} L, "
                    f"got {mask.size} {mask.mode}"
                )
            return mask.mode
    except (OSError, UnidentifiedImageError) as exc:
        raise DatasetVerificationError(f"Corrupted mask {mask_path.name}: {exc}") from exc


def verify_raw_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    expected_total: int = EXPECTED_TOTAL_IMAGES,
    expected_splits: dict[str, int] | None = None,
    expected_classes: dict[str, int] | None = None,
    check_dimensions: bool = True,
    max_workers: int = 8,
) -> DatasetVerificationReport:
    """Validate schema, split/class counts, zero lesion_id overlap, and 1-to-1 image/mask pairs."""
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")
    start_time = time.perf_counter()
    target_splits = EXPECTED_SPLIT_COUNTS if expected_splits is None else expected_splits
    target_classes = EXPECTED_CLASS_COUNTS if expected_classes is None else expected_classes

    labels_path = raw_dir / "labels.csv"
    images_root = raw_dir / "images"
    masks_root = raw_dir / "masks"

    if not labels_path.is_file():
        raise DatasetVerificationError(f"Missing labels.csv at {labels_path}")
    if not images_root.is_dir():
        raise DatasetVerificationError(f"Missing images directory at {images_root}")
    if not masks_root.is_dir():
        raise DatasetVerificationError(f"Missing masks directory at {masks_root}")

    df = pd.read_csv(labels_path, keep_default_na=True)

    actual_columns = tuple(df.columns)
    if actual_columns != LABELS_COLUMNS:
        raise DatasetVerificationError(
            f"labels.csv columns mismatch: expected {LABELS_COLUMNS}, got {actual_columns}"
        )

    if len(df) != expected_total:
        raise DatasetVerificationError(
            f"Row count mismatch: expected {expected_total}, got {len(df)}"
        )

    required_non_null = ("image", "label", "split", "image_path", "mask_path")
    for col in required_non_null:
        null_count = int(df[col].isna().sum())
        if null_count > 0:
            raise DatasetVerificationError(f"Column '{col}' contains {null_count} missing values.")

    if not df["image"].is_unique:
        dup_count = int(df["image"].duplicated().sum())
        raise DatasetVerificationError(f"Found {dup_count} duplicate image IDs in labels.csv.")

    invalid_splits = set(df["split"].unique()) - set(SPLIT_NAMES)
    if invalid_splits:
        raise DatasetVerificationError(f"Unexpected split names: {sorted(invalid_splits)}")

    split_counts = {
        split_name: int((df["split"] == split_name).sum()) for split_name in SPLIT_NAMES
    }
    if split_counts != target_splits:
        raise DatasetVerificationError(
            f"Split counts mismatch: expected {target_splits}, got {split_counts}"
        )

    invalid_labels = set(df["label"].unique()) - set(CLASS_NAMES)
    if invalid_labels:
        raise DatasetVerificationError(f"Unexpected class labels: {sorted(invalid_labels)}")

    class_counts = {
        cls_name: int((df["label"] == cls_name).sum()) for cls_name in CLASS_NAMES
    }
    if target_classes and class_counts != target_classes:
        raise DatasetVerificationError(
            f"Class counts mismatch: expected {target_classes}, got {class_counts}"
        )

    expected_img_paths = (
        "images/" + df["split"] + "/" + df["label"] + "/" + df["image"] + ".jpg"
    )
    expected_mask_paths = (
        "masks/" + df["split"] + "/" + df["label"] + "/" + df["image"] + ".png"
    )
    if not (df["image_path"] == expected_img_paths).all():
        bad_row = df.loc[df["image_path"] != expected_img_paths, "image_path"].iloc[0]
        raise DatasetVerificationError(
            f"Non-canonical or non-relative image_path detected: {bad_row}"
        )
    if not (df["mask_path"] == expected_mask_paths).all():
        bad_row = df.loc[df["mask_path"] != expected_mask_paths, "mask_path"].iloc[0]
        raise DatasetVerificationError(
            f"Non-canonical or non-relative mask_path detected: {bad_row}"
        )

    unique_lesions = _verify_disjoint_lesion_ids(df)

    pairs = [
        (raw_dir / img_rel, raw_dir / mask_rel)
        for img_rel, mask_rel in zip(df["image_path"], df["mask_path"], strict=True)
    ]

    mask_modes_seen: set[str] = set()
    if check_dimensions:
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
        try:
            futures = [
                pool.submit(_inspect_pair_headers, pair, IMAGE_SIZE) for pair in pairs
            ]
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

    disk_image_count = sum(
        1 for path in images_root.rglob("*") if path.is_file() and path.name != ".gitkeep"
    )
    disk_mask_count = sum(
        1 for path in masks_root.rglob("*") if path.is_file() and path.name != ".gitkeep"
    )
    if disk_image_count != expected_total:
        raise DatasetVerificationError(
            f"Disk image count mismatch: expected {expected_total}, found {disk_image_count}"
        )
    if disk_mask_count != expected_total:
        raise DatasetVerificationError(
            f"Disk mask count mismatch: expected {expected_total}, found {disk_mask_count}"
        )

    missing_counts = {col: int(df[col].isna().sum()) for col in LABELS_COLUMNS}
    elapsed = round(time.perf_counter() - start_time, 3)

    try:
        display_dir = raw_dir.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        display_dir = raw_dir.name

    return DatasetVerificationReport(
        raw_dir=display_dir,
        total_rows=len(df),
        split_counts=split_counts,
        class_counts=class_counts,
        missing_counts=missing_counts,
        unique_non_null_lesions=unique_lesions,
        checked_dimensions=check_dimensions,
        image_size=IMAGE_SIZE,
        mask_modes=tuple(sorted(mask_modes_seen)),
        elapsed_seconds=elapsed,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and verify the ISIC 2019 preprocessed leakage-free dataset."
    )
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
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    return args


def main(argv: list[str] | None = None) -> int:
    seed_everything(DEFAULT_SEED)
    args = parse_args(argv)

    if not args.verify_only:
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
    dim_label = (
        f"{report.image_size[0]}x{report.image_size[1]}"
        if report.checked_dimensions
        else "dimensions skipped"
    )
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

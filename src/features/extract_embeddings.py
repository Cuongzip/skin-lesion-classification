"""Extract and cache frozen timm backbone embeddings into aligned .npz archives."""

from __future__ import annotations

import argparse
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import timm
import torch
from numpy.typing import NDArray
from tqdm import tqdm

from src.config import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_SEED,
    EMBEDDINGS_DIR,
    EXPECTED_SPLIT_COUNTS,
    LABELS_CSV_PATH,
    NUM_CLASSES,
    RAW_DATA_DIR,
    SPLIT_NAMES,
)
from src.data.dataset import (
    ISICDataset,
    build_dataloader,
    canonicalize_backbone_name,
)
from src.data.leakage_check import load_verified_labels
from src.utils import ensure_dir, format_display_path, get_logger, seed_everything

logger = get_logger("src.features.extract_embeddings")

# Default three-backbone suite shared by UMAP, frozen baselines, and OOD screening.
DEFAULT_BACKBONES: Final[tuple[str, ...]] = (
    "mobilenetv3_large_100",
    "efficientnet_b0",
    "convnext_tiny",
)
H2_REQUIRED_KEYS: Final[frozenset[str]] = frozenset({"embeddings", "image_ids", "labels"})
# Default to single-process loading on Windows to avoid multiprocessing spawn overhead and errors.
DEFAULT_CLI_WORKERS: Final[int] = 0 if os.name == "nt" else 4


@dataclass(frozen=True)
class EmbeddingCacheArtifact:
    """Metadata summary emitted for each saved <backbone>_<split>.npz embedding cache."""

    backbone: str
    split: str
    output_path: str
    num_samples: int
    embedding_dim: int
    device: str
    use_amp: bool
    elapsed_seconds: float
    skipped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve execution device ('auto', 'cuda', or 'cpu') with explicit CUDA validation."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested device='cuda', but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if device == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device {device!r}; expected 'auto', 'cuda', or 'cpu'.")


def get_embedding_cache_path(
    backbone_name: str,
    split: str,
    embeddings_dir: Path = EMBEDDINGS_DIR,
) -> Path:
    """Build canonical cache path <embeddings_dir>/<backbone>_<split>.npz."""
    if split not in SPLIT_NAMES:
        raise ValueError(f"Expected split in {SPLIT_NAMES}, got: {split!r}")
    canonical = canonicalize_backbone_name(backbone_name)
    return Path(embeddings_dir) / f"{canonical}_{split}.npz"


def build_frozen_feature_extractor(
    backbone_name: str,
    *,
    pretrained: bool = True,
    device: torch.device,
) -> torch.nn.Module:
    """Instantiate a frozen timm global-pooling backbone in evaluation mode."""
    canonical = canonicalize_backbone_name(backbone_name)
    model = timm.create_model(canonical, pretrained=pretrained, num_classes=0)
    for param in model.parameters():
        param.requires_grad_(False)
    model.to(device)
    model.eval()
    return model


def _extract_expected_h2_targets(split_df: pd.DataFrame) -> tuple[NDArray[np.str_], NDArray[np.int64]]:
    """Validate split_df columns and extract normalized image_ids and canonical int64 labels."""
    required_cols = {"image", "label"}
    missing_cols = sorted(required_cols - set(split_df.columns))
    if missing_cols:
        raise ValueError(f"split_df missing required columns: {missing_cols}")
    if split_df.empty:
        raise ValueError("split_df must not be empty.")
    if split_df["image"].isna().any():
        raise ValueError("split_df column 'image' contains missing values.")

    normalized_ids = split_df["image"].astype(str).str.strip()
    if (normalized_ids == "").any():
        raise ValueError("split_df column 'image' contains empty or whitespace-only image IDs.")
    if not normalized_ids.is_unique:
        duplicate_ids = sorted(normalized_ids[normalized_ids.duplicated()].unique())[:5]
        raise ValueError(f"split_df column 'image' contains duplicate image IDs: {duplicate_ids}")

    invalid_labels = set(split_df["label"].dropna().astype(str).unique()) - set(CLASS_NAMES)
    if split_df["label"].isna().any() or invalid_labels:
        raise ValueError(f"split_df contains unexpected or missing class labels: {sorted(invalid_labels)}")

    expected_ids = normalized_ids.to_numpy(dtype=str)
    expected_labels = split_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    return expected_ids, expected_labels


def validate_h2_arrays(
    embeddings: NDArray[Any],
    image_ids: NDArray[Any],
    labels: NDArray[Any],
    *,
    expected_image_ids: NDArray[Any] | None = None,
    expected_labels: NDArray[Any] | None = None,
    context: str = "H2 cache",
) -> None:
    """Verify strict embedding dtypes, non-empty shapes, finiteness, label bounds, and row alignment."""
    if embeddings.dtype != np.float32:
        raise ValueError(f"{context}: expected embeddings dtype float32, got {embeddings.dtype}")
    if embeddings.ndim != 2 or embeddings.shape[0] < 1 or embeddings.shape[1] < 2:
        raise ValueError(
            f"{context}: expected non-empty 2D embeddings with N >= 1 and D >= 2, got shape {embeddings.shape}"
        )
    if not np.isfinite(embeddings).all():
        raise ValueError(f"{context}: embeddings contain NaN or Inf values.")
    norms = np.linalg.norm(embeddings, axis=1)
    if (norms <= 1e-12).any():
        raise ValueError(f"{context}: embeddings contain zero-norm rows.")

    if image_ids.dtype.kind not in {"U", "S"}:
        raise ValueError(f"{context}: image_ids must have string dtype, got {image_ids.dtype}")
    if image_ids.shape != (embeddings.shape[0],):
        raise ValueError(f"{context}: image_ids shape {image_ids.shape} mismatches rows {embeddings.shape[0]}")

    id_strings = image_ids.astype(str, copy=False)
    stripped_ids = [item.strip() for item in id_strings.tolist()]
    if any(not item for item in stripped_ids):
        raise ValueError(f"{context}: image_ids contain empty or whitespace-only values.")
    if len(set(stripped_ids)) != len(stripped_ids):
        raise ValueError(f"{context}: image_ids contain duplicate entries.")

    if labels.dtype != np.int64 or labels.shape != (embeddings.shape[0],):
        raise ValueError(
            f"{context}: expected labels int64 shape ({embeddings.shape[0]},), got {labels.dtype} {labels.shape}"
        )
    if (labels < 0).any() or (labels >= NUM_CLASSES).any():
        raise ValueError(
            f"{context}: labels must be in [0, {NUM_CLASSES - 1}], got range [{int(labels.min())}, {int(labels.max())}]"
        )

    if expected_image_ids is not None and not np.array_equal(id_strings, expected_image_ids.astype(str, copy=False)):
        raise ValueError(f"{context}: image_ids do not align with labels.csv row order.")
    if expected_labels is not None and not np.array_equal(labels, expected_labels):
        raise ValueError(f"{context}: labels do not match H1 CLASS_TO_IDX ordering.")


def save_h2_npz(
    output_path: Path,
    *,
    embeddings: NDArray[Any],
    image_ids: NDArray[Any],
    labels: NDArray[Any],
    compressed: bool = True,
) -> Path:
    """Validate without lossy casting and atomically write embedding arrays to .npz."""
    emb_arr = np.asarray(embeddings)
    ids_arr = np.asarray(image_ids)
    labels_arr = np.asarray(labels)
    validate_h2_arrays(emb_arr, ids_arr, labels_arr, context=output_path.name)

    emb_f32 = np.ascontiguousarray(emb_arr, dtype=np.float32)
    ids_str = np.ascontiguousarray(ids_arr.astype(str, copy=False))
    labels_i64 = np.ascontiguousarray(labels_arr, dtype=np.int64)

    ensure_dir(output_path.parent)
    tmp_path: Path | None = None
    saver = np.savez_compressed if compressed else np.savez
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            saver(handle, embeddings=emb_f32, image_ids=ids_str, labels=labels_i64)
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return output_path


def verify_h2_npz_file(
    npz_path: Path,
    split_df: pd.DataFrame,
) -> tuple[int, int]:
    """Read an embedding .npz file with allow_pickle=False and verify alignment against split_df."""
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing H2 embedding file: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as archive:
        actual_keys = set(archive.files)
        if actual_keys != H2_REQUIRED_KEYS:
            raise ValueError(f"{npz_path.name}: expected keys {sorted(H2_REQUIRED_KEYS)}, got {sorted(actual_keys)}")
        embeddings = archive["embeddings"]
        image_ids = archive["image_ids"]
        labels = archive["labels"]

    expected_ids, expected_labels = _extract_expected_h2_targets(split_df)
    validate_h2_arrays(
        embeddings,
        image_ids,
        labels,
        expected_image_ids=expected_ids,
        expected_labels=expected_labels,
        context=npz_path.name,
    )
    return int(embeddings.shape[0]), int(embeddings.shape[1])


def extract_split_embeddings(
    model: torch.nn.Module,
    split_df: pd.DataFrame,
    split: str,
    *,
    backbone_name: str,
    raw_dir: Path = RAW_DATA_DIR,
    batch_size: int = 64,
    num_workers: int = 0,
    device: torch.device,
    use_amp: bool = True,
    show_progress: bool = False,
) -> tuple[NDArray[np.float32], NDArray[np.str_], NDArray[np.int64]]:
    """Run deterministic inference over one split and return (embeddings, image_ids, labels)."""
    # Frozen embedding extraction must always use deterministic eval transforms without shuffling.
    dataset = ISICDataset(
        split_df,
        split=split,
        raw_dir=raw_dir,
        backbone_name=backbone_name,
        aug_level="none",
    )
    loader = build_dataloader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    amp_enabled = use_amp and (device.type == "cuda")
    feature_chunks: list[NDArray[np.float32]] = []
    collected_ids: list[str] = []
    collected_labels: list[NDArray[np.int64]] = []

    iterator: Any = loader
    if show_progress:
        iterator = tqdm(loader, desc=f"{backbone_name} [{split}]", unit="batch")

    model.eval()
    with torch.inference_mode():
        for batch in iterator:
            images = batch["image"].to(device, non_blocking=(device.type == "cuda"))
            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                features = model(images)
            if features.ndim > 2:
                features = features.flatten(start_dim=1)
            feature_chunks.append(features.float().cpu().numpy().astype(np.float32, copy=False))
            collected_ids.extend(str(img_id) for img_id in batch["image_id"])
            collected_labels.append(batch["label"].cpu().numpy().astype(np.int64, copy=False))

    embeddings: NDArray[np.float32] = np.concatenate(feature_chunks, axis=0).astype(np.float32, copy=False)
    image_ids: NDArray[np.str_] = np.asarray(collected_ids, dtype=str)
    labels: NDArray[np.int64] = np.concatenate(collected_labels, axis=0).astype(np.int64, copy=False)

    expected_ids, expected_labels = _extract_expected_h2_targets(split_df)
    validate_h2_arrays(
        embeddings,
        image_ids,
        labels,
        expected_image_ids=expected_ids,
        expected_labels=expected_labels,
        context=f"{backbone_name}_{split}",
    )
    return embeddings, image_ids, labels


def _find_duplicates(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    duplicates: list[str] = []
    for item in items:
        if item in seen and item not in duplicates:
            duplicates.append(item)
        seen.add(item)
    return duplicates


def extract_and_cache_embeddings(
    *,
    backbones: Sequence[str] = DEFAULT_BACKBONES,
    splits: Sequence[str] = SPLIT_NAMES,
    raw_dir: Path = RAW_DATA_DIR,
    labels_path: Path = LABELS_CSV_PATH,
    embeddings_dir: Path = EMBEDDINGS_DIR,
    expected_splits: Mapping[str, int] | None = EXPECTED_SPLIT_COUNTS,
    pretrained: bool = True,
    batch_size: int = 64,
    num_workers: int = 0,
    device: str = "auto",
    use_amp: bool = True,
    force: bool = False,
    compressed: bool = True,
    show_progress: bool = False,
    seed: int = DEFAULT_SEED,
) -> list[EmbeddingCacheArtifact]:
    """Extract and validate frozen embedding caches across requested backbones and splits."""
    seed_everything(seed)
    if not backbones:
        raise ValueError("backbones must contain at least one model name.")
    canonical_backbones = [canonicalize_backbone_name(raw_backbone) for raw_backbone in backbones]
    dup_backbones = _find_duplicates(canonical_backbones)
    if dup_backbones:
        raise ValueError(f"Duplicate backbones are not allowed (after canonicalization): {dup_backbones}")

    if not splits:
        raise ValueError("splits must contain at least one split name.")
    invalid_splits = [s for s in splits if s not in SPLIT_NAMES]
    if invalid_splits:
        raise ValueError(f"Unsupported split names: {invalid_splits}")
    dup_splits = _find_duplicates(splits)
    if dup_splits:
        raise ValueError(f"Duplicate splits are not allowed: {dup_splits}")

    resolved_device = resolve_device(device)
    amp_active = use_amp and (resolved_device.type == "cuda")
    verified_df = load_verified_labels(
        labels_path=labels_path,
        expected_splits=expected_splits,
    )
    split_frames = {
        split_name: verified_df.loc[verified_df["split"] == split_name].reset_index(drop=True) for split_name in splits
    }

    artifacts: list[EmbeddingCacheArtifact] = []
    for canonical in canonical_backbones:
        pending_splits: list[str] = []

        for split_name in splits:
            out_path = get_embedding_cache_path(canonical, split_name, embeddings_dir)
            if out_path.is_file() and not force:
                n_rows, dim = verify_h2_npz_file(out_path, split_frames[split_name])
                logger.info(
                    "Verified existing cache %s (%dx%d); skipping extraction.",
                    out_path.name,
                    n_rows,
                    dim,
                )
                artifacts.append(
                    EmbeddingCacheArtifact(
                        backbone=canonical,
                        split=split_name,
                        output_path=format_display_path(out_path),
                        num_samples=n_rows,
                        embedding_dim=dim,
                        device=str(resolved_device),
                        use_amp=amp_active,
                        elapsed_seconds=0.0,
                        skipped=True,
                    )
                )
            else:
                pending_splits.append(split_name)

        if not pending_splits:
            continue

        logger.info(
            "Loading frozen backbone '%s' (pretrained=%s) on %s (amp=%s)...",
            canonical,
            pretrained,
            resolved_device,
            amp_active,
        )
        model = build_frozen_feature_extractor(
            canonical,
            pretrained=pretrained,
            device=resolved_device,
        )
        try:
            for split_name in pending_splits:
                t0 = time.perf_counter()
                out_path = get_embedding_cache_path(canonical, split_name, embeddings_dir)
                embeddings, image_ids, labels = extract_split_embeddings(
                    model,
                    split_frames[split_name],
                    split_name,
                    backbone_name=canonical,
                    raw_dir=raw_dir,
                    batch_size=batch_size,
                    num_workers=num_workers,
                    device=resolved_device,
                    use_amp=amp_active,
                    show_progress=show_progress,
                )
                save_h2_npz(
                    out_path,
                    embeddings=embeddings,
                    image_ids=image_ids,
                    labels=labels,
                    compressed=compressed,
                )
                n_rows, dim = verify_h2_npz_file(out_path, split_frames[split_name])
                elapsed = round(time.perf_counter() - t0, 2)
                logger.info(
                    "Saved %s (%dx%d float32) in %.2fs.",
                    out_path.name,
                    n_rows,
                    dim,
                    elapsed,
                )
                artifacts.append(
                    EmbeddingCacheArtifact(
                        backbone=canonical,
                        split=split_name,
                        output_path=format_display_path(out_path),
                        num_samples=n_rows,
                        embedding_dim=dim,
                        device=str(resolved_device),
                        use_amp=amp_active,
                        elapsed_seconds=elapsed,
                        skipped=False,
                    )
                )
        finally:
            del model
            if resolved_device.type == "cuda":
                torch.cuda.empty_cache()

    return artifacts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract frozen timm backbone embeddings into aligned .npz caches.")
    parser.add_argument(
        "--backbones",
        nargs="+",
        default=list(DEFAULT_BACKBONES),
        help="One or more timm backbone names (default: mobilenetv3_large_100, efficientnet_b0, convnext_tiny).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=SPLIT_NAMES,
        default=list(SPLIT_NAMES),
        help="Dataset splits to extract (default: train val test).",
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--labels-csv", type=Path, default=LABELS_CSV_PATH)
    parser.add_argument("--embeddings-dir", type=Path, default=EMBEDDINGS_DIR)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_CLI_WORKERS,
        help="DataLoader worker processes (default: 0 on Windows, 4 on POSIX).",
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA fp16 autocast.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing .npz files.")
    parser.add_argument(
        "--uncompressed",
        action="store_true",
        help="Use np.savez instead of np.savez_compressed.",
    )
    parser.add_argument("--progress", action="store_true", help="Show tqdm progress bars.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.workers < 0:
        parser.error("--workers must be >= 0")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    artifacts = extract_and_cache_embeddings(
        backbones=args.backbones,
        splits=args.splits,
        raw_dir=args.raw_dir,
        labels_path=args.labels_csv,
        embeddings_dir=args.embeddings_dir,
        batch_size=args.batch_size,
        num_workers=args.workers,
        device=args.device,
        use_amp=not args.no_amp,
        force=args.force,
        compressed=not args.uncompressed,
        show_progress=args.progress,
        seed=args.seed,
    )
    total_written = sum(1 for item in artifacts if not item.skipped)
    total_skipped = sum(1 for item in artifacts if item.skipped)
    logger.info(
        "Completed H2 embedding extraction: %d written, %d verified-existing.",
        total_written,
        total_skipped,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

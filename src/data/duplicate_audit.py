"""Perceptual pHash and frozen-embedding cosine audit for missing-lesion rows."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import tempfile
import time
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError

from src.config import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_SEED,
    EMBEDDINGS_DIR,
    EXPECTED_SPLIT_COUNTS,
    IMAGE_SIZE,
    RAW_DATA_DIR,
    SPLIT_NAMES,
    TABLES_DIR,
)
from src.data.leakage_check import (
    LeakageAuditError,
    SplitLeakageReport,
    load_verified_labels_with_report,
    make_train_cv_splits,
    normalize_optional_lesion_ids,
)
from src.utils import (
    ensure_dir,
    format_display_path,
    get_logger,
    resolve_relative_path,
    seed_everything,
)

if TYPE_CHECKING:
    import imagehash

logger = get_logger("src.data.duplicate_audit")

DEFAULT_AUDIT_CSV_PATH: Final[Path] = TABLES_DIR / "missing_lesion_audit.csv"
DEFAULT_AUDIT_SUMMARY_JSON_PATH: Final[Path] = TABLES_DIR / "missing_lesion_audit_summary.json"
DEFAULT_BACKBONE: Final[str] = "mobilenetv3_large_100"
DEFAULT_PHASH_MAX_DIST: Final[int] = 6
DEFAULT_PHASH_COSINE_MIN_SIM: Final[float] = 0.85
DEFAULT_JOINT_PHASH_MAX_DIST: Final[int] = 10
DEFAULT_COSINE_MIN_SIM: Final[float] = 0.96

BACKBONE_NPZ_ALIASES: Final[dict[str, tuple[str, ...]]] = {
    "mobilenetv3_large_100": ("mobilenetv3_large_100", "mobilenetv3_large"),
}

AUDIT_CSV_COLUMNS: Final[tuple[str, ...]] = (
    "query_image",
    "query_split",
    "query_label",
    "query_lesion_id",
    "query_cluster_id",
    "reference_split",
    "audit_scope",
    "matched_image",
    "matched_label",
    "matched_lesion_id",
    "same_label",
    "matched_phash_distance",
    "matched_cosine_similarity",
    "min_phash_distance",
    "min_phash_image",
    "max_cosine_similarity",
    "max_cosine_image",
    "is_suspected_duplicate",
    "flag_reason",
    "backbone",
)

_POPCOUNT_LUT: Final[NDArray[np.uint8]] = np.array(
    [bin(byte_val).count("1") for byte_val in range(256)], dtype=np.uint8
)


@dataclass(frozen=True)
class DuplicateThresholds:
    """Pair-level perceptual and semantic cutoffs calibrated strictly on train."""

    phash_max_dist: int
    phash_cosine_min_sim: float
    cosine_min_sim: float
    joint_phash_max_dist: int
    joint_cosine_min_sim: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibrated thresholds to a plain dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class TrainReferenceStats:
    """Empirical intra-lesion vs 1-NN inter-lesion similarity quantiles on train."""

    n_sampled_inter_queries: int
    n_intra_queries: int
    inter_1nn_cosine_p95: float | None
    inter_1nn_cosine_p99: float | None
    inter_1nn_cosine_p995: float | None
    intra_best_cosine_p50: float | None
    inter_1nn_phash_p01: float | None
    intra_best_phash_p50: float | None

    @classmethod
    def empty(cls) -> TrainReferenceStats:
        """Build an empty reference stats record when train lacks enough known lesions."""
        return cls(
            n_sampled_inter_queries=0,
            n_intra_queries=0,
            inter_1nn_cosine_p95=None,
            inter_1nn_cosine_p99=None,
            inter_1nn_cosine_p995=None,
            intra_best_cosine_p50=None,
            inter_1nn_phash_p01=None,
            intra_best_phash_p50=None,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize train reference quantiles to a plain dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class LeakageAuditReport:
    """Summary metrics, calibrated thresholds, and flagged test IDs from a duplicate audit."""

    split_report: SplitLeakageReport
    cv_splits_verified: int
    embedding_source: str
    backbone: str
    embedding_dim: int
    thresholds: DuplicateThresholds
    train_reference: TrainReferenceStats
    audited_rows_written: int
    flagged_counts_by_split: dict[str, int]
    flagged_counts_by_scope: dict[str, int]
    suspected_test_images: tuple[str, ...]
    output_csv: str
    output_summary_json: str
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full audit report to a plain dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class _PreparedAuditData:
    """Aligned metadata arrays, L2-normalized embeddings, and packed 64-bit pHashes."""

    images: NDArray[Any]
    splits: NDArray[Any]
    labels: NDArray[Any]
    lesions_optional: pd.Series
    lesions_display: NDArray[Any]
    clusters: NDArray[Any]
    unit_embeddings: NDArray[np.float32]
    packed_phashes: NDArray[np.uint8]


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _write_csv_atomic(df: pd.DataFrame, path: Path) -> Path:
    ensure_dir(path.parent)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            df.to_csv(handle, index=False, lineterminator="\n")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def _write_json_atomic(data: Mapping[str, Any], path: Path) -> Path:
    ensure_dir(path.parent)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(
                dict(data),
                handle,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                default=_json_default,
            )
            handle.write("\n")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def _import_imagehash() -> Any:
    try:
        import imagehash as imagehash_mod
    except ModuleNotFoundError as exc:
        raise LeakageAuditError(
            "Missing optional dependency 'imagehash' required for perceptual pHash computation. "
            "Install it with 'pip install imagehash'."
        ) from exc
    return imagehash_mod


def _compute_cosine_and_phash_matrices(
    query_unit_emb: NDArray[np.float32],
    candidate_unit_emb: NDArray[np.float32],
    query_phashes: NDArray[np.uint8],
    candidate_phashes: NDArray[np.uint8],
) -> tuple[NDArray[np.float32], NDArray[np.int32]]:
    cosine_matrix = np.clip(query_unit_emb @ candidate_unit_emb.T, -1.0, 1.0).astype(np.float32, copy=False)
    xor_bytes = query_phashes[:, None, :] ^ candidate_phashes[None, :, :]
    phash_distances = _POPCOUNT_LUT[xor_bytes].sum(axis=-1, dtype=np.int32)
    return cosine_matrix, phash_distances


def _resolve_safe_image_paths(df: pd.DataFrame, raw_dir: Path) -> list[Path]:
    if "image_path" not in df.columns:
        raise LeakageAuditError("Column 'image_path' is required to scan images.")
    if df["image_path"].isna().any():
        raise LeakageAuditError("Column 'image_path' contains missing values.")

    raw_root = raw_dir.resolve()
    resolved_paths: list[Path] = []
    for raw_rel in df["image_path"].astype(str).str.strip():
        try:
            resolved = resolve_relative_path(raw_rel, root=raw_root)
        except ValueError as exc:
            raise LeakageAuditError(f"Invalid image_path '{raw_rel}': {exc}") from exc
        resolved_paths.append(resolved)
    return resolved_paths


def _hash_single_image(img_path: Path) -> NDArray[np.uint8]:
    imagehash_mod = _import_imagehash()
    if not img_path.is_file():
        raise LeakageAuditError(f"Missing image file during pHash scan: {img_path}")
    try:
        with Image.open(img_path) as img:
            digest = imagehash_mod.phash(img)
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        raise LeakageAuditError(f"Corrupted image {img_path.name}: {exc}") from exc
    return np.packbits(np.asarray(digest.hash, dtype=np.uint8).ravel())


def compute_image_phashes(
    df: pd.DataFrame,
    *,
    raw_dir: Path = RAW_DATA_DIR,
    max_workers: int = 16,
) -> NDArray[np.uint8]:
    """Compute 64-bit DCT perceptual hashes packed into (N, 8) uint8 rows."""
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")
    if "image_path" not in df.columns:
        raise LeakageAuditError("Column 'image_path' is required to compute pHashes.")
    if df.empty:
        return np.empty((0, 8), dtype=np.uint8)

    _import_imagehash()
    paths = _resolve_safe_image_paths(df, raw_dir)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
    try:
        packed_rows = list(pool.map(_hash_single_image, paths))
    except Exception:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    return np.vstack(packed_rows).astype(np.uint8, copy=False)


def _validate_embedding_matrix(matrix: NDArray[Any], context: str) -> NDArray[np.float32]:
    try:
        arr = np.asarray(matrix, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise LeakageAuditError(f"{context}: embeddings must be numeric float32-compatible values: {exc}") from exc
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise LeakageAuditError(f"{context}: expected 2D embeddings with D >= 2, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise LeakageAuditError(f"{context}: embeddings contain NaN or infinite values.")
    norms = np.linalg.norm(arr, axis=1)
    if (norms <= 1e-12).any():
        raise LeakageAuditError(f"{context}: embeddings contain zero-norm vectors.")
    return arr


def load_h2_embeddings(
    df: pd.DataFrame,
    *,
    embeddings_dir: Path = EMBEDDINGS_DIR,
    backbone: str = DEFAULT_BACKBONE,
) -> NDArray[np.float32] | None:
    """Load H2 <backbone>_<split>.npz caches aligned to df, or return None when absent."""
    required = {"image", "label", "split"}
    missing_cols = sorted(required - set(df.columns))
    if missing_cols:
        raise LeakageAuditError(f"Missing columns for H2 embedding lookup: {missing_cols}")

    for column_name in ("image", "label", "split"):
        if df[column_name].isna().any():
            raise LeakageAuditError(f"Column '{column_name}' contains missing values.")
    if (df["image"].astype(str).str.strip() == "").any():
        raise LeakageAuditError("Column 'image' contains empty or whitespace-only IDs.")

    invalid_splits = set(df["split"].unique()) - set(SPLIT_NAMES)
    if invalid_splits:
        raise LeakageAuditError(f"Unexpected split values: {sorted(str(v) for v in invalid_splits)}")
    invalid_labels = set(df["label"].unique()) - set(CLASS_NAMES)
    if invalid_labels:
        raise LeakageAuditError(f"Unexpected class labels: {sorted(str(v) for v in invalid_labels)}")

    if not embeddings_dir.is_dir():
        return None

    candidates = BACKBONE_NPZ_ALIASES.get(backbone, (backbone,))
    chosen_paths: dict[str, Path] | None = None
    for prefix in candidates:
        split_paths = {name: embeddings_dir / f"{prefix}_{name}.npz" for name in SPLIT_NAMES}
        existing = [path for path in split_paths.values() if path.is_file()]
        if 0 < len(existing) < len(SPLIT_NAMES):
            raise LeakageAuditError(f"Partial H2 embedding cache for '{prefix}': found {[p.name for p in existing]}")
        if len(existing) == len(SPLIT_NAMES):
            chosen_paths = split_paths
            break

    if chosen_paths is None:
        return None

    expected_keys = {"embeddings", "image_ids", "labels"}
    split_arrays: dict[str, NDArray[np.float32]] = {}
    split_positions: dict[str, NDArray[np.intp]] = {}
    feature_dim: int | None = None

    for split_name in SPLIT_NAMES:
        npz_path = chosen_paths[split_name]
        try:
            with np.load(npz_path, allow_pickle=False) as archive:
                actual_keys = set(archive.files)
                if actual_keys != expected_keys:
                    missing_keys = sorted(expected_keys - actual_keys)
                    extra_keys = sorted(actual_keys - expected_keys)
                    raise LeakageAuditError(
                        f"{npz_path.name} violates H2 keys: missing={missing_keys}, extra={extra_keys}"
                    )
                raw_embeddings = archive["embeddings"]
                raw_image_ids = archive["image_ids"]
                raw_labels = archive["labels"]
        except (OSError, ValueError, zipfile.BadZipFile, EOFError) as exc:
            raise LeakageAuditError(
                f"{npz_path.name} could not be loaded safely (corrupt archive or pickled arrays): {exc}"
            ) from exc

        if raw_embeddings.dtype != np.float32:
            raise LeakageAuditError(f"{npz_path.name} embeddings must have dtype float32, got {raw_embeddings.dtype}")
        if raw_image_ids.dtype.kind not in {"U", "S"}:
            raise LeakageAuditError(f"{npz_path.name} image_ids must have string dtype, got {raw_image_ids.dtype}")
        if raw_labels.dtype != np.int64:
            raise LeakageAuditError(f"{npz_path.name} labels must have dtype int64, got {raw_labels.dtype}")

        emb = _validate_embedding_matrix(raw_embeddings, npz_path.name)
        image_ids = raw_image_ids.astype(str, copy=False)

        if feature_dim is None:
            feature_dim = int(emb.shape[1])
        elif emb.shape[1] != feature_dim:
            raise LeakageAuditError(f"{npz_path.name} dimension {emb.shape[1]} mismatches {feature_dim}")

        mask = (df["split"] == split_name).to_numpy()
        positions = np.flatnonzero(mask)
        expected_ids = df.loc[mask, "image"].astype(str).str.strip().to_numpy(dtype=str)
        expected_labels = df.loc[mask, "label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)

        if len(emb) != len(positions):
            raise LeakageAuditError(f"{npz_path.name} row count {len(emb)} mismatches {len(positions)} in labels.csv")
        if image_ids.shape != (len(positions),) or not np.array_equal(image_ids, expected_ids):
            raise LeakageAuditError(f"{npz_path.name} image_ids do not align with {split_name} row order in labels.csv")
        if raw_labels.ndim != 1 or not np.array_equal(raw_labels, expected_labels):
            raise LeakageAuditError(f"{npz_path.name} labels do not match H1 CLASS_TO_IDX ordering for {split_name}")

        split_arrays[split_name] = emb
        split_positions[split_name] = positions

    if feature_dim is None:
        raise LeakageAuditError("No split embeddings were loaded from H2 cache.")

    assembled = np.empty((len(df), feature_dim), dtype=np.float32)
    for split_name in SPLIT_NAMES:
        assembled[split_positions[split_name]] = split_arrays[split_name]
    return assembled


def extract_timm_embeddings(
    df: pd.DataFrame,
    *,
    raw_dir: Path = RAW_DATA_DIR,
    backbone: str = DEFAULT_BACKBONE,
    pretrained: bool = True,
    batch_size: int = 64,
    max_workers: int = 16,
    device: str = "auto",
) -> NDArray[np.float32]:
    """Extract deterministic frozen backbone embeddings in memory without writing .npz files."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Unsupported device '{device}'; expected 'auto', 'cpu', or 'cuda'.")
    if "image_path" not in df.columns:
        raise LeakageAuditError("Column 'image_path' is required to extract embeddings.")

    paths = _resolve_safe_image_paths(df, raw_dir) if not df.empty else []

    try:
        import timm
        import torch
        from timm.data.config import resolve_data_config
        from timm.data.transforms_factory import create_transform
    except ModuleNotFoundError as exc:
        raise LeakageAuditError(
            f"Missing optional dependency '{exc.name}' required for on-the-fly embedding extraction. "
            f"Install torch and timm, or provide H2 .npz caches under {EMBEDDINGS_DIR.name}/."
        ) from exc

    if device == "auto":
        resolved_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        if device == "cuda" and not torch.cuda.is_available():
            raise LeakageAuditError("Requested CUDA device, but torch.cuda.is_available() is False.")
        resolved_device = torch.device(device)

    model = timm.create_model(backbone, pretrained=False if df.empty else pretrained, num_classes=0)
    model.to(resolved_device)
    model.eval()

    if df.empty:
        num_features = int(getattr(model, "num_features", 0) or 1280)
        return np.empty((0, num_features), dtype=np.float32)

    resolve_cfg = cast(Callable[..., dict[str, Any]], resolve_data_config)
    data_cfg = resolve_cfg({}, model=model)
    transform = create_transform(
        **{
            **data_cfg,
            "input_size": (3, IMAGE_SIZE[0], IMAGE_SIZE[1]),
            "crop_pct": 1.0,
            "is_training": False,
        }
    )

    def _load_tensor(img_path: Path) -> Any:
        if not img_path.is_file():
            raise LeakageAuditError(f"Missing image file during embedding scan: {img_path}")
        try:
            with Image.open(img_path) as img:
                rgb = img.convert("RGB")
                return transform(rgb)
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            raise LeakageAuditError(f"Corrupted image {img_path.name}: {exc}") from exc

    batches_out: list[NDArray[np.float32]] = []

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
    try:
        with torch.inference_mode():
            for start in range(0, len(paths), batch_size):
                chunk_paths = paths[start : start + batch_size]
                tensors = list(pool.map(_load_tensor, chunk_paths))
                batch_tensor = torch.stack(tensors, dim=0).to(resolved_device)
                features = model(batch_tensor)
                if features.ndim > 2:
                    features = features.flatten(1)
                batches_out.append(features.detach().cpu().to(torch.float32).numpy())
    except Exception:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    combined = np.vstack(batches_out)
    return _validate_embedding_matrix(combined, f"timm:{backbone}")


def _resolve_phashes(
    df: pd.DataFrame,
    *,
    raw_dir: Path,
    max_workers: int,
    precomputed_phashes: Mapping[str, NDArray[np.uint8] | imagehash.ImageHash] | None,
) -> NDArray[np.uint8]:
    if precomputed_phashes is None:
        return compute_image_phashes(df, raw_dir=raw_dir, max_workers=max_workers)
    if df.empty:
        return np.empty((0, 8), dtype=np.uint8)

    rows: list[NDArray[np.uint8]] = []
    for image_id in df["image"].astype(str).str.strip():
        if image_id not in precomputed_phashes:
            raise LeakageAuditError(f"Missing precomputed pHash for image '{image_id}'.")
        raw_val: Any = precomputed_phashes[image_id]
        raw_hash_attr = getattr(raw_val, "hash", None)
        if raw_hash_attr is not None and isinstance(raw_hash_attr, np.ndarray):
            packed = np.packbits(raw_hash_attr.ravel())
            if packed.dtype != np.uint8 or packed.shape != (8,):
                raise LeakageAuditError(f"Expected 64-bit ImageHash for '{image_id}', got packed shape {packed.shape}")
            rows.append(packed)
            continue
        arr = np.asarray(raw_val)
        if arr.dtype != np.uint8 or arr.shape != (8,):
            raise LeakageAuditError(f"Expected packed (8,) uint8 pHash for '{image_id}', got {arr.shape} {arr.dtype}")
        rows.append(arr.copy())
    return np.vstack(rows).astype(np.uint8, copy=False)


def _resolve_embeddings(
    df: pd.DataFrame,
    *,
    raw_dir: Path,
    embeddings_dir: Path,
    backbone: str,
    pretrained: bool,
    batch_size: int,
    max_workers: int,
    device: str,
    precomputed_embeddings: Mapping[str, NDArray[Any]] | None,
) -> tuple[NDArray[np.float32], str]:
    if precomputed_embeddings is not None:
        if df.empty:
            raise LeakageAuditError("Cannot resolve precomputed embeddings for an empty DataFrame.")
        rows: list[NDArray[np.float32]] = []
        expected_dim: int | None = None
        for image_id in df["image"].astype(str).str.strip():
            if image_id not in precomputed_embeddings:
                raise LeakageAuditError(f"Missing precomputed embedding for image '{image_id}'.")
            try:
                vec = np.asarray(precomputed_embeddings[image_id], dtype=np.float32)
            except (TypeError, ValueError) as exc:
                raise LeakageAuditError(f"Non-numeric precomputed embedding for '{image_id}': {exc}") from exc
            if vec.ndim != 1:
                raise LeakageAuditError(f"Expected 1D embedding for '{image_id}', got shape {vec.shape}")
            if expected_dim is None:
                expected_dim = int(vec.shape[0])
            elif vec.shape[0] != expected_dim:
                raise LeakageAuditError(
                    f"Inconsistent embedding dimension for '{image_id}': {vec.shape[0]} != {expected_dim}"
                )
            rows.append(vec)
        matrix = _validate_embedding_matrix(np.vstack(rows), "precomputed_embeddings")
        return matrix, "injected"

    cached = load_h2_embeddings(df, embeddings_dir=embeddings_dir, backbone=backbone)
    if cached is not None:
        return cached, "npz_cache"

    extracted = extract_timm_embeddings(
        df,
        raw_dir=raw_dir,
        backbone=backbone,
        pretrained=pretrained,
        batch_size=batch_size,
        max_workers=max_workers,
        device=device,
    )
    return extracted, "timm_on_the_fly"


def _compute_train_reference_stats(
    prepared: _PreparedAuditData,
    *,
    seed: int,
    max_inter_queries: int = 1_000,
) -> tuple[TrainReferenceStats, int]:
    """Estimate train-only 1-NN inter-lesion and best-sibling intra-lesion similarity."""
    train_known_mask = (prepared.splits == "train") & prepared.lesions_optional.notna().to_numpy()
    known_indices = np.flatnonzero(train_known_mask)
    if len(known_indices) < 2:
        return TrainReferenceStats.empty(), int(len(known_indices))

    known_lesions = prepared.lesions_optional.iloc[known_indices].astype(str).to_numpy()
    distinct_lesion_count = len(set(known_lesions.tolist()))
    if distinct_lesion_count < 2:
        return TrainReferenceStats.empty(), distinct_lesion_count

    rng = np.random.default_rng(seed)
    sample_count = min(max_inter_queries, len(known_indices))
    sampled_local = np.sort(rng.choice(len(known_indices), size=sample_count, replace=False))

    train_known_emb = prepared.unit_embeddings[known_indices]
    train_known_phashes = prepared.packed_phashes[known_indices]
    inter_cosine_maxima: list[NDArray[np.float32]] = []
    inter_phash_minima: list[NDArray[np.int32]] = []

    for start in range(0, len(sampled_local), 256):
        block_local = sampled_local[start : start + 256]
        cosine_block, phash_block = _compute_cosine_and_phash_matrices(
            train_known_emb[block_local],
            train_known_emb,
            train_known_phashes[block_local],
            train_known_phashes,
        )
        same_lesion_mask = known_lesions[block_local][:, None] == known_lesions[None, :]
        cosine_block[same_lesion_mask] = -2.0
        phash_block[same_lesion_mask] = 999

        inter_cosine_maxima.append(cosine_block.max(axis=1))
        inter_phash_minima.append(phash_block.min(axis=1))

    inter_cosine = np.concatenate(inter_cosine_maxima)
    inter_phash = np.concatenate(inter_phash_minima)

    intra_cosine_best: list[float] = []
    intra_phash_best: list[int] = []
    lesion_groups = pd.Series(np.arange(len(known_indices))).groupby(known_lesions).groups
    for group_positions in lesion_groups.values():
        pos_arr = np.asarray(list(group_positions), dtype=np.int64)
        if len(pos_arr) < 2:
            continue
        group_cosine, group_phash = _compute_cosine_and_phash_matrices(
            train_known_emb[pos_arr],
            train_known_emb[pos_arr],
            train_known_phashes[pos_arr],
            train_known_phashes[pos_arr],
        )
        np.fill_diagonal(group_cosine, -2.0)
        np.fill_diagonal(group_phash, 999)
        intra_cosine_best.extend(group_cosine.max(axis=1).tolist())
        intra_phash_best.extend(group_phash.min(axis=1).tolist())

    stats = TrainReferenceStats(
        n_sampled_inter_queries=int(len(inter_cosine)),
        n_intra_queries=int(len(intra_cosine_best)),
        inter_1nn_cosine_p95=round(float(np.quantile(inter_cosine, 0.95)), 6),
        inter_1nn_cosine_p99=round(float(np.quantile(inter_cosine, 0.99)), 6),
        inter_1nn_cosine_p995=round(float(np.quantile(inter_cosine, 0.995)), 6),
        intra_best_cosine_p50=(round(float(np.quantile(intra_cosine_best, 0.50)), 6) if intra_cosine_best else None),
        inter_1nn_phash_p01=round(float(np.quantile(inter_phash, 0.01)), 4),
        intra_best_phash_p50=(round(float(np.quantile(intra_phash_best, 0.50)), 4) if intra_phash_best else None),
    )
    return stats, distinct_lesion_count


def _calibrate_thresholds_on_train(
    train_ref: TrainReferenceStats,
    distinct_train_lesions: int,
    *,
    phash_max_dist: int,
    phash_cosine_min_sim: float | None,
    cosine_min_sim: float | None,
    joint_phash_max_dist: int,
) -> DuplicateThresholds:
    if cosine_min_sim is not None:
        effective_cosine = round(float(cosine_min_sim), 6)
        joint_cosine = round(min(effective_cosine, max(effective_cosine - 0.015, 0.92)), 6)
    elif distinct_train_lesions >= 100 and train_ref.inter_1nn_cosine_p995 is not None:
        effective_cosine = round(float(np.clip(train_ref.inter_1nn_cosine_p995, 0.94, 0.995)), 4)
        p99_floor = (
            train_ref.inter_1nn_cosine_p99 if train_ref.inter_1nn_cosine_p99 is not None else (effective_cosine - 0.015)
        )
        joint_cosine = round(
            float(np.clip(max(p99_floor, effective_cosine - 0.015), 0.92, effective_cosine)),
            4,
        )
    else:
        effective_cosine = DEFAULT_COSINE_MIN_SIM
        joint_cosine = round(max(effective_cosine - 0.015, 0.92), 4)

    # Require a train-calibrated semantic floor for non-zero pHash matches to reject vignette rings.
    if phash_cosine_min_sim is not None:
        effective_phash_cosine = round(float(phash_cosine_min_sim), 6)
    elif distinct_train_lesions >= 100 and train_ref.intra_best_cosine_p50 is not None:
        effective_phash_cosine = round(
            float(np.clip(train_ref.intra_best_cosine_p50, 0.80, min(0.90, joint_cosine))),
            4,
        )
    else:
        effective_phash_cosine = round(min(DEFAULT_PHASH_COSINE_MIN_SIM, joint_cosine), 4)

    return DuplicateThresholds(
        phash_max_dist=phash_max_dist,
        phash_cosine_min_sim=effective_phash_cosine,
        cosine_min_sim=effective_cosine,
        joint_phash_max_dist=joint_phash_max_dist,
        joint_cosine_min_sim=joint_cosine,
    )


def _flagged_candidate_priority(
    candidate_pos: int,
    *,
    phash_dist: int,
    rounded_cosine: float,
    matches_phash: bool,
    matches_cosine: bool,
    matches_joint: bool,
) -> tuple[int, int, int, float, float, int]:
    """Order flagged candidates by exact hash, multi-rule agreement, cosine hit, then distance."""
    is_exact_phash = int(phash_dist == 0)
    has_dual_evidence = int(matches_joint or (matches_phash and matches_cosine))
    primary_metric = -float(phash_dist) if (matches_phash and not matches_cosine) else rounded_cosine
    secondary_metric = rounded_cosine if (matches_phash and not matches_cosine) else -float(phash_dist)
    return (
        is_exact_phash,
        has_dual_evidence,
        int(matches_cosine),
        primary_metric,
        secondary_metric,
        -candidate_pos,
    )


def _evaluate_cross_split_scope(
    prepared: _PreparedAuditData,
    *,
    query_indices: NDArray[np.intp],
    candidate_indices: NDArray[np.intp],
    reference_split: str,
    audit_scope: str,
    thresholds: DuplicateThresholds,
    backbone_name: str,
    flagged_only: bool,
) -> list[dict[str, Any]]:
    if len(query_indices) == 0 or len(candidate_indices) == 0:
        return []

    # Pre-sort candidates lexicographically so argmax/argmin tie-breaks are platform-independent.
    candidate_order = np.argsort(prepared.images[candidate_indices], kind="mergesort")
    sorted_candidates = candidate_indices[candidate_order]
    candidate_unit_emb = prepared.unit_embeddings[sorted_candidates]
    candidate_phashes = prepared.packed_phashes[sorted_candidates]

    records: list[dict[str, Any]] = []
    for start in range(0, len(query_indices), 256):
        query_chunk = query_indices[start : start + 256]
        cosine_matrix, phash_matrix = _compute_cosine_and_phash_matrices(
            prepared.unit_embeddings[query_chunk],
            candidate_unit_emb,
            prepared.packed_phashes[query_chunk],
            candidate_phashes,
        )
        rounded_cosine = np.round(cosine_matrix.astype(np.float64), 6)

        best_phash_local = np.argmin(phash_matrix.astype(np.float64) * 10.0 - rounded_cosine, axis=1)
        best_cosine_local = np.argmax(rounded_cosine - phash_matrix.astype(np.float64) * 1e-9, axis=1)

        matches_phash = (phash_matrix == 0) | (
            (phash_matrix <= thresholds.phash_max_dist) & (cosine_matrix >= thresholds.phash_cosine_min_sim)
        )
        matches_cosine = cosine_matrix >= thresholds.cosine_min_sim
        matches_joint = (phash_matrix <= thresholds.joint_phash_max_dist) & (
            cosine_matrix >= thresholds.joint_cosine_min_sim
        )
        flagged_matrix = matches_phash | matches_cosine | matches_joint

        for row_offset, query_idx in enumerate(query_chunk.tolist()):
            is_flagged = bool(flagged_matrix[row_offset].any())
            if flagged_only and not is_flagged:
                continue

            if is_flagged:
                flagged_positions = np.flatnonzero(flagged_matrix[row_offset]).tolist()
                matched_local = max(
                    flagged_positions,
                    key=lambda pos: _flagged_candidate_priority(
                        pos,
                        phash_dist=int(phash_matrix[row_offset, pos]),
                        rounded_cosine=float(rounded_cosine[row_offset, pos]),
                        matches_phash=bool(matches_phash[row_offset, pos]),
                        matches_cosine=bool(matches_cosine[row_offset, pos]),
                        matches_joint=bool(matches_joint[row_offset, pos]),
                    ),
                )
                active_reasons: list[str] = []
                if bool(matches_phash[row_offset, matched_local]):
                    active_reasons.append("phash")
                if bool(matches_cosine[row_offset, matched_local]):
                    active_reasons.append("cosine")
                if bool(matches_joint[row_offset, matched_local]):
                    active_reasons.append("joint")
                flag_reason = "+".join(active_reasons)
            else:
                matched_local = int(best_cosine_local[row_offset])
                flag_reason = "none"

            min_phash_local = int(best_phash_local[row_offset])
            max_cosine_local = int(best_cosine_local[row_offset])

            matched_df_idx = int(sorted_candidates[matched_local])
            min_phash_df_idx = int(sorted_candidates[min_phash_local])
            max_cosine_df_idx = int(sorted_candidates[max_cosine_local])

            query_label = str(prepared.labels[query_idx])
            matched_label = str(prepared.labels[matched_df_idx])
            records.append(
                {
                    "query_image": str(prepared.images[query_idx]),
                    "query_split": str(prepared.splits[query_idx]),
                    "query_label": query_label,
                    "query_lesion_id": str(prepared.lesions_display[query_idx]),
                    "query_cluster_id": str(prepared.clusters[query_idx]),
                    "reference_split": reference_split,
                    "audit_scope": audit_scope,
                    "matched_image": str(prepared.images[matched_df_idx]),
                    "matched_label": matched_label,
                    "matched_lesion_id": str(prepared.lesions_display[matched_df_idx]),
                    "same_label": bool(query_label == matched_label),
                    "matched_phash_distance": int(phash_matrix[row_offset, matched_local]),
                    "matched_cosine_similarity": round(float(cosine_matrix[row_offset, matched_local]), 6),
                    "min_phash_distance": int(phash_matrix[row_offset, min_phash_local]),
                    "min_phash_image": str(prepared.images[min_phash_df_idx]),
                    "max_cosine_similarity": round(float(cosine_matrix[row_offset, max_cosine_local]), 6),
                    "max_cosine_image": str(prepared.images[max_cosine_df_idx]),
                    "is_suspected_duplicate": is_flagged,
                    "flag_reason": flag_reason,
                    "backbone": backbone_name,
                }
            )
    return records


def run_leakage_audit(
    *,
    raw_dir: Path = RAW_DATA_DIR,
    labels_path: Path | None = None,
    embeddings_dir: Path = EMBEDDINGS_DIR,
    output_csv: Path | None = DEFAULT_AUDIT_CSV_PATH,
    output_summary_json: Path | None = None,
    backbone: str = DEFAULT_BACKBONE,
    pretrained: bool = True,
    phash_max_dist: int = DEFAULT_PHASH_MAX_DIST,
    phash_cosine_min_sim: float | None = None,
    cosine_min_sim: float | None = None,
    joint_phash_max_dist: int = DEFAULT_JOINT_PHASH_MAX_DIST,
    cv_splits: int = 5,
    batch_size: int = 64,
    max_workers: int = 16,
    device: str = "auto",
    expected_splits: Mapping[str, int] | None = EXPECTED_SPLIT_COUNTS,
    precomputed_embeddings: Mapping[str, NDArray[Any]] | None = None,
    precomputed_phashes: Mapping[str, NDArray[np.uint8] | imagehash.ImageHash] | None = None,
    seed: int = DEFAULT_SEED,
) -> tuple[LeakageAuditReport, pd.DataFrame]:
    """Verify split disjointness and audit cross-split near-duplicates across train, val, and test."""
    if not 0 <= phash_max_dist <= 64:
        raise ValueError(f"phash_max_dist must be in [0, 64], got {phash_max_dist}")
    if not 0 <= joint_phash_max_dist <= 64:
        raise ValueError(f"joint_phash_max_dist must be in [0, 64], got {joint_phash_max_dist}")
    if phash_cosine_min_sim is not None and not -1.0 <= phash_cosine_min_sim <= 1.0:
        raise ValueError(f"phash_cosine_min_sim must be in [-1.0, 1.0], got {phash_cosine_min_sim}")
    if cosine_min_sim is not None and not -1.0 < cosine_min_sim <= 1.0:
        raise ValueError(f"cosine_min_sim must be in (-1.0, 1.0], got {cosine_min_sim}")
    if cv_splits < 0 or cv_splits == 1:
        raise ValueError(f"cv_splits must be 0 (skip) or >= 2, got {cv_splits}")

    start_time = time.perf_counter()
    seed_everything(seed)

    csv_target = (raw_dir / "labels.csv") if labels_path is None else labels_path
    df, split_report = load_verified_labels_with_report(csv_target, expected_splits=expected_splits)

    if cv_splits >= 2:
        train_only = df.loc[df["split"] == "train"].reset_index(drop=True)
        make_train_cv_splits(train_only, n_splits=cv_splits, shuffle=True, seed=seed)
        cv_verified = cv_splits
    else:
        cv_verified = 0

    phashes = _resolve_phashes(
        df,
        raw_dir=raw_dir,
        max_workers=max_workers,
        precomputed_phashes=precomputed_phashes,
    )
    embeddings, emb_source = _resolve_embeddings(
        df,
        raw_dir=raw_dir,
        embeddings_dir=embeddings_dir,
        backbone=backbone,
        pretrained=pretrained,
        batch_size=batch_size,
        max_workers=max_workers,
        device=device,
        precomputed_embeddings=precomputed_embeddings,
    )
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    unit_embeddings = (embeddings / norms).astype(np.float32, copy=False)
    lesions_optional = normalize_optional_lesion_ids(df["lesion_id"])

    prepared = _PreparedAuditData(
        images=df["image"].astype(str).str.strip().to_numpy(),
        splits=df["split"].astype(str).to_numpy(),
        labels=df["label"].astype(str).to_numpy(),
        lesions_optional=lesions_optional,
        lesions_display=lesions_optional.fillna("").astype(str).to_numpy(),
        clusters=df["cluster_id"].astype(str).to_numpy(),
        unit_embeddings=unit_embeddings,
        packed_phashes=phashes,
    )

    train_ref, distinct_train_lesions = _compute_train_reference_stats(prepared, seed=seed)
    thresholds = _calibrate_thresholds_on_train(
        train_ref,
        distinct_train_lesions,
        phash_max_dist=phash_max_dist,
        phash_cosine_min_sim=phash_cosine_min_sim,
        cosine_min_sim=cosine_min_sim,
        joint_phash_max_dist=joint_phash_max_dist,
    )

    is_train = prepared.splits == "train"
    is_val = prepared.splits == "val"
    is_test = prepared.splits == "test"
    is_eval = is_val | is_test
    is_missing = lesions_optional.isna().to_numpy()

    all_train_idx = np.flatnonzero(is_train)
    eval_missing_idx = np.flatnonzero(is_eval & is_missing)
    if len(eval_missing_idx) > 0 and len(all_train_idx) == 0:
        raise LeakageAuditError("Cannot audit cross-split duplicates when train split is empty.")

    backbone_label = "injected" if (emb_source == "injected" and backbone == DEFAULT_BACKBONE) else backbone

    scope_specs = (
        (
            "eval_missing_vs_all_train",
            "train",
            eval_missing_idx,
            all_train_idx,
            False,
        ),
        (
            "eval_known_vs_train_missing",
            "train",
            np.flatnonzero(is_eval & (~is_missing)),
            np.flatnonzero(is_train & is_missing),
            True,
        ),
        (
            "test_missing_vs_all_val",
            "val",
            np.flatnonzero(is_test & is_missing),
            np.flatnonzero(is_val),
            True,
        ),
        (
            "test_known_vs_val_missing",
            "val",
            np.flatnonzero(is_test & (~is_missing)),
            np.flatnonzero(is_val & is_missing),
            True,
        ),
    )

    combined_rows: list[dict[str, Any]] = []
    for scope_name, ref_split, q_indices, c_indices, only_flagged in scope_specs:
        combined_rows.extend(
            _evaluate_cross_split_scope(
                prepared,
                query_indices=q_indices,
                candidate_indices=c_indices,
                reference_split=ref_split,
                audit_scope=scope_name,
                thresholds=thresholds,
                backbone_name=backbone_label,
                flagged_only=only_flagged,
            )
        )

    if combined_rows:
        audit_df = pd.DataFrame(combined_rows, columns=list(AUDIT_CSV_COLUMNS))
        audit_df = audit_df.sort_values(
            by=[
                "is_suspected_duplicate",
                "matched_cosine_similarity",
                "matched_phash_distance",
                "query_split",
                "query_image",
                "reference_split",
            ],
            ascending=[False, False, True, True, True, True],
            kind="mergesort",
        ).reset_index(drop=True)
    else:
        audit_df = pd.DataFrame(columns=list(AUDIT_CSV_COLUMNS))

    summary_target = output_summary_json
    if summary_target is None and output_csv is not None:
        summary_target = output_csv.with_name(f"{output_csv.stem}_summary.json")

    if output_csv is not None:
        _write_csv_atomic(audit_df, output_csv)

    flagged_df = audit_df.loc[audit_df["is_suspected_duplicate"].astype(bool)]
    flagged_val_queries = set(flagged_df.loc[flagged_df["query_split"] == "val", "query_image"].astype(str))
    flagged_test_queries = sorted(set(flagged_df.loc[flagged_df["query_split"] == "test", "query_image"].astype(str)))
    flagged_by_split = {
        "val": len(flagged_val_queries),
        "test": len(flagged_test_queries),
        "total": len(flagged_val_queries) + len(flagged_test_queries),
    }
    flagged_by_scope = {
        scope_name: int((flagged_df["audit_scope"] == scope_name).sum()) for scope_name, _, _, _, _ in scope_specs
    }

    report = LeakageAuditReport(
        split_report=split_report,
        cv_splits_verified=cv_verified,
        embedding_source=emb_source,
        backbone=backbone_label,
        embedding_dim=int(embeddings.shape[1]),
        thresholds=thresholds,
        train_reference=train_ref,
        audited_rows_written=len(audit_df),
        flagged_counts_by_split=flagged_by_split,
        flagged_counts_by_scope=flagged_by_scope,
        suspected_test_images=tuple(flagged_test_queries),
        output_csv=format_display_path(output_csv),
        output_summary_json=format_display_path(summary_target),
        elapsed_seconds=round(time.perf_counter() - start_time, 3),
    )

    if summary_target is not None:
        _write_json_atomic(report.to_dict(), summary_target)

    return report, audit_df


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and validate CLI flags for leakage verification and duplicate auditing."""
    parser = argparse.ArgumentParser(
        description="Verify zero lesion_id leakage and scan missing-lesion near-duplicates."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help="Dataset directory containing labels.csv and images/.",
    )
    parser.add_argument(
        "--labels-csv",
        type=Path,
        default=None,
        help="Optional explicit path to labels.csv (defaults to <raw-dir>/labels.csv).",
    )
    parser.add_argument(
        "--embeddings-dir",
        type=Path,
        default=EMBEDDINGS_DIR,
        help="Directory holding optional H2 <backbone>_<split>.npz caches.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_AUDIT_CSV_PATH,
        help="Destination path for missing_lesion_audit.csv.",
    )
    parser.add_argument(
        "--output-summary-json",
        type=Path,
        default=None,
        help="Optional path for JSON audit summary (defaults beside --output-csv).",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default=DEFAULT_BACKBONE,
        help="Frozen timm backbone name or H2 embedding prefix.",
    )
    parser.add_argument(
        "--phash-max-dist",
        type=int,
        default=DEFAULT_PHASH_MAX_DIST,
        help="Maximum 64-bit pHash Hamming distance when paired with --phash-cosine-min-sim.",
    )
    parser.add_argument(
        "--phash-cosine-min-sim",
        type=float,
        default=None,
        help="Minimum cosine floor for non-zero pHash matches (calibrated on train when omitted).",
    )
    parser.add_argument(
        "--cosine-min-sim",
        type=float,
        default=None,
        help="Minimum cosine similarity threshold (auto-calibrated on train when omitted).",
    )
    parser.add_argument(
        "--joint-phash-max-dist",
        type=int,
        default=DEFAULT_JOINT_PHASH_MAX_DIST,
        help="Maximum pHash Hamming distance when paired with joint cosine threshold.",
    )
    parser.add_argument(
        "--cv-splits",
        type=int,
        default=5,
        help="Number of StratifiedGroupKFold splits to verify on train.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for on-the-fly frozen backbone inference.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Thread pool size for concurrent image decoding and pHash extraction.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Execution device when extracting frozen embeddings on the fly.",
    )
    parser.add_argument(
        "--no-verify-split-counts",
        action="store_true",
        help="Allow custom subset split sizes instead of enforcing 20,308 / 2,448 / 2,575.",
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Verify disjoint lesion_id, singleton clusters, and train CV without scanning images.",
    )

    args = parser.parse_args(argv)
    if not 0 <= args.phash_max_dist <= 64:
        parser.error("--phash-max-dist must be between 0 and 64")
    if not 0 <= args.joint_phash_max_dist <= 64:
        parser.error("--joint-phash-max-dist must be between 0 and 64")
    if args.phash_cosine_min_sim is not None and not -1.0 <= args.phash_cosine_min_sim <= 1.0:
        parser.error("--phash-cosine-min-sim must be in [-1.0, 1.0]")
    if args.cosine_min_sim is not None and not -1.0 < args.cosine_min_sim <= 1.0:
        parser.error("--cosine-min-sim must be in (-1.0, 1.0]")
    if args.cv_splits < 2:
        parser.error("--cv-splits must be >= 2")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    return args


def main(argv: list[str] | None = None) -> int:
    """Run metadata-only leakage verification or the full perceptual and embedding audit CLI."""
    seed_everything(DEFAULT_SEED)
    args = parse_args(argv)
    expected_splits = None if args.no_verify_split_counts else EXPECTED_SPLIT_COUNTS
    labels_target = (args.raw_dir / "labels.csv") if args.labels_csv is None else args.labels_csv

    try:
        if args.metadata_only:
            df, split_rep = load_verified_labels_with_report(
                labels_target,
                expected_splits=expected_splits,
            )
            train_only = df.loc[df["split"] == "train"].reset_index(drop=True)
            make_train_cv_splits(
                train_only,
                n_splits=args.cv_splits,
                shuffle=True,
                seed=DEFAULT_SEED,
            )
            logger.info(
                "Verified zero lesion_id leakage across %d rows (%s) | Missing lesion_id: %s | %d-fold train CV clean.",
                split_rep.total_rows,
                split_rep.split_counts,
                split_rep.missing_lesion_counts,
                args.cv_splits,
            )
            return 0

        report, _ = run_leakage_audit(
            raw_dir=args.raw_dir,
            labels_path=labels_target,
            embeddings_dir=args.embeddings_dir,
            output_csv=args.output_csv,
            output_summary_json=args.output_summary_json,
            backbone=args.backbone,
            phash_max_dist=args.phash_max_dist,
            phash_cosine_min_sim=args.phash_cosine_min_sim,
            cosine_min_sim=args.cosine_min_sim,
            joint_phash_max_dist=args.joint_phash_max_dist,
            cv_splits=args.cv_splits,
            batch_size=args.batch_size,
            max_workers=args.workers,
            device=args.device,
            expected_splits=expected_splits,
            seed=DEFAULT_SEED,
        )
    except (LeakageAuditError, ValueError, OSError) as exc:
        logger.error("Leakage audit failed: %s", exc)
        return 1

    thr = report.thresholds
    ref = report.train_reference
    logger.info(
        "Audit finished in %.2fs (%s, %s, D=%d) | Thresholds: pHash==0 or (pHash<=%d & cos>=%.4f), cos>=%.4f, joint=(pHash<=%d & cos>=%.4f)",
        report.elapsed_seconds,
        report.embedding_source,
        report.backbone,
        report.embedding_dim,
        thr.phash_max_dist,
        thr.phash_cosine_min_sim,
        thr.cosine_min_sim,
        thr.joint_phash_max_dist,
        thr.joint_cosine_min_sim,
    )
    logger.info(
        "Train reference: inter_cos_p99=%s, inter_cos_p995=%s, intra_cos_p50=%s, inter_phash_p01=%s, intra_phash_p50=%s | Flagged queries: %s | Scopes: %s -> %s",
        ref.inter_1nn_cosine_p99,
        ref.inter_1nn_cosine_p995,
        ref.intra_best_cosine_p50,
        ref.inter_1nn_phash_p01,
        ref.intra_best_phash_p50,
        report.flagged_counts_by_split,
        report.flagged_counts_by_scope,
        report.output_csv,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

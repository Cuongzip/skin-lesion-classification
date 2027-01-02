"""Extract and cache frozen timm backbone embeddings into aligned .npz archives."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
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
    IMAGE_SIZE,
    LABELS_CSV_PATH,
    NUM_CLASSES,
    RAW_BUILD_MANIFEST_NAME,
    RAW_DATA_DIR,
    RAW_DATASET_FORMAT_ISIC_320,
    SPLIT_NAMES,
)
from src.data.dataset import (
    ISICDataset,
    build_dataloader,
    canonicalize_backbone_name,
    resolve_backbone_norm_config,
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
CACHE_META_SCHEMA_VERSION: Final[int] = 1
ROI_FLOAT_PARAM_KEYS: Final[tuple[str, ...]] = ("min_area_ratio", "max_area_ratio", "padding_ratio")
ROI_REQUIRED_PARAM_KEYS: Final[frozenset[str]] = frozenset((*ROI_FLOAT_PARAM_KEYS, "morph_kernel_size", "output_size"))
SAFE_SAMPLE_TAG_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_-]+$")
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
    image_size: tuple[int, int] = IMAGE_SIZE
    dataset_format: str = "unknown"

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
    *,
    sample_tag: str | None = None,
    roi_crop: bool = False,
) -> Path:
    """Build canonical cache path <embeddings_dir>/<backbone>[_roi]_<split>[_<sample_tag>].npz."""
    if split not in SPLIT_NAMES:
        raise ValueError(f"Expected split in {SPLIT_NAMES}, got: {split!r}")
    canonical = canonicalize_backbone_name(backbone_name)
    prefix = f"{canonical}_roi" if roi_crop else canonical
    if sample_tag is None:
        return Path(embeddings_dir) / f"{prefix}_{split}.npz"
    cleaned_tag = sample_tag.strip()
    if not cleaned_tag or not SAFE_SAMPLE_TAG_RE.fullmatch(cleaned_tag):
        raise ValueError(f"Invalid sample_tag {sample_tag!r}; expected alphanumeric, '_' or '-'.")
    return Path(embeddings_dir) / f"{prefix}_{split}_{cleaned_tag}.npz"


def get_embedding_meta_path(npz_path: Path) -> Path:
    """Return the sidecar provenance JSON path paired with an embedding .npz archive."""
    return Path(npz_path).with_suffix(".meta.json")


def compute_sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a local file using streaming 1 MiB reads."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_image_ids_sha256(image_ids: Sequence[str] | NDArray[Any]) -> str:
    """Hash ordered image IDs to bind an embedding cache to exact row order."""
    digest = hashlib.sha256()
    for item in image_ids:
        digest.update(f"{str(item).strip()}\n".encode())
    return digest.hexdigest()


def read_raw_build_manifest(raw_dir: Path) -> dict[str, Any] | None:
    """Read build_manifest.json from raw_dir when present; return None if absent."""
    manifest_path = Path(raw_dir) / RAW_BUILD_MANIFEST_NAME
    if not manifest_path.is_file():
        return None
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {manifest_path.name}.")
    return payload


def _normalize_image_size(image_size: tuple[int, int]) -> tuple[int, int]:
    if len(image_size) != 2:
        raise ValueError(f"image_size must be a 2-tuple (height, width), got {image_size!r}.")
    height, width = int(image_size[0]), int(image_size[1])
    if height < 1 or width < 1:
        raise ValueError(f"image_size entries must be positive integers, got {image_size!r}.")
    return (height, width)


def build_roi_crop_params(roi_config: Any) -> dict[str, Any]:
    """Serialize a RoiCropConfig into canonical sidecar provenance parameters."""
    out_h, out_w = _normalize_image_size(roi_config.output_size)
    return {
        "min_area_ratio": float(roi_config.min_area_ratio),
        "max_area_ratio": float(roi_config.max_area_ratio),
        "padding_ratio": float(roi_config.padding_ratio),
        "morph_kernel_size": int(roi_config.morph_kernel_size),
        "output_size": [out_h, out_w],
    }


def _validate_roi_crop_params(actual: Any, expected: Mapping[str, Any], meta_name: str) -> None:
    if not isinstance(actual, Mapping):
        raise ValueError(f"{meta_name}: missing or invalid roi_crop_params.")
    missing_keys = sorted(ROI_REQUIRED_PARAM_KEYS - set(actual.keys()))
    if missing_keys:
        raise ValueError(f"{meta_name}: roi_crop_params missing required keys: {missing_keys}.")
    extra_keys = sorted(set(actual.keys()) - set(expected.keys()))
    if extra_keys:
        raise ValueError(f"{meta_name}: roi_crop_params has unexpected keys: {extra_keys}.")
    for key in ROI_FLOAT_PARAM_KEYS:
        act_val = actual.get(key)
        exp_val = expected.get(key)
        if isinstance(act_val, bool) or not isinstance(act_val, (int, float)):
            raise ValueError(f"{meta_name}: roi_crop_params[{key!r}] must be numeric, got {act_val!r}.")
        if isinstance(exp_val, bool) or not isinstance(exp_val, (int, float)):
            raise ValueError(f"{meta_name}: expected roi_crop_params[{key!r}] must be numeric, got {exp_val!r}.")
        if not math.isclose(float(act_val), float(exp_val), rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"{meta_name}: roi_crop_params[{key!r}] {act_val!r} != {exp_val!r}.")
    act_kernel = actual.get("morph_kernel_size")
    exp_kernel = expected.get("morph_kernel_size")
    if isinstance(exp_kernel, bool) or not isinstance(exp_kernel, int):
        raise ValueError(f"{meta_name}: expected roi_crop_params['morph_kernel_size'] must be int, got {exp_kernel!r}.")
    if isinstance(act_kernel, bool) or not isinstance(act_kernel, int) or act_kernel != exp_kernel:
        raise ValueError(f"{meta_name}: roi_crop_params['morph_kernel_size'] {act_kernel!r} != {exp_kernel!r}.")
    act_size = actual.get("output_size")
    exp_size = expected.get("output_size")
    if (
        not isinstance(exp_size, (list, tuple))
        or len(exp_size) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) for v in exp_size)
    ):
        raise ValueError(f"{meta_name}: expected roi_crop_params['output_size'] must be [int, int].")
    exp_size_list = [int(exp_size[0]), int(exp_size[1])]
    if (
        not isinstance(act_size, (list, tuple))
        or len(act_size) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) for v in act_size)
        or [int(act_size[0]), int(act_size[1])] != exp_size_list
    ):
        raise ValueError(f"{meta_name}: roi_crop_params['output_size'] {act_size!r} != {exp_size_list!r}.")


def build_cache_provenance(
    *,
    cache_filename: str,
    backbone_name: str,
    split: str,
    image_size: tuple[int, int],
    pretrained: bool,
    labels_csv_sha256: str,
    image_ids: Sequence[str] | NDArray[Any],
    num_samples: int,
    embedding_dim: int,
    seed: int,
    raw_manifest: Mapping[str, Any] | None = None,
    sample_size: int | None = None,
    roi_crop: bool = False,
    roi_crop_params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct redacted sidecar provenance metadata for an embedding archive."""
    canonical = canonicalize_backbone_name(backbone_name)
    norm_cfg = resolve_backbone_norm_config(canonical)
    height, width = _normalize_image_size(image_size)
    dataset_format = str(raw_manifest.get("dataset_format", "unknown")) if raw_manifest else "unknown"
    resize_algorithm = str(raw_manifest.get("resize_algorithm", "")) if raw_manifest else ""
    partition_fp = str(raw_manifest.get("partition_fingerprint_sha256", "")) if raw_manifest else ""
    image_ext = str(raw_manifest.get("image_ext", "")) if raw_manifest else ""
    payload: dict[str, Any] = {
        "schema_version": CACHE_META_SCHEMA_VERSION,
        "cache_filename": Path(cache_filename).name,
        "backbone": canonical,
        "pretrained": bool(pretrained),
        "weights_source": "timm_pretrained_imagenet" if pretrained else "uninitialized_random",
        "split": split,
        "aug_level": "none",
        "image_size": [height, width],
        "norm_mean": list(norm_cfg.mean),
        "norm_std": list(norm_cfg.std),
        "dataset_format": dataset_format,
        "raw_image_ext": image_ext,
        "resize_algorithm": resize_algorithm,
        "partition_fingerprint_sha256": partition_fp,
        "labels_csv_sha256": labels_csv_sha256,
        "image_ids_sha256": compute_image_ids_sha256(image_ids),
        "num_samples": int(num_samples),
        "embedding_dim": int(embedding_dim),
        "dtype": "float32",
        "seed": int(seed),
        "sample_size": int(sample_size) if sample_size is not None else None,
        "timm_version": str(getattr(timm, "__version__", "unknown")),
        "torch_version": str(getattr(torch, "__version__", "unknown")),
    }
    if roi_crop:
        payload["input_mode"] = "roi_crop"
        if roi_crop_params is not None:
            payload["roi_crop_params"] = dict(roi_crop_params)
    return payload


def write_cache_provenance(npz_path: Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write sidecar provenance JSON next to an embedding .npz file."""
    meta_path = get_embedding_meta_path(npz_path)
    ensure_dir(meta_path.parent)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=meta_path.parent,
            prefix=f".{meta_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(dict(payload), handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
        os.replace(tmp_path, meta_path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return meta_path


def verify_cache_provenance(
    npz_path: Path,
    *,
    expected_backbone: str | None = None,
    expected_split: str | None = None,
    expected_image_size: tuple[int, int] | None = None,
    expected_dataset_format: str | None = None,
    expected_pretrained: bool | None = None,
    expected_aug_level: str = "none",
    expected_labels_csv_sha256: str | None = None,
    expected_partition_fingerprint: str | None = None,
    expected_image_ids_sha256: str | None = None,
    expected_sample_size: int | None = None,
    require_full_split: bool = False,
    expected_input_mode: str | None = None,
    expected_roi_crop_params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate sidecar provenance JSON against expected source, image size, backbone, and ID order."""
    meta_path = get_embedding_meta_path(npz_path)
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing cache provenance metadata: {meta_path.name}")
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{meta_path.name}: expected top-level JSON object.")

    if payload.get("cache_filename") != npz_path.name:
        raise ValueError(f"{meta_path.name}: cache_filename {payload.get('cache_filename')!r} != {npz_path.name!r}.")
    if payload.get("aug_level") != expected_aug_level:
        raise ValueError(f"{meta_path.name}: aug_level {payload.get('aug_level')!r} != {expected_aug_level!r}.")
    if payload.get("dtype") != "float32":
        raise ValueError(f"{meta_path.name}: dtype {payload.get('dtype')!r} != 'float32'.")
    if expected_backbone is not None:
        canonical = canonicalize_backbone_name(expected_backbone)
        if payload.get("backbone") != canonical:
            raise ValueError(f"{meta_path.name}: backbone {payload.get('backbone')!r} != {canonical!r}.")
    if expected_split is not None and payload.get("split") != expected_split:
        raise ValueError(f"{meta_path.name}: split {payload.get('split')!r} != {expected_split!r}.")
    if expected_image_size is not None:
        expected_list = [int(expected_image_size[0]), int(expected_image_size[1])]
        if payload.get("image_size") != expected_list:
            raise ValueError(f"{meta_path.name}: image_size {payload.get('image_size')!r} != {expected_list!r}.")
    if expected_dataset_format is not None and payload.get("dataset_format") != expected_dataset_format:
        raise ValueError(
            f"{meta_path.name}: dataset_format {payload.get('dataset_format')!r} != {expected_dataset_format!r}."
        )
    if expected_pretrained is not None and bool(payload.get("pretrained")) is not expected_pretrained:
        raise ValueError(f"{meta_path.name}: pretrained {payload.get('pretrained')!r} != {expected_pretrained!r}.")
    if expected_labels_csv_sha256 is not None and payload.get("labels_csv_sha256") != expected_labels_csv_sha256:
        raise ValueError(f"{meta_path.name}: labels_csv_sha256 does not match current labels.csv.")
    if (
        expected_partition_fingerprint is not None
        and payload.get("partition_fingerprint_sha256") != expected_partition_fingerprint
    ):
        raise ValueError(f"{meta_path.name}: partition_fingerprint_sha256 mismatch.")
    if expected_image_ids_sha256 is not None and payload.get("image_ids_sha256") != expected_image_ids_sha256:
        raise ValueError(f"{meta_path.name}: image_ids_sha256 does not match expected ID order.")
    if require_full_split and payload.get("sample_size") is not None:
        raise ValueError(
            f"{meta_path.name}: expected full split cache, got subset sample_size={payload['sample_size']}."
        )
    if expected_sample_size is not None and payload.get("sample_size") != int(expected_sample_size):
        raise ValueError(
            f"{meta_path.name}: sample_size {payload.get('sample_size')!r} != {int(expected_sample_size)}."
        )
    if expected_input_mode is not None:
        # Legacy full-frame sidecars omit input_mode; treat absence strictly as full_frame.
        actual_mode = str(payload.get("input_mode") or "full_frame")
        if actual_mode != expected_input_mode:
            raise ValueError(f"{meta_path.name}: input_mode {actual_mode!r} != {expected_input_mode!r}.")
        if expected_input_mode == "full_frame" and payload.get("roi_crop_params") is not None:
            raise ValueError(f"{meta_path.name}: full_frame cache must not declare roi_crop_params.")
        if expected_input_mode == "roi_crop" and expected_roi_crop_params is None:
            actual_params = payload.get("roi_crop_params")
            if not isinstance(actual_params, Mapping):
                raise ValueError(f"{meta_path.name}: roi_crop cache missing roi_crop_params.")
            missing_keys = sorted(ROI_REQUIRED_PARAM_KEYS - set(actual_params.keys()))
            if missing_keys:
                raise ValueError(f"{meta_path.name}: roi_crop_params missing required keys: {missing_keys}.")
    if expected_roi_crop_params is not None:
        _validate_roi_crop_params(payload.get("roi_crop_params"), expected_roi_crop_params, meta_path.name)
    return payload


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
    image_size: tuple[int, int] = IMAGE_SIZE,
    roi_crop: bool = False,
    roi_crop_config: Any | None = None,
    batch_size: int = 64,
    num_workers: int = 0,
    device: torch.device,
    use_amp: bool = True,
    show_progress: bool = False,
) -> tuple[NDArray[np.float32], NDArray[np.str_], NDArray[np.int64]]:
    """Run deterministic inference over one split and return (embeddings, image_ids, labels)."""
    target_size = _normalize_image_size(image_size)
    roi_crop_fn = None
    if roi_crop:
        from src.features.roi_crop import RoiCropConfig, make_roi_crop_fn

        if roi_crop_config is None:
            roi_cfg = RoiCropConfig(output_size=target_size)
        elif isinstance(roi_crop_config, RoiCropConfig):
            if _normalize_image_size(roi_crop_config.output_size) != target_size:
                raise ValueError(
                    f"roi_crop_config.output_size {roi_crop_config.output_size!r} != image_size {target_size!r}."
                )
            roi_cfg = roi_crop_config
        else:
            raise TypeError("roi_crop_config must be a RoiCropConfig instance or None.")
        roi_crop_fn = make_roi_crop_fn(roi_cfg)
    elif roi_crop_config is not None:
        raise ValueError("roi_crop_config can only be provided when roi_crop=True.")
    # Frozen embedding extraction must always use deterministic eval transforms without shuffling.
    dataset = ISICDataset(
        split_df,
        split=split,
        raw_dir=raw_dir,
        backbone_name=backbone_name,
        aug_level="none",
        image_size=target_size,
        roi_crop_fn=roi_crop_fn,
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
    image_size: tuple[int, int] = IMAGE_SIZE,
    roi_crop: bool = False,
    roi_crop_config: Any | None = None,
    train_sample_size: int | None = None,
    require_provenance: bool = False,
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
    target_size = _normalize_image_size(image_size)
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

    if train_sample_size is not None:
        if list(splits) != ["train"]:
            raise ValueError("train_sample_size is restricted strictly to splits=('train',).")
        if train_sample_size < 2:
            raise ValueError(f"train_sample_size must be >= 2, got {train_sample_size}.")

    resolved_device = resolve_device(device)
    amp_active = use_amp and (resolved_device.type == "cuda")
    verified_df = load_verified_labels(
        labels_path=labels_path,
        expected_splits=expected_splits,
    )
    labels_sha256 = compute_sha256_file(labels_path)
    raw_manifest = read_raw_build_manifest(raw_dir)
    dataset_format = str(raw_manifest.get("dataset_format", "unknown")) if raw_manifest else "unknown"
    partition_fp = str(raw_manifest.get("partition_fingerprint_sha256", "")) if raw_manifest else None

    split_frames = {
        split_name: verified_df.loc[verified_df["split"] == split_name].reset_index(drop=True) for split_name in splits
    }
    sample_tag: str | None = None
    if train_sample_size is not None:
        from src.data.sampling import stratified_train_sample_indices

        sample_idx = stratified_train_sample_indices(
            split_frames["train"],
            sample_size=train_sample_size,
            seed=seed,
        )
        split_frames["train"] = split_frames["train"].iloc[sample_idx].reset_index(drop=True)
        sample_tag = f"sample{len(split_frames['train'])}"

    roi_cfg: Any | None = None
    roi_crop_params: dict[str, Any] | None = None
    if roi_crop:
        from src.features.roi_crop import RoiCropConfig

        if roi_crop_config is None:
            roi_cfg = RoiCropConfig(output_size=target_size)
        elif isinstance(roi_crop_config, RoiCropConfig):
            if _normalize_image_size(roi_crop_config.output_size) != target_size:
                raise ValueError(
                    f"roi_crop_config.output_size {roi_crop_config.output_size!r} != image_size {target_size!r}."
                )
            roi_cfg = roi_crop_config
        else:
            raise TypeError("roi_crop_config must be a RoiCropConfig instance or None.")
        roi_crop_params = build_roi_crop_params(roi_cfg)
    elif roi_crop_config is not None:
        raise ValueError("roi_crop_config can only be provided when roi_crop=True.")
    expected_input_mode = "roi_crop" if roi_crop else "full_frame"
    # Require sidecar provenance for ROI and non-default/ISIC-320 flows; keep legacy 224 full-frame caches compatible.
    strict_provenance = (
        require_provenance or roi_crop or target_size != IMAGE_SIZE or dataset_format == RAW_DATASET_FORMAT_ISIC_320
    )

    artifacts: list[EmbeddingCacheArtifact] = []
    for canonical in canonical_backbones:
        pending_splits: list[str] = []

        for split_name in splits:
            out_path = get_embedding_cache_path(
                canonical,
                split_name,
                embeddings_dir,
                sample_tag=sample_tag,
                roi_crop=roi_crop,
            )
            if out_path.is_file() and not force:
                split_frame = split_frames[split_name]
                n_rows, dim = verify_h2_npz_file(out_path, split_frame)
                meta_path = get_embedding_meta_path(out_path)
                if meta_path.is_file() or strict_provenance:
                    expected_ids_arr, _ = _extract_expected_h2_targets(split_frame)
                    verify_cache_provenance(
                        out_path,
                        expected_backbone=canonical,
                        expected_split=split_name,
                        expected_image_size=target_size,
                        expected_dataset_format=dataset_format if raw_manifest else None,
                        expected_pretrained=pretrained,
                        expected_aug_level="none",
                        expected_labels_csv_sha256=labels_sha256,
                        expected_partition_fingerprint=partition_fp or None,
                        expected_image_ids_sha256=compute_image_ids_sha256(expected_ids_arr),
                        expected_sample_size=len(split_frame) if sample_tag is not None else None,
                        require_full_split=(sample_tag is None),
                        expected_input_mode=expected_input_mode,
                        expected_roi_crop_params=roi_crop_params,
                    )
                logger.info(
                    "Verified existing cache %s (%dx%d, image_size=%s); skipping extraction.",
                    out_path.name,
                    n_rows,
                    dim,
                    target_size,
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
                        image_size=target_size,
                        dataset_format=dataset_format,
                    )
                )
            else:
                pending_splits.append(split_name)

        if not pending_splits:
            continue

        logger.info(
            "Loading frozen backbone '%s' (pretrained=%s, image_size=%s) on %s (amp=%s)...",
            canonical,
            pretrained,
            target_size,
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
                out_path = get_embedding_cache_path(
                    canonical,
                    split_name,
                    embeddings_dir,
                    sample_tag=sample_tag,
                    roi_crop=roi_crop,
                )
                split_frame = split_frames[split_name]
                embeddings, image_ids, labels = extract_split_embeddings(
                    model,
                    split_frame,
                    split_name,
                    backbone_name=canonical,
                    raw_dir=raw_dir,
                    image_size=target_size,
                    roi_crop=roi_crop,
                    roi_crop_config=roi_cfg,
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
                n_rows, dim = verify_h2_npz_file(out_path, split_frame)
                meta_payload = build_cache_provenance(
                    cache_filename=out_path.name,
                    backbone_name=canonical,
                    split=split_name,
                    image_size=target_size,
                    pretrained=pretrained,
                    labels_csv_sha256=labels_sha256,
                    image_ids=image_ids,
                    num_samples=n_rows,
                    embedding_dim=dim,
                    seed=seed,
                    raw_manifest=raw_manifest,
                    sample_size=len(split_frame) if sample_tag is not None else None,
                    roi_crop=roi_crop,
                    roi_crop_params=roi_crop_params,
                )
                write_cache_provenance(out_path, meta_payload)
                elapsed = round(time.perf_counter() - t0, 2)
                logger.info(
                    "Saved %s (%dx%d float32, image_size=%s) in %.2fs.",
                    out_path.name,
                    n_rows,
                    dim,
                    target_size,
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
                        image_size=target_size,
                        dataset_format=dataset_format,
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
    parser.add_argument(
        "--image-size",
        type=int,
        default=IMAGE_SIZE[0],
        help="Square input size passed explicitly to ISICDataset (e.g. 224 or 320).",
    )
    parser.add_argument(
        "--sample-train",
        type=int,
        default=None,
        help="Optional stratified sample size inside split=train only (saves <backbone>_train_sample<N>.npz).",
    )
    parser.add_argument(
        "--roi-crop",
        action="store_true",
        help="Crop lesion ROI from mask before resizing to --image-size (saves <backbone>_roi_<split>.npz).",
    )
    parser.add_argument(
        "--require-provenance",
        action="store_true",
        help="Require sidecar .meta.json provenance validation when reusing existing caches.",
    )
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
    if args.image_size < 32:
        parser.error("--image-size must be >= 32")
    if args.sample_train is not None:
        if args.sample_train < 2:
            parser.error("--sample-train must be >= 2")
        if list(args.splits) != ["train"]:
            parser.error("--sample-train requires --splits train")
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
        image_size=(int(args.image_size), int(args.image_size)),
        roi_crop=args.roi_crop,
        train_sample_size=args.sample_train,
        require_provenance=args.require_provenance,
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

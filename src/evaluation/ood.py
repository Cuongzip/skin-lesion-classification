"""Train-only Out-of-Distribution (OOD) and predictive-uncertainty detector for dermoscopy screening (W5.2)."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, cast

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
from numpy.typing import NDArray
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch import Tensor

from src.config import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_SEED,
    EMBEDDINGS_DIR,
    EXPECTED_SPLIT_COUNTS,
    FIGURES_DIR,
    IMAGE_SIZE,
    LABELS_CSV_PATH,
    MODELS_DIR,
    NUM_CLASSES,
    RAW_DATA_DIR,
    TABLES_DIR,
)
from src.data.dataset import ISICDataset, build_dataloader, build_transforms
from src.data.leakage_check import load_verified_labels
from src.evaluation.calibration import DEFAULT_CALIBRATION_TEMP_PATH, load_calibration_temp_json
from src.evaluation.gradcam import GradCAMGridItem, compute_gradcam_for_rgb, plot_gradcam_grid
from src.features.metadata import MetadataPreprocessor
from src.training.trainer import load_model_from_checkpoint
from src.utils import ensure_dir, format_display_path, resolve_relative_path, seed_everything

OOD_WARNING_MESSAGE: Final[str] = "Chưa chắc chắn: ảnh không giống ảnh soi da chuẩn"
UNCERTAINTY_WARNING_MESSAGE: Final[str] = "Chưa chắc chắn: độ bất định dự đoán cao"

DEFAULT_OOD_ARTIFACT_PATH: Final[Path] = MODELS_DIR / "ood_detector.npz"
DEFAULT_OOD_META_JSON_PATH: Final[Path] = MODELS_DIR / "ood_detector_meta.json"
DEFAULT_OOD_BENCHMARK_CSV_PATH: Final[Path] = TABLES_DIR / "w5_2_ood_val_benchmark.csv"
DEFAULT_OOD_FIG_PATH: Final[Path] = FIGURES_DIR / "w5_05_ood_separation_val.png"
DEFAULT_GRADCAM_VAL_GRID_PATH: Final[Path] = FIGURES_DIR / "w5_06_gradcam_val_grid.png"

DEFAULT_OOD_PERCENTILE: Final[float] = 99.0
DEFAULT_COV_SHRINKAGE: Final[float] = 0.05
DEFAULT_ENTROPY_THRESHOLD: Final[float] = 0.78
OOD_REQUIRED_KEYS: Final[frozenset[str]] = frozenset(
    {
        "class_centroids",
        "class_unit_centroids",
        "precision_matrix",
        "maha_threshold",
        "cosine_threshold",
        "entropy_threshold",
        "percentile",
        "shrinkage",
        "n_train_samples",
    }
)


@dataclass(frozen=True)
class OODAssessment:
    """Single-image OOD and uncertainty verdict surfaced in Streamlit and diagnostics."""

    is_ood: bool
    is_high_uncertainty: bool
    warning_message: str | None
    maha_distance: float
    maha_threshold: float
    cosine_distance: float
    cosine_threshold: float
    normalized_entropy: float | None
    entropy_threshold: float
    nearest_class_idx: int
    nearest_class_name: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class OODBenchmarkMetrics:
    """Validation-only separation metrics between in-distribution dermoscopy and non-dermoscopic OOD probes."""

    n_id_val: int
    n_ood_probes: int
    id_false_alarm_rate: float
    id_maha_exceed_rate: float
    id_cosine_exceed_rate: float
    ood_detection_tpr: float
    ood_maha_tpr: float
    ood_cosine_tpr: float
    auroc_mahalanobis: float
    auroc_cosine: float
    auroc_combined: float
    maha_threshold: float
    cosine_threshold: float
    entropy_threshold: float


def compute_normalized_entropy(probs: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
    """Compute normalized Shannon entropy H(p) / log(K) in [0, 1] for 1D or 2D probability arrays."""
    arr = np.asarray(probs, dtype=np.float64)
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected probs shape (K,) or (N, K) with K>=2, got {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("probs contains NaN or Inf values.")

    clipped = np.clip(arr, 1e-12, 1.0)
    clipped = clipped / clipped.sum(axis=1, keepdims=True)
    entropy = -np.sum(clipped * np.log(clipped), axis=1)
    norm_entropy = np.asarray(np.clip(entropy / np.log(float(arr.shape[1])), 0.0, 1.0), dtype=np.float64)
    return norm_entropy[0:1] if squeeze else norm_entropy


def _l2_normalize_rows(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.asarray(matrix / np.maximum(norms, 1e-12), dtype=np.float64)


class DermoscopyOODDetector:
    """Mahalanobis + Cosine centroid OOD detector fitted strictly on split == 'train' embeddings."""

    def __init__(
        self,
        *,
        percentile: float = DEFAULT_OOD_PERCENTILE,
        shrinkage: float = DEFAULT_COV_SHRINKAGE,
        entropy_threshold: float = DEFAULT_ENTROPY_THRESHOLD,
    ) -> None:
        if not (50.0 < percentile < 100.0):
            raise ValueError(f"percentile must lie in (50, 100), got {percentile}.")
        if not (0.0 < shrinkage <= 1.0):
            raise ValueError(f"shrinkage must lie in (0, 1], got {shrinkage}.")
        if not (0.0 < entropy_threshold < 1.0):
            raise ValueError(f"entropy_threshold must lie in (0, 1), got {entropy_threshold}.")

        self.percentile = float(percentile)
        self.shrinkage = float(shrinkage)
        self.entropy_threshold = float(entropy_threshold)

        self.class_centroids_: NDArray[np.float64] | None = None
        self.class_unit_centroids_: NDArray[np.float64] | None = None
        self.precision_matrix_: NDArray[np.float64] | None = None
        self.maha_threshold_: float = 0.0
        self.cosine_threshold_: float = 0.0
        self.n_train_samples_: int = 0
        self.is_fitted_: bool = False

    def fit(
        self,
        train_embeddings: NDArray[np.floating[Any]],
        train_labels: NDArray[np.integer[Any]],
        *,
        split_name: str = "train",
    ) -> DermoscopyOODDetector:
        """Fit class centroids, regularized shared covariance inverse, and percentile thresholds on train ONLY."""
        if split_name != "train":
            raise ValueError(
                f"Anti-leakage violation: DermoscopyOODDetector must be fitted strictly on 'train', got {split_name!r}."
            )

        emb = np.asarray(train_embeddings, dtype=np.float64)
        y = np.asarray(train_labels, dtype=np.int64)
        if emb.ndim != 2 or emb.shape[0] < NUM_CLASSES or emb.shape[1] < 2:
            raise ValueError(f"Expected 2D train_embeddings with >= {NUM_CLASSES} rows, got shape {emb.shape}.")
        if y.ndim != 1 or y.shape[0] != emb.shape[0]:
            raise ValueError(f"train_labels length {y.shape} must match train_embeddings rows {emb.shape[0]}.")
        if not np.isfinite(emb).all():
            raise ValueError("train_embeddings contains NaN or Inf values.")
        if (y < 0).any() or (y >= NUM_CLASSES).any():
            raise ValueError(f"train_labels must lie in [0, {NUM_CLASSES - 1}].")

        dim = emb.shape[1]
        global_mean = emb.mean(axis=0)
        centroids = np.zeros((NUM_CLASSES, dim), dtype=np.float64)
        unit_emb = _l2_normalize_rows(emb)
        unit_centroids = np.zeros((NUM_CLASSES, dim), dtype=np.float64)

        centered_parts: list[NDArray[np.float64]] = []
        for cls_idx in range(NUM_CLASSES):
            mask = y == cls_idx
            if not mask.any():
                centroids[cls_idx] = global_mean
                unit_centroids[cls_idx] = _l2_normalize_rows(global_mean[None, :])[0]
            else:
                cls_emb = emb[mask]
                centroids[cls_idx] = cls_emb.mean(axis=0)
                unit_centroids[cls_idx] = _l2_normalize_rows(unit_emb[mask].mean(axis=0, keepdims=True))[0]
                centered_parts.append(cls_emb - centroids[cls_idx])

        centered = np.concatenate(centered_parts, axis=0)
        n_samples = centered.shape[0]
        cov = (centered.T @ centered) / max(n_samples - 1, 1)

        # Ridge shrinkage toward scaled identity ensures numerical stability & positive-definiteness.
        avg_var = float(np.trace(cov)) / float(dim)
        if avg_var <= 1e-12:
            avg_var = 1.0
        cov_reg = (1.0 - self.shrinkage) * cov + self.shrinkage * avg_var * np.eye(dim, dtype=np.float64)
        precision = np.linalg.inv(cov_reg)

        self.class_centroids_ = centroids
        self.class_unit_centroids_ = unit_centroids
        self.precision_matrix_ = precision
        self.n_train_samples_ = int(emb.shape[0])
        self.is_fitted_ = True

        # Calibrate distance cutoffs strictly from the training distribution (zero val/test leakage).
        train_maha, train_cos, _nearest = self.compute_distances(emb)
        self.maha_threshold_ = float(np.percentile(train_maha, self.percentile))
        self.cosine_threshold_ = float(np.percentile(train_cos, self.percentile))
        return self

    def _check_fitted(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        if (
            not self.is_fitted_
            or self.class_centroids_ is None
            or self.class_unit_centroids_ is None
            or self.precision_matrix_ is None
        ):
            raise RuntimeError("DermoscopyOODDetector must be fitted or loaded before scoring.")
        return self.class_centroids_, self.class_unit_centroids_, self.precision_matrix_

    def compute_distances(
        self,
        embeddings: NDArray[np.floating[Any]],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
        """Compute minimum class-conditional Mahalanobis distance, cosine distance, and nearest class index."""
        centroids, unit_centroids, precision = self._check_fitted()
        emb = np.asarray(embeddings, dtype=np.float64)
        if emb.ndim == 1:
            emb = emb[None, :]
        if emb.ndim != 2 or emb.shape[1] != centroids.shape[1]:
            raise ValueError(f"Expected embeddings with feature dim {centroids.shape[1]}, got shape {emb.shape}.")
        if not np.isfinite(emb).all():
            raise ValueError("embeddings contains NaN or Inf values.")

        # Class-conditional Mahalanobis distance using BLAS DGEMM: sqrt((x - mu_c)^T Sigma^-1 (x - mu_c)).
        maha_per_class = np.zeros((emb.shape[0], NUM_CLASSES), dtype=np.float64)
        for cls_idx in range(NUM_CLASSES):
            diff = emb - centroids[cls_idx]
            quad = np.sum((diff @ precision) * diff, axis=1)
            maha_per_class[:, cls_idx] = np.sqrt(np.maximum(quad, 0.0))
        nearest_cls = np.argmin(maha_per_class, axis=1).astype(np.int64)
        min_maha = maha_per_class[np.arange(emb.shape[0]), nearest_cls]

        # Cosine distance to nearest L2-normalized training class centroid.
        unit_emb = _l2_normalize_rows(emb)
        cos_sim = unit_emb @ unit_centroids.T
        min_cos_dist = np.clip(1.0 - cos_sim.max(axis=1), 0.0, 2.0)
        return min_maha, min_cos_dist, nearest_cls

    def score_one(
        self,
        embedding: NDArray[np.floating[Any]],
        probs: NDArray[np.floating[Any]] | None = None,
    ) -> OODAssessment:
        """Assess OOD status and predictive uncertainty for a single dermoscopy/uploaded image."""
        emb = np.asarray(embedding, dtype=np.float64)
        if emb.ndim == 2 and emb.shape[0] == 1:
            emb = emb[0]
        if emb.ndim != 1:
            raise ValueError(f"score_one expects a 1D embedding vector, got shape {emb.shape}.")

        maha_arr, cos_arr, nearest_arr = self.compute_distances(emb[None, :])
        maha_val = float(maha_arr[0])
        cos_val = float(cos_arr[0])
        nearest_idx = int(nearest_arr[0])

        norm_ent: float | None = None
        if probs is not None:
            norm_ent = float(compute_normalized_entropy(np.asarray(probs, dtype=np.float64))[0])

        reasons: list[str] = []
        if maha_val > self.maha_threshold_:
            reasons.append("mahalanobis_exceeded")
        if cos_val > self.cosine_threshold_:
            reasons.append("cosine_exceeded")
        is_ood = len(reasons) > 0

        is_high_unc = norm_ent is not None and norm_ent > self.entropy_threshold
        if is_high_unc:
            reasons.append("high_predictive_entropy")

        warning: str | None = None
        if is_ood:
            warning = OOD_WARNING_MESSAGE
        elif is_high_unc:
            warning = UNCERTAINTY_WARNING_MESSAGE

        return OODAssessment(
            is_ood=is_ood,
            is_high_uncertainty=is_high_unc,
            warning_message=warning,
            maha_distance=maha_val,
            maha_threshold=self.maha_threshold_,
            cosine_distance=cos_val,
            cosine_threshold=self.cosine_threshold_,
            normalized_entropy=norm_ent,
            entropy_threshold=self.entropy_threshold,
            nearest_class_idx=nearest_idx,
            nearest_class_name=CLASS_NAMES[nearest_idx],
            reasons=tuple(reasons),
        )

    def save(self, output_path: Path = DEFAULT_OOD_ARTIFACT_PATH) -> Path:
        """Atomically persist fitted OOD parameters as a pickle-free compressed .npz archive."""
        centroids, unit_centroids, precision = self._check_fitted()
        target = Path(output_path)
        ensure_dir(target.parent)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp.npz",
                delete=False,
            ) as handle:
                tmp_path = Path(handle.name)
            np.savez_compressed(
                tmp_path,
                class_centroids=centroids.astype(np.float32),
                class_unit_centroids=unit_centroids.astype(np.float32),
                precision_matrix=precision.astype(np.float32),
                maha_threshold=np.asarray([self.maha_threshold_], dtype=np.float64),
                cosine_threshold=np.asarray([self.cosine_threshold_], dtype=np.float64),
                entropy_threshold=np.asarray([self.entropy_threshold], dtype=np.float64),
                percentile=np.asarray([self.percentile], dtype=np.float64),
                shrinkage=np.asarray([self.shrinkage], dtype=np.float64),
                n_train_samples=np.asarray([self.n_train_samples_], dtype=np.int64),
            )
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise
        return target

    @classmethod
    def load(cls, npz_path: Path = DEFAULT_OOD_ARTIFACT_PATH) -> DermoscopyOODDetector:
        """Load a saved DermoscopyOODDetector archive safely with allow_pickle=False."""
        source = Path(npz_path)
        if not source.is_file():
            raise FileNotFoundError(f"Missing OOD detector artifact at {format_display_path(source)}")

        with np.load(source, allow_pickle=False) as archive:
            actual = set(archive.files)
            if actual != OOD_REQUIRED_KEYS:
                raise ValueError(f"{source.name}: expected keys {sorted(OOD_REQUIRED_KEYS)}, got {sorted(actual)}.")
            detector = cls(
                percentile=float(archive["percentile"][0]),
                shrinkage=float(archive["shrinkage"][0]),
                entropy_threshold=float(archive["entropy_threshold"][0]),
            )
            detector.class_centroids_ = np.asarray(archive["class_centroids"], dtype=np.float64)
            detector.class_unit_centroids_ = np.asarray(archive["class_unit_centroids"], dtype=np.float64)
            detector.precision_matrix_ = np.asarray(archive["precision_matrix"], dtype=np.float64)
            detector.maha_threshold_ = float(archive["maha_threshold"][0])
            detector.cosine_threshold_ = float(archive["cosine_threshold"][0])
            detector.n_train_samples_ = int(archive["n_train_samples"][0])
            detector.is_fitted_ = True
        return detector


def load_frozen_ood_backbone(
    backbone_name: str = "convnext_tiny",
    *,
    pretrained: bool = True,
    device: torch.device | str | None = None,
) -> torch.nn.Module:
    """Load a frozen ImageNet timm backbone matching H2 embeddings for OOD scoring without neural collapse."""
    run_device = (
        torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    model: torch.nn.Module = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0, global_pool="avg")
    model.backbone_name = str(backbone_name)  # type: ignore[assignment]
    model = model.to(run_device)
    model.eval()
    return model


def load_h2_embedding_split(
    backbone_name: str,
    split: str,
    *,
    embeddings_dir: Path = EMBEDDINGS_DIR,
) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    """Load cached W0.3/H2 frozen embeddings (.npz) strictly for train or val."""
    if split not in ("train", "val"):
        raise ValueError(f"OOD fitting/validation supports split in ('train', 'val') only, got {split!r}.")
    npz_path = Path(embeddings_dir) / f"{backbone_name}_{split}.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing H2 embedding cache at {format_display_path(npz_path)}")
    with np.load(npz_path, allow_pickle=False) as archive:
        emb = np.asarray(archive["embeddings"], dtype=np.float32)
        labels = np.asarray(archive["labels"], dtype=np.int64)
    return emb, labels


def extract_visual_embedding_for_rgb(
    model: torch.nn.Module,
    image_rgb: NDArray[np.uint8],
    *,
    backbone_name: str | None = None,
    device: torch.device | str | None = None,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> NDArray[np.float32]:
    """Extract a single 1D visual backbone feature vector from an RGB uint8 image for OOD scoring."""
    if (
        not isinstance(image_rgb, np.ndarray)
        or image_rgb.ndim != 3
        or image_rgb.shape[2] != 3
        or image_rgb.dtype != np.uint8
    ):
        raise ValueError(
            "image_rgb must be an (H, W, 3) uint8 RGB array; "
            f"got shape={getattr(image_rgb, 'shape', None)}, dtype={getattr(image_rgb, 'dtype', None)}."
        )

    resolved_backbone = backbone_name or str(getattr(model, "backbone_name", "convnext_tiny"))
    val_transform = build_transforms(
        split="val", backbone_name=resolved_backbone, aug_level="none", image_size=image_size
    )
    tensor_chw = cast(Tensor, val_transform(image=image_rgb)["image"]).unsqueeze(0)

    run_device = torch.device(device) if device is not None else next(model.parameters()).device
    if device is not None:
        model = model.to(run_device)
    backbone = cast(torch.nn.Module, getattr(model, "backbone", model))
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            feats: Tensor = backbone(tensor_chw.to(run_device))
            if feats.ndim > 2:
                feats = torch.flatten(feats, 1)
    finally:
        if was_training:
            model.train()
    return np.ascontiguousarray(feats.float().squeeze(0).cpu().numpy(), dtype=np.float32)


def extract_split_visual_embeddings(
    model: torch.nn.Module,
    df: pd.DataFrame,
    *,
    split: str,
    backbone_name: str,
    raw_dir: Path = RAW_DATA_DIR,
    batch_size: int = 32,
    num_workers: int = 0,
    device: torch.device | str | None = None,
    seed: int = DEFAULT_SEED,
) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    """Extract pooled visual embeddings from a classifier's backbone for a single split (train or val)."""
    if split not in ("train", "val"):
        raise ValueError(f"OOD fitting/validation supports split in ('train', 'val') only, got {split!r}.")
    subset = df.loc[df["split"] == split].reset_index(drop=True)
    if subset.empty:
        raise ValueError(f"No rows found for split {split!r}.")

    ds = ISICDataset(
        subset,
        split=split,
        raw_dir=raw_dir,
        backbone_name=backbone_name,
        aug_level="none",
        seed=seed,
    )
    loader = build_dataloader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, seed=seed)
    run_device = torch.device(device) if device is not None else next(model.parameters()).device
    if device is not None:
        model = model.to(run_device)
    backbone = cast(torch.nn.Module, getattr(model, "backbone", model))
    amp_on = run_device.type == "cuda"

    was_training = model.training
    model.eval()
    chunks: list[NDArray[np.float32]] = []
    label_chunks: list[NDArray[np.int64]] = []
    try:
        with torch.inference_mode():
            for batch in loader:
                imgs = batch["image"].to(run_device, non_blocking=True)
                with torch.amp.autocast(device_type=run_device.type, dtype=torch.float16, enabled=amp_on):
                    feats: Tensor = backbone(imgs)
                    if feats.ndim > 2:
                        feats = torch.flatten(feats, 1)
                chunks.append(feats.float().cpu().numpy().astype(np.float32))
                label_chunks.append(batch["label"].cpu().numpy().astype(np.int64))
    finally:
        if was_training:
            model.train()

    return np.concatenate(chunks, axis=0), np.concatenate(label_chunks, axis=0)


def build_non_dermoscopic_ood_probes(
    *,
    n_per_category: int = 20,
    figures_dir: Path | None = FIGURES_DIR,
    seed: int = DEFAULT_SEED,
) -> list[tuple[str, NDArray[np.uint8]]]:
    """Build a deterministic non-dermoscopic OOD image suite (synthetic scenes + real chart crops)."""
    rng = np.random.default_rng(seed)
    h, w = IMAGE_SIZE
    probes: list[tuple[str, NDArray[np.uint8]]] = []

    for i in range(n_per_category):
        # 1. Gaussian RGB sensor noise
        noise = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        probes.append((f"noise_{i:02d}", noise))

        # 2. High-contrast geometric UI checkerboard / grid
        cell = int(rng.integers(8, 28))
        yy, xx = np.indices((h, w))
        board = (((yy // cell) + (xx // cell)) % 2).astype(np.uint8)
        c1 = rng.integers(0, 120, size=(3,), dtype=np.uint8)
        c2 = rng.integers(150, 256, size=(3,), dtype=np.uint8)
        chk = np.where(board[:, :, None] == 0, c1, c2).astype(np.uint8)
        probes.append((f"checker_{i:02d}", chk))

        # 3. Synthetic document / white-background colored bars & text-like lines
        doc = np.full((h, w, 3), 248, dtype=np.uint8)
        for _ in range(int(rng.integers(6, 14))):
            y1 = int(rng.integers(10, h - 25))
            x1 = int(rng.integers(10, w - 60))
            x2 = int(min(w - 6, x1 + rng.integers(40, 140)))
            y2 = int(min(h - 6, y1 + rng.integers(6, 22)))
            color = tuple(int(v) for v in rng.integers(10, 180, size=3))
            cv2.rectangle(doc, (x1, y1), (x2, y2), color, thickness=-1)
        probes.append((f"document_ui_{i:02d}", doc))

        # 4. Outdoor-like blue-sky / green-grass color gradient with geometric shapes
        grad = np.zeros((h, w, 3), dtype=np.uint8)
        split_y = int(rng.integers(h // 3, 2 * h // 3))
        grad[:split_y] = np.array(
            [rng.integers(80, 160), rng.integers(160, 220), rng.integers(210, 255)], dtype=np.uint8
        )
        grad[split_y:] = np.array([rng.integers(30, 110), rng.integers(120, 200), rng.integers(30, 95)], dtype=np.uint8)
        cv2.circle(
            grad,
            (int(rng.integers(40, w - 40)), int(rng.integers(20, split_y))),
            int(rng.integers(12, 28)),
            (255, 240, 120),
            thickness=-1,
        )
        probes.append((f"landscape_synth_{i:02d}", grad))

    # 5. Pure statistical charts inside reports/figures/ only (explicitly exclude dermoscopy photo grids & self-outputs).
    excluded_prefixes = ("eda_04_", "fe_03_", "w5_03_", "w5_05_", "w5_06_")
    excluded_tokens = (
        "sample",
        "confusable",
        "multi_image",
        "roi_examples",
        "qualitative",
        "gradcam",
        "ood_separation",
    )
    if figures_dir is not None and Path(figures_dir).is_dir():
        chart_paths = [
            p
            for p in sorted(Path(figures_dir).glob("*.png"))
            if not p.name.startswith(excluded_prefixes) and not any(tok in p.stem.lower() for tok in excluded_tokens)
        ]
        for png_path in chart_paths[:12]:
            try:
                with Image.open(png_path) as im:
                    rgb = np.asarray(im.convert("RGB").resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)
                probes.append((f"chart_{png_path.stem}", rgb))
            except OSError:
                continue

    return probes


def evaluate_ood_separation(
    detector: DermoscopyOODDetector,
    id_embeddings: NDArray[np.floating[Any]],
    ood_embeddings: NDArray[np.floating[Any]],
) -> OODBenchmarkMetrics:
    """Measure ID false-alarm rate, OOD TPR, and AUROC between validation dermoscopy and OOD probes."""
    id_maha, id_cos, _ = detector.compute_distances(id_embeddings)
    ood_maha, ood_cos, _ = detector.compute_distances(ood_embeddings)

    id_maha_flag = id_maha > detector.maha_threshold_
    id_cos_flag = id_cos > detector.cosine_threshold_
    id_any_flag = id_maha_flag | id_cos_flag

    ood_maha_flag = ood_maha > detector.maha_threshold_
    ood_cos_flag = ood_cos > detector.cosine_threshold_
    ood_any_flag = ood_maha_flag | ood_cos_flag

    y_bin = np.concatenate([np.zeros(len(id_maha), dtype=np.int64), np.ones(len(ood_maha), dtype=np.int64)])
    score_maha = np.concatenate([id_maha, ood_maha])
    score_cos = np.concatenate([id_cos, ood_cos])
    # Normalized max-ratio score mirrors the OR decision rule (exceeding either threshold -> score > 1.0).
    score_comb = np.maximum(
        score_maha / max(detector.maha_threshold_, 1e-8), score_cos / max(detector.cosine_threshold_, 1e-8)
    )

    return OODBenchmarkMetrics(
        n_id_val=int(len(id_maha)),
        n_ood_probes=int(len(ood_maha)),
        id_false_alarm_rate=float(id_any_flag.mean()),
        id_maha_exceed_rate=float(id_maha_flag.mean()),
        id_cosine_exceed_rate=float(id_cos_flag.mean()),
        ood_detection_tpr=float(ood_any_flag.mean()),
        ood_maha_tpr=float(ood_maha_flag.mean()),
        ood_cosine_tpr=float(ood_cos_flag.mean()),
        auroc_mahalanobis=float(roc_auc_score(y_bin, score_maha)),
        auroc_cosine=float(roc_auc_score(y_bin, score_cos)),
        auroc_combined=float(roc_auc_score(y_bin, score_comb)),
        maha_threshold=float(detector.maha_threshold_),
        cosine_threshold=float(detector.cosine_threshold_),
        entropy_threshold=float(detector.entropy_threshold),
    )


def plot_ood_separation(
    detector: DermoscopyOODDetector,
    id_embeddings: NDArray[np.floating[Any]],
    ood_embeddings: NDArray[np.floating[Any]],
    metrics: OODBenchmarkMetrics,
    output_path: Path = DEFAULT_OOD_FIG_PATH,
) -> Path:
    """Plot Mahalanobis and Cosine distance histograms comparing val dermoscopy vs non-dermoscopic OOD probes."""
    id_maha, id_cos, _ = detector.compute_distances(id_embeddings)
    ood_maha, ood_cos, _ = detector.compute_distances(ood_embeddings)

    target = Path(output_path)
    ensure_dir(target.parent)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=180)
    n_val_fmt = f"{len(id_maha):,}".replace(",", ".")
    ax1.hist(id_maha, bins=40, density=True, alpha=0.72, color="#0D7A73", label=f"Ảnh soi da val (n={n_val_fmt})")
    ax1.hist(
        ood_maha,
        bins=25,
        density=True,
        alpha=0.72,
        color="#DC2626",
        label=f"Ảnh ngoài phân phối OOD (n={len(ood_maha)})",
    )
    ax1.axvline(
        detector.maha_threshold_,
        color="#0F172A",
        linestyle="--",
        linewidth=1.4,
        label=f"Ngưỡng P{detector.percentile:.0f} train = {detector.maha_threshold_:.1f}",
    )
    ax1.set_xlabel("Khoảng cách Mahalanobis nhỏ nhất tới tâm lớp train")
    ax1.set_ylabel("Mật độ xác suất")
    ax1.set_title(
        f"A. Khoảng cách Mahalanobis (AUROC = {metrics.auroc_mahalanobis:.4f})", fontsize=10.3, fontweight="bold"
    )
    ax1.legend(loc="upper right", fontsize=8.2, framealpha=0.95)
    ax1.grid(alpha=0.28, linestyle="--")

    ax2.hist(id_cos, bins=40, density=True, alpha=0.72, color="#1D4ED8", label=f"Ảnh soi da val (n={n_val_fmt})")
    ax2.hist(
        ood_cos, bins=25, density=True, alpha=0.72, color="#D97706", label=f"Ảnh ngoài phân phối OOD (n={len(ood_cos)})"
    )
    ax2.axvline(
        detector.cosine_threshold_,
        color="#0F172A",
        linestyle="--",
        linewidth=1.4,
        label=f"Ngưỡng P{detector.percentile:.0f} train = {detector.cosine_threshold_:.3f}",
    )
    ax2.set_ylim(0.0, ax2.get_ylim()[1] * 1.12)
    ax2.set_xlabel("Khoảng cách Cosine nhỏ nhất tới tâm lớp train")
    ax2.set_ylabel("Mật độ xác suất")
    ax2.set_title(f"B. Khoảng cách Cosine (AUROC = {metrics.auroc_cosine:.4f})", fontsize=10.3, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.2, framealpha=0.95)
    ax2.grid(alpha=0.28, linestyle="--")

    fig.suptitle(
        f"Kiểm định bộ phát hiện OOD khớp trên train: OOD TPR = {metrics.ood_detection_tpr:.1%}, "
        f"Val ID False-Alarm = {metrics.id_false_alarm_rate:.2%}, Combined AUROC = {metrics.auroc_combined:.4f}",
        fontsize=11.0,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(target, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return target


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for train-only OOD fitting, val benchmarking, and H5 Grad-CAM sample grid."""
    parser = argparse.ArgumentParser(
        description="Fit train-only DermoscopyOODDetector, verify on val vs OOD probes, and generate H5 Grad-CAM grid."
    )
    parser.add_argument(
        "--embedding-source",
        choices=("frozen_h2", "checkpoint"),
        default="frozen_h2",
        help="Use frozen ImageNet H2 embeddings (recommended: avoids neural collapse) or fine-tuned checkpoint features.",
    )
    parser.add_argument(
        "--ood-backbone",
        type=str,
        default="convnext_tiny",
        help="Frozen ImageNet backbone name matching data/embeddings/<backbone>_{train,val}.npz when using frozen_h2.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=MODELS_DIR / "convnext_multimodal_best.pt",
        help="Primary trained classifier checkpoint used for H5 Grad-CAM (and optional OOD ablation comparison).",
    )
    parser.add_argument("--percentile", type=float, default=DEFAULT_OOD_PERCENTILE)
    parser.add_argument("--shrinkage", type=float, default=DEFAULT_COV_SHRINKAGE)
    parser.add_argument("--entropy-threshold", type=float, default=DEFAULT_ENTROPY_THRESHOLD)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-artifact", type=Path, default=DEFAULT_OOD_ARTIFACT_PATH)
    parser.add_argument("--output-meta-json", type=Path, default=DEFAULT_OOD_META_JSON_PATH)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OOD_BENCHMARK_CSV_PATH)
    parser.add_argument("--output-ood-fig", type=Path, default=DEFAULT_OOD_FIG_PATH)
    parser.add_argument("--output-gradcam-fig", type=Path, default=DEFAULT_GRADCAM_VAL_GRID_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for W5.2: fit OOD strictly on train, benchmark on val + probes, and verify Grad-CAM grid."""
    plt.switch_backend("Agg")
    args = parse_args(argv)
    seed_everything(args.seed)

    labels_df = load_verified_labels(labels_path=LABELS_CSV_PATH, expected_splits=EXPECTED_SPLIT_COUNTS)
    train_df = labels_df.loc[labels_df["split"] == "train"].reset_index(drop=True)
    val_df = labels_df.loc[labels_df["split"] == "val"].reset_index(drop=True)

    run_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, payload = load_model_from_checkpoint(args.checkpoint, device=run_device)
    ckpt_backbone = str(payload["backbone_name"])

    temperature = 1.0
    if DEFAULT_CALIBRATION_TEMP_PATH.is_file():
        temperature = float(load_calibration_temp_json(DEFAULT_CALIBRATION_TEMP_PATH)["temperature"])

    probes = build_non_dermoscopic_ood_probes(n_per_category=20, figures_dir=FIGURES_DIR, seed=args.seed)

    if args.embedding_source == "frozen_h2":
        ood_backbone_name = str(args.ood_backbone)
        print(f"[W5.2 OOD] Loading frozen ImageNet H2 embeddings ({ood_backbone_name}) on train & val...", flush=True)
        z_train, y_train = load_h2_embedding_split(ood_backbone_name, "train")
        z_val, _y_val = load_h2_embedding_split(ood_backbone_name, "val")
        ood_encoder = load_frozen_ood_backbone(ood_backbone_name, pretrained=True, device=run_device)
    else:
        ood_backbone_name = ckpt_backbone
        print(
            f"[W5.2 OOD] Extracting fine-tuned visual embeddings from {args.checkpoint.name} ({ood_backbone_name})...",
            flush=True,
        )
        z_train, y_train = extract_split_visual_embeddings(
            model,
            labels_df,
            split="train",
            backbone_name=ood_backbone_name,
            raw_dir=RAW_DATA_DIR,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=run_device,
            seed=args.seed,
        )
        z_val, _y_val = extract_split_visual_embeddings(
            model,
            labels_df,
            split="val",
            backbone_name=ood_backbone_name,
            raw_dir=RAW_DATA_DIR,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=run_device,
            seed=args.seed,
        )
        ood_encoder = model

    detector = DermoscopyOODDetector(
        percentile=args.percentile,
        shrinkage=args.shrinkage,
        entropy_threshold=args.entropy_threshold,
    ).fit(z_train, y_train, split_name="train")
    detector.save(args.output_artifact)

    z_ood = np.stack(
        [
            extract_visual_embedding_for_rgb(ood_encoder, rgb, backbone_name=ood_backbone_name, device=run_device)
            for _name, rgb in probes
        ],
        axis=0,
    )

    metrics = evaluate_ood_separation(detector, z_val, z_ood)
    plot_ood_separation(detector, z_val, z_ood, metrics, output_path=args.output_ood_fig)

    bench_row: dict[str, Any] = {
        "embedding_source": str(args.embedding_source),
        "backbone_name": ood_backbone_name,
        **asdict(metrics),
    }
    ensure_dir(args.output_csv.parent)
    pd.DataFrame([bench_row]).to_csv(args.output_csv, index=False)

    meta_payload = {
        "embedding_source": str(args.embedding_source),
        "backbone_name": ood_backbone_name,
        "checkpoint": format_display_path(args.checkpoint),
        "split_fitted": "train",
        "n_train_samples": int(len(z_train)),
        "embedding_dim": int(z_train.shape[1]),
        "percentile": float(detector.percentile),
        "shrinkage": float(detector.shrinkage),
        "maha_threshold": float(detector.maha_threshold_),
        "cosine_threshold": float(detector.cosine_threshold_),
        "entropy_threshold": float(detector.entropy_threshold),
        "val_benchmark": asdict(metrics),
    }
    ensure_dir(args.output_meta_json.parent)
    args.output_meta_json.write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"[W5.2 OOD][{args.embedding_source}] Fitted strictly on train (n={len(z_train):,}, dim={z_train.shape[1]}) | "
        f"maha_thr={detector.maha_threshold_:.2f}, cos_thr={detector.cosine_threshold_:.4f} | "
        f"val_id_false_alarm={metrics.id_false_alarm_rate:.2%} | ood_tpr={metrics.ood_detection_tpr:.2%} | "
        f"combined_auroc={metrics.auroc_combined:.4f}",
        flush=True,
    )

    # Generate H5 verification Grad-CAM grid on 6 representative validation lesions (test strictly locked).
    x_val_meta: NDArray[np.float32] | None = None
    if bool(payload.get("is_multimodal")):
        cfg_meta = payload.get("config")
        include_interactions = (
            bool(cfg_meta.get("include_metadata_interactions", cfg_meta.get("include_interactions", True)))
            if isinstance(cfg_meta, dict)
            else True
        )
        prep_h3 = MetadataPreprocessor(include_interactions=include_interactions).fit(train_df)
        x_val_meta = prep_h3.transform(val_df)

    grid_items: list[GradCAMGridItem] = []
    target_classes_preview = ("MEL", "BCC", "SCC", "AK", "NV", "VASC")
    for cls_name in target_classes_preview:
        cls_rows = val_df.index[val_df["label"] == cls_name].tolist()
        if not cls_rows:
            continue
        row_idx = cls_rows[0]
        row = val_df.iloc[row_idx]
        rgb = np.asarray(
            Image.open(resolve_relative_path(str(row["image_path"]), root=RAW_DATA_DIR)).convert("RGB"),
            dtype=np.uint8,
        )
        meta_vec = x_val_meta[row_idx] if x_val_meta is not None else None
        gcam = compute_gradcam_for_rgb(
            model,
            rgb,
            backbone_name=ckpt_backbone,
            metadata=meta_vec,
            temperature=temperature,
            device=run_device,
        )
        p_ref = float(
            gcam.probs[CLASS_TO_IDX["MEL"]]
            + gcam.probs[CLASS_TO_IDX["BCC"]]
            + gcam.probs[CLASS_TO_IDX["SCC"]]
            + gcam.probs[CLASS_TO_IDX["AK"]]
        )
        grid_items.append(
            GradCAMGridItem(
                image_id=str(row["image"]),
                image_rgb=rgb,
                overlay_rgb=gcam.overlay_rgb,
                true_label=cls_name,
                pred_label=gcam.predicted_class_name,
                pred_confidence=float(gcam.probs[gcam.predicted_class]),
                p_refer=p_ref,
                border_focus_ratio=gcam.border_focus_ratio,
                note=f"T*={temperature:.3f}",
            )
        )

    plot_gradcam_grid(
        grid_items,
        args.output_gradcam_fig,
        title=f"Kiểm chứng H5 Grad-CAM ({ckpt_backbone} + Meta H3) trên 6 lớp đại diện tập validation",
        ncols_pairs=2,
    )
    print(
        f"[W5.2 Grad-CAM] Saved H5 validation verification grid to {format_display_path(args.output_gradcam_fig)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

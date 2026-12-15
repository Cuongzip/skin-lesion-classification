"""Symmetric 4x TTA inference, Temperature Scaling (T*) on val, Reliability Diagram, and H4 artifact I/O."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.layout_engine import ConstrainedLayoutEngine
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from torch import Tensor, nn
from torch.utils.data import DataLoader

from src.config import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_SEED,
    EXPECTED_SPLIT_COUNTS,
    FIGURES_DIR,
    LABELS_CSV_PATH,
    MODELS_DIR,
    NUM_CLASSES,
    RAW_DATA_DIR,
    REFERRAL_CLASS_INDICES,
    REFERRAL_CLASSES,
    TABLES_DIR,
)
from src.data.dataset import ISICDataset, build_dataloader
from src.data.leakage_check import load_verified_labels
from src.features.metadata import MetadataPreprocessor
from src.notebook_style import OKABE_ITO_PALETTE
from src.training.trainer import load_model_from_checkpoint
from src.utils import ensure_dir, format_display_path, get_logger, seed_everything

logger = get_logger("src.evaluation.calibration")

DEFAULT_CALIBRATION_TEMP_PATH: Final[Path] = MODELS_DIR / "calibration_temp.json"
DEFAULT_VAL_LOGITS_PATH: Final[Path] = MODELS_DIR / "val_logits.npz"
DEFAULT_RELIABILITY_FIG_PATH: Final[Path] = FIGURES_DIR / "reliability_diagram.png"
DEFAULT_CALIBRATION_CSV_PATH: Final[Path] = TABLES_DIR / "calibration_val_summary.csv"
CANDIDATE_DISPLAY_LABELS: Final[dict[str, str]] = {
    "w4_1_resnet50_multimodal_ws_single": "ResNet-50 + Meta (Single)",
    "w4_1_resnet50_multimodal_ws_tta4x": "ResNet-50 + Meta (TTA 4x)",
    "w3_3_effb0_weighted_sampler_single": "EffNet-B0 Visual (Single)",
    "w3_3_effb0_weighted_sampler_tta4x": "EffNet-B0 Visual (TTA 4x)",
    "w3_5_effb0_multimodal_ws_single": "EffNet-B0 + Meta (Single)",
    "w3_5_effb0_multimodal_ws_tta4x": "EffNet-B0 + Meta (TTA 4x)",
    "w3_5_convnext_multimodal_ws_single": "ConvNeXt-Tiny + Meta (Single)",
    "w3_5_convnext_multimodal_ws_tta4x": "ConvNeXt-Tiny + Meta (TTA 4x)",
    "ensemble_4models_single": "Ensemble 3 thế hệ (Single)",
    "ensemble_4models_tta4x": "Ensemble 3 thế hệ (TTA 4x)",
}
H4_LOGITS_REQUIRED_KEYS: Final[frozenset[str]] = frozenset(
    {"logits", "calibrated_probs", "image_ids", "labels", "temperature"}
)
DEFAULT_NUM_ECE_BINS: Final[int] = 15
MIN_TEMPERATURE: Final[float] = 0.05
MAX_TEMPERATURE: Final[float] = 20.0


@dataclass(frozen=True)
class CalibrationMetrics:
    """Calibration and multiclass validation metrics computed from class probabilities."""

    nll: float
    ece: float
    mce: float
    brier_score: float
    balanced_accuracy: float
    macro_f1: float
    mel_recall: float
    malignant_roc_auc: float
    accuracy: float
    bin_edges: tuple[float, ...]
    bin_accuracies: tuple[float, ...]
    bin_confidences: tuple[float, ...]
    bin_counts: tuple[int, ...]

    def to_scalar_dict(self) -> dict[str, float]:
        """Serialize scalar calibration and classification metrics to plain floats."""
        return {
            "nll": round(self.nll, 6),
            "ece": round(self.ece, 6),
            "mce": round(self.mce, 6),
            "brier_score": round(self.brier_score, 6),
            "balanced_accuracy": round(self.balanced_accuracy, 6),
            "macro_f1": round(self.macro_f1, 6),
            "mel_recall": round(self.mel_recall, 6),
            "malignant_roc_auc": round(self.malignant_roc_auc, 6),
            "accuracy": round(self.accuracy, 6),
        }


@dataclass(frozen=True)
class TemperatureScalingResult:
    """Fitted Temperature Scaling scalar T* along with before/after validation metrics."""

    temperature: float
    metrics_before: CalibrationMetrics
    metrics_after: CalibrationMetrics
    argmax_preserved: bool
    n_val_samples: int


def apply_symmetric_tta_views(images: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Generate 4 symmetric dermoscopy views: original, horizontal flip, vertical flip, and 180-deg rotation."""
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"Expected images tensor of shape (B, 3, H, W), got {tuple(images.shape)}.")
    return (
        images,
        torch.flip(images, dims=(-1,)),
        torch.flip(images, dims=(-2,)),
        torch.flip(images, dims=(-2, -1)),
    )


def apply_temperature_scaling(
    logits: NDArray[np.floating[Any]],
    temperature: float,
) -> NDArray[np.float64]:
    """Scale raw logits by positive scalar temperature T and return float64 probabilities summing to 1."""
    logits_arr = np.asarray(logits, dtype=np.float64)
    if logits_arr.ndim != 2 or logits_arr.shape[1] != NUM_CLASSES or logits_arr.shape[0] < 1:
        raise ValueError(f"Expected logits shape (N, {NUM_CLASSES}) with N >= 1, got {logits_arr.shape}.")
    if not np.isfinite(logits_arr).all():
        raise ValueError("Logits contain NaN or Inf values.")
    temp = float(temperature)
    if not np.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"Temperature must be strictly positive and finite, got {temperature}.")

    scaled = logits_arr / temp
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    probs: NDArray[np.float64] = exp_vals / exp_vals.sum(axis=1, keepdims=True)
    return probs


def compute_calibration_metrics(
    y_true: NDArray[np.int64],
    probs: NDArray[np.floating[Any]],
    *,
    n_bins: int = DEFAULT_NUM_ECE_BINS,
) -> CalibrationMetrics:
    """Compute NLL, ECE, MCE, multi-class Brier score, and multiclass screening metrics."""
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}.")
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(probs, dtype=np.float64)

    if y_arr.ndim != 1 or len(y_arr) < 1:
        raise ValueError(f"y_true must be a non-empty 1D integer array, got shape {y_arr.shape}.")
    if p_arr.ndim != 2 or p_arr.shape != (len(y_arr), NUM_CLASSES):
        raise ValueError(f"Expected probs shape ({len(y_arr)}, {NUM_CLASSES}), got {p_arr.shape}.")
    if not np.isfinite(p_arr).all():
        raise ValueError("Probabilities contain NaN or Inf values.")
    if (p_arr < -1e-9).any():
        raise ValueError("Probabilities contain negative values.")
    if not np.allclose(p_arr.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("Probability rows must sum to 1.0.")
    if (y_arr < 0).any() or (y_arr >= NUM_CLASSES).any():
        raise ValueError(f"y_true values must lie in [0, {NUM_CLASSES - 1}].")

    p_clipped = np.clip(p_arr, 1e-12, 1.0)
    nll = float(-np.mean(np.log(p_clipped[np.arange(len(y_arr)), y_arr])))

    one_hot = np.zeros_like(p_arr)
    one_hot[np.arange(len(y_arr)), y_arr] = 1.0
    brier = float(np.mean(np.sum((p_arr - one_hot) ** 2, axis=1)))

    confidences = np.clip(p_arr.max(axis=1), 0.0, 1.0)
    preds = p_arr.argmax(axis=1).astype(np.int64)
    correct = (preds == y_arr).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_accs: list[float] = []
    bin_confs: list[float] = []
    bin_counts: list[int] = []
    ece = 0.0
    mce = 0.0
    n_total = float(len(y_arr))

    for bin_idx in range(n_bins):
        low = float(bin_edges[bin_idx])
        high = float(bin_edges[bin_idx + 1])
        if bin_idx == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        count = int(in_bin.sum())
        bin_counts.append(count)
        if count > 0:
            acc_bin = float(correct[in_bin].mean())
            conf_bin = float(confidences[in_bin].mean())
            gap = abs(acc_bin - conf_bin)
            ece += (count / n_total) * gap
            mce = max(mce, gap)
            bin_accs.append(acc_bin)
            bin_confs.append(conf_bin)
        else:
            bin_accs.append(0.0)
            bin_confs.append(0.0)

    bal_acc = float(balanced_accuracy_score(y_arr, preds))
    macro_f1 = float(f1_score(y_arr, preds, labels=list(range(NUM_CLASSES)), average="macro", zero_division=0))
    acc = float(accuracy_score(y_arr, preds))

    mel_idx = CLASS_TO_IDX["MEL"]
    mel_recall = float(
        recall_score((y_arr == mel_idx).astype(np.int64), (preds == mel_idx).astype(np.int64), zero_division=0)
    )
    y_mal = np.isin(y_arr, REFERRAL_CLASS_INDICES).astype(np.int64)
    p_mal = p_arr[:, list(REFERRAL_CLASS_INDICES)].sum(axis=1)
    mal_auc = float(roc_auc_score(y_mal, p_mal)) if len(np.unique(y_mal)) == 2 else float("nan")

    return CalibrationMetrics(
        nll=nll,
        ece=float(ece),
        mce=float(mce),
        brier_score=brier,
        balanced_accuracy=bal_acc,
        macro_f1=macro_f1,
        mel_recall=mel_recall,
        malignant_roc_auc=mal_auc,
        accuracy=acc,
        bin_edges=tuple(float(v) for v in bin_edges.tolist()),
        bin_accuracies=tuple(bin_accs),
        bin_confidences=tuple(bin_confs),
        bin_counts=tuple(bin_counts),
    )


def fit_temperature_scaling(
    val_logits: NDArray[np.floating[Any]],
    y_val: NDArray[np.int64],
    *,
    split: str = "val",
    n_bins: int = DEFAULT_NUM_ECE_BINS,
    max_iter: int = 100,
) -> TemperatureScalingResult:
    """Fit a single positive scalar temperature T* minimizing NLL strictly on split == 'val'."""
    if split != "val":
        raise ValueError(
            f"Temperature Scaling T* must be fitted strictly on split == 'val' (test split is locked); got {split!r}."
        )
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}.")

    logits_np = np.asarray(val_logits, dtype=np.float64)
    y_np = np.asarray(y_val, dtype=np.int64)
    if logits_np.ndim != 2 or logits_np.shape != (len(y_np), NUM_CLASSES):
        raise ValueError(f"Expected val_logits shape ({len(y_np)}, {NUM_CLASSES}), got {logits_np.shape}.")
    if not np.isfinite(logits_np).all():
        raise ValueError("val_logits contains NaN or Inf values.")

    raw_probs = apply_temperature_scaling(logits_np, 1.0)
    metrics_before = compute_calibration_metrics(y_np, raw_probs, n_bins=n_bins)

    logits_t = torch.tensor(logits_np, dtype=torch.float64)
    targets_t = torch.tensor(y_np, dtype=torch.long)

    # Parameterize T = exp(log_temp) so temperature remains strictly positive throughout L-BFGS.
    log_min = float(np.log(MIN_TEMPERATURE))
    log_max = float(np.log(MAX_TEMPERATURE))
    log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float64))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def _closure() -> Tensor:
        optimizer.zero_grad()
        clamped_log = torch.clamp(log_temp, min=log_min, max=log_max)
        temp_t = torch.exp(clamped_log)
        loss = F.cross_entropy(logits_t / temp_t, targets_t)
        cast(Any, loss).backward()
        return loss

    cast(Any, optimizer).step(_closure)
    candidate_temp = float(torch.exp(torch.clamp(log_temp.detach(), min=log_min, max=log_max)).item())
    candidate_probs = apply_temperature_scaling(logits_np, candidate_temp)
    candidate_metrics = compute_calibration_metrics(y_np, candidate_probs, n_bins=n_bins)

    # Guarantee calibrated NLL is never worse than uncalibrated T=1.0 due to numerical edge cases.
    if candidate_metrics.nll <= metrics_before.nll:
        best_temp = candidate_temp
        cal_probs = candidate_probs
        metrics_after = candidate_metrics
    else:
        best_temp = 1.0
        cal_probs = raw_probs
        metrics_after = metrics_before

    argmax_preserved = bool(np.array_equal(raw_probs.argmax(axis=1), cal_probs.argmax(axis=1)))
    return TemperatureScalingResult(
        temperature=best_temp,
        metrics_before=metrics_before,
        metrics_after=metrics_after,
        argmax_preserved=argmax_preserved,
        n_val_samples=len(y_np),
    )


def combine_model_logits(
    logits_list: Sequence[NDArray[np.floating[Any]]],
    weights: Sequence[float] | None = None,
) -> NDArray[np.float32]:
    """Compute a normalized weighted average of raw logits across multiple models."""
    if not logits_list:
        raise ValueError("logits_list must contain at least one (N, 8) logit array.")
    arrays = [np.asarray(arr, dtype=np.float64) for arr in logits_list]
    ref_shape = arrays[0].shape
    if len(ref_shape) != 2 or ref_shape[1] != NUM_CLASSES or ref_shape[0] < 1:
        raise ValueError(f"Expected logit arrays of shape (N, {NUM_CLASSES}), got {ref_shape}.")
    for idx, arr in enumerate(arrays):
        if arr.shape != ref_shape:
            raise ValueError(f"Logits array at index {idx} has shape {arr.shape}; expected {ref_shape}.")
        if not np.isfinite(arr).all():
            raise ValueError(f"Logits array at index {idx} contains NaN or Inf values.")

    if weights is None:
        w = np.full(len(arrays), 1.0 / len(arrays), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.ndim != 1 or len(w) != len(arrays):
            raise ValueError(f"Expected {len(arrays)} ensemble weights, got shape {w.shape}.")
        if not np.isfinite(w).all() or (w <= 0.0).any():
            raise ValueError("All ensemble weights must be strictly positive and finite.")
        w = w / w.sum()

    blended = np.zeros(ref_shape, dtype=np.float64)
    for weight, arr in zip(w.tolist(), arrays, strict=True):
        blended += weight * arr
    return np.ascontiguousarray(blended, dtype=np.float32)


@torch.inference_mode()
def predict_logits_from_loader(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    *,
    device: torch.device,
    use_tta: bool = True,
    use_amp: bool = True,
) -> tuple[NDArray[np.float32], NDArray[np.str_], NDArray[np.int64]]:
    """Run deterministic inference (optionally with symmetric 4x TTA) and return aligned logits, IDs, and labels."""
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"

    logits_chunks: list[NDArray[np.float32]] = []
    ids_chunks: list[str] = []
    labels_chunks: list[NDArray[np.int64]] = []

    for batch in loader:
        images: Tensor = batch["image"].to(device, non_blocking=True)
        metadata: Tensor | None = batch["metadata"].to(device, non_blocking=True) if "metadata" in batch else None
        targets: Tensor = batch["label"]
        batch_ids = [str(item) for item in batch["image_id"]]

        views = apply_symmetric_tta_views(images) if use_tta else (images,)
        accum_logits: Tensor | None = None
        for view in views:
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                view_logits: Tensor = model(view, metadata) if metadata is not None else model(view)
            view_fp32 = view_logits.float()
            accum_logits = view_fp32 if accum_logits is None else (accum_logits + view_fp32)

        assert accum_logits is not None
        mean_logits = (accum_logits / float(len(views))).cpu().numpy().astype(np.float32)
        logits_chunks.append(mean_logits)
        ids_chunks.extend(batch_ids)
        labels_chunks.append(targets.cpu().numpy().astype(np.int64))

    if not logits_chunks:
        raise ValueError("DataLoader produced zero batches during inference.")

    all_logits = np.ascontiguousarray(np.concatenate(logits_chunks, axis=0), dtype=np.float32)
    all_ids = np.asarray(ids_chunks, dtype=str)
    all_labels = np.concatenate(labels_chunks, axis=0).astype(np.int64)
    if not np.isfinite(all_logits).all():
        raise ValueError("Model inference produced NaN or Inf logits.")
    return all_logits, all_ids, all_labels


def predict_checkpoint_logits(
    checkpoint_path: Path,
    split_df: pd.DataFrame,
    *,
    split: str = "val",
    raw_dir: Path = RAW_DATA_DIR,
    metadata_features: NDArray[np.float32] | None = None,
    batch_size: int = 64,
    num_workers: int = 0,
    use_tta: bool = True,
    use_amp: bool = True,
    device: torch.device | None = None,
    allow_test_split: bool = False,
    seed: int = DEFAULT_SEED,
) -> tuple[NDArray[np.float32], NDArray[np.str_], NDArray[np.int64], dict[str, Any]]:
    """Load a checkpoint safely and run deterministic (4x TTA or single-view) inference on val (test locked)."""
    if split == "test" and not allow_test_split:
        raise ValueError("Test split inference is locked until referral threshold tau* is locked on val.")
    if split not in ("val", "test"):
        raise ValueError(f"Expected split in ('val', 'test'), got {split!r}.")
    if split_df.empty:
        raise ValueError(f"split_df for split={split!r} must not be empty.")
    if set(split_df["split"].astype(str).unique()) != {split}:
        raise ValueError(f"split_df contains rows outside split == {split!r}.")

    run_device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, payload = load_model_from_checkpoint(checkpoint_path, device=run_device)
    backbone_name = str(payload["backbone_name"])
    is_multimodal = bool(payload.get("is_multimodal", False))

    meta_for_ds: NDArray[np.float32] | None = metadata_features if is_multimodal else None
    dataset = ISICDataset(
        split_df,
        split=split,
        raw_dir=raw_dir,
        backbone_name=backbone_name,
        aug_level="none",
        metadata_features=meta_for_ds,
        seed=seed,
    )
    loader = build_dataloader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        seed=seed,
    )
    logits, image_ids, labels = predict_logits_from_loader(
        model,
        loader,
        device=run_device,
        use_tta=use_tta,
        use_amp=use_amp,
    )
    expected_ids = split_df["image"].astype(str).str.strip().to_numpy(dtype=str)
    expected_labels = split_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    if not np.array_equal(image_ids, expected_ids):
        raise ValueError("Inferred image_ids do not match split_df row ordering.")
    if not np.array_equal(labels, expected_labels):
        raise ValueError("Inferred labels do not match H1 CLASS_TO_IDX targets.")
    return logits, image_ids, labels, payload


def plot_reliability_diagram(
    result: TemperatureScalingResult,
    output_path: Path = DEFAULT_RELIABILITY_FIG_PATH,
    *,
    model_label: str = "Best Validation Model (4x TTA)",
) -> Path:
    """Plot side-by-side Reliability Diagrams before (T=1.00) and after Temperature Scaling (T*)."""
    target = Path(output_path)
    ensure_dir(target.parent)
    display_label = CANDIDATE_DISPLAY_LABELS.get(model_label, model_label)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.1), dpi=180, sharey=True, layout="constrained")
    layout_engine = fig.get_layout_engine()
    if isinstance(layout_engine, ConstrainedLayoutEngine):
        layout_engine.set(w_pad=0.10, wspace=0.08)

    panels = [
        (axes[0], result.metrics_before, "A. Trước hiệu chỉnh (T = 1.000)", OKABE_ITO_PALETTE["vermillion"]),
        (
            axes[1],
            result.metrics_after,
            f"B. Sau Temperature Scaling (T* = {result.temperature:.3f})",
            OKABE_ITO_PALETTE["bluish_green"],
        ),
    ]

    for ax, m, title, bar_color in panels:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        edges = np.asarray(m.bin_edges, dtype=np.float64)
        widths = np.diff(edges)
        centers = edges[:-1] + widths / 2.0
        accs = np.asarray(m.bin_accuracies, dtype=np.float64)
        confs = np.asarray(m.bin_confidences, dtype=np.float64)
        counts = np.asarray(m.bin_counts, dtype=np.int64)
        non_empty = counts > 0

        ax.plot(
            [0.0, 1.0], [0.0, 1.0], linestyle="--", color="#334155", linewidth=1.2, label="Hiệu chỉnh lý tưởng (y = x)"
        )
        ax.bar(
            centers[non_empty],
            accs[non_empty],
            width=widths[non_empty] * 0.88,
            color=bar_color,
            alpha=0.85,
            edgecolor="#0F172A",
            linewidth=0.7,
            label="Độ chính xác thực nghiệm",
        )
        # Draw calibration gap between empirical accuracy and mean predicted confidence per bin.
        gap_bottom = np.minimum(accs[non_empty], confs[non_empty])
        gap_height = np.abs(confs[non_empty] - accs[non_empty])
        ax.bar(
            centers[non_empty],
            gap_height,
            bottom=gap_bottom,
            width=widths[non_empty] * 0.88,
            color="#FCA5A5",
            alpha=0.45,
            edgecolor=OKABE_ITO_PALETTE["target_red"],
            hatch="///",
            linewidth=0.6,
            label="Sai lệch |Acc - Conf|",
        )

        stats_box = (
            f"ECE    = {m.ece:.4f}\n"
            f"MCE    = {m.mce:.4f}\n"
            f"NLL    = {m.nll:.4f}\n"
            f"Brier  = {m.brier_score:.4f}\n"
            f"BalAcc = {m.balanced_accuracy:.4f}"
        )
        ax.text(
            0.04,
            0.95,
            stats_box,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.6,
            family="monospace",
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8", "alpha": 0.95},
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Độ tự tin dự đoán (Max Softmax Confidence)", fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(alpha=0.28, linestyle="--")
        ax.legend(loc="lower right", fontsize=8.0, framealpha=0.95)

    n_val_fmt = f"{result.n_val_samples:,}"
    axes[0].set_ylabel("Độ chính xác thực tế trong từng khoảng (15 bins)", fontsize=9.5)
    fig.suptitle(
        f"Reliability Diagram trên tập validation (n = {n_val_fmt}): {display_label}",
        fontsize=11.6,
        fontweight="bold",
    )
    fig.savefig(target, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target


DEFAULT_TTA_COMPARISON_FIG_PATH: Final[Path] = FIGURES_DIR / "w4_01_three_architectures_tta.png"


def plot_three_architectures_tta(
    summary_df: pd.DataFrame,
    output_path: Path = DEFAULT_TTA_COMPARISON_FIG_PATH,
    *,
    target_bal_acc: float = 0.65,
) -> Path:
    """Plot horizontal bar comparison across 3 architectures (Single vs 4x TTA) and ensemble from zero x-origin."""
    required_cols = {"candidate", "val_bal_acc", "val_macro_f1", "val_malignant_auc", "val_mel_recall"}
    missing = sorted(required_cols - set(summary_df.columns))
    if missing:
        raise ValueError(f"summary_df is missing required columns for TTA chart: {missing}")
    if summary_df.empty:
        raise ValueError("summary_df cannot be empty when plotting TTA comparison.")

    present_ordered = [c for c in CANDIDATE_DISPLAY_LABELS if c in set(summary_df["candidate"].astype(str))]
    if len(present_ordered) == len(summary_df):
        plot_df = summary_df.set_index("candidate").loc[present_ordered].reset_index()
    else:
        plot_df = summary_df.sort_values("val_bal_acc", ascending=True).reset_index(drop=True)
    plot_df["label"] = plot_df["candidate"].astype(str).map(lambda c: CANDIDATE_DISPLAY_LABELS.get(c, c))

    target = Path(output_path)
    ensure_dir(target.parent)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 6.2), dpi=180, sharey=True, layout="constrained")
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    y = np.arange(len(plot_df))
    h = 0.37

    ax1.barh(
        y + h / 2,
        plot_df["val_bal_acc"],
        height=h,
        color=OKABE_ITO_PALETTE["blue"],
        zorder=2,
        label="Val Balanced Acc",
    )
    ax1.barh(
        y - h / 2,
        plot_df["val_macro_f1"],
        height=h,
        color=OKABE_ITO_PALETTE["dark_teal"],
        zorder=2,
        label="Val Macro-F1",
    )
    ax1.axvline(
        target_bal_acc,
        color=OKABE_ITO_PALETTE["target_red"],
        linestyle="--",
        linewidth=1.3,
        zorder=1,
        label=f"Mục tiêu ({target_bal_acc:.2f})",
    )
    for idx, row in plot_df.iterrows():
        for col_name, y_off, bar_color in (
            ("val_bal_acc", h / 2, OKABE_ITO_PALETTE["blue"]),
            ("val_macro_f1", -h / 2, OKABE_ITO_PALETTE["dark_teal"]),
        ):
            val = float(row[col_name])
            # Anchor inside the bar left of target_bal_acc so the dashed goal line never crosses text.
            if 0.20 <= val < target_bal_acc + 0.09:
                x_pos = min(val, target_bal_acc) - 0.012
                ha = "right"
                txt_color = "white"
            else:
                x_pos = val + 0.010
                ha = "left"
                txt_color = bar_color
            ax1.text(
                x_pos,
                float(idx) + y_off,
                f"{val:.4f}",
                va="center",
                ha=ha,
                fontsize=7.9,
                fontweight="bold" if col_name == "val_bal_acc" else "normal",
                color=txt_color,
                zorder=3,
            )

    ax1.set_yticks(y)
    ax1.set_yticklabels(plot_df["label"], fontsize=8.8)
    ax1.set_xlim(0.0, max(0.73, target_bal_acc + 0.08))
    ax1.set_xlabel("Điểm đa lớp trên tập validation (2,448 ảnh)")
    ax1.set_title("A. Val Balanced Accuracy và Macro-F1", fontsize=10.5, fontweight="bold", pad=28)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=8.3, frameon=False)
    ax1.grid(axis="x", alpha=0.3, linestyle="--")

    ax2.barh(
        y + h / 2,
        plot_df["val_malignant_auc"],
        height=h,
        color=OKABE_ITO_PALETTE["blue"],
        zorder=2,
        label="Val Malignant ROC-AUC",
    )
    ax2.barh(
        y - h / 2,
        plot_df["val_mel_recall"],
        height=h,
        color=OKABE_ITO_PALETTE["orange"],
        zorder=2,
        label="Val MEL Recall",
    )
    for idx, row in plot_df.iterrows():
        ax2.text(
            float(row["val_malignant_auc"]) + 0.012,
            float(idx) + h / 2,
            f"{float(row['val_malignant_auc']):.4f}",
            va="center",
            ha="left",
            fontsize=7.9,
            fontweight="bold",
            color=OKABE_ITO_PALETTE["blue"],
        )
        ax2.text(
            float(row["val_mel_recall"]) + 0.012,
            float(idx) - h / 2,
            f"{float(row['val_mel_recall']):.4f}",
            va="center",
            ha="left",
            fontsize=7.9,
            color="#9A5B00",
        )
    ax2.set_xlim(0.0, 1.10)
    ax2.set_xlabel("Chỉ số sàng lọc ác tính trên tập validation")
    ax2.set_title("B. Val Malignant ROC-AUC và MEL Recall", fontsize=10.5, fontweight="bold", pad=28)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.3, frameon=False)
    ax2.grid(axis="x", alpha=0.3, linestyle="--")

    fig.suptitle(
        "Bước 4.1 - 4.2: So sánh 3 thế hệ kiến trúc (Single vs TTA 4x) và Ensemble vượt mốc 0.65 trên val",
        fontsize=11.8,
        fontweight="bold",
    )
    fig.savefig(target, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target


def save_h4_logits_npz(
    output_path: Path,
    *,
    logits: NDArray[np.floating[Any]],
    image_ids: NDArray[np.str_],
    labels: NDArray[np.int64],
    temperature: float,
) -> Path:
    """Atomically write H4 Step 1/2 logits artifact (.npz) with pre- and post-calibration arrays."""
    logits_f32 = np.ascontiguousarray(np.asarray(logits, dtype=np.float32))
    ids_arr = np.asarray(image_ids, dtype=str)
    labels_i64 = np.asarray(labels, dtype=np.int64)

    if logits_f32.ndim != 2 or logits_f32.shape[1] != NUM_CLASSES or logits_f32.shape[0] < 1:
        raise ValueError(f"Expected logits shape (N, {NUM_CLASSES}), got {logits_f32.shape}.")
    if ids_arr.ndim != 1 or len(ids_arr) != logits_f32.shape[0]:
        raise ValueError("image_ids length must match logits row count.")
    if labels_i64.ndim != 1 or len(labels_i64) != logits_f32.shape[0]:
        raise ValueError("labels length must match logits row count.")
    if not np.isfinite(logits_f32).all():
        raise ValueError("logits contains NaN or Inf values.")
    if (labels_i64 < 0).any() or (labels_i64 >= NUM_CLASSES).any():
        raise ValueError(f"labels must lie in [0, {NUM_CLASSES - 1}].")

    cal_probs_f32 = np.ascontiguousarray(
        apply_temperature_scaling(logits_f32, temperature),
        dtype=np.float32,
    )
    temp_arr = np.asarray([float(temperature)], dtype=np.float64)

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
            logits=logits_f32,
            calibrated_probs=cal_probs_f32,
            image_ids=ids_arr,
            labels=labels_i64,
            temperature=temp_arr,
        )
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def load_h4_logits_npz(
    npz_path: Path,
    *,
    expected_image_ids: NDArray[np.str_] | None = None,
    expected_labels: NDArray[np.int64] | None = None,
) -> dict[str, Any]:
    """Load and strictly verify an H4 logits .npz archive with allow_pickle=False."""
    source = Path(npz_path)
    if not source.is_file():
        raise FileNotFoundError(f"Missing H4 logits archive at {source}")

    with np.load(source, allow_pickle=False) as archive:
        actual_keys = set(archive.files)
        if actual_keys != H4_LOGITS_REQUIRED_KEYS:
            raise ValueError(
                f"{source.name}: expected keys {sorted(H4_LOGITS_REQUIRED_KEYS)}, got {sorted(actual_keys)}."
            )
        logits = np.asarray(archive["logits"], dtype=np.float32)
        calibrated_probs = np.asarray(archive["calibrated_probs"], dtype=np.float32)
        image_ids = np.asarray(archive["image_ids"], dtype=str)
        labels = np.asarray(archive["labels"], dtype=np.int64)
        temp_arr = np.asarray(archive["temperature"], dtype=np.float64)

    if logits.ndim != 2 or logits.shape[1] != NUM_CLASSES or logits.shape[0] < 1:
        raise ValueError(f"{source.name}: invalid logits shape {logits.shape}.")
    if calibrated_probs.shape != logits.shape or not np.isfinite(calibrated_probs).all():
        raise ValueError(f"{source.name}: invalid calibrated_probs shape or non-finite values.")
    if not np.isfinite(logits).all():
        raise ValueError(f"{source.name}: logits contains non-finite values.")
    if image_ids.ndim != 1 or len(image_ids) != logits.shape[0]:
        raise ValueError(f"{source.name}: image_ids must be 1D with length {logits.shape[0]}, got {image_ids.shape}.")
    if labels.ndim != 1 or len(labels) != logits.shape[0]:
        raise ValueError(f"{source.name}: labels must be 1D with length {logits.shape[0]}, got {labels.shape}.")
    if (labels < 0).any() or (labels >= NUM_CLASSES).any():
        raise ValueError(f"{source.name}: labels must lie in [0, {NUM_CLASSES - 1}].")
    if temp_arr.size != 1:
        raise ValueError(f"{source.name}: temperature must contain exactly one scalar value.")
    temp_val = float(temp_arr.reshape(-1)[0])
    if not np.isfinite(temp_val) or temp_val <= 0.0:
        raise ValueError(f"{source.name}: temperature must be a single strictly positive float.")
    if expected_image_ids is not None and not np.array_equal(image_ids, expected_image_ids):
        raise ValueError(f"{source.name}: image_ids do not match expected split ordering.")
    if expected_labels is not None and not np.array_equal(labels, expected_labels):
        raise ValueError(f"{source.name}: labels do not match expected H1 labels.")

    return {
        "logits": logits,
        "calibrated_probs": calibrated_probs,
        "image_ids": image_ids,
        "labels": labels,
        "temperature": temp_val,
    }


def save_calibration_temp_json(
    result: TemperatureScalingResult,
    output_path: Path = DEFAULT_CALIBRATION_TEMP_PATH,
    *,
    model_id: str,
    checkpoints: Sequence[Path],
    weights: Sequence[float],
    use_tta: bool,
) -> Path:
    """Atomically write models/calibration_temp.json for H4 Step 1 handoff."""
    target = Path(output_path)
    ensure_dir(target.parent)
    payload: dict[str, Any] = {
        "temperature": round(float(result.temperature), 6),
        "model_id": str(model_id),
        "checkpoints": [format_display_path(Path(p)) for p in checkpoints],
        "weights": [round(float(w), 6) for w in weights],
        "use_tta": bool(use_tta),
        "tta_views": 4 if use_tta else 1,
        "split_fitted": "val",
        "n_val_samples": int(result.n_val_samples),
        "argmax_preserved": bool(result.argmax_preserved),
        "class_names": list(CLASS_NAMES),
        "referral_classes": list(REFERRAL_CLASSES),
        "metrics_before": result.metrics_before.to_scalar_dict(),
        "metrics_after": result.metrics_after.to_scalar_dict(),
    }

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def load_calibration_temp_json(path: Path = DEFAULT_CALIBRATION_TEMP_PATH) -> dict[str, Any]:
    """Load and validate a calibration_temp.json file fitted on val."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Missing calibration temperature JSON at {source}")
    data = cast(dict[str, Any], json.loads(source.read_text(encoding="utf-8")))
    temp = float(data["temperature"])
    if not np.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"Invalid calibration temperature {temp} in {source}")
    if data.get("split_fitted") != "val":
        raise ValueError(f"Calibration JSON must be fitted on 'val', got {data.get('split_fitted')!r}.")
    return data


def _save_csv_atomically(df: pd.DataFrame, output_path: Path) -> Path:
    target = Path(output_path)
    ensure_dir(target.parent)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            df.to_csv(handle, index=False)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for validation-only TTA evaluation, Temperature Scaling, and H4 Step 1 export."""
    parser = argparse.ArgumentParser(
        description="Run symmetric 4x TTA and fit Temperature Scaling T* strictly on split == 'val' (H4 Step 1)."
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        type=Path,
        required=True,
        help="One or more checkpoint .pt files to evaluate (and ensemble when >= 2) on val.",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional positive ensemble weights matching --checkpoints.",
    )
    parser.add_argument("--no-tta", action="store_true", help="Disable symmetric 4x TTA (single-view only).")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-logits", type=Path, default=DEFAULT_VAL_LOGITS_PATH)
    parser.add_argument("--output-temp-json", type=Path, default=DEFAULT_CALIBRATION_TEMP_PATH)
    parser.add_argument("--output-figure", type=Path, default=DEFAULT_RELIABILITY_FIG_PATH)
    parser.add_argument("--output-tta-figure", type=Path, default=DEFAULT_TTA_COMPARISON_FIG_PATH)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_CALIBRATION_CSV_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    if args.weights is not None:
        if len(args.weights) != len(args.checkpoints):
            parser.error("--weights length must match --checkpoints length.")
        if any((not np.isfinite(w)) or w <= 0.0 for w in args.weights):
            parser.error("All --weights values must be finite and strictly positive (> 0).")
    return args


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for W3.2 validation TTA comparison, T* calibration, and H4 Step 1 export."""
    args = parse_args(argv)
    seed_everything(args.seed)

    labels_df = load_verified_labels(labels_path=LABELS_CSV_PATH, expected_splits=EXPECTED_SPLIT_COUNTS)
    train_df = labels_df.loc[labels_df["split"] == "train"].reset_index(drop=True)
    val_df = labels_df.loc[labels_df["split"] == "val"].reset_index(drop=True)

    # Fit clinical metadata preprocessor strictly on train rows (H3 anti-leakage contract).
    prep_h3 = MetadataPreprocessor(include_interactions=True).fit(train_df)
    x_val_meta = prep_h3.transform(val_df)
    run_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    summary_rows: list[dict[str, Any]] = []
    candidates: list[tuple[str, list[Path], list[float], bool, NDArray[np.float32], float]] = []
    tta_logits_by_ckpt: list[NDArray[np.float32]] = []
    single_logits_by_ckpt: list[NDArray[np.float32]] = []
    val_ids: NDArray[np.str_] | None = None
    val_labels: NDArray[np.int64] | None = None

    for ckpt in args.checkpoints:
        # Always measure single-view baseline on val to quantify exact delta of 4x TTA.
        t0 = time.perf_counter()
        lg_single, ids, y_val, payload = predict_checkpoint_logits(
            ckpt,
            val_df,
            split="val",
            raw_dir=RAW_DATA_DIR,
            metadata_features=x_val_meta,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_tta=False,
            device=run_device,
            seed=args.seed,
        )
        t_single = time.perf_counter() - t0
        val_ids = ids
        val_labels = y_val
        single_logits_by_ckpt.append(lg_single)
        run_name = str(payload.get("run_id", ckpt.stem))

        m_single = compute_calibration_metrics(y_val, apply_temperature_scaling(lg_single, 1.0))
        summary_rows.append(
            {
                "candidate": f"{run_name}_single",
                "mode": "single_view",
                "n_models": 1,
                "infer_time_sec": round(t_single, 2),
                "val_bal_acc": round(m_single.balanced_accuracy, 4),
                "val_macro_f1": round(m_single.macro_f1, 4),
                "val_mel_recall": round(m_single.mel_recall, 4),
                "val_malignant_auc": round(m_single.malignant_roc_auc, 4),
                "val_accuracy": round(m_single.accuracy, 4),
                "ece_raw": round(m_single.ece, 4),
                "nll_raw": round(m_single.nll, 4),
            }
        )
        candidates.append((f"{run_name}_single", [ckpt], [1.0], False, lg_single, m_single.balanced_accuracy))

        if not args.no_tta:
            t1 = time.perf_counter()
            lg_tta, _, _, _ = predict_checkpoint_logits(
                ckpt,
                val_df,
                split="val",
                raw_dir=RAW_DATA_DIR,
                metadata_features=x_val_meta,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                use_tta=True,
                device=run_device,
                seed=args.seed,
            )
            t_tta = time.perf_counter() - t1
            tta_logits_by_ckpt.append(lg_tta)
            m_tta = compute_calibration_metrics(y_val, apply_temperature_scaling(lg_tta, 1.0))
            summary_rows.append(
                {
                    "candidate": f"{run_name}_tta4x",
                    "mode": "tta_4x",
                    "n_models": 1,
                    "infer_time_sec": round(t_tta, 2),
                    "val_bal_acc": round(m_tta.balanced_accuracy, 4),
                    "val_macro_f1": round(m_tta.macro_f1, 4),
                    "val_mel_recall": round(m_tta.mel_recall, 4),
                    "val_malignant_auc": round(m_tta.malignant_roc_auc, 4),
                    "val_accuracy": round(m_tta.accuracy, 4),
                    "ece_raw": round(m_tta.ece, 4),
                    "nll_raw": round(m_tta.nll, 4),
                }
            )
            candidates.append((f"{run_name}_tta4x", [ckpt], [1.0], True, lg_tta, m_tta.balanced_accuracy))

    assert val_ids is not None and val_labels is not None

    if len(args.checkpoints) >= 2:
        raw_weights = (
            [float(w) for w in args.weights]
            if args.weights is not None
            else [1.0 / len(args.checkpoints)] * len(args.checkpoints)
        )
        norm_weights = [w / sum(raw_weights) for w in raw_weights]

        ens_single = combine_model_logits(single_logits_by_ckpt, weights=norm_weights)
        m_es = compute_calibration_metrics(val_labels, apply_temperature_scaling(ens_single, 1.0))
        summary_rows.append(
            {
                "candidate": f"ensemble_{len(args.checkpoints)}models_single",
                "mode": "ensemble_single",
                "n_models": len(args.checkpoints),
                "infer_time_sec": round(
                    sum(r["infer_time_sec"] for r in summary_rows if r["mode"] == "single_view"), 2
                ),
                "val_bal_acc": round(m_es.balanced_accuracy, 4),
                "val_macro_f1": round(m_es.macro_f1, 4),
                "val_mel_recall": round(m_es.mel_recall, 4),
                "val_malignant_auc": round(m_es.malignant_roc_auc, 4),
                "val_accuracy": round(m_es.accuracy, 4),
                "ece_raw": round(m_es.ece, 4),
                "nll_raw": round(m_es.nll, 4),
            }
        )
        candidates.append(
            (
                f"ensemble_{len(args.checkpoints)}models_single",
                list(args.checkpoints),
                norm_weights,
                False,
                ens_single,
                m_es.balanced_accuracy,
            )
        )

        if not args.no_tta and len(tta_logits_by_ckpt) == len(args.checkpoints):
            ens_tta = combine_model_logits(tta_logits_by_ckpt, weights=norm_weights)
            m_et = compute_calibration_metrics(val_labels, apply_temperature_scaling(ens_tta, 1.0))
            summary_rows.append(
                {
                    "candidate": f"ensemble_{len(args.checkpoints)}models_tta4x",
                    "mode": "ensemble_tta_4x",
                    "n_models": len(args.checkpoints),
                    "infer_time_sec": round(sum(r["infer_time_sec"] for r in summary_rows if r["mode"] == "tta_4x"), 2),
                    "val_bal_acc": round(m_et.balanced_accuracy, 4),
                    "val_macro_f1": round(m_et.macro_f1, 4),
                    "val_mel_recall": round(m_et.mel_recall, 4),
                    "val_malignant_auc": round(m_et.malignant_roc_auc, 4),
                    "val_accuracy": round(m_et.accuracy, 4),
                    "ece_raw": round(m_et.ece, 4),
                    "nll_raw": round(m_et.nll, 4),
                }
            )
            candidates.append(
                (
                    f"ensemble_{len(args.checkpoints)}models_tta4x",
                    list(args.checkpoints),
                    norm_weights,
                    True,
                    ens_tta,
                    m_et.balanced_accuracy,
                )
            )

    # Select winning configuration strictly by Validation Balanced Accuracy.
    winner_id, winner_ckpts, winner_weights, winner_tta, winner_logits, _ = max(candidates, key=lambda c: c[5])
    cal_result = fit_temperature_scaling(winner_logits, val_labels, split="val")

    summary_df = pd.DataFrame(summary_rows)
    _save_csv_atomically(summary_df, args.output_csv)
    save_h4_logits_npz(
        args.output_logits,
        logits=winner_logits,
        image_ids=val_ids,
        labels=val_labels,
        temperature=cal_result.temperature,
    )
    save_calibration_temp_json(
        cal_result,
        args.output_temp_json,
        model_id=winner_id,
        checkpoints=winner_ckpts,
        weights=winner_weights,
        use_tta=winner_tta,
    )
    plot_reliability_diagram(cal_result, args.output_figure, model_label=winner_id)
    plot_three_architectures_tta(summary_df, args.output_tta_figure)

    logger.info(
        "Winner on val: %s | T*=%.4f | BalAcc=%.4f (argmax_preserved=%s) | ECE: %.4f -> %.4f | NLL: %.4f -> %.4f",
        winner_id,
        cal_result.temperature,
        cal_result.metrics_after.balanced_accuracy,
        cal_result.argmax_preserved,
        cal_result.metrics_before.ece,
        cal_result.metrics_after.ece,
        cal_result.metrics_before.nll,
        cal_result.metrics_after.nll,
    )
    print(summary_df.to_string(index=False))
    print(
        f"\nCALIBRATION SUMMARY ({winner_id}): T*={cal_result.temperature:.4f} | "
        f"ECE {cal_result.metrics_before.ece:.4f} -> {cal_result.metrics_after.ece:.4f} | "
        f"NLL {cal_result.metrics_before.nll:.4f} -> {cal_result.metrics_after.nll:.4f} | "
        f"Brier {cal_result.metrics_before.brier_score:.4f} -> {cal_result.metrics_after.brier_score:.4f} | "
        f"BalAcc={cal_result.metrics_after.balanced_accuracy:.4f} | MalAUC={cal_result.metrics_after.malignant_roc_auc:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

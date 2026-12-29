"""Multiclass skin-lesion evaluation metrics, referral scoring, and 8x8 confusion matrix plots."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from src.config import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    FIGURES_DIR,
    FORBIDDEN_LESION_PLACEHOLDERS,
    NUM_CLASSES,
    REFERRAL_CLASSES,
)
from src.utils import ensure_dir

DEFAULT_CONFUSION_MATRIX_FIG_PATH: Final[Path] = FIGURES_DIR / "test_confusion_matrix.png"

PER_CLASS_COLUMNS: Final[tuple[str, ...]] = (
    "class_name",
    "support_images",
    "support_lesions",
    "recall",
    "precision",
    "f1",
    "specificity",
    "roc_auc",
    "pr_auc",
)


@dataclass(frozen=True)
class MulticlassSummary:
    """Aggregate 8-class evaluation metrics summarizing imbalanced screening performance."""

    balanced_accuracy: float
    macro_f1: float
    accuracy: float
    n_images: int
    n_lesions: int | None
    n_present_classes: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize multiclass summary fields to a plain dictionary."""
        return {
            "balanced_accuracy": float(self.balanced_accuracy),
            "macro_f1": float(self.macro_f1),
            "accuracy": float(self.accuracy),
            "n_images": int(self.n_images),
            "n_lesions": int(self.n_lesions) if self.n_lesions is not None else None,
            "n_present_classes": int(self.n_present_classes),
        }


@dataclass(frozen=True)
class ConfusionMatrices:
    """Paired 8x8 count and row-normalized (recall) confusion matrices."""

    counts: NDArray[np.int64]
    row_normalized: NDArray[np.float64]
    class_names: tuple[str, ...]

    def counts_dataframe(self) -> pd.DataFrame:
        """Return integer confusion matrix counts indexed by true and predicted classes."""
        return pd.DataFrame(self.counts, index=list(self.class_names), columns=list(self.class_names))

    def normalized_dataframe(self) -> pd.DataFrame:
        """Return row-normalized recall ratios in [0, 1] indexed by true and predicted classes."""
        return pd.DataFrame(self.row_normalized, index=list(self.class_names), columns=list(self.class_names))


@dataclass(frozen=True)
class ReferralMetrics:
    """Binary referral-screening metrics evaluated at a fixed malignant probability threshold."""

    threshold: float
    malignant_sensitivity: float
    mel_sensitivity: float
    specificity: float
    referral_rate: float
    referral_rate_pct: float
    referred_count: int
    total_count: int
    referral_fraction: str
    ppv: float
    npv: float
    tp: int
    fp: int
    tn: int
    fn: int
    mel_referred_count: int
    mel_total_count: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize binary referral metrics to plain JSON-compatible scalars."""
        return {
            "threshold": float(self.threshold),
            "malignant_sensitivity": float(self.malignant_sensitivity),
            "mel_sensitivity": float(self.mel_sensitivity),
            "specificity": float(self.specificity),
            "referral_rate": float(self.referral_rate),
            "referral_rate_pct": float(self.referral_rate_pct),
            "referred_count": int(self.referred_count),
            "total_count": int(self.total_count),
            "referral_fraction": self.referral_fraction,
            "ppv": float(self.ppv),
            "npv": float(self.npv),
            "tp": int(self.tp),
            "fp": int(self.fp),
            "tn": int(self.tn),
            "fn": int(self.fn),
            "mel_referred_count": int(self.mel_referred_count),
            "mel_total_count": int(self.mel_total_count),
        }


def validate_class_contract(
    class_names: Sequence[str] = CLASS_NAMES,
    referral_classes: Sequence[str] = REFERRAL_CLASSES,
) -> tuple[int, ...]:
    """Verify canonical 8-class column ordering and exact 4-class referral group membership."""
    names_list = list(class_names)
    if names_list != list(CLASS_NAMES):
        raise ValueError(f"class_names must match canonical H1 order {list(CLASS_NAMES)}, got {names_list}.")

    ref_list = list(referral_classes)
    if len(ref_list) != len(REFERRAL_CLASSES) or set(ref_list) != set(REFERRAL_CLASSES):
        raise ValueError(
            f"referral_classes must contain exact unique classes {list(REFERRAL_CLASSES)}, got {ref_list}."
        )
    return tuple(CLASS_TO_IDX[name] for name in ref_list)


def _validate_y_true(y_true: NDArray[np.integer[Any]] | Sequence[int]) -> NDArray[np.int64]:
    raw_y = np.asarray(y_true)
    if raw_y.ndim != 1 or raw_y.size < 1:
        raise ValueError(f"y_true must be a non-empty 1D integer array, got shape {raw_y.shape}.")
    if np.issubdtype(raw_y.dtype, np.bool_) or not np.issubdtype(raw_y.dtype, np.integer):
        raise ValueError(f"y_true must have integer dtype, got {raw_y.dtype}.")
    y_arr = raw_y.astype(np.int64)
    if (y_arr < 0).any() or (y_arr >= NUM_CLASSES).any():
        raise ValueError(f"y_true values must lie in [0, {NUM_CLASSES - 1}].")
    return y_arr


def _validate_probs_array(
    probs: NDArray[np.floating[Any]],
    *,
    expected_rows: int | None = None,
) -> NDArray[np.float64]:
    p_arr = np.asarray(probs, dtype=np.float64)
    if p_arr.ndim != 2 or p_arr.shape[1] != NUM_CLASSES or p_arr.shape[0] < 1:
        raise ValueError(f"Expected probs shape (N, {NUM_CLASSES}) with N >= 1, got {p_arr.shape}.")
    if expected_rows is not None and p_arr.shape[0] != expected_rows:
        raise ValueError(f"Expected probs row count {expected_rows}, got {p_arr.shape[0]}.")
    if not np.isfinite(p_arr).all():
        raise ValueError("Probabilities contain NaN or Inf values.")
    if (p_arr < -1e-9).any():
        raise ValueError("Probabilities contain negative values.")
    if not np.allclose(p_arr.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("Probability rows must sum to 1.0.")
    return np.clip(p_arr, 0.0, 1.0)


def validate_multiclass_inputs(
    y_true: NDArray[np.integer[Any]] | Sequence[int],
    probs: NDArray[np.floating[Any]],
    *,
    class_names: Sequence[str] = CLASS_NAMES,
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Validate integer targets, calibrated 8-class probability matrix, and canonical class column order."""
    validate_class_contract(class_names=class_names, referral_classes=REFERRAL_CLASSES)
    y_arr = _validate_y_true(y_true)
    p_arr = _validate_probs_array(probs, expected_rows=len(y_arr))
    return y_arr, p_arr


def validate_cluster_ids(
    cluster_ids: Sequence[str] | NDArray[np.str_] | pd.Series,
    expected_length: int,
) -> NDArray[np.str_]:
    """Verify cluster_id alignment and reject missing or placeholder-collapsed group keys."""
    if isinstance(cluster_ids, pd.Series):
        raw_values = cluster_ids.to_numpy(dtype=object)
    elif isinstance(cluster_ids, np.ndarray):
        if cluster_ids.ndim != 1:
            raise ValueError(f"cluster_ids must be 1D, got shape {cluster_ids.shape}.")
        raw_values = cluster_ids.astype(object)
    else:
        raw_values = np.asarray(list(cluster_ids), dtype=object)

    if raw_values.ndim != 1 or len(raw_values) != expected_length:
        raise ValueError(f"cluster_ids length {len(raw_values)} does not match expected length {expected_length}.")

    series = pd.Series(raw_values, dtype=object)
    if series.isna().any():
        raise ValueError("cluster_ids contains missing values; map missing lesion_id to 'singleton_<image>'.")

    stripped = series.astype(str).str.strip()
    if (stripped == "").any():
        raise ValueError("cluster_ids contains empty or whitespace-only identifiers.")

    bad = sorted(stripped[stripped.str.lower().isin(FORBIDDEN_LESION_PLACEHOLDERS)].unique())
    if bad:
        raise ValueError(f"Forbidden placeholder cluster_id detected (avoid .fillna): {bad[:5]}")

    return cast(NDArray[np.str_], stripped.to_numpy(dtype=str))


def compute_referral_probabilities(
    probs: NDArray[np.floating[Any]],
    *,
    class_names: Sequence[str] = CLASS_NAMES,
    referral_classes: Sequence[str] = REFERRAL_CLASSES,
) -> NDArray[np.float64]:
    """Sum calibrated probabilities across the four referral classes (MEL, BCC, SCC, AK)."""
    ref_indices = validate_class_contract(class_names=class_names, referral_classes=referral_classes)
    p_arr = _validate_probs_array(probs)
    scores = p_arr[:, list(ref_indices)].sum(axis=1, dtype=np.float64)
    return cast(NDArray[np.float64], np.clip(scores, 0.0, 1.0))


def build_malignant_targets(
    y_true: NDArray[np.integer[Any]] | Sequence[int],
    *,
    class_names: Sequence[str] = CLASS_NAMES,
    referral_classes: Sequence[str] = REFERRAL_CLASSES,
) -> NDArray[np.int64]:
    """Convert 8-class integer labels to binary referral targets (1 for MEL/BCC/SCC/AK, else 0)."""
    ref_indices = validate_class_contract(class_names=class_names, referral_classes=referral_classes)
    y_arr = _validate_y_true(y_true)
    return np.isin(y_arr, ref_indices).astype(np.int64)


def compute_confusion_matrices(
    y_true: NDArray[np.integer[Any]] | Sequence[int],
    y_pred: NDArray[np.integer[Any]] | Sequence[int],
    *,
    class_names: Sequence[str] = CLASS_NAMES,
) -> ConfusionMatrices:
    """Compute 8x8 absolute count and row-normalized (recall) confusion matrices."""
    validate_class_contract(class_names=class_names, referral_classes=REFERRAL_CLASSES)
    y_arr = _validate_y_true(y_true)
    pred_arr = _validate_y_true(y_pred)
    if len(pred_arr) != len(y_arr):
        raise ValueError(f"y_pred length {len(pred_arr)} does not match y_true length {len(y_arr)}.")

    counts = np.asarray(
        confusion_matrix(y_arr, pred_arr, labels=list(range(NUM_CLASSES))),
        dtype=np.int64,
    )
    row_sums = counts.sum(axis=1, keepdims=True)
    # Keep zero-support rows at 0.0 instead of raising division warnings or emitting NaNs in heatmaps.
    row_normalized = np.divide(
        counts.astype(np.float64),
        row_sums,
        out=np.zeros_like(counts, dtype=np.float64),
        where=row_sums > 0,
    )
    return ConfusionMatrices(
        counts=counts,
        row_normalized=row_normalized,
        class_names=tuple(class_names),
    )


def compute_per_class_metrics(
    y_true: NDArray[np.integer[Any]] | Sequence[int],
    probs: NDArray[np.floating[Any]],
    *,
    cluster_ids: Sequence[str] | NDArray[np.str_] | pd.Series | None = None,
    class_names: Sequence[str] = CLASS_NAMES,
) -> pd.DataFrame:
    """Compute per-class support, recall, precision, F1, specificity, ROC-AUC, and PR-AUC."""
    y_arr, p_arr = validate_multiclass_inputs(y_true, probs, class_names=class_names)
    clusters = validate_cluster_ids(cluster_ids, len(y_arr)) if cluster_ids is not None else None

    y_pred = p_arr.argmax(axis=1).astype(np.int64)
    cm = compute_confusion_matrices(y_arr, y_pred, class_names=class_names).counts
    n_total = len(y_arr)

    rows: list[dict[str, Any]] = []
    for cls_idx, cls_name in enumerate(class_names):
        tp = int(cm[cls_idx, cls_idx])
        fn = int(cm[cls_idx, :].sum() - tp)
        fp = int(cm[:, cls_idx].sum() - tp)
        tn = int(n_total - tp - fn - fp)

        support_images = tp + fn
        if clusters is not None:
            cls_mask = y_arr == cls_idx
            support_lesions: int | Any = int(len(set(clusters[cls_mask].tolist()))) if cls_mask.any() else 0
        else:
            support_lesions = pd.NA

        if support_images == 0:
            recall = float("nan")
            precision = float("nan")
            f1 = float("nan")
            roc_auc = float("nan")
            pr_auc = float("nan")
        else:
            recall = float(tp / support_images)
            precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            f1_den = 2 * tp + fp + fn
            f1 = float((2.0 * tp) / f1_den) if f1_den > 0 else 0.0
            if support_images < n_total:
                y_bin = (y_arr == cls_idx).astype(np.int64)
                roc_auc = float(roc_auc_score(y_bin, p_arr[:, cls_idx]))
                pr_auc = float(average_precision_score(y_bin, p_arr[:, cls_idx]))
            else:
                roc_auc = float("nan")
                pr_auc = float("nan")

        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
        rows.append(
            {
                "class_name": cls_name,
                "support_images": int(support_images),
                "support_lesions": support_lesions,
                "recall": recall,
                "precision": precision,
                "f1": f1,
                "specificity": specificity,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
            }
        )

    df = pd.DataFrame(rows, columns=list(PER_CLASS_COLUMNS))
    df["support_images"] = df["support_images"].astype(np.int64)
    df["support_lesions"] = df["support_lesions"].astype("Int64")
    return df


def compute_multiclass_summary(
    y_true: NDArray[np.integer[Any]] | Sequence[int],
    probs: NDArray[np.floating[Any]],
    *,
    cluster_ids: Sequence[str] | NDArray[np.str_] | pd.Series | None = None,
    class_names: Sequence[str] = CLASS_NAMES,
) -> MulticlassSummary:
    """Compute Balanced Accuracy, Macro-F1, Accuracy, and image/lesion counts."""
    y_arr, p_arr = validate_multiclass_inputs(y_true, probs, class_names=class_names)
    clusters = validate_cluster_ids(cluster_ids, len(y_arr)) if cluster_ids is not None else None
    per_class = compute_per_class_metrics(y_arr, p_arr, cluster_ids=clusters, class_names=class_names)

    recalls = per_class["recall"].to_numpy(dtype=np.float64)
    f1s = per_class["f1"].to_numpy(dtype=np.float64)
    present_mask = per_class["support_images"].to_numpy(dtype=np.int64) > 0
    n_present = int(present_mask.sum())

    bal_acc = float(np.nanmean(recalls)) if np.isfinite(recalls).any() else float("nan")
    macro_f1 = float(np.nanmean(f1s)) if np.isfinite(f1s).any() else float("nan")
    y_pred = p_arr.argmax(axis=1).astype(np.int64)
    accuracy = float(np.mean(y_pred == y_arr))
    n_lesions = int(len(set(clusters.tolist()))) if clusters is not None else None

    return MulticlassSummary(
        balanced_accuracy=bal_acc,
        macro_f1=macro_f1,
        accuracy=accuracy,
        n_images=len(y_arr),
        n_lesions=n_lesions,
        n_present_classes=n_present,
    )


def compute_referral_metrics_from_scores(
    y_true: NDArray[np.integer[Any]] | Sequence[int],
    p_refer: NDArray[np.floating[Any]],
    threshold: float,
    *,
    class_names: Sequence[str] = CLASS_NAMES,
    referral_classes: Sequence[str] = REFERRAL_CLASSES,
) -> ReferralMetrics:
    """Compute binary referral metrics directly from precomputed p_refer = sum(referral_classes)."""
    tau = float(threshold)
    if not np.isfinite(tau) or tau < 0.0 or tau > 1.0:
        raise ValueError(f"threshold must be finite and lie in [0, 1], got {threshold}.")

    y_arr = _validate_y_true(y_true)
    scores = np.asarray(p_refer, dtype=np.float64)
    if scores.ndim != 1 or len(scores) != len(y_arr):
        raise ValueError(f"Expected 1D p_refer with length {len(y_arr)}, got shape {scores.shape}.")
    if not np.isfinite(scores).all():
        raise ValueError("p_refer contains NaN or Inf values.")
    if (scores < -1e-6).any() or (scores > 1.0 + 1e-6).any():
        raise ValueError("p_refer scores must lie in [0, 1].")
    scores = np.clip(scores, 0.0, 1.0)

    y_mal = build_malignant_targets(y_arr, class_names=class_names, referral_classes=referral_classes)
    y_pred_refer = scores >= tau

    tp = int(np.sum(y_pred_refer & (y_mal == 1)))
    fp = int(np.sum(y_pred_refer & (y_mal == 0)))
    tn = int(np.sum((~y_pred_refer) & (y_mal == 0)))
    fn = int(np.sum((~y_pred_refer) & (y_mal == 1)))

    mel_mask = y_arr == CLASS_TO_IDX["MEL"]
    mel_total = int(np.sum(mel_mask))
    mel_referred = int(np.sum(y_pred_refer & mel_mask))

    referred_count = tp + fp
    total_count = len(y_arr)

    malignant_sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    mel_sensitivity = float(mel_referred / mel_total) if mel_total > 0 else float("nan")
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    referral_rate = float(referred_count / total_count)
    ppv = float(tp / referred_count) if referred_count > 0 else float("nan")
    npv = float(tn / (tn + fn)) if (tn + fn) > 0 else float("nan")

    return ReferralMetrics(
        threshold=tau,
        malignant_sensitivity=malignant_sensitivity,
        mel_sensitivity=mel_sensitivity,
        specificity=specificity,
        referral_rate=referral_rate,
        referral_rate_pct=referral_rate * 100.0,
        referred_count=referred_count,
        total_count=total_count,
        referral_fraction=f"{referred_count:,} / {total_count:,}",
        ppv=ppv,
        npv=npv,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        mel_referred_count=mel_referred,
        mel_total_count=mel_total,
    )


def compute_referral_metrics(
    y_true: NDArray[np.integer[Any]] | Sequence[int],
    probs: NDArray[np.floating[Any]],
    threshold: float,
    *,
    class_names: Sequence[str] = CLASS_NAMES,
    referral_classes: Sequence[str] = REFERRAL_CLASSES,
) -> ReferralMetrics:
    """Compute binary referral metrics from calibrated 8-class probabilities and threshold tau."""
    y_arr, p_arr = validate_multiclass_inputs(y_true, probs, class_names=class_names)
    p_refer = compute_referral_probabilities(p_arr, class_names=class_names, referral_classes=referral_classes)
    return compute_referral_metrics_from_scores(
        y_arr,
        p_refer,
        threshold,
        class_names=class_names,
        referral_classes=referral_classes,
    )


def plot_confusion_matrices(
    cm: ConfusionMatrices,
    output_path: Path = DEFAULT_CONFUSION_MATRIX_FIG_PATH,
    *,
    title: str | None = None,
    dpi: int = 300,
) -> Path:
    """Plot side-by-side 8x8 absolute count and row-normalized recall confusion matrices."""
    target = Path(output_path)
    ensure_dir(target.parent)
    export_dpi = max(int(dpi), 300)

    ref_set = set(REFERRAL_CLASSES)
    tick_labels = [f"{name}*" if name in ref_set else name for name in cm.class_names]
    counts = cm.counts
    pct_matrix = cm.row_normalized * 100.0
    n_classes = len(cm.class_names)

    fig, axes = plt.subplots(1, 2, figsize=(14.6, 6.2), dpi=export_dpi, layout="constrained")
    try:
        max_count = max(int(counts.max()), 1)
        im_counts = axes[0].imshow(counts, cmap="Blues", vmin=0, vmax=max_count, interpolation="nearest")
        cbar_counts = fig.colorbar(im_counts, ax=axes[0], fraction=0.046, pad=0.04)
        cbar_counts.set_label("Image count", fontsize=9.0)

        for row in range(n_classes):
            for col in range(n_classes):
                val = int(counts[row, col])
                text_color = "#FFFFFF" if val >= 0.55 * max_count else "#0F172A"
                axes[0].text(
                    col,
                    row,
                    f"{val:,}",
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    fontweight="bold" if row == col else "normal",
                    color=text_color,
                )

        axes[0].set_title("A. Absolute image counts", fontsize=10.8, fontweight="bold")
        axes[0].set_xlabel("Predicted class", fontsize=9.8)
        axes[0].set_ylabel("True class", fontsize=9.8)

        im_norm = axes[1].imshow(pct_matrix, cmap="Blues", vmin=0.0, vmax=100.0, interpolation="nearest")
        cbar_norm = fig.colorbar(im_norm, ax=axes[1], fraction=0.046, pad=0.04)
        cbar_norm.set_label("Row recall (%)", fontsize=9.0)

        for row in range(n_classes):
            for col in range(n_classes):
                val_pct = float(pct_matrix[row, col])
                text_color = "#FFFFFF" if val_pct >= 55.0 else "#0F172A"
                axes[1].text(
                    col,
                    row,
                    f"{val_pct:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8.0,
                    fontweight="bold" if row == col else "normal",
                    color=text_color,
                )

        axes[1].set_title("B. Row-normalized recall (%)", fontsize=10.8, fontweight="bold")
        axes[1].set_xlabel("Predicted class", fontsize=9.8)
        axes[1].set_ylabel("True class", fontsize=9.8)

        ticks = np.arange(n_classes)
        for ax in axes:
            ax.set_xticks(ticks, labels=tick_labels, rotation=35, ha="right", fontsize=9.0)
            ax.set_yticks(ticks, labels=tick_labels, fontsize=9.0)

        n_total = int(counts.sum())
        suptitle = title or f"8-class confusion matrices (N = {n_total:,} images; * referral classes)"
        fig.suptitle(suptitle, fontsize=11.8, fontweight="bold")
        fig.savefig(target, dpi=export_dpi, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)

    return target

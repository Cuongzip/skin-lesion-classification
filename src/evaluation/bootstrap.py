"""Lesion-clustered bootstrap confidence intervals preserving within-lesion correlation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.config import CLASS_NAMES, CLASS_TO_IDX, DEFAULT_SEED, NUM_CLASSES, REFERRAL_CLASSES
from src.data.leakage_check import assign_cluster_ids
from src.evaluation.metrics import (
    build_malignant_targets,
    compute_multiclass_summary,
    compute_per_class_metrics,
    compute_referral_metrics,
    compute_referral_probabilities,
    validate_class_contract,
    validate_cluster_ids,
    validate_multiclass_inputs,
)

DEFAULT_N_BOOTSTRAP: Final[int] = 2_000
DEFAULT_CONFIDENCE_LEVEL: Final[float] = 0.95
BOOTSTRAP_CHUNK_SIZE: Final[int] = 500


@dataclass(frozen=True)
class MetricCI:
    """Point estimate and percentile bootstrap confidence interval for one metric."""

    metric: str
    point_estimate: float
    ci_low: float
    ci_high: float
    ci_width: float
    bootstrap_std: float
    n_valid_replicates: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize confidence interval fields into plain JSON-ready types."""
        return {
            "metric": self.metric,
            "point_estimate": float(self.point_estimate),
            "ci_low": float(self.ci_low),
            "ci_high": float(self.ci_high),
            "ci_width": float(self.ci_width),
            "bootstrap_std": float(self.bootstrap_std),
            "n_valid_replicates": int(self.n_valid_replicates),
        }


@dataclass(frozen=True)
class BootstrapCIResult:
    """Complete lesion-clustered bootstrap summary across multiclass and referral metrics."""

    n_bootstrap: int
    confidence_level: float
    seed: int
    n_images: int
    n_clusters: int
    threshold: float
    metrics: dict[str, MetricCI]

    def to_dataframe(self) -> pd.DataFrame:
        """Return ordered table of point estimates, CI bounds, widths, and valid replicate counts."""
        rows = [item.to_dict() for item in self.metrics.values()]
        return pd.DataFrame(rows)

    def to_dict(self) -> dict[str, Any]:
        """Serialize bootstrap metadata and metric intervals into a nested dictionary."""
        return {
            "n_bootstrap": int(self.n_bootstrap),
            "confidence_level": float(self.confidence_level),
            "seed": int(self.seed),
            "n_images": int(self.n_images),
            "n_clusters": int(self.n_clusters),
            "threshold": float(self.threshold),
            "metrics": {name: item.to_dict() for name, item in self.metrics.items()},
        }


def build_cluster_ids_from_df(df: pd.DataFrame) -> NDArray[np.str_]:
    """Derive singleton-safe cluster_id array ('singleton_<image>' when lesion_id is missing)."""
    return cast(NDArray[np.str_], assign_cluster_ids(df).to_numpy(dtype=str))


def _safe_ratio(numerator: NDArray[np.float64], denominator: NDArray[np.float64]) -> NDArray[np.float64]:
    safe_den = np.where(denominator > 0.0, denominator, 1.0)
    return np.where(denominator > 0.0, numerator / safe_den, np.nan)


def _summarize_metric_ci(
    name: str,
    point_estimate: float,
    replicates: NDArray[np.float64],
    q_low: float,
    q_high: float,
) -> MetricCI:
    valid = replicates[np.isfinite(replicates)]
    if valid.size == 0:
        return MetricCI(
            metric=name,
            point_estimate=float(point_estimate),
            ci_low=float("nan"),
            ci_high=float("nan"),
            ci_width=float("nan"),
            bootstrap_std=float("nan"),
            n_valid_replicates=0,
        )

    lo, hi = np.percentile(valid, [q_low, q_high])
    std = float(np.std(valid, ddof=1)) if valid.size > 1 else 0.0
    return MetricCI(
        metric=name,
        point_estimate=float(point_estimate),
        ci_low=float(lo),
        ci_high=float(hi),
        ci_width=float(hi - lo),
        bootstrap_std=std,
        n_valid_replicates=int(valid.size),
    )


def cluster_bootstrap_metrics(
    y_true: NDArray[np.integer[Any]] | Sequence[int],
    probs: NDArray[np.floating[Any]],
    cluster_ids: Sequence[str] | NDArray[np.str_] | pd.Series,
    *,
    threshold: float,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    seed: int = DEFAULT_SEED,
    class_names: Sequence[str] = CLASS_NAMES,
    referral_classes: Sequence[str] = REFERRAL_CLASSES,
) -> BootstrapCIResult:
    """Compute percentile Cluster Bootstrap 95% CIs by resampling unique lesion clusters."""
    y_arr, p_arr = validate_multiclass_inputs(y_true, probs, class_names=class_names)
    clusters = validate_cluster_ids(cluster_ids, len(y_arr))
    validate_class_contract(class_names=class_names, referral_classes=referral_classes)

    tau = float(threshold)
    if not np.isfinite(tau) or tau < 0.0 or tau > 1.0:
        raise ValueError(f"threshold must be finite and lie in [0, 1], got {threshold}.")
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be >= 1, got {n_bootstrap}.")
    if not np.isfinite(confidence_level) or confidence_level <= 0.0 or confidence_level >= 1.0:
        raise ValueError(f"confidence_level must lie strictly in (0, 1), got {confidence_level}.")

    summary = compute_multiclass_summary(y_arr, p_arr, cluster_ids=clusters, class_names=class_names)
    per_class_df = compute_per_class_metrics(y_arr, p_arr, cluster_ids=clusters, class_names=class_names)
    ref_metrics = compute_referral_metrics(
        y_arr,
        p_arr,
        tau,
        class_names=class_names,
        referral_classes=referral_classes,
    )

    # Pre-aggregate per-cluster confusion counts and binary referral counts so B=2000 runs in milliseconds.
    unique_clusters, inv_idx = np.unique(clusters, return_inverse=True)
    n_clusters = int(len(unique_clusters))
    y_pred = p_arr.argmax(axis=1).astype(np.int64)

    cluster_cm = np.zeros((n_clusters, NUM_CLASSES * NUM_CLASSES), dtype=np.int64)
    np.add.at(cluster_cm, (inv_idx, y_arr * NUM_CLASSES + y_pred), 1)
    cluster_cm_f64 = np.ascontiguousarray(cluster_cm, dtype=np.float64)

    p_refer = compute_referral_probabilities(p_arr, class_names=class_names, referral_classes=referral_classes)
    y_mal = build_malignant_targets(y_arr, class_names=class_names, referral_classes=referral_classes)
    y_pred_refer = p_refer >= tau
    mel_mask = y_arr == CLASS_TO_IDX["MEL"]

    row_ref = np.column_stack(
        [
            (y_pred_refer & (y_mal == 1)).astype(np.int64),
            (y_pred_refer & (y_mal == 0)).astype(np.int64),
            ((~y_pred_refer) & (y_mal == 0)).astype(np.int64),
            ((~y_pred_refer) & (y_mal == 1)).astype(np.int64),
            (y_pred_refer & mel_mask).astype(np.int64),
            mel_mask.astype(np.int64),
            np.ones(len(y_arr), dtype=np.int64),
        ]
    )
    cluster_ref = np.zeros((n_clusters, 7), dtype=np.int64)
    np.add.at(cluster_ref, inv_idx, row_ref)
    cluster_ref_f64 = np.ascontiguousarray(cluster_ref, dtype=np.float64)

    bal_acc_boot = np.empty(n_bootstrap, dtype=np.float64)
    macro_f1_boot = np.empty(n_bootstrap, dtype=np.float64)
    class_recall_boot = np.empty((n_bootstrap, NUM_CLASSES), dtype=np.float64)
    mal_sens_boot = np.empty(n_bootstrap, dtype=np.float64)
    mel_sens_boot = np.empty(n_bootstrap, dtype=np.float64)
    spec_boot = np.empty(n_bootstrap, dtype=np.float64)
    ref_rate_boot = np.empty(n_bootstrap, dtype=np.float64)
    ppv_boot = np.empty(n_bootstrap, dtype=np.float64)
    npv_boot = np.empty(n_bootstrap, dtype=np.float64)

    rng = np.random.default_rng(seed)
    start = 0
    while start < n_bootstrap:
        chunk_len = min(BOOTSTRAP_CHUNK_SIZE, n_bootstrap - start)
        end = start + chunk_len

        weights = np.empty((chunk_len, n_clusters), dtype=np.float64)
        for row_idx in range(chunk_len):
            drawn_clusters = rng.integers(0, n_clusters, size=n_clusters)
            weights[row_idx] = np.bincount(drawn_clusters, minlength=n_clusters)

        cm_chunk = (weights @ cluster_cm_f64).reshape(chunk_len, NUM_CLASSES, NUM_CLASSES)
        ref_chunk = weights @ cluster_ref_f64

        tp_c = np.diagonal(cm_chunk, axis1=1, axis2=2)
        sup_c = cm_chunk.sum(axis=2)
        pred_c = cm_chunk.sum(axis=1)

        rec_c = _safe_ratio(tp_c, sup_c)
        f1_den = sup_c + pred_c
        f1_if_pred = np.where(f1_den > 0.0, (2.0 * tp_c) / np.where(f1_den > 0.0, f1_den, 1.0), 0.0)
        f1_c = np.where(sup_c > 0.0, f1_if_pred, np.nan)

        class_recall_boot[start:end] = rec_c
        bal_acc_boot[start:end] = np.nanmean(rec_c, axis=1)
        macro_f1_boot[start:end] = np.nanmean(f1_c, axis=1)

        tp = ref_chunk[:, 0]
        fp = ref_chunk[:, 1]
        tn = ref_chunk[:, 2]
        fn = ref_chunk[:, 3]
        mel_ref = ref_chunk[:, 4]
        mel_tot = ref_chunk[:, 5]
        n_img = ref_chunk[:, 6]

        mal_sens_boot[start:end] = _safe_ratio(tp, tp + fn)
        mel_sens_boot[start:end] = _safe_ratio(mel_ref, mel_tot)
        spec_boot[start:end] = _safe_ratio(tn, tn + fp)
        ref_rate_boot[start:end] = _safe_ratio(tp + fp, n_img)
        ppv_boot[start:end] = _safe_ratio(tp, tp + fp)
        npv_boot[start:end] = _safe_ratio(tn, tn + fn)

        start = end

    alpha = (1.0 - confidence_level) / 2.0
    q_low = alpha * 100.0
    q_high = (1.0 - alpha) * 100.0

    ordered_metrics: list[tuple[str, float, NDArray[np.float64]]] = [
        ("balanced_accuracy", summary.balanced_accuracy, bal_acc_boot),
        ("macro_f1", summary.macro_f1, macro_f1_boot),
    ]
    recalls_point = per_class_df["recall"].to_numpy(dtype=np.float64)
    for cls_idx, cls_name in enumerate(class_names):
        ordered_metrics.append((f"recall_{cls_name}", float(recalls_point[cls_idx]), class_recall_boot[:, cls_idx]))

    ordered_metrics.extend(
        [
            ("malignant_sensitivity", ref_metrics.malignant_sensitivity, mal_sens_boot),
            ("mel_sensitivity", ref_metrics.mel_sensitivity, mel_sens_boot),
            ("specificity", ref_metrics.specificity, spec_boot),
            ("referral_rate", ref_metrics.referral_rate, ref_rate_boot),
            ("ppv", ref_metrics.ppv, ppv_boot),
            ("npv", ref_metrics.npv, npv_boot),
        ]
    )

    ci_map = {name: _summarize_metric_ci(name, point, reps, q_low, q_high) for name, point, reps in ordered_metrics}
    return BootstrapCIResult(
        n_bootstrap=int(n_bootstrap),
        confidence_level=float(confidence_level),
        seed=int(seed),
        n_images=len(y_arr),
        n_clusters=n_clusters,
        threshold=tau,
        metrics=ci_map,
    )

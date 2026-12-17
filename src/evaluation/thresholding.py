"""Validation-only referral threshold selection (tau*), tradeoff curves, and policy evaluation."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.config import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_SEED,
    EXPECTED_SPLIT_COUNTS,
    FIGURES_DIR,
    MODELS_DIR,
    REFERRAL_CLASSES,
    TABLES_DIR,
    TARGET_REFERRAL_SENSITIVITY,
)
from src.data.leakage_check import load_verified_labels
from src.evaluation.bootstrap import (
    DEFAULT_N_BOOTSTRAP,
    BootstrapCIResult,
    build_cluster_ids_from_df,
    cluster_bootstrap_metrics,
)
from src.evaluation.calibration import (
    DEFAULT_CALIBRATION_TEMP_PATH,
    DEFAULT_VAL_LOGITS_PATH,
    apply_temperature_scaling,
    load_calibration_temp_json,
    load_h4_logits_npz,
)
from src.evaluation.metrics import (
    MulticlassSummary,
    ReferralMetrics,
    build_malignant_targets,
    compute_multiclass_summary,
    compute_referral_metrics,
    compute_referral_metrics_from_scores,
    compute_referral_probabilities,
    validate_class_contract,
    validate_multiclass_inputs,
)
from src.utils import ensure_dir, format_display_path, get_logger, seed_everything

logger = get_logger("src.evaluation.thresholding")

DEFAULT_REFERRAL_CONFIG_PATH: Final[Path] = MODELS_DIR / "referral_config.json"
DEFAULT_TRADEOFF_FIG_PATH: Final[Path] = FIGURES_DIR / "referral_tradeoff_val.png"
DEFAULT_TRADEOFF_CSV_PATH: Final[Path] = TABLES_DIR / "referral_tradeoff_val.csv"
DEFAULT_SENSITIVITY_MARKERS: Final[tuple[float, ...]] = (0.85, 0.90, 0.95)


@dataclass(frozen=True)
class ThresholdSelectionResult:
    """Locked referral threshold tau* fitted strictly on split == 'val'."""

    tau_star: float
    min_sensitivity: float
    split: str
    class_names: tuple[str, ...]
    referral_classes: tuple[str, ...]
    val_metrics: ReferralMetrics
    n_val_samples: int
    n_val_malignant: int
    n_val_benign: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize validation threshold selection metadata to a plain dictionary."""
        return {
            "tau_star": float(self.tau_star),
            "min_sensitivity": float(self.min_sensitivity),
            "split": self.split,
            "class_names": list(self.class_names),
            "referral_classes": list(self.referral_classes),
            "n_val_samples": int(self.n_val_samples),
            "n_val_malignant": int(self.n_val_malignant),
            "n_val_benign": int(self.n_val_benign),
            "val_metrics": self.val_metrics.to_dict(),
        }


@dataclass(frozen=True)
class ReferralPolicyEvaluation:
    """Fast policy re-evaluation output across cached validation and optional test logits."""

    min_sensitivity: float
    temperature: float
    model_id: str
    val_selection: ThresholdSelectionResult
    tradeoff_curve: pd.DataFrame
    operating_points: dict[float, ThresholdSelectionResult]
    test_referral_metrics: ReferralMetrics | None
    test_multiclass_summary: MulticlassSummary | None
    test_bootstrap_ci: BootstrapCIResult | None
    runtime_sec: float
    config_path: Path | None
    curve_figure_path: Path | None


def _sanitize_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        scalar = float(value)
        return scalar if math.isfinite(scalar) else None
    return value


def _save_json_atomically(payload: Mapping[str, Any], output_path: Path) -> Path:
    target = Path(output_path)
    ensure_dir(target.parent)
    clean_payload = _sanitize_json_value(payload)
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
            json.dump(clean_payload, handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return target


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


def select_referral_threshold(
    y_val_true: NDArray[np.integer[Any]] | Sequence[int],
    p_val_calibrated: NDArray[np.floating[Any]],
    min_sensitivity: float = TARGET_REFERRAL_SENSITIVITY,
    *,
    split: str = "val",
    class_names: Sequence[str] = CLASS_NAMES,
    referral_classes: Sequence[str] = REFERRAL_CLASSES,
) -> ThresholdSelectionResult:
    """Select the largest tau* in (0, 1) on split == 'val' meeting Sensitivity >= min_sensitivity."""
    if split != "val":
        raise ValueError(
            f"Referral threshold tau* must be selected strictly on split == 'val' (test split is locked); got {split!r}."
        )
    target = float(min_sensitivity)
    if not np.isfinite(target) or target <= 0.0 or target > 1.0:
        raise ValueError(f"min_sensitivity must lie in (0, 1], got {min_sensitivity}.")

    y_arr, probs_arr = validate_multiclass_inputs(y_val_true, p_val_calibrated, class_names=class_names)
    p_refer = compute_referral_probabilities(
        probs_arr,
        class_names=class_names,
        referral_classes=referral_classes,
    )
    y_mal = build_malignant_targets(y_arr, class_names=class_names, referral_classes=referral_classes)

    mal_scores = np.sort(p_refer[y_mal == 1])
    p_count = int(mal_scores.size)
    if p_count == 0:
        raise ValueError("Cannot select referral threshold without malignant validation samples.")

    # Find minimal integer count k_required such that k_required / P >= min_sensitivity without float drift.
    k_required = min(p_count, max(1, math.ceil(target * p_count)))
    while k_required > 1 and ((k_required - 1) / p_count) >= target:
        k_required -= 1
    while k_required < p_count and (k_required / p_count) < target:
        k_required += 1

    raw_tau = float(mal_scores[p_count - k_required])
    if raw_tau <= 0.0:
        raise ValueError(
            f"Target min_sensitivity={target:.4f} cannot be achieved for any threshold in (0, 1) on validation scores."
        )

    if raw_tau >= 1.0:
        # Keep tau* strictly inside (0, 1) while preserving separation from all scores below 1.0.
        below_one = p_refer[p_refer < 1.0]
        candidate = max(1.0 - 1e-6, 0.5 * (float(below_one.max()) + 1.0)) if below_one.size > 0 else (1.0 - 1e-6)
        tau_star = float(candidate) if candidate < 1.0 else float(np.nextafter(1.0, 0.0))
    else:
        tau_star = raw_tau

    val_metrics = compute_referral_metrics_from_scores(
        y_arr,
        p_refer,
        tau_star,
        class_names=class_names,
        referral_classes=referral_classes,
    )
    if val_metrics.malignant_sensitivity < target:
        raise RuntimeError(
            f"Selected threshold tau*={tau_star:.6f} yielded val sensitivity "
            f"{val_metrics.malignant_sensitivity:.6f} < target {target:.6f}."
        )

    return ThresholdSelectionResult(
        tau_star=tau_star,
        min_sensitivity=target,
        split="val",
        class_names=tuple(class_names),
        referral_classes=tuple(referral_classes),
        val_metrics=val_metrics,
        n_val_samples=len(y_arr),
        n_val_malignant=p_count,
        n_val_benign=len(y_arr) - p_count,
    )


def save_referral_config(
    result: ThresholdSelectionResult,
    output_path: Path = DEFAULT_REFERRAL_CONFIG_PATH,
    *,
    temperature: float,
    model_id: str = "",
    calibration_temp_path: Path | None = None,
    val_logits_path: Path | None = None,
) -> Path:
    """Atomically persist locked validation referral threshold tau* and validation stats to JSON."""
    if result.split != "val":
        raise ValueError(f"Only split == 'val' thresholds can be locked; got {result.split!r}.")
    if not np.isfinite(result.tau_star) or result.tau_star <= 0.0 or result.tau_star >= 1.0:
        raise ValueError(f"tau_star must lie strictly in (0, 1), got {result.tau_star}.")
    temp = float(temperature)
    if not np.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be strictly positive and finite, got {temperature}.")
    if result.val_metrics.malignant_sensitivity < result.min_sensitivity:
        raise ValueError("Cannot save referral_config.json when validation sensitivity is below min_sensitivity.")

    payload: dict[str, Any] = {
        # Store tau_star at full float64 precision so reload never falls below min_sensitivity.
        "tau_star": float(result.tau_star),
        "min_sensitivity": float(result.min_sensitivity),
        "split": "val",
        "temperature": temp,
        "model_id": str(model_id),
        "class_names": list(result.class_names),
        "referral_classes": list(result.referral_classes),
        "n_val_samples": int(result.n_val_samples),
        "n_val_malignant": int(result.n_val_malignant),
        "n_val_benign": int(result.n_val_benign),
        "val_stats": result.val_metrics.to_dict(),
        "source_val_logits": format_display_path(val_logits_path),
        "source_calibration_temp": format_display_path(calibration_temp_path),
    }
    return _save_json_atomically(payload, output_path)


def load_referral_config(path: Path = DEFAULT_REFERRAL_CONFIG_PATH) -> dict[str, Any]:
    """Load and strictly validate a locked models/referral_config.json configuration."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(
            f"Missing locked referral_config.json at {source}. "
            "Run H4 Step 1 ('python -m src.evaluation.thresholding') on val before evaluating test."
        )

    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {source}, got {type(payload).__name__}.")

    if payload.get("split") != "val":
        raise ValueError(f"referral_config.json must be locked on split == 'val', got {payload.get('split')!r}.")

    required_keys = {"tau_star", "min_sensitivity", "temperature", "class_names", "referral_classes"}
    missing = sorted(required_keys - set(payload.keys()))
    if missing:
        raise ValueError(f"referral_config.json at {source} is missing required keys: {missing}.")

    tau_star = float(payload["tau_star"])
    if not np.isfinite(tau_star) or tau_star <= 0.0 or tau_star >= 1.0:
        raise ValueError(f"tau_star must lie strictly in (0, 1), got {tau_star}.")

    min_sens = float(payload["min_sensitivity"])
    if not np.isfinite(min_sens) or min_sens <= 0.0 or min_sens > 1.0:
        raise ValueError(f"min_sensitivity must lie in (0, 1], got {min_sens}.")

    temp = float(payload["temperature"])
    if not np.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be strictly positive and finite, got {temp}.")

    class_names = payload["class_names"]
    referral_classes = payload["referral_classes"]
    if not isinstance(class_names, list) or not isinstance(referral_classes, list):
        raise ValueError("class_names and referral_classes must be JSON lists.")
    validate_class_contract(class_names=class_names, referral_classes=referral_classes)

    return cast(dict[str, Any], payload)


def compute_referral_tradeoff_curve(
    y_val_true: NDArray[np.integer[Any]] | Sequence[int],
    p_val_calibrated: NDArray[np.floating[Any]],
    *,
    thresholds: NDArray[np.floating[Any]] | Sequence[float] | None = None,
    class_names: Sequence[str] = CLASS_NAMES,
    referral_classes: Sequence[str] = REFERRAL_CLASSES,
) -> pd.DataFrame:
    """Compute Sensitivity, MEL Sensitivity, Specificity, and Referral Rate across tau in (0, 1)."""
    y_arr, probs_arr = validate_multiclass_inputs(y_val_true, p_val_calibrated, class_names=class_names)
    p_refer = compute_referral_probabilities(
        probs_arr,
        class_names=class_names,
        referral_classes=referral_classes,
    )
    y_mal = build_malignant_targets(y_arr, class_names=class_names, referral_classes=referral_classes)

    if thresholds is None:
        interior_scores = p_refer[(p_refer > 0.0) & (p_refer < 1.0)]
        tau_grid = np.unique(np.concatenate([np.linspace(0.001, 0.999, 250), interior_scores]))
    else:
        tau_grid = np.asarray(thresholds, dtype=np.float64)
        if tau_grid.ndim != 1 or tau_grid.size < 1:
            raise ValueError("thresholds must be a non-empty 1D sequence.")
        if not np.isfinite(tau_grid).all() or (tau_grid <= 0.0).any() or (tau_grid >= 1.0).any():
            raise ValueError("thresholds must be finite values strictly inside (0, 1).")
        tau_grid = np.sort(np.unique(tau_grid))

    mal_sorted = np.sort(p_refer[y_mal == 1])
    ben_sorted = np.sort(p_refer[y_mal == 0])
    mel_sorted = np.sort(p_refer[y_arr == CLASS_TO_IDX["MEL"]])

    n_mal = int(mal_sorted.size)
    n_ben = int(ben_sorted.size)
    n_mel = int(mel_sorted.size)
    n_total = len(y_arr)

    tp = n_mal - np.searchsorted(mal_sorted, tau_grid, side="left")
    fp = n_ben - np.searchsorted(ben_sorted, tau_grid, side="left")
    fn = n_mal - tp
    tn = n_ben - fp
    mel_tp = n_mel - np.searchsorted(mel_sorted, tau_grid, side="left")

    referred = tp + fp
    mal_sens = np.divide(tp, float(n_mal), out=np.full(len(tau_grid), np.nan), where=n_mal > 0)
    mel_sens = np.divide(mel_tp, float(n_mel), out=np.full(len(tau_grid), np.nan), where=n_mel > 0)
    spec = np.divide(tn, float(n_ben), out=np.full(len(tau_grid), np.nan), where=n_ben > 0)
    ref_rate = referred.astype(np.float64) / float(n_total)
    ppv = np.divide(
        tp.astype(np.float64), referred.astype(np.float64), out=np.full(len(tau_grid), np.nan), where=referred > 0
    )
    not_referred = tn + fn
    npv = np.divide(
        tn.astype(np.float64),
        not_referred.astype(np.float64),
        out=np.full(len(tau_grid), np.nan),
        where=not_referred > 0,
    )

    return pd.DataFrame(
        {
            "threshold": tau_grid,
            "malignant_sensitivity": mal_sens,
            "mel_sensitivity": mel_sens,
            "specificity": spec,
            "referral_rate": ref_rate,
            "referral_rate_pct": ref_rate * 100.0,
            "referred_count": referred.astype(np.int64),
            "total_count": np.full(len(tau_grid), n_total, dtype=np.int64),
            "ppv": ppv,
            "npv": npv,
            "tp": tp.astype(np.int64),
            "fp": fp.astype(np.int64),
            "tn": tn.astype(np.int64),
            "fn": fn.astype(np.int64),
        }
    )


def compute_operating_points(
    y_val_true: NDArray[np.integer[Any]] | Sequence[int],
    p_val_calibrated: NDArray[np.floating[Any]],
    targets: Sequence[float] = DEFAULT_SENSITIVITY_MARKERS,
    *,
    split: str = "val",
    class_names: Sequence[str] = CLASS_NAMES,
    referral_classes: Sequence[str] = REFERRAL_CLASSES,
) -> dict[float, ThresholdSelectionResult]:
    """Compute validation operating points for target sensitivity levels (e.g. 0.85, 0.90, 0.95)."""
    unique_targets = sorted({float(t) for t in targets})
    return {
        target: select_referral_threshold(
            y_val_true,
            p_val_calibrated,
            min_sensitivity=target,
            split=split,
            class_names=class_names,
            referral_classes=referral_classes,
        )
        for target in unique_targets
    }


def plot_referral_tradeoff_curve(
    curve_df: pd.DataFrame,
    operating_points: Mapping[float, ThresholdSelectionResult],
    output_path: Path = DEFAULT_TRADEOFF_FIG_PATH,
    *,
    selected_min_sensitivity: float = TARGET_REFERRAL_SENSITIVITY,
    title: str | None = None,
    dpi: int = 300,
) -> Path:
    """Plot Sensitivity and MEL Recall vs Referral Rate plus threshold sweep on validation data."""
    if curve_df.empty:
        raise ValueError("curve_df cannot be empty when plotting referral tradeoff curve.")

    target_path = Path(output_path)
    ensure_dir(target_path.parent)
    export_dpi = max(int(dpi), 300)

    sorted_curve = curve_df.sort_values("threshold", ascending=True).reset_index(drop=True)
    ref_pct = sorted_curve["referral_rate_pct"].to_numpy(dtype=np.float64)
    mal_sens_pct = sorted_curve["malignant_sensitivity"].to_numpy(dtype=np.float64) * 100.0
    mel_sens_pct = sorted_curve["mel_sensitivity"].to_numpy(dtype=np.float64) * 100.0
    spec_pct = sorted_curve["specificity"].to_numpy(dtype=np.float64) * 100.0
    thresholds = sorted_curve["threshold"].to_numpy(dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5), dpi=export_dpi, layout="constrained")
    try:
        ax1.plot(
            ref_pct,
            mal_sens_pct,
            color="#0F2A47",
            linewidth=2.2,
            label="Malignant group sensitivity (MEL/BCC/SCC/AK)",
        )
        if np.isfinite(mel_sens_pct).any():
            ax1.plot(
                ref_pct,
                mel_sens_pct,
                color="#D97706",
                linestyle="--",
                linewidth=2.0,
                label="Melanoma (MEL) recall",
            )
        ax1.axhline(
            selected_min_sensitivity * 100.0,
            color="#B91C1C",
            linestyle=":",
            linewidth=1.4,
            label=f"Target sensitivity ({selected_min_sensitivity * 100.0:.0f}%)",
        )

        marker_styles = ["o", "*", "s", "D"]
        annotation_layouts: list[tuple[tuple[float, float], str, str]] = [
            ((-18.0, 0.0), "right", "center"),
            ((-18.0, 12.0), "right", "bottom"),
            ((16.0, -24.0), "left", "top"),
            ((16.0, 10.0), "left", "bottom"),
        ]
        for idx, (target_sens, sel) in enumerate(sorted(operating_points.items())):
            is_selected = math.isclose(target_sens, selected_min_sensitivity, rel_tol=0.0, abs_tol=1e-6)
            m_style = "*" if is_selected else marker_styles[idx % len(marker_styles)]
            m_color = "#B91C1C" if is_selected else "#0D7A73"
            m_size = 150 if is_selected else 70
            x_pt = sel.val_metrics.referral_rate_pct
            y_pt = sel.val_metrics.malignant_sensitivity * 100.0
            ax1.scatter(
                [x_pt],
                [y_pt],
                marker=m_style,
                s=m_size,
                color=m_color,
                edgecolor="#0F172A",
                linewidth=0.8,
                zorder=5,
                label=(
                    f"Target {target_sens:.2f}: tau*={sel.tau_star:.3f} "
                    f"(Ref={x_pt:.1f}%, Spec={sel.val_metrics.specificity * 100.0:.1f}%)"
                ),
            )
            xy_offset, ha_align, va_align = annotation_layouts[idx % len(annotation_layouts)]
            ax1.annotate(
                f"{target_sens:.2f}\n(tau={sel.tau_star:.3f})",
                xy=(x_pt, y_pt),
                xytext=xy_offset,
                textcoords="offset points",
                ha=ha_align,
                va=va_align,
                fontsize=7.8,
                fontweight="bold" if is_selected else "normal",
                color=m_color,
                zorder=6,
                arrowprops={"arrowstyle": "-", "color": m_color, "lw": 0.9, "alpha": 0.85},
                bbox={"facecolor": "white", "edgecolor": "#CBD5E1", "pad": 1.8, "alpha": 0.95},
            )

        ax1.set_xlim(0.0, 102.0)
        ax1.set_ylim(0.0, 104.0)
        ax1.set_xlabel("Referral rate (%)", fontsize=9.8)
        ax1.set_ylabel("Sensitivity (%)", fontsize=9.8)
        ax1.set_title("A. Sensitivity vs referral rate on val", fontsize=10.8, fontweight="bold")
        ax1.grid(alpha=0.3, linestyle="--")
        ax1.legend(loc="lower right", fontsize=7.6, framealpha=0.95)

        ax2.plot(thresholds, mal_sens_pct, color="#0F2A47", linewidth=2.1, label="Malignant sensitivity (%)")
        if np.isfinite(mel_sens_pct).any():
            ax2.plot(thresholds, mel_sens_pct, color="#D97706", linestyle="--", linewidth=1.9, label="MEL recall (%)")
        if np.isfinite(spec_pct).any():
            ax2.plot(thresholds, spec_pct, color="#0D7A73", linewidth=2.0, label="Benign specificity (%)")
        ax2.plot(thresholds, ref_pct, color="#B91C1C", linestyle=":", linewidth=1.8, label="Referral rate (%)")

        selected_result = operating_points.get(selected_min_sensitivity)
        if selected_result is not None:
            ax2.axvline(
                selected_result.tau_star,
                color="#B91C1C",
                linestyle="--",
                linewidth=1.5,
                label=f"Selected tau* = {selected_result.tau_star:.4f}",
            )
            vm = selected_result.val_metrics
            stats_box = (
                f"tau*     = {selected_result.tau_star:.4f}\n"
                f"Mal Sens = {vm.malignant_sensitivity * 100.0:.2f}%\n"
                f"MEL Sens = {vm.mel_sensitivity * 100.0:.2f}%\n"
                f"Spec     = {vm.specificity * 100.0:.2f}%\n"
                f"Ref Rate = {vm.referral_rate_pct:.2f}% ({vm.referral_fraction})"
            )
            ax2.text(
                0.03,
                0.04,
                stats_box,
                transform=ax2.transAxes,
                va="bottom",
                ha="left",
                fontsize=8.0,
                family="monospace",
                bbox={"boxstyle": "round,pad=0.4", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8", "alpha": 0.94},
            )

        ax2.set_xlim(0.0, 1.0)
        ax2.set_ylim(0.0, 104.0)
        ax2.set_xlabel("Referral probability threshold tau", fontsize=9.8)
        ax2.set_ylabel("Metric (%)", fontsize=9.8)
        ax2.set_title("B. Operating profile across thresholds", fontsize=10.8, fontweight="bold")
        ax2.grid(alpha=0.3, linestyle="--")
        ax2.legend(loc="upper right", fontsize=7.8, framealpha=0.95)

        n_val = int(sorted_curve["total_count"].iloc[0])
        fig_title = title or f"Validation referral threshold tradeoff curve (n = {n_val:,})"
        fig.suptitle(fig_title, fontsize=11.8, fontweight="bold")
        fig.savefig(target_path, dpi=export_dpi, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)

    return target_path


def evaluate_referral_policy(
    min_sensitivity: float = TARGET_REFERRAL_SENSITIVITY,
    *,
    val_logits_path: Path = DEFAULT_VAL_LOGITS_PATH,
    calibration_temp_path: Path = DEFAULT_CALIBRATION_TEMP_PATH,
    test_logits_path: Path | None = None,
    labels_path: Path | None = None,
    expected_splits: Mapping[str, int] | None = EXPECTED_SPLIT_COUNTS,
    run_bootstrap: bool = False,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    save_config_path: Path | None = None,
    output_curve_path: Path | None = None,
    marker_targets: Sequence[float] = DEFAULT_SENSITIVITY_MARKERS,
) -> ReferralPolicyEvaluation:
    """Re-select tau* on cached val logits for any min_sensitivity and optionally evaluate test."""
    t_start = time.perf_counter()

    cal_json = load_calibration_temp_json(calibration_temp_path)
    temperature = float(cal_json["temperature"])
    model_id = str(cal_json.get("model_id", ""))

    val_npz = load_h4_logits_npz(val_logits_path)
    if not np.isclose(float(val_npz["temperature"]), temperature, rtol=1e-4, atol=1e-5):
        raise ValueError(
            f"Temperature mismatch between {calibration_temp_path} ({temperature}) "
            f"and {val_logits_path} ({val_npz['temperature']})."
        )

    y_val = np.asarray(val_npz["labels"], dtype=np.int64)
    p_val_cal = apply_temperature_scaling(val_npz["logits"], temperature)

    val_selection = select_referral_threshold(
        y_val,
        p_val_cal,
        min_sensitivity=min_sensitivity,
        split="val",
    )
    tradeoff_curve = compute_referral_tradeoff_curve(y_val, p_val_cal)

    operating_points: dict[float, ThresholdSelectionResult] = {float(min_sensitivity): val_selection}
    for aux_target in sorted({float(t) for t in marker_targets}):
        if math.isclose(aux_target, float(min_sensitivity), rel_tol=0.0, abs_tol=1e-9):
            continue
        try:
            operating_points[aux_target] = select_referral_threshold(
                y_val,
                p_val_cal,
                min_sensitivity=aux_target,
                split="val",
            )
        except ValueError:
            # Skip auxiliary markers that are unreachable on tiny synthetic validation subsets.
            continue

    saved_config: Path | None = None
    if save_config_path is not None:
        saved_config = save_referral_config(
            val_selection,
            output_path=save_config_path,
            temperature=temperature,
            model_id=model_id,
            calibration_temp_path=calibration_temp_path,
            val_logits_path=val_logits_path,
        )

    saved_figure: Path | None = None
    if output_curve_path is not None:
        saved_figure = plot_referral_tradeoff_curve(
            tradeoff_curve,
            operating_points,
            output_path=output_curve_path,
            selected_min_sensitivity=float(min_sensitivity),
        )

    test_referral_metrics: ReferralMetrics | None = None
    test_multiclass_summary: MulticlassSummary | None = None
    test_bootstrap_ci: BootstrapCIResult | None = None

    if test_logits_path is not None:
        test_clusters: NDArray[np.str_] | None = None
        expected_ids: NDArray[np.str_] | None = None
        expected_labels: NDArray[np.int64] | None = None

        if labels_path is not None:
            labels_df = load_verified_labels(labels_path=labels_path, expected_splits=expected_splits)
            test_df = labels_df.loc[labels_df["split"] == "test"].reset_index(drop=True)
            if test_df.empty:
                raise ValueError(f"No rows with split == 'test' found in {labels_path}.")
            expected_ids = test_df["image"].astype(str).str.strip().to_numpy(dtype=str)
            expected_labels = test_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
            test_clusters = build_cluster_ids_from_df(test_df)
        elif run_bootstrap:
            raise ValueError("labels_path is required when run_bootstrap=True so lesion clusters are preserved.")

        test_npz = load_h4_logits_npz(
            test_logits_path,
            expected_image_ids=expected_ids,
            expected_labels=expected_labels,
        )
        if not np.isclose(float(test_npz["temperature"]), temperature, rtol=1e-4, atol=1e-5):
            raise ValueError(
                f"Temperature mismatch between {calibration_temp_path} ({temperature}) "
                f"and {test_logits_path} ({test_npz['temperature']})."
            )

        y_test = np.asarray(test_npz["labels"], dtype=np.int64)
        p_test_cal = apply_temperature_scaling(test_npz["logits"], temperature)
        test_multiclass_summary = compute_multiclass_summary(y_test, p_test_cal, cluster_ids=test_clusters)
        test_referral_metrics = compute_referral_metrics(y_test, p_test_cal, val_selection.tau_star)

        if run_bootstrap:
            assert test_clusters is not None
            test_bootstrap_ci = cluster_bootstrap_metrics(
                y_test,
                p_test_cal,
                test_clusters,
                threshold=val_selection.tau_star,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )

    runtime_sec = time.perf_counter() - t_start
    return ReferralPolicyEvaluation(
        min_sensitivity=float(min_sensitivity),
        temperature=temperature,
        model_id=model_id,
        val_selection=val_selection,
        tradeoff_curve=tradeoff_curve,
        operating_points=operating_points,
        test_referral_metrics=test_referral_metrics,
        test_multiclass_summary=test_multiclass_summary,
        test_bootstrap_ci=test_bootstrap_ci,
        runtime_sec=runtime_sec,
        config_path=saved_config,
        curve_figure_path=saved_figure,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for H4 Step 1 validation-only threshold selection."""
    parser = argparse.ArgumentParser(description="Lock referral threshold tau* strictly on split == 'val' (H4 Step 1).")
    parser.add_argument("--val-logits", type=Path, default=DEFAULT_VAL_LOGITS_PATH)
    parser.add_argument("--calibration-temp", type=Path, default=DEFAULT_CALIBRATION_TEMP_PATH)
    parser.add_argument("--min-sensitivity", type=float, default=TARGET_REFERRAL_SENSITIVITY)
    parser.add_argument("--output-config", type=Path, default=DEFAULT_REFERRAL_CONFIG_PATH)
    parser.add_argument("--output-figure", type=Path, default=DEFAULT_TRADEOFF_FIG_PATH)
    parser.add_argument("--output-curve-csv", type=Path, default=DEFAULT_TRADEOFF_CSV_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    if not np.isfinite(args.min_sensitivity) or args.min_sensitivity <= 0.0 or args.min_sensitivity > 1.0:
        parser.error("--min-sensitivity must lie in (0, 1].")
    return args


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for locking tau* on val and exporting tradeoff curve artifacts."""
    args = parse_args(argv)
    seed_everything(args.seed)

    evaluation = evaluate_referral_policy(
        min_sensitivity=args.min_sensitivity,
        val_logits_path=args.val_logits,
        calibration_temp_path=args.calibration_temp,
        test_logits_path=None,
        save_config_path=args.output_config,
        output_curve_path=args.output_figure,
        seed=args.seed,
    )
    _save_csv_atomically(evaluation.tradeoff_curve, args.output_curve_csv)

    sel = evaluation.val_selection
    vm = sel.val_metrics
    logger.info(
        "Locked val tau*=%.6f (target>=%.2f) | MalSens=%.4f | MELSens=%.4f | Spec=%.4f | RefRate=%.2f%% (%s) | %.3fs",
        sel.tau_star,
        sel.min_sensitivity,
        vm.malignant_sensitivity,
        vm.mel_sensitivity,
        vm.specificity,
        vm.referral_rate_pct,
        vm.referral_fraction,
        evaluation.runtime_sec,
    )
    print(
        f"VAL THRESHOLD LOCKED: tau*={sel.tau_star:.6f} | Target>={sel.min_sensitivity:.2f} | "
        f"MalSens={vm.malignant_sensitivity:.4f} | MELSens={vm.mel_sensitivity:.4f} | "
        f"Spec={vm.specificity:.4f} | RefRate={vm.referral_rate_pct:.2f}% ({vm.referral_fraction}) | "
        f"PPV={vm.ppv:.4f} | NPV={vm.npv:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

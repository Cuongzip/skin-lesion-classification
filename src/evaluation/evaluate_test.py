"""Locked one-time H4 Step 2 evaluation on split == 'test' with Cluster Bootstrap 95% CIs."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import roc_auc_score

from src.config import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_SEED,
    EXPECTED_SPLIT_COUNTS,
    FIGURES_DIR,
    LABELS_CSV_PATH,
    MODELS_DIR,
    TABLES_DIR,
)
from src.data.leakage_check import load_verified_labels
from src.evaluation.bootstrap import (
    DEFAULT_CONFIDENCE_LEVEL,
    DEFAULT_N_BOOTSTRAP,
    BootstrapCIResult,
    build_cluster_ids_from_df,
    cluster_bootstrap_metrics,
)
from src.evaluation.calibration import (
    DEFAULT_CALIBRATION_TEMP_PATH,
    CalibrationMetrics,
    apply_temperature_scaling,
    compute_calibration_metrics,
    load_calibration_temp_json,
    load_h4_logits_npz,
)
from src.evaluation.metrics import (
    ConfusionMatrices,
    MulticlassSummary,
    ReferralMetrics,
    build_malignant_targets,
    compute_confusion_matrices,
    compute_multiclass_summary,
    compute_per_class_metrics,
    compute_referral_metrics,
    compute_referral_probabilities,
    plot_confusion_matrices,
)
from src.evaluation.thresholding import (
    DEFAULT_REFERRAL_CONFIG_PATH,
    _save_csv_atomically,
    _save_json_atomically,
    load_referral_config,
)
from src.utils import ensure_dir, format_display_path, get_logger, seed_everything

logger = get_logger("src.evaluation.evaluate_test")

DEFAULT_TEST_LOGITS_PATH: Final[Path] = MODELS_DIR / "test_logits.npz"
DEFAULT_MISSING_AUDIT_SUMMARY_PATH: Final[Path] = TABLES_DIR / "missing_lesion_audit_summary.json"
DEFAULT_TEST_SUMMARY_JSON_NAME: Final[str] = "test_evaluation_summary.json"
DEFAULT_TEST_PER_CLASS_CSV_NAME: Final[str] = "test_per_class_metrics.csv"
DEFAULT_TEST_BOOTSTRAP_CSV_NAME: Final[str] = "test_bootstrap_ci.csv"
DEFAULT_TEST_SENSITIVITY_CSV_NAME: Final[str] = "test_duplicate_sensitivity.csv"
DEFAULT_TEST_CM_COUNTS_CSV_NAME: Final[str] = "test_confusion_matrix_counts.csv"
DEFAULT_TEST_CM_NORM_CSV_NAME: Final[str] = "test_confusion_matrix_normalized.csv"
DEFAULT_TEST_CM_FIG_NAME: Final[str] = "test_confusion_matrix.png"
DEFAULT_TEST_BOOTSTRAP_FIG_NAME: Final[str] = "test_bootstrap_ci_forest.png"

_DUPLICATE_SENSITIVITY_DELTA_METRICS: Final[tuple[str, ...]] = (
    "balanced_accuracy",
    "macro_f1",
    "accuracy",
    "mel_recall",
    "malignant_sensitivity",
    "mel_sensitivity",
    "specificity",
    "referral_rate",
    "referral_rate_pct",
    "ppv",
    "npv",
    "ece",
    "malignant_roc_auc",
)


@dataclass(frozen=True)
class TestEvaluationReport:
    """Complete locked test evaluation report, tables, and output artifact paths."""

    model_id: str
    temperature: float
    tau_star: float
    min_sensitivity: float
    multiclass_summary: MulticlassSummary
    calibration_metrics: CalibrationMetrics
    per_class_metrics: pd.DataFrame
    confusion_matrices: ConfusionMatrices
    referral_metrics: ReferralMetrics
    bootstrap_ci: BootstrapCIResult
    output_paths: dict[str, Path]
    runtime_sec: float
    duplicate_sensitivity: pd.DataFrame | None = None


def _load_suspected_test_image_ids(audit_summary_path: Path) -> list[str]:
    payload = json.loads(Path(audit_summary_path).read_text(encoding="utf-8"))
    raw_ids = payload.get("suspected_test_images", [])
    if not isinstance(raw_ids, list):
        raise ValueError(f"Expected 'suspected_test_images' list in {audit_summary_path}.")
    return [str(item).strip() for item in raw_ids if str(item).strip()]


def compute_duplicate_sensitivity_comparison(
    y_true: NDArray[np.int64],
    probs: NDArray[np.float64],
    image_ids: Sequence[str] | NDArray[np.str_],
    cluster_ids: Sequence[str] | NDArray[np.str_],
    suspected_image_ids: Sequence[str],
    *,
    tau_star: float,
) -> pd.DataFrame:
    """Compare locked test metrics with vs without suspected near-duplicate test images."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(probs, dtype=np.float64)
    img_arr = np.asarray([str(x).strip() for x in image_ids], dtype=str)
    clu_arr = np.asarray([str(x).strip() for x in cluster_ids], dtype=str)
    if not (len(y_arr) == len(p_arr) == len(img_arr) == len(clu_arr)):
        raise ValueError("y_true, probs, image_ids, and cluster_ids must have identical length.")

    suspected_set = {str(x).strip() for x in suspected_image_ids if str(x).strip()}
    exclude_mask = np.isin(img_arr, list(suspected_set)) if suspected_set else np.zeros(len(y_arr), dtype=bool)
    keep_mask = ~exclude_mask
    if not keep_mask.any():
        raise ValueError("Excluding suspected duplicates leaves zero test images.")

    mel_idx = CLASS_TO_IDX["MEL"]

    def _summarize_subset(subset_name: str, mask: NDArray[np.bool_]) -> dict[str, Any]:
        y_sub = y_arr[mask]
        p_sub = p_arr[mask]
        c_sub = clu_arr[mask]
        y_pred_sub = p_sub.argmax(axis=1).astype(np.int64)

        ms = compute_multiclass_summary(y_sub, p_sub, cluster_ids=c_sub)
        rm = compute_referral_metrics(y_sub, p_sub, tau_star)
        cm = compute_calibration_metrics(y_sub, p_sub)
        mel_mask = y_sub == mel_idx
        mel_recall = float(np.mean(y_pred_sub[mel_mask] == mel_idx)) if mel_mask.any() else float("nan")
        y_mal = build_malignant_targets(y_sub)
        p_mal = compute_referral_probabilities(p_sub)
        mal_auc = float(roc_auc_score(y_mal, p_mal)) if np.unique(y_mal).size == 2 else float("nan")

        return {
            "subset": subset_name,
            "n_images": int(len(y_sub)),
            "n_lesions": int(len(np.unique(c_sub))),
            "n_excluded": int(len(y_arr) - len(y_sub)),
            "balanced_accuracy": round(ms.balanced_accuracy, 6),
            "macro_f1": round(ms.macro_f1, 6),
            "accuracy": round(ms.accuracy, 6),
            "mel_recall": round(mel_recall, 6),
            "malignant_sensitivity": round(rm.malignant_sensitivity, 6),
            "mel_sensitivity": round(rm.mel_sensitivity, 6),
            "specificity": round(rm.specificity, 6),
            "referral_rate": round(rm.referral_rate, 6),
            "referral_rate_pct": round(rm.referral_rate_pct, 4),
            "referral_fraction": rm.referral_fraction,
            "ppv": round(rm.ppv, 6),
            "npv": round(rm.npv, 6),
            "ece": round(cm.ece, 6),
            "malignant_roc_auc": round(mal_auc, 6),
        }

    all_row = _summarize_subset("all_test", np.ones(len(y_arr), dtype=bool))
    excl_row = _summarize_subset("excluding_suspected_duplicates", keep_mask)
    for key in _DUPLICATE_SENSITIVITY_DELTA_METRICS:
        all_row[f"delta_vs_all_{key}"] = 0.0
        excl_row[f"delta_vs_all_{key}"] = round(float(excl_row[key]) - float(all_row[key]), 6)

    return pd.DataFrame([all_row, excl_row])


def _save_dataframe_with_index_atomically(
    df: pd.DataFrame,
    output_path: Path,
    *,
    index_label: str,
) -> Path:
    df_with_index = df.reset_index(names=index_label)
    return _save_csv_atomically(df_with_index, output_path)


def plot_bootstrap_ci_forest(
    bootstrap_result: BootstrapCIResult,
    per_class_df: pd.DataFrame,
    output_path: Path,
    *,
    title: str | None = None,
    dpi: int = 300,
) -> Path:
    """Plot horizontal 95% Cluster Bootstrap CI panels for per-class recall and screening metrics."""
    target = Path(output_path)
    ensure_dir(target.parent)
    export_dpi = max(int(dpi), 300)

    support_by_cls: dict[str, tuple[int, int | None]] = {}
    for _, row in per_class_df.iterrows():
        lesion_val = None if pd.isna(row["support_lesions"]) else int(row["support_lesions"])
        support_by_cls[str(row["class_name"])] = (int(row["support_images"]), lesion_val)

    rare_classes = {"DF", "VASC"}
    class_keys = [f"recall_{cls_name}" for cls_name in CLASS_NAMES]
    aggregate_specs: list[tuple[str, str, str]] = [
        ("balanced_accuracy", "Balanced accuracy", "#0D7A73"),
        ("macro_f1", "Macro-F1", "#0D7A73"),
        ("malignant_sensitivity", "Malignant sensitivity", "#0F2A47"),
        ("mel_sensitivity", "MEL sensitivity", "#D97706"),
        ("specificity", "Specificity", "#0F2A47"),
        ("referral_rate", "Referral rate", "#0F2A47"),
        ("ppv", "PPV", "#0F2A47"),
        ("npv", "NPV", "#0F2A47"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), dpi=export_dpi, layout="constrained")
    try:
        y_cls = np.arange(len(class_keys), dtype=np.float64)[::-1]
        cls_labels: list[str] = []
        for idx, cls_name in enumerate(CLASS_NAMES):
            img_sup, les_sup = support_by_cls.get(cls_name, (0, None))
            if les_sup is not None:
                cls_labels.append(f"{cls_name} (n={img_sup}/{les_sup})")
            else:
                cls_labels.append(f"{cls_name} (n={img_sup})")

            ci = bootstrap_result.metrics[f"recall_{cls_name}"]
            y_pos = float(y_cls[idx])
            color = "#B91C1C" if cls_name in rare_classes else "#0F2A47"
            if np.isfinite(ci.point_estimate) and np.isfinite(ci.ci_low) and np.isfinite(ci.ci_high):
                err_low = max(0.0, ci.point_estimate - ci.ci_low)
                err_high = max(0.0, ci.ci_high - ci.point_estimate)
                ax1.errorbar(
                    [ci.point_estimate],
                    [y_pos],
                    xerr=[[err_low], [err_high]],
                    fmt="o",
                    color=color,
                    ecolor=color,
                    elinewidth=1.8,
                    capsize=4,
                    markersize=6,
                )
                ax1.text(
                    1.03,
                    y_pos,
                    f"{ci.point_estimate:.3f} [{ci.ci_low:.3f}, {ci.ci_high:.3f}]",
                    va="center",
                    ha="left",
                    fontsize=8.0,
                    fontweight="bold" if cls_name in rare_classes else "normal",
                    color=color,
                )
            else:
                ax1.text(1.03, y_pos, "N/A (absent)", va="center", ha="left", fontsize=8.0, color="#64748B")

        ax1.axvline(1.0, color="#CBD5E1", linestyle=":", linewidth=1.1)
        ax1.set_yticks(y_cls, labels=cls_labels, fontsize=8.8)
        ax1.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax1.set_xlim(-0.02, 1.44)
        ax1.set_ylim(-0.6, len(class_keys) - 0.4)
        ax1.set_xlabel("Recall (95% Cluster Bootstrap CI)", fontsize=9.5)
        ax1.set_title("A. Per-class recall (DF/VASC highlight rare-class width)", fontsize=10.5, fontweight="bold")
        ax1.grid(axis="x", alpha=0.3, linestyle="--")

        y_agg = np.arange(len(aggregate_specs), dtype=np.float64)[::-1]
        agg_labels: list[str] = []
        for idx, (key, display_name, color) in enumerate(aggregate_specs):
            agg_labels.append(display_name)
            ci = bootstrap_result.metrics[key]
            y_pos = float(y_agg[idx])
            if np.isfinite(ci.point_estimate) and np.isfinite(ci.ci_low) and np.isfinite(ci.ci_high):
                err_low = max(0.0, ci.point_estimate - ci.ci_low)
                err_high = max(0.0, ci.ci_high - ci.point_estimate)
                ax2.errorbar(
                    [ci.point_estimate],
                    [y_pos],
                    xerr=[[err_low], [err_high]],
                    fmt="s",
                    color=color,
                    ecolor=color,
                    elinewidth=1.8,
                    capsize=4,
                    markersize=6,
                )
                ax2.text(
                    1.03,
                    y_pos,
                    f"{ci.point_estimate:.3f} [{ci.ci_low:.3f}, {ci.ci_high:.3f}]",
                    va="center",
                    ha="left",
                    fontsize=8.0,
                    color=color,
                )
            else:
                ax2.text(1.03, y_pos, "N/A", va="center", ha="left", fontsize=8.0, color="#64748B")

        ax2.axvline(1.0, color="#CBD5E1", linestyle=":", linewidth=1.1)
        ax2.set_yticks(y_agg, labels=agg_labels, fontsize=8.8)
        ax2.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax2.set_xlim(-0.02, 1.44)
        ax2.set_ylim(-0.6, len(aggregate_specs) - 0.4)
        ax2.set_xlabel("Score (95% Cluster Bootstrap CI)", fontsize=9.5)
        ax2.set_title(
            f"B. Aggregate and referral policy (tau* = {bootstrap_result.threshold:.4f})",
            fontsize=10.5,
            fontweight="bold",
        )
        ax2.grid(axis="x", alpha=0.3, linestyle="--")

        pct_ci = int(round(bootstrap_result.confidence_level * 100))
        fig_title = title or (
            f"Lesion-clustered bootstrap {pct_ci}% CIs "
            f"(B = {bootstrap_result.n_bootstrap:,}, {bootstrap_result.n_clusters:,} clusters, "
            f"{bootstrap_result.n_images:,} images)"
        )
        fig.suptitle(fig_title, fontsize=11.6, fontweight="bold")
        fig.savefig(target, dpi=export_dpi, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)

    return target


def evaluate_locked_test(
    *,
    test_logits_path: Path = DEFAULT_TEST_LOGITS_PATH,
    calibration_temp_path: Path = DEFAULT_CALIBRATION_TEMP_PATH,
    referral_config_path: Path = DEFAULT_REFERRAL_CONFIG_PATH,
    labels_path: Path = LABELS_CSV_PATH,
    missing_audit_summary_path: Path | None = DEFAULT_MISSING_AUDIT_SUMMARY_PATH,
    output_tables_dir: Path = TABLES_DIR,
    output_figures_dir: Path = FIGURES_DIR,
    expected_splits: Mapping[str, int] | None = EXPECTED_SPLIT_COUNTS,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    seed: int = DEFAULT_SEED,
    dpi: int = 300,
) -> TestEvaluationReport:
    """Execute one-time locked test evaluation using val-fitted T* and val-locked tau*."""
    t_start = time.perf_counter()
    seed_everything(seed)

    # Gate 1: Require val-locked referral_config.json before touching any test logits.
    referral_config = load_referral_config(referral_config_path)
    tau_star = float(referral_config["tau_star"])
    min_sensitivity = float(referral_config["min_sensitivity"])

    # Gate 2: Verify calibration_temp.json matches the temperature recorded in referral_config.json.
    cal_temp = load_calibration_temp_json(calibration_temp_path)
    temperature = float(cal_temp["temperature"])
    if not np.isclose(temperature, float(referral_config["temperature"]), rtol=1e-4, atol=1e-5):
        raise ValueError(
            f"Temperature mismatch between {calibration_temp_path} ({temperature}) "
            f"and {referral_config_path} ({referral_config['temperature']})."
        )
    model_id = str(referral_config.get("model_id") or cal_temp.get("model_id") or "")

    # Gate 3: Verify split disjointness across labels.csv and extract singleton-safe cluster IDs.
    labels_df = load_verified_labels(labels_path=labels_path, expected_splits=expected_splits)
    test_df = labels_df.loc[labels_df["split"] == "test"].reset_index(drop=True)
    if test_df.empty:
        raise ValueError(f"No rows with split == 'test' found in {labels_path}.")

    expected_test_ids = test_df["image"].astype(str).str.strip().to_numpy(dtype=str)
    expected_test_labels = test_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    test_clusters = build_cluster_ids_from_df(test_df)

    # Gate 4: Load test_logits.npz and verify exact alignment with verified test image IDs and H1 targets.
    test_npz = load_h4_logits_npz(
        test_logits_path,
        expected_image_ids=expected_test_ids,
        expected_labels=expected_test_labels,
    )
    if not np.isclose(float(test_npz["temperature"]), temperature, rtol=1e-4, atol=1e-5):
        raise ValueError(
            f"Temperature mismatch between {calibration_temp_path} ({temperature}) "
            f"and {test_logits_path} ({test_npz['temperature']})."
        )

    y_test = np.asarray(test_npz["labels"], dtype=np.int64)
    test_probs = apply_temperature_scaling(test_npz["logits"], temperature)
    y_pred = test_probs.argmax(axis=1).astype(np.int64)

    multiclass_summary = compute_multiclass_summary(y_test, test_probs, cluster_ids=test_clusters)
    per_class_df = compute_per_class_metrics(y_test, test_probs, cluster_ids=test_clusters)
    confusion_matrices = compute_confusion_matrices(y_test, y_pred)
    calibration_metrics = compute_calibration_metrics(y_test, test_probs)
    referral_metrics = compute_referral_metrics(y_test, test_probs, tau_star)
    bootstrap_ci = cluster_bootstrap_metrics(
        y_test,
        test_probs,
        test_clusters,
        threshold=tau_star,
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        seed=seed,
    )

    tables_dir = Path(output_tables_dir)
    figures_dir = Path(output_figures_dir)

    summary_json_path = tables_dir / DEFAULT_TEST_SUMMARY_JSON_NAME
    per_class_csv_path = tables_dir / DEFAULT_TEST_PER_CLASS_CSV_NAME
    bootstrap_csv_path = tables_dir / DEFAULT_TEST_BOOTSTRAP_CSV_NAME
    cm_counts_csv_path = tables_dir / DEFAULT_TEST_CM_COUNTS_CSV_NAME
    cm_norm_csv_path = tables_dir / DEFAULT_TEST_CM_NORM_CSV_NAME
    cm_fig_path = figures_dir / DEFAULT_TEST_CM_FIG_NAME
    bootstrap_fig_path = figures_dir / DEFAULT_TEST_BOOTSTRAP_FIG_NAME

    _save_csv_atomically(per_class_df, per_class_csv_path)
    _save_csv_atomically(bootstrap_ci.to_dataframe(), bootstrap_csv_path)
    _save_dataframe_with_index_atomically(
        confusion_matrices.counts_dataframe(),
        cm_counts_csv_path,
        index_label="true_class",
    )
    _save_dataframe_with_index_atomically(
        confusion_matrices.normalized_dataframe(),
        cm_norm_csv_path,
        index_label="true_class",
    )
    plot_confusion_matrices(
        confusion_matrices,
        output_path=cm_fig_path,
        title=f"Test confusion matrices (N = {len(y_test):,} images; * referral classes)",
        dpi=dpi,
    )
    plot_bootstrap_ci_forest(
        bootstrap_ci,
        per_class_df,
        output_path=bootstrap_fig_path,
        dpi=dpi,
    )

    output_paths = {
        "summary_json": summary_json_path,
        "per_class_csv": per_class_csv_path,
        "bootstrap_csv": bootstrap_csv_path,
        "confusion_counts_csv": cm_counts_csv_path,
        "confusion_normalized_csv": cm_norm_csv_path,
        "confusion_figure": cm_fig_path,
        "bootstrap_figure": bootstrap_fig_path,
    }

    duplicate_sensitivity_df: pd.DataFrame | None = None
    duplicate_sensitivity_payload: dict[str, Any] | None = None
    audit_path = Path(missing_audit_summary_path) if missing_audit_summary_path is not None else None
    if audit_path is not None and audit_path.is_file():
        suspected_ids = _load_suspected_test_image_ids(audit_path)
        duplicate_sensitivity_df = compute_duplicate_sensitivity_comparison(
            y_test,
            test_probs,
            expected_test_ids,
            test_clusters,
            suspected_ids,
            tau_star=tau_star,
        )
        sensitivity_csv_path = tables_dir / DEFAULT_TEST_SENSITIVITY_CSV_NAME
        _save_csv_atomically(duplicate_sensitivity_df, sensitivity_csv_path)
        output_paths["duplicate_sensitivity_csv"] = sensitivity_csv_path
        duplicate_sensitivity_payload = {
            "suspected_test_images": suspected_ids,
            "n_suspected_in_test": int(duplicate_sensitivity_df.loc[1, "n_excluded"]),
            "rows": duplicate_sensitivity_df.to_dict(orient="records"),
        }

    runtime_sec = time.perf_counter() - t_start

    source_files: dict[str, str] = {
        "test_logits": format_display_path(test_logits_path),
        "calibration_temp": format_display_path(calibration_temp_path),
        "referral_config": format_display_path(referral_config_path),
        "labels_csv": format_display_path(labels_path),
    }
    if audit_path is not None and audit_path.is_file():
        source_files["missing_audit_summary"] = format_display_path(audit_path)

    summary_payload: dict[str, Any] = {
        "split_evaluated": "test",
        "model_id": model_id,
        "temperature": temperature,
        "tau_star": tau_star,
        "min_sensitivity_target": min_sensitivity,
        "seed": int(seed),
        "n_bootstrap": int(n_bootstrap),
        "confidence_level": float(confidence_level),
        "runtime_sec": round(runtime_sec, 4),
        "multiclass_summary": multiclass_summary.to_dict(),
        "calibration_metrics": calibration_metrics.to_scalar_dict(),
        "referral_metrics": referral_metrics.to_dict(),
        "bootstrap_ci": bootstrap_ci.to_dict(),
        "source_files": source_files,
        "artifacts": {key: format_display_path(path) for key, path in output_paths.items()},
    }
    if duplicate_sensitivity_payload is not None:
        summary_payload["duplicate_sensitivity"] = duplicate_sensitivity_payload
    _save_json_atomically(summary_payload, summary_json_path)

    return TestEvaluationReport(
        model_id=model_id,
        temperature=temperature,
        tau_star=tau_star,
        min_sensitivity=min_sensitivity,
        multiclass_summary=multiclass_summary,
        calibration_metrics=calibration_metrics,
        per_class_metrics=per_class_df,
        confusion_matrices=confusion_matrices,
        referral_metrics=referral_metrics,
        bootstrap_ci=bootstrap_ci,
        output_paths=output_paths,
        runtime_sec=runtime_sec,
        duplicate_sensitivity=duplicate_sensitivity_df,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for H4 Step 2 locked one-time test evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate locked test logits using val-fitted T* and val-locked tau* (H4 Step 2)."
    )
    parser.add_argument("--test-logits", type=Path, default=DEFAULT_TEST_LOGITS_PATH)
    parser.add_argument("--calibration-temp", type=Path, default=DEFAULT_CALIBRATION_TEMP_PATH)
    parser.add_argument("--referral-config", type=Path, default=DEFAULT_REFERRAL_CONFIG_PATH)
    parser.add_argument("--labels-csv", type=Path, default=LABELS_CSV_PATH)
    parser.add_argument("--missing-audit-summary", type=Path, default=DEFAULT_MISSING_AUDIT_SUMMARY_PATH)
    parser.add_argument("--output-tables-dir", type=Path, default=TABLES_DIR)
    parser.add_argument("--output-figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--n-bootstrap", type=int, default=DEFAULT_N_BOOTSTRAP)
    parser.add_argument("--confidence-level", type=float, default=DEFAULT_CONFIDENCE_LEVEL)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    if args.n_bootstrap < 1:
        parser.error("--n-bootstrap must be >= 1.")
    if not np.isfinite(args.confidence_level) or args.confidence_level <= 0.0 or args.confidence_level >= 1.0:
        parser.error("--confidence-level must lie strictly in (0, 1).")
    return args


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for H4 Step 2 locked test evaluation and Cluster Bootstrap reporting."""
    args = parse_args(argv)
    report = evaluate_locked_test(
        test_logits_path=args.test_logits,
        calibration_temp_path=args.calibration_temp,
        referral_config_path=args.referral_config,
        labels_path=args.labels_csv,
        missing_audit_summary_path=args.missing_audit_summary,
        output_tables_dir=args.output_tables_dir,
        output_figures_dir=args.output_figures_dir,
        expected_splits=EXPECTED_SPLIT_COUNTS,
        n_bootstrap=args.n_bootstrap,
        confidence_level=args.confidence_level,
        seed=args.seed,
    )

    ms = report.multiclass_summary
    rm = report.referral_metrics
    ci = report.bootstrap_ci.metrics
    logger.info(
        "Test evaluation complete (%s) | BalAcc=%.4f | MacroF1=%.4f | MalSens=%.4f | RefRate=%.2f%% (%s) | %.2fs",
        report.model_id or "model",
        ms.balanced_accuracy,
        ms.macro_f1,
        rm.malignant_sensitivity,
        rm.referral_rate_pct,
        rm.referral_fraction,
        report.runtime_sec,
    )
    print(
        f"LOCKED TEST EVALUATION ({report.model_id or 'model'} | T*={report.temperature:.4f} | "
        f"tau*={report.tau_star:.6f}):\n"
        f"  Balanced Accuracy   = {ms.balanced_accuracy:.4f} "
        f"(95% CI [{ci['balanced_accuracy'].ci_low:.4f}, {ci['balanced_accuracy'].ci_high:.4f}])\n"
        f"  Macro-F1            = {ms.macro_f1:.4f} "
        f"(95% CI [{ci['macro_f1'].ci_low:.4f}, {ci['macro_f1'].ci_high:.4f}])\n"
        f"  Malignant Sens      = {rm.malignant_sensitivity:.4f} "
        f"(95% CI [{ci['malignant_sensitivity'].ci_low:.4f}, {ci['malignant_sensitivity'].ci_high:.4f}])\n"
        f"  MEL Sensitivity     = {rm.mel_sensitivity:.4f} "
        f"(95% CI [{ci['mel_sensitivity'].ci_low:.4f}, {ci['mel_sensitivity'].ci_high:.4f}])\n"
        f"  Specificity         = {rm.specificity:.4f} "
        f"(95% CI [{ci['specificity'].ci_low:.4f}, {ci['specificity'].ci_high:.4f}])\n"
        f"  Referral Rate       = {rm.referral_rate_pct:.2f}% ({rm.referral_fraction})\n"
        f"  PPV / NPV           = {rm.ppv:.4f} / {rm.npv:.4f}\n"
        f"  Rare DF Recall      = {ci['recall_DF'].point_estimate:.4f} "
        f"(95% CI [{ci['recall_DF'].ci_low:.4f}, {ci['recall_DF'].ci_high:.4f}])\n"
        f"  Rare VASC Recall    = {ci['recall_VASC'].point_estimate:.4f} "
        f"(95% CI [{ci['recall_VASC'].ci_low:.4f}, {ci['recall_VASC'].ci_high:.4f}])"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

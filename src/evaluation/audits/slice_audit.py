"""Stratified test-set evaluation across hospital source, anatomical site, age, and sex."""

from __future__ import annotations

import argparse
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.config import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_SEED,
    EXPECTED_SPLIT_COUNTS,
    LABELS_CSV_PATH,
    REFERRAL_CLASS_INDICES,
    TABLES_DIR,
)
from src.data.eda import SOURCE_ORDER, infer_hospital_source
from src.data.leakage_check import load_verified_labels
from src.evaluation.bootstrap import build_cluster_ids_from_df
from src.evaluation.calibration import (
    DEFAULT_CALIBRATION_TEMP_PATH,
    apply_temperature_scaling,
    load_calibration_temp_json,
    load_h4_logits_npz,
)
from src.evaluation.evaluate_test import DEFAULT_TEST_LOGITS_PATH
from src.evaluation.metrics import (
    compute_multiclass_summary,
    compute_referral_metrics,
    compute_referral_probabilities,
    validate_cluster_ids,
    validate_multiclass_inputs,
)
from src.evaluation.thresholding import (
    DEFAULT_REFERRAL_CONFIG_PATH,
    load_referral_config,
)
from src.io_utils import save_csv_atomically
from src.utils import format_display_path, get_logger, seed_everything

logger = get_logger("src.evaluation.slice_audit")

DEFAULT_SLICE_METRICS_CSV_PATH: Final[Path] = TABLES_DIR / "slice_metrics.csv"

ANATOMICAL_SITE_ORDER: Final[tuple[str, ...]] = (
    "palms/soles",
    "torso",
    "head/neck",
    "extremities",
    "other_or_unknown",
)
AGE_GROUP_ORDER: Final[tuple[str, ...]] = ("< 40", "40-65", "> 65", "unknown")
SEX_GROUP_ORDER: Final[tuple[str, ...]] = ("male", "female", "unknown")

_MISSING_TOKENS: Final[frozenset[str]] = frozenset({"", "nan", "none", "null", "na", "n/a", "missing", "unknown"})
_TORSO_TOKENS: Final[frozenset[str]] = frozenset({"anterior torso", "posterior torso", "lateral torso", "torso"})
_EXTREMITY_TOKENS: Final[frozenset[str]] = frozenset({"lower extremity", "upper extremity", "extremities"})

SLICE_METRICS_COLUMNS: Final[tuple[str, ...]] = (
    "slice_dimension",
    "slice_value",
    "n_images",
    "n_lesions",
    "n_present_classes",
    "n_malignant",
    "n_benign",
    "n_mel",
    "n_nv",
    "balanced_accuracy",
    "macro_f1",
    "malignant_sensitivity",
    "mel_sensitivity",
    "specificity",
    "referral_fpr",
    "referral_rate",
    "referral_rate_pct",
    "referred_count",
    "referral_fraction",
    "ppv",
    "npv",
    "multiclass_nv_specificity",
    "multiclass_nv_pred_mel_fpr",
    "multiclass_nv_pred_malignant_fpr",
    "referral_nv_specificity",
    "referral_nv_fpr",
    "threshold_tau_star",
)


@dataclass(frozen=True)
class SliceAuditReport:
    """Locked test-split stratified audit summary and slice metric tables."""

    model_id: str
    temperature: float
    tau_star: float
    min_sensitivity: float
    n_test_images: int
    n_test_lesions: int
    slice_metrics: pd.DataFrame
    palms_soles_nv_audit: pd.DataFrame
    output_csv_path: Path | None
    runtime_sec: float


def map_anatomical_site_group(series: pd.Series) -> pd.Series:
    """Group anatomical sites into evaluation strata without dropping oral/genital or missing values."""
    mapped: list[str] = []
    for raw_val in series.tolist():
        if raw_val is None or pd.isna(raw_val):
            mapped.append("other_or_unknown")
            continue
        token = str(raw_val).strip().lower()
        if token in _MISSING_TOKENS:
            mapped.append("other_or_unknown")
        elif token == "palms/soles":
            mapped.append("palms/soles")
        elif token in _TORSO_TOKENS:
            mapped.append("torso")
        elif token == "head/neck":
            mapped.append("head/neck")
        elif token in _EXTREMITY_TOKENS:
            mapped.append("extremities")
        else:
            mapped.append("other_or_unknown")
    return pd.Series(mapped, index=series.index, dtype="object", name="anatomical_site_group")


def map_age_group(series: pd.Series) -> pd.Series:
    """Bucket clinical age_approx values into (< 40, 40-65, > 65, unknown) for evaluation slicing."""
    mapped: list[str] = []
    for raw_val in series.tolist():
        if raw_val is None or isinstance(raw_val, (bool, np.bool_)):
            mapped.append("unknown")
            continue
        if isinstance(raw_val, str):
            stripped = raw_val.strip()
            if stripped.lower() in _MISSING_TOKENS:
                mapped.append("unknown")
                continue
            try:
                age = float(stripped)
            except ValueError:
                mapped.append("unknown")
                continue
        else:
            try:
                if pd.isna(raw_val):
                    mapped.append("unknown")
                    continue
                age = float(raw_val)
            except (TypeError, ValueError):
                mapped.append("unknown")
                continue

        if not np.isfinite(age) or age < 0.0:
            mapped.append("unknown")
        elif age < 40.0:
            mapped.append("< 40")
        elif age <= 65.0:
            mapped.append("40-65")
        else:
            mapped.append("> 65")
    return pd.Series(mapped, index=series.index, dtype="object", name="age_group")


def map_sex_group(series: pd.Series) -> pd.Series:
    """Normalize sex into (male, female, unknown) evaluation strata."""
    mapped: list[str] = []
    for raw_val in series.tolist():
        if raw_val is None or pd.isna(raw_val):
            mapped.append("unknown")
            continue
        token = str(raw_val).strip().lower()
        if token in ("male", "female"):
            mapped.append(token)
        else:
            mapped.append("unknown")
    return pd.Series(mapped, index=series.index, dtype="object", name="sex_group")


def _compute_slice_row(
    slice_dimension: str,
    slice_value: str,
    y_slice: NDArray[np.int64],
    probs_slice: NDArray[np.float64],
    clusters_slice: NDArray[np.str_],
    *,
    tau_star: float,
) -> dict[str, Any]:
    """Compute multiclass, referral, and NV specificity/FPR metrics for one slice safely."""
    n_images = int(len(y_slice))
    if n_images == 0:
        return {
            "slice_dimension": slice_dimension,
            "slice_value": slice_value,
            "n_images": 0,
            "n_lesions": 0,
            "n_present_classes": 0,
            "n_malignant": 0,
            "n_benign": 0,
            "n_mel": 0,
            "n_nv": 0,
            "balanced_accuracy": float("nan"),
            "macro_f1": float("nan"),
            "malignant_sensitivity": float("nan"),
            "mel_sensitivity": float("nan"),
            "specificity": float("nan"),
            "referral_fpr": float("nan"),
            "referral_rate": float("nan"),
            "referral_rate_pct": float("nan"),
            "referred_count": 0,
            "referral_fraction": "0 / 0",
            "ppv": float("nan"),
            "npv": float("nan"),
            "multiclass_nv_specificity": float("nan"),
            "multiclass_nv_pred_mel_fpr": float("nan"),
            "multiclass_nv_pred_malignant_fpr": float("nan"),
            "referral_nv_specificity": float("nan"),
            "referral_nv_fpr": float("nan"),
            "threshold_tau_star": round(float(tau_star), 6),
        }

    summary = compute_multiclass_summary(y_slice, probs_slice, cluster_ids=clusters_slice)
    ref_m = compute_referral_metrics(y_slice, probs_slice, tau_star)

    referral_fpr = 1.0 - ref_m.specificity if np.isfinite(ref_m.specificity) else float("nan")
    n_malignant = int(ref_m.tp + ref_m.fn)
    n_benign = int(ref_m.tn + ref_m.fp)
    n_mel = int(ref_m.mel_total_count)

    nv_idx = CLASS_TO_IDX["NV"]
    mel_idx = CLASS_TO_IDX["MEL"]
    nv_mask = y_slice == nv_idx
    n_nv = int(nv_mask.sum())

    if n_nv > 0:
        nv_probs = probs_slice[nv_mask]
        nv_preds = nv_probs.argmax(axis=1).astype(np.int64)
        mc_nv_mel_fpr = float(np.mean(nv_preds == mel_idx))
        mc_nv_mal_fpr = float(np.mean(np.isin(nv_preds, REFERRAL_CLASS_INDICES)))
        mc_nv_spec = 1.0 - mc_nv_mal_fpr

        p_refer_nv = compute_referral_probabilities(nv_probs)
        ref_nv_fpr = float(np.mean(p_refer_nv >= float(tau_star)))
        ref_nv_spec = 1.0 - ref_nv_fpr
    else:
        mc_nv_mel_fpr = float("nan")
        mc_nv_mal_fpr = float("nan")
        mc_nv_spec = float("nan")
        ref_nv_fpr = float("nan")
        ref_nv_spec = float("nan")

    return {
        "slice_dimension": slice_dimension,
        "slice_value": slice_value,
        "n_images": n_images,
        "n_lesions": int(summary.n_lesions if summary.n_lesions is not None else 0),
        "n_present_classes": int(summary.n_present_classes),
        "n_malignant": n_malignant,
        "n_benign": n_benign,
        "n_mel": n_mel,
        "n_nv": n_nv,
        "balanced_accuracy": round(summary.balanced_accuracy, 6)
        if np.isfinite(summary.balanced_accuracy)
        else float("nan"),
        "macro_f1": round(summary.macro_f1, 6) if np.isfinite(summary.macro_f1) else float("nan"),
        "malignant_sensitivity": (
            round(ref_m.malignant_sensitivity, 6) if np.isfinite(ref_m.malignant_sensitivity) else float("nan")
        ),
        "mel_sensitivity": (round(ref_m.mel_sensitivity, 6) if np.isfinite(ref_m.mel_sensitivity) else float("nan")),
        "specificity": round(ref_m.specificity, 6) if np.isfinite(ref_m.specificity) else float("nan"),
        "referral_fpr": round(referral_fpr, 6) if np.isfinite(referral_fpr) else float("nan"),
        "referral_rate": round(ref_m.referral_rate, 6),
        "referral_rate_pct": round(ref_m.referral_rate_pct, 2),
        "referred_count": int(ref_m.referred_count),
        "referral_fraction": ref_m.referral_fraction,
        "ppv": round(ref_m.ppv, 6) if np.isfinite(ref_m.ppv) else float("nan"),
        "npv": round(ref_m.npv, 6) if np.isfinite(ref_m.npv) else float("nan"),
        "multiclass_nv_specificity": round(mc_nv_spec, 6) if np.isfinite(mc_nv_spec) else float("nan"),
        "multiclass_nv_pred_mel_fpr": round(mc_nv_mel_fpr, 6) if np.isfinite(mc_nv_mel_fpr) else float("nan"),
        "multiclass_nv_pred_malignant_fpr": round(mc_nv_mal_fpr, 6) if np.isfinite(mc_nv_mal_fpr) else float("nan"),
        "referral_nv_specificity": round(ref_nv_spec, 6) if np.isfinite(ref_nv_spec) else float("nan"),
        "referral_nv_fpr": round(ref_nv_fpr, 6) if np.isfinite(ref_nv_fpr) else float("nan"),
        "threshold_tau_star": round(float(tau_star), 6),
    }


def _validate_slice_audit_inputs(
    test_df: pd.DataFrame,
    y_true: NDArray[np.integer[Any]] | Sequence[int],
    probs: NDArray[np.floating[Any]],
    *,
    tau_star: float,
    cluster_ids: Sequence[str] | NDArray[np.str_] | pd.Series | None,
) -> tuple[pd.DataFrame, NDArray[np.int64], NDArray[np.float64], NDArray[np.str_], float]:
    required_cols = {"image", "lesion_id", "age_approx", "sex", "anatom_site_general"}
    missing_cols = sorted(required_cols - set(test_df.columns))
    if missing_cols:
        raise ValueError(f"test_df missing required metadata columns for slice audit: {missing_cols}")
    if test_df.empty:
        raise ValueError("test_df cannot be empty for slice audit.")

    y_arr, probs_arr = validate_multiclass_inputs(y_true, probs, class_names=CLASS_NAMES)
    if len(test_df) != len(y_arr):
        raise ValueError(f"test_df row count ({len(test_df)}) does not match y_true length ({len(y_arr)}).")

    tau = float(tau_star)
    if not np.isfinite(tau) or tau <= 0.0 or tau >= 1.0:
        raise ValueError(f"tau_star must lie strictly in (0, 1), got {tau_star}.")

    work_df = test_df.reset_index(drop=True)
    clusters = (
        validate_cluster_ids(cluster_ids, len(y_arr)) if cluster_ids is not None else build_cluster_ids_from_df(work_df)
    )
    return work_df, y_arr, probs_arr, clusters, tau


def compute_palms_soles_nv_audit(
    test_df: pd.DataFrame,
    y_true: NDArray[np.integer[Any]] | Sequence[int],
    probs: NDArray[np.floating[Any]],
    *,
    tau_star: float,
    cluster_ids: Sequence[str] | NDArray[np.str_] | pd.Series | None = None,
) -> pd.DataFrame:
    """Audit true NV specificity and FPR at palms/soles broken down by hospital source."""
    work_df, y_arr, probs_arr, clusters, tau = _validate_slice_audit_inputs(
        test_df,
        y_true,
        probs,
        tau_star=tau_star,
        cluster_ids=cluster_ids,
    )

    sources = infer_hospital_source(work_df).to_numpy(dtype=str)
    sites = map_anatomical_site_group(work_df["anatom_site_general"]).to_numpy(dtype=str)
    nv_palms_mask = (sites == "palms/soles") & (y_arr == CLASS_TO_IDX["NV"])

    rows: list[dict[str, Any]] = []
    for source_label in ("ALL", *SOURCE_ORDER):
        mask = nv_palms_mask if source_label == "ALL" else (nv_palms_mask & (sources == source_label))
        rows.append(
            _compute_slice_row(
                "palms_soles_nv_by_source",
                source_label,
                y_arr[mask],
                probs_arr[mask],
                clusters[mask],
                tau_star=tau,
            )
        )
    return pd.DataFrame(rows, columns=list(SLICE_METRICS_COLUMNS))


def run_slice_audit(
    test_df: pd.DataFrame,
    y_true: NDArray[np.integer[Any]] | Sequence[int],
    probs: NDArray[np.floating[Any]],
    *,
    tau_star: float,
    cluster_ids: Sequence[str] | NDArray[np.str_] | pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute stratified test metrics across source, anatomical site, age, sex, and palms/soles NV."""
    work_df, y_arr, probs_arr, clusters, tau = _validate_slice_audit_inputs(
        test_df,
        y_true,
        probs,
        tau_star=tau_star,
        cluster_ids=cluster_ids,
    )

    # Derive evaluation-only grouping strata; these columns never enter model features X.
    sources = infer_hospital_source(work_df).to_numpy(dtype=str)
    sites = map_anatomical_site_group(work_df["anatom_site_general"]).to_numpy(dtype=str)
    age_groups = map_age_group(work_df["age_approx"]).to_numpy(dtype=str)
    sex_groups = map_sex_group(work_df["sex"]).to_numpy(dtype=str)

    rows: list[dict[str, Any]] = [
        _compute_slice_row("overall", "all_test", y_arr, probs_arr, clusters, tau_star=tau),
    ]

    dimension_specs: tuple[tuple[str, NDArray[np.str_], tuple[str, ...]], ...] = (
        ("hospital_source", sources, SOURCE_ORDER),
        ("anatomical_site", sites, ANATOMICAL_SITE_ORDER),
        ("age_group", age_groups, AGE_GROUP_ORDER),
        ("sex", sex_groups, SEX_GROUP_ORDER),
    )
    for dim_name, values_arr, ordered_levels in dimension_specs:
        for level in ordered_levels:
            mask = values_arr == level
            rows.append(
                _compute_slice_row(
                    dim_name,
                    level,
                    y_arr[mask],
                    probs_arr[mask],
                    clusters[mask],
                    tau_star=tau,
                )
            )

    palms_nv_df = compute_palms_soles_nv_audit(
        work_df,
        y_arr,
        probs_arr,
        tau_star=tau,
        cluster_ids=clusters,
    )
    combined_df = pd.concat(
        [pd.DataFrame(rows, columns=list(SLICE_METRICS_COLUMNS)), palms_nv_df],
        ignore_index=True,
    )
    return combined_df, palms_nv_df


def evaluate_locked_test_slices(
    *,
    test_logits_path: Path = DEFAULT_TEST_LOGITS_PATH,
    calibration_temp_path: Path = DEFAULT_CALIBRATION_TEMP_PATH,
    referral_config_path: Path = DEFAULT_REFERRAL_CONFIG_PATH,
    labels_path: Path = LABELS_CSV_PATH,
    output_csv_path: Path | None = DEFAULT_SLICE_METRICS_CSV_PATH,
    expected_splits: Mapping[str, int] | None = EXPECTED_SPLIT_COUNTS,
    seed: int = DEFAULT_SEED,
) -> SliceAuditReport:
    """Enforce val-lock gates and compute stratified test slice metrics from cached test logits."""
    t_start = time.perf_counter()
    seed_everything(seed)

    # Gate 1: Require val-locked referral_config.json before touching test logits.
    referral_config = load_referral_config(referral_config_path)
    tau_star = float(referral_config["tau_star"])
    min_sensitivity = float(referral_config["min_sensitivity"])

    # Gate 2: Require calibration_temp.json matching the temperature locked in referral_config.json.
    cal_temp = load_calibration_temp_json(calibration_temp_path)
    temperature = float(cal_temp["temperature"])
    if not np.isclose(temperature, float(referral_config["temperature"]), rtol=1e-4, atol=1e-5):
        raise ValueError(
            f"Temperature mismatch between {calibration_temp_path} ({temperature}) "
            f"and {referral_config_path} ({referral_config['temperature']})."
        )
    model_id = str(referral_config.get("model_id") or cal_temp.get("model_id") or "")

    # Gate 3: Enforce zero cross-split leakage and singleton-safe cluster IDs on labels.csv.
    labels_df = load_verified_labels(labels_path=labels_path, expected_splits=expected_splits)
    test_df = labels_df.loc[labels_df["split"] == "test"].reset_index(drop=True)
    if test_df.empty:
        raise ValueError(f"No rows with split == 'test' found in {labels_path}.")

    expected_test_ids = test_df["image"].astype(str).str.strip().to_numpy(dtype=str)
    expected_test_labels = test_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    test_clusters = build_cluster_ids_from_df(test_df)

    # Gate 4: Validate test_logits.npz alignment and apply val-fitted Temperature Scaling T*.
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

    slice_df, palms_nv_df = run_slice_audit(
        test_df,
        y_test,
        test_probs,
        tau_star=tau_star,
        cluster_ids=test_clusters,
    )

    saved_path: Path | None = None
    if output_csv_path is not None:
        saved_path = save_csv_atomically(slice_df, Path(output_csv_path))

    runtime_sec = time.perf_counter() - t_start
    return SliceAuditReport(
        model_id=model_id,
        temperature=temperature,
        tau_star=tau_star,
        min_sensitivity=min_sensitivity,
        n_test_images=len(test_df),
        n_test_lesions=int(len(set(test_clusters.tolist()))),
        slice_metrics=slice_df,
        palms_soles_nv_audit=palms_nv_df,
        output_csv_path=saved_path,
        runtime_sec=runtime_sec,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for stratified test-set slice evaluation."""
    parser = argparse.ArgumentParser(
        description="Run stratified test slice evaluation (source, site, age, sex) using locked artifacts."
    )
    parser.add_argument("--test-logits", type=Path, default=DEFAULT_TEST_LOGITS_PATH)
    parser.add_argument("--calibration-temp", type=Path, default=DEFAULT_CALIBRATION_TEMP_PATH)
    parser.add_argument("--referral-config", type=Path, default=DEFAULT_REFERRAL_CONFIG_PATH)
    parser.add_argument("--labels-csv", type=Path, default=LABELS_CSV_PATH)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_SLICE_METRICS_CSV_PATH)
    parser.add_argument(
        "--allow-custom-splits",
        action="store_true",
        help="Skip fixed 20308/2448/2575 split count enforcement for synthetic or subset CSVs.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for locked stratified test-set slice auditing."""
    args = parse_args(argv)
    expected_splits = None if args.allow_custom_splits else EXPECTED_SPLIT_COUNTS
    report = evaluate_locked_test_slices(
        test_logits_path=args.test_logits,
        calibration_temp_path=args.calibration_temp,
        referral_config_path=args.referral_config,
        labels_path=args.labels_csv,
        output_csv_path=args.output_csv,
        expected_splits=expected_splits,
        seed=args.seed,
    )

    display_cols = [
        "slice_dimension",
        "slice_value",
        "n_images",
        "n_lesions",
        "balanced_accuracy",
        "macro_f1",
        "malignant_sensitivity",
        "mel_sensitivity",
        "specificity",
        "referral_fraction",
        "multiclass_nv_specificity",
        "referral_nv_fpr",
    ]
    print(report.slice_metrics[display_cols].to_string(index=False))
    if report.output_csv_path is not None:
        logger.info(
            "Saved stratified slice audit (%d rows, %.2fs) -> %s",
            len(report.slice_metrics),
            report.runtime_sec,
            format_display_path(report.output_csv_path),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Reusable decision-oriented EDA analytics, statistical tests, and UMAP helpers."""

from __future__ import annotations

import importlib
import inspect
import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import cv2
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from PIL import Image
from scipy import stats

from src.config import (
    BENIGN_CLASSES,
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_SEED,
    EMBEDDINGS_DIR,
    ISIC320_EMBEDDINGS_DIR,
    LABELS_COLUMNS,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    RAW_DATASET_FORMAT_ISIC_320,
    RAW_IMAGE_SIZE,
    REFERRAL_CLASSES,
    SPLIT_NAMES,
)
from src.data.leakage_check import assign_cluster_ids, normalize_optional_lesion_ids
from src.data.sampling import stratified_train_sample_indices as stratified_train_sample_indices
from src.utils import (
    format_logical_relative_path,
    is_link_or_junction,
    is_trusted_worktree_raw_link,
    resolve_relative_path,
)

ENV_RAW_DIR: Final[str] = "SKIN_LESION_RAW_DIR"
ENV_EMBEDDINGS_DIR: Final[str] = "SKIN_LESION_EMBEDDINGS_DIR"

SOURCE_ORDER: Final[tuple[str, ...]] = ("HAM", "BCN", "MSK", "Unknown_Source")
DEFAULT_UMAP_BACKBONE_PRIORITY: Final[tuple[str, ...]] = (
    "efficientnet_b0",
    "convnext_tiny",
    "mobilenetv3_large_100",
    "mobilenetv3_large",
)
H2_REQUIRED_KEYS: Final[frozenset[str]] = frozenset({"embeddings", "image_ids", "labels"})

MASK_EXTREME_LOW: Final[float] = 0.02
MASK_FALLBACK_LOW: Final[float] = 0.03
MASK_EXTREME_HIGH: Final[float] = 0.90
MASK_FALLBACK_HIGH: Final[float] = 0.92

# Transparent pixel proxy thresholds (never treated as clinical hair or quality ground truth).
DARK_BORDER_GRAY_THRESHOLD: Final[int] = 35
DARK_BORDER_MAX_RGB_MARGIN: Final[int] = 10
FRAME_BORDER_WIDTH_PX: Final[int] = 8
BLACKHAT_KERNEL_SIZE: Final[int] = 17
BLACKHAT_RESPONSE_THRESHOLD: Final[int] = 10
DARK_PIXEL_THRESHOLD: Final[int] = 30
BRIGHT_CLIP_THRESHOLD: Final[int] = 245

IMAGE_PROXY_COLUMNS: Final[tuple[str, ...]] = (
    "dark_border_proxy_pct",
    "frame_border_dark_pct",
    "thin_dark_line_proxy_pct",
    "blackhat_mean",
    "brightness_mean",
    "dark_pixel_pct",
    "bright_clip_pct",
    "contrast_rms",
    "dynamic_range_p95_p05",
    "sharpness_laplacian_var",
    "r_mean",
    "g_mean",
    "b_mean",
    "rg_diff",
    "sat_mean",
)


@dataclass(frozen=True)
class UmapEmbeddingBundle:
    """Train-only dual UMAP coordinates and original-space neighborhood diagnostics."""

    backbone: str
    cache_filename: str
    sample_df: pd.DataFrame
    coords: NDArray[np.float32]
    embedding_dim: int
    n_neighbors: int
    min_dist: float
    metric: str
    knn_purity_label_orig: float
    knn_purity_source_orig: float
    chance_purity_label: float
    chance_purity_source: float
    class_knn_pct: pd.DataFrame
    source_knn_pct: pd.DataFrame
    dataset_format: str = "unverified"
    image_size: tuple[int, int] | None = None
    source_sample_mode: str = "full_train_cache"


def resolve_isic320_embeddings_dir(embeddings_dir: Path | None = None) -> Path:
    """Resolve the dedicated ISIC 320 frozen embedding directory without touching legacy 224 caches."""
    return _resolve_optional_dir(embeddings_dir, ENV_EMBEDDINGS_DIR, ISIC320_EMBEDDINGS_DIR)


def resolve_eda_paths(
    raw_dir: Path | None = None,
    embeddings_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Resolve raw data and frozen embedding directories with optional environment overrides."""
    resolved_raw = _resolve_optional_dir(raw_dir, ENV_RAW_DIR, RAW_DATA_DIR)
    # Fail closed if default worktree data/raw is a link pointing outside its paired main repo data/raw.
    if (
        raw_dir is None
        and not os.environ.get(ENV_RAW_DIR, "").strip()
        and is_link_or_junction(resolved_raw)
        and not is_trusted_worktree_raw_link(resolved_raw, root=PROJECT_ROOT)
    ):
        raise ValueError("Refusing untrusted data/raw link outside the paired main repository.")
    resolved_emb = _resolve_optional_dir(embeddings_dir, ENV_EMBEDDINGS_DIR, EMBEDDINGS_DIR)
    return resolved_raw, resolved_emb


def _resolve_optional_dir(explicit: Path | None, env_var: str, default: Path) -> Path:
    if explicit is not None:
        return Path(explicit)
    override = os.environ.get(env_var, "").strip()
    if override:
        return Path(override)
    return default


def describe_data_location(path: Path, env_var: str, root: Path = PROJECT_ROOT) -> str:
    """Return a repo-relative label or non-sensitive env alias without exposing host paths."""
    rel = format_logical_relative_path(path, root=root)
    if rel is not None:
        return rel
    return f"<{env_var}>/{path.name}"


def _require_columns(df: pd.DataFrame, columns: Sequence[str], context: str) -> None:
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"{context}: missing required columns {missing}")
    if df.empty:
        raise ValueError(f"{context}: DataFrame must not be empty.")


def build_missingness_table(df: pd.DataFrame) -> pd.DataFrame:
    """Audit missing value counts, percentages, and cardinalities across label columns."""
    if df.empty:
        raise ValueError("build_missingness_table: DataFrame must not be empty.")

    target_columns = [col for col in LABELS_COLUMNS if col in df.columns]
    if not target_columns:
        target_columns = list(df.columns)

    n_rows = len(df)
    records: list[dict[str, Any]] = []
    for col in target_columns:
        series = df[col]
        if series.dtype == object or pd.api.types.is_string_dtype(series):
            cleaned = series.where(series.notna(), pd.NA)
            non_null_mask = cleaned.notna()
            if non_null_mask.any():
                stripped = cleaned.loc[non_null_mask].astype(str).str.strip()
                cleaned = cleaned.astype(object)
                cleaned.loc[non_null_mask] = stripped.where(stripped != "", pd.NA).to_numpy()
        else:
            cleaned = series

        missing_count = int(cleaned.isna().sum())
        non_null_count = n_rows - missing_count
        records.append(
            {
                "column": col,
                "missing_count": missing_count,
                "missing_pct": round((missing_count / n_rows) * 100.0, 2),
                "non_null_count": non_null_count,
                "n_unique": int(cleaned.nunique(dropna=True)),
            }
        )

    return pd.DataFrame(records)


def summarize_age_quality(df: pd.DataFrame) -> dict[str, Any]:
    """Compute distribution, 5-year step integrity, and boundary outlier counts for age_approx."""
    _require_columns(df, ("age_approx",), "summarize_age_quality")
    age = pd.to_numeric(df["age_approx"], errors="coerce")
    valid = age.dropna()
    n_rows = len(df)
    missing_count = int(age.isna().sum())

    if valid.empty:
        raise ValueError("summarize_age_quality: age_approx has no valid numeric values.")

    q25 = float(valid.quantile(0.25))
    q75 = float(valid.quantile(0.75))
    is_step_5 = bool(np.all(np.isclose(np.mod(valid.to_numpy(dtype=np.float64), 5.0), 0.0)))

    return {
        "total_rows": n_rows,
        "valid_count": int(len(valid)),
        "missing_count": missing_count,
        "missing_pct": round((missing_count / n_rows) * 100.0, 2),
        "min": float(valid.min()),
        "max": float(valid.max()),
        "median": float(valid.median()),
        "mean": round(float(valid.mean()), 2),
        "std": round(float(valid.std(ddof=1)), 2) if len(valid) > 1 else 0.0,
        "q25": q25,
        "q75": q75,
        "iqr": q75 - q25,
        "count_zero": int((valid == 0).sum()),
        "count_gt_85": int((valid > 85).sum()),
        "count_85": int((valid == 85).sum()),
        "is_multiple_of_5": is_step_5,
        "unique_values": [float(v) for v in sorted(valid.unique().tolist())],
    }


def summarize_lesion_multiplicity(df: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """Quantify multi-image lesion repetition and singleton clusters without merging missing IDs."""
    _require_columns(df, ("image", "lesion_id"), "summarize_lesion_multiplicity")

    lesions = normalize_optional_lesion_ids(df["lesion_id"])
    clusters = assign_cluster_ids(df)
    n_rows = len(df)
    known = lesions.dropna().astype(str)
    missing_count = int(lesions.isna().sum())

    counts = known.value_counts()
    multi = counts[counts >= 2]
    single = counts[counts == 1]

    buckets = [
        ("1", counts == 1),
        ("2", counts == 2),
        ("3", counts == 3),
        ("4-5", (counts >= 4) & (counts <= 5)),
        ("6-10", (counts >= 6) & (counts <= 10)),
        ("11+", counts >= 11),
    ]
    bucket_rows: list[dict[str, Any]] = []
    for label, mask in buckets:
        n_lesions = int(mask.sum())
        n_images = int(counts.loc[mask].sum())
        bucket_rows.append(
            {
                "images_per_lesion_bin": label,
                "lesion_count": n_lesions,
                "image_count": n_images,
                "share_of_all_images_pct": round((n_images / n_rows) * 100.0, 2),
            }
        )

    summary = {
        "total_images": n_rows,
        "known_lesion_images": int(len(known)),
        "missing_lesion_images": missing_count,
        "missing_lesion_pct": round((missing_count / n_rows) * 100.0, 2),
        "unique_known_lesions": int(len(counts)),
        "total_clusters": int(clusters.nunique()),
        "single_image_known_lesions": int(len(single)),
        "multi_image_lesions": int(len(multi)),
        "multi_image_total_images": int(multi.sum()),
        "multi_image_pct": round((int(multi.sum()) / n_rows) * 100.0, 2),
        "max_images_per_lesion": int(counts.max()) if not counts.empty else 0,
        "top_lesion_id": str(counts.index[0]) if not counts.empty else "",
        "median_images_per_known_lesion": float(counts.median()) if not counts.empty else 0.0,
        "mean_images_per_known_lesion": round(float(counts.mean()), 2) if not counts.empty else 0.0,
    }
    return summary, pd.DataFrame(bucket_rows)


def build_class_distribution_table(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize 8-class image counts, split breakdown, cluster counts, and imbalance ratios."""
    _require_columns(df, ("image", "label", "split", "lesion_id"), "build_class_distribution_table")
    clusters = df["cluster_id"] if "cluster_id" in df.columns else assign_cluster_ids(df)
    n_rows = len(df)
    total_counts = df["label"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    nonzero_counts = total_counts[total_counts > 0]
    min_positive = int(nonzero_counts.min()) if not nonzero_counts.empty else 1

    split_ct = pd.crosstab(df["label"], df["split"]).reindex(index=CLASS_NAMES, columns=SPLIT_NAMES, fill_value=0)
    cluster_counts = (
        pd.DataFrame({"label": df["label"], "cluster_id": clusters})
        .groupby("label")["cluster_id"]
        .nunique()
        .reindex(CLASS_NAMES, fill_value=0)
    )

    records: list[dict[str, Any]] = []
    for cls in CLASS_NAMES:
        cnt = int(total_counts[cls])
        group = "Referral" if cls in REFERRAL_CLASSES else "Benign"
        records.append(
            {
                "label": cls,
                "clinical_group": group,
                "total_count": cnt,
                "total_pct": round((cnt / n_rows) * 100.0, 2),
                "train_count": int(split_ct.loc[cls, "train"]),
                "val_count": int(split_ct.loc[cls, "val"]),
                "test_count": int(split_ct.loc[cls, "test"]),
                "unique_clusters": int(cluster_counts[cls]),
                "imbalance_vs_min": round(cnt / min_positive, 2),
            }
        )
    return pd.DataFrame(records)


def summarize_referral_balance(df: pd.DataFrame) -> dict[str, Any]:
    """Compute binary referral-versus-benign balance and majority-to-minority class ratio."""
    _require_columns(df, ("label",), "summarize_referral_balance")
    n_rows = len(df)
    referral_count = int(df["label"].isin(REFERRAL_CLASSES).sum())
    benign_count = int(df["label"].isin(BENIGN_CLASSES).sum())
    counts = df["label"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    positive = counts[counts > 0]
    max_cls = str(positive.idxmax())
    min_cls = str(positive.idxmin())
    return {
        "total_images": n_rows,
        "referral_count": referral_count,
        "referral_pct": round((referral_count / n_rows) * 100.0, 2),
        "benign_count": benign_count,
        "benign_pct": round((benign_count / n_rows) * 100.0, 2),
        "majority_class": max_cls,
        "majority_count": int(positive[max_cls]),
        "minority_class": min_cls,
        "minority_count": int(positive[min_cls]),
        "max_min_ratio": round(float(positive[max_cls] / positive[min_cls]), 2),
    }


def infer_hospital_source(df: pd.DataFrame) -> pd.Series:
    """Extract hospital prefix (HAM, BCN, MSK, Unknown_Source) for EDA and domain audits only."""
    # Source prefixes are strictly forbidden in model feature matrix X.
    _require_columns(df, ("lesion_id", "image"), "infer_hospital_source")
    lesion_upper = normalize_optional_lesion_ids(df["lesion_id"]).fillna("").astype(str).str.upper()
    image_upper = df["image"].fillna("").astype(str).str.strip().str.upper()

    prefixes = ("HAM", "BCN", "MSK")
    source = pd.Series("Unknown_Source", index=df.index, dtype="object", name="source")
    for prefix in prefixes:
        source = source.where(~lesion_upper.str.startswith(prefix), prefix)
    for prefix in prefixes:
        unresolved = source == "Unknown_Source"
        source = source.where(~(unresolved & image_upper.str.startswith(prefix)), prefix)
    return source


def build_split_label_crosstab(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build split-by-label count and row-percentage tables ordered by SPLIT_NAMES and CLASS_NAMES."""
    _require_columns(df, ("split", "label"), "build_split_label_crosstab")
    counts = pd.crosstab(df["split"], df["label"]).reindex(index=SPLIT_NAMES, columns=CLASS_NAMES, fill_value=0)
    row_totals = counts.sum(axis=1).replace(0, np.nan)
    row_pct = counts.div(row_totals, axis=0).fillna(0.0) * 100.0
    return counts, row_pct.round(2)


def build_source_label_crosstab(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build hospital-source-by-label count, row-percentage, and column-percentage tables."""
    _require_columns(df, ("label", "lesion_id", "image"), "build_source_label_crosstab")
    sources = df["source"] if "source" in df.columns else infer_hospital_source(df)
    counts = pd.crosstab(sources, df["label"]).reindex(index=SOURCE_ORDER, columns=CLASS_NAMES, fill_value=0)
    row_pct = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0) * 100.0
    col_pct = counts.div(counts.sum(axis=0).replace(0, np.nan), axis=1).fillna(0.0) * 100.0
    return counts, row_pct.round(2), col_pct.round(2)


def build_split_source_label_table(df: pd.DataFrame) -> pd.DataFrame:
    """Build a (split, source) x label cross-tabulation with row totals."""
    _require_columns(df, ("split", "label", "lesion_id", "image"), "build_split_source_label_table")
    sources = df["source"] if "source" in df.columns else infer_hospital_source(df)
    table = pd.crosstab([df["split"], sources], df["label"])
    full_index = pd.MultiIndex.from_product([SPLIT_NAMES, SOURCE_ORDER], names=["split", "source"])
    table = table.reindex(index=full_index, columns=CLASS_NAMES, fill_value=0)
    table["Total"] = table.sum(axis=1)
    return table


def compute_cramers_v(contingency: pd.DataFrame) -> dict[str, float | int]:
    """Compute Pearson chi-square, exact p-value, standard Cramer's V, and Bergsma-corrected V."""
    if contingency.empty:
        raise ValueError("compute_cramers_v: contingency table must not be empty.")
    matrix = contingency.to_numpy(dtype=np.float64)
    if np.any(matrix < 0) or not np.isfinite(matrix).all():
        raise ValueError("compute_cramers_v: contingency table must contain finite non-negative counts.")

    non_zero_rows = matrix.sum(axis=1) > 0
    non_zero_cols = matrix.sum(axis=0) > 0
    reduced = matrix[np.ix_(non_zero_rows, non_zero_cols)]
    n_rows, n_cols = reduced.shape
    if n_rows < 2 or n_cols < 2:
        raise ValueError(f"compute_cramers_v: need at least 2x2 non-zero cells, got {reduced.shape}.")

    chi2_raw, p_raw, dof_raw, _ = stats.chi2_contingency(reduced, correction=False)
    chi2 = float(chi2_raw)
    p_value = float(p_raw)
    dof = int(dof_raw)
    n_obs = float(reduced.sum())
    min_dim = min(n_rows - 1, n_cols - 1)
    cramers_v = float(np.sqrt(chi2 / (n_obs * min_dim)))

    # Bergsma (2013) finite-sample bias correction prevents inflation on large sparse tables.
    phi2 = chi2 / n_obs
    phi2_corr = max(0.0, phi2 - ((n_cols - 1) * (n_rows - 1)) / max(n_obs - 1.0, 1.0))
    r_corr = n_rows - ((n_rows - 1) ** 2) / max(n_obs - 1.0, 1.0)
    c_corr = n_cols - ((n_cols - 1) ** 2) / max(n_obs - 1.0, 1.0)
    denom = min(r_corr - 1.0, c_corr - 1.0)
    cramers_v_corr = float(np.sqrt(phi2_corr / denom)) if denom > 0 else 0.0

    return {
        "n_obs": int(round(n_obs)),
        "chi2": round(chi2, 4),
        "dof": dof,
        "p_value": p_value,
        "cramers_v": round(cramers_v, 4),
        "cramers_v_corrected": round(cramers_v_corr, 4),
    }


def compute_age_kruskal_wallis(df: pd.DataFrame) -> tuple[dict[str, float | int], pd.DataFrame]:
    """Run Kruskal-Wallis H-test of age_approx across classes with epsilon-squared effect size."""
    _require_columns(df, ("label", "age_approx"), "compute_age_kruskal_wallis")
    work = pd.DataFrame(
        {
            "label": df["label"],
            "age_approx": pd.to_numeric(df["age_approx"], errors="coerce"),
        }
    )

    groups: list[NDArray[np.float64]] = []
    present_classes: list[str] = []
    summary_rows: list[dict[str, Any]] = []
    for cls in CLASS_NAMES:
        cls_age = work.loc[work["label"] == cls, "age_approx"]
        valid = cls_age.dropna()
        n_total = int(len(cls_age))
        n_miss = int(cls_age.isna().sum())
        if not valid.empty:
            groups.append(valid.to_numpy(dtype=np.float64))
            present_classes.append(cls)
            q25 = float(valid.quantile(0.25))
            q75 = float(valid.quantile(0.75))
            summary_rows.append(
                {
                    "label": cls,
                    "n_valid": int(len(valid)),
                    "missing_count": n_miss,
                    "missing_pct": round((n_miss / n_total) * 100.0, 2) if n_total else 0.0,
                    "median": float(valid.median()),
                    "q25": q25,
                    "q75": q75,
                    "iqr": q75 - q25,
                    "mean": round(float(valid.mean()), 2),
                    "std": round(float(valid.std(ddof=1)), 2) if len(valid) > 1 else 0.0,
                }
            )
        else:
            summary_rows.append(
                {
                    "label": cls,
                    "n_valid": 0,
                    "missing_count": n_miss,
                    "missing_pct": round((n_miss / n_total) * 100.0, 2) if n_total else 0.0,
                    "median": np.nan,
                    "q25": np.nan,
                    "q75": np.nan,
                    "iqr": np.nan,
                    "mean": np.nan,
                    "std": np.nan,
                }
            )

    if len(groups) < 2:
        raise ValueError("compute_age_kruskal_wallis: at least two classes with valid ages are required.")

    h_raw, p_raw = stats.kruskal(*groups)
    h_stat = float(h_raw)
    p_value = float(p_raw)
    n_obs = sum(len(g) for g in groups)
    n_groups = len(present_classes)
    epsilon_sq = (h_stat - n_groups + 1.0) / max(n_obs - n_groups, 1)

    result: dict[str, float | int] = {
        "n_obs": n_obs,
        "n_groups": n_groups,
        "dof": n_groups - 1,
        "h_statistic": round(h_stat, 4),
        "p_value": p_value,
        "epsilon_squared": round(float(max(0.0, epsilon_sq)), 4),
    }
    return result, pd.DataFrame(summary_rows)


def build_site_label_tables(
    df: pd.DataFrame,
    *,
    include_unknown: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build anatom_site_general x label counts and row-normalized percentages sorted by MEL rate."""
    _require_columns(df, ("anatom_site_general", "label"), "build_site_label_tables")
    sites = df["anatom_site_general"].where(df["anatom_site_general"].notna(), pd.NA)
    non_null = sites.notna()
    if non_null.any():
        stripped = sites.loc[non_null].astype(str).str.strip()
        sites = sites.astype(object)
        sites.loc[non_null] = stripped.where(stripped != "", pd.NA).to_numpy()

    if include_unknown:
        site_series = sites.fillna("unknown").astype(str)
        label_series = df["label"]
    else:
        keep_mask = sites.notna()
        site_series = sites.loc[keep_mask].astype(str)
        label_series = df.loc[keep_mask, "label"]

    counts = pd.crosstab(site_series, label_series).reindex(columns=CLASS_NAMES, fill_value=0)
    row_pct = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0) * 100.0
    order = row_pct.sort_values(by=["MEL", "BCC"], ascending=False).index
    return counts.loc[order], row_pct.loc[order].round(2)


def summarize_age_group_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate clinical age bands (<30, 30-49, 50-64, >=65, unknown) against referral and class rates."""
    _require_columns(df, ("age_approx", "label"), "summarize_age_group_rates")
    age = pd.to_numeric(df["age_approx"], errors="coerce")
    band = pd.Series("unknown", index=df.index, dtype="object", name="age_band")
    band = band.where(age.isna(), ">=65")
    band = band.where(~((age >= 50) & (age < 65)), "50-64")
    band = band.where(~((age >= 30) & (age < 50)), "30-49")
    band = band.where(~(age < 30), "<30")

    band_order = ("<30", "30-49", "50-64", ">=65", "unknown")
    ct = pd.crosstab(band, df["label"]).reindex(index=band_order, columns=CLASS_NAMES, fill_value=0)
    totals = ct.sum(axis=1)
    referral_cols = [c for c in REFERRAL_CLASSES if c in ct.columns]

    out = pd.DataFrame(index=ct.index)
    out["n_images"] = totals.astype(int)
    out["referral_pct"] = (ct[referral_cols].sum(axis=1) / totals.replace(0, np.nan) * 100.0).fillna(0.0).round(2)
    for cls in CLASS_NAMES:
        out[f"{cls}_pct"] = (ct[cls] / totals.replace(0, np.nan) * 100.0).fillna(0.0).round(2)
    return out


def _compute_single_mask_ratio(mask_path: Path) -> float:
    with Image.open(mask_path) as img:
        arr = np.asarray(img.convert("L"), dtype=np.uint8)
    if arr.size == 0:
        raise ValueError(f"Empty mask image: {mask_path.name}")
    return float((arr > 0).mean())


def compute_mask_area_ratios(
    df: pd.DataFrame,
    raw_dir: Path,
    *,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Measure foreground white-pixel ratio for every mask safely inside raw_dir."""
    _require_columns(df, ("image", "label", "split", "mask_path"), "compute_mask_area_ratios")
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")

    mask_paths: list[Path] = []
    for raw_rel in df["mask_path"].tolist():
        if pd.isna(raw_rel):
            raise ValueError("compute_mask_area_ratios: found missing mask_path entry.")
        resolved = resolve_relative_path(str(raw_rel).strip(), root=raw_dir)
        if not resolved.is_file():
            raise FileNotFoundError(f"Missing mask file: {resolved.name}")
        mask_paths.append(resolved)

    if max_workers == 1 or len(mask_paths) <= 16:
        ratios = [_compute_single_mask_ratio(path) for path in mask_paths]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            ratios = list(executor.map(_compute_single_mask_ratio, mask_paths))

    ratio_arr = np.asarray(ratios, dtype=np.float32)
    sources = df["source"] if "source" in df.columns else infer_hospital_source(df)

    return pd.DataFrame(
        {
            "image": df["image"].astype(str).to_numpy(),
            "label": df["label"].astype(str).to_numpy(),
            "split": df["split"].astype(str).to_numpy(),
            "source": sources.astype(str).to_numpy(),
            "mask_area_ratio": ratio_arr,
            "mask_area_pct": (ratio_arr * 100.0).astype(np.float32),
            "is_lt_2pct": ratio_arr < MASK_EXTREME_LOW,
            "is_lt_3pct": ratio_arr < MASK_FALLBACK_LOW,
            "is_gt_90pct": ratio_arr > MASK_EXTREME_HIGH,
            "is_gt_92pct": ratio_arr > MASK_FALLBACK_HIGH,
            "triggers_roi_fallback": (ratio_arr < MASK_FALLBACK_LOW) | (ratio_arr > MASK_FALLBACK_HIGH),
        }
    )


def summarize_mask_audit(mask_df: pd.DataFrame) -> tuple[dict[str, float | int], pd.DataFrame]:
    """Summarize mask foreground coverage percentiles and ROI fallback rates overall and by class."""
    _require_columns(mask_df, ("label", "mask_area_ratio"), "summarize_mask_audit")
    ratios = mask_df["mask_area_ratio"].to_numpy(dtype=np.float64)
    n_rows = len(ratios)

    lt_2 = int((ratios < MASK_EXTREME_LOW).sum())
    lt_3 = int((ratios < MASK_FALLBACK_LOW).sum())
    gt_90 = int((ratios > MASK_EXTREME_HIGH).sum())
    gt_92 = int((ratios > MASK_FALLBACK_HIGH).sum())
    extreme = int(((ratios < MASK_EXTREME_LOW) | (ratios > MASK_EXTREME_HIGH)).sum())
    fallback = int(((ratios < MASK_FALLBACK_LOW) | (ratios > MASK_FALLBACK_HIGH)).sum())
    pcts = np.percentile(ratios * 100.0, [1, 5, 25, 50, 75, 95, 99])

    overall: dict[str, float | int] = {
        "total_masks": n_rows,
        "p01_pct": round(float(pcts[0]), 2),
        "p05_pct": round(float(pcts[1]), 2),
        "q25_pct": round(float(pcts[2]), 2),
        "median_pct": round(float(pcts[3]), 2),
        "q75_pct": round(float(pcts[4]), 2),
        "p95_pct": round(float(pcts[5]), 2),
        "p99_pct": round(float(pcts[6]), 2),
        "mean_pct": round(float(ratios.mean() * 100.0), 2),
        "lt_2pct_count": lt_2,
        "lt_2pct_pct": round((lt_2 / n_rows) * 100.0, 2),
        "lt_3pct_count": lt_3,
        "lt_3pct_pct": round((lt_3 / n_rows) * 100.0, 2),
        "gt_90pct_count": gt_90,
        "gt_90pct_pct": round((gt_90 / n_rows) * 100.0, 2),
        "gt_92pct_count": gt_92,
        "gt_92pct_pct": round((gt_92 / n_rows) * 100.0, 2),
        "extreme_lt2_or_gt90_count": extreme,
        "extreme_lt2_or_gt90_pct": round((extreme / n_rows) * 100.0, 2),
        "fallback_lt3_or_gt92_count": fallback,
        "fallback_lt3_or_gt92_pct": round((fallback / n_rows) * 100.0, 2),
    }

    by_class_rows: list[dict[str, Any]] = []
    for cls in CLASS_NAMES:
        cls_ratios = mask_df.loc[mask_df["label"] == cls, "mask_area_ratio"].to_numpy(dtype=np.float64)
        n_cls = len(cls_ratios)
        if n_cls == 0:
            by_class_rows.append(
                {
                    "label": cls,
                    "n_masks": 0,
                    "median_pct": 0.0,
                    "lt_3pct_pct": 0.0,
                    "gt_92pct_pct": 0.0,
                    "fallback_pct": 0.0,
                }
            )
            continue
        cls_lt3 = float((cls_ratios < MASK_FALLBACK_LOW).mean() * 100.0)
        cls_gt92 = float((cls_ratios > MASK_FALLBACK_HIGH).mean() * 100.0)
        cls_fb = float(((cls_ratios < MASK_FALLBACK_LOW) | (cls_ratios > MASK_FALLBACK_HIGH)).mean() * 100.0)
        by_class_rows.append(
            {
                "label": cls,
                "n_masks": n_cls,
                "median_pct": round(float(np.median(cls_ratios) * 100.0), 2),
                "lt_3pct_pct": round(cls_lt3, 2),
                "gt_92pct_pct": round(cls_gt92, 2),
                "fallback_pct": round(cls_fb, 2),
            }
        )
    return overall, pd.DataFrame(by_class_rows)


def sample_class_grid_rows(
    df: pd.DataFrame,
    *,
    n_per_class: int = 10,
    seed: int = DEFAULT_SEED,
) -> dict[str, pd.DataFrame]:
    """Deterministically sample up to n_per_class rows per class for the 8x10 visual grid."""
    _require_columns(df, ("image", "label", "image_path"), "sample_class_grid_rows")
    if n_per_class < 1:
        raise ValueError(f"n_per_class must be >= 1, got {n_per_class}")

    rng = np.random.default_rng(seed)
    sampled: dict[str, pd.DataFrame] = {}
    for cls in CLASS_NAMES:
        subset = df.loc[df["label"] == cls].sort_values("image").reset_index(drop=True)
        take = min(n_per_class, len(subset))
        if take == 0:
            sampled[cls] = subset
            continue
        chosen = np.sort(rng.choice(len(subset), size=take, replace=False))
        sampled[cls] = subset.iloc[chosen].reset_index(drop=True)
    return sampled


def sample_multi_image_lesions(
    df: pd.DataFrame,
    *,
    n_lesions: int = 5,
    max_images_per_lesion: int = 6,
    min_images: int = 4,
    seed: int = DEFAULT_SEED,
) -> list[tuple[str, pd.DataFrame]]:
    """Select diverse multi-image lesions (preferring distinct classes) for visual inspection."""
    _require_columns(df, ("image", "label", "lesion_id", "image_path"), "sample_multi_image_lesions")
    if n_lesions < 1 or max_images_per_lesion < 2:
        raise ValueError("n_lesions must be >= 1 and max_images_per_lesion >= 2.")

    work = df.copy()
    work["clean_lesion_id"] = normalize_optional_lesion_ids(work["lesion_id"])
    known = work.loc[work["clean_lesion_id"].notna()].copy()
    counts = known["clean_lesion_id"].value_counts()
    eligible_ids = counts[counts >= min_images].index.tolist()
    if len(eligible_ids) < n_lesions:
        eligible_ids = counts[counts >= 2].index.tolist()

    rng = np.random.default_rng(seed)
    selected_ids: list[str] = []
    preferred_classes = ("MEL", "NV", "BCC", "BKL", "AK", "SCC", "VASC", "DF")

    lesion_primary_class = known.groupby("clean_lesion_id")["label"].agg(lambda s: str(s.mode().iloc[0]))
    for cls in preferred_classes:
        if len(selected_ids) >= n_lesions:
            break
        candidates = sorted([lid for lid in eligible_ids if lesion_primary_class.loc[lid] == cls])
        if candidates:
            # Favor lesions with rich repetition (between min_images and 12) for readable strips.
            rich = [lid for lid in candidates if min_images <= int(counts.loc[lid]) <= 12]
            pool = rich if rich else candidates
            pick = str(pool[int(rng.integers(0, len(pool)))])
            selected_ids.append(pick)

    for lid in eligible_ids:
        if len(selected_ids) >= n_lesions:
            break
        if str(lid) not in selected_ids:
            selected_ids.append(str(lid))

    results: list[tuple[str, pd.DataFrame]] = []
    for lid in selected_ids:
        sub = known.loc[known["clean_lesion_id"] == lid].sort_values("image").reset_index(drop=True)
        if len(sub) > max_images_per_lesion:
            idx = np.linspace(0, len(sub) - 1, num=max_images_per_lesion, dtype=int)
            sub = sub.iloc[idx].reset_index(drop=True)
        results.append((lid, sub))
    return results


def sample_confusable_pairs(
    df: pd.DataFrame,
    *,
    pairs: Sequence[tuple[str, str]] = (("MEL", "NV"), ("MEL", "BKL"), ("SCC", "AK")),
    n_pairs_each: int = 3,
    seed: int = DEFAULT_SEED,
) -> dict[tuple[str, str], tuple[pd.DataFrame, pd.DataFrame]]:
    """Sample clinically confusable class pairs, matching anatomical site when available."""
    _require_columns(df, ("image", "label", "image_path", "anatom_site_general"), "sample_confusable_pairs")
    if n_pairs_each < 1:
        raise ValueError(f"n_pairs_each must be >= 1, got {n_pairs_each}")

    rng = np.random.default_rng(seed)
    output: dict[tuple[str, str], tuple[pd.DataFrame, pd.DataFrame]] = {}
    for cls_a, cls_b in pairs:
        sub_a = df.loc[df["label"] == cls_a].sort_values("image").reset_index(drop=True)
        sub_b = df.loc[df["label"] == cls_b].sort_values("image").reset_index(drop=True)
        take = min(n_pairs_each, len(sub_a), len(sub_b))
        if take == 0:
            output[(cls_a, cls_b)] = (sub_a.iloc[:0], sub_b.iloc[:0])
            continue

        chosen_a = sub_a.iloc[np.sort(rng.choice(len(sub_a), size=take, replace=False))].reset_index(drop=True)
        matched_b_indices: list[int] = []
        used_b: set[int] = set()
        for row_idx in range(len(chosen_a)):
            site_val = chosen_a.loc[row_idx, "anatom_site_general"]
            if pd.notna(site_val):
                same_site = [
                    i for i in sub_b.index[sub_b["anatom_site_general"] == site_val].tolist() if int(i) not in used_b
                ]
            else:
                same_site = []
            pool = same_site if same_site else [int(i) for i in range(len(sub_b)) if int(i) not in used_b]
            pick = int(pool[int(rng.integers(0, len(pool)))])
            used_b.add(pick)
            matched_b_indices.append(pick)

        chosen_b = sub_b.iloc[matched_b_indices].reset_index(drop=True)
        output[(cls_a, cls_b)] = (chosen_a, chosen_b)
    return output


def _compute_dark_border_mask(gray_blur: NDArray[np.uint8], rgb: NDArray[np.uint8]) -> NDArray[np.bool_]:
    """Identify border-connected dark pixels as a reproducible optical-vignette proxy."""
    dark = (
        (gray_blur <= DARK_BORDER_GRAY_THRESHOLD)
        & (rgb.max(axis=2) <= DARK_BORDER_GRAY_THRESHOLD + DARK_BORDER_MAX_RGB_MARGIN)
    ).astype(np.uint8)
    num_labels, labels, _stats, _centroids = cv2.connectedComponentsWithStats(dark, connectivity=8)
    if num_labels <= 1:
        return np.zeros(gray_blur.shape, dtype=bool)
    edge_labels = set(np.unique(labels[0, :]).tolist())
    edge_labels.update(np.unique(labels[-1, :]).tolist())
    edge_labels.update(np.unique(labels[:, 0]).tolist())
    edge_labels.update(np.unique(labels[:, -1]).tolist())
    edge_labels.discard(0)
    if not edge_labels:
        return np.zeros(gray_blur.shape, dtype=bool)
    return np.asarray(np.isin(labels, list(edge_labels)), dtype=bool)


def extract_mask_boundary(binary_mask: NDArray[np.uint8], *, thickness: int = 2) -> NDArray[np.bool_]:
    """Extract a crisp morphological boundary ring from a binary lesion mask for overlays."""
    if thickness < 1:
        raise ValueError(f"thickness must be >= 1, got {thickness}.")
    mask_u8 = (np.asarray(binary_mask) > 0).astype(np.uint8)
    if mask_u8.ndim != 2 or mask_u8.size == 0 or not mask_u8.any():
        return np.zeros(mask_u8.shape, dtype=bool)
    erode_kernel = np.ones((3, 3), dtype=np.uint8)
    eroded = cv2.erode(mask_u8, erode_kernel, iterations=1)
    edge = np.bitwise_xor(mask_u8, eroded)
    if thickness > 1:
        dilate_size = 2 * thickness - 1
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size, dilate_size))
        edge = cv2.dilate(edge, dilate_kernel, iterations=1)
    return np.asarray(edge > 0, dtype=bool)


def _audit_single_train_pair(
    img_path: Path,
    mask_path: Path,
    expected_size: tuple[int, int] | None,
) -> dict[str, Any]:
    with Image.open(img_path) as im:
        is_rgb_3ch = im.mode == "RGB"
        rgb = np.asarray(im.convert("RGB"))
    with Image.open(mask_path) as mk:
        is_mask_gray = mk.mode == "L"
        mask_arr = np.asarray(mk.convert("L"))

    if rgb.size == 0 or mask_arr.size == 0:
        raise ValueError(f"Empty image or mask encountered: {img_path.name}")

    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    is_uint8 = rgb.dtype == np.uint8 and mask_arr.dtype == np.uint8
    same_spatial = mask_arr.shape == (height, width)
    shape_ok = same_spatial and rgb.ndim == 3 and rgb.shape[2] == 3
    if expected_size is not None:
        shape_ok = shape_ok and (height, width) == (int(expected_size[0]), int(expected_size[1]))

    is_mask_binary = is_mask_gray and bool(np.all((mask_arr == 0) | (mask_arr == 255)))
    mask_ratio = float((mask_arr > 0).mean())

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray_blur = np.asarray(cv2.GaussianBlur(gray, (5, 5), 0), dtype=np.uint8)
    border_mask = _compute_dark_border_mask(gray_blur, rgb)
    dark_border_proxy_pct = float(border_mask.mean() * 100.0)

    border_px = min(FRAME_BORDER_WIDTH_PX, height // 2, width // 2)
    if border_px > 0:
        frame_zone = np.zeros((height, width), dtype=bool)
        frame_zone[:border_px, :] = True
        frame_zone[-border_px:, :] = True
        frame_zone[:, :border_px] = True
        frame_zone[:, -border_px:] = True
        frame_border_dark_pct = float((gray[frame_zone] <= DARK_BORDER_GRAY_THRESHOLD).mean() * 100.0)
    else:
        frame_border_dark_pct = 0.0

    valid_mask = ~border_mask
    bh_kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (BLACKHAT_KERNEL_SIZE, BLACKHAT_KERNEL_SIZE))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, bh_kernel)
    if valid_mask.any():
        valid_bh = blackhat[valid_mask]
        thin_dark_line_proxy_pct = float((valid_bh > BLACKHAT_RESPONSE_THRESHOLD).mean() * 100.0)
        blackhat_mean = float(valid_bh.mean())
    else:
        thin_dark_line_proxy_pct = 0.0
        blackhat_mean = 0.0

    gray_f = gray.astype(np.float32)
    p05, p95 = np.percentile(gray_f, [5.0, 95.0])
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    r_mean = float(rgb[:, :, 0].mean())
    g_mean = float(rgb[:, :, 1].mean())
    b_mean = float(rgb[:, :, 2].mean())

    return {
        "shape_ok": bool(shape_ok),
        "is_rgb_3ch": bool(is_rgb_3ch),
        "is_uint8": bool(is_uint8),
        "is_mask_binary": bool(is_mask_binary),
        "mask_area_ratio": mask_ratio,
        "mask_area_pct": mask_ratio * 100.0,
        "is_mask_empty": mask_ratio == 0.0,
        "is_lt_2pct": mask_ratio < MASK_EXTREME_LOW,
        "is_lt_3pct": mask_ratio < MASK_FALLBACK_LOW,
        "is_gt_90pct": mask_ratio > MASK_EXTREME_HIGH,
        "is_gt_92pct": mask_ratio > MASK_FALLBACK_HIGH,
        "triggers_roi_fallback": (mask_ratio < MASK_FALLBACK_LOW) or (mask_ratio > MASK_FALLBACK_HIGH),
        "dark_border_proxy_pct": dark_border_proxy_pct,
        "frame_border_dark_pct": frame_border_dark_pct,
        "thin_dark_line_proxy_pct": thin_dark_line_proxy_pct,
        "blackhat_mean": blackhat_mean,
        "brightness_mean": float(gray_f.mean()),
        "dark_pixel_pct": float((gray <= DARK_PIXEL_THRESHOLD).mean() * 100.0),
        "bright_clip_pct": float((gray >= BRIGHT_CLIP_THRESHOLD).mean() * 100.0),
        "contrast_rms": float(gray_f.std()),
        "dynamic_range_p95_p05": float(p95 - p05),
        "sharpness_laplacian_var": laplacian_var,
        "r_mean": r_mean,
        "g_mean": g_mean,
        "b_mean": b_mean,
        "rg_diff": r_mean - g_mean,
        "sat_mean": float(hsv[:, :, 1].mean()),
    }


def compute_train_image_and_mask_audit(
    train_df: pd.DataFrame,
    raw_dir: Path,
    *,
    max_workers: int = 4,
    expected_size: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """Audit train-only RGB image properties, mask coverage, and reproducible artifact proxies."""
    _require_columns(
        train_df,
        ("image", "label", "split", "image_path", "mask_path"),
        "compute_train_image_and_mask_audit",
    )
    # Never read validation or test image/mask files during EDA.
    non_train = sorted(set(train_df["split"].astype(str).unique()) - {"train"})
    if non_train:
        raise ValueError(f"compute_train_image_and_mask_audit is restricted to split == 'train'; found {non_train}")
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")

    pairs: list[tuple[Path, Path]] = []
    for raw_img_rel, raw_mask_rel in zip(
        train_df["image_path"].tolist(),
        train_df["mask_path"].tolist(),
        strict=True,
    ):
        if pd.isna(raw_img_rel) or pd.isna(raw_mask_rel):
            raise ValueError("compute_train_image_and_mask_audit: missing image_path or mask_path entry.")
        img_resolved = resolve_relative_path(str(raw_img_rel).strip(), root=raw_dir)
        mask_resolved = resolve_relative_path(str(raw_mask_rel).strip(), root=raw_dir)
        if not img_resolved.is_file():
            raise FileNotFoundError(f"Missing image file: {img_resolved.name}")
        if not mask_resolved.is_file():
            raise FileNotFoundError(f"Missing mask file: {mask_resolved.name}")
        pairs.append((img_resolved, mask_resolved))

    def _run_item(pair: tuple[Path, Path]) -> dict[str, Any]:
        return _audit_single_train_pair(pair[0], pair[1], expected_size)

    if max_workers == 1 or len(pairs) <= 16:
        metrics = [_run_item(pair) for pair in pairs]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            metrics = list(executor.map(_run_item, pairs))

    out = pd.DataFrame(metrics)
    sources = train_df["source"] if "source" in train_df.columns else infer_hospital_source(train_df)
    out.insert(0, "source", sources.astype(str).to_numpy())
    out.insert(0, "split", train_df["split"].astype(str).to_numpy())
    out.insert(0, "label", train_df["label"].astype(str).to_numpy())
    out.insert(0, "image", train_df["image"].astype(str).to_numpy())
    return out


def summarize_image_quality_proxies(audit_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize train-only pixel proxy distributions overall and grouped by hospital source."""
    required = ("source", *IMAGE_PROXY_COLUMNS)
    _require_columns(audit_df, required, "summarize_image_quality_proxies")

    overall_rows: list[dict[str, Any]] = []
    for col in IMAGE_PROXY_COLUMNS:
        vals = audit_df[col].to_numpy(dtype=np.float64)
        p05, q25, med, q75, p95 = np.percentile(vals, [5.0, 25.0, 50.0, 75.0, 95.0])
        overall_rows.append(
            {
                "metric": col,
                "mean": round(float(vals.mean()), 2),
                "std": round(float(vals.std(ddof=1)), 2) if len(vals) > 1 else 0.0,
                "p05": round(float(p05), 2),
                "q25": round(float(q25), 2),
                "median": round(float(med), 2),
                "q75": round(float(q75), 2),
                "p95": round(float(p95), 2),
            }
        )

    source_rows: list[dict[str, Any]] = []
    for src in SOURCE_ORDER:
        sub = audit_df.loc[audit_df["source"] == src]
        if sub.empty:
            continue
        source_rows.append(
            {
                "source": src,
                "n_images": int(len(sub)),
                "dark_border_median_pct": round(float(sub["dark_border_proxy_pct"].median()), 2),
                "dark_border_p90_pct": round(float(sub["dark_border_proxy_pct"].quantile(0.90)), 2),
                "thin_line_median_pct": round(float(sub["thin_dark_line_proxy_pct"].median()), 2),
                "thin_line_p90_pct": round(float(sub["thin_dark_line_proxy_pct"].quantile(0.90)), 2),
                "brightness_median": round(float(sub["brightness_mean"].median()), 2),
                "contrast_rms_median": round(float(sub["contrast_rms"].median()), 2),
                "sat_median": round(float(sub["sat_mean"].median()), 2),
                "rg_diff_median": round(float(sub["rg_diff"].median()), 2),
                "sharpness_median": round(float(sub["sharpness_laplacian_var"].median()), 1),
            }
        )
    return pd.DataFrame(overall_rows), pd.DataFrame(source_rows)


def discover_train_embedding_cache(
    embeddings_dir: Path,
    *,
    backbone_priority: Sequence[str] = DEFAULT_UMAP_BACKBONE_PRIORITY,
) -> tuple[str, Path] | None:
    """Locate the highest-priority existing <backbone>_train.npz embedding cache file, or None."""
    directory = Path(embeddings_dir)
    if not directory.is_dir():
        return None
    for backbone in backbone_priority:
        candidate = directory / f"{backbone}_train.npz"
        if candidate.is_file():
            return backbone, candidate
    return None


def load_train_h2_embeddings(
    train_df: pd.DataFrame,
    npz_path: Path,
) -> NDArray[np.float32]:
    """Load and validate a train-split .npz embedding cache against train_df order and canonical labels."""
    from src.features.extract_embeddings import validate_h2_arrays

    _require_columns(train_df, ("image", "label", "split"), "load_train_h2_embeddings")
    non_train = sorted(set(train_df["split"].astype(str).unique()) - {"train"})
    if non_train:
        raise ValueError(f"load_train_h2_embeddings is restricted to split == 'train'; found {non_train}")
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing H2 train embedding cache: {npz_path.name}")

    if train_df["image"].isna().any():
        raise ValueError("load_train_h2_embeddings: train_df['image'] contains missing values.")
    normalized_ids = train_df["image"].astype(str).str.strip()
    if (normalized_ids == "").any():
        raise ValueError("load_train_h2_embeddings: train_df['image'] contains empty image IDs.")
    if not normalized_ids.is_unique:
        raise ValueError("load_train_h2_embeddings: train_df['image'] contains duplicate image IDs.")

    invalid_label_mask = train_df["label"].isna() | ~train_df["label"].isin(CLASS_NAMES)
    if invalid_label_mask.any():
        bad_values = sorted({repr(val) for val in train_df.loc[invalid_label_mask, "label"].tolist()})
        raise ValueError(
            f"load_train_h2_embeddings: train_df['label'] contains missing or invalid class labels: {bad_values}"
        )

    expected_ids = normalized_ids.to_numpy(dtype=str)
    expected_labels = train_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)

    with np.load(npz_path, allow_pickle=False) as archive:
        actual_keys = set(archive.files)
        if actual_keys != H2_REQUIRED_KEYS:
            raise ValueError(f"{npz_path.name}: expected keys {sorted(H2_REQUIRED_KEYS)}, got {sorted(actual_keys)}")
        embeddings = np.asarray(archive["embeddings"])
        image_ids = np.asarray(archive["image_ids"])
        labels = np.asarray(archive["labels"])

    validate_h2_arrays(
        embeddings,
        image_ids,
        labels,
        expected_image_ids=expected_ids,
        expected_labels=expected_labels,
        context=npz_path.name,
    )
    if embeddings.shape[0] != len(train_df):
        raise ValueError(
            f"{npz_path.name}: embeddings row count {embeddings.shape[0]} does not match train_df ({len(train_df)})."
        )

    return np.ascontiguousarray(embeddings, dtype=np.float32)


def _summarize_neighbor_matrix(
    neighbor_indices: NDArray[np.int64],
    values: NDArray[Any],
    categories: Sequence[str],
) -> tuple[float, float, pd.DataFrame]:
    neighbor_vals = values[neighbor_indices]
    purity = round(float((neighbor_vals == values[:, None]).mean()), 4)
    _, counts = np.unique(values, return_counts=True)
    probs = counts.astype(np.float64) / float(len(values))
    chance = round(float(np.sum(probs**2)), 4)

    rows: list[dict[str, Any]] = []
    for cat in categories:
        mask = values == cat
        n_cat = int(mask.sum())
        row: dict[str, Any] = {"group": cat, "n_sample": n_cat}
        if n_cat == 0:
            for target in categories:
                row[target] = 0.0
        else:
            flat_neighbors = neighbor_vals[mask].ravel()
            for target in categories:
                row[target] = round(float((flat_neighbors == target).mean() * 100.0), 2)
        rows.append(row)
    matrix_df = pd.DataFrame(rows).set_index("group")
    return purity, chance, matrix_df


def _compute_cosine_knn_diagnostics(
    embeddings_unit: NDArray[np.float32],
    labels: NDArray[Any],
    sources: NDArray[Any],
    *,
    k: int = 15,
) -> tuple[float, float, float, float, pd.DataFrame, pd.DataFrame]:
    from sklearn.neighbors import NearestNeighbors

    n_samples = len(embeddings_unit)
    k_eff = min(k, max(1, n_samples - 1))
    nn = NearestNeighbors(n_neighbors=k_eff + 1, metric="cosine", algorithm="brute")
    nn.fit(embeddings_unit)
    indices = cast(NDArray[np.int64], nn.kneighbors(embeddings_unit, return_distance=False))[:, 1:]

    knn_label, chance_label, class_knn_pct = _summarize_neighbor_matrix(indices, labels, CLASS_NAMES)
    knn_source, chance_source, source_knn_pct = _summarize_neighbor_matrix(indices, sources, SOURCE_ORDER)
    return knn_label, knn_source, chance_label, chance_source, class_knn_pct, source_knn_pct


def discover_verified_320_train_embedding_cache(
    embeddings_dir: Path,
    train_df: pd.DataFrame,
    *,
    raw_dir: Path,
    backbone_priority: Sequence[str] = DEFAULT_UMAP_BACKBONE_PRIORITY,
    sample_size: int = 5000,
    seed: int = DEFAULT_SEED,
) -> tuple[str, Path, dict[str, Any], bool] | None:
    """Locate and strictly verify a frozen ISIC 320 train embedding cache (full or stratified subset)."""
    from src.features.extract_embeddings import (
        compute_image_ids_sha256,
        compute_sha256_file,
        read_raw_build_manifest,
        verify_cache_provenance,
    )

    _require_columns(train_df, ("image", "label", "split"), "discover_verified_320_train_embedding_cache")
    non_train = sorted(set(train_df["split"].astype(str).unique()) - {"train"})
    if non_train:
        raise ValueError(f"discover_verified_320_train_embedding_cache requires split == 'train'; found {non_train}")

    directory = Path(embeddings_dir)
    if not directory.is_dir():
        return None

    manifest = read_raw_build_manifest(raw_dir)
    if manifest is None or manifest.get("dataset_format") != RAW_DATASET_FORMAT_ISIC_320:
        raise ValueError(f"raw_dir does not contain a valid {RAW_DATASET_FORMAT_ISIC_320} build manifest.")
    labels_path = Path(raw_dir) / "labels.csv"
    if not labels_path.is_file():
        raise FileNotFoundError(f"Missing labels.csv inside {raw_dir.name}.")
    labels_sha256 = compute_sha256_file(labels_path)
    partition_fp = str(manifest.get("partition_fingerprint_sha256", ""))

    full_ids_sha = compute_image_ids_sha256(train_df["image"].astype(str).str.strip().to_numpy(dtype=str))
    sample_idx = stratified_train_sample_indices(train_df, sample_size=sample_size, seed=seed)
    sample_df = train_df.iloc[sample_idx].reset_index(drop=True)
    sample_tag = f"sample{len(sample_df)}"
    sample_ids_sha = compute_image_ids_sha256(sample_df["image"].astype(str).str.strip().to_numpy(dtype=str))

    for backbone in backbone_priority:
        full_candidate = directory / f"{backbone}_train.npz"
        if full_candidate.is_file():
            # Fail loudly if an unverified or wrong-source cache exists inside the 320 cache directory.
            meta = verify_cache_provenance(
                full_candidate,
                expected_backbone=backbone,
                expected_split="train",
                expected_image_size=RAW_IMAGE_SIZE,
                expected_dataset_format=RAW_DATASET_FORMAT_ISIC_320,
                expected_pretrained=True,
                expected_aug_level="none",
                expected_labels_csv_sha256=labels_sha256,
                expected_partition_fingerprint=partition_fp,
                expected_image_ids_sha256=full_ids_sha,
                require_full_split=True,
            )
            return backbone, full_candidate, meta, True

        sample_candidate = directory / f"{backbone}_train_{sample_tag}.npz"
        if sample_candidate.is_file():
            meta = verify_cache_provenance(
                sample_candidate,
                expected_backbone=backbone,
                expected_split="train",
                expected_image_size=RAW_IMAGE_SIZE,
                expected_dataset_format=RAW_DATASET_FORMAT_ISIC_320,
                expected_pretrained=True,
                expected_aug_level="none",
                expected_labels_csv_sha256=labels_sha256,
                expected_partition_fingerprint=partition_fp,
                expected_image_ids_sha256=sample_ids_sha,
                expected_sample_size=len(sample_df),
                require_full_split=False,
            )
            return backbone, sample_candidate, meta, False

    return None


def fit_train_dual_umap(
    df: pd.DataFrame,
    *,
    embeddings_dir: Path,
    sample_size: int = 5000,
    backbone_priority: Sequence[str] = DEFAULT_UMAP_BACKBONE_PRIORITY,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    metric: str = "cosine",
    seed: int = DEFAULT_SEED,
    require_isic320_provenance: bool = False,
    raw_dir: Path | None = None,
) -> UmapEmbeddingBundle | None:
    """Fit unsupervised 2D UMAP strictly on a stratified train sample from an existing embedding cache."""
    # Never trigger CPU embedding extraction when caches are absent; return None to skip cleanly.
    _require_columns(df, ("image", "label", "split", "lesion_id"), "fit_train_dual_umap")
    train_df = df.loc[df["split"] == "train"].reset_index(drop=True)
    if train_df.empty:
        raise ValueError("fit_train_dual_umap: no rows found with split == 'train'.")

    dataset_format = "unverified"
    image_size_tuple: tuple[int, int] | None = None
    source_sample_mode = "full_train_cache"

    if require_isic320_provenance:
        if raw_dir is None:
            raise ValueError("raw_dir is required when require_isic320_provenance=True.")
        verified = discover_verified_320_train_embedding_cache(
            embeddings_dir,
            train_df,
            raw_dir=raw_dir,
            backbone_priority=backbone_priority,
            sample_size=sample_size,
            seed=seed,
        )
        if verified is None:
            return None
        backbone, npz_path, meta, is_full_train = verified
        dataset_format = str(meta.get("dataset_format", RAW_DATASET_FORMAT_ISIC_320))
        size_raw = meta.get("image_size")
        if isinstance(size_raw, list) and len(size_raw) == 2:
            image_size_tuple = (int(size_raw[0]), int(size_raw[1]))
        if is_full_train:
            embeddings = load_train_h2_embeddings(train_df, npz_path)
            sample_idx = stratified_train_sample_indices(train_df, sample_size=sample_size, seed=seed)
            sample_df = train_df.iloc[sample_idx].reset_index(drop=True)
            sub_emb = embeddings[sample_idx]
            source_sample_mode = "full_train_cache"
        else:
            sample_idx = stratified_train_sample_indices(train_df, sample_size=sample_size, seed=seed)
            sample_df = train_df.iloc[sample_idx].reset_index(drop=True)
            sub_emb = load_train_h2_embeddings(sample_df, npz_path)
            embeddings = sub_emb
            source_sample_mode = f"stratified_train_sample_{len(sample_df)}"
    else:
        discovered = discover_train_embedding_cache(embeddings_dir, backbone_priority=backbone_priority)
        if discovered is None:
            return None
        backbone, npz_path = discovered
        embeddings = load_train_h2_embeddings(train_df, npz_path)
        sample_idx = stratified_train_sample_indices(train_df, sample_size=sample_size, seed=seed)
        sample_df = train_df.iloc[sample_idx].reset_index(drop=True)
        sub_emb = embeddings[sample_idx]

    if "source" not in sample_df.columns:
        sample_df["source"] = infer_hospital_source(sample_df)

    norms = np.linalg.norm(sub_emb, axis=1, keepdims=True)
    sub_emb_unit = np.ascontiguousarray(sub_emb / np.maximum(norms, 1e-12), dtype=np.float32)

    effective_neighbors = min(n_neighbors, max(2, len(sample_df) - 1))

    umap_module: Any = importlib.import_module("umap")
    umap_kwargs: dict[str, Any] = {
        "n_neighbors": effective_neighbors,
        "min_dist": min_dist,
        "n_components": 2,
        "metric": metric,
        "random_state": seed,
        "n_jobs": 1,
    }
    if "compatibility_layout" in inspect.signature(umap_module.UMAP.__init__).parameters:
        umap_kwargs["compatibility_layout"] = True
    reducer: Any = umap_module.UMAP(**umap_kwargs)
    coords = np.asarray(reducer.fit_transform(sub_emb_unit), dtype=np.float32)
    if coords.shape != (len(sample_df), 2) or not np.isfinite(coords).all():
        raise RuntimeError(f"UMAP produced invalid coordinates of shape {coords.shape}.")

    (
        knn_label,
        knn_source,
        chance_label,
        chance_source,
        class_knn_pct,
        source_knn_pct,
    ) = _compute_cosine_knn_diagnostics(
        sub_emb_unit,
        sample_df["label"].astype(str).to_numpy(),
        sample_df["source"].astype(str).to_numpy(),
        k=effective_neighbors,
    )

    return UmapEmbeddingBundle(
        backbone=backbone,
        cache_filename=npz_path.name,
        sample_df=sample_df,
        coords=coords,
        embedding_dim=int(embeddings.shape[1]),
        n_neighbors=effective_neighbors,
        min_dist=min_dist,
        metric=metric,
        knn_purity_label_orig=knn_label,
        knn_purity_source_orig=knn_source,
        chance_purity_label=chance_label,
        chance_purity_source=chance_source,
        class_knn_pct=class_knn_pct,
        source_knn_pct=source_knn_pct,
        dataset_format=dataset_format,
        image_size=image_size_tuple,
        source_sample_mode=source_sample_mode,
    )

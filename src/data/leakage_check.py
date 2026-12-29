"""Core split disjointness checks, singleton cluster mapping, and train-only CV folds."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.config import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_SEED,
    EXPECTED_SPLIT_COUNTS,
    FORBIDDEN_LESION_PLACEHOLDERS,
    LABELS_COLUMNS,
    LABELS_CSV_PATH,
    SINGLETON_CLUSTER_PREFIX,
    SPLIT_NAMES,
)


class LeakageAuditError(RuntimeError):
    """Raised when split disjointness, cluster uniqueness, or embedding contracts fail."""


@dataclass(frozen=True)
class SplitLeakageReport:
    """Counts and cluster cardinalities emitted after cross-split leakage verification."""

    total_rows: int
    split_counts: dict[str, int]
    missing_lesion_counts: dict[str, int]
    unique_known_lesions: dict[str, int]
    unique_clusters: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        """Serialize split leakage metrics to a plain dictionary."""
        return asdict(self)


def normalize_optional_lesion_ids(series: pd.Series) -> pd.Series:
    """Strip non-null lesion strings and convert empty or whitespace values to NA."""
    cleaned = series.where(series.notna(), pd.NA)
    mask_notna = cleaned.notna()
    if mask_notna.any():
        stripped = cleaned.loc[mask_notna].astype(str).str.strip()
        cleaned = cleaned.astype(object)
        cleaned.loc[mask_notna] = stripped.where(stripped != "", pd.NA).to_numpy()
    return cleaned


def assign_cluster_ids(df: pd.DataFrame) -> pd.Series:
    """Map missing lesion_id rows to singleton_<image> without collapsing unrelated lesions."""
    required = {"image", "lesion_id"}
    missing_cols = sorted(required - set(df.columns))
    if missing_cols:
        raise LeakageAuditError(f"Missing required columns for cluster assignment: {missing_cols}")

    if df["image"].isna().any():
        raise LeakageAuditError("Column 'image' contains missing values.")

    images = df["image"].astype(str).str.strip()
    if (images == "").any():
        raise LeakageAuditError("Column 'image' contains empty or whitespace-only IDs.")
    if not images.is_unique:
        duplicate_ids = sorted(images[images.duplicated()].unique())[:5]
        raise LeakageAuditError(f"Found duplicate image IDs: {duplicate_ids}")

    lesions = normalize_optional_lesion_ids(df["lesion_id"])
    known_mask = lesions.notna()
    known_values = lesions.loc[known_mask].astype(str)

    if not known_values.empty:
        lowered = known_values.str.lower()
        bad_placeholders = sorted(known_values[lowered.isin(FORBIDDEN_LESION_PLACEHOLDERS)].unique())
        if bad_placeholders:
            raise LeakageAuditError(f"Forbidden placeholder lesion_id detected (avoid .fillna): {bad_placeholders[:5]}")

        prefixed = sorted(known_values[known_values.str.startswith(SINGLETON_CLUSTER_PREFIX)].unique())
        if prefixed:
            raise LeakageAuditError(
                f"Non-null lesion_id collides with '{SINGLETON_CLUSTER_PREFIX}' prefix: {prefixed[:5]}"
            )

    singletons = SINGLETON_CLUSTER_PREFIX + images
    clusters = lesions.where(known_mask, singletons).astype(str)
    clusters.name = "cluster_id"
    return clusters


def _verify_splits_and_clusters(
    df: pd.DataFrame,
    *,
    expected_splits: Mapping[str, int] | None,
) -> tuple[SplitLeakageReport, pd.Series]:
    required = {"image", "label", "split", "lesion_id"}
    missing_cols = sorted(required - set(df.columns))
    if missing_cols:
        raise LeakageAuditError(f"Missing required columns for leakage check: {missing_cols}")

    if df.empty:
        raise LeakageAuditError("Cannot verify leakage on an empty DataFrame.")

    for column_name in ("label", "split"):
        if df[column_name].isna().any():
            raise LeakageAuditError(f"Column '{column_name}' contains missing values.")

    invalid_splits = set(df["split"].unique()) - set(SPLIT_NAMES)
    if invalid_splits:
        raise LeakageAuditError(f"Unexpected split values: {sorted(str(v) for v in invalid_splits)}")

    invalid_labels = set(df["label"].unique()) - set(CLASS_NAMES)
    if invalid_labels:
        raise LeakageAuditError(f"Unexpected class labels: {sorted(str(v) for v in invalid_labels)}")

    split_counts = {name: int((df["split"] == name).sum()) for name in SPLIT_NAMES}
    if expected_splits is not None and split_counts != dict(expected_splits):
        raise LeakageAuditError(f"Split counts mismatch: expected {dict(expected_splits)}, got {split_counts}")

    clusters = assign_cluster_ids(df)
    lesions = normalize_optional_lesion_ids(df["lesion_id"])

    known_by_split: dict[str, set[str]] = {}
    clusters_by_split: dict[str, set[str]] = {}
    missing_counts: dict[str, int] = {}

    for split_name in SPLIT_NAMES:
        split_mask = df["split"] == split_name
        split_lesions = lesions.loc[split_mask]
        missing_counts[split_name] = int(split_lesions.isna().sum())
        known_by_split[split_name] = set(split_lesions.dropna().astype(str))
        clusters_by_split[split_name] = set(clusters.loc[split_mask])

    for split_a, split_b in (("train", "val"), ("train", "test"), ("val", "test")):
        lesion_overlap = known_by_split[split_a] & known_by_split[split_b]
        if lesion_overlap:
            raise LeakageAuditError(
                f"Cross-split lesion_id leakage between {split_a} and {split_b}: {sorted(lesion_overlap)[:5]}"
            )
        cluster_overlap = clusters_by_split[split_a] & clusters_by_split[split_b]
        if cluster_overlap:
            raise LeakageAuditError(
                f"Cross-split cluster_id leakage between {split_a} and {split_b}: {sorted(cluster_overlap)[:5]}"
            )

    missing_counts["total"] = sum(missing_counts.values())
    unique_known = {name: len(known_by_split[name]) for name in SPLIT_NAMES}
    unique_known["total"] = len(set().union(*known_by_split.values()))
    unique_clusters = {name: len(clusters_by_split[name]) for name in SPLIT_NAMES}
    unique_clusters["total"] = len(set().union(*clusters_by_split.values()))

    report = SplitLeakageReport(
        total_rows=len(df),
        split_counts=split_counts,
        missing_lesion_counts=missing_counts,
        unique_known_lesions=unique_known,
        unique_clusters=unique_clusters,
    )
    return report, clusters


def verify_zero_leakage(
    df: pd.DataFrame,
    *,
    expected_splits: Mapping[str, int] | None = EXPECTED_SPLIT_COUNTS,
) -> SplitLeakageReport:
    """Assert pairwise disjoint non-null lesion_id and cluster_id sets across splits."""
    report, _ = _verify_splits_and_clusters(df, expected_splits=expected_splits)
    return report


def load_verified_labels_with_report(
    labels_path: Path = LABELS_CSV_PATH,
    *,
    expected_splits: Mapping[str, int] | None = EXPECTED_SPLIT_COUNTS,
) -> tuple[pd.DataFrame, SplitLeakageReport]:
    """Read labels.csv once, verify disjoint splits, and return enriched DataFrame plus report."""
    if not labels_path.is_file():
        raise LeakageAuditError(f"Missing labels.csv at {labels_path}")

    # Keep literal placeholder strings like "nan"/"null" intact so lesion_id validation catches them.
    df = pd.read_csv(labels_path, keep_default_na=False, na_values=[""])
    if tuple(df.columns) != LABELS_COLUMNS:
        raise LeakageAuditError(f"labels.csv columns mismatch: expected {LABELS_COLUMNS}, got {tuple(df.columns)}")

    report, clusters = _verify_splits_and_clusters(df, expected_splits=expected_splits)
    enriched = df.copy()
    enriched["cluster_id"] = clusters
    enriched["label_idx"] = enriched["label"].map(CLASS_TO_IDX).astype(np.int64)
    return enriched, report


def load_verified_labels(
    labels_path: Path = LABELS_CSV_PATH,
    *,
    expected_splits: Mapping[str, int] | None = EXPECTED_SPLIT_COUNTS,
) -> pd.DataFrame:
    """Load labels.csv, enforce zero cross-split leakage, and attach cluster_id and canonical label_idx."""
    enriched, _ = load_verified_labels_with_report(
        labels_path=labels_path,
        expected_splits=expected_splits,
    )
    return enriched


def make_train_cv_splits(
    train_df: pd.DataFrame,
    n_splits: int = 5,
    *,
    shuffle: bool = True,
    seed: int = DEFAULT_SEED,
) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]:
    """Build StratifiedGroupKFold splits strictly on train rows grouped by cluster_id."""
    try:
        from sklearn.model_selection import StratifiedGroupKFold
    except ModuleNotFoundError as exc:
        raise LeakageAuditError(
            "Missing dependency 'scikit-learn' required to construct StratifiedGroupKFold splits."
        ) from exc

    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")

    required = {"image", "label", "split", "lesion_id"}
    missing_cols = sorted(required - set(train_df.columns))
    if missing_cols:
        raise LeakageAuditError(f"Missing required columns for train CV splits: {missing_cols}")

    if train_df.empty:
        raise LeakageAuditError("Cannot build CV splits on an empty train DataFrame.")

    non_train_splits = sorted(set(train_df["split"].dropna().astype(str).unique()) - {"train"})
    if train_df["split"].isna().any() or non_train_splits:
        raise LeakageAuditError(f"Internal CV is restricted to split == 'train'; found {non_train_splits or ['NaN']}")

    if train_df["label"].isna().any():
        raise LeakageAuditError("Column 'label' contains missing values in train_df.")
    invalid_labels = set(train_df["label"].unique()) - set(CLASS_NAMES)
    if invalid_labels:
        raise LeakageAuditError(f"Unexpected class labels in train_df: {sorted(str(v) for v in invalid_labels)}")

    clusters = assign_cluster_ids(train_df)
    if clusters.nunique() < n_splits:
        raise LeakageAuditError(f"Need at least {n_splits} unique clusters in train_df, got {clusters.nunique()}")

    targets = train_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    cluster_array = clusters.to_numpy(dtype=str)
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=seed if shuffle else None,
    )

    folds: list[tuple[NDArray[np.int64], NDArray[np.int64]]] = []
    seen_val_indices: list[int] = []
    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(train_df, targets, groups=cluster_array)):
        train_positions = np.asarray(train_idx, dtype=np.int64)
        val_positions = np.asarray(val_idx, dtype=np.int64)
        if not set(train_positions.tolist()).isdisjoint(set(val_positions.tolist())):
            raise LeakageAuditError(f"Row index overlap detected in CV fold {fold_idx}.")
        overlap = set(cluster_array[train_positions]) & set(cluster_array[val_positions])
        if overlap:
            raise LeakageAuditError(f"Cluster leakage detected in CV fold {fold_idx}: {sorted(overlap)[:5]}")
        seen_val_indices.extend(val_positions.tolist())
        folds.append((train_positions, val_positions))

    if sorted(seen_val_indices) != list(range(len(train_df))):
        raise LeakageAuditError("Validation folds do not form an exact partition of train_df.")

    return folds


if __name__ == "__main__":
    from src.data.duplicate_audit import main as _run_cli

    raise SystemExit(_run_cli())

"""Train-only clinical metadata preprocessing and FE-1 feature engineering."""

from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final, TypeAlias

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CLINICAL_METADATA_COLUMNS, MODELS_DIR
from src.data.leakage_check import verify_zero_leakage
from src.utils import ensure_dir

DEFAULT_PREPROCESSOR_PATH: Final[Path] = MODELS_DIR / "metadata_preprocessor.joblib"
UNKNOWN_CATEGORY: Final[str] = "unknown"
MISSING_STRING_TOKENS: Final[frozenset[str]] = frozenset({"", "nan", "none", "null", "na", "n/a"})
SUN_EXPOSED_SITES: Final[frozenset[str]] = frozenset({"head/neck", "upper extremity"})
AGE_BIN_LABELS: Final[tuple[str, ...]] = ("lt_30", "30_49", "50_64", "ge_65")

MetadataInput: TypeAlias = pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]]


def _sanitize_feature_token(value: str) -> str:
    """Convert raw categorical value into a safe feature-name suffix."""
    cleaned = re.sub(r"[^a-z0-9_]+", "_", value.strip().lower()).strip("_")
    return cleaned or UNKNOWN_CATEGORY


def _parse_age_array(series: pd.Series) -> NDArray[np.float64]:
    """Parse numeric ages into float64 while treating booleans, blanks, and non-finite values as NaN."""
    parsed = np.empty(len(series), dtype=np.float64)
    for idx, val in enumerate(series.tolist()):
        if val is None or isinstance(val, (bool, np.bool_)):
            parsed[idx] = np.nan
            continue
        if isinstance(val, str):
            stripped = val.strip()
            if stripped.lower() in MISSING_STRING_TOKENS:
                parsed[idx] = np.nan
                continue
            try:
                num = float(stripped)
            except ValueError:
                parsed[idx] = np.nan
                continue
        else:
            try:
                num = float(val)
            except (TypeError, ValueError):
                parsed[idx] = np.nan
                continue
        parsed[idx] = num if np.isfinite(num) else np.nan
    return parsed


def _normalize_categorical_array(
    series: pd.Series,
    *,
    known_categories: frozenset[str] | None = None,
) -> NDArray[np.str_]:
    """Normalize optional strings and map missing or unseen categories to 'unknown'."""
    normalized: list[str] = []
    for val in series.tolist():
        if val is None or pd.isna(val):
            token = UNKNOWN_CATEGORY
        else:
            token = str(val).strip().lower()
            if token in MISSING_STRING_TOKENS:
                token = UNKNOWN_CATEGORY
        if known_categories is not None and token not in known_categories:
            token = UNKNOWN_CATEGORY
        normalized.append(token)
    return np.asarray(normalized, dtype=str)


def _assign_age_bins(imputed_age: NDArray[np.float64]) -> NDArray[np.str_]:
    """Bucket imputed age into mutually exclusive clinical bands (<30, 30-49, 50-64, >=65)."""
    labels = np.where(
        imputed_age < 30.0,
        "lt_30",
        np.where(
            imputed_age < 50.0,
            "30_49",
            np.where(imputed_age < 65.0, "50_64", "ge_65"),
        ),
    )
    return np.asarray(labels, dtype=str)


def _coerce_transform_input(data: MetadataInput) -> tuple[pd.DataFrame, bool]:
    """Extract only the three clinical metadata columns from DataFrame, mapping, or mapping sequence."""
    if isinstance(data, pd.DataFrame):
        if data.empty:
            empty_df = pd.DataFrame({col: pd.Series(dtype="object") for col in CLINICAL_METADATA_COLUMNS})
            return empty_df, True
        extracted: dict[str, list[Any]] = {}
        n_rows = len(data)
        for col in CLINICAL_METADATA_COLUMNS:
            extracted[col] = data[col].tolist() if col in data.columns else [None] * n_rows
        return pd.DataFrame(extracted), False

    if isinstance(data, Mapping):
        single_row = {col: [data.get(col, None)] for col in CLINICAL_METADATA_COLUMNS}
        return pd.DataFrame(single_row), False

    if isinstance(data, Sequence) and not isinstance(data, (str, bytes, bytearray)):
        if len(data) == 0:
            empty_df = pd.DataFrame({col: pd.Series(dtype="object") for col in CLINICAL_METADATA_COLUMNS})
            return empty_df, True
        rows: list[dict[str, Any]] = []
        for idx, item in enumerate(data):
            if not isinstance(item, Mapping):
                raise TypeError(f"Expected Mapping elements in metadata sequence, got {type(item).__name__} at {idx}.")
            rows.append({col: item.get(col, None) for col in CLINICAL_METADATA_COLUMNS})
        return pd.DataFrame(rows, columns=list(CLINICAL_METADATA_COLUMNS)), False

    raise TypeError(f"Expected DataFrame, Mapping, or Sequence[Mapping], got {type(data).__name__}.")


class MetadataPreprocessor:
    """Train-only preprocessor emitting deterministic float32 clinical feature matrices."""

    def __init__(self, *, include_interactions: bool = True, include_age_missing: bool = True) -> None:
        self.include_interactions = include_interactions
        self.include_age_missing = include_age_missing
        self.is_fitted_: bool = False
        self.age_median_: float = 0.0
        self.age_scaler_: StandardScaler = StandardScaler()
        self.sex_encoder_: OneHotEncoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.site_encoder_: OneHotEncoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.age_bin_encoder_: OneHotEncoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.sex_categories_: tuple[str, ...] = ()
        self.site_categories_: tuple[str, ...] = ()
        self.feature_names_: tuple[str, ...] = ()

    def _check_fitted(self) -> None:
        if not self.is_fitted_:
            raise NotFittedError("MetadataPreprocessor must be fitted before calling transform or inspection.")

    def fit(self, df: pd.DataFrame) -> MetadataPreprocessor:
        """Fit median imputation, scaling, and categorical encoders strictly on train rows."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected pandas DataFrame for fit(), got {type(df).__name__}.")
        if df.empty:
            raise ValueError("Cannot fit MetadataPreprocessor on an empty DataFrame.")

        # Enforce train-only fitting when callers provide a split column.
        if "split" in df.columns:
            if df["split"].isna().any():
                raise ValueError("MetadataPreprocessor.fit() requires non-null split == 'train'; found NaN.")
            splits = set(df["split"].astype(str).str.strip())
            if splits != {"train"}:
                raise ValueError(
                    f"MetadataPreprocessor.fit() is restricted to split == 'train'; found {sorted(splits)}"
                )

        missing_cols = sorted(set(CLINICAL_METADATA_COLUMNS) - set(df.columns))
        if missing_cols:
            raise ValueError(f"Missing required clinical metadata columns for fit(): {missing_cols}")

        raw_age = _parse_age_array(df["age_approx"])
        if np.isnan(raw_age).all():
            raise ValueError("Cannot fit MetadataPreprocessor when all training age_approx values are missing.")

        self.age_median_ = float(np.nanmedian(raw_age))
        imputed_age = np.where(np.isnan(raw_age), self.age_median_, raw_age)
        self.age_scaler_ = StandardScaler()
        self.age_scaler_.fit(imputed_age.reshape(-1, 1))

        sex_vals = _normalize_categorical_array(df["sex"])
        site_vals = _normalize_categorical_array(df["anatom_site_general"])
        # Always include 'unknown' so missing inference inputs map to a dedicated column.
        self.sex_categories_ = tuple(sorted(set(sex_vals.tolist()) | {UNKNOWN_CATEGORY}))
        self.site_categories_ = tuple(sorted(set(site_vals.tolist()) | {UNKNOWN_CATEGORY}))

        self.sex_encoder_ = OneHotEncoder(
            categories=[list(self.sex_categories_)],
            handle_unknown="ignore",
            sparse_output=False,
        )
        self.sex_encoder_.fit(sex_vals.reshape(-1, 1))

        self.site_encoder_ = OneHotEncoder(
            categories=[list(self.site_categories_)],
            handle_unknown="ignore",
            sparse_output=False,
        )
        self.site_encoder_.fit(site_vals.reshape(-1, 1))

        self.age_bin_encoder_ = OneHotEncoder(
            categories=[list(AGE_BIN_LABELS)],
            handle_unknown="ignore",
            sparse_output=False,
        )
        age_bins = _assign_age_bins(imputed_age)
        self.age_bin_encoder_.fit(age_bins.reshape(-1, 1))

        names: list[str] = ["age_scaled"]
        if self.include_age_missing:
            names.append("age_missing")
        names.extend(f"sex_{_sanitize_feature_token(cat)}" for cat in self.sex_categories_)
        names.extend(f"anatom_site_general_{_sanitize_feature_token(cat)}" for cat in self.site_categories_)
        if self.include_interactions:
            names.extend(f"age_bin_{label}" for label in AGE_BIN_LABELS)
            names.append("is_sun_exposed_site")
            names.extend(f"age_x_site_{_sanitize_feature_token(cat)}" for cat in self.site_categories_)
            names.append("age_x_sun_exposed")

        self.feature_names_ = tuple(names)
        self.is_fitted_ = True
        return self

    def fit_transform(self, df: pd.DataFrame) -> NDArray[np.float32]:
        """Fit strictly on train DataFrame and transform it into float32 features."""
        return self.fit(df).transform(df)

    def transform(self, data: MetadataInput) -> NDArray[np.float32]:
        """Transform DataFrame, single dict, or dict sequence into contiguous (N, d_meta) float32 array."""
        self._check_fitted()
        frame, is_empty = _coerce_transform_input(data)
        if is_empty:
            return np.ascontiguousarray(np.empty((0, self.n_features_out_), dtype=np.float32))

        raw_age = _parse_age_array(frame["age_approx"])
        age_missing = np.isnan(raw_age).astype(np.float64)[:, None]
        imputed_age = np.where(np.isnan(raw_age), self.age_median_, raw_age)
        age_scaled = np.asarray(self.age_scaler_.transform(imputed_age.reshape(-1, 1)), dtype=np.float64)

        sex_vals = _normalize_categorical_array(
            frame["sex"],
            known_categories=frozenset(self.sex_categories_),
        )
        site_vals = _normalize_categorical_array(
            frame["anatom_site_general"],
            known_categories=frozenset(self.site_categories_),
        )
        sex_ohe = np.asarray(self.sex_encoder_.transform(sex_vals.reshape(-1, 1)), dtype=np.float64)
        site_ohe = np.asarray(self.site_encoder_.transform(site_vals.reshape(-1, 1)), dtype=np.float64)

        blocks: list[NDArray[np.float64]] = [age_scaled]
        if getattr(self, "include_age_missing", True):
            blocks.append(age_missing)
        blocks.extend([sex_ohe, site_ohe])
        if self.include_interactions:
            age_bins = _assign_age_bins(imputed_age)
            age_bin_ohe = np.asarray(self.age_bin_encoder_.transform(age_bins.reshape(-1, 1)), dtype=np.float64)
            sun_exposed = np.isin(site_vals, tuple(SUN_EXPOSED_SITES)).astype(np.float64)[:, None]
            age_x_site = age_scaled * site_ohe
            age_x_sun = age_scaled * sun_exposed
            blocks.extend([age_bin_ohe, sun_exposed, age_x_site, age_x_sun])

        out = np.ascontiguousarray(np.hstack(blocks), dtype=np.float32)
        if not np.isfinite(out).all():
            raise ValueError("Transformed metadata matrix contains non-finite values.")
        return out

    @property
    def n_features_out_(self) -> int:
        """Return output feature dimension d_meta."""
        self._check_fitted()
        return len(self.feature_names_)

    def get_feature_names_out(self) -> list[str]:
        """Return ordered output feature names matching transformed matrix columns."""
        self._check_fitted()
        return list(self.feature_names_)

    def get_missing_metadata_vector(self) -> NDArray[np.float32]:
        """Return canonical all-missing float32 vector of shape (d_meta,) for modality dropout."""
        self._check_fitted()
        return np.ascontiguousarray(self.transform({})[0], dtype=np.float32)

    def save(self, path: Path = DEFAULT_PREPROCESSOR_PATH) -> Path:
        """Atomically persist the fitted preprocessor to disk using joblib."""
        self._check_fitted()
        target = Path(path)
        ensure_dir(target.parent)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = Path(handle.name)
            joblib.dump(self, tmp_path)
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise
        return target

    @classmethod
    def load(cls, path: Path = DEFAULT_PREPROCESSOR_PATH) -> MetadataPreprocessor:
        """Load and validate a fitted MetadataPreprocessor saved with joblib."""
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"Missing fitted metadata preprocessor at {source}")
        loaded = joblib.load(source)
        if not isinstance(loaded, cls) or not loaded.is_fitted_:
            raise ValueError(f"Invalid or unfitted MetadataPreprocessor artifact at {source}")
        return loaded


def fit_metadata_preprocessor_from_labels(
    labels_df: pd.DataFrame,
    *,
    include_interactions: bool = True,
    include_age_missing: bool = True,
    expected_splits: Mapping[str, int] | None = None,
) -> MetadataPreprocessor:
    """Verify split disjointness, filter strictly to train rows, and fit MetadataPreprocessor."""
    verify_zero_leakage(labels_df, expected_splits=expected_splits)
    train_df = labels_df.loc[labels_df["split"] == "train"].reset_index(drop=True)
    return MetadataPreprocessor(
        include_interactions=include_interactions,
        include_age_missing=include_age_missing,
    ).fit(train_df)


def transform_metadata(
    df_or_dict: MetadataInput,
    preprocessor: MetadataPreprocessor | None = None,
    *,
    preprocessor_path: Path = DEFAULT_PREPROCESSOR_PATH,
) -> NDArray[np.float32]:
    """Transform clinical metadata into a contiguous float32 array of shape (N, d_meta)."""
    active = preprocessor if preprocessor is not None else MetadataPreprocessor.load(preprocessor_path)
    return active.transform(df_or_dict)

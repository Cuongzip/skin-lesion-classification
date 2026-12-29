"""Validation-only baseline models (Dummy, Metadata + LightGBM, Frozen Embedding + LR)."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

from src.config import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_SEED,
    EMBEDDINGS_DIR,
    EXPECTED_SPLIT_COUNTS,
    LABELS_CSV_PATH,
    NUM_CLASSES,
    REFERRAL_CLASS_INDICES,
)
from src.data.leakage_check import make_train_cv_splits, verify_zero_leakage
from src.features.metadata import DEFAULT_PREPROCESSOR_PATH, MetadataPreprocessor
from src.utils import ensure_dir, get_logger, seed_everything

logger = get_logger("src.models.baselines")

EmbeddingNorm = Literal["l2", "standard", "l2_standard"]

DEFAULT_BACKBONE: Final[str] = "mobilenetv3_large_100"
DEFAULT_LR_C_GRID: Final[tuple[float, ...]] = (0.01, 0.1, 1.0, 10.0)
DEFAULT_LGBM_PARAM_GRID: Final[tuple[dict[str, Any], ...]] = (
    {"learning_rate": 0.03, "max_depth": 4, "num_leaves": 15, "min_child_samples": 50, "n_estimators": 200},
    {"learning_rate": 0.05, "max_depth": 4, "num_leaves": 15, "min_child_samples": 50, "n_estimators": 200},
    {"learning_rate": 0.05, "max_depth": 4, "num_leaves": 15, "min_child_samples": 30, "n_estimators": 150},
    {"learning_rate": 0.05, "max_depth": 6, "num_leaves": 31, "min_child_samples": 60, "n_estimators": 200},
    {"learning_rate": 0.10, "max_depth": 4, "num_leaves": 15, "min_child_samples": 50, "n_estimators": 150},
    {"learning_rate": 0.03, "max_depth": 6, "num_leaves": 31, "min_child_samples": 40, "n_estimators": 250},
)

REFERENCE_BENCHMARKS: Final[dict[str, float]] = {
    "dummy_most_frequent": 0.125,
    "metadata_lightgbm": 0.28,
    "frozen_embedding_lr": 0.43,
    "frozen_embedding_metadata_lr": 0.48,
}


@dataclass(frozen=True)
class BaselineResult:
    """Validation evaluation summary and fitted artifacts for a baseline model."""

    model_name: str
    backbone: str | None
    eval_split: str
    best_params: dict[str, Any]
    cv_balanced_accuracy: float | None
    val_balanced_accuracy: float
    val_macro_f1: float
    val_accuracy: float
    val_mel_recall: float
    val_mel_roc_auc: float
    val_malignant_roc_auc: float
    benchmark_balanced_accuracy: float
    delta_vs_benchmark: float
    train_time_sec: float
    val_probabilities: NDArray[np.float64]
    val_predictions: NDArray[np.int64]
    estimator: Any
    preprocessor: MetadataPreprocessor | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize scalar validation metrics and tuned hyperparameters into a flat dict."""
        return {
            "model_name": self.model_name,
            "backbone": self.backbone or "-",
            "eval_split": self.eval_split,
            "best_params": json.dumps(self.best_params, sort_keys=True),
            "cv_balanced_accuracy": (
                round(self.cv_balanced_accuracy, 4) if self.cv_balanced_accuracy is not None else np.nan
            ),
            "val_balanced_accuracy": round(self.val_balanced_accuracy, 4),
            "val_macro_f1": round(self.val_macro_f1, 4),
            "val_accuracy": round(self.val_accuracy, 4),
            "val_mel_recall": round(self.val_mel_recall, 4),
            "val_mel_roc_auc": round(self.val_mel_roc_auc, 4),
            "val_malignant_roc_auc": round(self.val_malignant_roc_auc, 4),
            "benchmark_balanced_accuracy": round(self.benchmark_balanced_accuracy, 4),
            "delta_vs_benchmark": round(self.delta_vs_benchmark, 4),
            "train_time_sec": round(self.train_time_sec, 2),
        }


def _assert_eval_split_allowed(eval_split: str) -> None:
    # Test set remains strictly locked during baseline evaluation and model selection.
    if eval_split == "test":
        raise ValueError("Test split is locked during baseline evaluation; evaluate strictly on 'val'.")
    if eval_split != "val":
        raise ValueError(f"Baselines must be evaluated on split == 'val', got: {eval_split!r}")


def _prepare_train_val_splits(
    labels_df: pd.DataFrame,
    *,
    eval_split: str = "val",
    expected_splits: Mapping[str, int] | None = None,
    verify_leakage: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, NDArray[np.int64], NDArray[np.int64]]:
    _assert_eval_split_allowed(eval_split)
    if verify_leakage:
        verify_zero_leakage(labels_df, expected_splits=expected_splits)

    train_df = labels_df.loc[labels_df["split"] == "train"].reset_index(drop=True)
    val_df = labels_df.loc[labels_df["split"] == eval_split].reset_index(drop=True)
    if train_df.empty:
        raise ValueError("Cannot train baselines without 'train' rows.")
    if val_df.empty:
        raise ValueError(f"Cannot evaluate baselines without '{eval_split}' rows.")

    y_train = train_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_val = val_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    return train_df, val_df, y_train, y_val


def _validate_split_df_targets(split_df: pd.DataFrame) -> tuple[NDArray[np.str_], NDArray[np.int64]]:
    """Validate required split_df columns and extract clean image IDs and canonical int64 labels."""
    required_cols = {"image", "label"}
    missing_cols = sorted(required_cols - set(split_df.columns))
    if missing_cols:
        raise ValueError(f"split_df missing required columns: {missing_cols}")

    image_series = split_df["image"]
    if image_series.isna().any():
        raise ValueError("split_df column 'image' contains missing values.")
    normalized_ids = image_series.astype(str).str.strip()
    if (normalized_ids == "").any():
        raise ValueError("split_df column 'image' contains empty or whitespace-only values.")
    if not normalized_ids.is_unique:
        duplicate_ids = sorted(normalized_ids[normalized_ids.duplicated()].unique())[:5]
        raise ValueError(f"split_df column 'image' contains duplicate image IDs: {duplicate_ids}")

    label_series = split_df["label"]
    if label_series.isna().any():
        raise ValueError("split_df column 'label' contains missing values.")
    invalid_mask = ~label_series.isin(CLASS_NAMES)
    if invalid_mask.any():
        invalid_values = sorted({repr(val) for val in label_series[invalid_mask].tolist()})[:5]
        raise ValueError(f"split_df column 'label' contains invalid class labels: {invalid_values}")

    expected_ids: NDArray[np.str_] = normalized_ids.to_numpy(dtype=str)
    expected_labels: NDArray[np.int64] = label_series.astype(object).map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    return expected_ids, expected_labels


def load_split_h2_embeddings(
    split_df: pd.DataFrame,
    *,
    split: str,
    backbone_name: str = DEFAULT_BACKBONE,
    embeddings_dir: Path = EMBEDDINGS_DIR,
) -> tuple[str, NDArray[np.float32]]:
    """Load and verify train/val frozen embeddings against split_df row order and canonical labels."""
    if split == "test":
        raise ValueError("Test split embeddings are locked during baseline runs; only 'train' and 'val' are allowed.")
    if split not in ("train", "val"):
        raise ValueError(f"Expected split in ('train', 'val'), got: {split!r}")
    if split_df.empty:
        raise ValueError(f"split_df for split '{split}' must not be empty.")
    if "split" in split_df.columns:
        if split_df["split"].isna().any():
            raise ValueError(f"split_df column 'split' contains missing values for '{split}'.")
        present_splits = set(split_df["split"].astype(str).unique())
        if present_splits != {split}:
            raise ValueError(f"split_df contains rows outside '{split}': {sorted(present_splits)}")

    expected_ids, expected_labels = _validate_split_df_targets(split_df)

    from src.data.dataset import canonicalize_backbone_name
    from src.features.extract_embeddings import H2_REQUIRED_KEYS, get_embedding_cache_path, validate_h2_arrays

    canonical = canonicalize_backbone_name(backbone_name)
    npz_path = get_embedding_cache_path(canonical, split, embeddings_dir)
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing H2 embedding cache at {npz_path}")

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
    if embeddings.shape[0] != len(split_df):
        raise ValueError(f"{npz_path.name}: row count {embeddings.shape[0]} does not match split_df ({len(split_df)}).")
    return canonical, np.ascontiguousarray(embeddings, dtype=np.float32)


def _align_class_probabilities(
    probs: Any,
    classes: Any,
) -> NDArray[np.float64]:
    """Align estimator probabilities into canonical (N, 8) columns matching CLASS_NAMES."""
    raw = np.asarray(probs, dtype=np.float64)
    aligned = np.zeros((raw.shape[0], NUM_CLASSES), dtype=np.float64)
    for col_idx, cls_idx in enumerate(np.asarray(classes, dtype=np.int64).tolist()):
        if not 0 <= cls_idx < NUM_CLASSES:
            raise ValueError(f"Class index {cls_idx} outside [0, {NUM_CLASSES - 1}].")
        aligned[:, cls_idx] = raw[:, col_idx]
    return aligned


def compute_baseline_metrics(
    y_true: NDArray[np.int64],
    y_proba: NDArray[np.float64],
) -> dict[str, float]:
    """Compute validation multiclass and referral-group screening metrics from aligned 8-class probabilities."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    proba_arr = np.asarray(y_proba, dtype=np.float64)

    if proba_arr.ndim != 2 or proba_arr.shape != (len(y_true_arr), NUM_CLASSES):
        raise ValueError(f"Expected y_proba shape ({len(y_true_arr)}, {NUM_CLASSES}), got {proba_arr.shape}")
    if not np.isfinite(proba_arr).all():
        raise ValueError("y_proba contains non-finite values.")
    if (proba_arr < -1e-9).any():
        raise ValueError("y_proba contains negative probabilities.")
    if not np.allclose(proba_arr.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("y_proba rows must sum to 1.0.")

    y_pred = np.argmax(proba_arr, axis=1).astype(np.int64)
    bal_acc = float(balanced_accuracy_score(y_true_arr, y_pred))
    macro_f1 = float(f1_score(y_true_arr, y_pred, labels=list(range(NUM_CLASSES)), average="macro", zero_division=0))
    acc = float(accuracy_score(y_true_arr, y_pred))

    mel_idx = CLASS_TO_IDX["MEL"]
    y_mel = (y_true_arr == mel_idx).astype(np.int64)
    y_pred_mel = (y_pred == mel_idx).astype(np.int64)
    mel_recall = float(recall_score(y_mel, y_pred_mel, zero_division=0))
    mel_auc = float(roc_auc_score(y_mel, proba_arr[:, mel_idx])) if np.unique(y_mel).size == 2 else float("nan")

    y_mal = np.isin(y_true_arr, REFERRAL_CLASS_INDICES).astype(np.int64)
    p_mal = proba_arr[:, list(REFERRAL_CLASS_INDICES)].sum(axis=1)
    mal_auc = float(roc_auc_score(y_mal, p_mal)) if np.unique(y_mal).size == 2 else float("nan")

    return {
        "val_balanced_accuracy": bal_acc,
        "val_macro_f1": macro_f1,
        "val_accuracy": acc,
        "val_mel_recall": mel_recall,
        "val_mel_roc_auc": mel_auc,
        "val_malignant_roc_auc": mal_auc,
    }


def _build_embedding_normalizer(norm_mode: EmbeddingNorm) -> Any:
    if norm_mode == "l2":
        return Normalizer(norm="l2")
    if norm_mode == "standard":
        return StandardScaler()
    if norm_mode == "l2_standard":
        return Pipeline([("l2", Normalizer(norm="l2")), ("scaler", StandardScaler())])
    raise ValueError(f"Unsupported embedding_norm {norm_mode!r}; expected 'l2', 'standard', or 'l2_standard'.")


def _build_result(
    *,
    model_name: str,
    backbone: str | None,
    eval_split: str,
    best_params: dict[str, Any],
    cv_balanced_accuracy: float | None,
    y_val: NDArray[np.int64],
    val_proba: NDArray[np.float64],
    train_time_sec: float,
    estimator: Any,
    preprocessor: MetadataPreprocessor | None = None,
) -> BaselineResult:
    metrics = compute_baseline_metrics(y_val, val_proba)
    val_pred = np.argmax(val_proba, axis=1).astype(np.int64)
    benchmark = REFERENCE_BENCHMARKS[model_name]
    return BaselineResult(
        model_name=model_name,
        backbone=backbone,
        eval_split=eval_split,
        best_params=best_params,
        cv_balanced_accuracy=cv_balanced_accuracy,
        val_balanced_accuracy=metrics["val_balanced_accuracy"],
        val_macro_f1=metrics["val_macro_f1"],
        val_accuracy=metrics["val_accuracy"],
        val_mel_recall=metrics["val_mel_recall"],
        val_mel_roc_auc=metrics["val_mel_roc_auc"],
        val_malignant_roc_auc=metrics["val_malignant_roc_auc"],
        benchmark_balanced_accuracy=benchmark,
        delta_vs_benchmark=metrics["val_balanced_accuracy"] - benchmark,
        train_time_sec=train_time_sec,
        val_probabilities=val_proba,
        val_predictions=val_pred,
        estimator=estimator,
        preprocessor=preprocessor,
    )


def run_dummy_baseline(
    labels_df: pd.DataFrame,
    *,
    eval_split: str = "val",
    expected_splits: Mapping[str, int] | None = None,
    seed: int = DEFAULT_SEED,
    _verify_leakage: bool = True,
) -> BaselineResult:
    """Fit majority-class DummyClassifier on train and evaluate strictly on val."""
    seed_everything(seed)
    t0 = time.perf_counter()
    train_df, val_df, y_train, y_val = _prepare_train_val_splits(
        labels_df,
        eval_split=eval_split,
        expected_splits=expected_splits,
        verify_leakage=_verify_leakage,
    )

    dummy_x_train = np.zeros((len(train_df), 1), dtype=np.float32)
    dummy_x_val = np.zeros((len(val_df), 1), dtype=np.float32)

    clf = DummyClassifier(strategy="most_frequent", random_state=seed)
    clf.fit(dummy_x_train, y_train)
    val_proba = _align_class_probabilities(clf.predict_proba(dummy_x_val), clf.classes_)
    elapsed = time.perf_counter() - t0

    return _build_result(
        model_name="dummy_most_frequent",
        backbone=None,
        eval_split=eval_split,
        best_params={"strategy": "most_frequent"},
        cv_balanced_accuracy=None,
        y_val=y_val,
        val_proba=val_proba,
        train_time_sec=elapsed,
        estimator=clf,
    )


def run_metadata_lightgbm_baseline(
    labels_df: pd.DataFrame,
    *,
    eval_split: str = "val",
    include_interactions: bool = True,
    param_grid: Sequence[Mapping[str, Any]] | None = None,
    cv_splits: int = 5,
    expected_splits: Mapping[str, int] | None = None,
    seed: int = DEFAULT_SEED,
    _verify_leakage: bool = True,
) -> BaselineResult:
    """Screen LightGBM hyperparameters via train-only StratifiedGroupKFold and evaluate on val."""
    seed_everything(seed)
    t0 = time.perf_counter()
    train_df, val_df, y_train, y_val = _prepare_train_val_splits(
        labels_df,
        eval_split=eval_split,
        expected_splits=expected_splits,
        verify_leakage=_verify_leakage,
    )

    grid = [dict(cfg) for cfg in (param_grid if param_grid is not None else DEFAULT_LGBM_PARAM_GRID)]
    if not grid:
        raise ValueError("param_grid must contain at least one LightGBM configuration.")

    folds = make_train_cv_splits(train_df, n_splits=cv_splits, shuffle=True, seed=seed)
    # Fit metadata preprocessor inside each fold so no fold-val statistics leak into training folds.
    fold_matrices: list[tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.float32], NDArray[np.int64]]] = []
    for fold_tr_idx, fold_va_idx in folds:
        fold_prep = MetadataPreprocessor(include_interactions=include_interactions)
        x_fold_tr = fold_prep.fit_transform(train_df.iloc[fold_tr_idx].reset_index(drop=True))
        x_fold_va = fold_prep.transform(train_df.iloc[fold_va_idx].reset_index(drop=True))
        fold_matrices.append((x_fold_tr, y_train[fold_tr_idx], x_fold_va, y_train[fold_va_idx]))

    base_params: dict[str, Any] = {
        "class_weight": "balanced",
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "random_state": seed,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": 1,
        "verbosity": -1,
    }
    best_score = -1.0
    best_cfg = dict(grid[0])
    for cfg in grid:
        fold_scores: list[float] = []
        for x_fold_tr, y_fold_tr, x_fold_va, y_fold_va in fold_matrices:
            clf = lgb.LGBMClassifier(**{**base_params, **cfg})
            clf.fit(x_fold_tr, y_fold_tr)
            fold_preds = np.asarray(clf.predict(x_fold_va), dtype=np.int64)
            fold_scores.append(float(balanced_accuracy_score(y_fold_va, fold_preds)))
        mean_score = float(np.mean(fold_scores))
        if mean_score > best_score:
            best_score = mean_score
            best_cfg = dict(cfg)

    preprocessor = MetadataPreprocessor(include_interactions=include_interactions)
    x_train = preprocessor.fit_transform(train_df)
    x_val = preprocessor.transform(val_df)

    final_clf = lgb.LGBMClassifier(**{**base_params, **best_cfg})
    final_clf.fit(x_train, y_train)
    val_proba = _align_class_probabilities(final_clf.predict_proba(x_val), final_clf.classes_)
    elapsed = time.perf_counter() - t0

    best_params = {**best_cfg, "include_interactions": include_interactions}
    return _build_result(
        model_name="metadata_lightgbm",
        backbone=None,
        eval_split=eval_split,
        best_params=best_params,
        cv_balanced_accuracy=best_score,
        y_val=y_val,
        val_proba=val_proba,
        train_time_sec=elapsed,
        estimator=final_clf,
        preprocessor=preprocessor,
    )


def run_frozen_embedding_lr_baseline(
    labels_df: pd.DataFrame,
    *,
    backbone_name: str = DEFAULT_BACKBONE,
    embeddings_dir: Path = EMBEDDINGS_DIR,
    eval_split: str = "val",
    include_metadata: bool = False,
    include_interactions: bool = True,
    embedding_norm: EmbeddingNorm = "l2",
    c_grid: Sequence[float] = DEFAULT_LR_C_GRID,
    max_iter: int = 500,
    cv_splits: int = 5,
    expected_splits: Mapping[str, int] | None = None,
    seed: int = DEFAULT_SEED,
    _verify_leakage: bool = True,
) -> BaselineResult:
    """Screen LogisticRegression C via train-only StratifiedGroupKFold on frozen embeddings (+ optional metadata)."""
    seed_everything(seed)
    t0 = time.perf_counter()
    train_df, val_df, y_train, y_val = _prepare_train_val_splits(
        labels_df,
        eval_split=eval_split,
        expected_splits=expected_splits,
        verify_leakage=_verify_leakage,
    )
    c_values = [float(c) for c in c_grid]
    if not c_values or any(c <= 0.0 for c in c_values):
        raise ValueError(f"c_grid must contain positive floats, got: {c_values}")

    canonical_backbone, emb_train = load_split_h2_embeddings(
        train_df,
        split="train",
        backbone_name=backbone_name,
        embeddings_dir=embeddings_dir,
    )
    _, emb_val = load_split_h2_embeddings(
        val_df,
        split=eval_split,
        backbone_name=canonical_backbone,
        embeddings_dir=embeddings_dir,
    )

    folds = make_train_cv_splits(train_df, n_splits=cv_splits, shuffle=True, seed=seed)
    fold_matrices: list[tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.float32], NDArray[np.int64]]] = []
    for fold_tr_idx, fold_va_idx in folds:
        fold_norm = _build_embedding_normalizer(embedding_norm)
        x_emb_tr = np.asarray(fold_norm.fit_transform(emb_train[fold_tr_idx]), dtype=np.float32)
        x_emb_va = np.asarray(fold_norm.transform(emb_train[fold_va_idx]), dtype=np.float32)
        if include_metadata:
            fold_prep = MetadataPreprocessor(include_interactions=include_interactions)
            x_meta_tr = fold_prep.fit_transform(train_df.iloc[fold_tr_idx].reset_index(drop=True))
            x_meta_va = fold_prep.transform(train_df.iloc[fold_va_idx].reset_index(drop=True))
            x_fold_tr = np.ascontiguousarray(np.hstack([x_emb_tr, x_meta_tr]), dtype=np.float32)
            x_fold_va = np.ascontiguousarray(np.hstack([x_emb_va, x_meta_va]), dtype=np.float32)
        else:
            x_fold_tr = np.ascontiguousarray(x_emb_tr, dtype=np.float32)
            x_fold_va = np.ascontiguousarray(x_emb_va, dtype=np.float32)
        fold_matrices.append((x_fold_tr, y_train[fold_tr_idx], x_fold_va, y_train[fold_va_idx]))

    best_score = -1.0
    best_c = c_values[0]
    for c_val in c_values:
        fold_scores: list[float] = []
        for x_fold_tr, y_fold_tr, x_fold_va, y_fold_va in fold_matrices:
            clf = LogisticRegression(
                C=c_val,
                class_weight="balanced",
                solver="lbfgs",
                max_iter=max_iter,
                tol=1e-3,
                random_state=seed,
            )
            clf.fit(x_fold_tr, y_fold_tr)
            fold_preds = np.asarray(clf.predict(x_fold_va), dtype=np.int64)
            fold_scores.append(float(balanced_accuracy_score(y_fold_va, fold_preds)))
        mean_score = float(np.mean(fold_scores))
        if mean_score > best_score:
            best_score = mean_score
            best_c = c_val

    final_clf = LogisticRegression(
        C=best_c,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=max_iter,
        tol=1e-3,
        random_state=seed,
    )
    preprocessor: MetadataPreprocessor | None = None
    if include_metadata:
        preprocessor = MetadataPreprocessor(include_interactions=include_interactions)
        x_train_meta = preprocessor.fit_transform(train_df)
        x_val_meta = preprocessor.transform(val_df)
        emb_dim = int(emb_train.shape[1])
        meta_dim = int(x_train_meta.shape[1])
        x_train = np.ascontiguousarray(np.hstack([emb_train, x_train_meta]), dtype=np.float32)
        x_val = np.ascontiguousarray(np.hstack([emb_val, x_val_meta]), dtype=np.float32)
        # Normalize only embedding columns so appended metadata stays in its fitted scale.
        feature_transformer = ColumnTransformer(
            transformers=[
                ("embedding_norm", _build_embedding_normalizer(embedding_norm), slice(0, emb_dim)),
                ("metadata", "passthrough", slice(emb_dim, emb_dim + meta_dim)),
            ],
            remainder="drop",
            sparse_threshold=0.0,
            verbose_feature_names_out=False,
        )
        estimator = Pipeline([("features", feature_transformer), ("classifier", final_clf)])
    else:
        x_train = np.ascontiguousarray(emb_train, dtype=np.float32)
        x_val = np.ascontiguousarray(emb_val, dtype=np.float32)
        estimator = Pipeline([("normalizer", _build_embedding_normalizer(embedding_norm)), ("classifier", final_clf)])

    estimator.fit(x_train, y_train)
    val_proba = _align_class_probabilities(estimator.predict_proba(x_val), estimator.classes_)
    elapsed = time.perf_counter() - t0

    model_name = "frozen_embedding_metadata_lr" if include_metadata else "frozen_embedding_lr"
    best_params: dict[str, Any] = {
        "C": best_c,
        "embedding_norm": embedding_norm,
        "include_metadata": include_metadata,
    }
    if include_metadata:
        best_params["include_interactions"] = include_interactions

    return _build_result(
        model_name=model_name,
        backbone=canonical_backbone,
        eval_split=eval_split,
        best_params=best_params,
        cv_balanced_accuracy=best_score,
        y_val=y_val,
        val_proba=val_proba,
        train_time_sec=elapsed,
        estimator=estimator,
        preprocessor=preprocessor,
    )


def results_to_dataframe(results: Sequence[BaselineResult]) -> pd.DataFrame:
    """Convert a sequence of BaselineResult objects into a formatted summary DataFrame."""
    return pd.DataFrame([res.to_summary_dict() for res in results])


def run_all_baselines(
    labels_df: pd.DataFrame,
    *,
    backbone_name: str = DEFAULT_BACKBONE,
    embeddings_dir: Path = EMBEDDINGS_DIR,
    eval_split: str = "val",
    include_interactions: bool = True,
    embedding_norm: EmbeddingNorm = "l2",
    c_grid: Sequence[float] = DEFAULT_LR_C_GRID,
    lgbm_param_grid: Sequence[Mapping[str, Any]] | None = None,
    max_iter: int = 500,
    cv_splits: int = 5,
    expected_splits: Mapping[str, int] | None = None,
    save_preprocessor_path: Path | None = None,
    seed: int = DEFAULT_SEED,
) -> tuple[list[BaselineResult], pd.DataFrame]:
    """Run all four baseline configurations on train/val and return results plus summary table."""
    seed_everything(seed)
    _assert_eval_split_allowed(eval_split)
    verify_zero_leakage(labels_df, expected_splits=expected_splits)

    dummy_res = run_dummy_baseline(
        labels_df,
        eval_split=eval_split,
        seed=seed,
        _verify_leakage=False,
    )
    lgbm_res = run_metadata_lightgbm_baseline(
        labels_df,
        eval_split=eval_split,
        include_interactions=include_interactions,
        param_grid=lgbm_param_grid,
        cv_splits=cv_splits,
        seed=seed,
        _verify_leakage=False,
    )
    img_lr_res = run_frozen_embedding_lr_baseline(
        labels_df,
        backbone_name=backbone_name,
        embeddings_dir=embeddings_dir,
        eval_split=eval_split,
        include_metadata=False,
        embedding_norm=embedding_norm,
        c_grid=c_grid,
        max_iter=max_iter,
        cv_splits=cv_splits,
        seed=seed,
        _verify_leakage=False,
    )
    mm_lr_res = run_frozen_embedding_lr_baseline(
        labels_df,
        backbone_name=backbone_name,
        embeddings_dir=embeddings_dir,
        eval_split=eval_split,
        include_metadata=True,
        include_interactions=include_interactions,
        embedding_norm=embedding_norm,
        c_grid=c_grid,
        max_iter=max_iter,
        cv_splits=cv_splits,
        seed=seed,
        _verify_leakage=False,
    )

    if save_preprocessor_path is not None and lgbm_res.preprocessor is not None:
        lgbm_res.preprocessor.save(save_preprocessor_path)

    results = [dummy_res, lgbm_res, img_lr_res, mm_lr_res]
    return results, results_to_dataframe(results)


def _save_csv_atomically(df: pd.DataFrame, output_path: Path) -> Path:
    ensure_dir(output_path.parent)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            df.to_csv(handle, index=False)
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return output_path


def _resolve_cli_paths(
    data_dir: Path | None,
    labels_csv: Path | None,
    embeddings_dir: Path | None,
) -> tuple[Path, Path]:
    if data_dir is not None:
        raw_labels = data_dir / "raw" / "labels.csv"
        direct_labels = data_dir / "labels.csv"
        resolved_labels = (
            labels_csv if labels_csv is not None else (raw_labels if raw_labels.is_file() else direct_labels)
        )
        resolved_emb = embeddings_dir if embeddings_dir is not None else (data_dir / "embeddings")
        return resolved_labels, resolved_emb

    resolved_labels = labels_csv if labels_csv is not None else LABELS_CSV_PATH
    resolved_emb = embeddings_dir if embeddings_dir is not None else EMBEDDINGS_DIR
    return resolved_labels, resolved_emb


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for validation baseline evaluation."""
    parser = argparse.ArgumentParser(description="Fit baselines on training data and evaluate on the validation split.")
    parser.add_argument(
        "--data-dir", type=Path, default=None, help="Dataset root containing raw/labels.csv and embeddings/."
    )
    parser.add_argument("--labels-csv", type=Path, default=None, help="Explicit path to labels.csv.")
    parser.add_argument(
        "--embeddings-dir", type=Path, default=None, help="Directory containing frozen <backbone>_<split>.npz files."
    )
    parser.add_argument("--backbone", type=str, default=DEFAULT_BACKBONE, help="Frozen embedding backbone name.")
    parser.add_argument(
        "--embedding-norm",
        choices=("l2", "standard", "l2_standard"),
        default="l2",
        help="Normalization applied to frozen embeddings (fit on train only).",
    )
    parser.add_argument("--no-interactions", action="store_true", help="Disable FE-1 clinical age/site interactions.")
    parser.add_argument("--cv-splits", type=int, default=5, help="StratifiedGroupKFold splits on train.")
    parser.add_argument("--max-iter", type=int, default=500, help="Maximum iterations for LogisticRegression.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Global random seed.")
    parser.add_argument(
        "--save-preprocessor",
        nargs="?",
        const=DEFAULT_PREPROCESSOR_PATH,
        default=None,
        type=Path,
        help="Optional path to save fitted MetadataPreprocessor (.joblib).",
    )
    parser.add_argument("--output-csv", type=Path, default=None, help="Optional path to write validation summary CSV.")
    parser.add_argument(
        "--allow-custom-splits",
        action="store_true",
        help="Skip fixed 20308/2448/2575 split count check for synthetic or subset CSVs.",
    )
    args = parser.parse_args(argv)
    if args.cv_splits < 2:
        parser.error("--cv-splits must be >= 2")
    if args.max_iter < 10:
        parser.error("--max-iter must be >= 10")
    return args


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for fitting all four baseline configurations on train and evaluating on val."""
    args = parse_args(argv)
    labels_path, emb_dir = _resolve_cli_paths(args.data_dir, args.labels_csv, args.embeddings_dir)
    if not labels_path.is_file():
        raise FileNotFoundError(f"Missing labels.csv at {labels_path}")

    # Preserve literal placeholder strings so leakage verification catches upstream fillna artifacts.
    labels_df = pd.read_csv(labels_path, keep_default_na=False, na_values=[""])
    expected_splits = None if args.allow_custom_splits else EXPECTED_SPLIT_COUNTS

    _, summary_df = run_all_baselines(
        labels_df,
        backbone_name=args.backbone,
        embeddings_dir=emb_dir,
        eval_split="val",
        include_interactions=not args.no_interactions,
        embedding_norm=args.embedding_norm,
        max_iter=args.max_iter,
        cv_splits=args.cv_splits,
        expected_splits=expected_splits,
        save_preprocessor_path=args.save_preprocessor,
        seed=args.seed,
    )

    if args.output_csv is not None:
        _save_csv_atomically(summary_df, args.output_csv)
        logger.info("Saved baseline summary CSV to %s", args.output_csv)

    display_cols = [
        "model_name",
        "backbone",
        "val_balanced_accuracy",
        "benchmark_balanced_accuracy",
        "delta_vs_benchmark",
        "val_macro_f1",
        "val_accuracy",
        "val_mel_recall",
        "val_mel_roc_auc",
        "val_malignant_roc_auc",
    ]
    print(summary_df[display_cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

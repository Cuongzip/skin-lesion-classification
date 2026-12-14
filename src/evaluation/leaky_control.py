"""Isolated image-level leaky-split control experiment (SP 9) separated from production workflows."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline

from src.config import (
    CLASS_TO_IDX,
    DEFAULT_SEED,
    EMBEDDINGS_DIR,
    EXPECTED_SPLIT_COUNTS,
    FORBIDDEN_LESION_PLACEHOLDERS,
    LABELS_CSV_PATH,
    LEAKY_CONTROL_PREFIX,
    MODELS_DIR,
    RAW_DATA_DIR,
    SPLIT_NAMES,
    TABLES_DIR,
)
from src.data.dataset import canonicalize_backbone_name
from src.data.leakage_check import LeakageAuditError, normalize_optional_lesion_ids, verify_zero_leakage
from src.evaluation.calibration import apply_temperature_scaling, predict_checkpoint_logits
from src.evaluation.metrics import (
    build_malignant_targets,
    compute_multiclass_summary,
    compute_referral_probabilities,
)
from src.evaluation.thresholding import _save_csv_atomically
from src.features.extract_embeddings import (
    H2_REQUIRED_KEYS,
    get_embedding_cache_path,
    resolve_device,
    validate_h2_arrays,
)
from src.models.baselines import (
    EmbeddingNorm,
    _align_class_probabilities,
    _build_embedding_normalizer,
    _validate_split_df_targets,
)
from src.training.losses import VALID_IMBALANCE_STRATEGIES, ImbalanceStrategy
from src.training.trainer import TrainConfig, train_two_stage_visual_model
from src.utils import format_display_path, get_logger, seed_everything

logger = get_logger("src.evaluation.leaky_control")

LeakyModelFamily = Literal["frozen_lr", "efficientnet_b0"]

LEAKY_CONTROL_DEFAULT_OUTPUT_CSV: Final[Path] = TABLES_DIR / "leakage_comparison.csv"
LEAKY_CONTROL_SPLIT_TAG: Final[str] = f"{LEAKY_CONTROL_PREFIX}image_stratified_split"
LEAKY_CONTROL_VALID_MODELS: Final[tuple[str, ...]] = ("frozen_lr", "efficientnet_b0")
LEAKY_CONTROL_DEFAULT_FROZEN_BACKBONES: Final[tuple[str, ...]] = (
    "mobilenetv3_large_100",
    "efficientnet_b0",
)

LEAKY_CONTROL_COLUMNS: Final[tuple[str, ...]] = (
    "experiment_id",
    "model_family",
    "backbone",
    "hyperparams",
    "seed",
    "n_total_images",
    "n_train",
    "n_val",
    "n_test",
    "clean_val_bal_acc",
    "clean_val_macro_f1",
    "clean_test_bal_acc",
    "clean_test_macro_f1",
    "clean_test_accuracy",
    "clean_test_mel_recall",
    "clean_test_malignant_roc_auc",
    "LEAKY_CONTROL_split_strategy",
    "LEAKY_CONTROL_val_bal_acc",
    "LEAKY_CONTROL_val_macro_f1",
    "LEAKY_CONTROL_test_bal_acc",
    "LEAKY_CONTROL_test_macro_f1",
    "LEAKY_CONTROL_test_accuracy",
    "LEAKY_CONTROL_test_mel_recall",
    "LEAKY_CONTROL_test_malignant_roc_auc",
    "LEAKY_CONTROL_bal_acc_delta",
    "LEAKY_CONTROL_macro_f1_delta",
    "LEAKY_CONTROL_accuracy_delta",
    "LEAKY_CONTROL_mel_recall_delta",
    "LEAKY_CONTROL_overlapping_lesion_count",
    "LEAKY_CONTROL_test_sibling_count",
    "LEAKY_CONTROL_test_non_sibling_count",
    "LEAKY_CONTROL_test_sibling_rate",
    "LEAKY_CONTROL_test_sibling_rate_pct",
    "LEAKY_CONTROL_test_sibling_bal_acc",
    "LEAKY_CONTROL_test_sibling_macro_f1",
    "LEAKY_CONTROL_test_non_sibling_bal_acc",
    "LEAKY_CONTROL_test_non_sibling_macro_f1",
    "LEAKY_CONTROL_sibling_vs_non_sibling_bal_acc_gap",
    "LEAKY_CONTROL_checkpoint",
    "runtime_sec",
    "notes",
)


@dataclass(frozen=True)
class LeakyEfficientNetConfig:
    """Shared hyperparameters for paired clean vs leaky two-stage EfficientNet-B0 runs."""

    backbone_name: str = "efficientnet_b0"
    imbalance_strategy: ImbalanceStrategy = "weighted_sampler"
    effective_beta: float = 0.999
    focal_gamma: float = 2.0
    sampler_power: float = 0.5
    label_smoothing: float = 0.0
    aug_level: str = "medium"
    stage1_epochs: int = 2
    stage2_epochs: int = 6
    patience: int = 5
    batch_size: int = 32
    grad_accum_steps: int = 1
    lr_stage1: float = 1e-3
    lr_backbone: float = 1e-4
    lr_head: float = 5e-4
    weight_decay: float = 1e-2
    head_dropout: float = 0.2
    drop_path_rate: float = 0.1
    use_amp: bool = True
    pretrained: bool = True
    num_workers: int = 0
    checkpoint_dir: Path = MODELS_DIR
    seed: int = DEFAULT_SEED

    def __post_init__(self) -> None:
        canonical = canonicalize_backbone_name(self.backbone_name)
        object.__setattr__(self, "backbone_name", canonical)
        if self.imbalance_strategy not in VALID_IMBALANCE_STRATEGIES:
            raise ValueError(
                f"Expected imbalance_strategy in {VALID_IMBALANCE_STRATEGIES}, got {self.imbalance_strategy!r}."
            )
        if self.stage1_epochs < 0 or self.stage2_epochs < 0 or (self.stage1_epochs + self.stage2_epochs) < 1:
            raise ValueError("stage1_epochs and stage2_epochs must be >= 0 with total epochs >= 1.")
        if self.patience < 1 or self.batch_size < 1 or self.grad_accum_steps < 1:
            raise ValueError("patience, batch_size, and grad_accum_steps must be >= 1.")
        if self.lr_stage1 <= 0 or self.lr_backbone <= 0 or self.lr_head <= 0:
            raise ValueError("Learning rates must be strictly positive.")
        if self.num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {self.num_workers}.")

    def to_params_dict(self) -> dict[str, Any]:
        """Serialize training hyperparameters into a JSON-compatible dictionary."""
        return {
            "aug_level": self.aug_level,
            "batch_size": self.batch_size,
            "drop_path_rate": self.drop_path_rate,
            "effective_beta": self.effective_beta,
            "focal_gamma": self.focal_gamma,
            "grad_accum_steps": self.grad_accum_steps,
            "head_dropout": self.head_dropout,
            "imbalance_strategy": self.imbalance_strategy,
            "label_smoothing": self.label_smoothing,
            "lr_backbone": self.lr_backbone,
            "lr_head": self.lr_head,
            "lr_stage1": self.lr_stage1,
            "patience": self.patience,
            "pretrained": self.pretrained,
            "sampler_power": self.sampler_power,
            "stage1_epochs": self.stage1_epochs,
            "stage2_epochs": self.stage2_epochs,
            "use_amp": self.use_amp,
            "weight_decay": self.weight_decay,
        }


@dataclass(frozen=True)
class LeakyControlResult:
    """Paired clean vs image-level leaky-split evaluation summary with sibling breakdown."""

    experiment_id: str
    model_family: str
    backbone: str
    hyperparams: dict[str, Any]
    seed: int
    n_total_images: int
    n_train: int
    n_val: int
    n_test: int
    clean_val_bal_acc: float
    clean_val_macro_f1: float
    clean_test_bal_acc: float
    clean_test_macro_f1: float
    clean_test_accuracy: float
    clean_test_mel_recall: float
    clean_test_malignant_roc_auc: float
    leaky_split_strategy: str
    leaky_val_bal_acc: float
    leaky_val_macro_f1: float
    leaky_test_bal_acc: float
    leaky_test_macro_f1: float
    leaky_test_accuracy: float
    leaky_test_mel_recall: float
    leaky_test_malignant_roc_auc: float
    leaky_bal_acc_delta: float
    leaky_macro_f1_delta: float
    leaky_accuracy_delta: float
    leaky_mel_recall_delta: float
    leaky_overlapping_lesion_count: int
    leaky_test_sibling_count: int
    leaky_test_non_sibling_count: int
    leaky_test_sibling_rate: float
    leaky_test_sibling_rate_pct: float
    leaky_test_sibling_bal_acc: float
    leaky_test_sibling_macro_f1: float
    leaky_test_non_sibling_bal_acc: float
    leaky_test_non_sibling_macro_f1: float
    leaky_sibling_vs_non_sibling_bal_acc_gap: float
    leaky_checkpoint: str
    runtime_sec: float
    notes: str

    def to_record(self) -> dict[str, Any]:
        """Serialize result fields into a flat CSV record with LEAKY_CONTROL_ prefixed leaky columns."""
        return {
            "experiment_id": self.experiment_id,
            "model_family": self.model_family,
            "backbone": self.backbone,
            "hyperparams": json.dumps(self.hyperparams, sort_keys=True),
            "seed": int(self.seed),
            "n_total_images": int(self.n_total_images),
            "n_train": int(self.n_train),
            "n_val": int(self.n_val),
            "n_test": int(self.n_test),
            "clean_val_bal_acc": round(self.clean_val_bal_acc, 6),
            "clean_val_macro_f1": round(self.clean_val_macro_f1, 6),
            "clean_test_bal_acc": round(self.clean_test_bal_acc, 6),
            "clean_test_macro_f1": round(self.clean_test_macro_f1, 6),
            "clean_test_accuracy": round(self.clean_test_accuracy, 6),
            "clean_test_mel_recall": round(self.clean_test_mel_recall, 6),
            "clean_test_malignant_roc_auc": round(self.clean_test_malignant_roc_auc, 6),
            "LEAKY_CONTROL_split_strategy": self.leaky_split_strategy,
            "LEAKY_CONTROL_val_bal_acc": round(self.leaky_val_bal_acc, 6),
            "LEAKY_CONTROL_val_macro_f1": round(self.leaky_val_macro_f1, 6),
            "LEAKY_CONTROL_test_bal_acc": round(self.leaky_test_bal_acc, 6),
            "LEAKY_CONTROL_test_macro_f1": round(self.leaky_test_macro_f1, 6),
            "LEAKY_CONTROL_test_accuracy": round(self.leaky_test_accuracy, 6),
            "LEAKY_CONTROL_test_mel_recall": round(self.leaky_test_mel_recall, 6),
            "LEAKY_CONTROL_test_malignant_roc_auc": round(self.leaky_test_malignant_roc_auc, 6),
            "LEAKY_CONTROL_bal_acc_delta": round(self.leaky_bal_acc_delta, 6),
            "LEAKY_CONTROL_macro_f1_delta": round(self.leaky_macro_f1_delta, 6),
            "LEAKY_CONTROL_accuracy_delta": round(self.leaky_accuracy_delta, 6),
            "LEAKY_CONTROL_mel_recall_delta": round(self.leaky_mel_recall_delta, 6),
            "LEAKY_CONTROL_overlapping_lesion_count": int(self.leaky_overlapping_lesion_count),
            "LEAKY_CONTROL_test_sibling_count": int(self.leaky_test_sibling_count),
            "LEAKY_CONTROL_test_non_sibling_count": int(self.leaky_test_non_sibling_count),
            "LEAKY_CONTROL_test_sibling_rate": round(self.leaky_test_sibling_rate, 6),
            "LEAKY_CONTROL_test_sibling_rate_pct": round(self.leaky_test_sibling_rate_pct, 2),
            "LEAKY_CONTROL_test_sibling_bal_acc": round(self.leaky_test_sibling_bal_acc, 6),
            "LEAKY_CONTROL_test_sibling_macro_f1": round(self.leaky_test_sibling_macro_f1, 6),
            "LEAKY_CONTROL_test_non_sibling_bal_acc": round(self.leaky_test_non_sibling_bal_acc, 6),
            "LEAKY_CONTROL_test_non_sibling_macro_f1": round(self.leaky_test_non_sibling_macro_f1, 6),
            "LEAKY_CONTROL_sibling_vs_non_sibling_bal_acc_gap": round(self.leaky_sibling_vs_non_sibling_bal_acc_gap, 6),
            "LEAKY_CONTROL_checkpoint": self.leaky_checkpoint,
            "runtime_sec": round(self.runtime_sec, 2),
            "notes": self.notes,
        }


def build_leaky_control_checkpoint_path(
    backbone_name: str,
    checkpoint_dir: Path = MODELS_DIR,
    *,
    tag: str = "leaky_image_split",
) -> Path:
    """Construct an isolated checkpoint path guaranteed to carry the LEAKY_CONTROL_ prefix."""
    canonical = canonicalize_backbone_name(backbone_name)
    cleaned_tag = tag.strip()
    if not cleaned_tag:
        raise ValueError("tag must be a non-empty string.")
    stem = cleaned_tag if cleaned_tag.startswith(LEAKY_CONTROL_PREFIX) else f"{LEAKY_CONTROL_PREFIX}{cleaned_tag}"
    path = Path(checkpoint_dir) / f"{stem}_{canonical}.pt"
    if not path.name.startswith(LEAKY_CONTROL_PREFIX):
        raise ValueError(f"Leaky control checkpoint filename must start with {LEAKY_CONTROL_PREFIX!r}.")
    return path


def build_leaky_efficientnet_train_configs(
    config: LeakyEfficientNetConfig,
) -> tuple[TrainConfig, TrainConfig]:
    """Build matched clean-split vs leaky-split TrainConfig pairs with LEAKY_CONTROL_ isolation."""
    common_kwargs: dict[str, Any] = {
        "backbone_name": config.backbone_name,
        "imbalance_strategy": config.imbalance_strategy,
        "effective_beta": config.effective_beta,
        "focal_gamma": config.focal_gamma,
        "sampler_power": config.sampler_power,
        "label_smoothing": config.label_smoothing,
        "aug_level": config.aug_level,
        "stage1_epochs": config.stage1_epochs,
        "stage2_epochs": config.stage2_epochs,
        "patience": config.patience,
        "batch_size": config.batch_size,
        "grad_accum_steps": config.grad_accum_steps,
        "lr_stage1": config.lr_stage1,
        "lr_backbone": config.lr_backbone,
        "lr_head": config.lr_head,
        "weight_decay": config.weight_decay,
        "head_dropout": config.head_dropout,
        "drop_path_rate": config.drop_path_rate,
        "use_metadata": False,
        "use_amp": config.use_amp,
        "pretrained": config.pretrained,
        "num_workers": config.num_workers,
        "seed": config.seed,
    }
    clean_cfg = TrainConfig(
        run_id=f"{LEAKY_CONTROL_PREFIX}clean_lesion_split_{config.backbone_name}",
        checkpoint_path=build_leaky_control_checkpoint_path(
            config.backbone_name,
            config.checkpoint_dir,
            tag="clean_lesion_split",
        ),
        notes="Isolated clean lesion-disjoint reference run for SP 9 leakage comparison.",
        **common_kwargs,
    )
    leaky_cfg = TrainConfig(
        run_id=f"{LEAKY_CONTROL_PREFIX}leaky_image_split_{config.backbone_name}",
        checkpoint_path=build_leaky_control_checkpoint_path(
            config.backbone_name,
            config.checkpoint_dir,
            tag="leaky_image_split",
        ),
        notes="Isolated leaky image-level StratifiedShuffleSplit control run (SP 9).",
        **common_kwargs,
    )
    return clean_cfg, leaky_cfg


def build_leaky_image_split(
    labels_df: pd.DataFrame,
    *,
    split_counts: Mapping[str, int] | None = None,
    expected_splits: Mapping[str, int] | None = EXPECTED_SPLIT_COUNTS,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Repartition all verified images via image-level StratifiedShuffleSplit ignoring lesion_id."""
    verify_zero_leakage(labels_df, expected_splits=expected_splits)
    work_df = labels_df.reset_index(drop=True).copy()
    n_total = len(work_df)

    if split_counts is None:
        target_counts = {name: int((work_df["split"] == name).sum()) for name in SPLIT_NAMES}
    else:
        if set(split_counts.keys()) != set(SPLIT_NAMES):
            raise ValueError(f"split_counts must contain exact keys {SPLIT_NAMES}, got {sorted(split_counts.keys())}.")
        target_counts = {name: int(split_counts[name]) for name in SPLIT_NAMES}

    if any(count < 1 for count in target_counts.values()):
        raise ValueError(f"All split counts must be >= 1, got {target_counts}.")
    if sum(target_counts.values()) != n_total:
        raise ValueError(f"Sum of split_counts ({sum(target_counts.values())}) must equal total rows ({n_total}).")

    y_all = work_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    n_test = target_counts["test"]
    n_val = target_counts["val"]

    # Split test out first, then partition train vs val so exact target counts and class proportions match.
    sss_test = StratifiedShuffleSplit(n_splits=1, test_size=n_test, random_state=seed)
    train_val_idx, test_idx = next(sss_test.split(np.zeros(n_total, dtype=np.int8), y_all))

    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=n_val, random_state=seed + 1)
    rel_train_idx, rel_val_idx = next(sss_val.split(np.zeros(len(train_val_idx), dtype=np.int8), y_all[train_val_idx]))
    train_idx = train_val_idx[rel_train_idx]
    val_idx = train_val_idx[rel_val_idx]

    leaky_splits = np.empty(n_total, dtype=object)
    leaky_splits[train_idx] = "train"
    leaky_splits[val_idx] = "val"
    leaky_splits[test_idx] = "test"

    work_df["LEAKY_CONTROL_original_split"] = work_df["split"].astype(str)
    work_df["LEAKY_CONTROL_split"] = pd.Series(leaky_splits, index=work_df.index, dtype="object")
    work_df["split"] = work_df["LEAKY_CONTROL_split"]
    return work_df


def identify_test_train_siblings(leaky_df: pd.DataFrame) -> tuple[NDArray[np.bool_], int]:
    """Identify test images sharing a non-null lesion_id with train without merging missing lesion IDs."""
    required = {"split", "lesion_id"}
    missing_cols = sorted(required - set(leaky_df.columns))
    if missing_cols:
        raise LeakageAuditError(f"Missing required columns for sibling detection: {missing_cols}")
    if leaky_df.empty:
        raise LeakageAuditError("Cannot identify test-train siblings on an empty DataFrame.")

    lesions = normalize_optional_lesion_ids(leaky_df["lesion_id"])
    known_values = lesions.dropna().astype(str)
    if not known_values.empty:
        bad_placeholders = sorted(known_values[known_values.str.lower().isin(FORBIDDEN_LESION_PLACEHOLDERS)].unique())
        if bad_placeholders:
            raise LeakageAuditError(f"Forbidden placeholder lesion_id detected (avoid .fillna): {bad_placeholders[:5]}")

    train_mask = leaky_df["split"].astype(str) == "train"
    test_mask = leaky_df["split"].astype(str) == "test"
    if not train_mask.any() or not test_mask.any():
        raise LeakageAuditError("Both 'train' and 'test' rows are required to identify lesion siblings.")

    # Never call .fillna("unknown"): missing lesion_ids remain NA and never match across splits.
    train_known_lesions = set(lesions.loc[train_mask].dropna().astype(str))
    test_lesions = lesions.loc[test_mask]
    has_sibling_mask = (test_lesions.notna() & test_lesions.astype(str).isin(train_known_lesions)).to_numpy(dtype=bool)
    test_known_lesions = set(test_lesions.dropna().astype(str))
    overlapping_lesion_count = len(train_known_lesions & test_known_lesions)
    return has_sibling_mask, overlapping_lesion_count


def load_full_h2_embeddings(
    labels_df: pd.DataFrame,
    *,
    backbone_name: str = "mobilenetv3_large_100",
    embeddings_dir: Path = EMBEDDINGS_DIR,
    expected_splits: Mapping[str, int] | None = EXPECTED_SPLIT_COUNTS,
) -> tuple[str, NDArray[np.float32]]:
    """Load and verify train/val/test H2 embedding caches aligned row-for-row with labels_df."""
    verify_zero_leakage(labels_df, expected_splits=expected_splits)
    canonical = canonicalize_backbone_name(backbone_name)

    full_embeddings: NDArray[np.float32] | None = None
    expected_dim: int | None = None

    for split_name in SPLIT_NAMES:
        split_mask = (labels_df["split"].astype(str) == split_name).to_numpy()
        split_df = labels_df.loc[split_mask].reset_index(drop=True)
        expected_ids, expected_labels = _validate_split_df_targets(split_df)

        npz_path = get_embedding_cache_path(canonical, split_name, embeddings_dir)
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing H2 embedding cache at {npz_path}")

        with np.load(npz_path, allow_pickle=False) as archive:
            actual_keys = set(archive.files)
            if actual_keys != H2_REQUIRED_KEYS:
                raise ValueError(
                    f"{npz_path.name}: expected keys {sorted(H2_REQUIRED_KEYS)}, got {sorted(actual_keys)}"
                )
            emb = np.asarray(archive["embeddings"])
            ids = np.asarray(archive["image_ids"])
            lbls = np.asarray(archive["labels"])

        validate_h2_arrays(
            emb,
            ids,
            lbls,
            expected_image_ids=expected_ids,
            expected_labels=expected_labels,
            context=npz_path.name,
        )
        if expected_dim is None:
            expected_dim = int(emb.shape[1])
            full_embeddings = np.empty((len(labels_df), expected_dim), dtype=np.float32)
        elif int(emb.shape[1]) != expected_dim:
            raise ValueError(
                f"{npz_path.name}: embedding dim {emb.shape[1]} mismatches previous split dim {expected_dim}."
            )
        assert full_embeddings is not None
        full_embeddings[split_mask] = np.ascontiguousarray(emb, dtype=np.float32)

    assert full_embeddings is not None
    return canonical, full_embeddings


def _compute_split_metrics(
    y_true: NDArray[np.int64],
    probs: NDArray[np.float64],
) -> dict[str, float]:
    """Compute multiclass Balanced Accuracy, Macro-F1, Accuracy, MEL Recall, and malignant AUC safely."""
    if len(y_true) == 0:
        return {
            "balanced_accuracy": float("nan"),
            "macro_f1": float("nan"),
            "accuracy": float("nan"),
            "mel_recall": float("nan"),
            "malignant_roc_auc": float("nan"),
        }

    summary = compute_multiclass_summary(y_true, probs)
    y_pred = probs.argmax(axis=1).astype(np.int64)

    mel_idx = CLASS_TO_IDX["MEL"]
    mel_mask = y_true == mel_idx
    mel_recall = float(np.mean(y_pred[mel_mask] == mel_idx)) if mel_mask.any() else float("nan")

    y_mal = build_malignant_targets(y_true)
    p_mal = compute_referral_probabilities(probs)
    mal_auc = float(roc_auc_score(y_mal, p_mal)) if np.unique(y_mal).size == 2 else float("nan")

    return {
        "balanced_accuracy": summary.balanced_accuracy,
        "macro_f1": summary.macro_f1,
        "accuracy": summary.accuracy,
        "mel_recall": mel_recall,
        "malignant_roc_auc": mal_auc,
    }


def _evaluate_frozen_lr_on_split(
    embeddings: NDArray[np.float32],
    y_all: NDArray[np.int64],
    train_idx: NDArray[np.int64],
    val_idx: NDArray[np.int64],
    test_idx: NDArray[np.int64],
    *,
    embedding_norm: EmbeddingNorm,
    lr_c: float,
    lr_max_iter: int,
    seed: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], Pipeline]:
    # Fit feature normalization and LogisticRegression strictly on the active split's train partition.
    clf = LogisticRegression(
        C=float(lr_c),
        class_weight="balanced",
        solver="lbfgs",
        max_iter=int(lr_max_iter),
        tol=1e-3,
        random_state=seed,
    )
    estimator = Pipeline(
        [
            ("normalizer", _build_embedding_normalizer(embedding_norm)),
            ("classifier", clf),
        ]
    )
    estimator.fit(embeddings[train_idx], y_all[train_idx])
    classes = estimator.classes_
    val_probs = _align_class_probabilities(estimator.predict_proba(embeddings[val_idx]), classes)
    test_probs = _align_class_probabilities(estimator.predict_proba(embeddings[test_idx]), classes)
    return val_probs, test_probs, estimator


def _evaluate_efficientnet_on_split(
    split_df: pd.DataFrame,
    train_config: TrainConfig,
    *,
    raw_dir: Path,
    device: torch.device,
) -> tuple[NDArray[np.float64], NDArray[np.float64], Path]:
    train_df = split_df.loc[split_df["split"] == "train"].reset_index(drop=True)
    val_df = split_df.loc[split_df["split"] == "val"].reset_index(drop=True)
    test_df = split_df.loc[split_df["split"] == "test"].reset_index(drop=True)

    # Keep log_to_csv=False so leaky control runs never pollute reports/tables/experiment_runs.csv.
    summary = train_two_stage_visual_model(
        train_df,
        val_df,
        train_config,
        raw_dir=raw_dir,
        device=device,
        log_to_csv=False,
    )
    ckpt_path = summary.checkpoint_path or train_config.checkpoint_path
    if ckpt_path is None:
        raise RuntimeError(f"Expected checkpoint_path to be persisted for {train_config.run_id}.")

    val_logits, _, _, _ = predict_checkpoint_logits(
        ckpt_path,
        val_df,
        split="val",
        raw_dir=raw_dir,
        batch_size=max(train_config.batch_size, 32),
        num_workers=train_config.num_workers,
        use_tta=False,
        use_amp=train_config.use_amp,
        device=device,
        allow_test_split=False,
        seed=train_config.seed,
    )
    test_logits, _, _, _ = predict_checkpoint_logits(
        ckpt_path,
        test_df,
        split="test",
        raw_dir=raw_dir,
        batch_size=max(train_config.batch_size, 32),
        num_workers=train_config.num_workers,
        use_tta=False,
        use_amp=train_config.use_amp,
        device=device,
        allow_test_split=True,
        seed=train_config.seed,
    )
    val_probs = apply_temperature_scaling(val_logits, 1.0)
    test_probs = apply_temperature_scaling(test_logits, 1.0)
    return val_probs, test_probs, ckpt_path


def run_leaky_image_split_control(
    labels_df: pd.DataFrame,
    *,
    model_family: LeakyModelFamily = "frozen_lr",
    backbone_name: str = "mobilenetv3_large_100",
    embeddings_dir: Path = EMBEDDINGS_DIR,
    raw_dir: Path = RAW_DATA_DIR,
    embedding_norm: EmbeddingNorm = "l2",
    lr_c: float = 1.0,
    lr_max_iter: int = 500,
    efficientnet_config: LeakyEfficientNetConfig | None = None,
    split_counts: Mapping[str, int] | None = None,
    expected_splits: Mapping[str, int] | None = EXPECTED_SPLIT_COUNTS,
    device: str = "auto",
    seed: int = DEFAULT_SEED,
) -> LeakyControlResult:
    """Run paired clean lesion-split vs leaky image-split control with identical hyperparameters."""
    if model_family not in LEAKY_CONTROL_VALID_MODELS:
        raise ValueError(f"Expected model_family in {LEAKY_CONTROL_VALID_MODELS}, got {model_family!r}.")
    if lr_c <= 0.0:
        raise ValueError(f"lr_c must be strictly positive, got {lr_c}.")
    if lr_max_iter < 10:
        raise ValueError(f"lr_max_iter must be >= 10, got {lr_max_iter}.")

    seed_everything(seed)
    t_start = time.perf_counter()

    clean_df = labels_df.reset_index(drop=True).copy()
    verify_zero_leakage(clean_df, expected_splits=expected_splits)
    leaky_df = build_leaky_image_split(
        clean_df,
        split_counts=split_counts,
        expected_splits=expected_splits,
        seed=seed,
    )

    y_all = clean_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    clean_train_idx = np.flatnonzero(clean_df["split"].astype(str) == "train")
    clean_val_idx = np.flatnonzero(clean_df["split"].astype(str) == "val")
    clean_test_idx = np.flatnonzero(clean_df["split"].astype(str) == "test")

    leaky_train_idx = np.flatnonzero(leaky_df["split"].astype(str) == "train")
    leaky_val_idx = np.flatnonzero(leaky_df["split"].astype(str) == "val")
    leaky_test_idx = np.flatnonzero(leaky_df["split"].astype(str) == "test")

    if model_family == "frozen_lr":
        canonical_backbone, embeddings = load_full_h2_embeddings(
            clean_df,
            backbone_name=backbone_name,
            embeddings_dir=embeddings_dir,
            expected_splits=expected_splits,
        )
        clean_val_probs, clean_test_probs, _ = _evaluate_frozen_lr_on_split(
            embeddings,
            y_all,
            clean_train_idx,
            clean_val_idx,
            clean_test_idx,
            embedding_norm=embedding_norm,
            lr_c=lr_c,
            lr_max_iter=lr_max_iter,
            seed=seed,
        )
        leaky_val_probs, leaky_test_probs, _ = _evaluate_frozen_lr_on_split(
            embeddings,
            y_all,
            leaky_train_idx,
            leaky_val_idx,
            leaky_test_idx,
            embedding_norm=embedding_norm,
            lr_c=lr_c,
            lr_max_iter=lr_max_iter,
            seed=seed,
        )
        hyperparams: dict[str, Any] = {
            "C": float(lr_c),
            "class_weight": "balanced",
            "embedding_norm": embedding_norm,
            "max_iter": int(lr_max_iter),
            "solver": "lbfgs",
        }
        leaky_ckpt_display = "in_memory_sklearn_pipeline"
        notes = (
            f"Frozen H2 embedding ({canonical_backbone}, {embeddings.shape[1]}-d) + LogisticRegression "
            f"on {len(clean_df):,} images ({len(clean_train_idx):,}/{len(clean_val_idx):,}/{len(clean_test_idx):,}); "
            "preprocessing fitted strictly on active train partition."
        )
    else:
        eff_cfg = efficientnet_config or LeakyEfficientNetConfig(backbone_name=backbone_name, seed=seed)
        canonical_backbone = eff_cfg.backbone_name
        run_device = resolve_device(device)
        clean_cfg, leaky_cfg = build_leaky_efficientnet_train_configs(eff_cfg)

        clean_val_probs, clean_test_probs, _ = _evaluate_efficientnet_on_split(
            clean_df,
            clean_cfg,
            raw_dir=raw_dir,
            device=run_device,
        )
        leaky_val_probs, leaky_test_probs, leaky_ckpt = _evaluate_efficientnet_on_split(
            leaky_df,
            leaky_cfg,
            raw_dir=raw_dir,
            device=run_device,
        )
        hyperparams = eff_cfg.to_params_dict()
        leaky_ckpt_display = format_display_path(leaky_ckpt)
        notes = f"Two-stage fine-tuning on {run_device}; identical schedule and hyperparameters across splits."

    clean_val_m = _compute_split_metrics(y_all[clean_val_idx], clean_val_probs)
    clean_test_m = _compute_split_metrics(y_all[clean_test_idx], clean_test_probs)
    leaky_val_m = _compute_split_metrics(y_all[leaky_val_idx], leaky_val_probs)
    leaky_test_m = _compute_split_metrics(y_all[leaky_test_idx], leaky_test_probs)

    sibling_mask, overlapping_lesion_count = identify_test_train_siblings(leaky_df)
    y_leaky_test = y_all[leaky_test_idx]
    sibling_m = _compute_split_metrics(y_leaky_test[sibling_mask], leaky_test_probs[sibling_mask])
    non_sibling_m = _compute_split_metrics(y_leaky_test[~sibling_mask], leaky_test_probs[~sibling_mask])

    n_test = int(len(leaky_test_idx))
    n_siblings = int(sibling_mask.sum())
    n_non_siblings = int(n_test - n_siblings)
    sibling_rate = float(n_siblings / n_test) if n_test > 0 else float("nan")

    elapsed = time.perf_counter() - t_start
    experiment_id = f"{LEAKY_CONTROL_PREFIX}{model_family}_{canonical_backbone}"

    return LeakyControlResult(
        experiment_id=experiment_id,
        model_family=model_family,
        backbone=canonical_backbone,
        hyperparams=hyperparams,
        seed=int(seed),
        n_total_images=len(clean_df),
        n_train=len(leaky_train_idx),
        n_val=len(leaky_val_idx),
        n_test=n_test,
        clean_val_bal_acc=clean_val_m["balanced_accuracy"],
        clean_val_macro_f1=clean_val_m["macro_f1"],
        clean_test_bal_acc=clean_test_m["balanced_accuracy"],
        clean_test_macro_f1=clean_test_m["macro_f1"],
        clean_test_accuracy=clean_test_m["accuracy"],
        clean_test_mel_recall=clean_test_m["mel_recall"],
        clean_test_malignant_roc_auc=clean_test_m["malignant_roc_auc"],
        leaky_split_strategy=LEAKY_CONTROL_SPLIT_TAG,
        leaky_val_bal_acc=leaky_val_m["balanced_accuracy"],
        leaky_val_macro_f1=leaky_val_m["macro_f1"],
        leaky_test_bal_acc=leaky_test_m["balanced_accuracy"],
        leaky_test_macro_f1=leaky_test_m["macro_f1"],
        leaky_test_accuracy=leaky_test_m["accuracy"],
        leaky_test_mel_recall=leaky_test_m["mel_recall"],
        leaky_test_malignant_roc_auc=leaky_test_m["malignant_roc_auc"],
        leaky_bal_acc_delta=leaky_test_m["balanced_accuracy"] - clean_test_m["balanced_accuracy"],
        leaky_macro_f1_delta=leaky_test_m["macro_f1"] - clean_test_m["macro_f1"],
        leaky_accuracy_delta=leaky_test_m["accuracy"] - clean_test_m["accuracy"],
        leaky_mel_recall_delta=leaky_test_m["mel_recall"] - clean_test_m["mel_recall"],
        leaky_overlapping_lesion_count=overlapping_lesion_count,
        leaky_test_sibling_count=n_siblings,
        leaky_test_non_sibling_count=n_non_siblings,
        leaky_test_sibling_rate=sibling_rate,
        leaky_test_sibling_rate_pct=sibling_rate * 100.0,
        leaky_test_sibling_bal_acc=sibling_m["balanced_accuracy"],
        leaky_test_sibling_macro_f1=sibling_m["macro_f1"],
        leaky_test_non_sibling_bal_acc=non_sibling_m["balanced_accuracy"],
        leaky_test_non_sibling_macro_f1=non_sibling_m["macro_f1"],
        leaky_sibling_vs_non_sibling_bal_acc_gap=(sibling_m["balanced_accuracy"] - non_sibling_m["balanced_accuracy"]),
        leaky_checkpoint=leaky_ckpt_display,
        runtime_sec=elapsed,
        notes=notes,
    )


def results_to_leakage_dataframe(results: Sequence[LeakyControlResult]) -> pd.DataFrame:
    """Convert LeakyControlResult objects into an ordered DataFrame matching LEAKY_CONTROL_COLUMNS."""
    rows = [res.to_record() for res in results]
    return pd.DataFrame(rows, columns=list(LEAKY_CONTROL_COLUMNS))


def run_leaky_control_suite(
    labels_df: pd.DataFrame,
    *,
    models: Sequence[LeakyModelFamily] = ("frozen_lr",),
    backbones: Sequence[str] = LEAKY_CONTROL_DEFAULT_FROZEN_BACKBONES,
    embeddings_dir: Path = EMBEDDINGS_DIR,
    raw_dir: Path = RAW_DATA_DIR,
    embedding_norm: EmbeddingNorm = "l2",
    lr_c: float = 1.0,
    lr_max_iter: int = 500,
    efficientnet_config: LeakyEfficientNetConfig | None = None,
    split_counts: Mapping[str, int] | None = None,
    expected_splits: Mapping[str, int] | None = EXPECTED_SPLIT_COUNTS,
    device: str = "auto",
    seed: int = DEFAULT_SEED,
    output_csv: Path | None = LEAKY_CONTROL_DEFAULT_OUTPUT_CSV,
    append: bool = False,
) -> tuple[list[LeakyControlResult], pd.DataFrame]:
    """Execute one or more leaky-split control comparisons and optionally upsert leakage_comparison.csv."""
    if not models:
        raise ValueError("models must contain at least one model family.")

    results: list[LeakyControlResult] = []
    for model_family in models:
        if model_family == "frozen_lr":
            if not backbones:
                raise ValueError("backbones must contain at least one backbone for frozen_lr.")
            for bb in backbones:
                results.append(
                    run_leaky_image_split_control(
                        labels_df,
                        model_family="frozen_lr",
                        backbone_name=bb,
                        embeddings_dir=embeddings_dir,
                        embedding_norm=embedding_norm,
                        lr_c=lr_c,
                        lr_max_iter=lr_max_iter,
                        split_counts=split_counts,
                        expected_splits=expected_splits,
                        seed=seed,
                    )
                )
        elif model_family == "efficientnet_b0":
            eff_cfg = efficientnet_config or LeakyEfficientNetConfig(seed=seed)
            results.append(
                run_leaky_image_split_control(
                    labels_df,
                    model_family="efficientnet_b0",
                    backbone_name=eff_cfg.backbone_name,
                    raw_dir=raw_dir,
                    efficientnet_config=eff_cfg,
                    split_counts=split_counts,
                    expected_splits=expected_splits,
                    device=device,
                    seed=eff_cfg.seed,
                )
            )
        else:
            raise ValueError(f"Unsupported model_family {model_family!r}; expected {LEAKY_CONTROL_VALID_MODELS}.")

    table_df = results_to_leakage_dataframe(results)
    if output_csv is not None:
        target = Path(output_csv)
        if append and target.is_file() and target.stat().st_size > 0:
            existing = pd.read_csv(target)
            new_ids = set(table_df["experiment_id"].astype(str))
            kept = existing.loc[~existing["experiment_id"].astype(str).isin(new_ids)]
            table_df = pd.concat([kept, table_df], ignore_index=True)
            table_df = table_df[list(LEAKY_CONTROL_COLUMNS)]
        _save_csv_atomically(table_df, target)
    return results, table_df


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the isolated SP 9 leaky-split control experiment."""
    parser = argparse.ArgumentParser(
        description="Run isolated SP 9 clean lesion-split vs leaky image-split control comparisons."
    )
    parser.add_argument("--labels-csv", type=Path, default=LABELS_CSV_PATH)
    parser.add_argument("--embeddings-dir", type=Path, default=EMBEDDINGS_DIR)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=LEAKY_CONTROL_VALID_MODELS,
        default=["frozen_lr"],
        help="Model families to compare across clean vs leaky splits.",
    )
    parser.add_argument(
        "--backbones",
        nargs="+",
        default=list(LEAKY_CONTROL_DEFAULT_FROZEN_BACKBONES),
        help="Frozen H2 embedding backbones used when 'frozen_lr' is selected.",
    )
    parser.add_argument(
        "--embedding-norm",
        choices=("l2", "standard", "l2_standard"),
        default="l2",
        help="Embedding normalization fitted strictly on each split's train partition.",
    )
    parser.add_argument(
        "--lr-c", type=float, default=1.0, help="Inverse regularization strength for LogisticRegression."
    )
    parser.add_argument("--lr-max-iter", type=int, default=500, help="Maximum iterations for LogisticRegression.")
    parser.add_argument("--stage1-epochs", type=int, default=2, help="Stage 1 epochs for EfficientNet-B0 control.")
    parser.add_argument("--stage2-epochs", type=int, default=6, help="Stage 2 epochs for EfficientNet-B0 control.")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-stage1", type=float, default=1e-3)
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--lr-head", type=float, default=5e-4)
    parser.add_argument(
        "--imbalance-strategy",
        choices=VALID_IMBALANCE_STRATEGIES,
        default="weighted_sampler",
    )
    parser.add_argument("--sampler-power", type=float, default=0.5)
    parser.add_argument("--aug-level", choices=("none", "light", "medium"), default="medium")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA fp16 autocast for EfficientNet-B0.")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet pretrained weights.")
    parser.add_argument("--checkpoint-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--output-csv", type=Path, default=LEAKY_CONTROL_DEFAULT_OUTPUT_CSV)
    parser.add_argument(
        "--append",
        action="store_true",
        help="Upsert rows by experiment_id into an existing leakage_comparison.csv.",
    )
    parser.add_argument(
        "--allow-custom-splits",
        action="store_true",
        help="Skip fixed 20308/2448/2575 split count enforcement for synthetic or subset CSVs.",
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    if args.lr_c <= 0.0:
        parser.error("--lr-c must be > 0.")
    if args.lr_max_iter < 10:
        parser.error("--lr-max-iter must be >= 10.")
    return args


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running SP 9 leaky-split comparisons and writing leakage_comparison.csv."""
    args = parse_args(argv)
    seed_everything(args.seed)

    if not args.labels_csv.is_file():
        raise FileNotFoundError(f"Missing labels.csv at {args.labels_csv}")

    labels_df = pd.read_csv(args.labels_csv, keep_default_na=False, na_values=[""])
    expected_splits = None if args.allow_custom_splits else EXPECTED_SPLIT_COUNTS

    eff_cfg = LeakyEfficientNetConfig(
        backbone_name="efficientnet_b0",
        imbalance_strategy=args.imbalance_strategy,
        sampler_power=args.sampler_power,
        aug_level=args.aug_level,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        lr_stage1=args.lr_stage1,
        lr_backbone=args.lr_backbone,
        lr_head=args.lr_head,
        use_amp=not args.no_amp,
        pretrained=not args.no_pretrained,
        num_workers=args.num_workers,
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
    )

    _, summary_df = run_leaky_control_suite(
        labels_df,
        models=args.models,
        backbones=args.backbones,
        embeddings_dir=args.embeddings_dir,
        raw_dir=args.raw_dir,
        embedding_norm=args.embedding_norm,
        lr_c=args.lr_c,
        lr_max_iter=args.lr_max_iter,
        efficientnet_config=eff_cfg,
        expected_splits=expected_splits,
        device=args.device,
        seed=args.seed,
        output_csv=args.output_csv,
        append=args.append,
    )

    display_cols = [
        "experiment_id",
        "clean_test_bal_acc",
        "LEAKY_CONTROL_test_bal_acc",
        "LEAKY_CONTROL_bal_acc_delta",
        "LEAKY_CONTROL_test_sibling_rate_pct",
        "LEAKY_CONTROL_test_sibling_bal_acc",
        "LEAKY_CONTROL_test_non_sibling_bal_acc",
    ]
    print(summary_df[display_cols].to_string(index=False))
    logger.info("Saved SP 9 leakage comparison table to %s", format_display_path(args.output_csv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

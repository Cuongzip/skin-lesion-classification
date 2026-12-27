"""Controlled validation-only comparison: No-EDA (Raw -> Model) vs EDA -> Preprocessing -> Tuning."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, OrdinalEncoder

from src.config import (
    CLASS_TO_IDX,
    CLINICAL_METADATA_COLUMNS,
    DEFAULT_SEED,
    EMBEDDINGS_DIR,
    EXPECTED_CLASS_COUNTS,
    EXPECTED_SPLIT_COUNTS,
    FIGURES_DIR,
    LABELS_CSV_PATH,
    LEAKY_CONTROL_PREFIX,
    MODELS_DIR,
    NUM_CLASSES,
    RAW_DATA_DIR,
    TABLES_DIR,
)
from src.data.dataset import canonicalize_backbone_name
from src.data.leakage_check import assign_cluster_ids, load_verified_labels, make_train_cv_splits, verify_zero_leakage
from src.evaluation.calibration import (
    DEFAULT_CALIBRATION_TEMP_PATH,
    DEFAULT_VAL_LOGITS_PATH,
    apply_temperature_scaling,
    compute_calibration_metrics,
    load_h4_logits_npz,
    predict_checkpoint_logits,
)
from src.evaluation.metrics import compute_per_class_metrics, compute_referral_metrics
from src.features.metadata import MetadataPreprocessor
from src.models.baselines import (
    DEFAULT_BACKBONE,
    DEFAULT_LGBM_PARAM_GRID,
    DEFAULT_LR_C_GRID,
    load_split_h2_embeddings,
)
from src.notebook_style import OKABE_ITO_PALETTE, apply_publication_style
from src.training.trainer import (
    EXPERIMENT_RUNS_COLUMNS,
    TrainConfig,
    TrainSummary,
    train_two_stage_visual_model,
)
from src.utils import ensure_dir, format_display_path, get_logger, seed_everything

logger = get_logger("src.evaluation.eda_impact")

DEFAULT_EDA_COMPARISON_CSV_PATH: Final[Path] = TABLES_DIR / "eda_vs_no_eda_comparison.csv"
DEFAULT_EDA_GPU_RUNS_CSV_PATH: Final[Path] = TABLES_DIR / "eda_ctrl_gpu_runs.csv"
DEFAULT_EDA_COMPARISON_FIG_PATH: Final[Path] = FIGURES_DIR / "eda_vs_no_eda_comparison.png"
DEFAULT_EDA_MACRO_F1_FIG_PATH: Final[Path] = FIGURES_DIR / "eda_vs_no_eda_comparison_macro_f1.png"
DEFAULT_REFERRAL_CONFIG_PATH: Final[Path] = MODELS_DIR / "referral_config.json"

TRACK_REFERENCE: Final[str] = "reference_baseline"
TRACK_TABULAR: Final[str] = "tabular_metadata"
TRACK_FROZEN: Final[str] = "frozen_embeddings"
TRACK_FROZEN_MULTIMODAL: Final[str] = "frozen_multimodal_fe4"
TRACK_DL_EFFB0: Final[str] = "cnn_efficientnet_b0"
TRACK_DL_RESNET50: Final[str] = "cnn_resnet50"
TRACK_DL_CONVNEXT: Final[str] = "cnn_convnext_tiny"
TRACK_ENSEMBLE_REF: Final[str] = "ensemble_reference"
# Preserve legacy constant alias for existing callers and tests.
TRACK_DL: Final[str] = TRACK_DL_EFFB0

TRACK_RAW_BASELINES: Final[dict[str, str]] = {
    TRACK_TABULAR: "tabular_raw_default",
    TRACK_FROZEN: "frozen_raw_default",
    TRACK_FROZEN_MULTIMODAL: "frozen_raw_multimodal_default",
    TRACK_DL_EFFB0: "dl_raw_effb0_no_eda",
    TRACK_DL_RESNET50: "dl_raw_resnet50_no_eda",
    TRACK_DL_CONVNEXT: "dl_raw_convnext_no_eda",
    TRACK_ENSEMBLE_REF: "dl_raw_effb0_no_eda",
}

LEGACY_13_EDA_COMPARISON_IDS: Final[tuple[str, ...]] = (
    "tabular_raw_default",
    "tabular_raw_tuned",
    "tabular_eda_default",
    "tabular_eda_tuned",
    "frozen_raw_default",
    "frozen_raw_tuned",
    "frozen_eda_default",
    "frozen_eda_tuned",
    "frozen_eda_multimodal_tuned",
    "dl_raw_effb0_no_eda",
    "dl_eda_effb0_aug_2stage_unweighted",
    "dl_eda_effb0_aug_2stage_balanced",
    "dl_eda_full_pipeline_tuned_ensemble",
)

LEGACY_23_EDA_COMPARISON_IDS: Final[tuple[str, ...]] = (
    "dummy_most_frequent",
    "tabular_raw_default",
    "tabular_raw_tuned",
    "tabular_eda_default",
    "tabular_eda_tuned",
    "frozen_raw_default",
    "frozen_raw_tuned",
    "frozen_eda_default",
    "frozen_eda_tuned",
    "frozen_raw_multimodal_default",
    "frozen_eda_multimodal_default",
    "frozen_eda_multimodal_tuned",
    "dl_raw_effb0_no_eda",
    "dl_eda_effb0_aug_2stage_unweighted",
    "dl_eda_effb0_aug_2stage_balanced",
    "dl_eda_effb0_tuned",
    "dl_raw_resnet50_no_eda",
    "dl_eda_resnet50_balanced",
    "dl_eda_resnet50_tuned",
    "dl_raw_convnext_no_eda",
    "dl_eda_convnext_balanced",
    "dl_eda_convnext_tuned",
    "dl_eda_full_pipeline_tuned_ensemble",
)

EXPECTED_EDA_COMPARISON_IDS: Final[tuple[str, ...]] = (
    "dummy_most_frequent",
    "tabular_raw_default",
    "tabular_raw_tuned",
    "tabular_eda_default",
    "tabular_eda_tuned",
    "frozen_raw_default",
    "frozen_raw_tuned",
    "frozen_eda_default",
    "frozen_eda_tuned",
    "frozen_raw_multimodal_default",
    "frozen_eda_multimodal_default",
    "frozen_eda_multimodal_tuned",
    "dl_raw_effb0_no_eda",
    "dl_raw_effb0_tuned",
    "dl_eda_effb0_aug_2stage_unweighted",
    "dl_eda_effb0_aug_2stage_balanced",
    "dl_eda_effb0_tuned",
    "dl_raw_resnet50_no_eda",
    "dl_raw_resnet50_tuned",
    "dl_eda_resnet50_balanced",
    "dl_eda_resnet50_tuned",
    "dl_raw_convnext_no_eda",
    "dl_raw_convnext_tuned",
    "dl_eda_convnext_balanced",
    "dl_eda_convnext_tuned",
    "dl_eda_full_pipeline_tuned_ensemble",
)

EDA_COMPARISON_COLUMNS: Final[tuple[str, ...]] = (
    "experiment_id",
    "track",
    "label_vi",
    "has_eda_preprocessing",
    "has_imbalance_handling",
    "has_tuning",
    "model_family",
    "hardware",
    "seed",
    "best_epoch",
    "train_time_sec",
    "params_json",
    "val_accuracy",
    "val_balanced_accuracy",
    "val_macro_f1",
    "val_malignant_roc_auc",
    "val_ece",
    "val_mel_recall",
    "val_nv_recall",
    "val_bcc_recall",
    "val_ak_recall",
    "val_bkl_recall",
    "val_df_recall",
    "val_vasc_recall",
    "val_scc_recall",
    "val_malignant_sens_at_05",
    "val_specificity_at_05",
    "val_referral_rate_at_05_pct",
    "val_malignant_sens_at_tau",
    "val_specificity_at_tau",
    "val_referral_rate_at_tau_pct",
    "delta_bal_acc_vs_track_raw",
    "delta_macro_f1_vs_track_raw",
    "delta_accuracy_vs_track_raw",
    "notes",
    "model_group",
    "stage_role",
    "source_origin",
)

DEFAULT_LGBM_UNTUNED_PARAMS: Final[dict[str, Any]] = {
    "learning_rate": 0.1,
    "num_leaves": 31,
    "n_estimators": 100,
    "min_child_samples": 20,
}

CONTROLLED_DL_SHARED_HPARAMS: Final[dict[str, Any]] = {
    "backbone_name": "efficientnet_b0",
    "batch_size": 32,
    "effective_batch_size": 32,
    "total_epochs": 8,
    "lr_stage1": 1e-3,
    "lr_backbone": 1e-4,
    "lr_head": 5e-4,
    "weight_decay": 1e-2,
    "head_dropout": 0.2,
    "drop_path_rate": 0.1,
    "sampler_power": 0.5,
    "use_amp": True,
    "use_metadata": False,
}

# Pre-specified backbone LR tuning grid matching PLAN.md (default 1e-4 first for deterministic tie-breaking).
CONTROLLED_CNN_TUNE_LR_GRID: Final[tuple[float, ...]] = (1e-4, 5e-5, 3e-4)

CONTROLLED_DL_CHECKPOINT_NAMES: Final[dict[str, str]] = {
    "dl_raw_effb0_no_eda": "eda_ctrl_effb0_raw.pt",
    "dl_raw_effb0_tune_lr5e5": "eda_ctrl_effb0_raw_tune_lr5e5.pt",
    "dl_raw_effb0_tune_lr3e4": "eda_ctrl_effb0_raw_tune_lr3e4.pt",
    "dl_eda_effb0_aug_2stage_unweighted": "eda_ctrl_effb0_aug_unweighted.pt",
    "dl_eda_effb0_aug_2stage_balanced": "eda_ctrl_effb0_eda_balanced.pt",
    "dl_eda_effb0_tune_lr5e5": "eda_ctrl_effb0_tune_lr5e5.pt",
    "dl_eda_effb0_tune_lr3e4": "eda_ctrl_effb0_tune_lr3e4.pt",
    "dl_raw_resnet50_no_eda": "eda_ctrl_resnet50_raw.pt",
    "dl_raw_resnet50_tune_lr5e5": "eda_ctrl_resnet50_raw_tune_lr5e5.pt",
    "dl_raw_resnet50_tune_lr3e4": "eda_ctrl_resnet50_raw_tune_lr3e4.pt",
    "dl_eda_resnet50_balanced": "eda_ctrl_resnet50_eda_balanced.pt",
    "dl_eda_resnet50_tune_lr5e5": "eda_ctrl_resnet50_tune_lr5e5.pt",
    "dl_eda_resnet50_tune_lr3e4": "eda_ctrl_resnet50_tune_lr3e4.pt",
    "dl_raw_convnext_no_eda": "eda_ctrl_convnext_raw.pt",
    "dl_raw_convnext_tune_lr5e5": "eda_ctrl_convnext_raw_tune_lr5e5.pt",
    "dl_raw_convnext_tune_lr3e4": "eda_ctrl_convnext_raw_tune_lr3e4.pt",
    "dl_eda_convnext_balanced": "eda_ctrl_convnext_eda_balanced.pt",
    "dl_eda_convnext_tune_lr5e5": "eda_ctrl_convnext_tune_lr5e5.pt",
    "dl_eda_convnext_tune_lr3e4": "eda_ctrl_convnext_tune_lr3e4.pt",
}


@dataclass(frozen=True)
class ControlledCnnSpec:
    """Controlled single-backbone visual 2x2 protocol shared across Raw/EDA and Untuned/Tuned."""

    backbone_name: str
    display_name: str
    track: str
    model_group: str
    batch_size: int
    grad_accum_steps: int
    raw_run_id: str
    raw_tuned_run_id: str
    eda_run_id: str
    tuned_run_id: str
    intermediate_run_id: str | None = None

    @property
    def effective_batch_size(self) -> int:
        """Return effective batch size across gradient accumulation steps."""
        return self.batch_size * self.grad_accum_steps


CONTROLLED_CNN_SPECS: Final[dict[str, ControlledCnnSpec]] = {
    "efficientnet_b0": ControlledCnnSpec(
        backbone_name="efficientnet_b0",
        display_name="EfficientNet-B0",
        track=TRACK_DL_EFFB0,
        model_group="efficientnet_b0",
        batch_size=32,
        grad_accum_steps=1,
        raw_run_id="dl_raw_effb0_no_eda",
        raw_tuned_run_id="dl_raw_effb0_tuned",
        intermediate_run_id="dl_eda_effb0_aug_2stage_unweighted",
        eda_run_id="dl_eda_effb0_aug_2stage_balanced",
        tuned_run_id="dl_eda_effb0_tuned",
    ),
    "resnet50": ControlledCnnSpec(
        backbone_name="resnet50",
        display_name="ResNet-50",
        track=TRACK_DL_RESNET50,
        model_group="resnet50",
        batch_size=16,
        grad_accum_steps=2,
        raw_run_id="dl_raw_resnet50_no_eda",
        raw_tuned_run_id="dl_raw_resnet50_tuned",
        eda_run_id="dl_eda_resnet50_balanced",
        tuned_run_id="dl_eda_resnet50_tuned",
    ),
    "convnext_tiny": ControlledCnnSpec(
        backbone_name="convnext_tiny",
        display_name="ConvNeXt-Tiny",
        track=TRACK_DL_CONVNEXT,
        model_group="convnext_tiny",
        batch_size=16,
        grad_accum_steps=2,
        raw_run_id="dl_raw_convnext_no_eda",
        raw_tuned_run_id="dl_raw_convnext_tuned",
        eda_run_id="dl_eda_convnext_balanced",
        tuned_run_id="dl_eda_convnext_tuned",
    ),
}

CONTROLLED_CNN_ORDER: Final[tuple[str, ...]] = ("efficientnet_b0", "resnet50", "convnext_tiny")


@dataclass(frozen=True)
class Cnn2x2ChartSpec:
    """Explicit 4-bar 2x2 column mapping for one CNN architecture on the 3x4 comparison charts."""

    backbone_name: str
    display_label: str
    raw_default_id: str
    raw_tuned_id: str
    eda_default_id: str
    eda_tuned_id: str


CNN_2X2_CHART_GROUPS: Final[tuple[Cnn2x2ChartSpec, ...]] = (
    Cnn2x2ChartSpec(
        backbone_name="efficientnet_b0",
        display_label="EfficientNet-B0",
        raw_default_id="dl_raw_effb0_no_eda",
        raw_tuned_id="dl_raw_effb0_tuned",
        eda_default_id="dl_eda_effb0_aug_2stage_balanced",
        eda_tuned_id="dl_eda_effb0_tuned",
    ),
    Cnn2x2ChartSpec(
        backbone_name="resnet50",
        display_label="ResNet-50",
        raw_default_id="dl_raw_resnet50_no_eda",
        raw_tuned_id="dl_raw_resnet50_tuned",
        eda_default_id="dl_eda_resnet50_balanced",
        eda_tuned_id="dl_eda_resnet50_tuned",
    ),
    Cnn2x2ChartSpec(
        backbone_name="convnext_tiny",
        display_label="ConvNeXt-Tiny",
        raw_default_id="dl_raw_convnext_no_eda",
        raw_tuned_id="dl_raw_convnext_tuned",
        eda_default_id="dl_eda_convnext_balanced",
        eda_tuned_id="dl_eda_convnext_tuned",
    ),
)

CNN_2X2_BAR_SPECS: Final[tuple[tuple[str, str, str, str | None], ...]] = (
    ("raw_default_id", "Không EDA, không tinh chỉnh", "#64748B", None),
    ("raw_tuned_id", "Không EDA, có tinh chỉnh", OKABE_ITO_PALETTE["orange"], "\\\\\\"),
    ("eda_default_id", "Có EDA, không tinh chỉnh", OKABE_ITO_PALETTE["blue"], None),
    ("eda_tuned_id", "Có EDA, có tinh chỉnh", OKABE_ITO_PALETTE["bluish_green"], "///"),
)


@dataclass(frozen=True)
class MainChartGroupSpec:
    """Explicit 3-bar column mapping for one model family on the main grouped bar chart."""

    group_key: str
    display_label_vi: str
    no_eda_id: str
    eda_id: str
    eda_tuned_id: str
    expected_backbone: str | None = None
    is_cnn: bool = False
    is_multimodal_fe4: bool = False


MAIN_CHART_GROUPS: Final[tuple[MainChartGroupSpec, ...]] = (
    MainChartGroupSpec(
        group_key="lightgbm_metadata",
        display_label_vi="LightGBM\n(siêu dữ liệu)",
        no_eda_id="tabular_raw_default",
        eda_id="tabular_eda_default",
        eda_tuned_id="tabular_eda_tuned",
    ),
    MainChartGroupSpec(
        group_key="mobilenetv3_frozen_lr",
        display_label_vi="MobileNetV3-Large\nđóng băng + Logistic\nRegression (chỉ ảnh)",
        no_eda_id="frozen_raw_default",
        eda_id="frozen_eda_default",
        eda_tuned_id="frozen_eda_tuned",
        expected_backbone=DEFAULT_BACKBONE,
    ),
    MainChartGroupSpec(
        group_key="mobilenetv3_metadata_fe4_lr",
        display_label_vi="MobileNetV3-Large\n+ siêu dữ liệu + Logistic\nRegression (FE-4)",
        no_eda_id="frozen_raw_multimodal_default",
        eda_id="frozen_eda_multimodal_default",
        eda_tuned_id="frozen_eda_multimodal_tuned",
        expected_backbone=DEFAULT_BACKBONE,
        is_multimodal_fe4=True,
    ),
    MainChartGroupSpec(
        group_key="efficientnet_b0",
        display_label_vi="EfficientNet-B0\n(chỉ ảnh)",
        no_eda_id="dl_raw_effb0_no_eda",
        eda_id="dl_eda_effb0_aug_2stage_balanced",
        eda_tuned_id="dl_eda_effb0_tuned",
        expected_backbone="efficientnet_b0",
        is_cnn=True,
    ),
    MainChartGroupSpec(
        group_key="resnet50",
        display_label_vi="ResNet-50\n(chỉ ảnh)",
        no_eda_id="dl_raw_resnet50_no_eda",
        eda_id="dl_eda_resnet50_balanced",
        eda_tuned_id="dl_eda_resnet50_tuned",
        expected_backbone="resnet50",
        is_cnn=True,
    ),
    MainChartGroupSpec(
        group_key="convnext_tiny",
        display_label_vi="ConvNeXt-Tiny\n(chỉ ảnh)",
        no_eda_id="dl_raw_convnext_no_eda",
        eda_id="dl_eda_convnext_balanced",
        eda_tuned_id="dl_eda_convnext_tuned",
        expected_backbone="convnext_tiny",
        is_cnn=True,
    ),
)

AUXILIARY_RAW_TUNED_PAIRS: Final[tuple[tuple[str, str, str], ...]] = (
    ("LightGBM\n(siêu dữ liệu)", "tabular_raw_default", "tabular_raw_tuned"),
    ("MobileNetV3-Large\nđóng băng + LR", "frozen_raw_default", "frozen_raw_tuned"),
)

AUXILIARY_LADDER_AND_ENSEMBLE_IDS: Final[tuple[tuple[str, str], ...]] = (
    ("dl_raw_effb0_no_eda", "EfficientNet-B0\nKhông EDA"),
    ("dl_eda_effb0_aug_2stage_unweighted", "EfficientNet-B0\n+Aug & 2 giai đoạn\n(chưa cân bằng)"),
    ("dl_eda_effb0_aug_2stage_balanced", "EfficientNet-B0\n+WeightedSampler\n(Có EDA)"),
    ("dl_eda_full_pipeline_tuned_ensemble", "Tổ hợp 3 thế hệ\n+ siêu dữ liệu\n+ TTA 4x + T*"),
)


def _format_lr_token(lr_val: float) -> str:
    """Format a learning rate float into a compact ASCII filename token (e.g. 5e-5 -> '5e5')."""
    if np.isclose(lr_val, 5e-5):
        return "5e5"
    if np.isclose(lr_val, 1e-4):
        return "1e4"
    if np.isclose(lr_val, 3e-4):
        return "3e4"
    mantissa, exp = f"{lr_val:.0e}".split("e")
    return f"{mantissa}e{abs(int(exp))}"


def _tune_trial_run_id(
    spec: ControlledCnnSpec,
    lr_backbone: float,
    *,
    branch: Literal["eda", "raw"] = "eda",
) -> str:
    if np.isclose(lr_backbone, float(CONTROLLED_DL_SHARED_HPARAMS["lr_backbone"])):
        return spec.raw_run_id if branch == "raw" else spec.eda_run_id
    prefix_map = {
        "efficientnet_b0": "effb0",
        "resnet50": "resnet50",
        "convnext_tiny": "convnext",
    }
    branch_tag = "raw" if branch == "raw" else "eda"
    return f"dl_{branch_tag}_{prefix_map[spec.backbone_name]}_tune_lr{_format_lr_token(lr_backbone)}"


def _tune_trial_checkpoint_name(
    spec: ControlledCnnSpec,
    lr_backbone: float,
    *,
    branch: Literal["eda", "raw"] = "eda",
) -> str:
    run_id = _tune_trial_run_id(spec, lr_backbone, branch=branch)
    if run_id in CONTROLLED_DL_CHECKPOINT_NAMES:
        return CONTROLLED_DL_CHECKPOINT_NAMES[run_id]
    short_map = {
        "efficientnet_b0": "effb0",
        "resnet50": "resnet50",
        "convnext_tiny": "convnext",
    }
    branch_suffix = "raw_tune" if branch == "raw" else "tune"
    return f"eda_ctrl_{short_map[spec.backbone_name]}_{branch_suffix}_lr{_format_lr_token(lr_backbone)}.pt"


@dataclass(frozen=True)
class RawTabularEncoder:
    """Minimal train-only encoder for the No-EDA tabular branch (3 raw clinical columns, NaN age preserved)."""

    cat_encoder: OrdinalEncoder

    @classmethod
    def fit_on_train(cls, train_df: pd.DataFrame) -> RawTabularEncoder:
        """Fit OrdinalEncoder on sex and anatom_site_general strictly on split == 'train'."""
        if "split" in train_df.columns:
            splits = set(train_df["split"].dropna().astype(str).unique())
            if train_df["split"].isna().any() or splits != {"train"}:
                raise ValueError(f"RawTabularEncoder must fit strictly on split == 'train', got {sorted(splits)}.")
        missing_cols = sorted(set(CLINICAL_METADATA_COLUMNS) - set(train_df.columns))
        if missing_cols:
            raise ValueError(f"Missing required clinical metadata columns: {missing_cols}")

        cat_frame = cls._extract_cat_frame(train_df)
        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-1,
        )
        encoder.fit(cat_frame)
        return cls(cat_encoder=encoder)

    @staticmethod
    def _extract_cat_frame(df: pd.DataFrame) -> pd.DataFrame:
        sex_col = df["sex"].replace("", np.nan).astype(object)
        site_col = df["anatom_site_general"].replace("", np.nan).astype(object)
        return pd.DataFrame({"sex": sex_col, "anatom_site_general": site_col})

    def transform(self, df: pd.DataFrame) -> NDArray[np.float32]:
        """Emit (N, 3) float32 array [age_approx (NaN kept), sex_ord, site_ord] without FE-1 features."""
        age_vals = pd.to_numeric(df["age_approx"], errors="coerce").to_numpy(dtype=np.float32)[:, None]
        cat_vals = np.asarray(self.cat_encoder.transform(self._extract_cat_frame(df)), dtype=np.float32)
        return np.ascontiguousarray(np.hstack([age_vals, cat_vals]), dtype=np.float32)


@dataclass(frozen=True)
class MinimalLinearMetadataEncoder:
    """Minimal train-only numeric encoder for No-EDA linear models that cannot consume NaN values."""

    age_imputer: SimpleImputer
    cat_encoder: OrdinalEncoder

    @classmethod
    def fit_on_train(cls, train_df: pd.DataFrame) -> MinimalLinearMetadataEncoder:
        """Fit median age imputer and OrdinalEncoder strictly on split == 'train' without scaling or FE-1."""
        if "split" in train_df.columns:
            splits = set(train_df["split"].dropna().astype(str).unique())
            if train_df["split"].isna().any() or splits != {"train"}:
                raise ValueError(
                    f"MinimalLinearMetadataEncoder must fit strictly on split == 'train', got {sorted(splits)}."
                )
        missing_cols = sorted(set(CLINICAL_METADATA_COLUMNS) - set(train_df.columns))
        if missing_cols:
            raise ValueError(f"Missing required clinical metadata columns: {missing_cols}")

        age_arr = pd.to_numeric(train_df["age_approx"], errors="coerce").to_numpy(dtype=np.float64)[:, None]
        imputer = SimpleImputer(strategy="median")
        imputer.fit(age_arr)

        cat_frame = RawTabularEncoder._extract_cat_frame(train_df)
        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-1,
        )
        encoder.fit(cat_frame)
        return cls(age_imputer=imputer, cat_encoder=encoder)

    def transform(self, df: pd.DataFrame) -> NDArray[np.float32]:
        """Emit finite (N, 3) float32 array [age_median_imputed, sex_ord, site_ord] without scaling or FE-1."""
        age_raw = pd.to_numeric(df["age_approx"], errors="coerce").to_numpy(dtype=np.float64)[:, None]
        age_vals = np.asarray(self.age_imputer.transform(age_raw), dtype=np.float32)
        cat_vals = np.asarray(
            self.cat_encoder.transform(RawTabularEncoder._extract_cat_frame(df)),
            dtype=np.float32,
        )
        return np.ascontiguousarray(np.hstack([age_vals, cat_vals]), dtype=np.float32)


def _assert_val_only_split(eval_split: str) -> None:
    if eval_split == "test":
        raise ValueError("Test split is strictly locked; EDA impact comparison evaluates on split == 'val' only.")
    if eval_split != "val":
        raise ValueError(f"Expected eval_split == 'val', got {eval_split!r}.")


def _assert_non_leaky_checkpoint_path(path: Path) -> None:
    if LEAKY_CONTROL_PREFIX in path.name:
        raise ValueError(
            f"Refusing to load isolated leaky-control checkpoint {path.name!r} inside fair EDA comparison."
        )


def _align_class_probabilities(probs: Any, classes: Any) -> NDArray[np.float64]:
    raw = np.asarray(probs, dtype=np.float64)
    aligned = np.zeros((raw.shape[0], NUM_CLASSES), dtype=np.float64)
    for col_idx, cls_idx in enumerate(np.asarray(classes, dtype=np.int64).tolist()):
        if not 0 <= cls_idx < NUM_CLASSES:
            raise ValueError(f"Class index {cls_idx} outside [0, {NUM_CLASSES - 1}].")
        aligned[:, cls_idx] = raw[:, col_idx]
    return aligned


def _prepare_train_val(
    labels_df: pd.DataFrame,
    *,
    eval_split: str = "val",
    expected_splits: Mapping[str, int] | None = None,
    verify_leakage: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, NDArray[np.int64], NDArray[np.int64]]:
    _assert_val_only_split(eval_split)
    if verify_leakage:
        verify_zero_leakage(labels_df, expected_splits=expected_splits)
    train_df = labels_df.loc[labels_df["split"] == "train"].reset_index(drop=True)
    val_df = labels_df.loc[labels_df["split"] == eval_split].reset_index(drop=True)
    if train_df.empty or val_df.empty:
        raise ValueError("Both 'train' and 'val' splits must be non-empty.")
    y_train = train_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_val = val_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    return train_df, val_df, y_train, y_val


def load_locked_referral_tau(referral_config_path: Path = DEFAULT_REFERRAL_CONFIG_PATH) -> float:
    """Read locked validation referral threshold tau* from models/referral_config.json."""
    source = Path(referral_config_path)
    if not source.is_file():
        raise FileNotFoundError(f"Missing referral threshold config at {source}")
    data = json.loads(source.read_text(encoding="utf-8"))
    tau = float(data["tau_star"])
    if not np.isfinite(tau) or not (0.0 < tau < 1.0):
        raise ValueError(f"Invalid tau_star={tau} in {source}")
    return tau


def compute_comparison_row(
    *,
    experiment_id: str,
    track: str,
    label_vi: str,
    has_eda_preprocessing: bool,
    has_imbalance_handling: bool,
    has_tuning: bool,
    model_family: str,
    hardware: str,
    seed: int,
    best_epoch: int | None,
    train_time_sec: float | None,
    params: Mapping[str, Any],
    y_val: NDArray[np.int64],
    val_probs: NDArray[np.floating[Any]],
    tau_star: float | None = None,
    notes: str,
    model_group: str = "",
    stage_role: str = "",
    source_origin: str = "fresh_cpu_run",
) -> dict[str, Any]:
    """Evaluate 8-class probabilities on val; apply locked tau* only when explicitly calibrated."""
    probs_f64 = np.asarray(val_probs, dtype=np.float64)
    cal = compute_calibration_metrics(y_val, probs_f64)
    per_cls = compute_per_class_metrics(y_val, probs_f64)
    recall_by_class = {str(row["class_name"]): float(row["recall"]) for _, row in per_cls.iterrows()}
    ref_05 = compute_referral_metrics(y_val, probs_f64, threshold=0.5)
    if tau_star is not None:
        ref_tau = compute_referral_metrics(y_val, probs_f64, threshold=tau_star)
        sens_tau: float = round(ref_tau.malignant_sensitivity, 4)
        spec_tau: float = round(ref_tau.specificity, 4)
        ref_rate_tau: float = round(ref_tau.referral_rate_pct, 2)
    else:
        sens_tau = np.nan
        spec_tau = np.nan
        ref_rate_tau = np.nan

    return {
        "experiment_id": experiment_id,
        "track": track,
        "label_vi": label_vi,
        "has_eda_preprocessing": bool(has_eda_preprocessing),
        "has_imbalance_handling": bool(has_imbalance_handling),
        "has_tuning": bool(has_tuning),
        "model_family": model_family,
        "hardware": hardware,
        "seed": int(seed),
        "best_epoch": int(best_epoch) if best_epoch is not None else pd.NA,
        "train_time_sec": round(float(train_time_sec), 2) if train_time_sec is not None else np.nan,
        "params_json": json.dumps(dict(params), sort_keys=True),
        "val_accuracy": round(cal.accuracy, 4),
        "val_balanced_accuracy": round(cal.balanced_accuracy, 4),
        "val_macro_f1": round(cal.macro_f1, 4),
        "val_malignant_roc_auc": round(cal.malignant_roc_auc, 4),
        "val_ece": round(cal.ece, 4),
        "val_mel_recall": round(recall_by_class["MEL"], 4),
        "val_nv_recall": round(recall_by_class["NV"], 4),
        "val_bcc_recall": round(recall_by_class["BCC"], 4),
        "val_ak_recall": round(recall_by_class["AK"], 4),
        "val_bkl_recall": round(recall_by_class["BKL"], 4),
        "val_df_recall": round(recall_by_class["DF"], 4),
        "val_vasc_recall": round(recall_by_class["VASC"], 4),
        "val_scc_recall": round(recall_by_class["SCC"], 4),
        "val_malignant_sens_at_05": round(ref_05.malignant_sensitivity, 4),
        "val_specificity_at_05": round(ref_05.specificity, 4),
        "val_referral_rate_at_05_pct": round(ref_05.referral_rate_pct, 2),
        "val_malignant_sens_at_tau": sens_tau,
        "val_specificity_at_tau": spec_tau,
        "val_referral_rate_at_tau_pct": ref_rate_tau,
        "delta_bal_acc_vs_track_raw": 0.0,
        "delta_macro_f1_vs_track_raw": 0.0,
        "delta_accuracy_vs_track_raw": 0.0,
        "notes": notes,
        "model_group": model_group or track,
        "stage_role": stage_role,
        "source_origin": source_origin,
    }


def attach_track_deltas(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Compute per-track deltas relative to each track's Raw baseline row and order canonical columns."""
    df = pd.DataFrame([dict(r) for r in rows])
    if df.empty:
        raise ValueError("Cannot build comparison table from empty rows.")

    if "model_group" not in df.columns:
        df["model_group"] = df["track"].astype(str)
    if "stage_role" not in df.columns:
        df["stage_role"] = ""
    if "source_origin" not in df.columns:
        df["source_origin"] = ""

    ref_mask = df["track"] == TRACK_REFERENCE
    if ref_mask.any():
        df.loc[ref_mask, "delta_bal_acc_vs_track_raw"] = np.nan
        df.loc[ref_mask, "delta_macro_f1_vs_track_raw"] = np.nan
        df.loc[ref_mask, "delta_accuracy_vs_track_raw"] = np.nan

    for track_name, raw_id in TRACK_RAW_BASELINES.items():
        track_mask = df["track"] == track_name
        if not track_mask.any():
            continue
        raw_matches = df.loc[df["experiment_id"] == raw_id]
        if len(raw_matches) != 1:
            raise ValueError(f"Expected exactly 1 raw baseline row {raw_id!r} for track {track_name!r}.")
        base_bal = float(raw_matches["val_balanced_accuracy"].iloc[0])
        base_f1 = float(raw_matches["val_macro_f1"].iloc[0])
        base_acc = float(raw_matches["val_accuracy"].iloc[0])
        df.loc[track_mask, "delta_bal_acc_vs_track_raw"] = (
            df.loc[track_mask, "val_balanced_accuracy"].astype(float) - base_bal
        ).round(4)
        df.loc[track_mask, "delta_macro_f1_vs_track_raw"] = (
            df.loc[track_mask, "val_macro_f1"].astype(float) - base_f1
        ).round(4)
        df.loc[track_mask, "delta_accuracy_vs_track_raw"] = (
            df.loc[track_mask, "val_accuracy"].astype(float) - base_acc
        ).round(4)

    return df[list(EDA_COMPARISON_COLUMNS)]


def run_dummy_reference_experiment(
    labels_df: pd.DataFrame,
    *,
    eval_split: str = "val",
    expected_splits: Mapping[str, int] | None = None,
    seed: int = DEFAULT_SEED,
    verify_leakage: bool = True,
) -> dict[str, Any]:
    """Evaluate the majority-class DummyClassifier reference strictly on val without tuning."""
    seed_everything(seed)
    train_df, _, y_train, y_val = _prepare_train_val(
        labels_df,
        eval_split=eval_split,
        expected_splits=expected_splits,
        verify_leakage=verify_leakage,
    )
    t0 = time.perf_counter()
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(np.zeros((len(train_df), 1), dtype=np.float32), y_train)
    probs = _align_class_probabilities(
        dummy.predict_proba(np.zeros((len(y_val), 1), dtype=np.float32)),
        dummy.classes_,
    )
    return compute_comparison_row(
        experiment_id="dummy_most_frequent",
        track=TRACK_REFERENCE,
        label_vi="Dummy đa số lớp NV (tham chiếu chung, không tuning)",
        has_eda_preprocessing=False,
        has_imbalance_handling=False,
        has_tuning=False,
        model_family="DummyClassifier (most_frequent)",
        hardware="CPU",
        seed=seed,
        best_epoch=None,
        train_time_sec=time.perf_counter() - t0,
        params={"strategy": "most_frequent"},
        y_val=y_val,
        val_probs=probs,
        tau_star=None,
        notes="Shared majority-class reference baseline predicting NV; no tuning applied.",
        model_group="dummy_reference",
        stage_role="reference",
        source_origin="fresh_cpu_run",
    )


def run_tabular_2x2_experiments(
    labels_df: pd.DataFrame,
    *,
    tau_star: float | None = None,
    eval_split: str = "val",
    param_grid: Sequence[Mapping[str, Any]] | None = None,
    cv_splits: int = 5,
    expected_splits: Mapping[str, int] | None = None,
    seed: int = DEFAULT_SEED,
    verify_leakage: bool = True,
) -> list[dict[str, Any]]:
    """Run the 2x2 factorial LightGBM experiment on tabular clinical metadata (CPU, val-only)."""
    seed_everything(seed)
    train_df, val_df, y_train, y_val = _prepare_train_val(
        labels_df,
        eval_split=eval_split,
        expected_splits=expected_splits,
        verify_leakage=verify_leakage,
    )
    grid = [dict(cfg) for cfg in (param_grid if param_grid is not None else DEFAULT_LGBM_PARAM_GRID)]
    if not grid:
        raise ValueError("param_grid must contain at least one LightGBM configuration.")

    folds = make_train_cv_splits(train_df, n_splits=cv_splits, shuffle=True, seed=seed)

    common_base: dict[str, Any] = {
        "random_state": seed,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": 1,
        "verbosity": -1,
    }
    tuned_extra: dict[str, Any] = {
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
    }

    rows: list[dict[str, Any]] = []

    raw_fold_matrices: list[tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.float32], NDArray[np.int64]]] = []
    eda_fold_matrices: list[tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.float32], NDArray[np.int64]]] = []
    for tr_idx, va_idx in folds:
        tr_sub = train_df.iloc[tr_idx].reset_index(drop=True)
        va_sub = train_df.iloc[va_idx].reset_index(drop=True)

        raw_enc = RawTabularEncoder.fit_on_train(tr_sub)
        raw_fold_matrices.append(
            (raw_enc.transform(tr_sub), y_train[tr_idx], raw_enc.transform(va_sub), y_train[va_idx])
        )

        eda_prep = MetadataPreprocessor(include_interactions=True).fit(tr_sub)
        eda_fold_matrices.append(
            (eda_prep.transform(tr_sub), y_train[tr_idx], eda_prep.transform(va_sub), y_train[va_idx])
        )

    raw_encoder = RawTabularEncoder.fit_on_train(train_df)
    x_raw_train = raw_encoder.transform(train_df)
    x_raw_val = raw_encoder.transform(val_df)

    eda_preprocessor = MetadataPreprocessor(include_interactions=True).fit(train_df)
    x_eda_train = eda_preprocessor.transform(train_df)
    x_eda_val = eda_preprocessor.transform(val_df)

    t0 = time.perf_counter()
    raw_def_params = {**common_base, **DEFAULT_LGBM_UNTUNED_PARAMS, "class_weight": None}
    clf_raw_def = lgb.LGBMClassifier(**raw_def_params)
    clf_raw_def.fit(x_raw_train, y_train)
    probs_raw_def = _align_class_probabilities(clf_raw_def.predict_proba(x_raw_val), clf_raw_def.classes_)
    rows.append(
        compute_comparison_row(
            experiment_id="tabular_raw_default",
            track=TRACK_TABULAR,
            label_vi="Siêu dữ liệu thô + LightGBM mặc định (Không EDA)",
            has_eda_preprocessing=False,
            has_imbalance_handling=False,
            has_tuning=False,
            model_family="LightGBM",
            hardware="CPU",
            seed=seed,
            best_epoch=None,
            train_time_sec=time.perf_counter() - t0,
            params={**DEFAULT_LGBM_UNTUNED_PARAMS, "class_weight": None, "features": "raw_3cols"},
            y_val=y_val,
            val_probs=probs_raw_def,
            tau_star=tau_star,
            notes="Raw 3 clinical columns, OrdinalEncoder only (train-only), no age_missing/FE-1, no class_weight.",
            model_group="lightgbm_metadata",
            stage_role="no_eda",
            source_origin="fresh_cpu_run",
        )
    )

    t0 = time.perf_counter()
    best_raw_score = -1.0
    best_raw_cfg = dict(grid[0])
    for cfg in grid:
        scores: list[float] = []
        for x_tr, y_tr, x_va, y_va in raw_fold_matrices:
            clf = lgb.LGBMClassifier(**{**common_base, **tuned_extra, "class_weight": None, **cfg})
            clf.fit(x_tr, y_tr)
            preds = np.asarray(clf.predict(x_va), dtype=np.int64)
            scores.append(float(balanced_accuracy_score(y_va, preds)))
        mean_score = float(np.mean(scores))
        if mean_score > best_raw_score:
            best_raw_score = mean_score
            best_raw_cfg = dict(cfg)
    clf_raw_tuned = lgb.LGBMClassifier(**{**common_base, **tuned_extra, "class_weight": None, **best_raw_cfg})
    clf_raw_tuned.fit(x_raw_train, y_train)
    probs_raw_tuned = _align_class_probabilities(clf_raw_tuned.predict_proba(x_raw_val), clf_raw_tuned.classes_)
    rows.append(
        compute_comparison_row(
            experiment_id="tabular_raw_tuned",
            track=TRACK_TABULAR,
            label_vi="Siêu dữ liệu thô + LightGBM tinh chỉnh 5-fold CV",
            has_eda_preprocessing=False,
            has_imbalance_handling=False,
            has_tuning=True,
            model_family="LightGBM",
            hardware="CPU",
            seed=seed,
            best_epoch=None,
            train_time_sec=time.perf_counter() - t0,
            params={
                **best_raw_cfg,
                "class_weight": None,
                "cv_bal_acc": round(best_raw_score, 4),
                "features": "raw_3cols",
            },
            y_val=y_val,
            val_probs=probs_raw_tuned,
            tau_star=tau_star,
            notes="Raw 3 clinical columns tuned with 5-fold StratifiedGroupKFold (no class_weight).",
            model_group="lightgbm_metadata",
            stage_role="auxiliary_raw_tuned",
            source_origin="fresh_cpu_run",
        )
    )

    t0 = time.perf_counter()
    eda_def_params = {**common_base, **DEFAULT_LGBM_UNTUNED_PARAMS, "class_weight": "balanced"}
    clf_eda_def = lgb.LGBMClassifier(**eda_def_params)
    clf_eda_def.fit(x_eda_train, y_train)
    probs_eda_def = _align_class_probabilities(clf_eda_def.predict_proba(x_eda_val), clf_eda_def.classes_)
    rows.append(
        compute_comparison_row(
            experiment_id="tabular_eda_default",
            track=TRACK_TABULAR,
            label_vi="Siêu dữ liệu EDA (FE-1 + Balanced) + LightGBM mặc định",
            has_eda_preprocessing=True,
            has_imbalance_handling=True,
            has_tuning=False,
            model_family="LightGBM",
            hardware="CPU",
            seed=seed,
            best_epoch=None,
            train_time_sec=time.perf_counter() - t0,
            params={**DEFAULT_LGBM_UNTUNED_PARAMS, "class_weight": "balanced", "include_interactions": True},
            y_val=y_val,
            val_probs=probs_eda_def,
            tau_star=tau_star,
            notes="MetadataPreprocessor(include_interactions=True) + class_weight=balanced, default LightGBM.",
            model_group="lightgbm_metadata",
            stage_role="eda",
            source_origin="fresh_cpu_run",
        )
    )

    t0 = time.perf_counter()
    best_eda_score = -1.0
    best_eda_cfg = dict(grid[0])
    for cfg in grid:
        scores = []
        for x_tr, y_tr, x_va, y_va in eda_fold_matrices:
            clf = lgb.LGBMClassifier(**{**common_base, **tuned_extra, "class_weight": "balanced", **cfg})
            clf.fit(x_tr, y_tr)
            preds = np.asarray(clf.predict(x_va), dtype=np.int64)
            scores.append(float(balanced_accuracy_score(y_va, preds)))
        mean_score = float(np.mean(scores))
        if mean_score > best_eda_score:
            best_eda_score = mean_score
            best_eda_cfg = dict(cfg)
    clf_eda_tuned = lgb.LGBMClassifier(**{**common_base, **tuned_extra, "class_weight": "balanced", **best_eda_cfg})
    clf_eda_tuned.fit(x_eda_train, y_train)
    probs_eda_tuned = _align_class_probabilities(clf_eda_tuned.predict_proba(x_eda_val), clf_eda_tuned.classes_)
    rows.append(
        compute_comparison_row(
            experiment_id="tabular_eda_tuned",
            track=TRACK_TABULAR,
            label_vi="Siêu dữ liệu EDA (FE-1 + Balanced) + LightGBM tinh chỉnh 5-fold CV",
            has_eda_preprocessing=True,
            has_imbalance_handling=True,
            has_tuning=True,
            model_family="LightGBM",
            hardware="CPU",
            seed=seed,
            best_epoch=None,
            train_time_sec=time.perf_counter() - t0,
            params={
                **best_eda_cfg,
                "class_weight": "balanced",
                "cv_bal_acc": round(best_eda_score, 4),
                "include_interactions": True,
            },
            y_val=y_val,
            val_probs=probs_eda_tuned,
            tau_star=tau_star,
            notes="Matches W2.1 metadata_lightgbm benchmark via 5-fold StratifiedGroupKFold on FE-1.",
            model_group="lightgbm_metadata",
            stage_role="eda_tuned",
            source_origin="fresh_cpu_run",
        )
    )
    return rows


def run_frozen_2x2_experiments(
    labels_df: pd.DataFrame,
    *,
    tau_star: float | None = None,
    backbone_name: str = DEFAULT_BACKBONE,
    embeddings_dir: Path = EMBEDDINGS_DIR,
    eval_split: str = "val",
    c_grid: Sequence[float] = DEFAULT_LR_C_GRID,
    max_iter: int = 500,
    cv_splits: int = 5,
    expected_splits: Mapping[str, int] | None = None,
    seed: int = DEFAULT_SEED,
    verify_leakage: bool = True,
) -> list[dict[str, Any]]:
    """Run image-only 2x2 and FE-4 multimodal 3-stage LogisticRegression suites on frozen embeddings (CPU, val-only)."""
    seed_everything(seed)
    train_df, val_df, y_train, y_val = _prepare_train_val(
        labels_df,
        eval_split=eval_split,
        expected_splits=expected_splits,
        verify_leakage=verify_leakage,
    )
    c_values = [float(c) for c in c_grid]
    if not c_values or any(c <= 0.0 for c in c_values):
        raise ValueError(f"c_grid must contain positive floats, got {c_values}.")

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
    rows: list[dict[str, Any]] = []

    def _fit_eval_lr(
        x_tr: NDArray[np.float32],
        x_va: NDArray[np.float32],
        *,
        c_val: float,
        class_weight: str | None,
    ) -> NDArray[np.float64]:
        clf = LogisticRegression(
            C=c_val,
            class_weight=class_weight,
            solver="lbfgs",
            max_iter=max_iter,
            tol=1e-3,
            random_state=seed,
        )
        clf.fit(x_tr, y_train)
        return _align_class_probabilities(clf.predict_proba(x_va), clf.classes_)

    t0 = time.perf_counter()
    probs_raw_def = _fit_eval_lr(emb_train, emb_val, c_val=1.0, class_weight=None)
    rows.append(
        compute_comparison_row(
            experiment_id="frozen_raw_default",
            track=TRACK_FROZEN,
            label_vi="Ảnh đóng băng thô + LogisticRegression mặc định (Không EDA)",
            has_eda_preprocessing=False,
            has_imbalance_handling=False,
            has_tuning=False,
            model_family=f"{canonical_backbone} + LR",
            hardware="CPU",
            seed=seed,
            best_epoch=None,
            train_time_sec=time.perf_counter() - t0,
            params={
                "C": 1.0,
                "backbone_name": canonical_backbone,
                "class_weight": None,
                "embedding_norm": "none",
                "include_metadata": False,
            },
            y_val=y_val,
            val_probs=probs_raw_def,
            tau_star=tau_star,
            notes="Raw frozen embeddings without L2 normalization and without class_weight=balanced.",
            model_group="mobilenetv3_frozen_lr",
            stage_role="no_eda",
            source_origin="fresh_cpu_run",
        )
    )

    t0 = time.perf_counter()
    best_raw_c = c_values[0]
    best_raw_cv = -1.0
    for c_val in c_values:
        scores: list[float] = []
        for tr_idx, va_idx in folds:
            clf = LogisticRegression(
                C=c_val,
                class_weight=None,
                solver="lbfgs",
                max_iter=max_iter,
                tol=1e-3,
                random_state=seed,
            )
            clf.fit(emb_train[tr_idx], y_train[tr_idx])
            preds = np.asarray(clf.predict(emb_train[va_idx]), dtype=np.int64)
            scores.append(float(balanced_accuracy_score(y_train[va_idx], preds)))
        mean_score = float(np.mean(scores))
        if mean_score > best_raw_cv:
            best_raw_cv = mean_score
            best_raw_c = c_val
    probs_raw_tuned = _fit_eval_lr(emb_train, emb_val, c_val=best_raw_c, class_weight=None)
    rows.append(
        compute_comparison_row(
            experiment_id="frozen_raw_tuned",
            track=TRACK_FROZEN,
            label_vi="Ảnh đóng băng thô + LogisticRegression tinh chỉnh 5-fold CV",
            has_eda_preprocessing=False,
            has_imbalance_handling=False,
            has_tuning=True,
            model_family=f"{canonical_backbone} + LR",
            hardware="CPU",
            seed=seed,
            best_epoch=None,
            train_time_sec=time.perf_counter() - t0,
            params={
                "C": best_raw_c,
                "backbone_name": canonical_backbone,
                "class_weight": None,
                "cv_bal_acc": round(best_raw_cv, 4),
                "embedding_norm": "none",
                "include_metadata": False,
            },
            y_val=y_val,
            val_probs=probs_raw_tuned,
            tau_star=tau_star,
            notes="Raw frozen embeddings tuned over C grid via 5-fold StratifiedGroupKFold (no class_weight).",
            model_group="mobilenetv3_frozen_lr",
            stage_role="auxiliary_raw_tuned",
            source_origin="fresh_cpu_run",
        )
    )

    l2_norm = Normalizer(norm="l2")
    emb_l2_train = np.ascontiguousarray(l2_norm.fit_transform(emb_train), dtype=np.float32)
    emb_l2_val = np.ascontiguousarray(l2_norm.transform(emb_val), dtype=np.float32)

    t0 = time.perf_counter()
    probs_eda_def = _fit_eval_lr(emb_l2_train, emb_l2_val, c_val=1.0, class_weight="balanced")
    rows.append(
        compute_comparison_row(
            experiment_id="frozen_eda_default",
            track=TRACK_FROZEN,
            label_vi="Ảnh đóng băng EDA (L2 + Balanced) + LogisticRegression mặc định",
            has_eda_preprocessing=True,
            has_imbalance_handling=True,
            has_tuning=False,
            model_family=f"{canonical_backbone} + LR",
            hardware="CPU",
            seed=seed,
            best_epoch=None,
            train_time_sec=time.perf_counter() - t0,
            params={
                "C": 1.0,
                "backbone_name": canonical_backbone,
                "class_weight": "balanced",
                "embedding_norm": "l2",
                "include_metadata": False,
            },
            y_val=y_val,
            val_probs=probs_eda_def,
            tau_star=tau_star,
            notes="L2-normalized embeddings + class_weight=balanced at default C=1.0.",
            model_group="mobilenetv3_frozen_lr",
            stage_role="eda",
            source_origin="fresh_cpu_run",
        )
    )

    t0 = time.perf_counter()
    best_eda_c = c_values[0]
    best_eda_cv = -1.0
    for c_val in c_values:
        scores = []
        for tr_idx, va_idx in folds:
            clf = LogisticRegression(
                C=c_val,
                class_weight="balanced",
                solver="lbfgs",
                max_iter=max_iter,
                tol=1e-3,
                random_state=seed,
            )
            clf.fit(emb_l2_train[tr_idx], y_train[tr_idx])
            preds = np.asarray(clf.predict(emb_l2_train[va_idx]), dtype=np.int64)
            scores.append(float(balanced_accuracy_score(y_train[va_idx], preds)))
        mean_score = float(np.mean(scores))
        if mean_score > best_eda_cv:
            best_eda_cv = mean_score
            best_eda_c = c_val
    probs_eda_tuned = _fit_eval_lr(emb_l2_train, emb_l2_val, c_val=best_eda_c, class_weight="balanced")
    rows.append(
        compute_comparison_row(
            experiment_id="frozen_eda_tuned",
            track=TRACK_FROZEN,
            label_vi="Ảnh đóng băng EDA (L2 + Balanced) + LogisticRegression tinh chỉnh 5-fold CV",
            has_eda_preprocessing=True,
            has_imbalance_handling=True,
            has_tuning=True,
            model_family=f"{canonical_backbone} + LR",
            hardware="CPU",
            seed=seed,
            best_epoch=None,
            train_time_sec=time.perf_counter() - t0,
            params={
                "C": best_eda_c,
                "backbone_name": canonical_backbone,
                "class_weight": "balanced",
                "cv_bal_acc": round(best_eda_cv, 4),
                "embedding_norm": "l2",
                "include_metadata": False,
            },
            y_val=y_val,
            val_probs=probs_eda_tuned,
            tau_star=tau_star,
            notes="Matches W2.1 frozen_embedding_lr benchmark (0.4902) via 5-fold StratifiedGroupKFold.",
            model_group="mobilenetv3_frozen_lr",
            stage_role="eda_tuned",
            source_origin="fresh_cpu_run",
        )
    )

    # FE-4 multimodal triplet sharing identical image + clinical metadata inputs across all 3 columns.
    rows.extend(
        run_frozen_multimodal_triplet_experiments(
            labels_df,
            tau_star=tau_star,
            backbone_name=canonical_backbone,
            embeddings_dir=embeddings_dir,
            eval_split=eval_split,
            c_grid=c_values,
            max_iter=max_iter,
            cv_splits=cv_splits,
            expected_splits=expected_splits,
            seed=seed,
            verify_leakage=False,
            preloaded_embeddings=(emb_train, emb_val),
            precomputed_folds=folds,
        )
    )
    return rows


def run_frozen_multimodal_triplet_experiments(
    labels_df: pd.DataFrame,
    *,
    tau_star: float | None = None,
    backbone_name: str = DEFAULT_BACKBONE,
    embeddings_dir: Path = EMBEDDINGS_DIR,
    eval_split: str = "val",
    c_grid: Sequence[float] = DEFAULT_LR_C_GRID,
    max_iter: int = 500,
    cv_splits: int = 5,
    expected_splits: Mapping[str, int] | None = None,
    seed: int = DEFAULT_SEED,
    verify_leakage: bool = True,
    preloaded_embeddings: tuple[NDArray[np.float32], NDArray[np.float32]] | None = None,
    precomputed_folds: list[tuple[NDArray[np.int64], NDArray[np.int64]]] | None = None,
    skip_tuned: bool = False,
) -> list[dict[str, Any]]:
    """Run controlled No-EDA, EDA, and EDA + Tuning triplet for MobileNetV3 + metadata + LR (FE-4)."""
    seed_everything(seed)
    train_df, val_df, y_train, y_val = _prepare_train_val(
        labels_df,
        eval_split=eval_split,
        expected_splits=expected_splits,
        verify_leakage=verify_leakage,
    )
    c_values = [float(c) for c in c_grid]
    if not c_values or any(c <= 0.0 for c in c_values):
        raise ValueError(f"c_grid must contain positive floats, got {c_values}.")

    canonical_backbone = canonicalize_backbone_name(backbone_name)
    if preloaded_embeddings is not None:
        emb_train, emb_val = preloaded_embeddings
    else:
        canonical_backbone, emb_train = load_split_h2_embeddings(
            train_df,
            split="train",
            backbone_name=canonical_backbone,
            embeddings_dir=embeddings_dir,
        )
        _, emb_val = load_split_h2_embeddings(
            val_df,
            split=eval_split,
            backbone_name=canonical_backbone,
            embeddings_dir=embeddings_dir,
        )

    rows: list[dict[str, Any]] = []

    # 1. No-EDA multimodal baseline: minimal train-only finite encoding, no L2 norm, no FE-1, no class_weight.
    t0 = time.perf_counter()
    raw_meta_enc = MinimalLinearMetadataEncoder.fit_on_train(train_df)
    x_raw_mm_tr = np.ascontiguousarray(np.hstack([emb_train, raw_meta_enc.transform(train_df)]), dtype=np.float32)
    x_raw_mm_va = np.ascontiguousarray(np.hstack([emb_val, raw_meta_enc.transform(val_df)]), dtype=np.float32)
    clf_raw_mm = LogisticRegression(
        C=1.0,
        class_weight=None,
        solver="lbfgs",
        max_iter=max_iter,
        tol=1e-3,
        random_state=seed,
    )
    clf_raw_mm.fit(x_raw_mm_tr, y_train)
    probs_raw_mm = _align_class_probabilities(clf_raw_mm.predict_proba(x_raw_mm_va), clf_raw_mm.classes_)
    rows.append(
        compute_comparison_row(
            experiment_id="frozen_raw_multimodal_default",
            track=TRACK_FROZEN_MULTIMODAL,
            label_vi="Ảnh đóng băng thô + Siêu dữ liệu thô + LR mặc định (Không EDA)",
            has_eda_preprocessing=False,
            has_imbalance_handling=False,
            has_tuning=False,
            model_family=f"{canonical_backbone} + Meta FE-4 + LR",
            hardware="CPU",
            seed=seed,
            best_epoch=None,
            train_time_sec=time.perf_counter() - t0,
            params={
                "C": 1.0,
                "backbone_name": canonical_backbone,
                "class_weight": None,
                "embedding_norm": "none",
                "features": "raw_emb_plus_minimal_raw_3cols",
                "include_interactions": False,
                "include_metadata": True,
            },
            y_val=y_val,
            val_probs=probs_raw_mm,
            tau_star=tau_star,
            notes=(
                "No-EDA multimodal control: raw embeddings + train-only median age/ordinal 3 clinical cols, "
                "no L2 norm, no scaling/FE-1, no class_weight."
            ),
            model_group="mobilenetv3_metadata_fe4_lr",
            stage_role="no_eda",
            source_origin="fresh_cpu_run",
        )
    )

    # 2. EDA multimodal default (C=1.0): L2 embedding norm + FE-1 MetadataPreprocessor + class_weight=balanced.
    t0 = time.perf_counter()
    full_prep = MetadataPreprocessor(include_interactions=True).fit(train_df)
    x_meta_tr = full_prep.transform(train_df)
    x_meta_va = full_prep.transform(val_df)
    emb_dim = int(emb_train.shape[1])
    meta_dim = int(x_meta_tr.shape[1])
    x_mm_tr = np.ascontiguousarray(np.hstack([emb_train, x_meta_tr]), dtype=np.float32)
    x_mm_va = np.ascontiguousarray(np.hstack([emb_val, x_meta_va]), dtype=np.float32)

    def _fit_eval_eda_mm(c_val: float) -> NDArray[np.float64]:
        mm_pipe = Pipeline(
            [
                (
                    "features",
                    ColumnTransformer(
                        transformers=[
                            ("embedding_norm", Normalizer(norm="l2"), slice(0, emb_dim)),
                            ("metadata", "passthrough", slice(emb_dim, emb_dim + meta_dim)),
                        ],
                        remainder="drop",
                        sparse_threshold=0.0,
                        verbose_feature_names_out=False,
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        C=c_val,
                        class_weight="balanced",
                        solver="lbfgs",
                        max_iter=max_iter,
                        tol=1e-3,
                        random_state=seed,
                    ),
                ),
            ]
        )
        mm_pipe.fit(x_mm_tr, y_train)
        return _align_class_probabilities(mm_pipe.predict_proba(x_mm_va), mm_pipe.classes_)

    probs_eda_mm_def = _fit_eval_eda_mm(1.0)
    rows.append(
        compute_comparison_row(
            experiment_id="frozen_eda_multimodal_default",
            track=TRACK_FROZEN_MULTIMODAL,
            label_vi="Ảnh đóng băng EDA + Siêu dữ liệu FE-4 + LR mặc định",
            has_eda_preprocessing=True,
            has_imbalance_handling=True,
            has_tuning=False,
            model_family=f"{canonical_backbone} + Meta FE-4 + LR",
            hardware="CPU",
            seed=seed,
            best_epoch=None,
            train_time_sec=time.perf_counter() - t0,
            params={
                "C": 1.0,
                "backbone_name": canonical_backbone,
                "class_weight": "balanced",
                "embedding_norm": "l2",
                "include_interactions": True,
                "include_metadata": True,
            },
            y_val=y_val,
            val_probs=probs_eda_mm_def,
            tau_star=tau_star,
            notes="L2-normalized embeddings + FE-1 MetadataPreprocessor + class_weight=balanced at default C=1.0.",
            model_group="mobilenetv3_metadata_fe4_lr",
            stage_role="eda",
            source_origin="fresh_cpu_run",
        )
    )

    if skip_tuned:
        return rows

    # 3. EDA + Tuning multimodal (5-fold StratifiedGroupKFold fitting MetadataPreprocessor inside each fold).
    t0 = time.perf_counter()
    folds = (
        precomputed_folds
        if precomputed_folds is not None
        else make_train_cv_splits(train_df, n_splits=cv_splits, shuffle=True, seed=seed)
    )
    l2_norm = Normalizer(norm="l2")
    emb_l2_train = np.ascontiguousarray(l2_norm.fit_transform(emb_train), dtype=np.float32)
    mm_fold_matrices: list[tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.float32], NDArray[np.int64]]] = []
    for tr_idx, va_idx in folds:
        tr_sub = train_df.iloc[tr_idx].reset_index(drop=True)
        va_sub = train_df.iloc[va_idx].reset_index(drop=True)
        fold_prep = MetadataPreprocessor(include_interactions=True).fit(tr_sub)
        x_m_tr = fold_prep.transform(tr_sub)
        x_m_va = fold_prep.transform(va_sub)
        mm_fold_matrices.append(
            (
                np.ascontiguousarray(np.hstack([emb_l2_train[tr_idx], x_m_tr]), dtype=np.float32),
                y_train[tr_idx],
                np.ascontiguousarray(np.hstack([emb_l2_train[va_idx], x_m_va]), dtype=np.float32),
                y_train[va_idx],
            )
        )
    best_mm_c = c_values[0]
    best_mm_cv = -1.0
    cv_trials: list[dict[str, float]] = []
    for c_val in c_values:
        scores = []
        for x_tr, y_tr, x_va, y_va in mm_fold_matrices:
            clf = LogisticRegression(
                C=c_val,
                class_weight="balanced",
                solver="lbfgs",
                max_iter=max_iter,
                tol=1e-3,
                random_state=seed,
            )
            clf.fit(x_tr, y_tr)
            preds = np.asarray(clf.predict(x_va), dtype=np.int64)
            scores.append(float(balanced_accuracy_score(y_va, preds)))
        mean_score = float(np.mean(scores))
        cv_trials.append({"C": float(c_val), "cv_bal_acc": round(mean_score, 4)})
        if mean_score > best_mm_cv:
            best_mm_cv = mean_score
            best_mm_c = c_val

    probs_mm = _fit_eval_eda_mm(best_mm_c)
    rows.append(
        compute_comparison_row(
            experiment_id="frozen_eda_multimodal_tuned",
            track=TRACK_FROZEN_MULTIMODAL,
            label_vi="Ảnh đóng băng EDA + Siêu dữ liệu FE-4 + LR tinh chỉnh 5-fold CV",
            has_eda_preprocessing=True,
            has_imbalance_handling=True,
            has_tuning=True,
            model_family=f"{canonical_backbone} + Meta FE-4 + LR",
            hardware="CPU",
            seed=seed,
            best_epoch=None,
            train_time_sec=time.perf_counter() - t0,
            params={
                "C": best_mm_c,
                "backbone_name": canonical_backbone,
                "class_weight": "balanced",
                "cv_bal_acc": round(best_mm_cv, 4),
                "cv_trials": cv_trials,
                "embedding_norm": "l2",
                "include_interactions": True,
                "include_metadata": True,
            },
            y_val=y_val,
            val_probs=probs_mm,
            tau_star=tau_star,
            notes="Matches W2.1 frozen_embedding_metadata_lr benchmark (0.5303) via FE-4 concat.",
            model_group="mobilenetv3_metadata_fe4_lr",
            stage_role="eda_tuned",
            source_origin="fresh_cpu_run",
        )
    )
    return rows


def build_cnn_controlled_configs(
    backbone_name: str,
    *,
    checkpoint_dir: Path = MODELS_DIR,
    runs_csv_path: Path = DEFAULT_EDA_GPU_RUNS_CSV_PATH,
    num_workers: int = 2,
    seed: int = DEFAULT_SEED,
    pretrained: bool = True,
    use_amp: bool = True,
    batch_size_override: int | None = None,
    tune_lr_grid: Sequence[float] = CONTROLLED_CNN_TUNE_LR_GRID,
) -> dict[str, Any]:
    """Build controlled Raw, optional intermediate, EDA, and EDA-tuning TrainConfigs for one CNN backbone."""
    canonical = canonicalize_backbone_name(backbone_name)
    if canonical not in CONTROLLED_CNN_SPECS:
        raise ValueError(f"Unsupported controlled CNN backbone {backbone_name!r}; expected {CONTROLLED_CNN_ORDER}.")
    spec = CONTROLLED_CNN_SPECS[canonical]
    eff_bs = int(CONTROLLED_DL_SHARED_HPARAMS["effective_batch_size"])
    if batch_size_override is not None:
        if batch_size_override < 1 or eff_bs % batch_size_override != 0:
            raise ValueError(
                f"batch_size_override={batch_size_override} must evenly divide effective_batch_size={eff_bs}."
            )
        batch_size = int(batch_size_override)
        grad_accum = eff_bs // batch_size
    else:
        batch_size = spec.batch_size
        grad_accum = spec.grad_accum_steps

    lr_grid = tuple(float(lr) for lr in tune_lr_grid)
    default_lr = float(CONTROLLED_DL_SHARED_HPARAMS["lr_backbone"])
    if len(lr_grid) < 2 or not any(np.isclose(lr, default_lr) for lr in lr_grid):
        raise ValueError(f"tune_lr_grid must include default {default_lr} and >= 1 alternative LR, got {lr_grid}.")
    if len({round(lr, 10) for lr in lr_grid}) != len(lr_grid):
        raise ValueError(f"tune_lr_grid contains duplicate learning rates: {lr_grid}.")

    ckpt_root = Path(checkpoint_dir)
    runs_csv = Path(runs_csv_path)

    def _make_cfg(
        *,
        run_id: str,
        ckpt_name: str,
        imbalance_strategy: Literal["unweighted_ce", "weighted_sampler"],
        aug_level: str,
        stage1_epochs: int,
        stage2_epochs: int,
        lr_backbone: float,
        notes: str,
    ) -> TrainConfig:
        return TrainConfig(
            run_id=run_id,
            backbone_name=canonical,
            imbalance_strategy=imbalance_strategy,
            sampler_power=float(CONTROLLED_DL_SHARED_HPARAMS["sampler_power"]),
            aug_level=aug_level,
            stage1_epochs=stage1_epochs,
            stage2_epochs=stage2_epochs,
            patience=int(CONTROLLED_DL_SHARED_HPARAMS["total_epochs"]),
            batch_size=batch_size,
            grad_accum_steps=grad_accum,
            lr_stage1=float(CONTROLLED_DL_SHARED_HPARAMS["lr_stage1"]),
            lr_backbone=float(lr_backbone),
            lr_head=float(CONTROLLED_DL_SHARED_HPARAMS["lr_head"]),
            weight_decay=float(CONTROLLED_DL_SHARED_HPARAMS["weight_decay"]),
            head_dropout=float(CONTROLLED_DL_SHARED_HPARAMS["head_dropout"]),
            drop_path_rate=float(CONTROLLED_DL_SHARED_HPARAMS["drop_path_rate"]),
            use_metadata=False,
            use_amp=use_amp,
            pretrained=pretrained,
            num_workers=num_workers,
            seed=seed,
            checkpoint_path=ckpt_root / ckpt_name,
            runs_csv_path=runs_csv,
            notes=notes,
        )

    cfg_raw = _make_cfg(
        run_id=spec.raw_run_id,
        ckpt_name=CONTROLLED_DL_CHECKPOINT_NAMES[spec.raw_run_id],
        imbalance_strategy="unweighted_ce",
        aug_level="none",
        stage1_epochs=0,
        stage2_epochs=8,
        lr_backbone=default_lr,
        notes=(
            f"Controlled Step 0 (No EDA, {spec.display_name}): raw 224x224 images, "
            f"no aug, 1-stage 8 ep, unweighted CE, eff_bs={eff_bs}."
        ),
    )

    cfg_intermediate: TrainConfig | None = None
    if spec.intermediate_run_id is not None:
        cfg_intermediate = _make_cfg(
            run_id=spec.intermediate_run_id,
            ckpt_name=CONTROLLED_DL_CHECKPOINT_NAMES[spec.intermediate_run_id],
            imbalance_strategy="unweighted_ce",
            aug_level="medium",
            stage1_epochs=2,
            stage2_epochs=6,
            lr_backbone=default_lr,
            notes=(
                f"Controlled Step 1 (+EDA Aug & 2-Stage, {spec.display_name}): "
                f"dermoscopy medium aug, 2+6 ep, unweighted CE, eff_bs={eff_bs}."
            ),
        )

    cfg_eda = _make_cfg(
        run_id=spec.eda_run_id,
        ckpt_name=CONTROLLED_DL_CHECKPOINT_NAMES[spec.eda_run_id],
        imbalance_strategy="weighted_sampler",
        aug_level="medium",
        stage1_epochs=2,
        stage2_epochs=6,
        lr_backbone=default_lr,
        notes=(
            f"Controlled Step 2 (+EDA WeightedSampler power=0.5, {spec.display_name}): "
            f"dermoscopy aug, 2+6 ep, balanced sampling, lr_bb={default_lr:g}, eff_bs={eff_bs}."
        ),
    )

    raw_tune_trials: list[TrainConfig] = []
    for lr_val in lr_grid:
        if np.isclose(lr_val, default_lr):
            raw_tune_trials.append(cfg_raw)
        else:
            raw_trial_id = _tune_trial_run_id(spec, lr_val, branch="raw")
            raw_trial_ckpt = _tune_trial_checkpoint_name(spec, lr_val, branch="raw")
            raw_tune_trials.append(
                _make_cfg(
                    run_id=raw_trial_id,
                    ckpt_name=raw_trial_ckpt,
                    imbalance_strategy="unweighted_ce",
                    aug_level="none",
                    stage1_epochs=0,
                    stage2_epochs=8,
                    lr_backbone=lr_val,
                    notes=(
                        f"Controlled No-EDA + Tuning trial ({spec.display_name}, lr_bb={lr_val:g}): "
                        f"raw 224x224 images, no aug, 1-stage 8 ep, unweighted CE, eff_bs={eff_bs}."
                    ),
                )
            )

    tune_trials: list[TrainConfig] = []
    for lr_val in lr_grid:
        if np.isclose(lr_val, default_lr):
            tune_trials.append(cfg_eda)
        else:
            trial_id = _tune_trial_run_id(spec, lr_val, branch="eda")
            trial_ckpt = _tune_trial_checkpoint_name(spec, lr_val, branch="eda")
            tune_trials.append(
                _make_cfg(
                    run_id=trial_id,
                    ckpt_name=trial_ckpt,
                    imbalance_strategy="weighted_sampler",
                    aug_level="medium",
                    stage1_epochs=2,
                    stage2_epochs=6,
                    lr_backbone=lr_val,
                    notes=(
                        f"Controlled EDA + Tuning trial ({spec.display_name}, lr_bb={lr_val:g}): "
                        f"dermoscopy aug, 2+6 ep, weighted_sampler power=0.5, eff_bs={eff_bs}."
                    ),
                )
            )

    bundle = {
        "spec": spec,
        "raw": cfg_raw,
        "raw_tune_trials": tuple(raw_tune_trials),
        "intermediate": cfg_intermediate,
        "eda": cfg_eda,
        "tune_trials": tuple(tune_trials),
    }
    validate_cnn_group_invariants(bundle)
    return bundle


def validate_cnn_group_invariants(bundle: Mapping[str, Any]) -> None:
    """Assert same backbone, image-only, pretrained, seed, epoch budget, eff_bs, and isolated Raw/EDA trials."""
    spec: ControlledCnnSpec = bundle["spec"]
    cfg_raw: TrainConfig = bundle["raw"]
    raw_tune_trials: Sequence[TrainConfig] = bundle["raw_tune_trials"]
    cfg_intermediate: TrainConfig | None = bundle.get("intermediate")
    cfg_eda: TrainConfig = bundle["eda"]
    tune_trials: Sequence[TrainConfig] = bundle["tune_trials"]

    all_configs: list[TrainConfig] = [cfg_raw, *raw_tune_trials, cfg_eda, *tune_trials]
    if cfg_intermediate is not None:
        all_configs.append(cfg_intermediate)

    expected_eff_bs = int(CONTROLLED_DL_SHARED_HPARAMS["effective_batch_size"])
    expected_epochs = int(CONTROLLED_DL_SHARED_HPARAMS["total_epochs"])
    expected_lr_head = float(CONTROLLED_DL_SHARED_HPARAMS["lr_head"])
    expected_wd = float(CONTROLLED_DL_SHARED_HPARAMS["weight_decay"])
    expected_drop = float(CONTROLLED_DL_SHARED_HPARAMS["head_dropout"])
    expected_dp = float(CONTROLLED_DL_SHARED_HPARAMS["drop_path_rate"])

    for cfg in all_configs:
        if canonicalize_backbone_name(cfg.backbone_name) != spec.backbone_name:
            raise ValueError(f"{cfg.run_id}: expected backbone {spec.backbone_name}, got {cfg.backbone_name}.")
        if cfg.stage1_epochs + cfg.stage2_epochs != expected_epochs:
            raise ValueError(
                f"{cfg.run_id}: expected total epochs == {expected_epochs}, "
                f"got {cfg.stage1_epochs + cfg.stage2_epochs}."
            )
        if cfg.batch_size * cfg.grad_accum_steps != expected_eff_bs:
            raise ValueError(
                f"{cfg.run_id}: expected effective batch size == {expected_eff_bs}, "
                f"got {cfg.batch_size * cfg.grad_accum_steps}."
            )
        if cfg.lr_head != expected_lr_head or cfg.weight_decay != expected_wd:
            raise ValueError(f"{cfg.run_id}: optimizer head LR or weight decay deviates from shared control budget.")
        if cfg.head_dropout != expected_drop or cfg.drop_path_rate != expected_dp:
            raise ValueError(f"{cfg.run_id}: regularization hyperparameters deviate from shared control budget.")
        if cfg.use_metadata:
            raise ValueError(f"{cfg.run_id}: controlled visual CNN protocol forbids metadata inputs.")
        if cfg.checkpoint_path is not None:
            _assert_non_leaky_checkpoint_path(cfg.checkpoint_path)

    for raw_cfg in (cfg_raw, *raw_tune_trials):
        if (
            raw_cfg.aug_level != "none"
            or raw_cfg.stage1_epochs != 0
            or raw_cfg.stage2_epochs != expected_epochs
            or raw_cfg.imbalance_strategy != "unweighted_ce"
        ):
            raise ValueError(
                f"{raw_cfg.run_id}: raw branch config must keep aug='none', 0+{expected_epochs} ep, unweighted_ce."
            )

    for eda_cfg in (cfg_eda, *tune_trials):
        if (
            eda_cfg.aug_level != "medium"
            or eda_cfg.stage1_epochs != 2
            or eda_cfg.stage2_epochs != expected_epochs - 2
            or eda_cfg.imbalance_strategy != "weighted_sampler"
        ):
            raise ValueError(
                f"{eda_cfg.run_id}: EDA branch config must keep aug='medium', 2+{expected_epochs - 2} ep, weighted_sampler."
            )

    raw_ids = {cfg.run_id for cfg in raw_tune_trials}
    eda_ids = {cfg.run_id for cfg in tune_trials}
    if not raw_ids.isdisjoint(eda_ids):
        raise ValueError(f"{spec.backbone_name}: raw and EDA tuning run_ids overlap: {sorted(raw_ids & eda_ids)}")

    raw_ckpts = {cfg.checkpoint_path.name for cfg in raw_tune_trials if cfg.checkpoint_path is not None}
    eda_ckpts = {cfg.checkpoint_path.name for cfg in tune_trials if cfg.checkpoint_path is not None}
    if not raw_ckpts.isdisjoint(eda_ckpts):
        raise ValueError(
            f"{spec.backbone_name}: raw and EDA tuning checkpoints overlap: {sorted(raw_ckpts & eda_ckpts)}"
        )

    if len({cfg.seed for cfg in all_configs}) != 1:
        raise ValueError(f"{spec.backbone_name}: all controlled CNN configs must share the same random seed.")
    if len({cfg.pretrained for cfg in all_configs}) != 1:
        raise ValueError(f"{spec.backbone_name}: all controlled CNN configs must share the same pretrained flag.")

    if len({round(cfg.lr_backbone, 10) for cfg in raw_tune_trials}) < 2:
        raise ValueError(f"{spec.backbone_name}: raw tuning search requires >= 2 distinct lr_backbone candidates.")
    if len({round(cfg.lr_backbone, 10) for cfg in tune_trials}) < 2:
        raise ValueError(f"{spec.backbone_name}: EDA tuning search requires >= 2 distinct lr_backbone candidates.")


def build_controlled_dl_train_configs(
    *,
    checkpoint_dir: Path = MODELS_DIR,
    runs_csv_path: Path = DEFAULT_EDA_GPU_RUNS_CSV_PATH,
    num_workers: int = 2,
    seed: int = DEFAULT_SEED,
    pretrained: bool = True,
    use_amp: bool = True,
) -> tuple[TrainConfig, TrainConfig, TrainConfig]:
    """Build the 3 legacy EfficientNet-B0 ladder configs (Raw, Step 1 Aug+2-stage, Step 2 EDA Balanced)."""
    bundle = build_cnn_controlled_configs(
        "efficientnet_b0",
        checkpoint_dir=checkpoint_dir,
        runs_csv_path=runs_csv_path,
        num_workers=num_workers,
        seed=seed,
        pretrained=pretrained,
        use_amp=use_amp,
    )
    cfg_intermediate = bundle["intermediate"]
    assert cfg_intermediate is not None
    return bundle["raw"], cfg_intermediate, bundle["eda"]


def validate_controlled_dl_invariants(configs: Sequence[TrainConfig]) -> None:
    """Assert the 3 EfficientNet-B0 ladder configs share identical backbone, epoch budget, and optimizer hparams."""
    if len(configs) != 3:
        raise ValueError(f"Expected exactly 3 controlled DL configs, got {len(configs)}.")

    for cfg in configs:
        if cfg.backbone_name != "efficientnet_b0":
            raise ValueError(f"{cfg.run_id}: expected backbone efficientnet_b0, got {cfg.backbone_name}.")
        if cfg.stage1_epochs + cfg.stage2_epochs != 8:
            raise ValueError(f"{cfg.run_id}: expected total epochs == 8, got {cfg.stage1_epochs + cfg.stage2_epochs}.")
        if cfg.batch_size * cfg.grad_accum_steps != 32:
            raise ValueError(f"{cfg.run_id}: expected effective batch_size == 32, got {cfg.batch_size}.")
        if cfg.lr_backbone != 1e-4 or cfg.lr_head != 5e-4 or cfg.weight_decay != 1e-2:
            raise ValueError(f"{cfg.run_id}: optimizer hyperparameters deviate from shared control budget.")
        if cfg.head_dropout != 0.2 or cfg.drop_path_rate != 0.1:
            raise ValueError(f"{cfg.run_id}: regularization hyperparameters deviate from shared control budget.")
        if cfg.use_metadata:
            raise ValueError(f"{cfg.run_id}: controlled visual ladder must keep use_metadata=False.")
        if cfg.checkpoint_path is not None:
            _assert_non_leaky_checkpoint_path(cfg.checkpoint_path)

    if len({cfg.seed for cfg in configs}) != 1:
        raise ValueError("All 3 controlled DL configs must share the same random seed.")


def _load_completed_gpu_run_log(runs_csv_path: Path) -> dict[str, dict[str, Any]]:
    """Load completed run records from eda_ctrl_gpu_runs.csv keyed by run_id."""
    if not runs_csv_path.is_file() or runs_csv_path.stat().st_size == 0:
        return {}
    df = pd.read_csv(runs_csv_path)
    if "run_id" not in df.columns:
        return {}
    records: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        records[str(row["run_id"])] = dict(row)
    return records


def compute_train_val_fingerprint(labels_df: pd.DataFrame) -> str:
    """Compute a stable SHA-256 fingerprint over train/val rows (split, image, cluster_id, label)."""
    tv = labels_df.loc[labels_df["split"].isin(("train", "val"))].copy()
    if tv.empty:
        raise ValueError("Cannot compute partition fingerprint with no train/val rows.")
    clusters = assign_cluster_ids(tv)
    records = sorted(
        zip(
            tv["split"].astype(str).str.strip().tolist(),
            tv["image"].astype(str).str.strip().tolist(),
            clusters.astype(str).tolist(),
            tv["label"].astype(str).str.strip().tolist(),
            strict=True,
        )
    )
    digest = hashlib.sha256()
    for split_name, img_id, cluster_id, label in records:
        digest.update(json.dumps([split_name, img_id, cluster_id, label], separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def is_custom_splits_mode(
    expected_splits: Mapping[str, int] | None,
    labels_df: pd.DataFrame,
) -> bool:
    """Return True whenever expected_splits or actual split counts deviate from canonical splits."""
    if expected_splits is None or dict(expected_splits) != dict(EXPECTED_SPLIT_COUNTS):
        return True
    actual_counts = {split_name: int((labels_df["split"] == split_name).sum()) for split_name in EXPECTED_SPLIT_COUNTS}
    return actual_counts != dict(EXPECTED_SPLIT_COUNTS)


def resolve_partition_artifact_dir(
    base_dir: Path,
    *,
    partition_fingerprint: str,
    is_custom_split: bool,
) -> Path:
    """Isolate custom-split artifact directories by partition fingerprint without touching canonical dirs."""
    root = Path(base_dir)
    if not is_custom_split:
        return root
    tag = f"split_{partition_fingerprint[:12]}"
    if root.name == tag and root.parent.name == "custom_splits":
        return root
    return root / "custom_splits" / tag


def resolve_partition_artifact_file(
    base_file: Path,
    *,
    partition_fingerprint: str,
    is_custom_split: bool,
) -> Path:
    """Isolate custom-split output/log files by partition fingerprint without touching canonical files."""
    target = Path(base_file)
    if not is_custom_split:
        return target
    tag = f"split_{partition_fingerprint[:12]}"
    if target.parent.name == tag and target.parent.parent.name == "custom_splits":
        return target
    return target.parent / "custom_splits" / tag / target.name


def normalize_controlled_cnn_backbones(
    cnn_backbones: Sequence[str],
    *,
    require_full_set: bool,
) -> tuple[str, ...]:
    """Validate controlled CNN backbone names, reject duplicates, and enforce canonical full order when required."""
    if not cnn_backbones:
        raise ValueError(f"cnn_backbones must be non-empty; expected values in {CONTROLLED_CNN_ORDER}.")
    canonical_list: list[str] = []
    seen: set[str] = set()
    duplicates: list[str] = []
    for raw_name in cnn_backbones:
        canonical = canonicalize_backbone_name(str(raw_name))
        if canonical not in CONTROLLED_CNN_SPECS:
            raise ValueError(
                f"Unsupported controlled CNN backbone {raw_name!r}; expected values in {CONTROLLED_CNN_ORDER}."
            )
        if canonical in seen:
            duplicates.append(canonical)
        else:
            seen.add(canonical)
            canonical_list.append(canonical)
    if duplicates:
        raise ValueError(
            f"Duplicate CNN backbones are not allowed: {sorted(set(duplicates))} (got {list(cnn_backbones)})."
        )
    if require_full_set:
        missing = [bb for bb in CONTROLLED_CNN_ORDER if bb not in seen]
        if missing:
            raise ValueError(
                f"Full EDA vs No-EDA comparison requires all 3 controlled CNN backbones "
                f"{list(CONTROLLED_CNN_ORDER)} (missing {missing}; got {canonical_list}). "
                "Pass --only-cnn-run to execute a CNN subset."
            )
        return CONTROLLED_CNN_ORDER
    return tuple(canonical_list)


def _write_json_atomically(payload: Mapping[str, Any], path: Path) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp.json",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def get_gpu_runs_provenance_path(runs_csv_path: Path) -> Path:
    """Return atomic provenance manifest path paired with a GPU runs CSV."""
    target = Path(runs_csv_path)
    return target.with_name(f"{target.stem}.provenance.json")


def _load_completed_gpu_run_provenance(runs_csv_path: Path) -> dict[str, dict[str, Any]]:
    prov_path = get_gpu_runs_provenance_path(runs_csv_path)
    if not prov_path.is_file() or prov_path.stat().st_size == 0:
        return {}
    try:
        data = json.loads(prov_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        return {}
    runs = data.get("runs")
    if not isinstance(runs, dict):
        return {}
    return {str(k): dict(v) for k, v in runs.items() if isinstance(v, dict)}


def _expected_checkpoint_protocol_config(cfg: TrainConfig) -> dict[str, Any]:
    return {
        "backbone_name": canonicalize_backbone_name(cfg.backbone_name),
        "stage1_epochs": int(cfg.stage1_epochs),
        "stage2_epochs": int(cfg.stage2_epochs),
        "effective_batch_size": int(cfg.batch_size * cfg.grad_accum_steps),
        "lr_backbone": float(cfg.lr_backbone),
        "lr_head": float(cfg.lr_head),
        "weight_decay": float(cfg.weight_decay),
        "head_dropout": float(cfg.head_dropout),
        "drop_path_rate": float(cfg.drop_path_rate),
        "aug_level": str(cfg.aug_level),
        "imbalance_strategy": str(cfg.imbalance_strategy),
        "sampler_power": float(cfg.sampler_power) if cfg.imbalance_strategy == "weighted_sampler" else None,
        "seed": int(cfg.seed),
        "pretrained": bool(cfg.pretrained),
        "use_metadata": False,
    }


def _invalidate_completed_run_record(run_id: str, runs_csv_path: Path) -> None:
    """Durably remove any prior completed log and provenance entry for run_id while preserving sibling runs."""
    target_csv = Path(runs_csv_path)
    if target_csv.is_file() and target_csv.stat().st_size > 0:
        df = pd.read_csv(target_csv)
        if "run_id" in df.columns and (df["run_id"].astype(str) == str(run_id)).any():
            filtered = df.loc[df["run_id"].astype(str) != str(run_id)]
            ordered_cols = [c for c in EXPERIMENT_RUNS_COLUMNS if c in filtered.columns]
            extra_cols = [c for c in filtered.columns if c not in ordered_cols]
            filtered = filtered[[*ordered_cols, *extra_cols]]
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    newline="",
                    dir=target_csv.parent,
                    prefix=f".{target_csv.name}.",
                    suffix=".tmp.csv",
                    delete=False,
                ) as handle:
                    tmp_path = Path(handle.name)
                    filtered.to_csv(handle, index=False)
                os.replace(tmp_path, target_csv)
            except Exception:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
                raise

    prov_path = get_gpu_runs_provenance_path(target_csv)
    if prov_path.is_file() and prov_path.stat().st_size > 0:
        existing = _load_completed_gpu_run_provenance(target_csv)
        if str(run_id) in existing:
            existing.pop(str(run_id), None)
            _write_json_atomically({"schema_version": 1, "runs": existing}, prov_path)


def _record_completed_run_provenance(
    cfg: TrainConfig,
    summary: TrainSummary,
    *,
    partition_fingerprint: str,
) -> Path:
    """Atomically attest a completed CNN checkpoint after training succeeds."""
    if cfg.checkpoint_path is None or not cfg.checkpoint_path.is_file():
        raise FileNotFoundError(f"Cannot attest completed run {cfg.run_id}: missing checkpoint {cfg.checkpoint_path}")
    prov_path = get_gpu_runs_provenance_path(cfg.runs_csv_path)
    existing = _load_completed_gpu_run_provenance(cfg.runs_csv_path)
    mal_auc = round(float(summary.best_val_malignant_auc), 4) if np.isfinite(summary.best_val_malignant_auc) else None
    existing[cfg.run_id] = {
        "run_id": cfg.run_id,
        "backbone_name": canonicalize_backbone_name(cfg.backbone_name),
        "checkpoint_name": cfg.checkpoint_path.name,
        "checkpoint_sha256": _file_sha256(cfg.checkpoint_path),
        "partition_fingerprint": str(partition_fingerprint),
        "best_epoch": int(summary.best_epoch),
        "val_bal_acc": round(float(summary.best_val_bal_acc), 4),
        "val_macro_f1": round(float(summary.best_val_macro_f1), 4),
        "val_mel_recall": round(float(summary.best_val_mel_recall), 4),
        "val_malignant_auc": mal_auc,
        "val_accuracy": round(float(summary.best_val_accuracy), 4),
        "protocol_config": _expected_checkpoint_protocol_config(cfg),
    }
    return _write_json_atomically({"schema_version": 1, "runs": existing}, prov_path)


def _parse_positive_int(mapping: Mapping[str, Any], key: str) -> int | None:
    raw = mapping.get(key)
    if raw is None or (isinstance(raw, float) and not np.isfinite(raw)):
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val >= 1 else None


def _parse_optional_finite_float(mapping: Mapping[str, Any], key: str) -> float | None:
    raw = mapping.get(key)
    if raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if np.isfinite(val) else None


def _verify_protocol_config_dict(actual: Mapping[str, Any], expected: Mapping[str, Any]) -> str | None:
    float_keys = ("lr_backbone", "lr_head", "weight_decay", "head_dropout", "drop_path_rate")
    for key, exp_val in expected.items():
        if key not in actual:
            return f"missing:{key}"
        act_val = actual[key]
        if key == "sampler_power":
            if exp_val is None:
                if act_val is not None:
                    return key
            else:
                if act_val is None or not np.isclose(float(act_val), float(exp_val)):
                    return key
        elif key in float_keys:
            if act_val is None or not np.isclose(float(act_val), float(exp_val)):
                return key
        elif act_val != exp_val:
            return key
    return None


def check_reusable_checkpoint(
    cfg: TrainConfig,
    *,
    completed_runs: Mapping[str, Mapping[str, Any]],
    completed_provenance: Mapping[str, Mapping[str, Any]] | None = None,
    expected_partition_fingerprint: str | None = None,
) -> tuple[bool, dict[str, Any] | None, str]:
    """Verify checkpoint, completed log, and provenance evidence all bind to cfg and the current split."""
    if cfg.checkpoint_path is None or not cfg.checkpoint_path.is_file():
        return False, None, "checkpoint_missing"
    _assert_non_leaky_checkpoint_path(cfg.checkpoint_path)
    if cfg.run_id not in completed_runs:
        return False, None, "run_not_in_completed_gpu_log"

    expected_fp = str(expected_partition_fingerprint).strip() if expected_partition_fingerprint is not None else ""
    if not expected_fp:
        return False, None, "missing_partition_fingerprint"

    prov_map = (
        completed_provenance
        if completed_provenance is not None
        else _load_completed_gpu_run_provenance(cfg.runs_csv_path)
    )
    if cfg.run_id not in prov_map:
        return False, None, "missing_checkpoint_provenance"
    prov_rec = prov_map[cfg.run_id]

    if str(prov_rec.get("run_id", "")) != cfg.run_id:
        return False, None, "provenance_run_id_mismatch"
    if str(prov_rec.get("checkpoint_name", "")) != cfg.checkpoint_path.name:
        return False, None, "provenance_checkpoint_name_mismatch"
    prov_fp = str(prov_rec.get("partition_fingerprint", "")).strip()
    if not prov_fp:
        return False, None, "missing_partition_fingerprint"
    if prov_fp != expected_fp:
        return False, None, "partition_fingerprint_mismatch"

    expected_proto = _expected_checkpoint_protocol_config(cfg)
    prov_proto = prov_rec.get("protocol_config")
    if not isinstance(prov_proto, Mapping):
        return False, None, "missing_provenance_protocol_config"
    proto_err = _verify_protocol_config_dict(prov_proto, expected_proto)
    if proto_err is not None:
        return False, None, f"provenance_config_mismatch:{proto_err}"

    try:
        payload = torch.load(cfg.checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as exc:  # pragma: no cover - defensive corruption guard
        return False, None, f"checkpoint_unreadable: {exc}"

    if str(payload.get("run_id", "")) != cfg.run_id:
        return False, None, "checkpoint_run_id_mismatch"
    saved_bb = canonicalize_backbone_name(str(payload.get("backbone_name", "")))
    expected_bb = canonicalize_backbone_name(cfg.backbone_name)
    if saved_bb != expected_bb:
        return False, None, f"backbone_mismatch ({saved_bb} != {cfg.backbone_name})"
    if bool(payload.get("is_multimodal", False)):
        return False, None, "checkpoint_is_multimodal"

    saved_cfg = payload.get("config", {})
    if not isinstance(saved_cfg, dict):
        return False, None, "missing_config_dict"

    saved_eff_bs = int(saved_cfg.get("batch_size", 0)) * int(saved_cfg.get("grad_accum_steps", 1))
    expected_eff_bs = cfg.batch_size * cfg.grad_accum_steps
    checks = [
        (int(saved_cfg.get("stage1_epochs", -1)) == cfg.stage1_epochs, "stage1_epochs"),
        (int(saved_cfg.get("stage2_epochs", -1)) == cfg.stage2_epochs, "stage2_epochs"),
        (saved_eff_bs == expected_eff_bs, "effective_batch_size"),
        (np.isclose(float(saved_cfg.get("lr_backbone", -1.0)), cfg.lr_backbone), "lr_backbone"),
        (np.isclose(float(saved_cfg.get("lr_head", -1.0)), cfg.lr_head), "lr_head"),
        (np.isclose(float(saved_cfg.get("weight_decay", -1.0)), cfg.weight_decay), "weight_decay"),
        (np.isclose(float(saved_cfg.get("head_dropout", -1.0)), cfg.head_dropout), "head_dropout"),
        (np.isclose(float(saved_cfg.get("drop_path_rate", -1.0)), cfg.drop_path_rate), "drop_path_rate"),
        (str(saved_cfg.get("aug_level", "")) == cfg.aug_level, "aug_level"),
        (str(saved_cfg.get("imbalance_strategy", "")) == cfg.imbalance_strategy, "imbalance_strategy"),
        (int(saved_cfg.get("seed", -1)) == cfg.seed, "seed"),
        (bool(saved_cfg.get("pretrained", True)) == cfg.pretrained, "pretrained"),
        (not bool(saved_cfg.get("use_metadata", False)), "use_metadata"),
    ]
    if cfg.imbalance_strategy == "weighted_sampler":
        checks.append((np.isclose(float(saved_cfg.get("sampler_power", -1.0)), cfg.sampler_power), "sampler_power"))

    for passed, field_name in checks:
        if not passed:
            return False, None, f"config_mismatch:{field_name}"

    run_record = completed_runs[cfg.run_id]
    ckpt_epoch = _parse_positive_int(payload, "best_epoch")
    log_epoch = _parse_positive_int(run_record, "best_epoch")
    prov_epoch = _parse_positive_int(prov_rec, "best_epoch")
    if ckpt_epoch is None or log_epoch is None or prov_epoch is None:
        return False, None, "missing_best_epoch"
    if not (ckpt_epoch == log_epoch == prov_epoch):
        return False, None, f"best_epoch_mismatch:ckpt={ckpt_epoch},log={log_epoch},prov={prov_epoch}"

    log_model = str(run_record.get("model", "")).strip()
    if not log_model:
        return False, None, "missing_log_model"
    if canonicalize_backbone_name(log_model) != expected_bb:
        return False, None, "log_model_mismatch"

    raw_log_params = run_record.get("params")
    if raw_log_params is None or (isinstance(raw_log_params, float) and not np.isfinite(raw_log_params)):
        return False, None, "missing_log_params"
    try:
        log_params = json.loads(str(raw_log_params)) if isinstance(raw_log_params, str) else dict(raw_log_params)
    except Exception:
        return False, None, "invalid_log_params"
    if not isinstance(log_params, dict):
        return False, None, "invalid_log_params"

    log_param_checks = [
        (str(log_params.get("strategy", "")) == cfg.imbalance_strategy, "strategy"),
        (str(log_params.get("aug", "")) == cfg.aug_level, "aug"),
        (int(log_params.get("s1_ep", -1)) == cfg.stage1_epochs, "s1_ep"),
        (int(log_params.get("s2_ep", -1)) == cfg.stage2_epochs, "s2_ep"),
        (int(log_params.get("eff_bs", -1)) == expected_eff_bs, "eff_bs"),
        (np.isclose(float(log_params.get("lr_bb", -1.0)), cfg.lr_backbone), "lr_bb"),
        (np.isclose(float(log_params.get("lr_head", -1.0)), cfg.lr_head), "lr_head"),
        (np.isclose(float(log_params.get("drop_path_rate", -1.0)), cfg.drop_path_rate), "drop_path_rate"),
        (int(log_params.get("seed", -1)) == cfg.seed, "seed"),
    ]
    if cfg.imbalance_strategy == "weighted_sampler":
        log_sp = log_params.get("sampler_power")
        log_param_checks.append((log_sp is not None and np.isclose(float(log_sp), cfg.sampler_power), "sampler_power"))
    for passed, field_name in log_param_checks:
        if not passed:
            return False, None, f"log_params_mismatch:{field_name}"

    ckpt_metrics = payload.get("best_val_metrics")
    if not isinstance(ckpt_metrics, Mapping):
        return False, None, "missing_checkpoint_val_metrics"
    ckpt_top_bal = _parse_optional_finite_float(payload, "best_val_bal_acc")
    ckpt_bal = _parse_optional_finite_float(ckpt_metrics, "val_bal_acc")
    if ckpt_top_bal is None or ckpt_bal is None:
        return False, None, "missing_metric_evidence:val_bal_acc"
    if not np.isclose(ckpt_top_bal, ckpt_bal, atol=1e-4):
        return False, None, "metric_mismatch:best_val_bal_acc"

    for metric_key in ("val_bal_acc", "val_macro_f1", "val_mel_recall", "val_accuracy"):
        c_val = _parse_optional_finite_float(ckpt_metrics, metric_key)
        l_val = _parse_optional_finite_float(run_record, metric_key)
        p_val = _parse_optional_finite_float(prov_rec, metric_key)
        if c_val is None or l_val is None or p_val is None:
            return False, None, f"missing_metric_evidence:{metric_key}"
        if not (
            np.isclose(c_val, l_val, atol=1e-4)
            and np.isclose(c_val, p_val, atol=1e-4)
            and np.isclose(l_val, p_val, atol=1e-4)
        ):
            return False, None, f"metric_mismatch:{metric_key}"

    auc_vals = (
        _parse_optional_finite_float(ckpt_metrics, "val_malignant_auc"),
        _parse_optional_finite_float(run_record, "val_malignant_auc"),
        _parse_optional_finite_float(prov_rec, "val_malignant_auc"),
    )
    if any(v is not None for v in auc_vals):
        if any(v is None for v in auc_vals):
            return False, None, "missing_metric_evidence:val_malignant_auc"
        c_auc, l_auc, p_auc = auc_vals
        assert c_auc is not None and l_auc is not None and p_auc is not None
        if not (
            np.isclose(c_auc, l_auc, atol=1e-4)
            and np.isclose(c_auc, p_auc, atol=1e-4)
            and np.isclose(l_auc, p_auc, atol=1e-4)
        ):
            return False, None, "metric_mismatch:val_malignant_auc"

    prov_sha = str(prov_rec.get("checkpoint_sha256", "")).strip()
    if len(prov_sha) != 64:
        return False, None, "missing_checkpoint_digest"
    if _file_sha256(cfg.checkpoint_path) != prov_sha:
        return False, None, "checkpoint_digest_mismatch"

    return True, payload, "matched"


def _evaluate_cnn_checkpoint_val(
    cfg: TrainConfig,
    val_df: pd.DataFrame,
    y_val: NDArray[np.int64],
    *,
    raw_dir: Path,
    device: torch.device,
    num_workers: int,
    use_amp: bool,
    seed: int,
) -> NDArray[np.float64]:
    assert cfg.checkpoint_path is not None
    _assert_non_leaky_checkpoint_path(cfg.checkpoint_path)
    logits, _, eval_labels, _ = predict_checkpoint_logits(
        cfg.checkpoint_path,
        val_df,
        split="val",
        raw_dir=raw_dir,
        batch_size=max(cfg.batch_size, 32),
        num_workers=num_workers,
        use_tta=False,
        use_amp=use_amp,
        device=device,
        allow_test_split=False,
        seed=seed,
    )
    if not np.array_equal(eval_labels, y_val):
        raise ValueError(f"Validation label alignment mismatch for {cfg.run_id}.")
    return apply_temperature_scaling(logits, 1.0)


def _train_or_reuse_cnn_config(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    y_val: NDArray[np.int64],
    cfg: TrainConfig,
    *,
    raw_dir: Path,
    device: torch.device,
    num_workers: int,
    use_amp: bool,
    seed: int,
    resume: bool,
    partition_fingerprint: str,
) -> dict[str, Any]:
    """Train a single CNN TrainConfig or reuse its protocol-verified checkpoint, returning val probs and metadata."""
    completed_runs = _load_completed_gpu_run_log(cfg.runs_csv_path) if resume else {}
    completed_provenance = _load_completed_gpu_run_provenance(cfg.runs_csv_path) if resume else {}
    reusable, payload, reason = (
        check_reusable_checkpoint(
            cfg,
            completed_runs=completed_runs,
            completed_provenance=completed_provenance,
            expected_partition_fingerprint=partition_fingerprint,
        )
        if resume
        else (
            False,
            None,
            "resume_disabled",
        )
    )

    if reusable and payload is not None:
        logger.info("[%s] Reusing protocol-verified checkpoint: %s", cfg.run_id, cfg.checkpoint_path)
        run_record = completed_runs[cfg.run_id]
        best_epoch = int(payload.get("best_epoch", int(run_record.get("best_epoch", 0))))
        train_time_sec = float(run_record.get("train_time_min", np.nan)) * 60.0
        source_origin = "reused_checkpoint"
    else:
        # Durably invalidate any prior completed record before writing new checkpoints for this run_id.
        _invalidate_completed_run_record(cfg.run_id, cfg.runs_csv_path)
        logger.info("[%s] Training fresh CNN run (%s) on %s...", cfg.run_id, reason, device)
        summary: TrainSummary = train_two_stage_visual_model(
            train_df,
            val_df,
            cfg,
            raw_dir=raw_dir,
            device=device,
            log_to_csv=True,
        )
        _record_completed_run_provenance(
            cfg,
            summary,
            partition_fingerprint=partition_fingerprint,
        )
        best_epoch = int(summary.best_epoch)
        train_time_sec = float(summary.train_time_min) * 60.0
        source_origin = "fresh_gpu_run" if device.type == "cuda" else "fresh_cpu_run"

    val_probs = _evaluate_cnn_checkpoint_val(
        cfg,
        val_df,
        y_val,
        raw_dir=raw_dir,
        device=device,
        num_workers=num_workers,
        use_amp=use_amp,
        seed=seed,
    )
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    assert cfg.checkpoint_path is not None
    params_payload: dict[str, Any] = {
        "aug_level": cfg.aug_level,
        "backbone_name": canonicalize_backbone_name(cfg.backbone_name),
        "batch_size": cfg.batch_size,
        "checkpoint": format_display_path(cfg.checkpoint_path),
        "drop_path_rate": cfg.drop_path_rate,
        "effective_batch_size": cfg.batch_size * cfg.grad_accum_steps,
        "grad_accum_steps": cfg.grad_accum_steps,
        "head_dropout": cfg.head_dropout,
        "imbalance_strategy": cfg.imbalance_strategy,
        "lr_backbone": cfg.lr_backbone,
        "lr_head": cfg.lr_head,
        "pretrained": cfg.pretrained,
        "sampler_power": cfg.sampler_power if cfg.imbalance_strategy == "weighted_sampler" else None,
        "stage1_epochs": cfg.stage1_epochs,
        "stage2_epochs": cfg.stage2_epochs,
        "total_epochs": cfg.stage1_epochs + cfg.stage2_epochs,
        "tta_views": 1,
        "use_metadata": False,
        "weight_decay": cfg.weight_decay,
    }
    return {
        "cfg": cfg,
        "best_epoch": best_epoch,
        "train_time_sec": train_time_sec,
        "val_probs": val_probs,
        "params": params_payload,
        "source_origin": source_origin,
    }


def select_best_tuning_trial(
    trial_results: Sequence[Mapping[str, Any]],
    *,
    default_run_id: str,
) -> tuple[Mapping[str, Any], bool]:
    """Select the highest val_balanced_accuracy trial, keeping default on ties (lr_grid places default first)."""
    if not trial_results:
        raise ValueError("trial_results must contain at least one trial.")
    best_trial = max(
        trial_results,
        key=lambda item: float(item["trial_entry"]["val_balanced_accuracy"]),
    )
    default_won = bool(str(best_trial["trial_entry"]["run_id"]) == str(default_run_id))
    return best_trial, default_won


def run_controlled_cnn_group(
    labels_df: pd.DataFrame,
    backbone_name: str,
    *,
    tau_star: float | None = None,
    raw_dir: Path = RAW_DATA_DIR,
    checkpoint_dir: Path = MODELS_DIR,
    runs_csv_path: Path = DEFAULT_EDA_GPU_RUNS_CSV_PATH,
    device: torch.device | None = None,
    num_workers: int = 2,
    seed: int = DEFAULT_SEED,
    pretrained: bool = True,
    use_amp: bool = True,
    hardware_label: str | None = None,
    batch_size_override: int | None = None,
    tune_lr_grid: Sequence[float] = CONTROLLED_CNN_TUNE_LR_GRID,
    resume: bool = True,
    only_raw_tuning: bool = False,
    expected_splits: Mapping[str, int] | None = None,
    verify_leakage: bool = True,
) -> list[dict[str, Any]]:
    """Run controlled 2x2 (Raw default, Raw + Tuning, optional Step 1, EDA default, EDA + Tuning) for one visual CNN."""
    seed_everything(seed)
    train_df, val_df, _, y_val = _prepare_train_val(
        labels_df,
        eval_split="val",
        expected_splits=expected_splits,
        verify_leakage=verify_leakage,
    )
    partition_fp = compute_train_val_fingerprint(labels_df)
    custom_splits = is_custom_splits_mode(expected_splits, labels_df)
    effective_resume = bool(resume and not custom_splits)
    if resume and not effective_resume:
        logger.info("CNN checkpoint reuse disabled in custom-splits mode to prevent cross-dataset contamination.")
    effective_checkpoint_dir = resolve_partition_artifact_dir(
        checkpoint_dir,
        partition_fingerprint=partition_fp,
        is_custom_split=custom_splits,
    )
    effective_runs_csv_path = resolve_partition_artifact_file(
        runs_csv_path,
        partition_fingerprint=partition_fp,
        is_custom_split=custom_splits,
    )
    run_device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw_name = hardware_label or (
        torch.cuda.get_device_name(0) if run_device.type == "cuda" and torch.cuda.is_available() else "CPU"
    )

    bundle = build_cnn_controlled_configs(
        backbone_name,
        checkpoint_dir=effective_checkpoint_dir,
        runs_csv_path=effective_runs_csv_path,
        num_workers=num_workers,
        seed=seed,
        pretrained=pretrained,
        use_amp=use_amp,
        batch_size_override=batch_size_override,
        tune_lr_grid=tune_lr_grid,
    )
    spec: ControlledCnnSpec = bundle["spec"]
    cfg_raw: TrainConfig = bundle["raw"]
    raw_tune_trials: tuple[TrainConfig, ...] = bundle["raw_tune_trials"]
    cfg_intermediate: TrainConfig | None = bundle["intermediate"]
    cfg_eda: TrainConfig = bundle["eda"]
    tune_trials: tuple[TrainConfig, ...] = bundle["tune_trials"]

    rows: list[dict[str, Any]] = []

    raw_res = _train_or_reuse_cnn_config(
        train_df,
        val_df,
        y_val,
        cfg_raw,
        raw_dir=raw_dir,
        device=run_device,
        num_workers=num_workers,
        use_amp=use_amp,
        seed=seed,
        resume=effective_resume,
        partition_fingerprint=partition_fp,
    )
    raw_label = (
        "Bước 0: EfficientNet-B0 thô (Không EDA, 1 giai đoạn, Unweighted CE)"
        if spec.backbone_name == "efficientnet_b0"
        else f"{spec.display_name} thô (Không EDA, 1 giai đoạn, Unweighted CE)"
    )
    rows.append(
        compute_comparison_row(
            experiment_id=cfg_raw.run_id,
            track=spec.track,
            label_vi=raw_label,
            has_eda_preprocessing=False,
            has_imbalance_handling=False,
            has_tuning=False,
            model_family=spec.display_name,
            hardware=hw_name,
            seed=seed,
            best_epoch=raw_res["best_epoch"],
            train_time_sec=raw_res["train_time_sec"],
            params=raw_res["params"],
            y_val=y_val,
            val_probs=raw_res["val_probs"],
            tau_star=tau_star,
            notes=cfg_raw.notes,
            model_group=spec.model_group,
            stage_role="no_eda",
            source_origin=raw_res["source_origin"],
        )
    )

    # Execute real hyperparameter tuning search on the No-EDA (Raw) branch across pre-specified lr_backbone grid.
    raw_trial_results: list[dict[str, Any]] = []
    raw_trial_log: list[dict[str, Any]] = []
    raw_total_search_sec = 0.0
    for trial_cfg in raw_tune_trials:
        if trial_cfg.run_id == cfg_raw.run_id:
            res = raw_res
        else:
            res = _train_or_reuse_cnn_config(
                train_df,
                val_df,
                y_val,
                trial_cfg,
                raw_dir=raw_dir,
                device=run_device,
                num_workers=num_workers,
                use_amp=use_amp,
                seed=seed,
                resume=effective_resume,
                partition_fingerprint=partition_fp,
            )
        cal_metrics = compute_calibration_metrics(y_val, res["val_probs"])
        trial_time = float(res["train_time_sec"]) if np.isfinite(res["train_time_sec"]) else 0.0
        raw_total_search_sec += trial_time
        trial_entry = {
            "run_id": trial_cfg.run_id,
            "lr_backbone": trial_cfg.lr_backbone,
            "best_epoch": int(res["best_epoch"]),
            "val_balanced_accuracy": round(cal_metrics.balanced_accuracy, 4),
            "val_macro_f1": round(cal_metrics.macro_f1, 4),
            "train_time_sec": round(trial_time, 2),
            "checkpoint": res["params"]["checkpoint"],
            "source_origin": res["source_origin"],
        }
        raw_trial_log.append(trial_entry)
        raw_trial_results.append({**res, "trial_entry": trial_entry})

    best_raw_trial, raw_default_won = select_best_tuning_trial(
        raw_trial_results,
        default_run_id=cfg_raw.run_id,
    )
    raw_winner_entry = best_raw_trial["trial_entry"]
    raw_tuned_params = {
        **best_raw_trial["params"],
        "branch": "no_eda_raw",
        "default_won": raw_default_won,
        "selected_lr_backbone": float(raw_winner_entry["lr_backbone"]),
        "selected_run_id": str(raw_winner_entry["run_id"]),
        "selection_criterion": "val_balanced_accuracy",
        "selection_note": "Selected on val (n=2448) over pre-specified raw lr_backbone grid; test remains locked.",
        "trial_log": raw_trial_log,
    }
    raw_lr_grid_str = ", ".join(f"{float(t['lr_backbone']):g}" for t in raw_trial_log)
    raw_tuned_notes = (
        f"Controlled No-EDA + Tuning ({spec.display_name}, image-only, no aug, 0+8 ep, unweighted_ce, "
        f"eff_bs={spec.effective_batch_size}): val-selected over lr_backbone in {{{raw_lr_grid_str}}}; "
        f"winner={raw_winner_entry['run_id']} (lr_bb={float(raw_winner_entry['lr_backbone']):g}, "
        f"default_won={raw_default_won})."
    )
    raw_any_fresh = any(t["source_origin"] != "reused_checkpoint" for t in raw_trial_log)
    raw_tuned_source = (
        ("fresh_gpu_run" if run_device.type == "cuda" else "fresh_cpu_run") if raw_any_fresh else "reused_checkpoint"
    )
    rows.append(
        compute_comparison_row(
            experiment_id=spec.raw_tuned_run_id,
            track=spec.track,
            label_vi=f"{spec.display_name} thô + Tinh chỉnh siêu tham số (Không EDA, chọn trên val)",
            has_eda_preprocessing=False,
            has_imbalance_handling=False,
            has_tuning=True,
            model_family=spec.display_name,
            hardware=hw_name,
            seed=seed,
            best_epoch=best_raw_trial["best_epoch"],
            train_time_sec=raw_total_search_sec,
            params=raw_tuned_params,
            y_val=y_val,
            val_probs=best_raw_trial["val_probs"],
            tau_star=tau_star,
            notes=raw_tuned_notes,
            model_group=spec.model_group,
            stage_role="no_eda_tuned",
            source_origin=raw_tuned_source,
        )
    )

    if only_raw_tuning:
        return rows

    if cfg_intermediate is not None:
        inter_res = _train_or_reuse_cnn_config(
            train_df,
            val_df,
            y_val,
            cfg_intermediate,
            raw_dir=raw_dir,
            device=run_device,
            num_workers=num_workers,
            use_amp=use_amp,
            seed=seed,
            resume=effective_resume,
            partition_fingerprint=partition_fp,
        )
        rows.append(
            compute_comparison_row(
                experiment_id=cfg_intermediate.run_id,
                track=spec.track,
                label_vi="Bước 1: +Augmentation soi da & Khởi động 2 giai đoạn (Unweighted CE)",
                has_eda_preprocessing=True,
                has_imbalance_handling=False,
                has_tuning=False,
                model_family=spec.display_name,
                hardware=hw_name,
                seed=seed,
                best_epoch=inter_res["best_epoch"],
                train_time_sec=inter_res["train_time_sec"],
                params=inter_res["params"],
                y_val=y_val,
                val_probs=inter_res["val_probs"],
                tau_star=tau_star,
                notes=cfg_intermediate.notes,
                model_group=spec.model_group,
                stage_role="auxiliary_effb0_step1",
                source_origin=inter_res["source_origin"],
            )
        )

    eda_res = _train_or_reuse_cnn_config(
        train_df,
        val_df,
        y_val,
        cfg_eda,
        raw_dir=raw_dir,
        device=run_device,
        num_workers=num_workers,
        use_amp=use_amp,
        seed=seed,
        resume=effective_resume,
        partition_fingerprint=partition_fp,
    )
    eda_label = (
        "Bước 2: +Xử lý lệch lớp WeightedRandomSampler từ EDA (chưa Tuning)"
        if spec.backbone_name == "efficientnet_b0"
        else f"{spec.display_name} + EDA (Aug soi da, 2 giai đoạn, WeightedSampler)"
    )
    eda_row = compute_comparison_row(
        experiment_id=cfg_eda.run_id,
        track=spec.track,
        label_vi=eda_label,
        has_eda_preprocessing=True,
        has_imbalance_handling=True,
        has_tuning=False,
        model_family=spec.display_name,
        hardware=hw_name,
        seed=seed,
        best_epoch=eda_res["best_epoch"],
        train_time_sec=eda_res["train_time_sec"],
        params=eda_res["params"],
        y_val=y_val,
        val_probs=eda_res["val_probs"],
        tau_star=tau_star,
        notes=cfg_eda.notes,
        model_group=spec.model_group,
        stage_role="eda",
        source_origin=eda_res["source_origin"],
    )
    rows.append(eda_row)

    # Execute real hyperparameter tuning search across pre-specified lr_backbone candidates on EDA branch.
    trial_results: list[dict[str, Any]] = []
    trial_log: list[dict[str, Any]] = []
    total_search_sec = 0.0
    for trial_cfg in tune_trials:
        if trial_cfg.run_id == cfg_eda.run_id:
            res = eda_res
            cal_metrics = compute_calibration_metrics(y_val, res["val_probs"])
        else:
            res = _train_or_reuse_cnn_config(
                train_df,
                val_df,
                y_val,
                trial_cfg,
                raw_dir=raw_dir,
                device=run_device,
                num_workers=num_workers,
                use_amp=use_amp,
                seed=seed,
                resume=effective_resume,
                partition_fingerprint=partition_fp,
            )
            cal_metrics = compute_calibration_metrics(y_val, res["val_probs"])

        trial_time = float(res["train_time_sec"]) if np.isfinite(res["train_time_sec"]) else 0.0
        total_search_sec += trial_time
        trial_entry = {
            "run_id": trial_cfg.run_id,
            "lr_backbone": trial_cfg.lr_backbone,
            "best_epoch": int(res["best_epoch"]),
            "val_balanced_accuracy": round(cal_metrics.balanced_accuracy, 4),
            "val_macro_f1": round(cal_metrics.macro_f1, 4),
            "train_time_sec": round(trial_time, 2),
            "checkpoint": res["params"]["checkpoint"],
            "source_origin": res["source_origin"],
        }
        trial_log.append(trial_entry)
        trial_results.append({**res, "trial_entry": trial_entry})

    best_trial, default_won = select_best_tuning_trial(
        trial_results,
        default_run_id=cfg_eda.run_id,
    )
    winner_entry = best_trial["trial_entry"]
    tuned_params = {
        **best_trial["params"],
        "branch": "eda_balanced",
        "default_won": default_won,
        "selected_lr_backbone": float(winner_entry["lr_backbone"]),
        "selected_run_id": str(winner_entry["run_id"]),
        "selection_criterion": "val_balanced_accuracy",
        "selection_note": "Selected on val (n=2448) over pre-specified lr_backbone grid; test remains locked.",
        "trial_log": trial_log,
    }
    lr_grid_str = ", ".join(f"{float(t['lr_backbone']):g}" for t in trial_log)
    tuned_notes = (
        f"Controlled EDA + Tuning ({spec.display_name}, image-only, 2+6 ep, eff_bs={spec.effective_batch_size}): "
        f"val-selected over lr_backbone in {{{lr_grid_str}}}; winner={winner_entry['run_id']} "
        f"(lr_bb={float(winner_entry['lr_backbone']):g}, default_won={default_won})."
    )
    any_fresh = any(t["source_origin"] != "reused_checkpoint" for t in trial_log)
    tuned_source = (
        ("fresh_gpu_run" if run_device.type == "cuda" else "fresh_cpu_run") if any_fresh else "reused_checkpoint"
    )
    rows.append(
        compute_comparison_row(
            experiment_id=spec.tuned_run_id,
            track=spec.track,
            label_vi=f"{spec.display_name} + EDA + Tinh chỉnh siêu tham số (chọn trên val)",
            has_eda_preprocessing=True,
            has_imbalance_handling=True,
            has_tuning=True,
            model_family=spec.display_name,
            hardware=hw_name,
            seed=seed,
            best_epoch=best_trial["best_epoch"],
            train_time_sec=total_search_sec,
            params=tuned_params,
            y_val=y_val,
            val_probs=best_trial["val_probs"],
            tau_star=tau_star,
            notes=tuned_notes,
            model_group=spec.model_group,
            stage_role="eda_tuned",
            source_origin=tuned_source,
        )
    )
    return rows


def run_controlled_dl_experiments(
    labels_df: pd.DataFrame,
    *,
    tau_star: float | None = None,
    raw_dir: Path = RAW_DATA_DIR,
    checkpoint_dir: Path = MODELS_DIR,
    runs_csv_path: Path = DEFAULT_EDA_GPU_RUNS_CSV_PATH,
    device: torch.device | None = None,
    num_workers: int = 2,
    seed: int = DEFAULT_SEED,
    pretrained: bool = True,
    use_amp: bool = True,
    hardware_label: str | None = None,
    expected_splits: Mapping[str, int] | None = None,
    verify_leakage: bool = True,
) -> tuple[list[dict[str, Any]], tuple[TrainSummary, TrainSummary, TrainSummary]]:
    """Train and evaluate the 3 legacy controlled EfficientNet-B0 ladder runs strictly on train/val."""
    seed_everything(seed)
    train_df, val_df, _, y_val = _prepare_train_val(
        labels_df,
        eval_split="val",
        expected_splits=expected_splits,
        verify_leakage=verify_leakage,
    )
    partition_fp = compute_train_val_fingerprint(labels_df)
    custom_splits = is_custom_splits_mode(expected_splits, labels_df)
    effective_checkpoint_dir = resolve_partition_artifact_dir(
        checkpoint_dir,
        partition_fingerprint=partition_fp,
        is_custom_split=custom_splits,
    )
    effective_runs_csv_path = resolve_partition_artifact_file(
        runs_csv_path,
        partition_fingerprint=partition_fp,
        is_custom_split=custom_splits,
    )
    run_device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw_name = hardware_label or (
        torch.cuda.get_device_name(0) if run_device.type == "cuda" and torch.cuda.is_available() else "CPU"
    )

    configs = build_controlled_dl_train_configs(
        checkpoint_dir=effective_checkpoint_dir,
        runs_csv_path=effective_runs_csv_path,
        num_workers=num_workers,
        seed=seed,
        pretrained=pretrained,
        use_amp=use_amp,
    )
    validate_controlled_dl_invariants(configs)

    meta_specs: tuple[tuple[str, bool, bool, str], ...] = (
        ("Bước 0: EfficientNet-B0 thô (Không EDA, 1 giai đoạn, Unweighted CE)", False, False, "no_eda"),
        ("Bước 1: +Augmentation soi da & Khởi động 2 giai đoạn (Unweighted CE)", True, False, "auxiliary_effb0_step1"),
        ("Bước 2: +Xử lý lệch lớp WeightedRandomSampler từ EDA (chưa Tuning)", True, True, "eda"),
    )

    rows: list[dict[str, Any]] = []
    summaries: list[TrainSummary] = []

    for cfg, (label_vi, has_eda, has_imb, role) in zip(configs, meta_specs, strict=True):
        _invalidate_completed_run_record(cfg.run_id, cfg.runs_csv_path)
        summary = train_two_stage_visual_model(
            train_df,
            val_df,
            cfg,
            raw_dir=raw_dir,
            device=run_device,
            log_to_csv=True,
        )
        _record_completed_run_provenance(
            cfg,
            summary,
            partition_fingerprint=partition_fp,
        )
        summaries.append(summary)

        val_probs = _evaluate_cnn_checkpoint_val(
            cfg,
            val_df,
            y_val,
            raw_dir=raw_dir,
            device=run_device,
            num_workers=num_workers,
            use_amp=use_amp,
            seed=seed,
        )
        assert summary.checkpoint_path is not None
        params_payload: dict[str, Any] = {
            "aug_level": cfg.aug_level,
            "backbone_name": "efficientnet_b0",
            "batch_size": cfg.batch_size,
            "checkpoint": format_display_path(summary.checkpoint_path),
            "drop_path_rate": cfg.drop_path_rate,
            "effective_batch_size": cfg.batch_size * cfg.grad_accum_steps,
            "grad_accum_steps": cfg.grad_accum_steps,
            "head_dropout": cfg.head_dropout,
            "imbalance_strategy": cfg.imbalance_strategy,
            "lr_backbone": cfg.lr_backbone,
            "lr_head": cfg.lr_head,
            "pretrained": cfg.pretrained,
            "sampler_power": cfg.sampler_power if cfg.imbalance_strategy == "weighted_sampler" else None,
            "stage1_epochs": cfg.stage1_epochs,
            "stage2_epochs": cfg.stage2_epochs,
            "total_epochs": cfg.stage1_epochs + cfg.stage2_epochs,
            "tta_views": 1,
            "use_metadata": False,
            "weight_decay": cfg.weight_decay,
        }
        rows.append(
            compute_comparison_row(
                experiment_id=cfg.run_id,
                track=TRACK_DL_EFFB0,
                label_vi=label_vi,
                has_eda_preprocessing=has_eda,
                has_imbalance_handling=has_imb,
                has_tuning=False,
                model_family="EfficientNet-B0",
                hardware=hw_name,
                seed=seed,
                best_epoch=summary.best_epoch,
                train_time_sec=summary.train_time_min * 60.0,
                params=params_payload,
                y_val=y_val,
                val_probs=val_probs,
                tau_star=tau_star,
                notes=cfg.notes,
                model_group="efficientnet_b0",
                stage_role=role,
                source_origin="fresh_gpu_run" if run_device.type == "cuda" else "fresh_cpu_run",
            )
        )

    return rows, (summaries[0], summaries[1], summaries[2])


def evaluate_locked_ensemble_val_row(
    labels_df: pd.DataFrame,
    *,
    val_logits_path: Path = DEFAULT_VAL_LOGITS_PATH,
    calibration_temp_path: Path = DEFAULT_CALIBRATION_TEMP_PATH,
    referral_config_path: Path = DEFAULT_REFERRAL_CONFIG_PATH,
    seed: int = DEFAULT_SEED,
    expected_splits: Mapping[str, int] | None = None,
    verify_leakage: bool = True,
) -> dict[str, Any]:
    """Evaluate the locked H4 3-generation ensemble + TTA 4x + T* directly from models/val_logits.npz."""
    _, val_df, _, y_val = _prepare_train_val(
        labels_df,
        eval_split="val",
        expected_splits=expected_splits,
        verify_leakage=verify_leakage,
    )
    expected_ids = val_df["image"].astype(str).str.strip().to_numpy(dtype=str)
    h4_payload = load_h4_logits_npz(
        val_logits_path,
        expected_image_ids=expected_ids,
        expected_labels=y_val,
    )
    cal_meta = json.loads(Path(calibration_temp_path).read_text(encoding="utf-8"))
    temp_star = float(cal_meta["temperature"])
    tau_star = load_locked_referral_tau(referral_config_path)

    cal_probs = apply_temperature_scaling(h4_payload["logits"], temp_star)
    params_payload = {
        "checkpoints": cal_meta.get("checkpoints", []),
        "model_id": cal_meta.get("model_id", "ensemble_4models_tta4x"),
        "tau_star": round(tau_star, 6),
        "temperature": round(temp_star, 6),
        "tta_views": int(cal_meta.get("tta_views", 4)),
        "use_metadata": True,
        "weights": cal_meta.get("weights", []),
    }
    return compute_comparison_row(
        experiment_id="dl_eda_full_pipeline_tuned_ensemble",
        track=TRACK_ENSEMBLE_REF,
        label_vi="Tham chiếu tổ hợp: 3 thế hệ kiến trúc + đa phương thức + TTA 4x + hiệu chỉnh T*",
        has_eda_preprocessing=True,
        has_imbalance_handling=True,
        has_tuning=True,
        model_family="Tổ hợp 3 thế hệ (TTA 4x + T*)",
        hardware="RTX 2050 (locked H4 val_logits)",
        seed=seed,
        best_epoch=None,
        train_time_sec=None,
        params=params_payload,
        y_val=y_val,
        val_probs=cal_probs,
        tau_star=tau_star,
        notes="Loaded directly from locked models/val_logits.npz with T*=0.974349 and tau*=0.323234.",
        model_group="ensemble_reference",
        stage_role="auxiliary_ensemble",
        source_origin="locked_h4_val_logits",
    )


def validate_eda_comparison_table(df: pd.DataFrame) -> None:
    """Validate schema, preserved 13/23 milestones, 26-row uniqueness, and isolated 2x2 CNN invariants."""
    if tuple(df.columns) != EDA_COMPARISON_COLUMNS:
        raise ValueError(
            f"Schema mismatch: expected {len(EDA_COMPARISON_COLUMNS)} canonical columns, got {list(df.columns)}."
        )
    exp_ids = df["experiment_id"].astype(str).tolist()
    if len(exp_ids) != len(set(exp_ids)):
        dups = sorted({eid for eid in exp_ids if exp_ids.count(eid) > 1})
        raise ValueError(f"Duplicate experiment_id entries found: {dups}")

    id_set = set(exp_ids)
    missing_legacy = [eid for eid in LEGACY_13_EDA_COMPARISON_IDS if eid not in id_set]
    if missing_legacy:
        raise ValueError(f"Missing preserved legacy 13 milestones: {missing_legacy}")

    missing_23 = [eid for eid in LEGACY_23_EDA_COMPARISON_IDS if eid not in id_set]
    if missing_23:
        raise ValueError(f"Missing preserved 23 milestones: {missing_23}")

    missing_expected = [eid for eid in EXPECTED_EDA_COMPARISON_IDS if eid not in id_set]
    if missing_expected:
        raise ValueError(f"Missing required 26-row comparison milestones: {missing_expected}")

    by_id = df.set_index("experiment_id")

    dummy_row = by_id.loc["dummy_most_frequent"]
    if bool(dummy_row["has_tuning"]):
        raise ValueError("dummy_most_frequent must not have fake tuning (has_tuning=True).")

    for group in MAIN_CHART_GROUPS:
        triplet_ids = (group.no_eda_id, group.eda_id, group.eda_tuned_id)
        parsed_params: list[dict[str, Any]] = []
        seeds: set[int] = set()
        for eid in triplet_ids:
            row = by_id.loc[eid]
            bal_acc = float(row["val_balanced_accuracy"])
            macro_f1 = float(row["val_macro_f1"])
            if not np.isfinite(bal_acc) or not (0.0 < bal_acc <= 1.0):
                raise ValueError(f"{eid}: invalid val_balanced_accuracy={bal_acc}")
            if not np.isfinite(macro_f1) or not (0.0 < macro_f1 <= 1.0):
                raise ValueError(f"{eid}: invalid val_macro_f1={macro_f1}")
            seeds.add(int(row["seed"]))
            try:
                params = json.loads(str(row["params_json"]))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{eid}: invalid params_json: {exc}") from exc
            if not isinstance(params, dict):
                raise ValueError(f"{eid}: params_json must decode to a JSON object.")
            parsed_params.append(params)

        if len(seeds) != 1:
            raise ValueError(f"{group.group_key}: inconsistent seeds across columns: {sorted(seeds)}")

        if group.is_multimodal_fe4:
            for eid, params in zip(triplet_ids, parsed_params, strict=True):
                if not bool(params.get("include_metadata", False)):
                    raise ValueError(f"{eid}: FE-4 multimodal group requires include_metadata=True.")
                bb = params.get("backbone_name")
                if bb is not None and canonicalize_backbone_name(str(bb)) != group.expected_backbone:
                    raise ValueError(f"{eid}: wrong backbone {bb!r}, expected {group.expected_backbone!r}.")

    # Strict 2x2 validation for each of the 3 CNN architectures (4 columns per backbone).
    for cnn_group in CNN_2X2_CHART_GROUPS:
        quad_ids = (
            cnn_group.raw_default_id,
            cnn_group.raw_tuned_id,
            cnn_group.eda_default_id,
            cnn_group.eda_tuned_id,
        )
        quad_params: list[dict[str, Any]] = []
        seeds_cnn: set[int] = set()
        epochs_set: set[int] = set()
        eff_bs_set: set[int] = set()
        pretrained_set: set[bool] = set()

        for eid in quad_ids:
            row = by_id.loc[eid]
            bal_acc = float(row["val_balanced_accuracy"])
            macro_f1 = float(row["val_macro_f1"])
            if not np.isfinite(bal_acc) or not (0.0 < bal_acc <= 1.0):
                raise ValueError(f"{eid}: invalid val_balanced_accuracy={bal_acc}")
            if not np.isfinite(macro_f1) or not (0.0 < macro_f1 <= 1.0):
                raise ValueError(f"{eid}: invalid val_macro_f1={macro_f1}")
            seeds_cnn.add(int(row["seed"]))
            try:
                params = json.loads(str(row["params_json"]))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{eid}: invalid params_json: {exc}") from exc
            if not isinstance(params, dict):
                raise ValueError(f"{eid}: params_json must decode to a JSON object.")

            raw_bb = params.get("backbone_name")
            if raw_bb is None or canonicalize_backbone_name(str(raw_bb)) != cnn_group.backbone_name:
                raise ValueError(f"{eid}: wrong CNN backbone {raw_bb!r}, expected {cnn_group.backbone_name!r}.")
            if bool(params.get("use_metadata", False)):
                raise ValueError(f"{eid}: single-CNN column must not use metadata.")
            if int(params.get("tta_views", 1)) != 1:
                raise ValueError(f"{eid}: single-CNN column must not apply TTA.")
            if "checkpoints" in params or "weights" in params:
                raise ValueError(f"{eid}: ensemble payload must not appear in a single-CNN column.")
            total_ep = int(params.get("stage1_epochs", 0)) + int(params.get("stage2_epochs", 0))
            if total_ep < 1:
                raise ValueError(f"{eid}: missing or non-positive epoch budget.")
            eff_bs = int(params.get("effective_batch_size", 0)) or (
                int(params.get("batch_size", 0)) * int(params.get("grad_accum_steps", 1))
            )
            if eff_bs < 1:
                raise ValueError(f"{eid}: missing or non-positive effective batch size.")

            epochs_set.add(total_ep)
            eff_bs_set.add(eff_bs)
            pretrained_set.add(bool(params.get("pretrained", True)))
            quad_params.append(params)

        if len(seeds_cnn) != 1:
            raise ValueError(f"{cnn_group.backbone_name}: inconsistent seeds across 2x2 columns: {sorted(seeds_cnn)}")
        if len(epochs_set) != 1:
            raise ValueError(
                f"{cnn_group.backbone_name}: mismatched epoch budgets across 2x2 columns: {sorted(epochs_set)}"
            )
        if len(eff_bs_set) != 1:
            raise ValueError(
                f"{cnn_group.backbone_name}: mismatched effective batch sizes across 2x2 columns: {sorted(eff_bs_set)}"
            )
        if len(pretrained_set) != 1:
            raise ValueError(f"{cnn_group.backbone_name}: mismatched pretrained flags across 2x2 columns.")

        # Enforce branch-specific Raw vs EDA protocol invariants.
        for raw_idx in (0, 1):
            raw_eid = quad_ids[raw_idx]
            raw_row = by_id.loc[raw_eid]
            rp = quad_params[raw_idx]
            if bool(raw_row["has_eda_preprocessing"]) or bool(raw_row["has_imbalance_handling"]):
                raise ValueError(f"{raw_eid}: No-EDA row must have has_eda_preprocessing=False and no imbalance.")
            if (
                str(rp.get("aug_level", "")) != "none"
                or int(rp.get("stage1_epochs", -1)) != 0
                or str(rp.get("imbalance_strategy", "")) != "unweighted_ce"
            ):
                raise ValueError(f"{raw_eid}: No-EDA row must keep aug_level='none', stage1_epochs=0, unweighted_ce.")

        for eda_idx in (2, 3):
            eda_eid = quad_ids[eda_idx]
            eda_row = by_id.loc[eda_eid]
            ep = quad_params[eda_idx]
            if not bool(eda_row["has_eda_preprocessing"]) or not bool(eda_row["has_imbalance_handling"]):
                raise ValueError(f"{eda_eid}: EDA row must have has_eda_preprocessing=True and imbalance handling.")
            if (
                str(ep.get("aug_level", "")) != "medium"
                or int(ep.get("stage1_epochs", -1)) != 2
                or str(ep.get("imbalance_strategy", "")) != "weighted_sampler"
            ):
                raise ValueError(f"{eda_eid}: EDA row must keep aug_level='medium', stage1_epochs=2, weighted_sampler.")

        # Validate both tuning rows (raw_tuned and eda_tuned) have real, non-overlapping trial logs & honest selection.
        trial_run_sets: list[set[str]] = []
        trial_ckpt_sets: list[set[str]] = []
        for tuned_idx, default_eid in ((1, cnn_group.raw_default_id), (3, cnn_group.eda_default_id)):
            tuned_eid = quad_ids[tuned_idx]
            tuned_row = by_id.loc[tuned_eid]
            if not bool(tuned_row["has_tuning"]):
                raise ValueError(f"{tuned_eid}: tuned column must set has_tuning=True.")
            tp = quad_params[tuned_idx]
            if tp.get("selection_criterion") != "val_balanced_accuracy":
                raise ValueError(f"{tuned_eid}: selection_criterion must be 'val_balanced_accuracy'.")
            trial_log = tp.get("trial_log")
            if not isinstance(trial_log, list) or len(trial_log) < 2:
                raise ValueError(f"{tuned_eid}: CNN tuning column requires a real trial_log with >= 2 trials.")
            trial_lrs = {round(float(t["lr_backbone"]), 10) for t in trial_log if "lr_backbone" in t}
            if len(trial_lrs) < 2:
                raise ValueError(f"{tuned_eid}: CNN tuning trial_log must compare >= 2 distinct LRs.")

            run_ids_in_log = [str(t["run_id"]) for t in trial_log]
            if len(run_ids_in_log) != len(set(run_ids_in_log)):
                raise ValueError(f"{tuned_eid}: duplicate run_id inside trial_log: {run_ids_in_log}")
            if default_eid not in run_ids_in_log:
                raise ValueError(f"{tuned_eid}: trial_log must include default run {default_eid!r}.")

            expected_best = max(trial_log, key=lambda t: float(t["val_balanced_accuracy"]))
            if "selected_run_id" in tp and str(tp["selected_run_id"]) != str(expected_best["run_id"]):
                raise ValueError(
                    f"{tuned_eid}: selected_run_id={tp['selected_run_id']!r} does not match "
                    f"highest val_balanced_accuracy trial {expected_best['run_id']!r}."
                )
            if not np.isclose(
                float(tuned_row["val_balanced_accuracy"]),
                float(expected_best["val_balanced_accuracy"]),
                atol=1e-4,
            ):
                raise ValueError(f"{tuned_eid}: row val_balanced_accuracy does not match winning trial.")
            if "val_macro_f1" in expected_best and not np.isclose(
                float(tuned_row["val_macro_f1"]),
                float(expected_best["val_macro_f1"]),
                atol=1e-4,
            ):
                raise ValueError(
                    f"{tuned_eid}: row val_macro_f1 must come from the same checkpoint that won val_balanced_accuracy."
                )

            trial_run_sets.append(set(run_ids_in_log))
            trial_ckpt_sets.append({str(t["checkpoint"]) for t in trial_log if t.get("checkpoint")})

        if not trial_run_sets[0].isdisjoint(trial_run_sets[1]):
            raise ValueError(
                f"{cnn_group.backbone_name}: raw_tuned and eda_tuned trial_logs share run_ids: "
                f"{sorted(trial_run_sets[0] & trial_run_sets[1])}"
            )
        if not trial_ckpt_sets[0].isdisjoint(trial_ckpt_sets[1]):
            raise ValueError(
                f"{cnn_group.backbone_name}: raw_tuned and eda_tuned trial_logs share checkpoints: "
                f"{sorted(trial_ckpt_sets[0] & trial_ckpt_sets[1])}"
            )


def save_comparison_csv_atomically(
    df: pd.DataFrame,
    output_path: Path = DEFAULT_EDA_COMPARISON_CSV_PATH,
) -> Path:
    """Atomically write the extended EDA vs No-EDA comparison CSV."""
    target = Path(output_path)
    ensure_dir(target.parent)
    ordered = df[list(EDA_COMPARISON_COLUMNS)]
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp.csv",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            ordered.to_csv(handle, index=False)
        os.replace(tmp_path, target)
        # Drop any stale provenance sidecar until verified input digests are explicitly attested.
        get_comparison_csv_provenance_path(target).unlink(missing_ok=True)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def _compute_shared_cnn_2x2_ylim(df: pd.DataFrame) -> float:
    """Compute a shared upper percentage axis limit (>= 75%) across Balanced Accuracy and Macro-F1."""
    by_id = df.set_index("experiment_id")
    values_pct: list[float] = []
    for group in CNN_2X2_CHART_GROUPS:
        for attr_name, _, _, _ in CNN_2X2_BAR_SPECS:
            eid = getattr(group, attr_name)
            values_pct.append(float(by_id.loc[eid, "val_balanced_accuracy"]) * 100.0)
            values_pct.append(float(by_id.loc[eid, "val_macro_f1"]) * 100.0)
    peak = max(values_pct)
    return float(max(75.0, math.ceil((peak + 11.0) / 5.0) * 5.0))


def _plot_cnn_2x2_metric_chart(
    df: pd.DataFrame,
    output_path: Path,
    *,
    metric_col: Literal["val_balanced_accuracy", "val_macro_f1"],
    y_label_vi: str,
    title_vi: str,
    dpi: int = 300,
    y_max_pct: float | None = None,
) -> Path:
    """Render a standalone 300 DPI 3-CNN x 4-bar grouped percentage chart with zero clutter."""
    validate_eda_comparison_table(df)
    apply_publication_style(figure_dpi=150, savefig_dpi=max(int(dpi), 300))
    by_id = df.set_index("experiment_id")

    target = Path(output_path)
    ensure_dir(target.parent)
    export_dpi = max(int(dpi), 300)
    upper_pct = _compute_shared_cnn_2x2_ylim(df) if y_max_pct is None else float(y_max_pct)

    fig, ax = plt.subplots(figsize=(11.8, 5.9), dpi=export_dpi, layout="constrained")
    try:
        n_groups = len(CNN_2X2_CHART_GROUPS)
        x = np.arange(n_groups, dtype=np.float64) * 1.18
        bar_w = 0.215
        offsets = (-1.5 * bar_w - 0.015, -0.5 * bar_w - 0.005, 0.5 * bar_w + 0.005, 1.5 * bar_w + 0.015)

        for (attr_name, legend_label, color, hatch), offset in zip(CNN_2X2_BAR_SPECS, offsets, strict=True):
            vals_pct = [float(by_id.loc[getattr(g, attr_name), metric_col]) * 100.0 for g in CNN_2X2_CHART_GROUPS]
            bars = ax.bar(
                x + offset,
                vals_pct,
                width=bar_w,
                color=color,
                edgecolor="#0F172A",
                linewidth=0.75,
                hatch=hatch,
                label=legend_label,
                zorder=3,
            )
            txt_color = (
                "#1E293B"
                if color == "#64748B"
                else (
                    "#9A5B00"
                    if color == OKABE_ITO_PALETTE["orange"]
                    else ("#005587" if color == OKABE_ITO_PALETTE["blue"] else "#006D5B")
                )
            )
            for bar, pct_val in zip(bars, vals_pct, strict=True):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    pct_val + 1.05,
                    f"{pct_val:.2f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.6,
                    fontweight="bold",
                    color=txt_color,
                )

        ax.set_xticks(x)
        ax.set_xticklabels([g.display_label for g in CNN_2X2_CHART_GROUPS], fontsize=10.5, fontweight="bold")
        ax.set_xlim(x[0] - 0.62, x[-1] + 0.62)
        ax.set_ylim(0.0, upper_pct)
        ax.set_ylabel(y_label_vi, fontsize=10.2)
        ax.set_title(title_vi, fontsize=11.6, fontweight="bold", pad=44)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.015),
            ncol=2,
            frameon=False,
            fontsize=9.2,
            columnspacing=1.8,
            handlelength=2.1,
        )
        ax.grid(axis="y", alpha=0.28, linestyle="--", zorder=1)
        ax.set_axisbelow(True)
        fig.savefig(target, dpi=export_dpi, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)

    return target


def plot_eda_vs_no_eda_comparison(
    df: pd.DataFrame,
    output_path: Path = DEFAULT_EDA_COMPARISON_FIG_PATH,
    *,
    dpi: int = 300,
    y_max_pct: float | None = None,
) -> Path:
    """Plot standalone 300 DPI 3-CNN x 4-bar Balanced Accuracy (%) chart on val."""
    return _plot_cnn_2x2_metric_chart(
        df,
        output_path,
        metric_col="val_balanced_accuracy",
        y_label_vi="Balanced Accuracy trên tập validation (%)",
        title_vi="So sánh Balanced Accuracy (%) trên tập validation theo Không EDA / Có EDA và Tinh chỉnh",
        dpi=dpi,
        y_max_pct=y_max_pct,
    )


def plot_eda_vs_no_eda_macro_f1(
    df: pd.DataFrame,
    output_path: Path = DEFAULT_EDA_MACRO_F1_FIG_PATH,
    *,
    dpi: int = 300,
    y_max_pct: float | None = None,
) -> Path:
    """Plot standalone 300 DPI 3-CNN x 4-bar Macro-F1 (%) chart on val sharing the exact same y-axis scale."""
    return _plot_cnn_2x2_metric_chart(
        df,
        output_path,
        metric_col="val_macro_f1",
        y_label_vi="Macro-F1 trên tập validation (%)",
        title_vi="So sánh Macro-F1 (%) trên tập validation theo Không EDA / Có EDA và Tinh chỉnh",
        dpi=dpi,
        y_max_pct=y_max_pct,
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class CpuInputDigestSnapshot:
    """Immutable SHA-256 digests of labels and frozen train/val embeddings for a comparison run."""

    backbone_name: str
    labels_csv_sha256: str
    train_embeddings_sha256: str
    val_embeddings_sha256: str


def capture_cpu_input_digests(
    *,
    labels_csv: Path,
    embeddings_dir: Path,
    backbone_name: str = DEFAULT_BACKBONE,
) -> CpuInputDigestSnapshot:
    """Hash labels CSV and frozen train/val embedding archives once using the shared digest format."""
    canonical_bb = canonicalize_backbone_name(backbone_name)
    labels_target = Path(labels_csv)
    emb_root = Path(embeddings_dir)
    train_emb = emb_root / f"{canonical_bb}_train.npz"
    val_emb = emb_root / f"{canonical_bb}_val.npz"
    for required_path in (labels_target, train_emb, val_emb):
        if not required_path.is_file():
            raise FileNotFoundError(f"Missing required CPU comparison input file: {required_path}")
    return CpuInputDigestSnapshot(
        backbone_name=canonical_bb,
        labels_csv_sha256=_file_sha256(labels_target),
        train_embeddings_sha256=_file_sha256(train_emb),
        val_embeddings_sha256=_file_sha256(val_emb),
    )


def _assert_cpu_input_digests_unchanged(
    *,
    expected: CpuInputDigestSnapshot,
    labels_csv: Path,
    embeddings_dir: Path,
) -> None:
    """Re-verify labels and embedding digests before publishing so mid-run mutations never get stamped."""
    try:
        current = capture_cpu_input_digests(
            labels_csv=labels_csv,
            embeddings_dir=embeddings_dir,
            backbone_name=expected.backbone_name,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"Input file disappeared during EDA comparison run before publishing artifacts: {exc}"
        ) from exc

    changed_fields: list[str] = []
    if current.labels_csv_sha256 != expected.labels_csv_sha256:
        changed_fields.append("labels_csv")
    if current.train_embeddings_sha256 != expected.train_embeddings_sha256:
        changed_fields.append("train_embeddings")
    if current.val_embeddings_sha256 != expected.val_embeddings_sha256:
        changed_fields.append("val_embeddings")
    if changed_fields:
        raise RuntimeError(
            "Input artifacts changed during EDA comparison run before publishing "
            f"({', '.join(changed_fields)}); aborting without overwriting existing CSV, metadata, or figures."
        )


def get_comparison_csv_provenance_path(csv_path: Path) -> Path:
    """Return atomic provenance metadata path paired with eda_vs_no_eda_comparison.csv."""
    target = Path(csv_path)
    return target.with_name(f"{target.stem}.provenance.json")


def write_comparison_csv_provenance_atomically(
    *,
    csv_path: Path,
    labels_csv: Path,
    embeddings_dir: Path,
    labels_df: pd.DataFrame,
    seed: int,
    backbone_name: str = DEFAULT_BACKBONE,
    input_digests: CpuInputDigestSnapshot | None = None,
    partition_fingerprint: str | None = None,
) -> Path:
    """Atomically bind a freshly verified comparison CSV to the input snapshot and partition that produced it."""
    canonical_bb = canonicalize_backbone_name(backbone_name)
    csv_target = Path(csv_path)
    if not csv_target.is_file():
        raise FileNotFoundError(f"Cannot write CSV provenance: missing required file {csv_target}")
    if input_digests is not None:
        if input_digests.backbone_name != canonical_bb:
            raise ValueError(
                f"Input digest snapshot backbone {input_digests.backbone_name!r} != expected {canonical_bb!r}."
            )
        digests = input_digests
    else:
        digests = capture_cpu_input_digests(
            labels_csv=labels_csv,
            embeddings_dir=embeddings_dir,
            backbone_name=canonical_bb,
        )
    part_fp = partition_fingerprint if partition_fingerprint is not None else compute_train_val_fingerprint(labels_df)
    payload = {
        "schema_version": 1,
        "backbone_name": canonical_bb,
        "seed": int(seed),
        "csv_sha256": _file_sha256(csv_target),
        "labels_csv_sha256": digests.labels_csv_sha256,
        "train_embeddings_sha256": digests.train_embeddings_sha256,
        "val_embeddings_sha256": digests.val_embeddings_sha256,
        "partition_fingerprint": part_fp,
    }
    return _write_json_atomically(payload, get_comparison_csv_provenance_path(csv_target))


def can_reuse_cpu_comparison_csv(
    *,
    existing_csv: Path,
    labels_csv: Path,
    embeddings_dir: Path,
    labels_df: pd.DataFrame,
    expected_splits: Mapping[str, int] | None,
    resume: bool,
    recompute_cpu: bool,
    seed: int = DEFAULT_SEED,
    backbone_name: str = DEFAULT_BACKBONE,
    input_digests: CpuInputDigestSnapshot | None = None,
    partition_fingerprint: str | None = None,
) -> tuple[bool, str]:
    """Allow reusing CPU rows only when canonical reference files, CSV digest, and input provenance all match."""
    if recompute_cpu:
        return False, "recompute_cpu_requested"
    if not resume:
        return False, "resume_disabled"
    csv_target = Path(existing_csv)
    if not csv_target.is_file() or csv_target.stat().st_size == 0:
        return False, "existing_csv_missing"
    if expected_splits is None or dict(expected_splits) != dict(EXPECTED_SPLIT_COUNTS):
        return False, "custom_splits_disables_reuse"

    actual_counts = {split_name: int((labels_df["split"] == split_name).sum()) for split_name in EXPECTED_SPLIT_COUNTS}
    if actual_counts != dict(EXPECTED_SPLIT_COUNTS):
        return False, "split_counts_mismatch"

    actual_classes = {cls_name: int((labels_df["label"] == cls_name).sum()) for cls_name in EXPECTED_CLASS_COUNTS}
    if actual_classes != dict(EXPECTED_CLASS_COUNTS):
        return False, "class_counts_mismatch"

    canonical_bb = canonicalize_backbone_name(backbone_name)
    labels_path = Path(labels_csv)
    emb_path = Path(embeddings_dir)
    train_emb_path = emb_path / f"{canonical_bb}_train.npz"
    val_emb_path = emb_path / f"{canonical_bb}_val.npz"

    if not labels_path.is_file():
        return False, "custom_labels_csv_disables_reuse"
    if not train_emb_path.is_file() or not val_emb_path.is_file():
        return False, "custom_embeddings_dir_disables_reuse"

    # Fail closed if any canonical reference file is missing or diverges from the active inputs.
    canonical_labels = Path(LABELS_CSV_PATH)
    canonical_train_emb = Path(EMBEDDINGS_DIR) / f"{canonical_bb}_train.npz"
    canonical_val_emb = Path(EMBEDDINGS_DIR) / f"{canonical_bb}_val.npz"
    if not canonical_labels.is_file():
        return False, "canonical_labels_csv_missing"
    if not canonical_train_emb.is_file():
        return False, "canonical_train_embeddings_missing"
    if not canonical_val_emb.is_file():
        return False, "canonical_val_embeddings_missing"

    if input_digests is not None and input_digests.backbone_name == canonical_bb:
        digests = input_digests
    else:
        digests = capture_cpu_input_digests(
            labels_csv=labels_path,
            embeddings_dir=emb_path,
            backbone_name=canonical_bb,
        )

    if labels_path.resolve() != canonical_labels.resolve() and digests.labels_csv_sha256 != _file_sha256(
        canonical_labels
    ):
        return False, "custom_labels_csv_disables_reuse"
    if train_emb_path.resolve() != canonical_train_emb.resolve() and digests.train_embeddings_sha256 != _file_sha256(
        canonical_train_emb
    ):
        return False, "custom_train_embeddings_disables_reuse"
    if val_emb_path.resolve() != canonical_val_emb.resolve() and digests.val_embeddings_sha256 != _file_sha256(
        canonical_val_emb
    ):
        return False, "custom_val_embeddings_disables_reuse"

    prov_path = get_comparison_csv_provenance_path(csv_target)
    if not prov_path.is_file() or prov_path.stat().st_size == 0:
        return False, "cpu_csv_provenance_missing"
    try:
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
    except Exception:
        return False, "cpu_csv_provenance_invalid"
    if not isinstance(prov, dict) or prov.get("schema_version") != 1:
        return False, "cpu_csv_provenance_invalid"

    if str(prov.get("backbone_name", "")) != canonical_bb:
        return False, "cpu_csv_backbone_mismatch"
    if prov.get("seed") != int(seed):
        return False, "cpu_csv_seed_mismatch"
    if str(prov.get("csv_sha256", "")) != _file_sha256(csv_target):
        return False, "cpu_csv_digest_mismatch"
    part_fp = partition_fingerprint if partition_fingerprint is not None else compute_train_val_fingerprint(labels_df)
    if str(prov.get("partition_fingerprint", "")) != part_fp:
        return False, "cpu_csv_partition_fingerprint_mismatch"
    if str(prov.get("labels_csv_sha256", "")) != digests.labels_csv_sha256:
        return False, "cpu_csv_labels_digest_mismatch"
    if str(prov.get("train_embeddings_sha256", "")) != digests.train_embeddings_sha256:
        return False, "cpu_csv_train_embeddings_digest_mismatch"
    if str(prov.get("val_embeddings_sha256", "")) != digests.val_embeddings_sha256:
        return False, "cpu_csv_val_embeddings_digest_mismatch"

    return True, "compatible"


def _load_reusable_cpu_rows(
    existing_csv: Path,
    *,
    seed: int,
    expected_backbone: str = DEFAULT_BACKBONE,
    expected_dummy_val_accuracy: float | None = None,
) -> dict[str, dict[str, Any]]:
    """Load verified existing CPU rows from eda_vs_no_eda_comparison.csv when dataset compatibility is confirmed."""
    if not existing_csv.is_file() or existing_csv.stat().st_size == 0:
        return {}
    df = pd.read_csv(existing_csv)
    if "experiment_id" not in df.columns or "seed" not in df.columns:
        return {}

    if expected_dummy_val_accuracy is not None:
        dummy_rows = df.loc[df["experiment_id"].astype(str) == "dummy_most_frequent"]
        if not dummy_rows.empty:
            csv_dummy_acc = float(dummy_rows["val_accuracy"].iloc[0])
            if not np.isclose(csv_dummy_acc, expected_dummy_val_accuracy, atol=1e-4):
                logger.warning(
                    "Skipping CPU CSV reuse: dummy val_accuracy %.4f != current %.4f.",
                    csv_dummy_acc,
                    expected_dummy_val_accuracy,
                )
                return {}

    canonical_bb = canonicalize_backbone_name(expected_backbone)
    reusable_meta: dict[str, tuple[str, str, str]] = {
        "tabular_raw_default": (TRACK_TABULAR, "lightgbm_metadata", "no_eda"),
        "tabular_raw_tuned": (TRACK_TABULAR, "lightgbm_metadata", "auxiliary_raw_tuned"),
        "tabular_eda_default": (TRACK_TABULAR, "lightgbm_metadata", "eda"),
        "tabular_eda_tuned": (TRACK_TABULAR, "lightgbm_metadata", "eda_tuned"),
        "frozen_raw_default": (TRACK_FROZEN, "mobilenetv3_frozen_lr", "no_eda"),
        "frozen_raw_tuned": (TRACK_FROZEN, "mobilenetv3_frozen_lr", "auxiliary_raw_tuned"),
        "frozen_eda_default": (TRACK_FROZEN, "mobilenetv3_frozen_lr", "eda"),
        "frozen_eda_tuned": (TRACK_FROZEN, "mobilenetv3_frozen_lr", "eda_tuned"),
        "frozen_raw_multimodal_default": (TRACK_FROZEN_MULTIMODAL, "mobilenetv3_metadata_fe4_lr", "no_eda"),
        "frozen_eda_multimodal_default": (TRACK_FROZEN_MULTIMODAL, "mobilenetv3_metadata_fe4_lr", "eda"),
        "frozen_eda_multimodal_tuned": (TRACK_FROZEN_MULTIMODAL, "mobilenetv3_metadata_fe4_lr", "eda_tuned"),
    }
    loaded: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        eid = str(row["experiment_id"])
        if eid not in reusable_meta:
            continue
        if int(row["seed"]) != int(seed):
            continue
        track_name, model_group, stage_role = reusable_meta[eid]
        rec = dict(row)
        rec["track"] = track_name
        rec["model_group"] = model_group
        rec["stage_role"] = stage_role
        rec["source_origin"] = "reused_cpu_csv"
        if eid.startswith("frozen_"):
            params = json.loads(str(rec["params_json"]))
            existing_bb = params.get("backbone_name")
            if existing_bb is not None and canonicalize_backbone_name(str(existing_bb)) != canonical_bb:
                continue
            params.setdefault("backbone_name", canonical_bb)
            rec["params_json"] = json.dumps(params, sort_keys=True)
        loaded[eid] = rec
    return loaded


def run_full_eda_vs_no_eda_comparison(
    *,
    labels_csv: Path = LABELS_CSV_PATH,
    raw_dir: Path = RAW_DATA_DIR,
    embeddings_dir: Path = EMBEDDINGS_DIR,
    checkpoint_dir: Path = MODELS_DIR,
    val_logits_path: Path = DEFAULT_VAL_LOGITS_PATH,
    calibration_temp_path: Path = DEFAULT_CALIBRATION_TEMP_PATH,
    referral_config_path: Path = DEFAULT_REFERRAL_CONFIG_PATH,
    output_csv: Path = DEFAULT_EDA_COMPARISON_CSV_PATH,
    gpu_runs_csv: Path = DEFAULT_EDA_GPU_RUNS_CSV_PATH,
    figure_path: Path = DEFAULT_EDA_COMPARISON_FIG_PATH,
    macro_f1_figure_path: Path = DEFAULT_EDA_MACRO_F1_FIG_PATH,
    device: torch.device | None = None,
    num_workers: int = 2,
    seed: int = DEFAULT_SEED,
    pretrained: bool = True,
    use_amp: bool = True,
    resume: bool = True,
    recompute_cpu: bool = False,
    cnn_backbones: Sequence[str] = CONTROLLED_CNN_ORDER,
    batch_size_overrides: Mapping[str, int] | None = None,
    tune_lr_grid: Sequence[float] = CONTROLLED_CNN_TUNE_LR_GRID,
    expected_splits: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Execute or resume all 26 controlled validation-only rows, validate invariants, and export CSV + two 300 DPI PNGs."""
    # Reject subsets and duplicates before touching files, embeddings, or GPU resources.
    normalized_backbones = normalize_controlled_cnn_backbones(
        cnn_backbones,
        require_full_set=True,
    )
    seed_everything(seed)
    # Snapshot canonical inputs before loading labels or computing/reusing CPU baselines to block TOCTOU drift.
    requested_canonical = expected_splits is not None and dict(expected_splits) == dict(EXPECTED_SPLIT_COUNTS)
    initial_input_digests: CpuInputDigestSnapshot | None = (
        capture_cpu_input_digests(
            labels_csv=Path(labels_csv),
            embeddings_dir=Path(embeddings_dir),
            backbone_name=DEFAULT_BACKBONE,
        )
        if requested_canonical
        else None
    )
    labels_df = load_verified_labels(labels_path=labels_csv, expected_splits=expected_splits)
    partition_fp = compute_train_val_fingerprint(labels_df)
    custom_splits = is_custom_splits_mode(expected_splits, labels_df)
    effective_checkpoint_dir = resolve_partition_artifact_dir(
        checkpoint_dir,
        partition_fingerprint=partition_fp,
        is_custom_split=custom_splits,
    )
    effective_gpu_runs_csv = resolve_partition_artifact_file(
        gpu_runs_csv,
        partition_fingerprint=partition_fp,
        is_custom_split=custom_splits,
    )
    effective_output_csv = resolve_partition_artifact_file(
        output_csv,
        partition_fingerprint=partition_fp,
        is_custom_split=custom_splits,
    )
    effective_figure_path = resolve_partition_artifact_file(
        figure_path,
        partition_fingerprint=partition_fp,
        is_custom_split=custom_splits,
    )
    effective_macro_f1_figure_path = resolve_partition_artifact_file(
        macro_f1_figure_path,
        partition_fingerprint=partition_fp,
        is_custom_split=custom_splits,
    )

    logger.info("Running Reference: Dummy majority-class baseline (CPU)...")
    dummy_row = run_dummy_reference_experiment(
        labels_df,
        eval_split="val",
        expected_splits=expected_splits,
        seed=seed,
        verify_leakage=False,
    )

    allow_cpu_reuse, reuse_reason = can_reuse_cpu_comparison_csv(
        existing_csv=effective_output_csv,
        labels_csv=Path(labels_csv),
        embeddings_dir=Path(embeddings_dir),
        labels_df=labels_df,
        expected_splits=expected_splits,
        resume=resume,
        recompute_cpu=recompute_cpu,
        seed=seed,
        backbone_name=DEFAULT_BACKBONE,
        input_digests=initial_input_digests,
        partition_fingerprint=partition_fp,
    )
    if allow_cpu_reuse:
        existing_cpu = _load_reusable_cpu_rows(
            effective_output_csv,
            seed=seed,
            expected_backbone=DEFAULT_BACKBONE,
            expected_dummy_val_accuracy=float(dummy_row["val_accuracy"]),
        )
    else:
        logger.info("CPU CSV reuse disabled (%s); recomputing CPU rows from current dataset.", reuse_reason)
        existing_cpu = {}

    effective_cnn_resume = bool(resume and not custom_splits)
    if resume and not effective_cnn_resume:
        logger.info("CNN checkpoint reuse disabled in custom-splits mode to prevent cross-dataset contamination.")

    tab_ids = ("tabular_raw_default", "tabular_raw_tuned", "tabular_eda_default", "tabular_eda_tuned")
    if all(eid in existing_cpu for eid in tab_ids):
        logger.info("Reusing verified 4 Tabular LightGBM rows from %s", format_display_path(effective_output_csv))
        tabular_rows = [existing_cpu[eid] for eid in tab_ids]
    else:
        logger.info("Running Cluster 1: Tabular Metadata 2x2 (LightGBM, CPU)...")
        tabular_rows = run_tabular_2x2_experiments(
            labels_df,
            tau_star=None,
            eval_split="val",
            expected_splits=expected_splits,
            seed=seed,
            verify_leakage=False,
        )

    frz_img_ids = ("frozen_raw_default", "frozen_raw_tuned", "frozen_eda_default", "frozen_eda_tuned")
    fe4_ids = ("frozen_raw_multimodal_default", "frozen_eda_multimodal_default", "frozen_eda_multimodal_tuned")
    if all(eid in existing_cpu for eid in (*frz_img_ids, *fe4_ids)):
        logger.info(
            "Reusing verified 7 Frozen MobileNetV3 + FE-4 rows from %s", format_display_path(effective_output_csv)
        )
        frozen_rows = [existing_cpu[eid] for eid in (*frz_img_ids, *fe4_ids)]
    elif all(eid in existing_cpu for eid in (*frz_img_ids, "frozen_eda_multimodal_tuned")):
        logger.info("Reusing 5 legacy Frozen rows and computing missing 2 FE-4 No-EDA/EDA rows (CPU)...")
        fe4_missing = run_frozen_multimodal_triplet_experiments(
            labels_df,
            tau_star=None,
            embeddings_dir=embeddings_dir,
            eval_split="val",
            expected_splits=expected_splits,
            seed=seed,
            verify_leakage=False,
            skip_tuned=True,
        )
        frozen_rows = [
            *[existing_cpu[eid] for eid in frz_img_ids],
            *fe4_missing,
            existing_cpu["frozen_eda_multimodal_tuned"],
        ]
    else:
        logger.info("Running Cluster 2: Frozen Embeddings 2x2 + Multimodal FE-4 triplet (CPU)...")
        frozen_rows = run_frozen_2x2_experiments(
            labels_df,
            tau_star=None,
            embeddings_dir=embeddings_dir,
            eval_split="val",
            expected_splits=expected_splits,
            seed=seed,
            verify_leakage=False,
        )

    cnn_rows: list[dict[str, Any]] = []
    overrides = dict(batch_size_overrides) if batch_size_overrides is not None else {}
    for canonical_bb in normalized_backbones:
        logger.info("Running Controlled CNN Group: %s (resume=%s)...", canonical_bb, effective_cnn_resume)
        group_rows = run_controlled_cnn_group(
            labels_df,
            canonical_bb,
            tau_star=None,
            raw_dir=raw_dir,
            checkpoint_dir=effective_checkpoint_dir,
            runs_csv_path=effective_gpu_runs_csv,
            device=device,
            num_workers=num_workers,
            seed=seed,
            pretrained=pretrained,
            use_amp=use_amp,
            batch_size_override=overrides.get(canonical_bb),
            tune_lr_grid=tune_lr_grid,
            resume=effective_cnn_resume,
            expected_splits=expected_splits,
            verify_leakage=False,
        )
        cnn_rows.extend(group_rows)

    ensemble_row = evaluate_locked_ensemble_val_row(
        labels_df,
        val_logits_path=val_logits_path,
        calibration_temp_path=calibration_temp_path,
        referral_config_path=referral_config_path,
        seed=seed,
        expected_splits=expected_splits,
        verify_leakage=False,
    )

    all_rows = [dummy_row, *tabular_rows, *frozen_rows, *cnn_rows, ensemble_row]
    comparison_df = attach_track_deltas(all_rows)

    order_idx = {eid: idx for idx, eid in enumerate(EXPECTED_EDA_COMPARISON_IDS)}
    comparison_df = (
        comparison_df.assign(_sort_key=comparison_df["experiment_id"].map(order_idx))
        .sort_values("_sort_key", kind="stable")
        .drop(columns=["_sort_key"])
        .reset_index(drop=True)
    )
    validate_eda_comparison_table(comparison_df)
    if not custom_splits:
        assert initial_input_digests is not None
        _assert_cpu_input_digests_unchanged(
            expected=initial_input_digests,
            labels_csv=Path(labels_csv),
            embeddings_dir=Path(embeddings_dir),
        )
    save_comparison_csv_atomically(comparison_df, effective_output_csv)
    if not custom_splits:
        assert initial_input_digests is not None
        write_comparison_csv_provenance_atomically(
            csv_path=effective_output_csv,
            labels_csv=Path(labels_csv),
            embeddings_dir=Path(embeddings_dir),
            labels_df=labels_df,
            seed=seed,
            backbone_name=DEFAULT_BACKBONE,
            input_digests=initial_input_digests,
            partition_fingerprint=partition_fp,
        )
    shared_ylim = _compute_shared_cnn_2x2_ylim(comparison_df)
    plot_eda_vs_no_eda_comparison(comparison_df, effective_figure_path, dpi=300, y_max_pct=shared_ylim)
    plot_eda_vs_no_eda_macro_f1(comparison_df, effective_macro_f1_figure_path, dpi=300, y_max_pct=shared_ylim)
    comparison_df.attrs["output_csv"] = str(effective_output_csv)
    comparison_df.attrs["figure_path"] = str(effective_figure_path)
    comparison_df.attrs["macro_f1_figure_path"] = str(effective_macro_f1_figure_path)
    comparison_df.attrs["checkpoint_dir"] = str(effective_checkpoint_dir)
    comparison_df.attrs["gpu_runs_csv"] = str(effective_gpu_runs_csv)
    logger.info("Saved %d-row comparison table to %s", len(comparison_df), format_display_path(effective_output_csv))
    logger.info("Saved 300 DPI Balanced Accuracy figure to %s", format_display_path(effective_figure_path))
    logger.info("Saved 300 DPI Macro-F1 figure to %s", format_display_path(effective_macro_f1_figure_path))

    return comparison_df

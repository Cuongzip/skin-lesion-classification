"""Controlled validation-only 2x2 comparison: No-EDA vs EDA on 3 multimodal (Image + Metadata) models."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray

from src.config import (
    CLASS_TO_IDX,
    DEFAULT_SEED,
    EXPECTED_SPLIT_COUNTS,
    FIGURES_DIR,
    LABELS_CSV_PATH,
    LEAKY_CONTROL_PREFIX,
    MODELS_DIR,
    RAW_DATA_DIR,
    TABLES_DIR,
)
from src.data.dataset import canonicalize_backbone_name
from src.data.leakage_check import assign_cluster_ids, load_verified_labels, verify_zero_leakage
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
from src.models.multimodal import FusionMode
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

TRACK_DL_EFFB0: Final[str] = "cnn_efficientnet_b0_meta"
TRACK_DL_RESNET50: Final[str] = "cnn_resnet50_meta"
TRACK_DL_CONVNEXT: Final[str] = "cnn_convnext_tiny_meta"
TRACK_ENSEMBLE_REF: Final[str] = "ensemble_reference"

TRACK_RAW_BASELINES: Final[dict[str, str]] = {
    TRACK_DL_EFFB0: "dl_raw_effb0_meta_no_eda",
    TRACK_DL_RESNET50: "dl_raw_resnet50_meta_no_eda",
    TRACK_DL_CONVNEXT: "dl_raw_convnext_meta_no_eda",
    TRACK_ENSEMBLE_REF: "dl_raw_effb0_meta_no_eda",
}

EXPECTED_EDA_COMPARISON_IDS: Final[tuple[str, ...]] = (
    "dl_raw_effb0_meta_no_eda",
    "dl_raw_effb0_meta_tuned",
    "dl_eda_effb0_meta_balanced",
    "dl_eda_effb0_meta_tuned",
    "dl_raw_resnet50_meta_no_eda",
    "dl_raw_resnet50_meta_tuned",
    "dl_eda_resnet50_meta_balanced",
    "dl_eda_resnet50_meta_tuned",
    "dl_raw_convnext_meta_no_eda",
    "dl_raw_convnext_meta_tuned",
    "dl_eda_convnext_meta_balanced",
    "dl_eda_convnext_meta_tuned",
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

CONTROLLED_DL_SHARED_HPARAMS: Final[dict[str, Any]] = {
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
    "use_metadata": True,
}

# Default 1e-4 comes first for deterministic tie-breaking in select_best_tuning_trial.
CONTROLLED_CNN_TUNE_LR_GRID: Final[tuple[float, ...]] = (1e-4, 5e-5, 3e-4)

CONTROLLED_DL_CHECKPOINT_NAMES: Final[dict[str, str]] = {
    "dl_raw_effb0_meta_no_eda": "eda_ctrl_mm_effb0_raw.pt",
    "dl_raw_effb0_meta_tune_lr5e5": "eda_ctrl_mm_effb0_raw_tune_lr5e5.pt",
    "dl_raw_effb0_meta_tune_lr3e4": "eda_ctrl_mm_effb0_raw_tune_lr3e4.pt",
    "dl_eda_effb0_meta_balanced": "eda_ctrl_mm_effb0_eda_balanced.pt",
    "dl_eda_effb0_meta_tune_lr5e5": "eda_ctrl_mm_effb0_tune_lr5e5.pt",
    "dl_eda_effb0_meta_tune_lr3e4": "eda_ctrl_mm_effb0_tune_lr3e4.pt",
    "dl_raw_resnet50_meta_no_eda": "eda_ctrl_mm_resnet50_raw.pt",
    "dl_raw_resnet50_meta_tune_lr5e5": "eda_ctrl_mm_resnet50_raw_tune_lr5e5.pt",
    "dl_raw_resnet50_meta_tune_lr3e4": "eda_ctrl_mm_resnet50_raw_tune_lr3e4.pt",
    "dl_eda_resnet50_meta_balanced": "eda_ctrl_mm_resnet50_eda_balanced.pt",
    "dl_eda_resnet50_meta_tune_lr5e5": "eda_ctrl_mm_resnet50_tune_lr5e5.pt",
    "dl_eda_resnet50_meta_tune_lr3e4": "eda_ctrl_mm_resnet50_tune_lr3e4.pt",
    "dl_raw_convnext_meta_no_eda": "eda_ctrl_mm_convnext_raw.pt",
    "dl_raw_convnext_meta_tune_lr5e5": "eda_ctrl_mm_convnext_raw_tune_lr5e5.pt",
    "dl_raw_convnext_meta_tune_lr3e4": "eda_ctrl_mm_convnext_raw_tune_lr3e4.pt",
    "dl_eda_convnext_meta_balanced": "eda_ctrl_mm_convnext_eda_balanced.pt",
    "dl_eda_convnext_meta_tune_lr5e5": "eda_ctrl_mm_convnext_tune_lr5e5.pt",
    "dl_eda_convnext_meta_tune_lr3e4": "eda_ctrl_mm_convnext_tune_lr3e4.pt",
}


@dataclass(frozen=True)
class ControlledCnnSpec:
    """Controlled multimodal (Image + Metadata) 2x2 protocol shared across Raw/EDA and Untuned/Tuned."""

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

    @property
    def effective_batch_size(self) -> int:
        """Return effective batch size across gradient accumulation steps."""
        return self.batch_size * self.grad_accum_steps


CONTROLLED_CNN_SPECS: Final[dict[str, ControlledCnnSpec]] = {
    "efficientnet_b0": ControlledCnnSpec(
        backbone_name="efficientnet_b0",
        display_name="EfficientNet-B0 + Meta",
        track=TRACK_DL_EFFB0,
        model_group="efficientnet_b0_meta",
        batch_size=32,
        grad_accum_steps=1,
        raw_run_id="dl_raw_effb0_meta_no_eda",
        raw_tuned_run_id="dl_raw_effb0_meta_tuned",
        eda_run_id="dl_eda_effb0_meta_balanced",
        tuned_run_id="dl_eda_effb0_meta_tuned",
    ),
    "resnet50": ControlledCnnSpec(
        backbone_name="resnet50",
        display_name="ResNet-50 + Meta",
        track=TRACK_DL_RESNET50,
        model_group="resnet50_meta",
        batch_size=16,
        grad_accum_steps=2,
        raw_run_id="dl_raw_resnet50_meta_no_eda",
        raw_tuned_run_id="dl_raw_resnet50_meta_tuned",
        eda_run_id="dl_eda_resnet50_meta_balanced",
        tuned_run_id="dl_eda_resnet50_meta_tuned",
    ),
    "convnext_tiny": ControlledCnnSpec(
        backbone_name="convnext_tiny",
        display_name="ConvNeXt-Tiny + Meta",
        track=TRACK_DL_CONVNEXT,
        model_group="convnext_tiny_meta",
        batch_size=16,
        grad_accum_steps=2,
        raw_run_id="dl_raw_convnext_meta_no_eda",
        raw_tuned_run_id="dl_raw_convnext_meta_tuned",
        eda_run_id="dl_eda_convnext_meta_balanced",
        tuned_run_id="dl_eda_convnext_meta_tuned",
    ),
}

CONTROLLED_CNN_ORDER: Final[tuple[str, ...]] = ("efficientnet_b0", "resnet50", "convnext_tiny")


@dataclass(frozen=True)
class Cnn2x2ChartSpec:
    """Explicit 4-bar 2x2 column mapping for one multimodal architecture on the 3x4 comparison charts."""

    backbone_name: str
    display_label: str
    raw_default_id: str
    raw_tuned_id: str
    eda_default_id: str
    eda_tuned_id: str


CNN_2X2_CHART_GROUPS: Final[tuple[Cnn2x2ChartSpec, ...]] = (
    Cnn2x2ChartSpec(
        backbone_name="efficientnet_b0",
        display_label="EfficientNet-B0 + Meta",
        raw_default_id="dl_raw_effb0_meta_no_eda",
        raw_tuned_id="dl_raw_effb0_meta_tuned",
        eda_default_id="dl_eda_effb0_meta_balanced",
        eda_tuned_id="dl_eda_effb0_meta_tuned",
    ),
    Cnn2x2ChartSpec(
        backbone_name="resnet50",
        display_label="ResNet-50 + Meta",
        raw_default_id="dl_raw_resnet50_meta_no_eda",
        raw_tuned_id="dl_raw_resnet50_meta_tuned",
        eda_default_id="dl_eda_resnet50_meta_balanced",
        eda_tuned_id="dl_eda_resnet50_meta_tuned",
    ),
    Cnn2x2ChartSpec(
        backbone_name="convnext_tiny",
        display_label="ConvNeXt-Tiny + Meta",
        raw_default_id="dl_raw_convnext_meta_no_eda",
        raw_tuned_id="dl_raw_convnext_meta_tuned",
        eda_default_id="dl_eda_convnext_meta_balanced",
        eda_tuned_id="dl_eda_convnext_meta_tuned",
    ),
)

CNN_2X2_BAR_SPECS: Final[tuple[tuple[str, str, str, str | None], ...]] = (
    ("raw_default_id", "Không EDA, không tinh chỉnh", "#64748B", None),
    ("raw_tuned_id", "Không EDA, có tinh chỉnh", OKABE_ITO_PALETTE["orange"], "\\\\\\"),
    ("eda_default_id", "Có EDA, không tinh chỉnh", OKABE_ITO_PALETTE["blue"], None),
    ("eda_tuned_id", "Có EDA, có tinh chỉnh", OKABE_ITO_PALETTE["bluish_green"], "///"),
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
    return f"dl_{branch_tag}_{prefix_map[spec.backbone_name]}_meta_tune_lr{_format_lr_token(lr_backbone)}"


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
    return f"eda_ctrl_mm_{short_map[spec.backbone_name]}_{branch_suffix}_lr{_format_lr_token(lr_backbone)}.pt"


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
    source_origin: str = "fresh_gpu_run",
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
    """Build controlled multimodal (Image + Metadata) 2x2 TrainConfigs for one backbone."""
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
        fusion_mode: FusionMode,
        modality_dropout_p: float,
        include_metadata_interactions: bool,
        include_age_missing: bool,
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
            use_metadata=True,
            fusion_mode=fusion_mode,
            modality_dropout_p=float(modality_dropout_p),
            include_metadata_interactions=bool(include_metadata_interactions),
            include_age_missing=bool(include_age_missing),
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
        fusion_mode="concat",
        modality_dropout_p=0.0,
        include_metadata_interactions=False,
        include_age_missing=False,
        notes=(
            f"Controlled No-EDA ({spec.display_name}): raw 224x224 + 13-dim minimal metadata, "
            f"concat fusion, modality_dropout=0.0, no aug, 1-stage 8 ep, unweighted CE, eff_bs={eff_bs}."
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
        fusion_mode="gated",
        modality_dropout_p=0.3,
        include_metadata_interactions=True,
        include_age_missing=True,
        notes=(
            f"Controlled EDA ({spec.display_name}): dermoscopy aug + 29-dim EDA metadata, "
            f"gated fusion, modality_dropout=0.3, 2+6 ep, weighted_sampler power=0.5, lr_bb={default_lr:g}, eff_bs={eff_bs}."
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
                    fusion_mode="concat",
                    modality_dropout_p=0.0,
                    include_metadata_interactions=False,
                    include_age_missing=False,
                    notes=(
                        f"Controlled No-EDA + Tuning trial ({spec.display_name}, lr_bb={lr_val:g}): "
                        f"raw 224x224 + 13-dim minimal metadata, concat fusion, no aug, 0+8 ep, unweighted CE, eff_bs={eff_bs}."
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
                    fusion_mode="gated",
                    modality_dropout_p=0.3,
                    include_metadata_interactions=True,
                    include_age_missing=True,
                    notes=(
                        f"Controlled EDA + Tuning trial ({spec.display_name}, lr_bb={lr_val:g}): "
                        f"dermoscopy aug + 29-dim EDA metadata, gated fusion, modality_dropout=0.3, 2+6 ep, "
                        f"weighted_sampler power=0.5, eff_bs={eff_bs}."
                    ),
                )
            )

    bundle = {
        "spec": spec,
        "raw": cfg_raw,
        "raw_tune_trials": tuple(raw_tune_trials),
        "eda": cfg_eda,
        "tune_trials": tuple(tune_trials),
    }
    validate_cnn_group_invariants(bundle)
    return bundle


def validate_cnn_group_invariants(bundle: Mapping[str, Any]) -> None:
    """Assert shared budget and strict multimodal Raw vs EDA protocol invariants across 2x2 configs."""
    spec: ControlledCnnSpec = bundle["spec"]
    cfg_raw: TrainConfig = bundle["raw"]
    raw_tune_trials: Sequence[TrainConfig] = bundle["raw_tune_trials"]
    cfg_eda: TrainConfig = bundle["eda"]
    tune_trials: Sequence[TrainConfig] = bundle["tune_trials"]

    all_configs: list[TrainConfig] = [cfg_raw, *raw_tune_trials, cfg_eda, *tune_trials]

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
        if not cfg.use_metadata:
            raise ValueError(f"{cfg.run_id}: controlled multimodal protocol requires use_metadata=True.")
        if cfg.checkpoint_path is not None:
            _assert_non_leaky_checkpoint_path(cfg.checkpoint_path)

    for raw_cfg in (cfg_raw, *raw_tune_trials):
        if (
            raw_cfg.aug_level != "none"
            or raw_cfg.stage1_epochs != 0
            or raw_cfg.stage2_epochs != expected_epochs
            or raw_cfg.imbalance_strategy != "unweighted_ce"
            or raw_cfg.fusion_mode != "concat"
            or not np.isclose(raw_cfg.modality_dropout_p, 0.0)
            or raw_cfg.include_metadata_interactions
            or raw_cfg.include_age_missing
        ):
            raise ValueError(
                f"{raw_cfg.run_id}: raw branch must keep aug='none', 0+{expected_epochs} ep, unweighted_ce, "
                "concat fusion, modality_dropout_p=0.0, include_metadata_interactions=False, include_age_missing=False."
            )

    for eda_cfg in (cfg_eda, *tune_trials):
        if (
            eda_cfg.aug_level != "medium"
            or eda_cfg.stage1_epochs != 2
            or eda_cfg.stage2_epochs != expected_epochs - 2
            or eda_cfg.imbalance_strategy != "weighted_sampler"
            or eda_cfg.fusion_mode != "gated"
            or not np.isclose(eda_cfg.modality_dropout_p, 0.3)
            or not eda_cfg.include_metadata_interactions
            or not eda_cfg.include_age_missing
        ):
            raise ValueError(
                f"{eda_cfg.run_id}: EDA branch must keep aug='medium', 2+{expected_epochs - 2} ep, weighted_sampler, "
                "gated fusion, modality_dropout_p=0.3, include_metadata_interactions=True, include_age_missing=True."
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
        raise ValueError(f"{spec.backbone_name}: all controlled multimodal configs must share the same random seed.")
    if len({cfg.pretrained for cfg in all_configs}) != 1:
        raise ValueError(
            f"{spec.backbone_name}: all controlled multimodal configs must share the same pretrained flag."
        )

    if len({round(cfg.lr_backbone, 10) for cfg in raw_tune_trials}) < 2:
        raise ValueError(f"{spec.backbone_name}: raw tuning search requires >= 2 distinct lr_backbone candidates.")
    if len({round(cfg.lr_backbone, 10) for cfg in tune_trials}) < 2:
        raise ValueError(f"{spec.backbone_name}: EDA tuning search requires >= 2 distinct lr_backbone candidates.")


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
        "use_metadata": bool(cfg.use_metadata),
        "fusion_mode": str(cfg.fusion_mode),
        "modality_dropout_p": float(cfg.modality_dropout_p),
        "include_metadata_interactions": bool(cfg.include_metadata_interactions),
        "include_age_missing": bool(cfg.include_age_missing),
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
    """Atomically attest a completed multimodal checkpoint after training succeeds."""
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
    float_keys = ("lr_backbone", "lr_head", "weight_decay", "head_dropout", "drop_path_rate", "modality_dropout_p")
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
    """Verify multimodal checkpoint, completed log, and provenance all bind to cfg and the current split."""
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
    if not bool(payload.get("is_multimodal", False)):
        return False, None, "checkpoint_not_multimodal"
    if str(payload.get("fusion_mode", "")) != cfg.fusion_mode:
        return False, None, f"fusion_mode_mismatch:{payload.get('fusion_mode')}"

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
        (bool(saved_cfg.get("use_metadata", False)) == cfg.use_metadata, "use_metadata"),
        (str(saved_cfg.get("fusion_mode", "")) == cfg.fusion_mode, "fusion_mode"),
        (np.isclose(float(saved_cfg.get("modality_dropout_p", -1.0)), cfg.modality_dropout_p), "modality_dropout_p"),
        (
            "include_metadata_interactions" in saved_cfg
            and bool(saved_cfg["include_metadata_interactions"]) == cfg.include_metadata_interactions,
            "include_metadata_interactions",
        ),
        (
            "include_age_missing" in saved_cfg and bool(saved_cfg["include_age_missing"]) == cfg.include_age_missing,
            "include_age_missing",
        ),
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
    expected_log_model = f"{expected_bb}+meta_{cfg.fusion_mode}"
    if not log_model:
        return False, None, "missing_log_model"
    if log_model != expected_log_model:
        return False, None, f"log_model_mismatch:{log_model}"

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
        (bool(log_params.get("use_metadata", False)) == cfg.use_metadata, "use_metadata"),
        (str(log_params.get("fusion_mode", "")) == cfg.fusion_mode, "fusion_mode"),
        (
            np.isclose(float(log_params.get("modality_dropout_p", -1.0)), cfg.modality_dropout_p),
            "modality_dropout_p",
        ),
        (
            "include_metadata_interactions" in log_params
            and bool(log_params["include_metadata_interactions"]) == cfg.include_metadata_interactions,
            "include_metadata_interactions",
        ),
        (
            "include_age_missing" in log_params and bool(log_params["include_age_missing"]) == cfg.include_age_missing,
            "include_age_missing",
        ),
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
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    y_val: NDArray[np.int64],
    *,
    raw_dir: Path,
    device: torch.device,
    num_workers: int,
    use_amp: bool,
    seed: int,
) -> tuple[NDArray[np.float64], int]:
    """Evaluate a saved multimodal checkpoint on val using train-fitted metadata matching cfg."""
    assert cfg.checkpoint_path is not None
    _assert_non_leaky_checkpoint_path(cfg.checkpoint_path)
    meta_prep = MetadataPreprocessor(
        include_interactions=cfg.include_metadata_interactions,
        include_age_missing=cfg.include_age_missing,
    ).fit(train_df)
    x_val_meta = meta_prep.transform(val_df)
    logits, _, eval_labels, _ = predict_checkpoint_logits(
        cfg.checkpoint_path,
        val_df,
        split="val",
        raw_dir=raw_dir,
        metadata_features=x_val_meta,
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
    return apply_temperature_scaling(logits, 1.0), int(meta_prep.n_features_out_)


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
    """Train a single multimodal TrainConfig or reuse its protocol-verified checkpoint."""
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
        else (False, None, "resume_disabled")
    )

    if reusable and payload is not None:
        logger.info("[%s] Reusing protocol-verified checkpoint: %s", cfg.run_id, cfg.checkpoint_path)
        run_record = completed_runs[cfg.run_id]
        best_epoch = int(payload.get("best_epoch", int(run_record.get("best_epoch", 0))))
        train_time_sec = float(run_record.get("train_time_min", np.nan)) * 60.0
        source_origin = "reused_checkpoint"
    else:
        _invalidate_completed_run_record(cfg.run_id, cfg.runs_csv_path)
        logger.info("[%s] Training fresh multimodal run (%s) on %s...", cfg.run_id, reason, device)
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

    val_probs, metadata_dim = _evaluate_cnn_checkpoint_val(
        cfg,
        train_df,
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
        "fusion_mode": cfg.fusion_mode,
        "grad_accum_steps": cfg.grad_accum_steps,
        "head_dropout": cfg.head_dropout,
        "imbalance_strategy": cfg.imbalance_strategy,
        "include_age_missing": cfg.include_age_missing,
        "include_metadata_interactions": cfg.include_metadata_interactions,
        "lr_backbone": cfg.lr_backbone,
        "lr_head": cfg.lr_head,
        "metadata_dim": metadata_dim,
        "modality_dropout_p": cfg.modality_dropout_p,
        "pretrained": cfg.pretrained,
        "sampler_power": cfg.sampler_power if cfg.imbalance_strategy == "weighted_sampler" else None,
        "stage1_epochs": cfg.stage1_epochs,
        "stage2_epochs": cfg.stage2_epochs,
        "total_epochs": cfg.stage1_epochs + cfg.stage2_epochs,
        "tta_views": 1,
        "use_metadata": True,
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
    """Run controlled multimodal 2x2 (Raw default, Raw + Tuning, EDA default, EDA + Tuning) for one backbone."""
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
    rows.append(
        compute_comparison_row(
            experiment_id=cfg_raw.run_id,
            track=spec.track,
            label_vi=f"{spec.display_name}: Không EDA, không tinh chỉnh (concat, 1 giai đoạn, Unweighted CE)",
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
        "selection_note": "Selected on val over pre-specified raw lr_backbone grid; test remains locked.",
        "trial_log": raw_trial_log,
    }
    raw_lr_grid_str = ", ".join(f"{float(t['lr_backbone']):g}" for t in raw_trial_log)
    raw_tuned_notes = (
        f"Controlled No-EDA + Tuning ({spec.display_name}, concat, 13-dim meta, no aug, 0+8 ep, unweighted_ce, "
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
            label_vi=f"{spec.display_name}: Không EDA, có tinh chỉnh tốc độ học (chọn trên val)",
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
    rows.append(
        compute_comparison_row(
            experiment_id=cfg_eda.run_id,
            track=spec.track,
            label_vi=f"{spec.display_name}: Có EDA, không tinh chỉnh (Gated Fusion, 2 giai đoạn, WeightedSampler)",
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
    )

    trial_results: list[dict[str, Any]] = []
    trial_log: list[dict[str, Any]] = []
    total_search_sec = 0.0
    for trial_cfg in tune_trials:
        if trial_cfg.run_id == cfg_eda.run_id:
            res = eda_res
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
        "selection_note": "Selected on val over pre-specified EDA lr_backbone grid; test remains locked.",
        "trial_log": trial_log,
    }
    lr_grid_str = ", ".join(f"{float(t['lr_backbone']):g}" for t in trial_log)
    tuned_notes = (
        f"Controlled EDA + Tuning ({spec.display_name}, gated, 29-dim meta, 2+6 ep, eff_bs={spec.effective_batch_size}): "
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
            label_vi=f"{spec.display_name}: Có EDA, có tinh chỉnh tốc độ học (chọn trên val)",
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
    """Evaluate the locked 3-generation ensemble + TTA 4x + T* directly from models/val_logits.npz."""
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
        hardware="GPU (locked val_logits)",
        seed=seed,
        best_epoch=None,
        train_time_sec=None,
        params=params_payload,
        y_val=y_val,
        val_probs=cal_probs,
        tau_star=tau_star,
        notes="Loaded directly from locked models/val_logits.npz with locked T* and tau*.",
        model_group="ensemble_reference",
        stage_role="auxiliary_ensemble",
        source_origin="locked_h4_val_logits",
    )


def validate_eda_comparison_table(df: pd.DataFrame) -> None:
    """Validate canonical 13-row schema, uniqueness, and isolated 2x2 multimodal invariants."""
    if tuple(df.columns) != EDA_COMPARISON_COLUMNS:
        raise ValueError(
            f"Schema mismatch: expected {len(EDA_COMPARISON_COLUMNS)} canonical columns, got {list(df.columns)}."
        )
    exp_ids = df["experiment_id"].astype(str).tolist()
    if len(exp_ids) != len(set(exp_ids)):
        dups = sorted({eid for eid in exp_ids if exp_ids.count(eid) > 1})
        raise ValueError(f"Duplicate experiment_id entries found: {dups}")

    if tuple(exp_ids) != EXPECTED_EDA_COMPARISON_IDS:
        missing = [eid for eid in EXPECTED_EDA_COMPARISON_IDS if eid not in set(exp_ids)]
        extra = [eid for eid in exp_ids if eid not in set(EXPECTED_EDA_COMPARISON_IDS)]
        raise ValueError(
            f"Comparison table must match exact 13-row schema (missing={missing}, extra={extra}, count={len(exp_ids)})."
        )

    by_id = df.set_index("experiment_id")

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
            if not bool(params.get("use_metadata", False)):
                raise ValueError(f"{eid}: controlled multimodal column requires use_metadata=True.")
            if int(params.get("tta_views", 1)) != 1:
                raise ValueError(f"{eid}: single-model column must not apply TTA.")
            if "checkpoints" in params or "weights" in params:
                raise ValueError(f"{eid}: ensemble payload must not appear in a single-model column.")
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
                or str(rp.get("fusion_mode", "")) != "concat"
                or not np.isclose(float(rp.get("modality_dropout_p", -1.0)), 0.0)
                or bool(rp.get("include_metadata_interactions", True))
                or bool(rp.get("include_age_missing", True))
            ):
                raise ValueError(
                    f"{raw_eid}: No-EDA row must keep aug='none', stage1_epochs=0, unweighted_ce, "
                    "concat fusion, modality_dropout_p=0.0, minimal 13-dim metadata."
                )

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
                or str(ep.get("fusion_mode", "")) != "gated"
                or not np.isclose(float(ep.get("modality_dropout_p", -1.0)), 0.3)
                or not bool(ep.get("include_metadata_interactions", False))
                or not bool(ep.get("include_age_missing", False))
            ):
                raise ValueError(
                    f"{eda_eid}: EDA row must keep aug='medium', stage1_epochs=2, weighted_sampler, "
                    "gated fusion, modality_dropout_p=0.3, full 29-dim EDA metadata."
                )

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
    """Atomically write the 13-row multimodal EDA vs No-EDA comparison CSV."""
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
    """Render a standalone 300 DPI 3-model x 4-bar grouped percentage chart on val."""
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
        ax.set_title(title_vi, fontsize=11.4, fontweight="bold", pad=44)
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
    """Plot standalone 300 DPI 3-multimodal-model x 4-bar Balanced Accuracy (%) chart on val."""
    return _plot_cnn_2x2_metric_chart(
        df,
        output_path,
        metric_col="val_balanced_accuracy",
        y_label_vi="Balanced Accuracy trên tập thẩm định (%)",
        title_vi="So sánh Balanced Accuracy (%) trên tập thẩm định giữa Không EDA và Có EDA (Ảnh + Siêu dữ liệu)",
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
    """Plot standalone 300 DPI 3-multimodal-model x 4-bar Macro-F1 (%) chart on val sharing y-axis scale."""
    return _plot_cnn_2x2_metric_chart(
        df,
        output_path,
        metric_col="val_macro_f1",
        y_label_vi="Macro-F1 trên tập thẩm định (%)",
        title_vi="So sánh Macro-F1 (%) trên tập thẩm định giữa Không EDA và Có EDA (Ảnh + Siêu dữ liệu)",
        dpi=dpi,
        y_max_pct=y_max_pct,
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_full_eda_vs_no_eda_comparison(
    *,
    labels_csv: Path = LABELS_CSV_PATH,
    raw_dir: Path = RAW_DATA_DIR,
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
    cnn_backbones: Sequence[str] = CONTROLLED_CNN_ORDER,
    batch_size_overrides: Mapping[str, int] | None = None,
    tune_lr_grid: Sequence[float] = CONTROLLED_CNN_TUNE_LR_GRID,
    expected_splits: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Execute or resume all 13 controlled validation-only rows, validate invariants, and export CSV + two 300 DPI PNGs."""
    normalized_backbones = normalize_controlled_cnn_backbones(
        cnn_backbones,
        require_full_set=True,
    )
    seed_everything(seed)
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

    effective_cnn_resume = bool(resume and not custom_splits)
    if resume and not effective_cnn_resume:
        logger.info("CNN checkpoint reuse disabled in custom-splits mode to prevent cross-dataset contamination.")

    cnn_rows: list[dict[str, Any]] = []
    overrides = dict(batch_size_overrides) if batch_size_overrides is not None else {}
    for canonical_bb in normalized_backbones:
        logger.info("Running Controlled Multimodal Group: %s (resume=%s)...", canonical_bb, effective_cnn_resume)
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

    all_rows = [*cnn_rows, ensemble_row]
    comparison_df = attach_track_deltas(all_rows)

    order_idx = {eid: idx for idx, eid in enumerate(EXPECTED_EDA_COMPARISON_IDS)}
    comparison_df = (
        comparison_df.assign(_sort_key=comparison_df["experiment_id"].map(order_idx))
        .sort_values("_sort_key", kind="stable")
        .drop(columns=["_sort_key"])
        .reset_index(drop=True)
    )
    validate_eda_comparison_table(comparison_df)
    save_comparison_csv_atomically(comparison_df, effective_output_csv)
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

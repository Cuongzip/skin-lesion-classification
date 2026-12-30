"""Evaluation audit modules (leaky split control, raw unprocessed, slice, and palms/soles)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.evaluation.audits.leaky_control import (
        LEAKY_CONTROL_COLUMNS,
        LEAKY_CONTROL_DEFAULT_FROZEN_BACKBONES,
        LEAKY_CONTROL_DEFAULT_OUTPUT_CSV,
        LEAKY_CONTROL_SPLIT_TAG,
        LEAKY_CONTROL_VALID_MODELS,
        LeakyControlResult,
        LeakyEfficientNetConfig,
        LeakyModelFamily,
        build_leaky_control_checkpoint_path,
        build_leaky_efficientnet_train_configs,
        build_leaky_image_split,
        identify_test_train_siblings,
        load_full_h2_embeddings,
        results_to_leakage_dataframe,
        run_leaky_control_suite,
        run_leaky_image_split_control,
    )
    from src.evaluation.audits.palms_soles_audit import (
        DEFAULT_IMAGE_ONLY_CONVNEXT_CKPT,
        DEFAULT_IMAGE_ONLY_EFFB0_CKPT,
        DEFAULT_PALMS_SOLES_CF_CSV_PATH,
        DEFAULT_PALMS_SOLES_FIG_PATH,
        PALMS_SOLES_INTERVENTIONS,
        extract_multimodal_tta_visual_features,
        run_palms_soles_counterfactual_audit,
        score_multimodal_from_cached_features,
    )
    from src.evaluation.audits.raw_audit import (
        DEFAULT_RAW_AUDIT_SAMPLE_SIZE,
        DEFAULT_RAW_FLIPS_CSV,
        DEFAULT_RAW_FLIPS_FIG_PATH,
        DEFAULT_RAW_METRICS_FIG_PATH,
        DEFAULT_RAW_UNPROCESSED_DIR,
        DEFAULT_RAW_VS_PREPROCESSED_CSV,
        RawAuditReport,
        center_crop_and_resize_raw,
        compute_paired_raw_vs_preprocessed_summary,
        download_raw_unprocessed_test_images,
        predict_locked_ensemble_on_rgb_list,
        run_paired_raw_vs_preprocessed_audit,
        select_stratified_test_subset,
        strip_downsampled_suffix,
    )
    from src.evaluation.audits.slice_audit import (
        AGE_GROUP_ORDER,
        ANATOMICAL_SITE_ORDER,
        DEFAULT_SLICE_METRICS_CSV_PATH,
        SEX_GROUP_ORDER,
        SLICE_METRICS_COLUMNS,
        SliceAuditReport,
        compute_palms_soles_nv_audit,
        evaluate_locked_test_slices,
        map_age_group,
        map_anatomical_site_group,
        map_sex_group,
        run_slice_audit,
    )

__all__ = [
    "AGE_GROUP_ORDER",
    "ANATOMICAL_SITE_ORDER",
    "DEFAULT_IMAGE_ONLY_CONVNEXT_CKPT",
    "DEFAULT_IMAGE_ONLY_EFFB0_CKPT",
    "DEFAULT_PALMS_SOLES_CF_CSV_PATH",
    "DEFAULT_PALMS_SOLES_FIG_PATH",
    "DEFAULT_RAW_AUDIT_SAMPLE_SIZE",
    "DEFAULT_RAW_FLIPS_CSV",
    "DEFAULT_RAW_FLIPS_FIG_PATH",
    "DEFAULT_RAW_METRICS_FIG_PATH",
    "DEFAULT_RAW_UNPROCESSED_DIR",
    "DEFAULT_RAW_VS_PREPROCESSED_CSV",
    "DEFAULT_SLICE_METRICS_CSV_PATH",
    "LEAKY_CONTROL_COLUMNS",
    "LEAKY_CONTROL_DEFAULT_FROZEN_BACKBONES",
    "LEAKY_CONTROL_DEFAULT_OUTPUT_CSV",
    "LEAKY_CONTROL_SPLIT_TAG",
    "LEAKY_CONTROL_VALID_MODELS",
    "LeakyControlResult",
    "LeakyEfficientNetConfig",
    "LeakyModelFamily",
    "PALMS_SOLES_INTERVENTIONS",
    "RawAuditReport",
    "SEX_GROUP_ORDER",
    "SLICE_METRICS_COLUMNS",
    "SliceAuditReport",
    "build_leaky_control_checkpoint_path",
    "build_leaky_efficientnet_train_configs",
    "build_leaky_image_split",
    "center_crop_and_resize_raw",
    "compute_paired_raw_vs_preprocessed_summary",
    "compute_palms_soles_nv_audit",
    "download_raw_unprocessed_test_images",
    "evaluate_locked_test_slices",
    "extract_multimodal_tta_visual_features",
    "identify_test_train_siblings",
    "load_full_h2_embeddings",
    "map_age_group",
    "map_anatomical_site_group",
    "map_sex_group",
    "predict_locked_ensemble_on_rgb_list",
    "results_to_leakage_dataframe",
    "run_leaky_control_suite",
    "run_leaky_image_split_control",
    "run_paired_raw_vs_preprocessed_audit",
    "run_palms_soles_counterfactual_audit",
    "run_slice_audit",
    "score_multimodal_from_cached_features",
    "select_stratified_test_subset",
    "strip_downsampled_suffix",
]

_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "src.evaluation.audits.leaky_control": (
        "LEAKY_CONTROL_COLUMNS",
        "LEAKY_CONTROL_DEFAULT_FROZEN_BACKBONES",
        "LEAKY_CONTROL_DEFAULT_OUTPUT_CSV",
        "LEAKY_CONTROL_SPLIT_TAG",
        "LEAKY_CONTROL_VALID_MODELS",
        "LeakyControlResult",
        "LeakyEfficientNetConfig",
        "LeakyModelFamily",
        "build_leaky_control_checkpoint_path",
        "build_leaky_efficientnet_train_configs",
        "build_leaky_image_split",
        "identify_test_train_siblings",
        "load_full_h2_embeddings",
        "results_to_leakage_dataframe",
        "run_leaky_control_suite",
        "run_leaky_image_split_control",
    ),
    "src.evaluation.audits.palms_soles_audit": (
        "DEFAULT_IMAGE_ONLY_CONVNEXT_CKPT",
        "DEFAULT_IMAGE_ONLY_EFFB0_CKPT",
        "DEFAULT_PALMS_SOLES_CF_CSV_PATH",
        "DEFAULT_PALMS_SOLES_FIG_PATH",
        "PALMS_SOLES_INTERVENTIONS",
        "extract_multimodal_tta_visual_features",
        "run_palms_soles_counterfactual_audit",
        "score_multimodal_from_cached_features",
    ),
    "src.evaluation.audits.raw_audit": (
        "DEFAULT_RAW_AUDIT_SAMPLE_SIZE",
        "DEFAULT_RAW_FLIPS_CSV",
        "DEFAULT_RAW_FLIPS_FIG_PATH",
        "DEFAULT_RAW_METRICS_FIG_PATH",
        "DEFAULT_RAW_UNPROCESSED_DIR",
        "DEFAULT_RAW_VS_PREPROCESSED_CSV",
        "RawAuditReport",
        "center_crop_and_resize_raw",
        "compute_paired_raw_vs_preprocessed_summary",
        "download_raw_unprocessed_test_images",
        "predict_locked_ensemble_on_rgb_list",
        "run_paired_raw_vs_preprocessed_audit",
        "select_stratified_test_subset",
        "strip_downsampled_suffix",
    ),
    "src.evaluation.audits.slice_audit": (
        "AGE_GROUP_ORDER",
        "ANATOMICAL_SITE_ORDER",
        "DEFAULT_SLICE_METRICS_CSV_PATH",
        "SEX_GROUP_ORDER",
        "SLICE_METRICS_COLUMNS",
        "SliceAuditReport",
        "compute_palms_soles_nv_audit",
        "evaluate_locked_test_slices",
        "map_age_group",
        "map_anatomical_site_group",
        "map_sex_group",
        "run_slice_audit",
    ),
}

_SYMBOL_TO_MODULE: dict[str, str] = {name: mod_name for mod_name, names in _SUBMODULE_EXPORTS.items() for name in names}


def __getattr__(name: str) -> Any:
    mod_name = _SYMBOL_TO_MODULE.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(mod_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

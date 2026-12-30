"""Test error taxonomy, image artifact cues, Grad-CAM/ROI audit, and plotting package."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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
    from src.evaluation.error_analysis.analysis import (
        DEFAULT_ARTIFACT_ROI_GRADCAM_FIG_PATH,
        DEFAULT_ERROR_TAXONOMY_CSV_PATH,
        DEFAULT_ERROR_TAXONOMY_FIG_PATH,
        DEFAULT_GRADCAM_ROI_AUDIT_CSV_PATH,
        DEFAULT_GROUP_A_GRADCAM_FIG_PATH,
        TAXONOMY_LABELS_VI,
        ErrorAnalysisArtifacts,
        build_test_prediction_frame,
        classify_error_taxonomy,
        main,
        run_full_w71_error_and_shortcut_audit,
        run_gradcam_and_roi_audit,
        select_stratified_error_cases,
        summarize_test_error_breakdown,
    )
    from src.evaluation.error_analysis.image_artifacts import (
        ImageArtifactCues,
        compute_gradcam_lesion_overlap,
        compute_image_artifact_cues,
        crop_mask_to_bbox,
        resolve_raw_asset_path,
        sanitize_evaluation_lesion_mask,
    )
    from src.evaluation.error_analysis.plots import (
        ARTIFACT_BUCKET_LABELS_VI,
        CONTROL_SUBGROUP_LABELS_VI,
        SHORT_TAXONOMY_LABELS_VI,
        TAXONOMY_ORDER,
        format_artifact_roi_panel_labels,
        plot_artifact_roi_comparison_grid,
        plot_group_a_gradcam_grid,
        plot_taxonomy_summary,
        select_artifact_roi_grid_cases,
        select_group_a_grid_cases,
    )

    _crop_mask_to_bbox = crop_mask_to_bbox
    _plot_artifact_roi_comparison_grid = plot_artifact_roi_comparison_grid
    _plot_group_a_gradcam_grid = plot_group_a_gradcam_grid
    _plot_taxonomy_summary = plot_taxonomy_summary
    _resolve_raw_asset_path = resolve_raw_asset_path

__all__ = [
    "ARTIFACT_BUCKET_LABELS_VI",
    "CONTROL_SUBGROUP_LABELS_VI",
    "DEFAULT_ARTIFACT_ROI_GRADCAM_FIG_PATH",
    "DEFAULT_ERROR_TAXONOMY_CSV_PATH",
    "DEFAULT_ERROR_TAXONOMY_FIG_PATH",
    "DEFAULT_GRADCAM_ROI_AUDIT_CSV_PATH",
    "DEFAULT_GROUP_A_GRADCAM_FIG_PATH",
    "DEFAULT_IMAGE_ONLY_CONVNEXT_CKPT",
    "DEFAULT_IMAGE_ONLY_EFFB0_CKPT",
    "DEFAULT_PALMS_SOLES_CF_CSV_PATH",
    "DEFAULT_PALMS_SOLES_FIG_PATH",
    "ErrorAnalysisArtifacts",
    "ImageArtifactCues",
    "PALMS_SOLES_INTERVENTIONS",
    "SHORT_TAXONOMY_LABELS_VI",
    "TAXONOMY_LABELS_VI",
    "TAXONOMY_ORDER",
    "build_test_prediction_frame",
    "classify_error_taxonomy",
    "compute_gradcam_lesion_overlap",
    "compute_image_artifact_cues",
    "crop_mask_to_bbox",
    "extract_multimodal_tta_visual_features",
    "format_artifact_roi_panel_labels",
    "main",
    "plot_artifact_roi_comparison_grid",
    "plot_group_a_gradcam_grid",
    "plot_taxonomy_summary",
    "resolve_raw_asset_path",
    "run_full_w71_error_and_shortcut_audit",
    "run_gradcam_and_roi_audit",
    "run_palms_soles_counterfactual_audit",
    "sanitize_evaluation_lesion_mask",
    "score_multimodal_from_cached_features",
    "select_artifact_roi_grid_cases",
    "select_group_a_grid_cases",
    "select_stratified_error_cases",
    "summarize_test_error_breakdown",
]

_SYMBOL_MAP: dict[str, tuple[str, str]] = {
    "ARTIFACT_BUCKET_LABELS_VI": ("src.evaluation.error_analysis.plots", "ARTIFACT_BUCKET_LABELS_VI"),
    "CONTROL_SUBGROUP_LABELS_VI": ("src.evaluation.error_analysis.plots", "CONTROL_SUBGROUP_LABELS_VI"),
    "DEFAULT_ARTIFACT_ROI_GRADCAM_FIG_PATH": (
        "src.evaluation.error_analysis.analysis",
        "DEFAULT_ARTIFACT_ROI_GRADCAM_FIG_PATH",
    ),
    "DEFAULT_ERROR_TAXONOMY_CSV_PATH": ("src.evaluation.error_analysis.analysis", "DEFAULT_ERROR_TAXONOMY_CSV_PATH"),
    "DEFAULT_ERROR_TAXONOMY_FIG_PATH": ("src.evaluation.error_analysis.analysis", "DEFAULT_ERROR_TAXONOMY_FIG_PATH"),
    "DEFAULT_GRADCAM_ROI_AUDIT_CSV_PATH": (
        "src.evaluation.error_analysis.analysis",
        "DEFAULT_GRADCAM_ROI_AUDIT_CSV_PATH",
    ),
    "DEFAULT_GROUP_A_GRADCAM_FIG_PATH": (
        "src.evaluation.error_analysis.analysis",
        "DEFAULT_GROUP_A_GRADCAM_FIG_PATH",
    ),
    "DEFAULT_IMAGE_ONLY_CONVNEXT_CKPT": (
        "src.evaluation.audits.palms_soles_audit",
        "DEFAULT_IMAGE_ONLY_CONVNEXT_CKPT",
    ),
    "DEFAULT_IMAGE_ONLY_EFFB0_CKPT": ("src.evaluation.audits.palms_soles_audit", "DEFAULT_IMAGE_ONLY_EFFB0_CKPT"),
    "DEFAULT_PALMS_SOLES_CF_CSV_PATH": ("src.evaluation.audits.palms_soles_audit", "DEFAULT_PALMS_SOLES_CF_CSV_PATH"),
    "DEFAULT_PALMS_SOLES_FIG_PATH": ("src.evaluation.audits.palms_soles_audit", "DEFAULT_PALMS_SOLES_FIG_PATH"),
    "ErrorAnalysisArtifacts": ("src.evaluation.error_analysis.analysis", "ErrorAnalysisArtifacts"),
    "ImageArtifactCues": ("src.evaluation.error_analysis.image_artifacts", "ImageArtifactCues"),
    "PALMS_SOLES_INTERVENTIONS": ("src.evaluation.audits.palms_soles_audit", "PALMS_SOLES_INTERVENTIONS"),
    "SHORT_TAXONOMY_LABELS_VI": ("src.evaluation.error_analysis.plots", "SHORT_TAXONOMY_LABELS_VI"),
    "TAXONOMY_LABELS_VI": ("src.evaluation.error_analysis.analysis", "TAXONOMY_LABELS_VI"),
    "TAXONOMY_ORDER": ("src.evaluation.error_analysis.plots", "TAXONOMY_ORDER"),
    "_crop_mask_to_bbox": ("src.evaluation.error_analysis.image_artifacts", "crop_mask_to_bbox"),
    "_plot_artifact_roi_comparison_grid": ("src.evaluation.error_analysis.plots", "plot_artifact_roi_comparison_grid"),
    "_plot_group_a_gradcam_grid": ("src.evaluation.error_analysis.plots", "plot_group_a_gradcam_grid"),
    "_plot_taxonomy_summary": ("src.evaluation.error_analysis.plots", "plot_taxonomy_summary"),
    "_resolve_raw_asset_path": ("src.evaluation.error_analysis.image_artifacts", "resolve_raw_asset_path"),
    "build_test_prediction_frame": ("src.evaluation.error_analysis.analysis", "build_test_prediction_frame"),
    "classify_error_taxonomy": ("src.evaluation.error_analysis.analysis", "classify_error_taxonomy"),
    "compute_gradcam_lesion_overlap": (
        "src.evaluation.error_analysis.image_artifacts",
        "compute_gradcam_lesion_overlap",
    ),
    "compute_image_artifact_cues": ("src.evaluation.error_analysis.image_artifacts", "compute_image_artifact_cues"),
    "crop_mask_to_bbox": ("src.evaluation.error_analysis.image_artifacts", "crop_mask_to_bbox"),
    "extract_multimodal_tta_visual_features": (
        "src.evaluation.audits.palms_soles_audit",
        "extract_multimodal_tta_visual_features",
    ),
    "format_artifact_roi_panel_labels": ("src.evaluation.error_analysis.plots", "format_artifact_roi_panel_labels"),
    "main": ("src.evaluation.error_analysis.analysis", "main"),
    "plot_artifact_roi_comparison_grid": ("src.evaluation.error_analysis.plots", "plot_artifact_roi_comparison_grid"),
    "plot_group_a_gradcam_grid": ("src.evaluation.error_analysis.plots", "plot_group_a_gradcam_grid"),
    "plot_taxonomy_summary": ("src.evaluation.error_analysis.plots", "plot_taxonomy_summary"),
    "resolve_raw_asset_path": ("src.evaluation.error_analysis.image_artifacts", "resolve_raw_asset_path"),
    "run_full_w71_error_and_shortcut_audit": (
        "src.evaluation.error_analysis.analysis",
        "run_full_w71_error_and_shortcut_audit",
    ),
    "run_gradcam_and_roi_audit": ("src.evaluation.error_analysis.analysis", "run_gradcam_and_roi_audit"),
    "run_palms_soles_counterfactual_audit": (
        "src.evaluation.audits.palms_soles_audit",
        "run_palms_soles_counterfactual_audit",
    ),
    "sanitize_evaluation_lesion_mask": (
        "src.evaluation.error_analysis.image_artifacts",
        "sanitize_evaluation_lesion_mask",
    ),
    "score_multimodal_from_cached_features": (
        "src.evaluation.audits.palms_soles_audit",
        "score_multimodal_from_cached_features",
    ),
    "select_artifact_roi_grid_cases": ("src.evaluation.error_analysis.plots", "select_artifact_roi_grid_cases"),
    "select_group_a_grid_cases": ("src.evaluation.error_analysis.plots", "select_group_a_grid_cases"),
    "select_stratified_error_cases": ("src.evaluation.error_analysis.analysis", "select_stratified_error_cases"),
    "summarize_test_error_breakdown": ("src.evaluation.error_analysis.analysis", "summarize_test_error_breakdown"),
}


def __getattr__(name: str) -> Any:
    target = _SYMBOL_MAP.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

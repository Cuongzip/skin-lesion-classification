"""Compatibility facade and CLI wrapper for `src.evaluation.audits.raw_audit`."""

from __future__ import annotations

from src.evaluation.audits.raw_audit import (
    DEFAULT_RAW_AUDIT_SAMPLE_SIZE,
    DEFAULT_RAW_FLIPS_CSV,
    DEFAULT_RAW_FLIPS_FIG_PATH,
    DEFAULT_RAW_METRICS_FIG_PATH,
    DEFAULT_RAW_UNPROCESSED_DIR,
    DEFAULT_RAW_VS_PREPROCESSED_CSV,
    ISIC_API_V2_IMAGE_URL,
    MAX_RAW_AUDIT_IMAGES,
    MIN_RAW_AUDIT_IMAGES,
    USER_AGENT,
    RawAuditReport,
    center_crop_and_resize_raw,
    compute_paired_raw_vs_preprocessed_summary,
    download_raw_unprocessed_test_images,
    main,
    predict_locked_ensemble_on_rgb_list,
    run_paired_raw_vs_preprocessed_audit,
    select_stratified_test_subset,
    strip_downsampled_suffix,
)

__all__ = [
    "DEFAULT_RAW_AUDIT_SAMPLE_SIZE",
    "DEFAULT_RAW_FLIPS_CSV",
    "DEFAULT_RAW_FLIPS_FIG_PATH",
    "DEFAULT_RAW_METRICS_FIG_PATH",
    "DEFAULT_RAW_UNPROCESSED_DIR",
    "DEFAULT_RAW_VS_PREPROCESSED_CSV",
    "ISIC_API_V2_IMAGE_URL",
    "MAX_RAW_AUDIT_IMAGES",
    "MIN_RAW_AUDIT_IMAGES",
    "RawAuditReport",
    "USER_AGENT",
    "center_crop_and_resize_raw",
    "compute_paired_raw_vs_preprocessed_summary",
    "download_raw_unprocessed_test_images",
    "main",
    "predict_locked_ensemble_on_rgb_list",
    "run_paired_raw_vs_preprocessed_audit",
    "select_stratified_test_subset",
    "strip_downsampled_suffix",
]

if __name__ == "__main__":
    raise SystemExit(main())

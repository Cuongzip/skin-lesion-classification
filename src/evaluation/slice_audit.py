"""Compatibility facade and CLI wrapper for `src.evaluation.audits.slice_audit`."""

from __future__ import annotations

from src.evaluation.audits.slice_audit import (
    AGE_GROUP_ORDER,
    ANATOMICAL_SITE_ORDER,
    DEFAULT_SLICE_METRICS_CSV_PATH,
    SEX_GROUP_ORDER,
    SLICE_METRICS_COLUMNS,
    SliceAuditReport,
    compute_palms_soles_nv_audit,
    evaluate_locked_test_slices,
    main,
    map_age_group,
    map_anatomical_site_group,
    map_sex_group,
    parse_args,
    run_slice_audit,
)

__all__ = [
    "AGE_GROUP_ORDER",
    "ANATOMICAL_SITE_ORDER",
    "DEFAULT_SLICE_METRICS_CSV_PATH",
    "SEX_GROUP_ORDER",
    "SLICE_METRICS_COLUMNS",
    "SliceAuditReport",
    "compute_palms_soles_nv_audit",
    "evaluate_locked_test_slices",
    "main",
    "map_age_group",
    "map_anatomical_site_group",
    "map_sex_group",
    "parse_args",
    "run_slice_audit",
]

if __name__ == "__main__":
    raise SystemExit(main())

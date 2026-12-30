"""Compatibility facade and CLI wrapper for `src.evaluation.audits.leaky_control`."""

from __future__ import annotations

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
    main,
    parse_args,
    results_to_leakage_dataframe,
    run_leaky_control_suite,
    run_leaky_image_split_control,
)

__all__ = [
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
    "main",
    "parse_args",
    "results_to_leakage_dataframe",
    "run_leaky_control_suite",
    "run_leaky_image_split_control",
]

if __name__ == "__main__":
    raise SystemExit(main())

"""GPU launcher for the isolated fine-tuned EfficientNet-B0 leaky-split control."""

from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import torch

# Ensure repository root is importable when invoked as `python scripts/run_sp9_leaky_efficientnet_gpu.py`.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import (  # noqa: E402
    DEFAULT_SEED,
    EXPECTED_SPLIT_COUNTS,
    LABELS_CSV_PATH,
    LEAKY_CONTROL_PREFIX,
    MODELS_DIR,
    RAW_DATA_DIR,
)
from src.evaluation.leaky_control import (  # noqa: E402
    LEAKY_CONTROL_COLUMNS,
    LEAKY_CONTROL_DEFAULT_OUTPUT_CSV,
)
from src.evaluation.leaky_control import main as leaky_control_main  # noqa: E402
from src.utils import format_display_path  # noqa: E402

EXPECTED_SP9_BASELINE_IDS: Final[tuple[str, ...]] = (
    "LEAKY_CONTROL_frozen_lr_mobilenetv3_large_100",
    "LEAKY_CONTROL_frozen_lr_efficientnet_b0",
)

EXPECTED_SP9_EFFICIENTNET_ID: Final[str] = "LEAKY_CONTROL_efficientnet_b0_efficientnet_b0"

EXPECTED_SP9_EXPERIMENT_IDS: Final[tuple[str, ...]] = (
    *EXPECTED_SP9_BASELINE_IDS,
    EXPECTED_SP9_EFFICIENTNET_ID,
)

PARTITION_INT_COLUMNS: Final[tuple[str, ...]] = (
    "seed",
    "n_total_images",
    "n_train",
    "n_val",
    "n_test",
    "LEAKY_CONTROL_overlapping_lesion_count",
    "LEAKY_CONTROL_test_sibling_count",
    "LEAKY_CONTROL_test_non_sibling_count",
)

PARTITION_INVARIANT_COLUMNS: Final[tuple[str, ...]] = (
    "seed",
    "n_total_images",
    "n_train",
    "n_val",
    "n_test",
    "LEAKY_CONTROL_split_strategy",
    "LEAKY_CONTROL_overlapping_lesion_count",
    "LEAKY_CONTROL_test_sibling_count",
    "LEAKY_CONTROL_test_non_sibling_count",
)

SIBLING_BREAKDOWN_COLUMNS: Final[tuple[str, ...]] = (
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
)

SUMMARY_DISPLAY_COLUMNS: Final[tuple[str, ...]] = (
    "experiment_id",
    "model_family",
    "backbone",
    "clean_test_bal_acc",
    "LEAKY_CONTROL_test_bal_acc",
    "LEAKY_CONTROL_bal_acc_delta",
    "LEAKY_CONTROL_test_sibling_rate_pct",
    "LEAKY_CONTROL_test_sibling_bal_acc",
    "LEAKY_CONTROL_test_non_sibling_bal_acc",
    "LEAKY_CONTROL_sibling_vs_non_sibling_bal_acc_gap",
)


def build_sp9_efficientnet_argv(
    *,
    labels_csv: Path = LABELS_CSV_PATH,
    raw_dir: Path = RAW_DATA_DIR,
    checkpoint_dir: Path = MODELS_DIR,
    output_csv: Path = LEAKY_CONTROL_DEFAULT_OUTPUT_CSV,
    device: str = "cuda",
    num_workers: int = 2,
    seed: int = DEFAULT_SEED,
    allow_custom_splits: bool = False,
) -> list[str]:
    """Build CLI arguments matching the weighted-sampler EfficientNet-B0 leaky-split control."""
    if device not in ("cuda", "cpu"):
        raise ValueError(f"Expected device in ('cuda', 'cpu'), got {device!r}.")
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}.")

    argv = [
        "--labels-csv",
        str(labels_csv),
        "--raw-dir",
        str(raw_dir),
        "--checkpoint-dir",
        str(checkpoint_dir),
        "--output-csv",
        str(output_csv),
        "--models",
        "efficientnet_b0",
        "--imbalance-strategy",
        "weighted_sampler",
        "--sampler-power",
        "0.5",
        "--aug-level",
        "medium",
        "--stage1-epochs",
        "2",
        "--stage2-epochs",
        "6",
        "--batch-size",
        "32",
        "--lr-stage1",
        "1e-3",
        "--lr-backbone",
        "1e-4",
        "--lr-head",
        "5e-4",
        "--num-workers",
        str(num_workers),
        "--device",
        device,
        "--seed",
        str(seed),
        "--append",
    ]
    if allow_custom_splits:
        argv.append("--allow-custom-splits")
    return argv


def _parse_strict_int(value: object, *, column: str, context: str) -> int:
    """Parse an integer cell while rejecting booleans, non-finite values, strings, and fractional floats."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Column {column!r} must be an integer in {context}, got boolean {value!r}.")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval) or not fval.is_integer():
            raise ValueError(f"Column {column!r} must be an integer in {context}, got {value!r}.")
        return int(fval)
    raise ValueError(f"Column {column!r} must be an integer in {context}, got {value!r}.")


def _validate_and_extract_partition_signature(
    df: pd.DataFrame,
    *,
    context: str,
    expected_seed: int | None = None,
    expected_splits: Mapping[str, int] | None = None,
) -> dict[str, int | str]:
    """Validate partition invariants across rows and return their shared signature."""
    if df.empty:
        raise ValueError(f"Cannot validate partition signature on empty data in {context}.")

    required_non_null = tuple(dict.fromkeys((*PARTITION_INVARIANT_COLUMNS, *SIBLING_BREAKDOWN_COLUMNS)))
    for col in required_non_null:
        if df[col].isna().any():
            raise ValueError(f"Required column {col!r} contains NaN values in {context}.")

    strategies = df["LEAKY_CONTROL_split_strategy"].astype(str).tolist()
    if any(not strategy.startswith(LEAKY_CONTROL_PREFIX) for strategy in strategies):
        raise ValueError(f"Every LEAKY_CONTROL_split_strategy must carry {LEAKY_CONTROL_PREFIX!r} in {context}.")
    if len(set(strategies)) != 1:
        raise ValueError(
            f"Column 'LEAKY_CONTROL_split_strategy' must match across all rows in {context}, got {strategies}."
        )

    int_values: dict[str, int] = {}
    for col in PARTITION_INT_COLUMNS:
        parsed = [_parse_strict_int(val, column=col, context=context) for val in df[col].tolist()]
        if len(set(parsed)) != 1:
            raise ValueError(f"Column {col!r} must match across all rows in {context}, got {parsed}.")
        int_values[col] = parsed[0]

    if expected_seed is not None and int_values["seed"] != int(expected_seed):
        raise ValueError(f"Seed mismatch in {context}: expected {int(expected_seed)}, got {int_values['seed']}.")

    n_total = int_values["n_total_images"]
    n_train = int_values["n_train"]
    n_val = int_values["n_val"]
    n_test = int_values["n_test"]
    if n_train + n_val + n_test != n_total:
        raise ValueError(
            f"Split counts ({n_train} + {n_val} + {n_test}) do not equal n_total_images ({n_total}) in {context}."
        )

    sibling_count = int_values["LEAKY_CONTROL_test_sibling_count"]
    non_sibling_count = int_values["LEAKY_CONTROL_test_non_sibling_count"]
    if sibling_count + non_sibling_count != n_test:
        raise ValueError(
            f"Sibling + non-sibling test counts ({sibling_count} + {non_sibling_count}) "
            f"do not match n_test ({n_test}) in {context}."
        )

    if expected_splits is not None:
        for split_name, actual in (("train", n_train), ("val", n_val), ("test", n_test)):
            expected = int(expected_splits[split_name])
            if actual != expected:
                raise ValueError(
                    f"Split count mismatch for {split_name!r} in {context}: expected {expected}, got {actual}."
                )

    signature: dict[str, int | str] = {col: int_values[col] for col in PARTITION_INT_COLUMNS}
    signature["LEAKY_CONTROL_split_strategy"] = strategies[0]
    return signature


def validate_sp9_baseline_csv(
    csv_path: Path = LEAKY_CONTROL_DEFAULT_OUTPUT_CSV,
    *,
    expected_seed: int,
    expected_splits: Mapping[str, int] | None = None,
) -> dict[str, int | str]:
    """Validate pre-existing frozen-LR baseline rows before launching GPU training."""
    target = Path(csv_path)
    if not target.is_file():
        raise FileNotFoundError(f"Missing baseline leakage comparison CSV at {target}")

    df = pd.read_csv(target)
    if tuple(df.columns) != LEAKY_CONTROL_COLUMNS:
        raise ValueError(
            f"Schema mismatch in {target.name}: expected {len(LEAKY_CONTROL_COLUMNS)} canonical columns, "
            f"got {list(df.columns)}."
        )

    if df["experiment_id"].isna().any():
        raise ValueError(f"Column 'experiment_id' contains NaN values in {target.name}.")

    actual_ids = df["experiment_id"].astype(str).tolist()
    if len(actual_ids) != len(set(actual_ids)):
        raise ValueError(f"Duplicate experiment_id values found in {target.name}: {actual_ids}.")

    unknown_ids = sorted(set(actual_ids) - set(EXPECTED_SP9_EXPERIMENT_IDS))
    if unknown_ids:
        raise ValueError(f"Unexpected experiment_id values in {target.name}: {unknown_ids}.")

    missing_baselines = sorted(set(EXPECTED_SP9_BASELINE_IDS) - set(actual_ids))
    if missing_baselines:
        raise ValueError(f"Missing required SP 9 baseline rows in {target.name}: {missing_baselines}.")

    # Validate only the two baseline rows so a stale EfficientNet row can be replaced cleanly.
    baseline_df = df.loc[df["experiment_id"].astype(str).isin(EXPECTED_SP9_BASELINE_IDS)].copy()
    return _validate_and_extract_partition_signature(
        baseline_df,
        context=f"{target.name} baseline rows",
        expected_seed=expected_seed,
        expected_splits=expected_splits,
    )


def verify_sp9_leakage_comparison_csv(
    csv_path: Path = LEAKY_CONTROL_DEFAULT_OUTPUT_CSV,
    *,
    expected_seed: int | None = None,
    expected_splits: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Verify leakage_comparison.csv contains all 3 isolated control rows on one identical partition."""
    target = Path(csv_path)
    if not target.is_file():
        raise FileNotFoundError(f"Missing leakage comparison CSV at {target}")

    df = pd.read_csv(target)
    if tuple(df.columns) != LEAKY_CONTROL_COLUMNS:
        raise ValueError(
            f"Schema mismatch in {target.name}: expected {len(LEAKY_CONTROL_COLUMNS)} canonical columns, "
            f"got {list(df.columns)}."
        )

    if len(df) != 3:
        raise ValueError(f"Expected exactly 3 SP 9 rows in {target.name}, found {len(df)}.")

    actual_ids = df["experiment_id"].astype(str).tolist()
    if any(not exp_id.startswith(LEAKY_CONTROL_PREFIX) for exp_id in actual_ids):
        raise ValueError(f"Every experiment_id must start with {LEAKY_CONTROL_PREFIX!r}, got {actual_ids}.")
    if set(actual_ids) != set(EXPECTED_SP9_EXPERIMENT_IDS):
        raise ValueError(f"Expected experiment_ids {sorted(EXPECTED_SP9_EXPERIMENT_IDS)}, got {sorted(actual_ids)}.")

    eff_row = df.loc[df["experiment_id"].astype(str) == EXPECTED_SP9_EFFICIENTNET_ID].iloc[0]
    if LEAKY_CONTROL_PREFIX not in str(eff_row["LEAKY_CONTROL_checkpoint"]):
        raise ValueError(
            f"EfficientNet-B0 checkpoint path must be isolated with {LEAKY_CONTROL_PREFIX!r}, "
            f"got {eff_row['LEAKY_CONTROL_checkpoint']!r}."
        )

    _validate_and_extract_partition_signature(
        df,
        context=target.name,
        expected_seed=expected_seed,
        expected_splits=expected_splits,
    )
    return df


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the GPU EfficientNet-B0 leaky-split control launcher."""
    parser = argparse.ArgumentParser(
        description="Run fine-tuned EfficientNet-B0 leaky-split control on CUDA GPU and verify 3-row CSV."
    )
    parser.add_argument("--labels-csv", type=Path, default=LABELS_CSV_PATH)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--output-csv", type=Path, default=LEAKY_CONTROL_DEFAULT_OUTPUT_CSV)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Explicitly allow CPU execution when CUDA is unavailable (slow; intended for tests only).",
    )
    parser.add_argument(
        "--allow-custom-splits",
        action="store_true",
        help="Skip fixed 20308/2448/2575 split count enforcement for synthetic or subset CSVs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Guard GPU runs, validate baseline rows, stage via temp CSV, and atomically commit the verified table."""
    args = parse_args(argv)
    cuda_available = bool(torch.cuda.is_available())
    if not cuda_available and not args.allow_cpu:
        raise RuntimeError(
            "CUDA GPU is not available (torch.cuda.is_available() == False). "
            "Run this script on Google Colab T4 / CUDA GPU, or pass --allow-cpu explicitly."
        )

    target = Path(args.output_csv)
    expected_splits = None if args.allow_custom_splits else EXPECTED_SPLIT_COUNTS
    baseline_sig = validate_sp9_baseline_csv(
        target,
        expected_seed=args.seed,
        expected_splits=expected_splits,
    )

    device = "cuda" if cuda_available else "cpu"
    # Close the temp file immediately before copying/replacing for Windows file-locking safety.
    with tempfile.NamedTemporaryFile(
        dir=target.parent,
        prefix=f".{target.stem}_",
        suffix=".tmp.csv",
        delete=False,
    ) as tmp_file:
        tmp_csv = Path(tmp_file.name)

    try:
        shutil.copyfile(target, tmp_csv)
        cli_argv = build_sp9_efficientnet_argv(
            labels_csv=args.labels_csv,
            raw_dir=args.raw_dir,
            checkpoint_dir=args.checkpoint_dir,
            output_csv=tmp_csv,
            device=device,
            num_workers=args.num_workers,
            seed=args.seed,
            allow_custom_splits=args.allow_custom_splits,
        )
        rc = leaky_control_main(cli_argv)
        if rc != 0:
            return rc

        verified_df = verify_sp9_leakage_comparison_csv(
            tmp_csv,
            expected_seed=args.seed,
            expected_splits=expected_splits,
        )
        verified_sig = _validate_and_extract_partition_signature(
            verified_df,
            context=target.name,
            expected_seed=args.seed,
            expected_splits=expected_splits,
        )
        if verified_sig != baseline_sig:
            raise ValueError(
                f"Partition signature changed during SP 9 run for {target.name}: "
                f"baseline={baseline_sig}, post_run={verified_sig}."
            )
        os.replace(tmp_csv, target)
    finally:
        if tmp_csv.exists():
            tmp_csv.unlink(missing_ok=True)

    print(f"Verified 3-row SP 9 leakage comparison table ({format_display_path(target)}):")
    print(verified_df[list(SUMMARY_DISPLAY_COLUMNS)].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

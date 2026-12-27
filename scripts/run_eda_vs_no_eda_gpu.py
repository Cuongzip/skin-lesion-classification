"""CUDA GPU launcher for the extended No-EDA vs EDA -> Preprocessing -> Tuning comparison."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import torch

# Ensure repository root is importable when invoked as `python scripts/run_eda_vs_no_eda_gpu.py`.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import (  # noqa: E402
    DEFAULT_SEED,
    EMBEDDINGS_DIR,
    EXPECTED_SPLIT_COUNTS,
    LABELS_CSV_PATH,
    MODELS_DIR,
    RAW_DATA_DIR,
)
from src.data.leakage_check import load_verified_labels  # noqa: E402
from src.evaluation.calibration import (  # noqa: E402
    DEFAULT_CALIBRATION_TEMP_PATH,
    DEFAULT_VAL_LOGITS_PATH,
)
from src.evaluation.eda_impact import (  # noqa: E402
    CONTROLLED_CNN_ORDER,
    DEFAULT_EDA_COMPARISON_CSV_PATH,
    DEFAULT_EDA_COMPARISON_FIG_PATH,
    DEFAULT_EDA_GPU_RUNS_CSV_PATH,
    DEFAULT_EDA_MACRO_F1_FIG_PATH,
    DEFAULT_REFERRAL_CONFIG_PATH,
    EXPECTED_EDA_COMPARISON_IDS,
    normalize_controlled_cnn_backbones,
    run_controlled_cnn_group,
    run_full_eda_vs_no_eda_comparison,
    validate_eda_comparison_table,
)
from src.utils import format_display_path  # noqa: E402

SUMMARY_DISPLAY_COLUMNS: Final[tuple[str, ...]] = (
    "experiment_id",
    "model_group",
    "stage_role",
    "val_balanced_accuracy",
    "val_macro_f1",
    "val_accuracy",
    "val_mel_recall",
    "val_df_recall",
    "delta_bal_acc_vs_track_raw",
    "source_origin",
)


def verify_eda_comparison_csv(csv_path: Path = DEFAULT_EDA_COMPARISON_CSV_PATH) -> pd.DataFrame:
    """Verify eda_vs_no_eda_comparison.csv satisfies the canonical 26-row schema and all 2x2 protocol invariants."""
    target = Path(csv_path)
    if not target.is_file():
        raise FileNotFoundError(f"Missing EDA comparison CSV at {target}")
    df = pd.read_csv(target)
    validate_eda_comparison_table(df)
    actual_ids = tuple(df["experiment_id"].astype(str).tolist())
    if actual_ids != EXPECTED_EDA_COMPARISON_IDS:
        raise ValueError(f"Row ordering/IDs mismatch in {target.name}: got {actual_ids}.")
    return df


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the resumable GPU EDA vs No-EDA comparison runner."""
    parser = argparse.ArgumentParser(
        description="Run controlled No-EDA vs EDA vs EDA + Tuning comparison strictly on val."
    )
    parser.add_argument("--labels-csv", type=Path, default=LABELS_CSV_PATH)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--embeddings-dir", type=Path, default=EMBEDDINGS_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--val-logits", type=Path, default=DEFAULT_VAL_LOGITS_PATH)
    parser.add_argument("--calibration-temp", type=Path, default=DEFAULT_CALIBRATION_TEMP_PATH)
    parser.add_argument("--referral-config", type=Path, default=DEFAULT_REFERRAL_CONFIG_PATH)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_EDA_COMPARISON_CSV_PATH)
    parser.add_argument("--gpu-runs-csv", type=Path, default=DEFAULT_EDA_GPU_RUNS_CSV_PATH)
    parser.add_argument("--figure-path", type=Path, default=DEFAULT_EDA_COMPARISON_FIG_PATH)
    parser.add_argument("--macro-f1-figure-path", type=Path, default=DEFAULT_EDA_MACRO_F1_FIG_PATH)
    parser.add_argument(
        "--backbones",
        nargs="+",
        choices=list(CONTROLLED_CNN_ORDER),
        default=list(CONTROLLED_CNN_ORDER),
        help="Controlled CNN backbones to execute or resume sequentially.",
    )
    parser.add_argument(
        "--only-cnn-run",
        action="store_true",
        help="Train/resume only the selected --backbones into checkpoints and eda_ctrl_gpu_runs.csv without assembling the full CSV/chart yet.",
    )
    parser.add_argument(
        "--only-raw-tuning",
        action="store_true",
        help="When paired with --only-cnn-run, execute/resume only the No-EDA raw default + raw tuning trials for each selected backbone.",
    )
    parser.add_argument("--resnet-batch-size", type=int, default=16, help="Microbatch size for ResNet-50 (eff_bs=32).")
    parser.add_argument(
        "--convnext-batch-size",
        type=int,
        default=16,
        help="Microbatch size for ConvNeXt-Tiny (eff_bs=32).",
    )
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Retrain every CNN config from scratch instead of reusing protocol-verified checkpoints.",
    )
    parser.add_argument(
        "--recompute-cpu",
        action="store_true",
        help="Recompute all CPU tabular/frozen rows even when verified rows already exist in output CSV.",
    )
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
    """Validate CLI mode/backbones, guard CUDA, execute controlled experiments on val, and verify fresh outputs."""
    args = parse_args(argv)
    # Fail fast on subsets/duplicates before CUDA checks, file I/O, or training.
    normalized_backbones = normalize_controlled_cnn_backbones(
        args.backbones,
        require_full_set=(not bool(args.only_cnn_run)),
    )

    cuda_available = bool(torch.cuda.is_available())
    if not cuda_available and not args.allow_cpu:
        raise RuntimeError(
            "CUDA GPU is not available (torch.cuda.is_available() == False). "
            "Run this script on a CUDA GPU environment, or pass --allow-cpu explicitly."
        )

    device = torch.device("cuda" if cuda_available else "cpu")
    expected_splits = None if args.allow_custom_splits else EXPECTED_SPLIT_COUNTS
    resume = (not bool(args.no_resume)) and (not bool(args.allow_custom_splits))
    batch_overrides: dict[str, int] = {
        "resnet50": int(args.resnet_batch_size),
        "convnext_tiny": int(args.convnext_batch_size),
    }

    if args.only_cnn_run:
        labels_df = load_verified_labels(labels_path=args.labels_csv, expected_splits=expected_splits)
        for bb in normalized_backbones:
            rows = run_controlled_cnn_group(
                labels_df,
                bb,
                tau_star=None,
                raw_dir=args.raw_dir,
                checkpoint_dir=args.checkpoint_dir,
                runs_csv_path=args.gpu_runs_csv,
                device=device,
                num_workers=args.num_workers,
                seed=args.seed,
                pretrained=True,
                use_amp=(device.type == "cuda"),
                batch_size_override=batch_overrides.get(bb),
                resume=resume,
                only_raw_tuning=bool(args.only_raw_tuning),
                expected_splits=expected_splits,
                verify_leakage=False,
            )
            summary_df = pd.DataFrame(rows)
            cols = [c for c in SUMMARY_DISPLAY_COLUMNS if c in summary_df.columns]
            print(f"Completed controlled CNN group {bb}:")
            print(summary_df[cols].to_string(index=False))
        return 0

    result_df = run_full_eda_vs_no_eda_comparison(
        labels_csv=args.labels_csv,
        raw_dir=args.raw_dir,
        embeddings_dir=args.embeddings_dir,
        checkpoint_dir=args.checkpoint_dir,
        val_logits_path=args.val_logits,
        calibration_temp_path=args.calibration_temp,
        referral_config_path=args.referral_config,
        output_csv=args.output_csv,
        gpu_runs_csv=args.gpu_runs_csv,
        figure_path=args.figure_path,
        macro_f1_figure_path=args.macro_f1_figure_path,
        device=device,
        num_workers=args.num_workers,
        seed=args.seed,
        pretrained=True,
        use_amp=(device.type == "cuda"),
        resume=resume,
        recompute_cpu=bool(args.recompute_cpu),
        cnn_backbones=normalized_backbones,
        batch_size_overrides=batch_overrides,
        expected_splits=expected_splits,
    )

    effective_output_csv = Path(result_df.attrs.get("output_csv", args.output_csv))
    effective_figure_path = Path(result_df.attrs.get("figure_path", args.figure_path))
    effective_macro_f1_figure_path = Path(result_df.attrs.get("macro_f1_figure_path", args.macro_f1_figure_path))

    verified_df = verify_eda_comparison_csv(effective_output_csv)
    if len(verified_df) != len(EXPECTED_EDA_COMPARISON_IDS):
        raise ValueError(
            f"Expected {len(EXPECTED_EDA_COMPARISON_IDS)} rows in {effective_output_csv}, got {len(verified_df)}."
        )
    if not np.allclose(
        verified_df["val_balanced_accuracy"].to_numpy(dtype=float),
        result_df["val_balanced_accuracy"].to_numpy(dtype=float),
        atol=1e-6,
        equal_nan=True,
    ):
        raise ValueError(f"Verified CSV {effective_output_csv} does not match the current run output.")
    if not effective_figure_path.is_file() or effective_figure_path.stat().st_size == 0:
        raise FileNotFoundError(f"Expected Balanced Accuracy figure at {effective_figure_path}")
    if not effective_macro_f1_figure_path.is_file() or effective_macro_f1_figure_path.stat().st_size == 0:
        raise FileNotFoundError(f"Expected Macro-F1 figure at {effective_macro_f1_figure_path}")

    print(
        f"Verified {len(verified_df)}-row EDA vs No-EDA comparison table ({format_display_path(effective_output_csv)}):"
    )
    print(verified_df[list(SUMMARY_DISPLAY_COLUMNS)].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

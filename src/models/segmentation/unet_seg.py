"""Compatibility facade and CLI entrypoint for Mini U-Net lesion segmentation and ROI evaluation."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from src.config import DEFAULT_SEED, EXPECTED_SPLIT_COUNTS, LABELS_CSV_PATH, RAW_DATA_DIR
from src.data.leakage_check import load_verified_labels
from src.evaluation.roi_eval import (
    DEFAULT_ROI_THREE_MODES_TEST_PATH,
    RoiThreeModesResult,
    RoiThreeModesTestResult,
    evaluate_roi_three_modes_locked_test,
    evaluate_roi_three_modes_val,
)
from src.io_utils import save_csv_atomically
from src.models.segmentation.unet_core import (
    DEFAULT_SEG_THRESHOLD,
    DEFAULT_UNET_CHECKPOINT_PATH,
    DEFAULT_UNET_ENCODER,
    DEFAULT_UNET_HISTORY_PATH,
    DEFAULT_UNET_METRICS_PATH,
    IMAGENET_MEAN,
    IMAGENET_STD,
    VALID_SEG_SPLITS,
    BCEDiceLoss,
    LesionSegmentationDataset,
    MiniUNetConfig,
    MiniUNetTrainingResult,
    SegmentationEpochRecord,
    SegmentationSplitSummary,
    SoftDiceLoss,
    build_mini_unet,
    build_seg_dataloader,
    build_segmentation_transform,
    compute_bbox_iou,
    compute_sample_dice_iou,
    crop_roi_with_mini_unet,
    evaluate_segmentation_split,
    load_mini_unet,
    normalize_binary_mask,
    predict_lesion_mask,
    train_mini_unet,
)

__all__ = [
    "BCEDiceLoss",
    "DEFAULT_ROI_THREE_MODES_TEST_PATH",
    "DEFAULT_SEG_THRESHOLD",
    "DEFAULT_UNET_CHECKPOINT_PATH",
    "DEFAULT_UNET_ENCODER",
    "DEFAULT_UNET_HISTORY_PATH",
    "DEFAULT_UNET_METRICS_PATH",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "LesionSegmentationDataset",
    "MiniUNetConfig",
    "MiniUNetTrainingResult",
    "RoiThreeModesResult",
    "RoiThreeModesTestResult",
    "SegmentationEpochRecord",
    "SegmentationSplitSummary",
    "SoftDiceLoss",
    "VALID_SEG_SPLITS",
    "build_mini_unet",
    "build_seg_dataloader",
    "build_segmentation_transform",
    "compute_bbox_iou",
    "compute_sample_dice_iou",
    "crop_roi_with_mini_unet",
    "evaluate_roi_three_modes_locked_test",
    "evaluate_roi_three_modes_val",
    "evaluate_segmentation_split",
    "load_mini_unet",
    "main",
    "normalize_binary_mask",
    "parse_args",
    "predict_lesion_mask",
    "train_mini_unet",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Mini U-Net training and frozen segmentation audit."""
    parser = argparse.ArgumentParser(description="Train Mini U-Net (MobileNetV2) on train masks and evaluate on val.")
    parser.add_argument("--encoder", type=str, default=DEFAULT_UNET_ENCODER)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_UNET_CHECKPOINT_PATH)
    parser.add_argument("--history-csv", type=Path, default=DEFAULT_UNET_HISTORY_PATH)
    parser.add_argument("--metrics-csv", type=Path, default=DEFAULT_UNET_METRICS_PATH)
    parser.add_argument(
        "--eval-frozen-test-masks",
        action="store_true",
        help="After freezing best_val_dice checkpoint, run a single frozen segmentation Dice/IoU audit on test masks.",
    )
    parser.add_argument(
        "--eval-roi-three-modes-test",
        action="store_true",
        help="Run a single read-only 3-mode ROI comparison on the locked test split using the saved Mini U-Net.",
    )
    parser.add_argument("--roi-three-modes-test-csv", type=Path, default=DEFAULT_ROI_THREE_MODES_TEST_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for training Mini U-Net and saving segmentation metrics."""
    args = parse_args(argv)
    labels_df = load_verified_labels(labels_path=LABELS_CSV_PATH, expected_splits=EXPECTED_SPLIT_COUNTS)

    if args.eval_roi_three_modes_test:
        best_model, _payload = load_mini_unet(args.checkpoint)
        roi_test_res = evaluate_roi_three_modes_locked_test(
            best_model,
            labels_df,
            allow_test_eval=True,
            raw_dir=RAW_DATA_DIR,
            batch_size=max(args.batch_size, 32),
            num_workers=args.num_workers,
            use_amp=not args.no_amp,
            output_csv=args.roi_three_modes_test_csv,
            seed=args.seed,
        )
        print(
            f"[MiniUNet][3-mode ROI test] N={roi_test_res.n_test_samples} | "
            f"bbox_IoU={roi_test_res.mean_bbox_iou:.4f} (median {roi_test_res.median_bbox_iou:.4f}) | "
            f"parity_max_diff={roi_test_res.full_logits_max_diff:.2e}",
            flush=True,
        )
        print(roi_test_res.summary_df.to_string(index=False), flush=True)
        return 0

    cfg = MiniUNetConfig(
        encoder_name=args.encoder,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        use_amp=not args.no_amp,
        num_workers=args.num_workers,
        seed=args.seed,
        checkpoint_path=args.checkpoint,
        history_csv_path=args.history_csv,
    )
    train_result = train_mini_unet(labels_df, cfg, raw_dir=RAW_DATA_DIR)
    print(
        f"[MiniUNet] Done in {train_result.train_time_min:.2f} min | "
        f"best_epoch={train_result.best_epoch} | best_val_dice={train_result.best_val_dice:.4f} | "
        f"best_val_iou={train_result.best_val_iou:.4f}",
        flush=True,
    )

    if train_result.checkpoint_path is None:
        return 0

    best_model, _payload = load_mini_unet(train_result.checkpoint_path)
    val_summary, _val_per_cls = evaluate_segmentation_split(
        best_model,
        labels_df,
        split="val",
        raw_dir=RAW_DATA_DIR,
        batch_size=max(args.batch_size, 32),
        num_workers=args.num_workers,
        threshold=cfg.threshold,
        seed=args.seed,
    )
    rows = [asdict(val_summary)]
    print(
        f"[MiniUNet][val] Dice={val_summary.mean_dice:.4f} (median {val_summary.median_dice:.4f}) | "
        f"IoU={val_summary.mean_iou:.4f} | fallback_pred={val_summary.pred_fallback_rate:.2%} vs "
        f"gt={val_summary.gt_fallback_rate:.2%} | {val_summary.infer_ms_per_image:.2f} ms/img",
        flush=True,
    )

    if args.eval_frozen_test_masks:
        test_summary, _test_per_cls = evaluate_segmentation_split(
            best_model,
            labels_df,
            split="test",
            allow_test_eval=True,
            raw_dir=RAW_DATA_DIR,
            batch_size=max(args.batch_size, 32),
            num_workers=args.num_workers,
            threshold=cfg.threshold,
            seed=args.seed,
        )
        rows.append(asdict(test_summary))
        print(
            f"[MiniUNet][test - frozen masks only] Dice={test_summary.mean_dice:.4f} "
            f"(median {test_summary.median_dice:.4f}) | IoU={test_summary.mean_iou:.4f} | "
            f"fallback_pred={test_summary.pred_fallback_rate:.2%} vs gt={test_summary.gt_fallback_rate:.2%}",
            flush=True,
        )

    save_csv_atomically(pd.DataFrame(rows), args.metrics_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

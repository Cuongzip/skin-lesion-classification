"""Three-mode ROI classification evaluation (Full Image, GT-mask ROI, and Mini U-Net ROI)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch import Tensor, nn

from src.config import (
    CLASS_TO_IDX,
    DEFAULT_SEED,
    MODELS_DIR,
    RAW_DATA_DIR,
    TABLES_DIR,
)
from src.data.dataset import ISICDataset
from src.evaluation.audits import raw_audit as _raw_audit
from src.evaluation.calibration import (
    apply_temperature_scaling,
    compute_calibration_metrics,
    load_calibration_temp_json,
    load_h4_logits_npz,
)
from src.evaluation.metrics import (
    build_malignant_targets,
    compute_multiclass_summary,
    compute_referral_metrics,
    compute_referral_probabilities,
)
from src.evaluation.thresholding import load_referral_config
from src.features.metadata import MetadataPreprocessor
from src.features.roi_crop import RoiCropConfig, crop_lesion_roi_with_info
from src.io_utils import save_csv_atomically
from src.models.segmentation.unet_core import (
    DEFAULT_SEG_THRESHOLD,
    LesionSegmentationDataset,
    build_seg_dataloader,
    compute_bbox_iou,
    normalize_binary_mask,
)
from src.training.trainer import compute_val_metrics_from_logits, load_model_from_checkpoint
from src.utils import resolve_relative_path, seed_everything

DEFAULT_ROI_THREE_MODES_TEST_PATH: Final[Path] = TABLES_DIR / "w5_1_roi_3modes_test.csv"


@dataclass(frozen=True)
class RoiThreeModesResult:
    """Validation comparison across full-image, GT-mask ROI, and Mini U-Net ROI modes."""

    summary_df: pd.DataFrame
    mean_bbox_iou: float
    median_bbox_iou: float
    gt_fallback_count: int
    pred_fallback_count: int
    n_val_samples: int


@dataclass(frozen=True)
class RoiThreeModesTestResult:
    """Locked test comparison across full-image, GT-mask ROI, and Mini U-Net ROI modes."""

    summary_df: pd.DataFrame
    mean_bbox_iou: float
    median_bbox_iou: float
    gt_fallback_count: int
    pred_fallback_count: int
    n_test_samples: int
    full_logits_max_diff: float
    output_csv: Path | None


def evaluate_roi_three_modes_val(
    unet_model: nn.Module,
    classifier_checkpoint: Path,
    labels_df: pd.DataFrame,
    *,
    raw_dir: Path = RAW_DATA_DIR,
    roi_config: RoiCropConfig | None = None,
    batch_size: int = 32,
    num_workers: int = 0,
    threshold: float = DEFAULT_SEG_THRESHOLD,
    device: torch.device | str | None = None,
    use_amp: bool = True,
    output_csv: Path | None = None,
    seed: int = DEFAULT_SEED,
) -> RoiThreeModesResult:
    """Compare full-image, GT-mask ROI, and Mini U-Net ROI classification on split == 'val'."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"threshold must lie in (0, 1), got {threshold}.")

    train_df = labels_df.loc[labels_df["split"] == "train"].reset_index(drop=True)
    val_df = labels_df.loc[labels_df["split"] == "val"].reset_index(drop=True)
    if train_df.empty or val_df.empty:
        raise ValueError("labels_df must contain non-empty 'train' and 'val' splits.")

    run_device = (
        torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    amp_on = use_amp and run_device.type == "cuda"
    cfg = roi_config or RoiCropConfig()

    clf, payload = load_model_from_checkpoint(classifier_checkpoint, device=run_device)
    is_multimodal = bool(payload.get("is_multimodal", False))
    backbone_name = str(payload["backbone_name"])

    x_val_meta: NDArray[np.float32] | None = None
    if is_multimodal:
        # Fit clinical preprocessor strictly on train rows to prevent validation leakage.
        cfg_meta = payload.get("config")
        include_interactions = (
            bool(cfg_meta.get("include_metadata_interactions", cfg_meta.get("include_interactions", True)))
            if isinstance(cfg_meta, dict)
            else True
        )
        prep_h3 = MetadataPreprocessor(include_interactions=include_interactions).fit(train_df)
        x_val_meta = prep_h3.transform(val_df)

    y_val = (
        val_df["label_idx"].to_numpy(dtype=np.int64)
        if "label_idx" in val_df.columns
        else val_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    )

    seg_val_ds = LesionSegmentationDataset(val_df, split="val", raw_dir=raw_dir, seed=seed)
    seg_val_loader = build_seg_dataloader(
        seg_val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        seed=seed,
    )

    was_training = unet_model.training
    unet_model = unet_model.to(run_device)
    unet_model.eval()
    pred_masks_val: dict[str, NDArray[np.uint8]] = {}
    seg_gpu_sec = 0.0

    try:
        with torch.inference_mode():
            warm_imgs = next(iter(seg_val_loader))["image"].to(run_device, non_blocking=True)
            with torch.amp.autocast(device_type=run_device.type, dtype=torch.float16, enabled=amp_on):
                _ = unet_model(warm_imgs)
            if run_device.type == "cuda":
                torch.cuda.synchronize()

            for batch in seg_val_loader:
                imgs_b = batch["image"].to(run_device, non_blocking=True)
                if run_device.type == "cuda":
                    torch.cuda.synchronize()
                t_s = time.perf_counter()
                with torch.amp.autocast(device_type=run_device.type, dtype=torch.float16, enabled=amp_on):
                    seg_logits: Tensor = unet_model(imgs_b)
                if run_device.type == "cuda":
                    torch.cuda.synchronize()
                seg_gpu_sec += time.perf_counter() - t_s

                probs_b = torch.sigmoid(seg_logits.float()).squeeze(1).cpu().numpy()
                masks_b = (probs_b >= threshold).astype(np.uint8)
                for img_id, mask_arr in zip(batch["image_id"], masks_b, strict=True):
                    pred_masks_val[str(img_id)] = mask_arr
    finally:
        if was_training:
            unet_model.train()

    seg_ms_per_img = (seg_gpu_sec * 1000.0) / len(val_df)

    # Cache val RGB/masks outside timed classification loop so I/O does not skew mode latency.
    val_rgb_cache: list[NDArray[np.uint8]] = []
    gt_mask_cache: list[NDArray[np.uint8]] = []
    bbox_ious: list[float] = []
    gt_fb_count = 0
    pred_fb_count = 0
    for row in val_df.itertuples(index=False):
        rgb_path = resolve_relative_path(str(row.image_path), root=raw_dir)
        mask_path = resolve_relative_path(str(row.mask_path), root=raw_dir)
        with Image.open(rgb_path) as im_rgb, Image.open(mask_path) as im_mask:
            rgb = np.ascontiguousarray(np.asarray(im_rgb.convert("RGB"), dtype=np.uint8))
            gt_bin = normalize_binary_mask(np.asarray(im_mask.convert("L")))
        val_rgb_cache.append(rgb)
        gt_mask_cache.append(gt_bin)

        gt_roi = crop_lesion_roi_with_info(rgb, gt_bin, config=cfg)
        pred_roi = crop_lesion_roi_with_info(rgb, pred_masks_val[str(row.image)], config=cfg)
        gt_fb_count += int(gt_roi.used_fallback)
        pred_fb_count += int(pred_roi.used_fallback)
        bbox_ious.append(compute_bbox_iou(gt_roi.bbox, pred_roi.bbox))

    ds_base = ISICDataset(
        val_df,
        split="val",
        raw_dir=raw_dir,
        backbone_name=backbone_name,
        aug_level="none",
        metadata_features=x_val_meta,
        seed=seed,
    )
    warm_n = min(batch_size, len(val_rgb_cache))
    with torch.inference_mode():
        warm_t = torch.stack([ds_base.transform(image=val_rgb_cache[i])["image"] for i in range(warm_n)], dim=0).to(
            run_device
        )
        with torch.amp.autocast(device_type=run_device.type, dtype=torch.float16, enabled=amp_on):
            if is_multimodal and x_val_meta is not None:
                warm_m = torch.from_numpy(x_val_meta[:warm_n]).to(run_device)
                _ = clf(warm_t, warm_m)
            else:
                _ = clf(warm_t)
        if run_device.type == "cuda":
            torch.cuda.synchronize()

    def _run_timed_mode(masks_list: list[NDArray[np.uint8]] | None) -> tuple[dict[str, float], float]:
        chunks: list[NDArray[np.float32]] = []
        batch_imgs: list[Tensor] = []
        batch_metas: list[Tensor] = []
        if run_device.type == "cuda":
            torch.cuda.synchronize()
        t_start = time.perf_counter()
        with torch.inference_mode():
            for idx, rgb in enumerate(val_rgb_cache):
                img_in = (
                    crop_lesion_roi_with_info(rgb, masks_list[idx], config=cfg).image if masks_list is not None else rgb
                )
                batch_imgs.append(ds_base.transform(image=img_in)["image"])
                if is_multimodal and x_val_meta is not None:
                    batch_metas.append(torch.from_numpy(x_val_meta[idx]))
                if len(batch_imgs) == batch_size or idx == len(val_rgb_cache) - 1:
                    imgs_b = torch.stack(batch_imgs, dim=0).to(run_device, non_blocking=True)
                    with torch.amp.autocast(device_type=run_device.type, dtype=torch.float16, enabled=amp_on):
                        if is_multimodal and x_val_meta is not None:
                            metas_b = torch.stack(batch_metas, dim=0).to(run_device, non_blocking=True)
                            logits = clf(imgs_b, metas_b)
                        else:
                            logits = clf(imgs_b)
                    chunks.append(logits.float().cpu().numpy().astype(np.float32))
                    batch_imgs.clear()
                    batch_metas.clear()
        if run_device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0 / len(val_rgb_cache)
        metrics = compute_val_metrics_from_logits(y_val, np.concatenate(chunks, axis=0))
        return metrics, elapsed_ms

    pred_mask_list = [pred_masks_val[str(img_id)] for img_id in val_df["image"].astype(str)]
    m_full, ms_full = _run_timed_mode(None)
    m_gt_roi, ms_gt = _run_timed_mode(gt_mask_cache)
    m_unet_roi, ms_unet_crop_clf = _run_timed_mode(pred_mask_list)
    ms_unet_total = ms_unet_crop_clf + seg_ms_per_img

    mean_bbox_iou = float(np.mean(bbox_ious))
    median_bbox_iou = float(np.median(bbox_ious))
    summary_df = pd.DataFrame(
        [
            {
                "mode": "1. Không cắt (Full Image 224x224)",
                "requires_gt_mask": False,
                "fallback_rate_pct": 0.0,
                "roi_bbox_iou_vs_gt": np.nan,
                "val_bal_acc": round(m_full["val_bal_acc"], 4),
                "val_macro_f1": round(m_full["val_macro_f1"], 4),
                "val_mel_recall": round(m_full["val_mel_recall"], 4),
                "val_malignant_auc": round(m_full["val_malignant_auc"], 4),
                "val_accuracy": round(m_full["val_accuracy"], 4),
                "infer_ms_per_img": round(ms_full, 2),
            },
            {
                "mode": "2. Cắt ROI từ mặt nạ gốc (GT Mask)",
                "requires_gt_mask": True,
                "fallback_rate_pct": round(100.0 * gt_fb_count / len(val_df), 2),
                "roi_bbox_iou_vs_gt": 1.0000,
                "val_bal_acc": round(m_gt_roi["val_bal_acc"], 4),
                "val_macro_f1": round(m_gt_roi["val_macro_f1"], 4),
                "val_mel_recall": round(m_gt_roi["val_mel_recall"], 4),
                "val_malignant_auc": round(m_gt_roi["val_malignant_auc"], 4),
                "val_accuracy": round(m_gt_roi["val_accuracy"], 4),
                "infer_ms_per_img": round(ms_gt, 2),
            },
            {
                "mode": "3. Cắt ROI tự động Mini U-Net (+15% biên)",
                "requires_gt_mask": False,
                "fallback_rate_pct": round(100.0 * pred_fb_count / len(val_df), 2),
                "roi_bbox_iou_vs_gt": round(mean_bbox_iou, 4),
                "val_bal_acc": round(m_unet_roi["val_bal_acc"], 4),
                "val_macro_f1": round(m_unet_roi["val_macro_f1"], 4),
                "val_mel_recall": round(m_unet_roi["val_mel_recall"], 4),
                "val_malignant_auc": round(m_unet_roi["val_malignant_auc"], 4),
                "val_accuracy": round(m_unet_roi["val_accuracy"], 4),
                "infer_ms_per_img": round(ms_unet_total, 2),
            },
        ]
    )

    if output_csv is not None:
        save_csv_atomically(summary_df, output_csv)

    return RoiThreeModesResult(
        summary_df=summary_df,
        mean_bbox_iou=mean_bbox_iou,
        median_bbox_iou=median_bbox_iou,
        gt_fallback_count=gt_fb_count,
        pred_fallback_count=pred_fb_count,
        n_val_samples=len(val_df),
    )


def evaluate_roi_three_modes_locked_test(
    unet_model: nn.Module,
    labels_df: pd.DataFrame,
    *,
    allow_test_eval: bool = False,
    raw_dir: Path = RAW_DATA_DIR,
    test_logits_path: Path = MODELS_DIR / "test_logits.npz",
    calibration_temp_path: Path = MODELS_DIR / "calibration_temp.json",
    referral_config_path: Path = MODELS_DIR / "referral_config.json",
    metadata_preprocessor_path: Path = MODELS_DIR / "metadata_preprocessor.joblib",
    roi_config: RoiCropConfig | None = None,
    batch_size: int = 32,
    num_workers: int = 0,
    threshold: float = DEFAULT_SEG_THRESHOLD,
    parity_check_samples: int = 8,
    # Allow ~1e-2 drift when comparing CPU fp32 live inference against CUDA AMP fp16 test_logits.npz.
    parity_atol: float = 2e-2,
    device: torch.device | str | None = None,
    use_amp: bool = True,
    output_csv: Path | None = DEFAULT_ROI_THREE_MODES_TEST_PATH,
    seed: int = DEFAULT_SEED,
) -> RoiThreeModesTestResult:
    """Compare full-image, GT-mask ROI, and Mini U-Net ROI modes on the locked test split."""
    if not allow_test_eval:
        raise ValueError(
            "Evaluating 3-mode ROI on split == 'test' requires explicit allow_test_eval=True "
            "after freezing Mini U-Net and the locked ensemble."
        )
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"threshold must lie in (0, 1), got {threshold}.")

    seed_everything(seed)
    test_df = labels_df.loc[labels_df["split"] == "test"].reset_index(drop=True)
    if test_df.empty:
        raise ValueError("labels_df must contain a non-empty 'test' split.")

    ref_cfg = load_referral_config(referral_config_path)
    tau_star = float(ref_cfg["tau_star"])
    cal_cfg = load_calibration_temp_json(calibration_temp_path)
    temperature = float(cal_cfg["temperature"])
    if not np.isclose(temperature, float(ref_cfg["temperature"]), rtol=1e-4, atol=1e-5):
        raise ValueError(
            f"Temperature mismatch between {calibration_temp_path} ({temperature}) "
            f"and {referral_config_path} ({ref_cfg['temperature']})."
        )

    expected_test_ids = test_df["image"].astype(str).str.strip().to_numpy(dtype=str)
    y_test = test_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    test_npz = load_h4_logits_npz(
        test_logits_path,
        expected_image_ids=expected_test_ids,
        expected_labels=y_test,
    )
    if not np.isclose(float(test_npz["temperature"]), temperature, rtol=1e-4, atol=1e-5):
        raise ValueError(
            f"Temperature mismatch between {calibration_temp_path} ({temperature}) "
            f"and {test_logits_path} ({test_npz['temperature']})."
        )
    full_logits = np.asarray(test_npz["logits"], dtype=np.float32)

    run_device = (
        torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    amp_on = use_amp and run_device.type == "cuda"
    cfg = roi_config or RoiCropConfig()

    seg_test_ds = LesionSegmentationDataset(test_df, split="test", raw_dir=raw_dir, seed=seed)
    seg_test_loader = build_seg_dataloader(
        seg_test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        seed=seed,
    )

    was_training = unet_model.training
    unet_model = unet_model.to(run_device)
    unet_model.eval()
    pred_masks_test: dict[str, NDArray[np.uint8]] = {}
    seg_sec = 0.0
    try:
        with torch.inference_mode():
            for batch in seg_test_loader:
                imgs_b = batch["image"].to(run_device, non_blocking=True)
                if run_device.type == "cuda":
                    torch.cuda.synchronize()
                t_s = time.perf_counter()
                with torch.amp.autocast(device_type=run_device.type, dtype=torch.float16, enabled=amp_on):
                    seg_logits: Tensor = unet_model(imgs_b)
                if run_device.type == "cuda":
                    torch.cuda.synchronize()
                seg_sec += time.perf_counter() - t_s

                probs_b = torch.sigmoid(seg_logits.float()).squeeze(1).cpu().numpy()
                masks_b = (probs_b >= threshold).astype(np.uint8)
                for img_id, mask_arr in zip(batch["image_id"], masks_b, strict=True):
                    pred_masks_test[str(img_id)] = mask_arr
    finally:
        if was_training:
            unet_model.train()

    seg_ms_per_img = (seg_sec * 1000.0) / len(test_df)

    test_rgb_cache: list[NDArray[np.uint8]] = []
    gt_roi_images: list[NDArray[np.uint8]] = []
    unet_roi_images: list[NDArray[np.uint8]] = []
    bbox_ious: list[float] = []
    gt_fb_count = 0
    pred_fb_count = 0
    gt_crop_sec = 0.0
    unet_crop_sec = 0.0

    for row in test_df.itertuples(index=False):
        rgb_path = resolve_relative_path(str(row.image_path), root=raw_dir)
        mask_path = resolve_relative_path(str(row.mask_path), root=raw_dir)
        with Image.open(rgb_path) as im_rgb, Image.open(mask_path) as im_mask:
            rgb = np.ascontiguousarray(np.asarray(im_rgb.convert("RGB"), dtype=np.uint8))
            gt_bin = normalize_binary_mask(np.asarray(im_mask.convert("L")))
        test_rgb_cache.append(rgb)

        t_gc = time.perf_counter()
        gt_roi = crop_lesion_roi_with_info(rgb, gt_bin, config=cfg)
        gt_crop_sec += time.perf_counter() - t_gc

        t_uc = time.perf_counter()
        pred_roi = crop_lesion_roi_with_info(rgb, pred_masks_test[str(row.image)], config=cfg)
        unet_crop_sec += time.perf_counter() - t_uc

        gt_roi_images.append(gt_roi.image)
        unet_roi_images.append(pred_roi.image)
        gt_fb_count += int(gt_roi.used_fallback)
        pred_fb_count += int(pred_roi.used_fallback)
        bbox_ious.append(compute_bbox_iou(gt_roi.bbox, pred_roi.bbox))

    # Verify live ensemble parity against locked test_logits.npz on the first N test images.
    k_parity = min(max(int(parity_check_samples), 0), len(test_df))
    full_logits_max_diff = 0.0
    if k_parity > 0:
        parity_logits = _raw_audit.predict_locked_ensemble_on_rgb_list(
            test_rgb_cache[:k_parity],
            test_df.iloc[:k_parity].reset_index(drop=True),
            calibration_temp_path=calibration_temp_path,
            metadata_preprocessor_path=metadata_preprocessor_path,
            batch_size=min(batch_size, k_parity),
            device=run_device,
        )
        full_logits_max_diff = float(np.max(np.abs(parity_logits - full_logits[:k_parity])))
        if full_logits_max_diff >= parity_atol:
            raise ValueError(
                f"Live full-image ensemble logits diverged from {test_logits_path.name} on first {k_parity} "
                f"test images (max_diff={full_logits_max_diff:.6f} >= {parity_atol})."
            )
        print(
            f"[MiniUNet][3-mode ROI test] Parity verified on {k_parity} images (max_diff={full_logits_max_diff:.6f}).",
            flush=True,
        )

    print(f"[MiniUNet][3-mode ROI test] Running Mode 2 (GT Mask ROI) on {len(test_df)} images...", flush=True)
    t_gt = time.perf_counter()
    gt_logits = _raw_audit.predict_locked_ensemble_on_rgb_list(
        gt_roi_images,
        test_df,
        calibration_temp_path=calibration_temp_path,
        metadata_preprocessor_path=metadata_preprocessor_path,
        batch_size=batch_size,
        device=run_device,
    )
    ms_gt = ((time.perf_counter() - t_gt) + gt_crop_sec) * 1000.0 / len(test_df)
    print(f"[MiniUNet][3-mode ROI test] Mode 2 complete ({ms_gt:.1f} ms/img).", flush=True)

    print(f"[MiniUNet][3-mode ROI test] Running Mode 3 (Mini U-Net ROI) on {len(test_df)} images...", flush=True)
    t_un = time.perf_counter()
    unet_logits = _raw_audit.predict_locked_ensemble_on_rgb_list(
        unet_roi_images,
        test_df,
        calibration_temp_path=calibration_temp_path,
        metadata_preprocessor_path=metadata_preprocessor_path,
        batch_size=batch_size,
        device=run_device,
    )
    ms_unet = seg_ms_per_img + ((time.perf_counter() - t_un) + unet_crop_sec) * 1000.0 / len(test_df)
    print(f"[MiniUNet][3-mode ROI test] Mode 3 complete ({ms_unet:.1f} ms/img).", flush=True)

    mel_idx = CLASS_TO_IDX["MEL"]

    def _summarize_mode_logits(logits_arr: NDArray[np.float32]) -> dict[str, float]:
        probs = apply_temperature_scaling(logits_arr, temperature)
        y_pred = probs.argmax(axis=1).astype(np.int64)
        ms = compute_multiclass_summary(y_test, probs)
        rm = compute_referral_metrics(y_test, probs, tau_star)
        cm = compute_calibration_metrics(y_test, probs)
        mel_mask = y_test == mel_idx
        mel_recall = float(np.mean(y_pred[mel_mask] == mel_idx)) if mel_mask.any() else float("nan")
        y_mal = build_malignant_targets(y_test)
        p_mal = compute_referral_probabilities(probs)
        mal_auc = float(roc_auc_score(y_mal, p_mal)) if np.unique(y_mal).size == 2 else float("nan")
        return {
            "test_bal_acc": round(ms.balanced_accuracy, 6),
            "test_macro_f1": round(ms.macro_f1, 6),
            "test_mel_recall": round(mel_recall, 6),
            "test_malignant_auc": round(mal_auc, 6),
            "test_accuracy": round(ms.accuracy, 6),
            "test_mal_sens": round(rm.malignant_sensitivity, 6),
            "test_mel_sens": round(rm.mel_sensitivity, 6),
            "test_specificity": round(rm.specificity, 6),
            "test_referral_rate_pct": round(rm.referral_rate_pct, 4),
            "test_ece": round(cm.ece, 6),
        }

    m_full = _summarize_mode_logits(full_logits)
    m_gt = _summarize_mode_logits(gt_logits)
    m_unet = _summarize_mode_logits(unet_logits)

    mean_bbox_iou = float(np.mean(bbox_ious))
    median_bbox_iou = float(np.median(bbox_ious))
    summary_df = pd.DataFrame(
        [
            {
                "mode": "1. Không cắt (Full Image 224x224)",
                "requires_gt_mask": False,
                "fallback_rate_pct": 0.0,
                "roi_bbox_iou_vs_gt": np.nan,
                **m_full,
                # Mode 1 reuses locked test_logits.npz instead of timing a full 2,575-image pass.
                "infer_ms_per_img": np.nan,
            },
            {
                "mode": "2. Cắt ROI từ mặt nạ gốc (GT Mask)",
                "requires_gt_mask": True,
                "fallback_rate_pct": round(100.0 * gt_fb_count / len(test_df), 2),
                "roi_bbox_iou_vs_gt": 1.0000,
                **m_gt,
                "infer_ms_per_img": round(ms_gt, 2),
            },
            {
                "mode": "3. Cắt ROI tự động Mini U-Net (+15% biên)",
                "requires_gt_mask": False,
                "fallback_rate_pct": round(100.0 * pred_fb_count / len(test_df), 2),
                "roi_bbox_iou_vs_gt": round(mean_bbox_iou, 4),
                **m_unet,
                "infer_ms_per_img": round(ms_unet, 2),
            },
        ]
    )

    saved_csv: Path | None = None
    if output_csv is not None:
        saved_csv = save_csv_atomically(summary_df, output_csv)

    return RoiThreeModesTestResult(
        summary_df=summary_df,
        mean_bbox_iou=mean_bbox_iou,
        median_bbox_iou=median_bbox_iou,
        gt_fallback_count=gt_fb_count,
        pred_fallback_count=pred_fb_count,
        n_test_samples=len(test_df),
        full_logits_max_diff=full_logits_max_diff,
        output_csv=saved_csv,
    )

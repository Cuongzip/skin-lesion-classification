"""Extension 2 paired audit on 300-500 raw unprocessed ISIC/HAM test images."""

from __future__ import annotations

import argparse
import io
import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy import stats
from torch import Tensor

from src.config import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    DATA_DIR,
    DEFAULT_SEED,
    EXPECTED_SPLIT_COUNTS,
    FIGURES_DIR,
    IMAGE_SIZE,
    LABELS_CSV_PATH,
    MODELS_DIR,
    RAW_DATA_DIR,
    REFERRAL_CLASSES,
    TABLES_DIR,
)
from src.data.dataset import build_transforms
from src.data.eda import infer_hospital_source
from src.data.leakage_check import load_verified_labels, verify_zero_leakage
from src.evaluation.bootstrap import build_cluster_ids_from_df
from src.evaluation.calibration import (
    DEFAULT_CALIBRATION_TEMP_PATH,
    apply_symmetric_tta_views,
    apply_temperature_scaling,
    combine_model_logits,
    compute_calibration_metrics,
    load_calibration_temp_json,
    load_h4_logits_npz,
)
from src.evaluation.error_analysis.image_artifacts import (
    compute_gradcam_lesion_overlap,
    compute_image_artifact_cues,
    resolve_raw_asset_path,
    sanitize_evaluation_lesion_mask,
)
from src.evaluation.evaluate_test import DEFAULT_TEST_LOGITS_PATH
from src.evaluation.gradcam import compute_gradcam_for_rgb
from src.evaluation.metrics import (
    compute_multiclass_summary,
    compute_referral_metrics,
    compute_referral_probabilities,
)
from src.evaluation.thresholding import (
    DEFAULT_REFERRAL_CONFIG_PATH,
    load_referral_config,
)
from src.features.metadata import DEFAULT_PREPROCESSOR_PATH, MetadataPreprocessor
from src.io_utils import save_csv_atomically
from src.notebook_style import OKABE_ITO_PALETTE, apply_publication_style
from src.training.trainer import load_model_from_checkpoint
from src.utils import ensure_dir, format_display_path, get_logger, resolve_relative_path, seed_everything

logger = get_logger("src.evaluation.raw_audit")

DEFAULT_RAW_UNPROCESSED_DIR: Final[Path] = DATA_DIR / "raw_unprocessed_test"
DEFAULT_RAW_VS_PREPROCESSED_CSV: Final[Path] = TABLES_DIR / "raw_vs_preprocessed_test.csv"
DEFAULT_RAW_FLIPS_CSV: Final[Path] = TABLES_DIR / "raw_vs_preprocessed_flips.csv"
DEFAULT_RAW_METRICS_FIG_PATH: Final[Path] = FIGURES_DIR / "raw_vs_preprocessed_metrics.png"
DEFAULT_RAW_FLIPS_FIG_PATH: Final[Path] = FIGURES_DIR / "raw_vs_preprocessed_flips_5pairs.png"
DEFAULT_RAW_AUDIT_SAMPLE_SIZE: Final[int] = 360
MIN_RAW_AUDIT_IMAGES: Final[int] = 300
MAX_RAW_AUDIT_IMAGES: Final[int] = 500
ISIC_API_V2_IMAGE_URL: Final[str] = "https://api.isic-archive.com/api/v2/images/{isic_id}/"
USER_AGENT: Final[str] = "ML13-SkinLesion-RawTestAudit/1.0"


@dataclass(frozen=True)
class RawAuditReport:
    """Paired raw-vs-preprocessed test evaluation outputs and artifact paths."""

    n_paired_images: int
    n_paired_lesions: int
    summary_df: pd.DataFrame
    flips_df: pd.DataFrame
    manifest_df: pd.DataFrame
    max_live_pre_logit_diff: float
    output_paths: dict[str, Path]
    runtime_sec: float


def strip_downsampled_suffix(image_id: str) -> str:
    """Strip the Kaggle '_downsampled' suffix so ISIC Archive API v2 image lookups resolve cleanly."""
    cleaned = str(image_id).strip()
    if cleaned.endswith("_downsampled"):
        return cleaned[: -len("_downsampled")]
    return cleaned


def _assert_zero_train_val_overlap(labels_df: pd.DataFrame, selected_df: pd.DataFrame) -> None:
    """Enforce zero image or non-null lesion overlap between Extension 2 subset and train/val."""
    non_test = labels_df.loc[labels_df["split"].isin(["train", "val"])]
    non_test_images = set(non_test["image"].astype(str).str.strip())
    selected_images = set(selected_df["image"].astype(str).str.strip())
    if not selected_images.isdisjoint(non_test_images):
        overlap = sorted(selected_images & non_test_images)[:5]
        raise ValueError(f"Extension 2 subset overlaps train/val image IDs: {overlap}")

    if "lesion_id" in non_test.columns and "lesion_id" in selected_df.columns:
        non_test_lesions = set(non_test["lesion_id"].dropna().astype(str).str.strip())
        sel_lesions = set(selected_df["lesion_id"].dropna().astype(str).str.strip())
        if not sel_lesions.isdisjoint(non_test_lesions):
            overlap_l = sorted(sel_lesions & non_test_lesions)[:5]
            raise ValueError(f"Extension 2 subset overlaps train/val lesion_id values: {overlap_l}")


def select_stratified_test_subset(
    labels_df: pd.DataFrame,
    *,
    n_samples: int = DEFAULT_RAW_AUDIT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    min_per_class: int = 8,
    expected_splits: Mapping[str, int] | None = EXPECTED_SPLIT_COUNTS,
) -> pd.DataFrame:
    """Select a deterministic stratified subset strictly from split == 'test' with zero train/val leakage."""
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}.")
    if min_per_class < 1:
        raise ValueError(f"min_per_class must be >= 1, got {min_per_class}.")

    verify_zero_leakage(labels_df, expected_splits=expected_splits)
    test_df = labels_df.loc[labels_df["split"] == "test"].reset_index(drop=True)
    if test_df.empty:
        raise ValueError("labels_df contains no rows with split == 'test'.")
    if n_samples > len(test_df):
        raise ValueError(f"Requested n_samples={n_samples} exceeds test split size {len(test_df)}.")

    class_counts = {cls: int((test_df["label"] == cls).sum()) for cls in CLASS_NAMES if (test_df["label"] == cls).any()}
    base_alloc = {cls: min(min_per_class, cnt) for cls, cnt in class_counts.items()}
    base_total = sum(base_alloc.values())
    if base_total > n_samples:
        raise ValueError(f"min_per_class allocation ({base_total}) exceeds n_samples ({n_samples}).")

    remaining = n_samples - base_total
    capacities = {cls: class_counts[cls] - base_alloc[cls] for cls in class_counts}
    total_cap = sum(capacities.values())

    final_alloc = dict(base_alloc)
    if remaining > 0 and total_cap > 0:
        exact_shares = {cls: remaining * (capacities[cls] / total_cap) for cls in class_counts}
        floored = {cls: min(capacities[cls], int(np.floor(exact_shares[cls]))) for cls in class_counts}
        for cls, add_cnt in floored.items():
            final_alloc[cls] += add_cnt
        leftover = n_samples - sum(final_alloc.values())
        if leftover > 0:
            order = sorted(
                class_counts,
                key=lambda c: (-(exact_shares[c] - np.floor(exact_shares[c])), c),
            )
            for cls in order:
                if leftover <= 0:
                    break
                if final_alloc[cls] < class_counts[cls]:
                    final_alloc[cls] += 1
                    leftover -= 1

    rng = np.random.default_rng(seed)
    chosen_indices: list[int] = []
    for cls in CLASS_NAMES:
        take = final_alloc.get(cls, 0)
        if take <= 0:
            continue
        cls_indices = test_df.index[test_df["label"] == cls].to_numpy(dtype=np.int64)
        picked = rng.choice(cls_indices, size=take, replace=False)
        chosen_indices.extend(int(i) for i in picked)

    chosen_indices.sort()
    selected = test_df.iloc[chosen_indices].reset_index(drop=True)
    _assert_zero_train_val_overlap(labels_df, selected)
    return selected


def center_crop_and_resize_raw(
    image_rgb: NDArray[np.uint8],
    output_size: tuple[int, int] = IMAGE_SIZE,
) -> NDArray[np.uint8]:
    """Apply square center-crop and bilinear/area resize only (no color constancy, CLAHE, or hair removal)."""
    if (
        not isinstance(image_rgb, np.ndarray)
        or image_rgb.ndim != 3
        or image_rgb.shape[2] != 3
        or image_rgb.dtype != np.uint8
    ):
        raise ValueError("image_rgb must be a 3D uint8 RGB array of shape (H, W, 3).")

    h, w = image_rgb.shape[:2]
    side = min(h, w)
    top = (h - side) // 2
    left = (w - side) // 2
    cropped = image_rgb[top : top + side, left : left + side]

    target_h, target_w = int(output_size[0]), int(output_size[1])
    if cropped.shape[0] == target_h and cropped.shape[1] == target_w:
        return np.ascontiguousarray(cropped.copy(), dtype=np.uint8)
    interp = cv2.INTER_AREA if (cropped.shape[0] > target_h or cropped.shape[1] > target_w) else cv2.INTER_LINEAR
    resized = cv2.resize(cropped, (target_w, target_h), interpolation=interp)
    return np.ascontiguousarray(resized, dtype=np.uint8)


def _fetch_bytes(url: str, *, timeout_sec: float, max_retries: int) -> bytes:
    """Download URL bytes with polite User-Agent and exponential retry backoff."""
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                return cast(bytes, resp.read())
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code == 404:
                raise
            time.sleep(0.5 * (2**attempt))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            time.sleep(0.5 * (2**attempt))
    assert last_err is not None
    raise last_err


def _fetch_single_isic_raw_image(
    row: Mapping[str, Any],
    *,
    output_dir: Path,
    timeout_sec: float,
    max_retries: int,
) -> dict[str, Any] | None:
    """Fetch and validate one original unprocessed image from ISIC Archive API v2."""
    image_id = str(row["image"]).strip()
    api_id = strip_downsampled_suffix(image_id)
    dest_path = output_dir / f"{image_id}.jpg"

    if dest_path.is_file() and dest_path.stat().st_size > 0:
        try:
            with Image.open(dest_path) as existing:
                w, h = existing.size
            if w > 0 and h > 0:
                return {
                    "image": image_id,
                    "api_isic_id": api_id,
                    "label": str(row["label"]),
                    "lesion_id": "" if pd.isna(row["lesion_id"]) else str(row["lesion_id"]),
                    "raw_filename": dest_path.name,
                    "orig_width": int(w),
                    "orig_height": int(h),
                    "api_url": ISIC_API_V2_IMAGE_URL.format(isic_id=api_id),
                }
        except (OSError, UnidentifiedImageError):
            dest_path.unlink(missing_ok=True)

    meta_url = ISIC_API_V2_IMAGE_URL.format(isic_id=api_id)
    try:
        meta_raw = _fetch_bytes(meta_url, timeout_sec=timeout_sec, max_retries=max_retries)
        payload = json.loads(meta_raw.decode("utf-8"))
        file_url = str(payload["files"]["full"]["url"])
        img_bytes = _fetch_bytes(file_url, timeout_sec=timeout_sec, max_retries=max_retries)
        with Image.open(io.BytesIO(img_bytes)) as img_handle:
            rgb_img = ImageOps.exif_transpose(img_handle).convert("RGB")
            w, h = rgb_img.size
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    dir=output_dir,
                    prefix=f".{image_id}.",
                    suffix=".jpg.tmp",
                    delete=False,
                ) as tmp_handle:
                    tmp_path = Path(tmp_handle.name)
                rgb_img.save(tmp_path, format="JPEG", quality=95)
                os.replace(tmp_path, dest_path)
            except Exception:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
                raise
        return {
            "image": image_id,
            "api_isic_id": api_id,
            "label": str(row["label"]),
            "lesion_id": "" if pd.isna(row["lesion_id"]) else str(row["lesion_id"]),
            "raw_filename": dest_path.name,
            "orig_width": int(w),
            "orig_height": int(h),
            "api_url": meta_url,
        }
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        KeyError,
        ValueError,
        OSError,
        UnidentifiedImageError,
    ) as exc:
        logger.warning("Failed to fetch raw image %s (api_id=%s): %s", image_id, api_id, exc)
        return None


def download_raw_unprocessed_test_images(
    labels_df: pd.DataFrame,
    *,
    output_dir: Path = DEFAULT_RAW_UNPROCESSED_DIR,
    n_samples: int = DEFAULT_RAW_AUDIT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    max_workers: int = 8,
    timeout_sec: float = 20.0,
    max_retries: int = 3,
    expected_splits: Mapping[str, int] | None = EXPECTED_SPLIT_COUNTS,
) -> pd.DataFrame:
    """Download a deterministic stratified sample of 300-500 raw ISIC test images without train/val overlap."""
    target_dir = Path(output_dir)
    ensure_dir(target_dir)
    manifest_path = target_dir / "manifest.csv"

    if manifest_path.is_file():
        existing_manifest = pd.read_csv(manifest_path)
        if len(existing_manifest) >= min(n_samples, MIN_RAW_AUDIT_IMAGES):
            valid_files = all((target_dir / str(fname)).is_file() for fname in existing_manifest["raw_filename"])
            if valid_files:
                test_lookup = labels_df.loc[labels_df["split"] == "test"]
                matched = test_lookup.loc[test_lookup["image"].isin(existing_manifest["image"])]
                if len(matched) == len(existing_manifest):
                    _assert_zero_train_val_overlap(labels_df, matched)
                    return existing_manifest

    selected_df = select_stratified_test_subset(
        labels_df, n_samples=n_samples, seed=seed, expected_splits=expected_splits
    )
    primary_records = selected_df.to_dict(orient="records")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(
            executor.map(
                lambda r: _fetch_single_isic_raw_image(
                    r, output_dir=target_dir, timeout_sec=timeout_sec, max_retries=max_retries
                ),
                primary_records,
            )
        )

    manifest_rows = [res for res in results if res is not None]
    fetched_ids = {row["image"] for row in manifest_rows}

    # Backfill any individual HTTP failures from deterministic same-class test replacements.
    missing_rows = [r for r in primary_records if str(r["image"]).strip() not in fetched_ids]
    if missing_rows:
        test_df = labels_df.loc[labels_df["split"] == "test"].reset_index(drop=True)
        rng = np.random.default_rng(seed + 101)
        for missing_row in missing_rows:
            cls = str(missing_row["label"])
            pool = test_df.loc[(test_df["label"] == cls) & (~test_df["image"].isin(fetched_ids))]
            if pool.empty:
                continue
            perm = rng.permutation(len(pool))
            for idx_pos in perm[:5]:
                cand = pool.iloc[int(idx_pos)].to_dict()
                res = _fetch_single_isic_raw_image(
                    cand, output_dir=target_dir, timeout_sec=timeout_sec, max_retries=max_retries
                )
                if res is not None:
                    manifest_rows.append(res)
                    fetched_ids.add(res["image"])
                    break

    manifest_df = pd.DataFrame(manifest_rows).sort_values("image").reset_index(drop=True)
    if len(manifest_df) < MIN_RAW_AUDIT_IMAGES:
        raise RuntimeError(
            f"Fetched only {len(manifest_df)} raw test images; Extension 2 requires >= {MIN_RAW_AUDIT_IMAGES}."
        )
    test_matched = labels_df.loc[labels_df["image"].isin(manifest_df["image"])]
    _assert_zero_train_val_overlap(labels_df, test_matched)
    save_csv_atomically(manifest_df, manifest_path)
    return manifest_df


@torch.inference_mode()
def predict_locked_ensemble_on_rgb_list(
    images_rgb: Sequence[NDArray[np.uint8]],
    meta_df: pd.DataFrame,
    *,
    calibration_temp_path: Path = DEFAULT_CALIBRATION_TEMP_PATH,
    metadata_preprocessor_path: Path = DEFAULT_PREPROCESSOR_PATH,
    batch_size: int = 16,
    device: torch.device | str | None = None,
) -> NDArray[np.float32]:
    """Run the exact locked 4-model ensemble with 4x TTA on an aligned sequence of RGB images."""
    if len(images_rgb) != len(meta_df):
        raise ValueError(f"images_rgb length ({len(images_rgb)}) != meta_df rows ({len(meta_df)}).")
    if not images_rgb:
        raise ValueError("images_rgb cannot be empty.")

    run_device = (
        torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    cal_cfg = load_calibration_temp_json(calibration_temp_path)
    prep_h3 = MetadataPreprocessor.load(metadata_preprocessor_path)
    meta_matrix = prep_h3.transform(meta_df)
    use_tta = bool(cal_cfg.get("use_tta", True))

    raw_ckpts = [str(p) for p in cal_cfg["checkpoints"]]
    raw_weights = [float(w) for w in cal_cfg["weights"]]

    logits_per_model: list[NDArray[np.float32]] = []
    for rel_ckpt in raw_ckpts:
        ckpt_path = resolve_relative_path(rel_ckpt)
        model, payload = load_model_from_checkpoint(ckpt_path, device=run_device)
        backbone_name = str(payload["backbone_name"])
        is_multimodal = bool(payload.get("is_multimodal", False))
        val_transform = build_transforms(
            split="val", backbone_name=backbone_name, aug_level="none", image_size=IMAGE_SIZE
        )

        tensors = torch.stack([cast(Tensor, val_transform(image=img)["image"]) for img in images_rgb], dim=0)
        chunks: list[NDArray[np.float32]] = []
        for start in range(0, len(tensors), batch_size):
            end = min(start + batch_size, len(tensors))
            batch_img = tensors[start:end].to(run_device)
            batch_meta: Tensor | None = (
                torch.as_tensor(meta_matrix[start:end], dtype=torch.float32, device=run_device)
                if is_multimodal
                else None
            )
            views = apply_symmetric_tta_views(batch_img) if use_tta else (batch_img,)
            accum: Tensor | None = None
            for view in views:
                view_logits: Tensor = model(view, batch_meta) if is_multimodal else model(view)
                view_fp32 = view_logits.float()
                accum = view_fp32 if accum is None else (accum + view_fp32)
            assert accum is not None
            chunks.append((accum / float(len(views))).cpu().numpy().astype(np.float32))
        logits_per_model.append(np.concatenate(chunks, axis=0))

    return combine_model_logits(logits_per_model, weights=raw_weights)


def _exact_mcnemar_pvalue(a_correct: NDArray[np.bool_], b_correct: NDArray[np.bool_]) -> float:
    """Compute exact two-sided McNemar test p-value from discordant boolean outcomes."""
    n01 = int(np.sum(a_correct & (~b_correct)))
    n10 = int(np.sum((~a_correct) & b_correct))
    discordant = n01 + n10
    if discordant == 0:
        return 1.0
    return float(stats.binomtest(min(n01, n10), n=discordant, p=0.5).pvalue)


def compute_paired_raw_vs_preprocessed_summary(
    y_true: NDArray[np.int64],
    pre_probs: NDArray[np.float64],
    raw_probs: NDArray[np.float64],
    *,
    tau_star: float,
    cluster_ids: NDArray[np.str_],
) -> pd.DataFrame:
    """Summarize paired classification, referral, calibration, and agreement shifts."""
    pre_pred = pre_probs.argmax(axis=1).astype(np.int64)
    raw_pred = raw_probs.argmax(axis=1).astype(np.int64)
    pre_ref = compute_referral_probabilities(pre_probs) >= float(tau_star)
    raw_ref = compute_referral_probabilities(raw_probs) >= float(tau_star)
    true_ref = np.isin(y_true, [CLASS_TO_IDX[c] for c in REFERRAL_CLASSES])

    top1_agree = float(np.mean(pre_pred == raw_pred))
    top1_flips = int(np.sum(pre_pred != raw_pred))
    ref_agree = float(np.mean(pre_ref == raw_ref))
    ref_flips = int(np.sum(pre_ref != raw_ref))
    mcnemar_top1_p = _exact_mcnemar_pvalue(pre_pred == y_true, raw_pred == y_true)
    mcnemar_ref_p = _exact_mcnemar_pvalue(pre_ref == true_ref, raw_ref == true_ref)

    rows: list[dict[str, Any]] = []
    for variant, probs_arr in (("preprocessed_kaggle", pre_probs), ("raw_unprocessed", raw_probs)):
        mc = compute_multiclass_summary(y_true, probs_arr, cluster_ids=cluster_ids)
        cal = compute_calibration_metrics(y_true, probs_arr)
        ref = compute_referral_metrics(y_true, probs_arr, tau_star)
        rows.append(
            {
                "input_variant": variant,
                "n_images": int(len(y_true)),
                "n_lesions": int(mc.n_lesions if mc.n_lesions is not None else 0),
                "balanced_accuracy": round(mc.balanced_accuracy, 6),
                "macro_f1": round(mc.macro_f1, 6),
                "accuracy": round(mc.accuracy, 6),
                "mel_recall": round(cal.mel_recall, 6),
                "malignant_sensitivity": round(ref.malignant_sensitivity, 6),
                "mel_sensitivity": round(ref.mel_sensitivity, 6),
                "specificity": round(ref.specificity, 6),
                "referral_rate": round(ref.referral_rate, 6),
                "referral_rate_pct": round(ref.referral_rate_pct, 2),
                "referred_count": int(ref.referred_count),
                "referral_fraction": ref.referral_fraction,
                "ppv": round(ref.ppv, 6),
                "npv": round(ref.npv, 6),
                "ece": round(cal.ece, 6),
                "mce": round(cal.mce, 6),
                "nll": round(cal.nll, 6),
                "brier_score": round(cal.brier_score, 6),
                "top1_agreement_pct": round(100.0 * top1_agree, 2),
                "top1_flip_rate_pct": round(100.0 * (1.0 - top1_agree), 2),
                "top1_flip_count": top1_flips,
                "referral_agreement_pct": round(100.0 * ref_agree, 2),
                "referral_flip_rate_pct": round(100.0 * (1.0 - ref_agree), 2),
                "referral_flip_count": ref_flips,
                "mcnemar_top1_p": mcnemar_top1_p,
                "mcnemar_referral_p": mcnemar_ref_p,
            }
        )
    return pd.DataFrame(rows)


def _select_five_flip_pairs(
    paired_df: pd.DataFrame,
    pre_imgs: Sequence[NDArray[np.uint8]],
    raw_imgs: Sequence[NDArray[np.uint8]],
    gt_masks: Sequence[NDArray[np.uint8]],
    pre_probs: NDArray[np.float64],
    raw_probs: NDArray[np.float64],
    *,
    tau_star: float,
) -> pd.DataFrame:
    """Select 5 cluster-unique prediction-flip pairs illustrating clinical and artifact domain shift."""
    pre_pred = pre_probs.argmax(axis=1)
    raw_pred = raw_probs.argmax(axis=1)
    pre_s_ref = compute_referral_probabilities(pre_probs)
    raw_s_ref = compute_referral_probabilities(raw_probs)

    flip_indices = np.where(pre_pred != raw_pred)[0]
    if len(flip_indices) < 5:
        flip_indices = np.where((pre_pred != raw_pred) | ((pre_s_ref >= tau_star) != (raw_s_ref >= tau_star)))[0]

    candidates: list[dict[str, Any]] = []
    for idx in flip_indices:
        pos = int(idx)
        row = paired_df.iloc[pos]
        pre_mask = sanitize_evaluation_lesion_mask(pre_imgs[pos], gt_masks[pos])
        raw_mask = sanitize_evaluation_lesion_mask(raw_imgs[pos], pre_mask)
        pre_cues = compute_image_artifact_cues(pre_imgs[pos], pre_mask, sanitize_mask=False)
        raw_cues = compute_image_artifact_cues(raw_imgs[pos], raw_mask, sanitize_mask=False)
        true_lbl = str(row["label"])
        pre_lbl = CLASS_NAMES[int(pre_pred[int(idx)])]
        raw_lbl = CLASS_NAMES[int(raw_pred[int(idx)])]
        prob_shift = float(np.abs(pre_probs[int(idx)] - raw_probs[int(idx)]).max())
        hair_gain = float(raw_cues.hair_score - pre_cues.hair_score)
        candidates.append(
            {
                "row_pos": int(idx),
                "image": str(row["image"]),
                "cluster_id": str(row["cluster_id"]),
                "hospital_source": str(row["hospital_source"]),
                "true_label": true_lbl,
                "pre_pred": pre_lbl,
                "raw_pred": raw_lbl,
                "pre_p_pred": round(float(pre_probs[int(idx), pre_pred[int(idx)]]), 4),
                "raw_p_pred": round(float(raw_probs[int(idx), raw_pred[int(idx)]]), 4),
                "pre_s_refer": round(float(pre_s_ref[int(idx)]), 4),
                "raw_s_refer": round(float(raw_s_ref[int(idx)]), 4),
                "pre_refer": bool(pre_s_ref[int(idx)] >= tau_star),
                "raw_refer": bool(raw_s_ref[int(idx)] >= tau_star),
                "pre_hair_score": pre_cues.hair_score,
                "raw_hair_score": raw_cues.hair_score,
                "hair_gain": round(hair_gain, 6),
                "max_prob_shift": round(prob_shift, 4),
            }
        )

    cand_df = pd.DataFrame(candidates)
    if cand_df.empty:
        return cand_df

    chosen: list[dict[str, Any]] = []
    used_clusters: set[str] = set()
    used_images: set[str] = set()

    def _pick_first(subset: pd.DataFrame, reason_tag: str) -> None:
        if len(chosen) >= 5 or subset.empty:
            return
        for r in subset.itertuples(index=False):
            cid = str(r.cluster_id)
            img = str(r.image)
            if cid in used_clusters or img in used_images:
                continue
            used_clusters.add(cid)
            used_images.add(img)
            d = cast(dict[str, Any], r._asdict())
            d["flip_theme"] = reason_tag
            chosen.append(d)
            return

    _pick_first(
        cand_df.loc[
            cand_df["pre_refer"] & (~cand_df["raw_refer"]) & cand_df["true_label"].isin(REFERRAL_CLASSES)
        ].sort_values("max_prob_shift", ascending=False),
        "Ác tính bị tụt xuống dưới tau* trên ảnh thô",
    )
    _pick_first(
        cand_df.loc[(cand_df["true_label"] == "MEL") & (cand_df["pre_pred"] != cand_df["raw_pred"])].sort_values(
            "max_prob_shift", ascending=False
        ),
        "Đảo nhãn MEL giữa ảnh tiền xử lý và ảnh thô",
    )
    _pick_first(cand_df.sort_values("hair_gain", ascending=False), "Lông/nhiễu ảnh thô chưa xóa DullRazor")
    _pick_first(
        cand_df.loc[cand_df["true_label"].isin(["VASC", "BCC", "AK"])].sort_values("max_prob_shift", ascending=False),
        "Dịch chuyển sắc độ mạch máu / sắc tố (BCC/VASC/AK)",
    )
    _pick_first(
        cand_df.loc[
            (~cand_df["pre_refer"]) & cand_df["raw_refer"] & (~cand_df["true_label"].isin(REFERRAL_CLASSES))
        ].sort_values("max_prob_shift", ascending=False),
        "Lành tính vượt ngưỡng tau* trên ảnh thô",
    )
    _pick_first(
        cand_df.loc[(~cand_df["pre_refer"]) & cand_df["raw_refer"]].sort_values("max_prob_shift", ascending=False),
        "Đảo quyết định sang chuyển khám trên ảnh thô",
    )

    for r in cand_df.sort_values("max_prob_shift", ascending=False).itertuples(index=False):
        if len(chosen) >= 5:
            break
        cid = str(r.cluster_id)
        img = str(r.image)
        if cid in used_clusters or img in used_images:
            continue
        used_clusters.add(cid)
        used_images.add(img)
        d = cast(dict[str, Any], r._asdict())
        d["flip_theme"] = "Đảo nhãn top-1 có độ lệch xác suất lớn"
        chosen.append(d)

    return pd.DataFrame(chosen).reset_index(drop=True)


def _plot_paired_metrics_chart(summary_df: pd.DataFrame, output_path: Path, *, dpi: int = 300) -> Path:
    """Plot side-by-side comparison of Kaggle preprocessed vs raw unprocessed test metrics."""
    target = Path(output_path)
    ensure_dir(target.parent)

    pre_row = summary_df.loc[summary_df["input_variant"] == "preprocessed_kaggle"].iloc[0]
    raw_row = summary_df.loc[summary_df["input_variant"] == "raw_unprocessed"].iloc[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=dpi, layout="constrained")
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    perf_specs = [
        ("balanced_accuracy", "Balanced\nAccuracy"),
        ("macro_f1", "Macro-F1"),
        ("malignant_sensitivity", "Malignant\nSensitivity"),
        ("mel_sensitivity", "MEL\nSensitivity"),
        ("specificity", "Specificity"),
        ("referral_rate", "Referral\nRate"),
    ]
    x1 = np.arange(len(perf_specs))
    w = 0.36
    pre_vals = [float(pre_row[k]) for k, _ in perf_specs]
    raw_vals = [float(raw_row[k]) for k, _ in perf_specs]
    b1 = ax1.bar(
        x1 - w / 2, pre_vals, width=w, color=OKABE_ITO_PALETTE["blue"], edgecolor="#0F172A", label="Tiền xử lý Kaggle"
    )
    b2 = ax1.bar(
        x1 + w / 2,
        raw_vals,
        width=w,
        color=OKABE_ITO_PALETTE["vermillion"],
        edgecolor="#0F172A",
        label="Ảnh thô ISIC (chỉ resize)",
    )
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=7.6
            )
    ax1.set_xticks(x1, labels=[lbl for _, lbl in perf_specs], fontsize=8.4)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_ylabel("Giá trị chỉ số")
    ax1.set_title(f"A. Phân loại & sàng lọc cặp (n = {int(pre_row['n_images'])})", fontsize=10.2, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.2)
    ax1.grid(axis="y", alpha=0.28, linestyle="--")

    cal_specs = [("ece", "ECE"), ("mce", "MCE"), ("nll", "NLL"), ("brier_score", "Brier Score")]
    x2 = np.arange(len(cal_specs))
    pre_cal = [float(pre_row[k]) for k, _ in cal_specs]
    raw_cal = [float(raw_row[k]) for k, _ in cal_specs]
    c1 = ax2.bar(
        x2 - w / 2, pre_cal, width=w, color=OKABE_ITO_PALETTE["blue"], edgecolor="#0F172A", label="Tiền xử lý Kaggle"
    )
    c2 = ax2.bar(
        x2 + w / 2,
        raw_cal,
        width=w,
        color=OKABE_ITO_PALETTE["vermillion"],
        edgecolor="#0F172A",
        label="Ảnh thô ISIC (chỉ resize)",
    )
    for bars in (c1, c2):
        for bar in bars:
            val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=7.8
            )
    ax2.set_xticks(x2, labels=[lbl for _, lbl in cal_specs], fontsize=8.8)
    ax2.set_ylim(0.0, max(pre_cal + raw_cal) * 1.25)
    ax2.set_ylabel("Sai số hiệu chỉnh / mất mát (thấp hơn tốt hơn)")
    ax2.set_title(
        f"B. Dịch chuyển hiệu chỉnh (Đảo nhãn top-1: {float(pre_row['top1_flip_rate_pct']):.1f}%, chuyển khám: {float(pre_row['referral_flip_rate_pct']):.1f}%)",
        fontsize=10.0,
        fontweight="bold",
    )
    ax2.legend(loc="upper left", fontsize=8.2)
    ax2.grid(axis="y", alpha=0.28, linestyle="--")

    fig.suptitle(
        "Đối chiếu cặp giữa ảnh tiền xử lý Kaggle và ảnh thô ISIC/HAM trên tập kiểm thử",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(target, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target


def _plot_five_flip_pairs_figure(
    flips_df: pd.DataFrame,
    tiles: Sequence[tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]],
    output_path: Path,
    *,
    dpi: int = 300,
) -> Path:
    """Plot 5 paired prediction-flip cases with authentic Grad-CAM overlays on Preprocessed vs Raw RGB."""
    target = Path(output_path)
    ensure_dir(target.parent)

    nrows = max(1, len(flips_df))
    fig, axes = plt.subplots(nrows, 4, figsize=(13.6, 3.0 * nrows), dpi=dpi)
    axes_2d = np.atleast_2d(axes).reshape(nrows, 4)

    headers = [
        "1. Tiền xử lý Kaggle (224x224)",
        "2. Grad-CAM (Tiền xử lý)",
        "3. Ảnh thô ISIC (Center-crop + Resize)",
        "4. Grad-CAM (Ảnh thô)",
    ]
    for c_idx, h_txt in enumerate(headers):
        axes_2d[0, c_idx].set_title(h_txt, fontsize=9.5, fontweight="bold", pad=8)

    for r_idx in range(nrows):
        row = flips_df.iloc[r_idx]
        pre_rgb, pre_cam, raw_rgb, raw_cam = tiles[r_idx]
        footers = [
            f"{row['image']} | True: {row['true_label']} ({row['hospital_source']})",
            f"Pre: {row['pre_pred']} ({row['pre_p_pred']:.1%}) | s_ref={row['pre_s_refer']:.2f} | Phủ: {row['pre_gradcam_overlap']:.1%}",
            f"{row['flip_theme']} | hair={row['raw_hair_score']:.3f}",
            f"Raw: {row['raw_pred']} ({row['raw_p_pred']:.1%}) | s_ref={row['raw_s_refer']:.2f} | Phủ: {row['raw_gradcam_overlap']:.1%}",
        ]
        for c_idx, img in enumerate((pre_rgb, pre_cam, raw_rgb, raw_cam)):
            ax = axes_2d[r_idx, c_idx]
            ax.imshow(img)
            ax.set_xlabel(footers[c_idx], fontsize=7.8, color="#0F172A" if c_idx in (0, 1, 3) else "#334155")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "5 cặp ảnh đổi dự đoán giữa bản tiền xử lý Kaggle và ảnh thô ISIC/HAM (Grad-CAM ConvNeXt-Tiny + Meta)",
        fontsize=11.4,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(target, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target


def run_paired_raw_vs_preprocessed_audit(
    *,
    labels_path: Path = LABELS_CSV_PATH,
    raw_dir: Path = RAW_DATA_DIR,
    raw_unprocessed_dir: Path = DEFAULT_RAW_UNPROCESSED_DIR,
    test_logits_path: Path = DEFAULT_TEST_LOGITS_PATH,
    calibration_temp_path: Path = DEFAULT_CALIBRATION_TEMP_PATH,
    referral_config_path: Path = DEFAULT_REFERRAL_CONFIG_PATH,
    metadata_preprocessor_path: Path = DEFAULT_PREPROCESSOR_PATH,
    gradcam_checkpoint_path: Path = MODELS_DIR / "convnext_multimodal_best.pt",
    output_tables_dir: Path = TABLES_DIR,
    output_figures_dir: Path = FIGURES_DIR,
    n_samples: int = DEFAULT_RAW_AUDIT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    batch_size: int = 16,
    force_recompute: bool = False,
    dpi: int = 300,
) -> RawAuditReport:
    """Run Extension 2 paired inference and Grad-CAM flip comparison on 300-500 raw ISIC test images."""
    t0 = time.perf_counter()
    seed_everything(seed)
    apply_publication_style(figure_dpi=110, savefig_dpi=dpi)

    cal_cfg = load_calibration_temp_json(calibration_temp_path)
    ref_cfg = load_referral_config(referral_config_path)
    temperature = float(cal_cfg["temperature"])
    tau_star = float(ref_cfg["tau_star"])

    labels_df = load_verified_labels(labels_path=labels_path, expected_splits=EXPECTED_SPLIT_COUNTS)
    test_df = labels_df.loc[labels_df["split"] == "test"].reset_index(drop=True)
    expected_test_ids = test_df["image"].astype(str).str.strip().to_numpy(dtype=str)
    expected_test_labels = test_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    test_npz = load_h4_logits_npz(
        test_logits_path,
        expected_image_ids=expected_test_ids,
        expected_labels=expected_test_labels,
    )

    manifest_df = download_raw_unprocessed_test_images(
        labels_df,
        output_dir=raw_unprocessed_dir,
        n_samples=n_samples,
        seed=seed,
    )
    paired_ids = manifest_df["image"].astype(str).tolist()
    test_index_map = {str(img_id): idx for idx, img_id in enumerate(expected_test_ids)}
    paired_indices = np.array([test_index_map[img_id] for img_id in paired_ids], dtype=np.int64)

    paired_df = test_df.iloc[paired_indices].reset_index(drop=True)
    paired_df["cluster_id"] = build_cluster_ids_from_df(paired_df)
    paired_df["hospital_source"] = infer_hospital_source(paired_df).to_numpy(dtype=str)
    _assert_zero_train_val_overlap(labels_df, paired_df)

    pre_logits = np.asarray(test_npz["logits"], dtype=np.float32)[paired_indices]
    y_true = expected_test_labels[paired_indices]
    cluster_ids = paired_df["cluster_id"].to_numpy(dtype=str)

    pre_imgs: list[NDArray[np.uint8]] = []
    raw_imgs: list[NDArray[np.uint8]] = []
    gt_masks: list[NDArray[np.uint8]] = []

    unproc_root = Path(raw_unprocessed_dir)
    for idx, row in enumerate(paired_df.itertuples(index=False)):
        with Image.open(resolve_raw_asset_path(str(row.image_path), raw_dir=raw_dir)) as im_pre:
            pre_imgs.append(np.ascontiguousarray(np.asarray(im_pre.convert("RGB"), dtype=np.uint8)))
        with Image.open(resolve_raw_asset_path(str(row.mask_path), raw_dir=raw_dir)) as mk_h:
            gt_masks.append(np.ascontiguousarray((np.asarray(mk_h.convert("L"), dtype=np.uint8) > 0).astype(np.uint8)))
        raw_file = unproc_root / str(manifest_df.iloc[idx]["raw_filename"])
        with Image.open(raw_file) as im_raw:
            raw_rgb = np.ascontiguousarray(np.asarray(ImageOps.exif_transpose(im_raw).convert("RGB"), dtype=np.uint8))
            raw_imgs.append(center_crop_and_resize_raw(raw_rgb, output_size=IMAGE_SIZE))

    # Live sanity check on 8 Kaggle preprocessed images to guarantee exact ensemble reconstruction.
    live_check_n = min(8, len(pre_imgs))
    live_pre_logits = predict_locked_ensemble_on_rgb_list(
        pre_imgs[:live_check_n],
        paired_df.iloc[:live_check_n],
        calibration_temp_path=calibration_temp_path,
        metadata_preprocessor_path=metadata_preprocessor_path,
        batch_size=batch_size,
    )
    max_live_diff = float(np.max(np.abs(live_pre_logits - pre_logits[:live_check_n])))
    max_live_prob_diff = float(
        np.max(
            np.abs(
                apply_temperature_scaling(live_pre_logits, temperature)
                - apply_temperature_scaling(pre_logits[:live_check_n], temperature)
            )
        )
    )
    if max_live_diff > 0.03 or max_live_prob_diff > 0.005:
        raise RuntimeError(
            "Live ensemble on Kaggle preprocessed images diverged from test_logits.npz "
            f"(max_logit_diff={max_live_diff:.4f}, max_prob_diff={max_live_prob_diff:.4f})."
        )

    raw_cache_path = unproc_root / "raw_test_logits.npz"
    raw_logits: NDArray[np.float32] | None = None
    if not force_recompute and raw_cache_path.is_file():
        cached = np.load(raw_cache_path, allow_pickle=False)
        if np.array_equal(cached["image_ids"].astype(str), np.asarray(paired_ids, dtype=str)):
            raw_logits = np.asarray(cached["logits"], dtype=np.float32)

    if raw_logits is None:
        raw_logits = predict_locked_ensemble_on_rgb_list(
            raw_imgs,
            paired_df,
            calibration_temp_path=calibration_temp_path,
            metadata_preprocessor_path=metadata_preprocessor_path,
            batch_size=batch_size,
        )
        np.savez(
            raw_cache_path,
            logits=raw_logits,
            image_ids=np.asarray(paired_ids, dtype=str),
            labels=y_true,
        )

    pre_probs = apply_temperature_scaling(pre_logits, temperature)
    raw_probs = apply_temperature_scaling(raw_logits, temperature)

    summary_df = compute_paired_raw_vs_preprocessed_summary(
        y_true, pre_probs, raw_probs, tau_star=tau_star, cluster_ids=cluster_ids
    )
    flips_df = _select_five_flip_pairs(paired_df, pre_imgs, raw_imgs, gt_masks, pre_probs, raw_probs, tau_star=tau_star)

    # Run authentic Grad-CAM on both variants for the 5 prediction-flip pairs.
    prep_h3 = MetadataPreprocessor.load(metadata_preprocessor_path)
    run_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gradcam_model, payload = load_model_from_checkpoint(gradcam_checkpoint_path, device=run_device)
    gradcam_backbone = str(payload["backbone_name"])
    is_multimodal = bool(payload.get("is_multimodal", False))

    flip_tiles: list[tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]] = []
    pre_overlaps: list[float] = []
    raw_overlaps: list[float] = []

    if not flips_df.empty:
        flip_positions = flips_df["row_pos"].astype(int).tolist()
        flip_meta = prep_h3.transform(paired_df.iloc[flip_positions])
        for i_flip, pos in enumerate(flip_positions):
            meta_vec = np.ascontiguousarray(flip_meta[i_flip], dtype=np.float32) if is_multimodal else None
            pre_cam = compute_gradcam_for_rgb(
                gradcam_model,
                pre_imgs[pos],
                backbone_name=gradcam_backbone,
                metadata=meta_vec,
                target_class=CLASS_TO_IDX[str(flips_df.iloc[i_flip]["pre_pred"])],
                temperature=temperature,
                device=run_device,
            )
            raw_cam = compute_gradcam_for_rgb(
                gradcam_model,
                raw_imgs[pos],
                backbone_name=gradcam_backbone,
                metadata=meta_vec,
                target_class=CLASS_TO_IDX[str(flips_df.iloc[i_flip]["raw_pred"])],
                temperature=temperature,
                device=run_device,
            )
            pre_eval_mask = sanitize_evaluation_lesion_mask(pre_imgs[pos], gt_masks[pos])
            raw_eval_mask = sanitize_evaluation_lesion_mask(raw_imgs[pos], pre_eval_mask)
            pre_ov = compute_gradcam_lesion_overlap(pre_cam.heatmap, pre_eval_mask)
            raw_ov = compute_gradcam_lesion_overlap(raw_cam.heatmap, raw_eval_mask)
            pre_overlaps.append(round(pre_ov, 6))
            raw_overlaps.append(round(raw_ov, 6))
            flip_tiles.append((pre_imgs[pos], pre_cam.overlay_rgb, raw_imgs[pos], raw_cam.overlay_rgb))

        flips_df["pre_gradcam_overlap"] = pre_overlaps
        flips_df["raw_gradcam_overlap"] = raw_overlaps
        flips_df = flips_df.drop(columns=["row_pos"])

    tables_dir = Path(output_tables_dir)
    figures_dir = Path(output_figures_dir)
    summary_csv = tables_dir / DEFAULT_RAW_VS_PREPROCESSED_CSV.name
    flips_csv = tables_dir / DEFAULT_RAW_FLIPS_CSV.name
    metrics_fig = figures_dir / DEFAULT_RAW_METRICS_FIG_PATH.name
    flips_fig = figures_dir / DEFAULT_RAW_FLIPS_FIG_PATH.name

    save_csv_atomically(summary_df, summary_csv)
    save_csv_atomically(flips_df, flips_csv)
    _plot_paired_metrics_chart(summary_df, metrics_fig, dpi=dpi)
    if flip_tiles:
        _plot_five_flip_pairs_figure(flips_df, flip_tiles, flips_fig, dpi=dpi)

    output_paths = {
        "summary_csv": summary_csv,
        "flips_csv": flips_csv,
        "metrics_fig": metrics_fig,
        "flips_fig": flips_fig,
    }
    runtime_sec = time.perf_counter() - t0
    return RawAuditReport(
        n_paired_images=len(paired_df),
        n_paired_lesions=int(paired_df["cluster_id"].nunique()),
        summary_df=summary_df,
        flips_df=flips_df,
        manifest_df=manifest_df,
        max_live_pre_logit_diff=max_live_diff,
        output_paths=output_paths,
        runtime_sec=runtime_sec,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Extension 2 paired raw-vs-preprocessed test audit."""
    parser = argparse.ArgumentParser(description="Run Extension 2 paired audit on 300-500 raw ISIC test images.")
    parser.add_argument("--n-samples", type=int, default=DEFAULT_RAW_AUDIT_SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--force-recompute", action="store_true")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args(argv)

    report = run_paired_raw_vs_preprocessed_audit(
        n_samples=args.n_samples,
        seed=args.seed,
        batch_size=args.batch_size,
        force_recompute=args.force_recompute,
        dpi=args.dpi,
    )
    print(
        f"COMPLETED EXTENSION 2 RAW AUDIT in {report.runtime_sec:.2f}s | "
        f"n_images={report.n_paired_images} | n_lesions={report.n_paired_lesions} | "
        f"max_live_pre_logit_diff={report.max_live_pre_logit_diff:.6f}"
    )
    for key, path in report.output_paths.items():
        print(f"  {key}: {format_display_path(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

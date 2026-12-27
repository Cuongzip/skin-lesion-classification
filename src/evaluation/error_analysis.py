"""Test error analysis, Grad-CAM/ROI localization audit, and palms/soles counterfactual audit (W7.1)."""

from __future__ import annotations

import argparse
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from PIL import Image
from scipy import stats
from torch import Tensor, nn

from src.config import (
    BENIGN_CLASSES,
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_SEED,
    EXPECTED_SPLIT_COUNTS,
    FIGURES_DIR,
    IMAGE_SIZE,
    LABELS_CSV_PATH,
    MODELS_DIR,
    NUM_CLASSES,
    RAW_DATA_DIR,
    REFERRAL_CLASS_INDICES,
    REFERRAL_CLASSES,
    TABLES_DIR,
)
from src.data.dataset import build_transforms
from src.data.eda import infer_hospital_source
from src.data.leakage_check import load_verified_labels
from src.evaluation.bootstrap import build_cluster_ids_from_df
from src.evaluation.calibration import (
    DEFAULT_CALIBRATION_TEMP_PATH,
    apply_symmetric_tta_views,
    apply_temperature_scaling,
    combine_model_logits,
    load_calibration_temp_json,
    load_h4_logits_npz,
)
from src.evaluation.evaluate_test import DEFAULT_TEST_LOGITS_PATH
from src.evaluation.gradcam import compute_gradcam_for_rgb, overlay_gradcam
from src.evaluation.metrics import compute_referral_probabilities
from src.evaluation.thresholding import (
    DEFAULT_REFERRAL_CONFIG_PATH,
    _save_csv_atomically,
    load_referral_config,
)
from src.features.metadata import DEFAULT_PREPROCESSOR_PATH, MetadataPreprocessor
from src.features.roi_crop import RoiCropConfig
from src.models.multimodal import MultimodalLesionClassifier
from src.models.unet_seg import DEFAULT_UNET_CHECKPOINT_PATH, crop_roi_with_mini_unet, load_mini_unet
from src.notebook_style import OKABE_ITO_PALETTE, apply_publication_style
from src.training.trainer import load_model_from_checkpoint
from src.utils import ensure_dir, format_display_path, get_logger, resolve_relative_path, seed_everything

logger = get_logger("src.evaluation.error_analysis")

DEFAULT_ERROR_TAXONOMY_CSV_PATH: Final[Path] = TABLES_DIR / "error_taxonomy.csv"
DEFAULT_GRADCAM_ROI_AUDIT_CSV_PATH: Final[Path] = TABLES_DIR / "gradcam_roi_audit.csv"
DEFAULT_PALMS_SOLES_CF_CSV_PATH: Final[Path] = TABLES_DIR / "palms_soles_counterfactual.csv"
DEFAULT_ERROR_TAXONOMY_FIG_PATH: Final[Path] = FIGURES_DIR / "error_taxonomy_summary.png"
DEFAULT_GROUP_A_GRADCAM_FIG_PATH: Final[Path] = FIGURES_DIR / "error_gradcam_group_a.png"
DEFAULT_ARTIFACT_ROI_GRADCAM_FIG_PATH: Final[Path] = FIGURES_DIR / "error_gradcam_artifacts_roi.png"
DEFAULT_PALMS_SOLES_FIG_PATH: Final[Path] = FIGURES_DIR / "error_palms_soles_counterfactual.png"
DEFAULT_IMAGE_ONLY_CONVNEXT_CKPT: Final[Path] = MODELS_DIR / "convnext_tiny_best.pt"
DEFAULT_IMAGE_ONLY_EFFB0_CKPT: Final[Path] = MODELS_DIR / "w3_3_effb0_weighted_sampler.pt"

TAXONOMY_ORDER: Final[tuple[str, ...]] = (
    "small_or_border_lesion",
    "blur_glare_or_hair",
    "atypical_morphology",
    "extrinsic_artifact",
)
TAXONOMY_LABELS_VI: Final[dict[str, str]] = {
    "small_or_border_lesion": "1. Tổn thương nhỏ hoặc sát viền đen ống kính",
    "blur_glare_or_hair": "2. Ảnh mờ, lóa gel hoặc lông dày che phủ",
    "atypical_morphology": "3. Hình thái không điển hình (amelanotic/sớm)",
    "extrinsic_artifact": "4. Nhiễu ngoại lai (thước đo, nhãn dán, mực phẫu thuật)",
}
PALMS_SOLES_INTERVENTIONS: Final[tuple[tuple[str, str], ...]] = (
    ("palms/soles", "palms/soles (Gốc)"),
    ("anterior torso", "anterior torso"),
    ("lower extremity", "lower extremity"),
    ("unknown", "unknown"),
)
ARTIFACT_BUCKET_LABELS_VI: Final[dict[str, str]] = {
    "dark_border": "viền đen ống kính",
    "hair_or_ruler": "lông dày / thước đo",
    "surgical_ink": "vết mực phẫu thuật",
}
SHORT_TAXONOMY_LABELS_VI: Final[dict[str, str]] = {
    "small_or_border_lesion": "tổn thương nhỏ / viền đen",
    "blur_glare_or_hair": "mờ / lóa gel / lông dày",
    "atypical_morphology": "hình thái không điển hình",
    "extrinsic_artifact": "nhiễu ngoại lai",
}
CONTROL_SUBGROUP_LABELS_VI: Final[dict[str, str]] = {
    "Correct_border_or_dark_corner": "viền đen ống kính",
    "Correct_hair_or_ruler": "lông dày / thước đo",
    "Correct_ink_or_glare": "vết mực phẫu thuật / lóa gel",
    "Correct_artifact_extra": "nhiễu ngoại lai",
}


@dataclass(frozen=True)
class ImageArtifactCues:
    """Quantitative dermoscopy image and ground-truth mask quality cues."""

    mask_area_ratio: float
    border_touch_ratio: float
    dark_corner_ratio: float
    hair_score: float
    ruler_score: float
    glare_score: float
    blur_laplacian_var: float
    ink_marker_score: float


@dataclass(frozen=True)
class ErrorAnalysisArtifacts:
    """Output tables, figures, and summary metrics from the W7.1 test error audit."""

    breakdown_df: pd.DataFrame
    taxonomy_df: pd.DataFrame
    gradcam_roi_df: pd.DataFrame
    palms_soles_cf_df: pd.DataFrame
    output_paths: dict[str, Path]
    runtime_sec: float


def build_test_prediction_frame(
    test_df: pd.DataFrame,
    test_logits: NDArray[np.floating[Any]],
    *,
    temperature: float,
    tau_star: float,
) -> pd.DataFrame:
    """Build an aligned test-set prediction frame using locked temperature T* and threshold tau*."""
    if test_df.empty:
        raise ValueError("test_df cannot be empty.")
    if "split" in test_df.columns and set(test_df["split"].astype(str).unique()) != {"test"}:
        raise ValueError("build_test_prediction_frame strictly requires split == 'test' rows.")

    work = test_df.reset_index(drop=True).copy()
    logits_arr = np.asarray(test_logits, dtype=np.float64)
    if logits_arr.shape != (len(work), NUM_CLASSES):
        raise ValueError(f"Expected test_logits shape ({len(work)}, {NUM_CLASSES}), got {logits_arr.shape}.")

    probs = apply_temperature_scaling(logits_arr, temperature)
    s_refer = compute_referral_probabilities(probs)
    y_true = work["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_pred = probs.argmax(axis=1).astype(np.int64)

    clusters = build_cluster_ids_from_df(work)
    sources = infer_hospital_source(work)
    referral_set = set(REFERRAL_CLASSES)

    work["cluster_id"] = clusters
    work["hospital_source"] = sources.to_numpy(dtype=str)
    work["true_label"] = work["label"].astype(str).str.strip()
    work["true_label_idx"] = y_true
    work["pred_label"] = [CLASS_NAMES[int(idx)] for idx in y_pred]
    work["pred_label_idx"] = y_pred
    work["p_true"] = probs[np.arange(len(work)), y_true]
    work["p_pred"] = probs[np.arange(len(work)), y_pred]
    for idx, cls_name in enumerate(CLASS_NAMES):
        work[f"p_{cls_name}"] = probs[:, idx]

    work["s_refer"] = s_refer
    work["tau_star"] = float(tau_star)
    work["refer_recommended"] = s_refer >= float(tau_star)
    work["is_error"] = y_true != y_pred
    work["is_true_referral"] = work["true_label"].isin(referral_set)
    work["is_pred_referral"] = work["pred_label"].isin(referral_set)
    work["rescued_by_referral"] = work["is_true_referral"] & (~work["is_pred_referral"]) & work["refer_recommended"]
    work["is_true_referral_fn"] = work["is_true_referral"] & (~work["refer_recommended"])
    work["is_referral_fp"] = (~work["is_true_referral"]) & work["refer_recommended"]
    return work


def summarize_test_error_breakdown(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize clinical error subgroups, explicitly separating rescued MEL from true referral FNs."""
    n_total = len(pred_df)
    n_errors = int(pred_df["is_error"].sum())
    mel_to_ben = (pred_df["true_label"] == "MEL") & (~pred_df["is_pred_referral"])
    mel_rescued = mel_to_ben & pred_df["refer_recommended"]
    mel_fn = mel_to_ben & (~pred_df["refer_recommended"])
    non_mel_fn = pred_df["is_true_referral_fn"] & (pred_df["true_label"] != "MEL")
    all_mal_fn = pred_df["is_true_referral_fn"]
    ben_argmax_mal = (~pred_df["is_true_referral"]) & pred_df["is_pred_referral"]
    ben_ref_fp = pred_df["is_referral_fp"]
    intra_mal = pred_df["is_true_referral"] & pred_df["is_pred_referral"] & pred_df["is_error"]
    intra_ben = (~pred_df["is_true_referral"]) & (~pred_df["is_pred_referral"]) & pred_df["is_error"]

    rows: list[tuple[str, str, int]] = [
        ("total_errors", "Tổng số ảnh dự đoán sai top-1 trên tập kiểm thử", n_errors),
        (
            "mel_to_benign_rescued",
            "Nhóm A: ảnh MEL có nhãn dự đoán lành tính nhưng đạt ngưỡng chuyển khám (s_refer >= tau*)",
            int(mel_rescued.sum()),
        ),
        (
            "mel_to_benign_true_fn",
            "Nhóm A: ảnh MEL có nhãn dự đoán lành tính và chưa đạt ngưỡng chuyển khám (s_refer < tau*)",
            int(mel_fn.sum()),
        ),
        (
            "non_mel_malignant_fn",
            "Nhóm A: ảnh BCC/SCC/AK chưa đạt ngưỡng chuyển khám (s_refer < tau*)",
            int(non_mel_fn.sum()),
        ),
        (
            "all_malignant_true_fn",
            "Tổng số ảnh ác tính/tiền ung thư chưa đạt ngưỡng chuyển khám (s_refer < tau*)",
            int(all_mal_fn.sum()),
        ),
        ("benign_argmax_malignant", "Nhóm B (top-1): ảnh lành tính có nhãn dự đoán ác tính", int(ben_argmax_mal.sum())),
        (
            "benign_referral_fp",
            "Nhóm B (dương tính giả chuyển khám): ảnh lành tính đạt ngưỡng chuyển khám (s_refer >= tau*)",
            int(ben_ref_fp.sum()),
        ),
        ("intra_malignant_confusion", "Nhóm C: nhầm lẫn nội bộ nhóm ác tính (MEL/BCC/SCC/AK)", int(intra_mal.sum())),
        ("intra_benign_confusion", "Nhóm C: nhầm lẫn nội bộ nhóm lành tính (NV/BKL/DF/VASC)", int(intra_ben.sum())),
    ]
    records: list[dict[str, Any]] = []
    for key, label_vi, count in rows:
        records.append(
            {
                "category_key": key,
                "category_vi": label_vi,
                "count": int(count),
                "share_of_errors_pct": round(100.0 * count / max(n_errors, 1), 2),
                "share_of_test_pct": round(100.0 * count / max(n_total, 1), 2),
            }
        )
    return pd.DataFrame(records)


def _pick_cluster_unique(
    candidates: pd.DataFrame,
    *,
    limit: int,
    used_clusters: set[str],
    used_images: set[str],
    diversify_col: str | None = None,
) -> list[dict[str, Any]]:
    """Pick top candidate rows deterministically without duplicating lesion clusters."""
    if limit <= 0 or candidates.empty:
        return []

    chosen: list[dict[str, Any]] = []
    if diversify_col is not None and diversify_col in candidates.columns:
        seen_vals: set[str] = set()
        for row in candidates.itertuples(index=False):
            if len(chosen) >= limit:
                break
            cid = str(row.cluster_id)
            img = str(row.image)
            val = str(getattr(row, diversify_col))
            if cid in used_clusters or img in used_images or val in seen_vals:
                continue
            used_clusters.add(cid)
            used_images.add(img)
            seen_vals.add(val)
            chosen.append(cast(dict[str, Any], row._asdict()))

    for row in candidates.itertuples(index=False):
        if len(chosen) >= limit:
            break
        cid = str(row.cluster_id)
        img = str(row.image)
        if cid in used_clusters or img in used_images:
            continue
        used_clusters.add(cid)
        used_images.add(img)
        chosen.append(cast(dict[str, Any], row._asdict()))

    return chosen


def select_stratified_error_cases(
    pred_df: pd.DataFrame,
    *,
    n_group_a: int = 16,
    n_group_b: int = 10,
    n_group_c: int = 10,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Select >= 30 cluster-unique misclassified test cases stratified across Groups A, B, and C."""
    if n_group_a < 15:
        raise ValueError(f"n_group_a must be >= 15, got {n_group_a}.")
    if n_group_b < 10:
        raise ValueError(f"n_group_b must be >= 10, got {n_group_b}.")
    if n_group_c < 5:
        raise ValueError(f"n_group_c must be >= 5, got {n_group_c}.")

    _ = seed
    errors = pred_df.loc[pred_df["is_error"]].copy()
    if len(errors) < (n_group_a + n_group_b + n_group_c):
        raise ValueError(
            f"Not enough error rows ({len(errors)}) for requested counts ({n_group_a}/{n_group_b}/{n_group_c})."
        )

    used_clusters: set[str] = set()
    used_images: set[str] = set()
    selected_rows: list[dict[str, Any]] = []

    # Group A: MEL true referral FNs, argmax-benign MEL rescued by tau*, and non-MEL malignant FNs.
    n_a_mel_fn = max(7, n_group_a // 2)
    n_a_non_mel = min(4, n_group_a - n_a_mel_fn - 4)
    n_a_rescued = n_group_a - n_a_mel_fn - n_a_non_mel

    mel_fn_cand = errors.loc[
        (errors["true_label"] == "MEL") & (~errors["is_pred_referral"]) & (~errors["refer_recommended"])
    ].sort_values(["s_refer", "p_pred", "image"], ascending=[True, False, True])
    a_mel_fn = _pick_cluster_unique(
        mel_fn_cand,
        limit=n_a_mel_fn,
        used_clusters=used_clusters,
        used_images=used_images,
        diversify_col="hospital_source",
    )
    for row in a_mel_fn:
        row["clinical_priority_group"] = "Group_A"
        row["subgroup_detail"] = "MEL_true_FN"
        selected_rows.append(row)

    mel_rescued_cand = errors.loc[
        (errors["true_label"] == "MEL") & (~errors["is_pred_referral"]) & errors["refer_recommended"]
    ].sort_values(["p_pred", "s_refer", "image"], ascending=[False, True, True])
    a_mel_rescued = _pick_cluster_unique(
        mel_rescued_cand,
        limit=n_a_rescued,
        used_clusters=used_clusters,
        used_images=used_images,
        diversify_col="hospital_source",
    )
    for row in a_mel_rescued:
        row["clinical_priority_group"] = "Group_A"
        row["subgroup_detail"] = "MEL_argmax_benign_rescued"
        selected_rows.append(row)

    non_mel_fn_cand = errors.loc[
        (errors["true_label"].isin(["BCC", "SCC", "AK"])) & (~errors["refer_recommended"])
    ].sort_values(["s_refer", "p_pred", "image"], ascending=[True, False, True])
    a_non_mel = _pick_cluster_unique(
        non_mel_fn_cand,
        limit=n_a_non_mel,
        used_clusters=used_clusters,
        used_images=used_images,
        diversify_col="true_label",
    )
    for row in a_non_mel:
        row["clinical_priority_group"] = "Group_A"
        row["subgroup_detail"] = "NonMEL_malignant_FN"
        selected_rows.append(row)

    # Top up Group A if any subgroup had fewer cluster-unique candidates than requested.
    a_count = sum(1 for r in selected_rows if r["clinical_priority_group"] == "Group_A")
    if a_count < n_group_a:
        a_fallback = errors.loc[(errors["true_label"] == "MEL") | errors["is_true_referral_fn"]].sort_values(
            ["s_refer", "image"], ascending=[True, True]
        )
        for row in _pick_cluster_unique(
            a_fallback, limit=n_group_a - a_count, used_clusters=used_clusters, used_images=used_images
        ):
            row["clinical_priority_group"] = "Group_A"
            row["subgroup_detail"] = "MEL_or_malignant_fallback"
            selected_rows.append(row)

    # Group B: benign lesions predicted malignant with high calibrated confidence (referral FP).
    benign_fp_cand = errors.loc[
        errors["true_label"].isin(BENIGN_CLASSES) & errors["is_pred_referral"] & errors["refer_recommended"]
    ].sort_values(["p_pred", "s_refer", "image"], ascending=[False, False, True])
    b_rows = _pick_cluster_unique(
        benign_fp_cand,
        limit=n_group_b,
        used_clusters=used_clusters,
        used_images=used_images,
        diversify_col="true_label",
    )
    for row in b_rows:
        row["clinical_priority_group"] = "Group_B"
        row["subgroup_detail"] = "Benign_high_conf_malignant_FP"
        selected_rows.append(row)

    # Group C: intra-malignant (AK/SCC/BCC/MEL) and rare/intra-benign (DF/VASC/NV/BKL) confusions.
    n_c_mal = n_group_c // 2
    n_c_ben = n_group_c - n_c_mal

    intra_mal_cand = errors.loc[errors["is_true_referral"] & errors["is_pred_referral"]].copy()
    intra_mal_cand["_rare_prio"] = intra_mal_cand["true_label"].isin(["SCC", "AK"]).astype(int)
    intra_mal_cand = intra_mal_cand.sort_values(["_rare_prio", "p_pred", "image"], ascending=[False, False, True])
    c_mal_rows = _pick_cluster_unique(
        intra_mal_cand.drop(columns=["_rare_prio"]),
        limit=n_c_mal,
        used_clusters=used_clusters,
        used_images=used_images,
        diversify_col="true_label",
    )
    for row in c_mal_rows:
        row["clinical_priority_group"] = "Group_C"
        row["subgroup_detail"] = "Intra_malignant_confusion"
        selected_rows.append(row)

    intra_ben_cand = errors.loc[(~errors["is_true_referral"]) & (~errors["is_pred_referral"])].copy()
    intra_ben_cand["_rare_prio"] = intra_ben_cand["true_label"].isin(["DF", "VASC"]).astype(int)
    intra_ben_cand = intra_ben_cand.sort_values(["_rare_prio", "p_pred", "image"], ascending=[False, False, True])
    c_ben_rows = _pick_cluster_unique(
        intra_ben_cand.drop(columns=["_rare_prio"]),
        limit=n_c_ben,
        used_clusters=used_clusters,
        used_images=used_images,
        diversify_col="true_label",
    )
    for row in c_ben_rows:
        row["clinical_priority_group"] = "Group_C"
        row["subgroup_detail"] = "Rare_or_intra_benign_confusion"
        selected_rows.append(row)

    out_df = pd.DataFrame(selected_rows).reset_index(drop=True)
    out_df.insert(0, "case_rank", np.arange(1, len(out_df) + 1))
    return out_df


def _detect_dark_vignette_mask(image_rgb: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Detect border-connected circular dark lens vignette without touching dark central lesions."""
    h, w = image_rgb.shape[:2]
    max_ch = np.max(image_rgb, axis=2)
    dark_seed = (max_ch < 45).astype(np.uint8)
    _num_labels, lbls = cv2.connectedComponents(dark_seed, connectivity=8)
    border_labels = (
        set(np.unique(lbls[0, :]))
        | set(np.unique(lbls[-1, :]))
        | set(np.unique(lbls[:, 0]))
        | set(np.unique(lbls[:, -1]))
    )
    border_labels.discard(0)
    if not border_labels:
        return np.zeros((h, w), dtype=np.uint8)

    vignette = np.isin(lbls, list(border_labels)).astype(np.uint8)
    # Include the narrow anti-aliased lens-rim transition touching the border-connected dark frame.
    k_rim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    near_vig = cv2.dilate(vignette, k_rim, iterations=1)
    vignette = np.where((near_vig > 0) & (max_ch < 85), 1, vignette).astype(np.uint8)
    k_pad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return np.asarray(cv2.dilate(vignette, k_pad, iterations=1), dtype=np.uint8)


def _fast_masked_blur(
    field: NDArray[np.float32],
    weight: NDArray[np.float32],
    *,
    sigma: float = 32.0,
) -> NDArray[np.float32]:
    """Normalized Gaussian convolution at 1/4 scale for fast radial illumination detrending."""
    h, w = field.shape
    sh, sw = max(16, h // 4), max(16, w // 4)
    f_small = cv2.resize(field * weight, (sw, sh), interpolation=cv2.INTER_AREA)
    w_small = cv2.resize(weight, (sw, sh), interpolation=cv2.INTER_AREA)
    s_sig = max(2.0, sigma / 4.0)
    num = cv2.GaussianBlur(f_small, (0, 0), s_sig)
    den = np.maximum(cv2.GaussianBlur(w_small, (0, 0), s_sig), 1e-4)
    return np.asarray(cv2.resize(num / den, (w, h), interpolation=cv2.INTER_LINEAR), dtype=np.float32)


def _resegment_interior_lesion(
    image_rgb: NDArray[np.uint8],
    valid_aperture: NDArray[np.uint8],
) -> NDArray[np.uint8]:
    """Recover the primary interior lesion mask inside the bright non-vignette aperture."""
    h, w = image_rgb.shape[:2]
    total = float(h * w)
    dist_ap = cv2.distanceTransform(valid_aperture, cv2.DIST_L2, 5)
    max_d = float(dist_ap.max())
    if max_d < 5.0:
        return np.zeros((h, w), dtype=np.uint8)

    rim_margin = min(9.0, max(3.0, 0.09 * max_d))
    inner_ap = (dist_ap >= rim_margin).astype(np.uint8)
    if int(inner_ap.sum()) < int(0.05 * total):
        inner_ap = valid_aperture

    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    ink_px = (hsv[:, :, 0] >= 105) & (hsv[:, :, 0] <= 165) & (hsv[:, :, 1] >= 65) & (hsv[:, :, 2] >= 35)
    glare_px = (hsv[:, :, 2] > 235) & (hsv[:, :, 1] < 35)
    valid_bool = (inner_ap > 0) & (~ink_px) & (~glare_px)
    if int(valid_bool.sum()) < int(0.03 * total):
        valid_bool = inner_ap > 0

    lab = cv2.cvtColor(cv2.GaussianBlur(image_rgb, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
    w_ap = valid_bool.astype(np.float32)
    bg_l = _fast_masked_blur(lab[:, :, 0], w_ap, sigma=32.0)
    bg_a = _fast_masked_blur(lab[:, :, 1], w_ap, sigma=32.0)
    bg_b = _fast_masked_blur(lab[:, :, 2], w_ap, sigma=32.0)

    l_vals = lab[:, :, 0][valid_bool]
    bright_skin = valid_bool & (lab[:, :, 0] >= float(np.percentile(l_vals, 55)))
    if int(bright_skin.sum()) < 25:
        bright_skin = valid_bool
    g_l = float(np.median(lab[:, :, 0][bright_skin]))
    g_a = float(np.median(lab[:, :, 1][bright_skin]))
    g_b = float(np.median(lab[:, :, 2][bright_skin]))

    local_score = np.hypot(
        np.maximum(bg_l - lab[:, :, 0], 0.0),
        1.2 * np.hypot(lab[:, :, 1] - bg_a, lab[:, :, 2] - bg_b),
    )
    global_score = np.hypot(
        np.maximum(g_l - lab[:, :, 0], 0.0),
        1.2 * np.hypot(lab[:, :, 1] - g_a, lab[:, :, 2] - g_b),
    )

    bh, bw = max(2, int(round(h * 0.06))), max(2, int(round(w * 0.06)))
    frame_in = np.zeros((h, w), dtype=bool)
    frame_in[bh : h - bh, bw : w - bw] = True
    cand_bool = valid_bool & frame_in
    if int(cand_bool.sum()) < int(0.03 * total):
        cand_bool = valid_bool

    score = np.where(cand_bool, 0.65 * local_score + 0.35 * global_score, 0.0)
    vals = score[cand_bool]
    if vals.size == 0 or float(vals.max() - vals.min()) < 1e-4:
        return np.zeros((h, w), dtype=np.uint8)

    lo, hi = float(np.percentile(vals, 8)), float(np.percentile(vals, 93))
    if hi - lo < 1e-4:
        lo, hi = float(vals.min()), float(vals.max())
    u8 = np.clip((score - lo) / max(hi - lo, 1e-4) * 255.0, 0, 255).astype(np.uint8)
    otsu_thr, _ = cv2.threshold(u8[cand_bool], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(int(round(otsu_thr * 0.80)), 25)
    seg = ((u8 >= thr) & cand_bool).astype(np.uint8)

    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    seg = np.asarray(cv2.morphologyEx(seg, cv2.MORPH_OPEN, k5), dtype=np.uint8)
    # Close slightly wider gaps to bridge specular glare holes inside pigmented lesions.
    seg = np.asarray(cv2.morphologyEx(seg, cv2.MORPH_CLOSE, k9), dtype=np.uint8)

    nl, lbls, stats, centroids = cv2.connectedComponentsWithStats(seg, connectivity=8)
    if nl <= 1:
        return seg
    ys, xs = np.where(inner_ap > 0)
    acx, acy = float(xs.mean()), float(ys.mean())
    best_lbl = 0
    best_val = -1.0
    for k in range(1, nl):
        area = float(stats[k, cv2.CC_STAT_AREA])
        if area < 0.008 * total:
            continue
        dr = np.hypot(float(centroids[k, 0]) - acx, float(centroids[k, 1]) - acy) / max(max_d, 1.0)
        val = area * np.exp(-2.0 * dr)
        if val > best_val:
            best_val = val
            best_lbl = k
    if best_lbl == 0:
        best_lbl = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1

    out = np.asarray(lbls == best_lbl, dtype=np.uint8)
    cnts, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(out, dtype=np.uint8)
    cv2.drawContours(filled, cnts, -1, 1, thickness=cv2.FILLED)
    return np.asarray(filled, dtype=np.uint8)


def sanitize_evaluation_lesion_mask(
    image_rgb: NDArray[np.uint8],
    raw_mask: NDArray[np.uint8],
) -> NDArray[np.uint8]:
    """Strip dark lens-vignette artifacts from evaluation masks and recover degenerate interior lesions."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
        raise ValueError(f"Expected (H, W, 3) uint8 RGB image, got shape={image_rgb.shape}, dtype={image_rgb.dtype}.")
    mask_u8 = (np.asarray(raw_mask) > 0).astype(np.uint8)
    if mask_u8.shape != image_rgb.shape[:2]:
        raise ValueError(f"mask shape {mask_u8.shape} does not match image shape {image_rgb.shape[:2]}.")

    h, w = image_rgb.shape[:2]
    total = float(h * w)
    vignette = _detect_dark_vignette_mask(image_rgb)
    valid_ap = (1 - vignette).astype(np.uint8)
    vig_ratio = float(vignette.sum()) / total
    raw_sum = float(mask_u8.sum())
    raw_ratio = raw_sum / total

    # Keep valid non-vignette masks untouched so clean dark central lesions retain exact IoU = 1.0.
    if vig_ratio < 0.005:
        if 0.01 <= raw_ratio <= 0.92:
            return mask_u8
        reseg = _resegment_interior_lesion(image_rgb, np.ones((h, w), dtype=np.uint8))
        return reseg if float(reseg.sum()) / total >= 0.01 else mask_u8

    cleaned = (mask_u8 & valid_ap).astype(np.uint8)
    clean_sum = float(cleaned.sum())
    removed_frac = (raw_sum - clean_sum) / max(raw_sum, 1.0)
    clean_ratio = clean_sum / total
    ap_area = max(float(valid_ap.sum()), 1.0)
    ap_fill = clean_sum / ap_area

    if clean_ratio < 0.01 or ap_fill > 0.90 or (removed_frac >= 0.45 and clean_ratio < 0.04):
        reseg = _resegment_interior_lesion(image_rgb, valid_ap)
        if float(reseg.sum()) / total >= 0.01:
            return reseg
    if removed_frac > 0.05:
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        opened = np.asarray(cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, k5), dtype=np.uint8)
        if float(opened.sum()) / total >= 0.01 and float(opened.sum()) / ap_area <= 0.90:
            return opened
        reseg = _resegment_interior_lesion(image_rgb, valid_ap)
        if float(reseg.sum()) / total >= 0.01:
            return reseg
    return mask_u8


def compute_image_artifact_cues(
    image_rgb: NDArray[np.uint8],
    binary_mask: NDArray[np.uint8],
    *,
    sanitize_mask: bool = True,
) -> ImageArtifactCues:
    """Measure quantitative lesion-size, border, dark-corner, hair, ruler, glare, blur, and ink cues."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
        raise ValueError(f"Expected (H, W, 3) uint8 RGB image, got shape={image_rgb.shape}, dtype={image_rgb.dtype}.")
    mask_u8 = (np.asarray(binary_mask) > 0).astype(np.uint8)
    if mask_u8.shape != image_rgb.shape[:2]:
        raise ValueError(f"mask shape {mask_u8.shape} does not match image shape {image_rgb.shape[:2]}.")
    if sanitize_mask:
        mask_u8 = sanitize_evaluation_lesion_mask(image_rgb, mask_u8)

    h, w = image_rgb.shape[:2]
    total_px = float(h * w)
    mask_sum = float(mask_u8.sum())
    mask_area_ratio = mask_sum / total_px

    # Fraction of lesion mask located inside the outer 10% frame band.
    bh10 = max(1, int(round(h * 0.10)))
    bw10 = max(1, int(round(w * 0.10)))
    inner10 = float(mask_u8[bh10 : h - bh10, bw10 : w - bw10].sum())
    border_touch_ratio = (mask_sum - inner10) / mask_sum if mask_sum > 0.0 else 0.0

    # Circular black dermatoscope vignetting concentrated in the outer 15% frame ring.
    bh15 = max(1, int(round(h * 0.15)))
    bw15 = max(1, int(round(w * 0.15)))
    ring_mask = np.ones((h, w), dtype=bool)
    ring_mask[bh15 : h - bh15, bw15 : w - bw15] = False
    dark_px = np.max(image_rgb, axis=2) < 28
    dark_corner_ratio = float(np.mean(dark_px[ring_mask]))

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    hair_score = float(np.mean(blackhat > 22))

    # Straight high-contrast linear ticks/borders capture millimeter rulers and lens markers.
    bh_bin = ((blackhat > 26) & (~(dark_px & ring_mask))).astype(np.uint8) * 255
    lines = cv2.HoughLinesP(bh_bin, rho=1.0, theta=np.pi / 180.0, threshold=22, minLineLength=18, maxLineGap=3)
    ruler_px = 0.0
    if lines is not None and len(lines) > 0:
        for x1, y1, x2, y2 in np.asarray(lines, dtype=np.float64).reshape(-1, 4):
            ruler_px += float(np.hypot(x2 - x1, y2 - y1))
    ruler_score = float(np.clip(ruler_px / (2.0 * (h + w)), 0.0, 1.0))

    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    glare_score = float(np.mean((hsv[:, :, 2] > 235) & (hsv[:, :, 1] < 35)))
    blur_laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Purple/blue surgical skin markings outside the lesion occupy HSV hue [105, 165].
    ink_mask = (
        (hsv[:, :, 0] >= 105) & (hsv[:, :, 0] <= 165) & (hsv[:, :, 1] >= 65) & (hsv[:, :, 2] >= 35) & (mask_u8 == 0)
    )
    ink_marker_score = float(np.mean(ink_mask))

    return ImageArtifactCues(
        mask_area_ratio=round(mask_area_ratio, 6),
        border_touch_ratio=round(float(np.clip(border_touch_ratio, 0.0, 1.0)), 6),
        dark_corner_ratio=round(dark_corner_ratio, 6),
        hair_score=round(hair_score, 6),
        ruler_score=round(ruler_score, 6),
        glare_score=round(glare_score, 6),
        blur_laplacian_var=round(blur_laplacian_var, 2),
        ink_marker_score=round(ink_marker_score, 6),
    )


def compute_gradcam_lesion_overlap(
    heatmap: NDArray[np.floating[Any]],
    binary_mask: NDArray[np.uint8],
    *,
    dilation_px: int = 11,
    image_rgb: NDArray[np.uint8] | None = None,
) -> float:
    """Measure fraction of positive Grad-CAM attribution inside lesion + perilesional border."""
    hm = np.maximum(np.asarray(heatmap, dtype=np.float64), 0.0)
    mask_u8 = (np.asarray(binary_mask) > 0).astype(np.uint8)
    if image_rgb is not None:
        mask_u8 = sanitize_evaluation_lesion_mask(image_rgb, mask_u8)
    if hm.shape != mask_u8.shape:
        mask_u8 = np.asarray(
            cv2.resize(mask_u8, (hm.shape[1], hm.shape[0]), interpolation=cv2.INTER_NEAREST),
            dtype=np.uint8,
        )
    total_mass = float(hm.sum())
    if total_mass <= 1e-12 or int(mask_u8.sum()) == 0:
        return 0.0

    if dilation_px >= 3:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_px, dilation_px))
        perilesional = cv2.dilate(mask_u8, kernel, iterations=1)
    else:
        perilesional = mask_u8
    lesion_mass = float(hm[perilesional > 0].sum())
    return float(np.clip(lesion_mass / total_mass, 0.0, 1.0))


def _crop_mask_to_bbox(
    binary_mask: NDArray[np.uint8],
    bbox: tuple[int, int, int, int],
    output_size: tuple[int, int] = IMAGE_SIZE,
) -> NDArray[np.uint8]:
    """Crop and nearest-resize a ground-truth lesion mask to match an ROI bounding box."""
    x1, y1, x2, y2 = bbox
    cropped = binary_mask[y1:y2, x1:x2]
    if cropped.size == 0:
        cropped = binary_mask
    resized = cv2.resize(cropped, (output_size[1], output_size[0]), interpolation=cv2.INTER_NEAREST)
    return np.asarray((resized > 0).astype(np.uint8), dtype=np.uint8)


def classify_error_taxonomy(
    cues: ImageArtifactCues,
    *,
    true_label: str,
    pred_label: str,
    gradcam_lesion_overlap: float,
    clinical_priority_group: str,
    rescued_by_referral: bool,
    s_refer: float,
    tau_star: float,
) -> tuple[str, str, str]:
    """Assign one of 4 required failure categories and build a concise Vietnamese clinical note."""
    if (
        cues.ink_marker_score >= 0.008
        or cues.ruler_score >= 0.14
        or ((cues.ink_marker_score >= 0.004 or cues.ruler_score >= 0.08) and gradcam_lesion_overlap < 0.72)
    ):
        category = "extrinsic_artifact"
    elif (
        cues.mask_area_ratio < 0.06
        or cues.dark_corner_ratio >= 0.12
        or (cues.border_touch_ratio >= 0.50 and gradcam_lesion_overlap < 0.50)
    ):
        category = "small_or_border_lesion"
    elif cues.hair_score >= 0.015 or cues.glare_score >= 0.015 or cues.blur_laplacian_var < 16.0:
        category = "blur_glare_or_hair"
    else:
        category = "atypical_morphology"

    if clinical_priority_group == "Group_A":
        if rescued_by_referral:
            status_txt = f"Top-1 nhầm {true_label} thành {pred_label} nhưng được cứu qua ngưỡng (s_refer={s_refer:.3f} >= {tau_star:.3f})"
        else:
            status_txt = f"Ca {true_label} bị bỏ sót qua ngưỡng chuyển khám (s_refer={s_refer:.3f} < {tau_star:.3f}, đoán {pred_label})"
    elif clinical_priority_group == "Group_B":
        status_txt = (
            f"Ca lành tính {true_label} bị báo dương giả thành {pred_label} (s_refer={s_refer:.3f} >= {tau_star:.3f})"
        )
    else:
        status_txt = f"Nhầm lẫn cận biên {true_label} thành {pred_label} (s_refer={s_refer:.3f})"

    if category == "extrinsic_artifact":
        reason_txt = (
            f"nhiễu ngoại lai (điểm mực {cues.ink_marker_score:.3f}, thước {cues.ruler_score:.2f}); "
            f"Grad-CAM phủ tổn thương {gradcam_lesion_overlap:.1%}"
        )
    elif category == "small_or_border_lesion":
        reason_txt = (
            f"tổn thương chiếm {cues.mask_area_ratio:.1%} ảnh, chạm viền {cues.border_touch_ratio:.1%}, "
            f"góc tối {cues.dark_corner_ratio:.1%}; Grad-CAM phủ tổn thương {gradcam_lesion_overlap:.1%}"
        )
    elif category == "blur_glare_or_hair":
        reason_txt = (
            f"lông/lóa/mờ (hair={cues.hair_score:.3f}, glare={cues.glare_score:.3f}, "
            f"Laplacian={cues.blur_laplacian_var:.0f}); Grad-CAM phủ tổn thương {gradcam_lesion_overlap:.1%}"
        )
    else:
        reason_txt = (
            f"hình thái giao thoa {true_label}/{pred_label} dù vùng tổn thương rõ "
            f"(diện tích {cues.mask_area_ratio:.1%}, Grad-CAM phủ tổn thương {gradcam_lesion_overlap:.1%})"
        )

    note_vi = f"{status_txt}; {reason_txt}."
    return category, TAXONOMY_LABELS_VI[category], note_vi


def _resolve_raw_asset_path(relative_path: str | Path, *, raw_dir: Path) -> Path:
    """Resolve raw image/mask paths strictly inside raw_dir or its linked images/masks subdir."""
    if isinstance(relative_path, str) and not relative_path.strip():
        raise ValueError("Expected a non-empty relative path.")
    candidate = Path(relative_path)
    if candidate.is_absolute() or candidate.drive or candidate.root or ".." in candidate.parts:
        raise ValueError(f"Expected a safe path relative to {raw_dir}, got: {candidate}")
    try:
        return resolve_relative_path(candidate, root=raw_dir)
    except ValueError:
        if len(candidate.parts) >= 2 and candidate.parts[0] in {"images", "masks"}:
            subdir = raw_dir / candidate.parts[0]
            if subdir.exists():
                return resolve_relative_path(Path(*candidate.parts[1:]), root=subdir)
        raise


def _select_correct_artifact_cases(
    pred_df: pd.DataFrame,
    *,
    raw_dir: Path,
    n_cases: int = 12,
) -> pd.DataFrame:
    """Select correctly predicted test cases with strong artifact cues for Grad-CAM audit."""
    correct_df = pred_df.loc[~pred_df["is_error"]].copy()
    if correct_df.empty:
        return correct_df

    # Score dark-corner, hair/ruler, and ink/glare cues across stratified correctly predicted test cases.
    sampled = correct_df.sort_values(["p_pred", "image"], ascending=[False, True]).head(240).copy()
    cue_rows: list[dict[str, Any]] = []
    for row in sampled.itertuples(index=False):
        img_path = _resolve_raw_asset_path(str(row.image_path), raw_dir=raw_dir)
        mask_path = _resolve_raw_asset_path(str(row.mask_path), raw_dir=raw_dir)
        with Image.open(img_path) as im_h:
            rgb = np.ascontiguousarray(np.asarray(im_h.convert("RGB"), dtype=np.uint8))
        with Image.open(mask_path) as mk_h:
            raw_mask = np.ascontiguousarray((np.asarray(mk_h.convert("L"), dtype=np.uint8) > 0).astype(np.uint8))
        eval_mask = sanitize_evaluation_lesion_mask(rgb, raw_mask)
        cues = compute_image_artifact_cues(rgb, eval_mask, sanitize_mask=False)
        row_dict = cast(dict[str, Any], row._asdict())
        row_dict.update(
            {
                "mask_area_ratio": cues.mask_area_ratio,
                "border_touch_ratio": cues.border_touch_ratio,
                "dark_corner_ratio": cues.dark_corner_ratio,
                "hair_score": cues.hair_score,
                "ruler_score": cues.ruler_score,
                "glare_score": cues.glare_score,
                "blur_laplacian_var": cues.blur_laplacian_var,
                "ink_marker_score": cues.ink_marker_score,
            }
        )
        cue_rows.append(row_dict)

    cue_df = pd.DataFrame(cue_rows)
    used_clusters: set[str] = set()
    used_images: set[str] = set()
    chosen: list[dict[str, Any]] = []

    bucket_specs = [
        (
            "Correct_border_or_dark_corner",
            cue_df.sort_values(["dark_corner_ratio", "border_touch_ratio"], ascending=False),
        ),
        (
            "Correct_hair_or_ruler",
            cue_df.assign(_hr=cue_df["hair_score"] + 0.5 * cue_df["ruler_score"])
            .sort_values("_hr", ascending=False)
            .drop(columns=["_hr"]),
        ),
        (
            "Correct_ink_or_glare",
            cue_df.assign(_ig=cue_df["ink_marker_score"] * 5.0 + cue_df["glare_score"])
            .sort_values("_ig", ascending=False)
            .drop(columns=["_ig"]),
        ),
    ]
    per_bucket = max(1, n_cases // len(bucket_specs))
    for bucket_name, cand_df in bucket_specs:
        picked = _pick_cluster_unique(cand_df, limit=per_bucket, used_clusters=used_clusters, used_images=used_images)
        for item in picked:
            item["clinical_priority_group"] = "Correct_artifact_control"
            item["subgroup_detail"] = bucket_name
            chosen.append(item)

    if len(chosen) < n_cases:
        rem = _pick_cluster_unique(
            cue_df.sort_values(["ink_marker_score", "dark_corner_ratio", "hair_score"], ascending=False),
            limit=n_cases - len(chosen),
            used_clusters=used_clusters,
            used_images=used_images,
        )
        for item in rem:
            item["clinical_priority_group"] = "Correct_artifact_control"
            item["subgroup_detail"] = "Correct_artifact_extra"
            chosen.append(item)

    return pd.DataFrame(chosen).reset_index(drop=True)


def _plot_taxonomy_summary(
    breakdown_df: pd.DataFrame,
    taxonomy_df: pd.DataFrame,
    output_path: Path,
    *,
    dpi: int = 300,
) -> Path:
    """Plot Group A/B/C error breakdown and 4-category failure taxonomy distribution."""
    target = Path(output_path)
    ensure_dir(target.parent)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=dpi, layout="constrained")
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plot_keys = [
        ("mel_to_benign_rescued", "MEL dự đoán lành tính\n(đạt ngưỡng tau*)", OKABE_ITO_PALETTE["bluish_green"]),
        ("mel_to_benign_true_fn", "MEL dự đoán lành tính\n(chưa đạt ngưỡng)", OKABE_ITO_PALETTE["vermillion"]),
        ("non_mel_malignant_fn", "BCC/SCC/AK\n(chưa đạt ngưỡng)", OKABE_ITO_PALETTE["orange"]),
        ("benign_referral_fp", "Ảnh lành tính\nđược đề nghị chuyển khám", OKABE_ITO_PALETTE["blue"]),
        ("intra_malignant_confusion", "Nhầm nội bộ\nnhóm ác tính", OKABE_ITO_PALETTE["reddish_purple"]),
        ("intra_benign_confusion", "Nhầm nội bộ\nnhóm lành tính", OKABE_ITO_PALETTE["sky_blue"]),
    ]
    b_map = breakdown_df.set_index("category_key")["count"].to_dict()
    labels_a = [item[1] for item in plot_keys]
    counts_a = [int(b_map.get(item[0], 0)) for item in plot_keys]
    colors_a = [item[2] for item in plot_keys]

    y1 = np.arange(len(plot_keys))[::-1]
    bars = ax1.barh(y1, counts_a, height=0.64, color=colors_a, edgecolor="#0F172A", linewidth=0.6)
    for bar, cnt in zip(bars, counts_a, strict=True):
        ax1.text(
            cnt + 6,
            bar.get_y() + bar.get_height() / 2.0,
            f"{cnt}",
            va="center",
            ha="left",
            fontsize=9.0,
            fontweight="bold",
        )
    ax1.set_yticks(y1, labels=labels_a, fontsize=8.8)
    ax1.set_xlim(0.0, max(counts_a + [1]) * 1.18)
    ax1.set_xlabel("Số ảnh trên tập test (N = 2,575)")
    ax1.set_title("A. Phân rã sai số theo tác động lâm sàng", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="x", alpha=0.28, linestyle="--")

    groups = ("Group_A", "Group_B", "Group_C")
    group_colors = {
        "Group_A": OKABE_ITO_PALETTE["vermillion"],
        "Group_B": OKABE_ITO_PALETTE["blue"],
        "Group_C": OKABE_ITO_PALETTE["orange"],
    }
    group_labels = {
        "Group_A": "Nhóm A",
        "Group_B": "Nhóm B (Dương tính giả)",
        "Group_C": "Nhóm C (Nội bộ / lớp hiếm)",
    }
    short_cat_labels = {
        "small_or_border_lesion": "1. Nhỏ / sát viền đen",
        "blur_glare_or_hair": "2. Mờ / lóa gel / lông",
        "atypical_morphology": "3. Hình thái không điển hình",
        "extrinsic_artifact": "4. Thước đo / nhãn / mực",
    }

    y2 = np.arange(len(TAXONOMY_ORDER))[::-1]
    left_accum = np.zeros(len(TAXONOMY_ORDER), dtype=np.float64)
    for grp in groups:
        vals = np.array(
            [
                int(
                    (
                        (taxonomy_df["primary_taxonomy_category"] == cat)
                        & (taxonomy_df["clinical_priority_group"] == grp)
                    ).sum()
                )
                for cat in TAXONOMY_ORDER
            ],
            dtype=np.float64,
        )
        ax2.barh(
            y2,
            vals,
            left=left_accum,
            height=0.60,
            color=group_colors[grp],
            edgecolor="#0F172A",
            linewidth=0.6,
            label=group_labels[grp],
        )
        left_accum += vals

    for idx_cat, total_val in enumerate(left_accum):
        ax2.text(
            float(total_val) + 0.3,
            float(y2[idx_cat]),
            f"{int(total_val)}/{len(taxonomy_df)} ({total_val / max(len(taxonomy_df), 1):.0%})",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold",
        )

    ax2.set_yticks(y2, labels=[short_cat_labels[c] for c in TAXONOMY_ORDER], fontsize=8.8)
    ax2.set_xlim(0.0, max(float(left_accum.max()), 1.0) * 1.28)
    ax2.set_xlabel(f"Số ca kiểm định trong mẫu phân tầng (n = {len(taxonomy_df)})")
    ax2.set_title("B. Phân loại 4 nhóm nguyên nhân lỗi", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.2, frameon=True, framealpha=0.95)
    ax2.grid(axis="x", alpha=0.28, linestyle="--")

    fig.suptitle("Tổng hợp phân tích lỗi trên tập kiểm thử bị khóa (ISIC 2019)", fontsize=11.8, fontweight="bold")
    fig.savefig(target, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target


def select_group_a_grid_cases(
    audit_df: pd.DataFrame,
    *,
    max_cases: int = 8,
) -> pd.DataFrame:
    """Select stratified Group A rows balancing missed referral FNs and tau*-rescued MEL cases."""
    if max_cases < 1:
        raise ValueError(f"max_cases must be >= 1, got {max_cases}.")

    group_a = audit_df.loc[audit_df["clinical_priority_group"] == "Group_A"].copy()
    if "case_rank" in group_a.columns:
        group_a = group_a.sort_values("case_rank", ascending=True)
    if group_a.empty or len(group_a) <= max_cases:
        return group_a.reset_index(drop=True)

    rescued_mask = group_a["rescued_by_referral"].astype(bool)
    rescued_df = group_a.loc[rescued_mask]
    mel_fn_df = group_a.loc[(~rescued_mask) & (group_a["true_label"].astype(str) == "MEL")]
    other_fn_df = group_a.loc[(~rescued_mask) & (group_a["true_label"].astype(str) != "MEL")]

    n_rescued = min(len(rescued_df), max_cases // 2)
    n_fn = max_cases - n_rescued

    fn_parts: list[pd.DataFrame] = [mel_fn_df.head(n_fn)]
    fn_taken = len(fn_parts[0])
    if fn_taken < n_fn:
        fn_parts.append(other_fn_df.head(n_fn - fn_taken))

    selected = pd.concat([*fn_parts, rescued_df.head(n_rescued)], ignore_index=False)
    if len(selected) < min(max_cases, len(group_a)):
        remaining = group_a.loc[~group_a.index.isin(selected.index)]
        selected = pd.concat([selected, remaining.head(max_cases - len(selected))], ignore_index=False)
    return selected.reset_index(drop=True)


def _plot_group_a_gradcam_grid(
    audit_df: pd.DataFrame,
    overlays: dict[str, tuple[NDArray[np.uint8], NDArray[np.uint8]]],
    output_path: Path,
    *,
    max_cases: int = 8,
    dpi: int = 300,
) -> Path:
    """Plot paired Original | Grad-CAM tiles for Group A missed and rescued MEL cases."""
    target = Path(output_path)
    ensure_dir(target.parent)

    group_a = select_group_a_grid_cases(audit_df, max_cases=max_cases)
    n_items = len(group_a)
    ncols_pairs = 2
    nrows = max(1, int(np.ceil(n_items / ncols_pairs)))
    ncols = ncols_pairs * 2

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.15 * nrows), dpi=dpi)
    axes_2d = np.atleast_2d(axes).reshape(nrows, ncols)

    for idx in range(nrows * ncols_pairs):
        r = idx // ncols_pairs
        c_pair = idx % ncols_pairs
        ax_orig = axes_2d[r, c_pair * 2]
        ax_cam = axes_2d[r, c_pair * 2 + 1]
        if idx >= n_items:
            ax_orig.axis("off")
            ax_cam.axis("off")
            continue

        row = group_a.iloc[idx]
        img_id = str(row["image"])
        orig_rgb, full_cam_rgb = overlays[img_id]
        ax_orig.imshow(orig_rgb)
        ax_orig.set_title(
            f"{img_id} | True: {row['true_label']} ({row['hospital_source']})", fontsize=8.4, fontweight="bold"
        )
        ax_orig.set_xticks([])
        ax_orig.set_yticks([])

        ax_cam.imshow(full_cam_rgb)
        rescued = bool(row["rescued_by_referral"])
        badge = "Đạt ngưỡng tau*" if rescued else "Chưa đạt ngưỡng"
        color = "#0D7A73" if rescued else "#B91C1C"
        ax_cam.set_title(
            f"Pred: {row['pred_label']} ({row['p_pred']:.1%}) | s_ref={row['s_refer']:.2f}",
            fontsize=8.3,
            fontweight="bold",
            color=color,
        )
        ax_cam.set_xlabel(
            f"{badge} | Phủ tổn thương: {row['gradcam_lesion_overlap']:.1%} | Viền 15%: {row['gradcam_border_focus_ratio']:.1%}",
            fontsize=7.7,
            color="#334155",
        )
        ax_cam.set_xticks([])
        ax_cam.set_yticks([])

    all_mel = bool(group_a.empty or (group_a["true_label"].astype(str) == "MEL").all())
    title_str = (
        "Phân tích Grad-CAM nhóm ưu tiên A: ảnh MEL chưa đạt ngưỡng và ảnh đạt ngưỡng chuyển khám"
        if all_mel
        else "Phân tích Grad-CAM nhóm ưu tiên A: ảnh ác tính chưa đạt ngưỡng và ảnh MEL đạt ngưỡng chuyển khám"
    )
    fig.suptitle(title_str, fontsize=11.4, fontweight="bold", y=0.995)
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(target, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target


def _pick_artifact_cohort_rows(
    cohort_df: pd.DataFrame,
    *,
    is_control: bool,
    limit: int,
    used_images: set[str],
) -> list[dict[str, Any]]:
    """Select stratified rows covering dark border, hair/ruler, and surgical ink within one cohort."""
    if limit <= 0 or cohort_df.empty:
        return []

    work = cohort_df.copy()
    if "case_rank" not in work.columns:
        work["case_rank"] = np.arange(1, len(work) + 1)
    work = work.sort_values("case_rank", ascending=True)
    work["_hr"] = work["hair_score"].astype(float) + 0.5 * work["ruler_score"].astype(float)

    if is_control:
        bucket_specs: tuple[tuple[str, pd.DataFrame, pd.DataFrame], ...] = (
            (
                "dark_border",
                work.loc[work["subgroup_detail"] == "Correct_border_or_dark_corner"].sort_values(
                    ["dark_corner_ratio", "border_touch_ratio", "case_rank"], ascending=[False, False, True]
                ),
                work.sort_values(["dark_corner_ratio", "case_rank"], ascending=[False, True]),
            ),
            (
                "hair_or_ruler",
                work.loc[work["subgroup_detail"] == "Correct_hair_or_ruler"].sort_values(
                    ["_hr", "case_rank"], ascending=[False, True]
                ),
                work.sort_values(["_hr", "case_rank"], ascending=[False, True]),
            ),
            (
                "surgical_ink",
                work.loc[work["subgroup_detail"] == "Correct_ink_or_glare"].sort_values(
                    ["ink_marker_score", "glare_score", "case_rank"], ascending=[False, False, True]
                ),
                work.sort_values(["ink_marker_score", "case_rank"], ascending=[False, True]),
            ),
        )
    else:
        bucket_specs = (
            (
                "dark_border",
                work.loc[work["dark_corner_ratio"] >= 0.12].sort_values(
                    ["dark_corner_ratio", "border_touch_ratio", "case_rank"], ascending=[False, False, True]
                ),
                work.sort_values(
                    ["dark_corner_ratio", "border_touch_ratio", "case_rank"], ascending=[False, False, True]
                ),
            ),
            (
                "hair_or_ruler",
                work.loc[(work["hair_score"] >= 0.015) | (work["ruler_score"] >= 0.02)].sort_values(
                    ["_hr", "case_rank"], ascending=[False, True]
                ),
                work.sort_values(["_hr", "case_rank"], ascending=[False, True]),
            ),
            (
                "surgical_ink",
                work.loc[work["ink_marker_score"] >= 0.008].sort_values(
                    ["ink_marker_score", "glare_score", "case_rank"], ascending=[False, False, True]
                ),
                work.sort_values(["ink_marker_score", "case_rank"], ascending=[False, True]),
            ),
        )

    chosen: list[dict[str, Any]] = []
    for bucket_name, primary_df, fallback_df in bucket_specs:
        if len(chosen) >= limit:
            break
        picked_row: dict[str, Any] | None = None
        for cand_df in (primary_df, fallback_df):
            for row in cand_df.drop(columns=["_hr"]).itertuples(index=False):
                img_id = str(row.image)
                if img_id in used_images:
                    continue
                used_images.add(img_id)
                picked_row = cast(dict[str, Any], row._asdict())
                picked_row["artifact_display_bucket"] = bucket_name
                break
            if picked_row is not None:
                break
        if picked_row is not None:
            chosen.append(picked_row)

    if len(chosen) < limit:
        for row in work.drop(columns=["_hr"]).itertuples(index=False):
            if len(chosen) >= limit:
                break
            img_id = str(row.image)
            if img_id in used_images:
                continue
            used_images.add(img_id)
            extra = cast(dict[str, Any], row._asdict())
            extra["artifact_display_bucket"] = ""
            chosen.append(extra)
    return chosen


def select_artifact_roi_grid_cases(
    audit_df: pd.DataFrame,
    *,
    max_rows: int = 6,
) -> pd.DataFrame:
    """Select stratified error and control rows spanning dark border, hair/ruler, and surgical ink."""
    if max_rows < 1:
        raise ValueError(f"max_rows must be >= 1, got {max_rows}.")

    errors_df = audit_df.loc[audit_df["clinical_priority_group"] != "Correct_artifact_control"]
    controls_df = audit_df.loc[audit_df["clinical_priority_group"] == "Correct_artifact_control"]

    n_err = max_rows // 2
    n_ctrl = max_rows - n_err
    used_images: set[str] = set()
    err_rows = _pick_artifact_cohort_rows(errors_df, is_control=False, limit=n_err, used_images=used_images)
    ctrl_rows = _pick_artifact_cohort_rows(controls_df, is_control=True, limit=n_ctrl, used_images=used_images)

    combined = [*err_rows, *ctrl_rows]
    if len(combined) < max_rows:
        rem = _pick_artifact_cohort_rows(
            audit_df, is_control=False, limit=max_rows - len(combined), used_images=used_images
        )
        combined.extend(rem)
    return pd.DataFrame(combined).head(max_rows).reset_index(drop=True)


def format_artifact_roi_panel_labels(row: Mapping[str, Any]) -> tuple[str, str, str, str]:
    """Format 4 natural Vietnamese panel footers without raw code identifiers or fallback jargon."""
    is_ctrl = str(row["clinical_priority_group"]) == "Correct_artifact_control"
    bucket = str(row.get("artifact_display_bucket", "")).strip()
    if bucket in ARTIFACT_BUCKET_LABELS_VI:
        artifact_vi = ARTIFACT_BUCKET_LABELS_VI[bucket]
    elif is_ctrl:
        artifact_vi = CONTROL_SUBGROUP_LABELS_VI.get(str(row.get("subgroup_detail", "")), "nhiễu ngoại lai")
    else:
        artifact_vi = SHORT_TAXONOMY_LABELS_VI.get(str(row.get("primary_taxonomy_category", "")), "nhiễu ngoại lai")

    status = f"{'Đúng' if is_ctrl else 'Sai'}: {artifact_vi}"
    roi_status = "Giữ toàn ảnh" if bool(row["roi_used_fallback"]) else "Cắt ROI Mini U-Net"
    return (
        f"{row['image']} | Nhãn: {row['true_label']} | {status}",
        f"Ảnh đầy đủ: {row['full_pred']} | Phủ tổn thương: {float(row['gradcam_lesion_overlap']):.1%}",
        roi_status,
        f"ROI: {row['roi_pred']} | Phủ tổn thương: {float(row['roi_gradcam_lesion_overlap']):.1%}",
    )


def _plot_artifact_roi_comparison_grid(
    audit_df: pd.DataFrame,
    tiles: dict[str, tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]],
    output_path: Path,
    *,
    max_rows: int = 6,
    dpi: int = 300,
) -> Path:
    """Plot 4-column comparison: Full RGB | Full Grad-CAM | Mini U-Net ROI | ROI Grad-CAM."""
    target = Path(output_path)
    ensure_dir(target.parent)

    chosen = select_artifact_roi_grid_cases(audit_df, max_rows=max_rows)
    nrows = max(1, len(chosen))
    fig, axes = plt.subplots(nrows, 4, figsize=(13.2, 3.05 * nrows), dpi=dpi)
    axes_2d = np.atleast_2d(axes).reshape(nrows, 4)

    col_headers = [
        "Ảnh gốc (224x224)",
        "Grad-CAM ảnh đầy đủ",
        "Vùng cắt ROI Mini U-Net (+15% biên)",
        "Grad-CAM trên vùng ROI",
    ]
    for c_idx, h_title in enumerate(col_headers):
        axes_2d[0, c_idx].set_title(h_title, fontsize=9.8, fontweight="bold", pad=8)

    for r_idx in range(nrows):
        row = chosen.iloc[r_idx]
        img_id = str(row["image"])
        orig_rgb, full_cam, roi_rgb, roi_cam = tiles[img_id]
        imgs = (orig_rgb, full_cam, roi_rgb, roi_cam)

        footers = format_artifact_roi_panel_labels(row.to_dict())
        for c_idx in range(4):
            ax = axes_2d[r_idx, c_idx]
            ax.imshow(imgs[c_idx])
            ax.set_xlabel(footers[c_idx], fontsize=8.0, color="#0F172A" if c_idx in (0, 3) else "#334155")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "So sánh Grad-CAM ảnh đầy đủ và cắt ROI Mini U-Net trên ca có viền đen, lông/thước đo và vết mực",
        fontsize=11.4,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(target, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target


def run_gradcam_and_roi_audit(
    pred_df: pd.DataFrame,
    *,
    raw_dir: Path = RAW_DATA_DIR,
    gradcam_checkpoint_path: Path = MODELS_DIR / "convnext_multimodal_best.pt",
    mini_unet_path: Path = DEFAULT_UNET_CHECKPOINT_PATH,
    metadata_preprocessor_path: Path = DEFAULT_PREPROCESSOR_PATH,
    temperature: float = 0.974349,
    n_group_a: int = 16,
    n_group_b: int = 10,
    n_group_c: int = 10,
    n_correct_controls: int = 12,
    seed: int = DEFAULT_SEED,
    device: torch.device | str | None = None,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict[str, tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]],
]:
    """Run authentic Grad-CAM and Mini U-Net ROI localization audit on stratified errors and artifact controls."""
    run_device = (
        torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    prep_h3 = MetadataPreprocessor.load(metadata_preprocessor_path)
    gradcam_model, payload = load_model_from_checkpoint(gradcam_checkpoint_path, device=run_device)
    gradcam_backbone = str(payload["backbone_name"])
    is_multimodal = bool(payload.get("is_multimodal", False))
    mini_unet, _ = load_mini_unet(mini_unet_path, device=run_device)
    roi_cfg = RoiCropConfig()

    selected_errors = select_stratified_error_cases(
        pred_df, n_group_a=n_group_a, n_group_b=n_group_b, n_group_c=n_group_c, seed=seed
    )
    selected_controls = _select_correct_artifact_cases(pred_df, raw_dir=raw_dir, n_cases=n_correct_controls)
    selected_controls.insert(
        0, "case_rank", np.arange(len(selected_errors) + 1, len(selected_errors) + len(selected_controls) + 1)
    )

    combined = pd.concat([selected_errors, selected_controls], ignore_index=True)
    meta_matrix = prep_h3.transform(combined)

    audit_records: list[dict[str, Any]] = []
    visual_tiles: dict[str, tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]] = {}

    for idx in range(len(combined)):
        row = combined.iloc[idx]
        img_id = str(row["image"])
        img_path = _resolve_raw_asset_path(str(row["image_path"]), raw_dir=raw_dir)
        mask_path = _resolve_raw_asset_path(str(row["mask_path"]), raw_dir=raw_dir)

        with Image.open(img_path) as im_h:
            rgb = np.ascontiguousarray(np.asarray(im_h.convert("RGB"), dtype=np.uint8))
        with Image.open(mask_path) as mk_h:
            raw_gt_mask = np.ascontiguousarray((np.asarray(mk_h.convert("L"), dtype=np.uint8) > 0).astype(np.uint8))

        gt_mask = sanitize_evaluation_lesion_mask(rgb, raw_gt_mask)
        cues = compute_image_artifact_cues(rgb, gt_mask, sanitize_mask=False)
        meta_vec = np.ascontiguousarray(meta_matrix[idx], dtype=np.float32) if is_multimodal else None

        full_cam = compute_gradcam_for_rgb(
            gradcam_model,
            rgb,
            backbone_name=gradcam_backbone,
            metadata=meta_vec,
            target_class=int(row["pred_label_idx"]),
            temperature=temperature,
            device=run_device,
        )
        full_overlap = compute_gradcam_lesion_overlap(full_cam.heatmap, gt_mask)
        full_p_refer = float(compute_referral_probabilities(full_cam.probs[None, :])[0])

        roi_result, _pred_mask, _prob_map = crop_roi_with_mini_unet(
            rgb, mini_unet, device=run_device, roi_config=roi_cfg, use_amp=True
        )
        roi_gt_mask = gt_mask if roi_result.used_fallback else _crop_mask_to_bbox(gt_mask, roi_result.bbox, IMAGE_SIZE)

        roi_cam = compute_gradcam_for_rgb(
            gradcam_model,
            roi_result.image,
            backbone_name=gradcam_backbone,
            metadata=meta_vec,
            target_class=None,
            temperature=temperature,
            device=run_device,
        )
        roi_overlap = compute_gradcam_lesion_overlap(roi_cam.heatmap, roi_gt_mask)
        roi_p_refer = float(compute_referral_probabilities(roi_cam.probs[None, :])[0])

        group_name = str(row["clinical_priority_group"])
        is_error_case = group_name != "Correct_artifact_control"
        cat_key, cat_vi, note_vi = classify_error_taxonomy(
            cues,
            true_label=str(row["true_label"]),
            pred_label=str(row["pred_label"]),
            gradcam_lesion_overlap=full_overlap,
            clinical_priority_group=group_name,
            rescued_by_referral=bool(row["rescued_by_referral"]),
            s_refer=float(row["s_refer"]),
            tau_star=float(row["tau_star"]),
        )
        if not is_error_case:
            ctrl_label = CONTROL_SUBGROUP_LABELS_VI.get(str(row["subgroup_detail"]), "nhiễu ngoại lai")
            note_vi = (
                f"Ca đúng {row['true_label']} có {ctrl_label}; "
                f"Grad-CAM đầy đủ phủ tổn thương {full_overlap:.1%}, ROI phủ {roi_overlap:.1%}."
            )

        visual_tiles[img_id] = (rgb, overlay_gradcam(rgb, full_cam.heatmap), roi_result.image, roi_cam.overlay_rgb)

        lesion_raw = row["lesion_id"]
        lesion_str = "" if pd.isna(lesion_raw) else str(lesion_raw).strip()
        age_raw = row["age_approx"]
        age_val = float(age_raw) if not pd.isna(age_raw) else float("nan")
        sex_val = "unknown" if pd.isna(row["sex"]) else str(row["sex"]).strip()
        site_val = "unknown" if pd.isna(row["anatom_site_general"]) else str(row["anatom_site_general"]).strip()

        audit_records.append(
            {
                "case_rank": int(row["case_rank"]),
                "is_error": is_error_case,
                "clinical_priority_group": group_name,
                "subgroup_detail": str(row["subgroup_detail"]),
                "image": img_id,
                "lesion_id": lesion_str,
                "cluster_id": str(row["cluster_id"]),
                "hospital_source": str(row["hospital_source"]),
                "age_approx": age_val,
                "sex": sex_val,
                "anatom_site_general": site_val,
                "true_label": str(row["true_label"]),
                "pred_label": str(row["pred_label"]),
                "p_true": round(float(row["p_true"]), 6),
                "p_pred": round(float(row["p_pred"]), 6),
                "s_refer": round(float(row["s_refer"]), 6),
                "tau_star": round(float(row["tau_star"]), 6),
                "refer_recommended": bool(row["refer_recommended"]),
                "rescued_by_referral": bool(row["rescued_by_referral"]),
                "mask_area_ratio": cues.mask_area_ratio,
                "border_touch_ratio": cues.border_touch_ratio,
                "dark_corner_ratio": cues.dark_corner_ratio,
                "hair_score": cues.hair_score,
                "ruler_score": cues.ruler_score,
                "glare_score": cues.glare_score,
                "blur_laplacian_var": cues.blur_laplacian_var,
                "ink_marker_score": cues.ink_marker_score,
                "gradcam_lesion_overlap": round(full_overlap, 6),
                "gradcam_border_focus_ratio": round(full_cam.border_focus_ratio, 6),
                "gradcam_lesion_focused": bool(full_overlap >= 0.50),
                "full_pred": full_cam.predicted_class_name,
                "full_p_refer": round(full_p_refer, 6),
                "roi_used_fallback": bool(roi_result.used_fallback),
                "roi_gradcam_lesion_overlap": round(roi_overlap, 6),
                "roi_gradcam_border_focus_ratio": round(roi_cam.border_focus_ratio, 6),
                "roi_gradcam_lesion_focused": bool(roi_overlap >= 0.50),
                "roi_pred": roi_cam.predicted_class_name,
                "roi_p_refer": round(roi_p_refer, 6),
                "primary_taxonomy_category": cat_key,
                "primary_taxonomy_vi": cat_vi,
                "clinical_technical_note_vi": note_vi,
            }
        )

    audit_df = pd.DataFrame(audit_records)
    taxonomy_df = audit_df.loc[audit_df["is_error"]].drop(columns=["is_error"]).reset_index(drop=True)
    return taxonomy_df, audit_df, visual_tiles


@torch.inference_mode()
def extract_multimodal_tta_visual_features(
    model: nn.Module,
    images_rgb: Sequence[NDArray[np.uint8]],
    *,
    backbone_name: str,
    device: torch.device,
    use_tta: bool = True,
    batch_size: int = 16,
) -> Tensor:
    """Cache backbone features across 4x TTA views once so counterfactual metadata sweeps skip conv passes."""
    if not images_rgb:
        raise ValueError("images_rgb cannot be empty.")

    transform = build_transforms(split="val", backbone_name=backbone_name, aug_level="none", image_size=IMAGE_SIZE)
    tensors = torch.stack([cast(Tensor, transform(image=img)["image"]) for img in images_rgb], dim=0)

    was_training = model.training
    model.eval()
    chunks: list[Tensor] = []
    try:
        for start in range(0, len(tensors), batch_size):
            batch_img = tensors[start : start + batch_size].to(device)
            views = apply_symmetric_tta_views(batch_img) if use_tta else (batch_img,)
            view_feats: list[Tensor] = []
            for view in views:
                backbone = cast(nn.Module, getattr(model, "backbone", model))
                v_img = backbone(view)
                if v_img.ndim > 2:
                    v_img = torch.flatten(v_img, 1)
                view_feats.append(v_img.float().cpu())
            chunks.append(torch.stack(view_feats, dim=1))
    finally:
        if was_training:
            model.train()
    return torch.cat(chunks, dim=0)


@torch.inference_mode()
def score_multimodal_from_cached_features(
    model: MultimodalLesionClassifier,
    cached_tta_feats: Tensor,
    meta_matrix: NDArray[np.float32],
    *,
    device: torch.device,
) -> NDArray[np.float32]:
    """Compute exact 4x TTA logits from cached visual embeddings and counterfactual metadata."""
    if cached_tta_feats.ndim != 3:
        raise ValueError(f"Expected cached_tta_feats shape (N, V, D), got {tuple(cached_tta_feats.shape)}.")
    n_samples, n_views, _ = cached_tta_feats.shape
    if meta_matrix.shape[0] != n_samples:
        raise ValueError(f"meta_matrix rows ({meta_matrix.shape[0]}) != cached_tta_feats ({n_samples}).")

    was_training = model.training
    model.eval()
    try:
        meta_t = torch.as_tensor(meta_matrix, dtype=torch.float32, device=device)
        v_meta = model.meta_mlp(meta_t)
        accum: Tensor | None = None
        for view_idx in range(n_views):
            v_img = cached_tta_feats[:, view_idx, :].to(device)
            concat_raw = torch.cat([v_img, v_meta], dim=1)
            if model.gate_proj is not None:
                gate = torch.sigmoid(model.gate_proj(concat_raw))
                fused = torch.cat([v_img, gate * v_meta], dim=1)
            else:
                fused = concat_raw
            view_logits = model.classifier(fused).float()
            accum = view_logits if accum is None else (accum + view_logits)
        assert accum is not None
        mean_logits = (accum / float(n_views)).cpu().numpy().astype(np.float32)
        return np.ascontiguousarray(mean_logits, dtype=np.float32)
    finally:
        if was_training:
            model.train()


@torch.inference_mode()
def _predict_visual_only_tta_logits(
    model: nn.Module,
    images_rgb: Sequence[NDArray[np.uint8]],
    *,
    backbone_name: str,
    device: torch.device,
    use_tta: bool = True,
    batch_size: int = 16,
) -> NDArray[np.float32]:
    """Run deterministic 4x TTA inference for a visual-only checkpoint."""
    transform = build_transforms(split="val", backbone_name=backbone_name, aug_level="none", image_size=IMAGE_SIZE)
    tensors = torch.stack([cast(Tensor, transform(image=img)["image"]) for img in images_rgb], dim=0)
    was_training = model.training
    model.eval()
    chunks: list[NDArray[np.float32]] = []
    try:
        for start in range(0, len(tensors), batch_size):
            batch_img = tensors[start : start + batch_size].to(device)
            views = apply_symmetric_tta_views(batch_img) if use_tta else (batch_img,)
            accum: Tensor | None = None
            for view in views:
                logits: Tensor = model(view).float()
                accum = logits if accum is None else (accum + logits)
            assert accum is not None
            chunks.append((accum / float(len(views))).cpu().numpy().astype(np.float32))
    finally:
        if was_training:
            model.train()
    return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)


def run_palms_soles_counterfactual_audit(
    test_df: pd.DataFrame,
    test_logits: NDArray[np.floating[Any]],
    *,
    raw_dir: Path = RAW_DATA_DIR,
    calibration_temp_path: Path = DEFAULT_CALIBRATION_TEMP_PATH,
    referral_config_path: Path = DEFAULT_REFERRAL_CONFIG_PATH,
    metadata_preprocessor_path: Path = DEFAULT_PREPROCESSOR_PATH,
    image_only_convnext_path: Path = DEFAULT_IMAGE_ONLY_CONVNEXT_CKPT,
    image_only_effb0_path: Path = DEFAULT_IMAGE_ONLY_EFFB0_CKPT,
    figure_output_path: Path = DEFAULT_PALMS_SOLES_FIG_PATH,
    device: torch.device | str | None = None,
    dpi: int = 300,
) -> pd.DataFrame:
    """Measure counterfactual site shifts and source-stratified NV FPR on all test palms/soles cases."""
    run_device = (
        torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    cal_cfg = load_calibration_temp_json(calibration_temp_path)
    ref_cfg = load_referral_config(referral_config_path)
    prep_h3 = MetadataPreprocessor.load(metadata_preprocessor_path)
    temperature = float(cal_cfg["temperature"])
    tau_star = float(ref_cfg["tau_star"])
    use_tta = bool(cal_cfg.get("use_tta", True))

    site_norm = test_df["anatom_site_general"].astype(str).str.strip().str.lower()
    ps_mask = (site_norm == "palms/soles").to_numpy()
    ps_df = test_df.loc[ps_mask].reset_index(drop=True)
    if ps_df.empty:
        raise ValueError("No test rows found with anatom_site_general == 'palms/soles'.")
    ps_locked_logits = np.asarray(test_logits, dtype=np.float32)[ps_mask]
    ps_sources = infer_hospital_source(ps_df).to_numpy(dtype=str)

    images_rgb: list[NDArray[np.uint8]] = []
    gt_masks: list[NDArray[np.uint8]] = []
    for row in ps_df.itertuples(index=False):
        with Image.open(_resolve_raw_asset_path(str(row.image_path), raw_dir=raw_dir)) as im_h:
            img_rgb = np.ascontiguousarray(np.asarray(im_h.convert("RGB"), dtype=np.uint8))
        with Image.open(_resolve_raw_asset_path(str(row.mask_path), raw_dir=raw_dir)) as mk_h:
            raw_mk = np.ascontiguousarray((np.asarray(mk_h.convert("L"), dtype=np.uint8) > 0).astype(np.uint8))
        images_rgb.append(img_rgb)
        gt_masks.append(sanitize_evaluation_lesion_mask(img_rgb, raw_mk))

    raw_ckpts = [str(p) for p in cal_cfg["checkpoints"]]
    raw_weights = [float(w) for w in cal_cfg["weights"]]

    mm_cache: list[tuple[MultimodalLesionClassifier, Tensor, float]] = []
    vis_logits_cache: list[tuple[NDArray[np.float32], float]] = []
    gradcam_model: nn.Module | None = None
    gradcam_backbone = "convnext_tiny"

    for rel_ckpt, weight in zip(raw_ckpts, raw_weights, strict=True):
        ckpt_path = resolve_relative_path(rel_ckpt)
        model, payload = load_model_from_checkpoint(ckpt_path, device=run_device)
        bb = str(payload["backbone_name"])
        if bool(payload.get("is_multimodal", False)):
            assert isinstance(model, MultimodalLesionClassifier)
            feats = extract_multimodal_tta_visual_features(
                model, images_rgb, backbone_name=bb, device=run_device, use_tta=use_tta
            )
            mm_cache.append((model, feats, weight))
            if gradcam_model is None and "convnext" in bb:
                gradcam_model = model
                gradcam_backbone = bb
        else:
            vis_logits = _predict_visual_only_tta_logits(
                model, images_rgb, backbone_name=bb, device=run_device, use_tta=use_tta
            )
            vis_logits_cache.append((vis_logits, weight))

    # Build encoded counterfactual metadata matrices and verify canonical site categories remain distinct.
    meta_by_site: dict[str, NDArray[np.float32]] = {}
    for site_value, _label in PALMS_SOLES_INTERVENTIONS:
        cf_df = ps_df.copy()
        cf_df["anatom_site_general"] = site_value
        meta_by_site[site_value] = prep_h3.transform(cf_df)

    if np.allclose(meta_by_site["anterior torso"], meta_by_site["unknown"]):
        raise RuntimeError("Counterfactual 'anterior torso' collapsed to 'unknown' in MetadataPreprocessor.")

    probs_by_site: dict[str, NDArray[np.float64]] = {}
    logits_by_site: dict[str, NDArray[np.float32]] = {}
    for site_value, _label in PALMS_SOLES_INTERVENTIONS:
        model_logits: list[NDArray[np.float32]] = [arr for arr, _w in vis_logits_cache]
        model_weights: list[float] = [w for _arr, w in vis_logits_cache]
        meta_mat = meta_by_site[site_value]
        for mm_model, feats, w in mm_cache:
            model_logits.append(score_multimodal_from_cached_features(mm_model, feats, meta_mat, device=run_device))
            model_weights.append(w)
        blended = combine_model_logits(model_logits, weights=model_weights)
        logits_by_site[site_value] = blended
        probs_by_site[site_value] = apply_temperature_scaling(blended, temperature)

    ps_locked_probs = apply_temperature_scaling(ps_locked_logits, temperature)
    max_baseline_diff = float(np.max(np.abs(logits_by_site["palms/soles"] - ps_locked_logits)))
    max_prob_diff = float(np.max(np.abs(probs_by_site["palms/soles"] - ps_locked_probs)))
    if max_baseline_diff > 0.03 or max_prob_diff > 0.005:
        raise RuntimeError(
            "Reconstructed palms/soles ensemble diverged from locked test_logits.npz "
            f"(max_logit_diff={max_baseline_diff:.4f}, max_prob_diff={max_prob_diff:.4f})."
        )

    mel_idx = CLASS_TO_IDX["MEL"]
    nv_idx = CLASS_TO_IDX["NV"]
    y_true = ps_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    nv_mask = y_true == nv_idx
    mel_mask = y_true == mel_idx
    mal_mask = np.isin(y_true, REFERRAL_CLASS_INDICES)

    base_probs = probs_by_site["palms/soles"]
    base_p_mel = base_probs[:, mel_idx]
    base_s_refer = compute_referral_probabilities(base_probs)

    rows: list[dict[str, Any]] = []
    for site_value, display_name in PALMS_SOLES_INTERVENTIONS:
        probs_cf = probs_by_site[site_value]
        p_mel = probs_cf[:, mel_idx]
        s_refer = compute_referral_probabilities(probs_cf)
        y_pred = probs_cf.argmax(axis=1)
        referred = s_refer >= tau_star

        delta_mel = p_mel - base_p_mel
        delta_ref = s_refer - base_s_refer
        if site_value == "palms/soles":
            p_wilcoxon_mel = float("nan")
            p_wilcoxon_ref = float("nan")
        else:
            p_wilcoxon_mel = float(stats.wilcoxon(delta_mel).pvalue) if np.any(delta_mel != 0.0) else 1.0
            p_wilcoxon_ref = float(stats.wilcoxon(delta_ref).pvalue) if np.any(delta_ref != 0.0) else 1.0

        nv_bcn = nv_mask & (ps_sources == "BCN")
        nv_ham = nv_mask & (ps_sources == "HAM")

        rows.append(
            {
                "model_or_condition": "Ensemble 4 models (Multimodal)",
                "intervention_site": site_value,
                "display_label": display_name,
                "n_images": len(ps_df),
                "n_mel": int(mel_mask.sum()),
                "n_nv": int(nv_mask.sum()),
                "mean_p_mel": round(float(p_mel.mean()), 6),
                "mean_delta_p_mel": round(float(delta_mel.mean()), 6),
                "median_delta_p_mel": round(float(np.median(delta_mel)), 6),
                "mean_delta_p_mel_nv": round(float(delta_mel[nv_mask].mean()), 6),
                "mean_delta_p_mel_mel": round(float(delta_mel[mel_mask].mean()), 6),
                "wilcoxon_p_mel": p_wilcoxon_mel,
                "mean_s_refer": round(float(s_refer.mean()), 6),
                "mean_delta_s_refer": round(float(delta_ref.mean()), 6),
                "wilcoxon_p_refer": p_wilcoxon_ref,
                "mel_sensitivity": round(float(referred[mel_mask].mean()), 6),
                "malignant_sensitivity": round(float(referred[mal_mask].mean()), 6),
                "nv_referral_fpr_all": round(float(referred[nv_mask].mean()), 6),
                "nv_referral_fpr_bcn": round(float(referred[nv_bcn].mean()), 6) if nv_bcn.any() else float("nan"),
                "nv_referral_fpr_ham": round(float(referred[nv_ham].mean()), 6) if nv_ham.any() else float("nan"),
                "nv_argmax_mel_fpr_all": round(float((y_pred[nv_mask] == mel_idx).mean()), 6),
                "max_baseline_logit_diff": round(max_baseline_diff, 6),
            }
        )

    # Compare image-only checkpoints (no metadata branch) on the exact same 92 palms/soles images.
    for label_vis, vis_ckpt in (
        ("ConvNeXt-Tiny (Image-only)", image_only_convnext_path),
        ("EffNet-B0 (Image-only)", image_only_effb0_path),
    ):
        if not vis_ckpt.is_file():
            continue
        vis_model, vis_payload = load_model_from_checkpoint(vis_ckpt, device=run_device)
        vis_bb = str(vis_payload["backbone_name"])
        vis_lg = _predict_visual_only_tta_logits(
            vis_model, images_rgb, backbone_name=vis_bb, device=run_device, use_tta=use_tta
        )
        vis_probs = apply_temperature_scaling(vis_lg, temperature)
        vis_s_ref = compute_referral_probabilities(vis_probs)
        vis_pred = vis_probs.argmax(axis=1)
        vis_ref = vis_s_ref >= tau_star
        nv_bcn = nv_mask & (ps_sources == "BCN")
        nv_ham = nv_mask & (ps_sources == "HAM")
        rows.append(
            {
                "model_or_condition": label_vis,
                "intervention_site": "image_only",
                "display_label": label_vis,
                "n_images": len(ps_df),
                "n_mel": int(mel_mask.sum()),
                "n_nv": int(nv_mask.sum()),
                "mean_p_mel": round(float(vis_probs[:, mel_idx].mean()), 6),
                "mean_delta_p_mel": float("nan"),
                "median_delta_p_mel": float("nan"),
                "mean_delta_p_mel_nv": float("nan"),
                "mean_delta_p_mel_mel": float("nan"),
                "wilcoxon_p_mel": float("nan"),
                "mean_s_refer": round(float(vis_s_ref.mean()), 6),
                "mean_delta_s_refer": float("nan"),
                "wilcoxon_p_refer": float("nan"),
                "mel_sensitivity": round(float(vis_ref[mel_mask].mean()), 6),
                "malignant_sensitivity": round(float(vis_ref[mal_mask].mean()), 6),
                "nv_referral_fpr_all": round(float(vis_ref[nv_mask].mean()), 6),
                "nv_referral_fpr_bcn": round(float(vis_ref[nv_bcn].mean()), 6) if nv_bcn.any() else float("nan"),
                "nv_referral_fpr_ham": round(float(vis_ref[nv_ham].mean()), 6) if nv_ham.any() else float("nan"),
                "nv_argmax_mel_fpr_all": round(float((vis_pred[nv_mask] == mel_idx).mean()), 6),
                "max_baseline_logit_diff": round(max_baseline_diff, 6),
            }
        )

    cf_df = pd.DataFrame(rows)

    # Generate counterfactual shift + acral Grad-CAM inspection figure.
    ensure_dir(Path(figure_output_path).parent)
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.2), dpi=dpi, layout="constrained")
    ax_box, ax_fpr = axes[0, 0], axes[0, 1]
    for ax in (ax_box, ax_fpr):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    shift_labels = ["anterior torso", "lower extremity", "unknown"]
    mel_shifts = [probs_by_site[s][:, mel_idx] - base_p_mel for s in shift_labels]
    ref_shifts = [compute_referral_probabilities(probs_by_site[s]) - base_s_refer for s in shift_labels]
    positions = np.arange(len(shift_labels))
    w = 0.34
    bp1 = ax_box.boxplot(
        mel_shifts,
        positions=positions - w / 2,
        widths=0.28,
        patch_artist=True,
        boxprops={"facecolor": OKABE_ITO_PALETTE["vermillion"], "alpha": 0.78},
        medianprops={"color": "#0F172A", "linewidth": 1.6},
    )
    bp2 = ax_box.boxplot(
        ref_shifts,
        positions=positions + w / 2,
        widths=0.28,
        patch_artist=True,
        boxprops={"facecolor": OKABE_ITO_PALETTE["blue"], "alpha": 0.78},
        medianprops={"color": "#0F172A", "linewidth": 1.6},
    )
    ax_box.axhline(0.0, color="#334155", linestyle="--", linewidth=1.1)
    ax_box.set_xticks(positions, labels=[f"-> {s}" for s in shift_labels], fontsize=9.0)
    ax_box.set_ylabel("Chênh lệch xác suất sau can thiệp")
    ax_box.set_title("A. Can thiệp phản thực tế giữ nguyên pixel (N = 92)", fontsize=10.3, fontweight="bold")
    ax_box.legend(
        [bp1["boxes"][0], bp2["boxes"][0]],
        ["Delta P(MEL)", "Delta s_refer"],
        loc="lower left",
        fontsize=8.5,
    )
    ax_box.grid(axis="y", alpha=0.28, linestyle="--")

    # Panel B: true NV referral FPR by intervention vs image-only ConvNeXt-Tiny.
    bar_rows = cf_df.loc[cf_df["nv_referral_fpr_all"].notna()].copy()
    y_b = np.arange(len(bar_rows))[::-1]
    fpr_vals = bar_rows["nv_referral_fpr_all"].to_numpy(dtype=np.float64) * 100.0
    bar_colors = [
        OKABE_ITO_PALETTE["vermillion"]
        if lbl == "palms/soles (Gốc)"
        else (OKABE_ITO_PALETTE["bluish_green"] if "Image-only" in lbl else OKABE_ITO_PALETTE["blue"])
        for lbl in bar_rows["display_label"].tolist()
    ]
    bars_b = ax_fpr.barh(y_b, fpr_vals, height=0.58, color=bar_colors, edgecolor="#0F172A", linewidth=0.6)
    for bar, val in zip(bars_b, fpr_vals, strict=True):
        ax_fpr.text(
            val + 1.0,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold",
        )
    ax_fpr.set_yticks(y_b, labels=bar_rows["display_label"].tolist(), fontsize=8.8)
    ax_fpr.set_xlim(0.0, max(float(fpr_vals.max()), 1.0) * 1.24)
    ax_fpr.set_xlabel("Tỷ lệ dương tính giả trên nốt ruồi NV thật tại palms/soles (%)")
    ax_fpr.set_title("B. Dương tính giả NV thật (n=38) theo can thiệp và bản chỉ ảnh", fontsize=10.3, fontweight="bold")
    ax_fpr.grid(axis="x", alpha=0.28, linestyle="--")

    # Bottom row: Grad-CAM on 1 true MEL and 1 false-positive NV at palms/soles.
    ex_indices: list[tuple[int, str]] = []
    if mel_mask.any():
        mel_pos = int(np.where(mel_mask)[0][int(np.argmax(base_p_mel[mel_mask]))])
        ex_indices.append((mel_pos, "MEL đầu chi đúng"))
    nv_fp_cand = np.where(nv_mask & (base_s_refer >= tau_star))[0]
    if len(nv_fp_cand) > 0:
        nv_pos = int(nv_fp_cand[int(np.argmax(base_s_refer[nv_fp_cand]))])
        ex_indices.append((nv_pos, "NV lòng bàn chân dương giả"))

    for slot, (pos, tag) in enumerate(ex_indices[:2]):
        ax_img = axes[1, slot]
        if gradcam_model is not None:
            cam_res = compute_gradcam_for_rgb(
                gradcam_model,
                images_rgb[pos],
                backbone_name=gradcam_backbone,
                metadata=meta_by_site["palms/soles"][pos],
                target_class=mel_idx,
                temperature=temperature,
                device=run_device,
            )
            overlap = compute_gradcam_lesion_overlap(cam_res.heatmap, gt_masks[pos])
            logger.info(
                "Palms/soles Grad-CAM tile (%s): %s | orig P(MEL)=%.4f | torso P(MEL)=%.4f | overlap=%.4f",
                tag,
                ps_df.iloc[pos]["image"],
                base_p_mel[pos],
                probs_by_site["anterior torso"][pos, mel_idx],
                overlap,
            )
            ax_img.imshow(cam_res.overlay_rgb)
            ax_img.set_title(
                f"{ps_df.iloc[pos]['image']} | {tag} ({ps_sources[pos]})",
                fontsize=9.4,
                fontweight="bold",
            )
            ax_img.set_xlabel(
                f"P(MEL) gốc={base_p_mel[pos]:.2f} | ->torso={probs_by_site['anterior torso'][pos, mel_idx]:.2f} | Phủ tổn thương={overlap:.1%}",
                fontsize=8.4,
            )
        else:
            ax_img.imshow(images_rgb[pos])
            ax_img.set_title(f"{ps_df.iloc[pos]['image']} | {tag}", fontsize=9.4, fontweight="bold")
        ax_img.set_xticks([])
        ax_img.set_yticks([])

    fig.suptitle(
        "Kiểm chứng học đường tắt vị trí palms/soles trên tập test (92 ảnh: 45 MEL, 38 NV, 7 SCC, 2 BKL)",
        fontsize=11.6,
        fontweight="bold",
    )
    fig.savefig(figure_output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return cf_df


def run_full_w71_error_and_shortcut_audit(
    *,
    labels_path: Path = LABELS_CSV_PATH,
    raw_dir: Path = RAW_DATA_DIR,
    test_logits_path: Path = DEFAULT_TEST_LOGITS_PATH,
    calibration_temp_path: Path = DEFAULT_CALIBRATION_TEMP_PATH,
    referral_config_path: Path = DEFAULT_REFERRAL_CONFIG_PATH,
    metadata_preprocessor_path: Path = DEFAULT_PREPROCESSOR_PATH,
    gradcam_checkpoint_path: Path = MODELS_DIR / "convnext_multimodal_best.pt",
    mini_unet_path: Path = DEFAULT_UNET_CHECKPOINT_PATH,
    output_tables_dir: Path = TABLES_DIR,
    output_figures_dir: Path = FIGURES_DIR,
    seed: int = DEFAULT_SEED,
    dpi: int = 300,
) -> ErrorAnalysisArtifacts:
    """Execute full W7.1 test error taxonomy, Grad-CAM/ROI audit, and palms/soles counterfactual audit."""
    t0 = time.perf_counter()
    seed_everything(seed)
    apply_publication_style(figure_dpi=110, savefig_dpi=dpi)

    cal_cfg = load_calibration_temp_json(calibration_temp_path)
    ref_cfg = load_referral_config(referral_config_path)
    temperature = float(cal_cfg["temperature"])
    tau_star = float(ref_cfg["tau_star"])

    labels_df = load_verified_labels(labels_path=labels_path, expected_splits=EXPECTED_SPLIT_COUNTS)
    test_df = labels_df.loc[labels_df["split"] == "test"].reset_index(drop=True)
    expected_ids = test_df["image"].astype(str).str.strip().to_numpy(dtype=str)
    expected_labels = test_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)

    test_npz = load_h4_logits_npz(
        test_logits_path,
        expected_image_ids=expected_ids,
        expected_labels=expected_labels,
    )
    pred_df = build_test_prediction_frame(
        test_df,
        test_npz["logits"],
        temperature=temperature,
        tau_star=tau_star,
    )
    breakdown_df = summarize_test_error_breakdown(pred_df)

    taxonomy_df, gradcam_roi_df, visual_tiles = run_gradcam_and_roi_audit(
        pred_df,
        raw_dir=raw_dir,
        gradcam_checkpoint_path=gradcam_checkpoint_path,
        mini_unet_path=mini_unet_path,
        metadata_preprocessor_path=metadata_preprocessor_path,
        temperature=temperature,
        seed=seed,
    )

    tables_dir = Path(output_tables_dir)
    figures_dir = Path(output_figures_dir)
    taxonomy_csv = tables_dir / DEFAULT_ERROR_TAXONOMY_CSV_PATH.name
    gradcam_roi_csv = tables_dir / DEFAULT_GRADCAM_ROI_AUDIT_CSV_PATH.name
    palms_cf_csv = tables_dir / DEFAULT_PALMS_SOLES_CF_CSV_PATH.name
    taxonomy_fig = figures_dir / DEFAULT_ERROR_TAXONOMY_FIG_PATH.name
    group_a_fig = figures_dir / DEFAULT_GROUP_A_GRADCAM_FIG_PATH.name
    artifact_roi_fig = figures_dir / DEFAULT_ARTIFACT_ROI_GRADCAM_FIG_PATH.name
    palms_fig = figures_dir / DEFAULT_PALMS_SOLES_FIG_PATH.name

    palms_soles_cf_df = run_palms_soles_counterfactual_audit(
        test_df,
        test_npz["logits"],
        raw_dir=raw_dir,
        calibration_temp_path=calibration_temp_path,
        referral_config_path=referral_config_path,
        metadata_preprocessor_path=metadata_preprocessor_path,
        figure_output_path=palms_fig,
        dpi=dpi,
    )

    _save_csv_atomically(taxonomy_df, taxonomy_csv)
    _save_csv_atomically(gradcam_roi_df, gradcam_roi_csv)
    _save_csv_atomically(palms_soles_cf_df, palms_cf_csv)

    _plot_taxonomy_summary(breakdown_df, taxonomy_df, taxonomy_fig, dpi=dpi)
    group_a_overlays = {img_id: (vals[0], vals[1]) for img_id, vals in visual_tiles.items()}
    _plot_group_a_gradcam_grid(gradcam_roi_df, group_a_overlays, group_a_fig, dpi=dpi)
    _plot_artifact_roi_comparison_grid(gradcam_roi_df, visual_tiles, artifact_roi_fig, dpi=dpi)

    output_paths = {
        "error_taxonomy_csv": taxonomy_csv,
        "gradcam_roi_audit_csv": gradcam_roi_csv,
        "palms_soles_counterfactual_csv": palms_cf_csv,
        "error_taxonomy_fig": taxonomy_fig,
        "group_a_gradcam_fig": group_a_fig,
        "artifact_roi_gradcam_fig": artifact_roi_fig,
        "palms_soles_fig": palms_fig,
    }
    runtime_sec = time.perf_counter() - t0
    logger.info("Completed W7.1 error & counterfactual audits in %.2fs.", runtime_sec)
    return ErrorAnalysisArtifacts(
        breakdown_df=breakdown_df,
        taxonomy_df=taxonomy_df,
        gradcam_roi_df=gradcam_roi_df,
        palms_soles_cf_df=palms_soles_cf_df,
        output_paths=output_paths,
        runtime_sec=runtime_sec,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running locked W7.1 test error, Grad-CAM/ROI, and palms/soles audits."""
    parser = argparse.ArgumentParser(description="Run W7.1 test error analysis, Grad-CAM/ROI, and palms/soles audits.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args(argv)

    result = run_full_w71_error_and_shortcut_audit(seed=args.seed, dpi=args.dpi)
    print(
        f"COMPLETED W7.1 ERROR AUDIT in {result.runtime_sec:.2f}s | "
        f"taxonomy_rows={len(result.taxonomy_df)} | "
        f"gradcam_roi_rows={len(result.gradcam_roi_df)} | "
        f"palms_cf_rows={len(result.palms_soles_cf_df)}"
    )
    for key, path in result.output_paths.items():
        print(f"  {key}: {format_display_path(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

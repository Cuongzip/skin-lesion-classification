"""Test error analysis, Grad-CAM/ROI localization audit, and palms/soles counterfactual audit."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from PIL import Image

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
    REFERRAL_CLASSES,
    TABLES_DIR,
)
from src.data.eda import infer_hospital_source
from src.data.leakage_check import load_verified_labels
from src.evaluation.audits.palms_soles_audit import (
    DEFAULT_PALMS_SOLES_CF_CSV_PATH,
    DEFAULT_PALMS_SOLES_FIG_PATH,
    run_palms_soles_counterfactual_audit,
)
from src.evaluation.bootstrap import build_cluster_ids_from_df
from src.evaluation.calibration import (
    DEFAULT_CALIBRATION_TEMP_PATH,
    apply_temperature_scaling,
    load_calibration_temp_json,
    load_h4_logits_npz,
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
    CONTROL_SUBGROUP_LABELS_VI,
    plot_artifact_roi_comparison_grid,
    plot_group_a_gradcam_grid,
    plot_taxonomy_summary,
)
from src.evaluation.evaluate_test import DEFAULT_TEST_LOGITS_PATH
from src.evaluation.gradcam import compute_gradcam_for_rgb, overlay_gradcam
from src.evaluation.metrics import compute_referral_probabilities
from src.evaluation.thresholding import (
    DEFAULT_REFERRAL_CONFIG_PATH,
    load_referral_config,
)
from src.features.metadata import DEFAULT_PREPROCESSOR_PATH, MetadataPreprocessor
from src.features.roi_crop import RoiCropConfig
from src.io_utils import save_csv_atomically
from src.models.segmentation.unet_core import DEFAULT_UNET_CHECKPOINT_PATH, crop_roi_with_mini_unet, load_mini_unet
from src.notebook_style import apply_publication_style
from src.training.trainer import load_model_from_checkpoint
from src.utils import format_display_path, get_logger, seed_everything

logger = get_logger("src.evaluation.error_analysis")

DEFAULT_ERROR_TAXONOMY_CSV_PATH: Final[Path] = TABLES_DIR / "error_taxonomy.csv"
DEFAULT_GRADCAM_ROI_AUDIT_CSV_PATH: Final[Path] = TABLES_DIR / "gradcam_roi_audit.csv"
DEFAULT_ERROR_TAXONOMY_FIG_PATH: Final[Path] = FIGURES_DIR / "error_taxonomy_summary.png"
DEFAULT_GROUP_A_GRADCAM_FIG_PATH: Final[Path] = FIGURES_DIR / "error_gradcam_group_a.png"
DEFAULT_ARTIFACT_ROI_GRADCAM_FIG_PATH: Final[Path] = FIGURES_DIR / "error_gradcam_artifacts_roi.png"

TAXONOMY_LABELS_VI: Final[dict[str, str]] = {
    "small_or_border_lesion": "1. Tổn thương nhỏ hoặc sát viền đen ống kính",
    "blur_glare_or_hair": "2. Ảnh mờ, lóa gel hoặc lông dày che phủ",
    "atypical_morphology": "3. Hình thái không điển hình (amelanotic/sớm)",
    "extrinsic_artifact": "4. Nhiễu ngoại lai (thước đo, nhãn dán, mực phẫu thuật)",
}

__all__ = [
    "DEFAULT_ARTIFACT_ROI_GRADCAM_FIG_PATH",
    "DEFAULT_ERROR_TAXONOMY_CSV_PATH",
    "DEFAULT_ERROR_TAXONOMY_FIG_PATH",
    "DEFAULT_GRADCAM_ROI_AUDIT_CSV_PATH",
    "DEFAULT_GROUP_A_GRADCAM_FIG_PATH",
    "ErrorAnalysisArtifacts",
    "TAXONOMY_LABELS_VI",
    "build_test_prediction_frame",
    "classify_error_taxonomy",
    "main",
    "run_full_w71_error_and_shortcut_audit",
    "run_gradcam_and_roi_audit",
    "select_stratified_error_cases",
    "summarize_test_error_breakdown",
]


@dataclass(frozen=True)
class ErrorAnalysisArtifacts:
    """Output tables, figures, and summary metrics from the locked test error audit."""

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
        img_path = resolve_raw_asset_path(str(row.image_path), raw_dir=raw_dir)
        mask_path = resolve_raw_asset_path(str(row.mask_path), raw_dir=raw_dir)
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
        img_path = resolve_raw_asset_path(str(row["image_path"]), raw_dir=raw_dir)
        mask_path = resolve_raw_asset_path(str(row["mask_path"]), raw_dir=raw_dir)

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
        roi_gt_mask = gt_mask if roi_result.used_fallback else crop_mask_to_bbox(gt_mask, roi_result.bbox, IMAGE_SIZE)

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
    """Execute full test error taxonomy, Grad-CAM/ROI audit, and palms/soles counterfactual audit."""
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

    save_csv_atomically(taxonomy_df, taxonomy_csv)
    save_csv_atomically(gradcam_roi_df, gradcam_roi_csv)
    save_csv_atomically(palms_soles_cf_df, palms_cf_csv)

    plot_taxonomy_summary(breakdown_df, taxonomy_df, taxonomy_fig, dpi=dpi)
    group_a_overlays = {img_id: (vals[0], vals[1]) for img_id, vals in visual_tiles.items()}
    plot_group_a_gradcam_grid(gradcam_roi_df, group_a_overlays, group_a_fig, dpi=dpi)
    plot_artifact_roi_comparison_grid(gradcam_roi_df, visual_tiles, artifact_roi_fig, dpi=dpi)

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
    """CLI entrypoint for running locked test error, Grad-CAM/ROI, and palms/soles audits."""
    parser = argparse.ArgumentParser(description="Run test error analysis, Grad-CAM/ROI, and palms/soles audits.")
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

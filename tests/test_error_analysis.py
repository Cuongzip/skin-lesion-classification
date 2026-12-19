"""Unit and artifact-validation tests for W7.1 error analysis, Grad-CAM/ROI, and raw test audits."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from numpy.typing import NDArray

from src.config import CLASS_NAMES, CLASS_TO_IDX, MODEL_CARD_DIR, TABLES_DIR
from src.evaluation.error_analysis import (
    ImageArtifactCues,
    _plot_artifact_roi_comparison_grid,
    _plot_group_a_gradcam_grid,
    _resolve_raw_asset_path,
    build_test_prediction_frame,
    classify_error_taxonomy,
    compute_gradcam_lesion_overlap,
    compute_image_artifact_cues,
    extract_multimodal_tta_visual_features,
    format_artifact_roi_panel_labels,
    sanitize_evaluation_lesion_mask,
    score_multimodal_from_cached_features,
    select_artifact_roi_grid_cases,
    select_group_a_grid_cases,
    select_stratified_error_cases,
    summarize_test_error_breakdown,
)
from src.evaluation.raw_audit import (
    center_crop_and_resize_raw,
    compute_paired_raw_vs_preprocessed_summary,
    select_stratified_test_subset,
    strip_downsampled_suffix,
)
from src.models.multimodal import MultimodalLesionClassifier


def _make_synthetic_test_frame(n_rows: int = 80) -> tuple[pd.DataFrame, NDArray[np.float32]]:
    """Build deterministic synthetic test metadata and logits covering all 8 classes and error modes."""
    rows: list[dict[str, object]] = []
    logits = np.zeros((n_rows, len(CLASS_NAMES)), dtype=np.float32)

    for idx in range(n_rows):
        cls_name = CLASS_NAMES[idx % len(CLASS_NAMES)]
        cls_idx = CLASS_TO_IDX[cls_name]
        lesion_id = f"HAM_{idx:05d}" if idx % 7 != 0 else np.nan
        source_prefix = ["HAM", "BCN", "MSK", "ISIC"][idx % 4]
        img_id = f"{source_prefix}_{idx:07d}"

        rows.append(
            {
                "image": img_id,
                "label": cls_name,
                "split": "test",
                "image_path": f"images/test/{cls_name}/{img_id}.jpg",
                "mask_path": f"masks/test/{cls_name}/{img_id}.png",
                "lesion_id": lesion_id,
                "age_approx": 50.0 + (idx % 30),
                "sex": "male" if idx % 2 == 0 else "female",
                "anatom_site_general": "palms/soles" if idx % 9 == 0 else "anterior torso",
            }
        )

        logits[idx, :] = -2.0
        if idx < 10:
            # MEL predicted as NV with low s_refer (true FN).
            rows[-1]["label"] = "MEL"
            logits[idx, CLASS_TO_IDX["NV"]] = 2.8
            logits[idx, CLASS_TO_IDX["MEL"]] = -3.0
        elif idx < 16:
            # MEL argmax benign (BKL) yet rescued by s_refer >= tau*.
            rows[-1]["label"] = "MEL"
            logits[idx, CLASS_TO_IDX["BKL"]] = 1.2
            logits[idx, CLASS_TO_IDX["MEL"]] = 0.8
            logits[idx, CLASS_TO_IDX["BCC"]] = 0.3
        elif idx < 22:
            # Non-MEL malignant FNs across BCC, AK, SCC.
            mal_cls = ("BCC", "AK", "SCC")[idx % 3]
            rows[-1]["label"] = mal_cls
            logits[idx, CLASS_TO_IDX["NV"]] = 3.0
        elif idx < 35:
            # Benign lesions predicted malignant with high calibrated confidence (referral FP).
            ben_cls = ("NV", "BKL", "DF", "VASC")[idx % 4]
            rows[-1]["label"] = ben_cls
            logits[idx, CLASS_TO_IDX["MEL"]] = 2.9
        elif idx < 43:
            # Intra-malignant errors.
            true_m = ("AK", "SCC", "BCC", "MEL")[idx % 4]
            pred_m = ("BCC", "AK", "MEL", "BCC")[idx % 4]
            rows[-1]["label"] = true_m
            logits[idx, CLASS_TO_IDX[pred_m]] = 2.5
        elif idx < 51:
            # Intra-benign and rare-class errors.
            true_b = ("DF", "VASC", "NV", "BKL")[idx % 4]
            pred_b = ("NV", "NV", "BKL", "NV")[idx % 4]
            rows[-1]["label"] = true_b
            logits[idx, CLASS_TO_IDX[pred_b]] = 2.5
        else:
            logits[idx, cls_idx] = 3.0

    return pd.DataFrame(rows), logits


def test_prediction_frame_and_stratified_error_selection() -> None:
    test_df, logits = _make_synthetic_test_frame(n_rows=80)
    pred_df = build_test_prediction_frame(test_df, logits, temperature=1.0, tau_star=0.35)

    assert len(pred_df) == 80
    assert (pred_df["s_refer"] >= 0.0).all() and (pred_df["s_refer"] <= 1.0).all()

    breakdown = summarize_test_error_breakdown(pred_df)
    by_key = breakdown.set_index("category_key")["count"].to_dict()
    assert by_key["mel_to_benign_true_fn"] == 10
    assert by_key["mel_to_benign_rescued"] == 6
    assert by_key["non_mel_malignant_fn"] == 6
    assert by_key["all_malignant_true_fn"] == 16

    selected = select_stratified_error_cases(pred_df, n_group_a=16, n_group_b=10, n_group_c=10, seed=42)
    assert len(selected) == 36
    assert selected["cluster_id"].nunique() == 36
    assert (selected["clinical_priority_group"] == "Group_A").sum() == 16
    assert (selected["clinical_priority_group"] == "Group_B").sum() == 10
    assert (selected["clinical_priority_group"] == "Group_C").sum() == 10


def test_image_artifact_cues_and_gradcam_overlap() -> None:
    base_rgb = np.full((224, 224, 3), 180, dtype=np.uint8)
    mask = np.zeros((224, 224), dtype=np.uint8)
    mask[72:152, 72:152] = 1

    # Add circular black dermatoscope corners, dark hair/ruler lines, and purple surgical ink.
    dark_img = base_rgb.copy()
    dark_img[:32, :32] = 5
    dark_img[:32, -32:] = 5
    dark_img[-32:, :32] = 5
    dark_img[-32:, -32:] = 5
    cues_dark = compute_image_artifact_cues(dark_img, mask)
    assert cues_dark.dark_corner_ratio > 0.12

    ink_img = base_rgb.copy()
    ink_img[20:55, 20:55] = (145, 45, 195)
    cv2.line(ink_img, (25, 175), (155, 175), (20, 20, 20), 2)
    cues_ink = compute_image_artifact_cues(ink_img, mask)
    assert cues_ink.ink_marker_score > 0.015
    assert cues_ink.ruler_score > 0.0

    # Verify Grad-CAM overlap clearly distinguishes center-lesion focus from corner artifact focus.
    hm_lesion = np.zeros((224, 224), dtype=np.float32)
    hm_lesion[80:140, 80:140] = 1.0
    hm_corner = np.zeros((224, 224), dtype=np.float32)
    hm_corner[0:25, 0:25] = 1.0

    assert compute_gradcam_lesion_overlap(hm_lesion, mask) == pytest.approx(1.0)
    assert compute_gradcam_lesion_overlap(hm_corner, mask) == pytest.approx(0.0)

    cat, _cat_vi, note = classify_error_taxonomy(
        ImageArtifactCues(
            mask_area_ratio=0.14,
            border_touch_ratio=0.0,
            dark_corner_ratio=0.01,
            hair_score=0.005,
            ruler_score=0.0,
            glare_score=0.0,
            blur_laplacian_var=180.0,
            ink_marker_score=0.02,
        ),
        true_label="MEL",
        pred_label="NV",
        gradcam_lesion_overlap=0.35,
        clinical_priority_group="Group_A",
        rescued_by_referral=False,
        s_refer=0.20,
        tau_star=0.32,
    )
    assert cat == "extrinsic_artifact"
    assert "\u2014" not in note and "--" not in note


def test_cached_counterfactual_features_match_direct_forward() -> None:
    torch.manual_seed(42)
    model = MultimodalLesionClassifier(
        backbone_name="resnet18",
        metadata_dim=8,
        num_classes=len(CLASS_NAMES),
        pretrained=False,
        modality_dropout_p=0.0,
    ).eval()

    images = [np.full((224, 224, 3), 120 + i * 25, dtype=np.uint8) for i in range(3)]
    meta = np.array(
        [
            [0.2, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.5],
            [-0.5, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, -0.3],
            [0.9, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.1],
        ],
        dtype=np.float32,
    )

    feats = extract_multimodal_tta_visual_features(
        model,
        images,
        backbone_name="resnet18",
        device=torch.device("cpu"),
        use_tta=True,
        batch_size=2,
    )
    fast_logits = score_multimodal_from_cached_features(model, feats, meta, device=torch.device("cpu"))

    from src.data.dataset import build_transforms
    from src.evaluation.calibration import apply_symmetric_tta_views

    tfm = build_transforms(split="val", backbone_name="resnet18", aug_level="none")
    batch_t = torch.stack([tfm(image=im)["image"] for im in images], dim=0)
    meta_t = torch.as_tensor(meta, dtype=torch.float32)
    with torch.inference_mode():
        views = apply_symmetric_tta_views(batch_t)
        direct_logits = sum(model(v, meta_t) for v in views) / float(len(views))

    assert np.allclose(fast_logits, direct_logits.numpy(), atol=1e-5)


def test_raw_audit_sampling_crop_and_paired_metrics() -> None:
    assert strip_downsampled_suffix("ISIC_0012090_downsampled") == "ISIC_0012090"
    assert strip_downsampled_suffix("ISIC_0024800") == "ISIC_0024800"

    # Non-square image must center-crop the largest centered square and resize to (224, 224).
    rect = np.zeros((300, 400, 3), dtype=np.uint8)
    rect[:, 50:350] = (10, 180, 40)
    out = center_crop_and_resize_raw(rect, output_size=(224, 224))
    assert out.shape == (224, 224, 3) and out.dtype == np.uint8
    assert int(out[:, :, 1].mean()) >= 175

    # Stratified subset must guarantee zero overlap with train/val.
    rows = []
    for split, count in (("train", 40), ("val", 24), ("test", 80)):
        for i in range(count):
            cls_name = CLASS_NAMES[i % len(CLASS_NAMES)]
            rows.append(
                {
                    "image": f"{split}_{i:04d}",
                    "label": cls_name,
                    "split": split,
                    "image_path": f"images/{split}/{cls_name}/{split}_{i:04d}.jpg",
                    "mask_path": f"masks/{split}/{cls_name}/{split}_{i:04d}.png",
                    "lesion_id": f"{split}_L_{i:04d}",
                    "age_approx": 55.0,
                    "sex": "female",
                    "anatom_site_general": "anterior torso",
                }
            )
    full_df = pd.DataFrame(rows)
    sub = select_stratified_test_subset(full_df, n_samples=40, seed=42, min_per_class=3, expected_splits=None)
    assert len(sub) == 40
    assert set(sub["split"].unique()) == {"test"}
    assert set(sub["image"]).isdisjoint(set(full_df.loc[full_df["split"] != "test", "image"]))

    # Paired summary handles prediction flips cleanly.
    y_true = np.array([0, 0, 1, 1, 2, 4], dtype=np.int64)
    pre_probs = np.array(
        [
            [0.80, 0.10, 0.02, 0.02, 0.02, 0.01, 0.01, 0.02],
            [0.70, 0.20, 0.02, 0.02, 0.02, 0.01, 0.01, 0.02],
            [0.10, 0.80, 0.02, 0.02, 0.02, 0.01, 0.01, 0.02],
            [0.05, 0.85, 0.02, 0.02, 0.02, 0.01, 0.01, 0.02],
            [0.05, 0.05, 0.80, 0.02, 0.02, 0.02, 0.02, 0.02],
            [0.05, 0.10, 0.02, 0.02, 0.75, 0.02, 0.02, 0.02],
        ],
        dtype=np.float64,
    )
    raw_probs = pre_probs.copy()
    raw_probs[1] = [0.15, 0.75, 0.02, 0.02, 0.02, 0.01, 0.01, 0.02]
    clusters = np.array([f"c{i}" for i in range(6)], dtype=str)
    summary = compute_paired_raw_vs_preprocessed_summary(
        y_true, pre_probs, raw_probs, tau_star=0.35, cluster_ids=clusters
    )
    assert len(summary) == 2
    assert int(summary.iloc[0]["top1_flip_count"]) == 1
    assert int(summary.iloc[0]["referral_flip_count"]) == 1


def test_generated_w71_artifacts_if_present() -> None:
    taxonomy_csv = TABLES_DIR / "error_taxonomy.csv"
    if taxonomy_csv.is_file():
        tax_df = pd.read_csv(taxonomy_csv)
        assert len(tax_df) >= 30
        assert (tax_df["clinical_priority_group"] == "Group_A").sum() >= 15
        assert (tax_df["clinical_priority_group"] == "Group_B").sum() >= 10
        assert (tax_df["clinical_priority_group"] == "Group_C").sum() >= 5

    model_card = Path(MODEL_CARD_DIR / "MODEL_CARD.md")
    if model_card.is_file() and model_card.stat().st_size > 100:
        text = model_card.read_text(encoding="utf-8")
        assert "\u2014" not in text
        assert " -- " not in text
        assert (
            "Công cụ hỗ trợ sàng lọc trên ảnh soi da, chưa kiểm định cho da châu Á, không thay thế chẩn đoán của bác sĩ chuyên khoa."
            in text
        )


def test_sanitize_evaluation_lesion_mask_vignette_recovery_and_clean_preservation() -> None:
    skin_rgb = np.full((224, 224, 3), (190, 160, 145), dtype=np.uint8)
    vignette_img = skin_rgb.copy()
    vignette_img[:40, :40] = 5
    vignette_img[:40, -40:] = 5
    vignette_img[-40:, :40] = 5
    vignette_img[-40:, -40:] = 5
    vignette_img[82:142, 82:142] = (70, 42, 34)

    true_center = np.zeros((224, 224), dtype=np.uint8)
    true_center[82:142, 82:142] = 1

    # Case (a): mask stuck strictly on dark corners with zero central coverage.
    corrupted_mask = np.zeros((224, 224), dtype=np.uint8)
    corrupted_mask[:36, :36] = 1
    corrupted_mask[:36, -36:] = 1
    corrupted_mask[-36:, :36] = 1
    corrupted_mask[-36:, -36:] = 1

    sanitized = sanitize_evaluation_lesion_mask(vignette_img, corrupted_mask)
    assert int(sanitized[:40, :40].sum()) == 0
    assert int(sanitized[-40:, -40:].sum()) == 0
    center_iou = float((sanitized & true_center).sum()) / float((sanitized | true_center).sum())
    assert center_iou > 0.75

    center_hm = np.zeros((224, 224), dtype=np.float32)
    center_hm[86:138, 86:138] = 1.0
    assert compute_gradcam_lesion_overlap(center_hm, corrupted_mask) == pytest.approx(0.0)
    assert compute_gradcam_lesion_overlap(center_hm, sanitized) >= 0.85
    assert compute_gradcam_lesion_overlap(center_hm, corrupted_mask, image_rgb=vignette_img) >= 0.85
    assert np.array_equal(sanitize_evaluation_lesion_mask(vignette_img, sanitized), sanitized)

    # Case (b): clean dark central melanoma mask must remain completely intact.
    dark_mel_img = skin_rgb.copy()
    dark_mel_img[72:152, 72:152] = (15, 10, 10)
    clean_mask = np.zeros((224, 224), dtype=np.uint8)
    clean_mask[72:152, 72:152] = 1
    assert np.array_equal(sanitize_evaluation_lesion_mask(dark_mel_img, clean_mask), clean_mask)

    dark_mel_with_corners = dark_mel_img.copy()
    dark_mel_with_corners[:36, :36] = 5
    dark_mel_with_corners[-36:, -36:] = 5
    assert np.array_equal(sanitize_evaluation_lesion_mask(dark_mel_with_corners, clean_mask), clean_mask)

    # Case (c): mixed mask containing both dark corners and central lesion strips corners only.
    mixed_mask = np.maximum(corrupted_mask, true_center)
    stripped = sanitize_evaluation_lesion_mask(vignette_img, mixed_mask)
    assert int(stripped[:40, :40].sum()) == 0
    assert float(stripped[82:142, 82:142].mean()) >= 0.95


def test_stratified_group_a_grid_selection_includes_missed_and_rescued(tmp_path: Path) -> None:
    rows: list[dict[str, object]] = []
    for idx in range(16):
        is_rescued = 8 <= idx < 12
        is_non_mel = idx >= 12
        rows.append(
            {
                "case_rank": idx + 1,
                "clinical_priority_group": "Group_A",
                "subgroup_detail": (
                    "MEL_argmax_benign_rescued"
                    if is_rescued
                    else ("NonMEL_malignant_FN" if is_non_mel else "MEL_true_FN")
                ),
                "image": f"ISIC_{1000 + idx:07d}",
                "hospital_source": ["HAM", "BCN", "MSK", "Unknown_Source"][idx % 4],
                "true_label": "BCC" if is_non_mel else "MEL",
                "pred_label": "NV",
                "p_pred": 0.90 - idx * 0.02,
                "s_refer": 0.34 if is_rescued else 0.05 + idx * 0.01,
                "rescued_by_referral": is_rescued,
                "gradcam_lesion_overlap": 0.72,
                "gradcam_border_focus_ratio": 0.03,
            }
        )
    rows.append(
        {
            "case_rank": 17,
            "clinical_priority_group": "Group_B",
            "subgroup_detail": "Benign_high_conf_malignant_FP",
            "image": "ISIC_9999999",
            "hospital_source": "BCN",
            "true_label": "NV",
            "pred_label": "MEL",
            "p_pred": 0.95,
            "s_refer": 0.96,
            "rescued_by_referral": False,
            "gradcam_lesion_overlap": 0.80,
            "gradcam_border_focus_ratio": 0.04,
        }
    )
    audit_df = pd.DataFrame(rows)

    selected = select_group_a_grid_cases(audit_df, max_cases=8)
    assert len(selected) == 8
    assert (selected["clinical_priority_group"] == "Group_A").all()
    assert int((~selected["rescued_by_referral"]).sum()) == 4
    assert int(selected["rescued_by_referral"].sum()) == 4
    assert selected["image"].nunique() == 8

    dummy_tile = np.full((64, 64, 3), 150, dtype=np.uint8)
    overlays = {str(img): (dummy_tile, dummy_tile) for img in selected["image"]}
    out_fig = _plot_group_a_gradcam_grid(audit_df, overlays, tmp_path / "group_a.png", dpi=72)
    assert out_fig.is_file() and out_fig.stat().st_size > 0


def test_artifact_roi_grid_selection_and_vietnamese_labels(tmp_path: Path) -> None:
    audit_df = pd.DataFrame(
        [
            {
                "case_rank": 1,
                "clinical_priority_group": "Group_A",
                "subgroup_detail": "MEL_true_FN",
                "image": "ISIC_0000001",
                "true_label": "MEL",
                "full_pred": "NV",
                "roi_pred": "NV",
                "gradcam_lesion_overlap": 0.55,
                "roi_gradcam_lesion_overlap": 0.65,
                "roi_used_fallback": True,
                "dark_corner_ratio": 0.01,
                "border_touch_ratio": 0.10,
                "hair_score": 0.001,
                "ruler_score": 0.0,
                "ink_marker_score": 0.014,
                "glare_score": 0.0,
                "primary_taxonomy_category": "extrinsic_artifact",
            },
            {
                "case_rank": 2,
                "clinical_priority_group": "Group_B",
                "subgroup_detail": "Benign_high_conf_malignant_FP",
                "image": "ISIC_0000002",
                "true_label": "NV",
                "full_pred": "MEL",
                "roi_pred": "MEL",
                "gradcam_lesion_overlap": 0.20,
                "roi_gradcam_lesion_overlap": 0.37,
                "roi_used_fallback": False,
                "dark_corner_ratio": 0.0,
                "border_touch_ratio": 0.15,
                "hair_score": 0.004,
                "ruler_score": 0.0,
                "ink_marker_score": 0.092,
                "glare_score": 0.0,
                "primary_taxonomy_category": "extrinsic_artifact",
            },
            {
                "case_rank": 3,
                "clinical_priority_group": "Group_B",
                "subgroup_detail": "Benign_high_conf_malignant_FP",
                "image": "ISIC_0000003",
                "true_label": "BKL",
                "full_pred": "MEL",
                "roi_pred": "MEL",
                "gradcam_lesion_overlap": 0.60,
                "roi_gradcam_lesion_overlap": 0.62,
                "roi_used_fallback": False,
                "dark_corner_ratio": 0.95,
                "border_touch_ratio": 0.50,
                "hair_score": 0.001,
                "ruler_score": 0.0,
                "ink_marker_score": 0.0,
                "glare_score": 0.0,
                "primary_taxonomy_category": "small_or_border_lesion",
            },
            {
                "case_rank": 4,
                "clinical_priority_group": "Group_C",
                "subgroup_detail": "Intra_malignant_confusion",
                "image": "ISIC_0000004",
                "true_label": "MEL",
                "full_pred": "BCC",
                "roi_pred": "BCC",
                "gradcam_lesion_overlap": 0.91,
                "roi_gradcam_lesion_overlap": 0.92,
                "roi_used_fallback": False,
                "dark_corner_ratio": 0.0,
                "border_touch_ratio": 0.0,
                "hair_score": 0.030,
                "ruler_score": 0.023,
                "ink_marker_score": 0.0,
                "glare_score": 0.0,
                "primary_taxonomy_category": "blur_glare_or_hair",
            },
            {
                "case_rank": 5,
                "clinical_priority_group": "Correct_artifact_control",
                "subgroup_detail": "Correct_border_or_dark_corner",
                "image": "ISIC_0000005",
                "true_label": "MEL",
                "full_pred": "MEL",
                "roi_pred": "MEL",
                "gradcam_lesion_overlap": 0.68,
                "roi_gradcam_lesion_overlap": 0.68,
                "roi_used_fallback": False,
                "dark_corner_ratio": 0.99,
                "border_touch_ratio": 0.45,
                "hair_score": 0.012,
                "ruler_score": 0.0,
                "ink_marker_score": 0.005,
                "glare_score": 0.04,
                "primary_taxonomy_category": "small_or_border_lesion",
            },
            {
                "case_rank": 6,
                "clinical_priority_group": "Correct_artifact_control",
                "subgroup_detail": "Correct_hair_or_ruler",
                "image": "ISIC_0000006",
                "true_label": "MEL",
                "full_pred": "MEL",
                "roi_pred": "MEL",
                "gradcam_lesion_overlap": 0.95,
                "roi_gradcam_lesion_overlap": 0.95,
                "roi_used_fallback": False,
                "dark_corner_ratio": 0.0,
                "border_touch_ratio": 0.19,
                "hair_score": 0.056,
                "ruler_score": 0.161,
                "ink_marker_score": 0.001,
                "glare_score": 0.10,
                "primary_taxonomy_category": "extrinsic_artifact",
            },
            {
                "case_rank": 7,
                "clinical_priority_group": "Correct_artifact_control",
                "subgroup_detail": "Correct_ink_or_glare",
                "image": "ISIC_0000007",
                "true_label": "NV",
                "full_pred": "NV",
                "roi_pred": "NV",
                "gradcam_lesion_overlap": 0.74,
                "roi_gradcam_lesion_overlap": 0.79,
                "roi_used_fallback": False,
                "dark_corner_ratio": 0.0,
                "border_touch_ratio": 0.0,
                "hair_score": 0.003,
                "ruler_score": 0.0,
                "ink_marker_score": 0.073,
                "glare_score": 0.0,
                "primary_taxonomy_category": "extrinsic_artifact",
            },
        ]
    )

    chosen = select_artifact_roi_grid_cases(audit_df, max_rows=6)
    assert len(chosen) == 6
    assert chosen["image"].nunique() == 6
    err_sub = chosen.loc[chosen["clinical_priority_group"] != "Correct_artifact_control"]
    ctrl_sub = chosen.loc[chosen["clinical_priority_group"] == "Correct_artifact_control"]
    assert len(err_sub) == 3 and len(ctrl_sub) == 3
    expected_buckets = {"dark_border", "hair_or_ruler", "surgical_ink"}
    assert set(err_sub["artifact_display_bucket"]) == expected_buckets
    assert set(ctrl_sub["artifact_display_bucket"]) == expected_buckets

    rendered_all: list[str] = []
    for _, row in chosen.iterrows():
        rendered_all.extend(format_artifact_roi_panel_labels(row.to_dict()))
    combined_text = "\n".join(rendered_all)

    for banned in (
        "extrinsic_artifact",
        "small_or_border_lesion",
        "blur_glare_or_hair",
        "atypical_morphology",
        "Correct_",
        "Fallback full",
    ):
        assert banned not in combined_text

    assert "Sai: viền đen ống kính" in combined_text
    assert "Sai: lông dày / thước đo" in combined_text
    assert "Sai: vết mực phẫu thuật" in combined_text
    assert "Đúng: vết mực phẫu thuật" in combined_text
    assert "Cắt ROI Mini U-Net" in combined_text
    assert "Giữ toàn ảnh" in format_artifact_roi_panel_labels(audit_df.iloc[0].to_dict())

    dummy_tile = np.full((64, 64, 3), 150, dtype=np.uint8)
    tiles = {str(img): (dummy_tile, dummy_tile, dummy_tile, dummy_tile) for img in chosen["image"]}
    out_fig = _plot_artifact_roi_comparison_grid(audit_df, tiles, tmp_path / "artifact_roi.png", dpi=72)
    assert out_fig.is_file() and out_fig.stat().st_size > 0


def test_resolve_raw_asset_path_accepts_relative_and_blocks_traversal(tmp_path: Path) -> None:
    img_file = tmp_path / "images" / "test" / "MEL" / "x.jpg"
    img_file.parent.mkdir(parents=True, exist_ok=True)
    img_file.write_bytes(b"img")

    assert _resolve_raw_asset_path("images/test/MEL/x.jpg", raw_dir=tmp_path) == img_file.resolve()

    with pytest.raises(ValueError):
        _resolve_raw_asset_path("../escape.jpg", raw_dir=tmp_path)

    with pytest.raises(ValueError):
        _resolve_raw_asset_path(img_file.resolve(), raw_dir=tmp_path)

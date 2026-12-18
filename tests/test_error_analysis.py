"""Unit and artifact-validation tests for W7.1 error analysis, Grad-CAM/ROI, and raw test audits."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from src.config import CLASS_NAMES, CLASS_TO_IDX, MODEL_CARD_DIR, TABLES_DIR
from src.evaluation.error_analysis import (
    ImageArtifactCues,
    build_test_prediction_frame,
    classify_error_taxonomy,
    compute_gradcam_lesion_overlap,
    compute_image_artifact_cues,
    extract_multimodal_tta_visual_features,
    score_multimodal_from_cached_features,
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


def _make_synthetic_test_frame(n_rows: int = 80) -> tuple[pd.DataFrame, np.ndarray]:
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

"""Unit tests for Grad-CAM visual attribution and train-only OOD detection (W5.2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.config import NUM_CLASSES
from src.evaluation.gradcam import (
    GradCAMGridItem,
    compute_border_focus_ratio,
    compute_gradcam_for_rgb,
    overlay_gradcam,
    plot_gradcam_grid,
    resolve_gradcam_target_layer,
)
from src.evaluation.ood import (
    OOD_WARNING_MESSAGE,
    UNCERTAINTY_WARNING_MESSAGE,
    DermoscopyOODDetector,
    build_non_dermoscopic_ood_probes,
    compute_normalized_entropy,
    evaluate_ood_separation,
    extract_visual_embedding_for_rgb,
    load_frozen_ood_backbone,
)
from src.models.backbones import VisualLesionClassifier
from src.models.multimodal import MultimodalLesionClassifier


@pytest.mark.parametrize("backbone_name", ["efficientnet_b0", "convnext_tiny", "resnet50"])
def test_gradcam_resolves_target_layer_and_runs_for_all_three_backbones(backbone_name: str) -> None:
    model = VisualLesionClassifier(backbone_name=backbone_name, pretrained=False)
    layer, layer_name = resolve_gradcam_target_layer(model)
    assert layer_name.startswith("backbone.")

    rng = np.random.default_rng(42)
    rgb = rng.integers(30, 220, size=(200, 240, 3), dtype=np.uint8)
    result = compute_gradcam_for_rgb(model, rgb, backbone_name=backbone_name, device="cpu")

    assert result.heatmap.shape == (200, 240)
    assert result.overlay_rgb.shape == (200, 240, 3)
    assert result.overlay_rgb.dtype == np.uint8
    assert float(result.heatmap.min()) >= 0.0
    assert float(result.heatmap.max()) <= 1.0
    assert 0.0 <= result.border_focus_ratio <= 1.0
    assert result.probs.shape == (NUM_CLASSES,)
    assert float(result.probs.sum()) == pytest.approx(1.0, abs=1e-4)
    # Forward hooks must be cleanly removed after every Grad-CAM invocation.
    assert len(layer._forward_hooks) == 0


def test_gradcam_multimodal_supports_present_and_missing_metadata_and_h5_grid(tmp_path: Path) -> None:
    model = MultimodalLesionClassifier(backbone_name="efficientnet_b0", metadata_dim=12, pretrained=False)
    rng = np.random.default_rng(7)
    rgb = rng.integers(20, 230, size=(224, 224, 3), dtype=np.uint8)
    meta = rng.normal(size=(12,)).astype(np.float32)

    res_with_meta = compute_gradcam_for_rgb(model, rgb, metadata=meta, target_class=0, temperature=0.97, device="cpu")
    res_no_meta = compute_gradcam_for_rgb(model, rgb, metadata=None, target_class=0, temperature=0.97, device="cpu")

    assert res_with_meta.target_class == 0
    assert res_with_meta.target_class_name == "MEL"
    assert res_no_meta.heatmap.shape == (224, 224)

    # Border focus sanity check: pure border heatmap -> 1.0, pure center heatmap -> 0.0.
    center_hm = np.zeros((100, 100), dtype=np.float32)
    center_hm[40:60, 40:60] = 1.0
    assert compute_border_focus_ratio(center_hm, border_frac=0.15) == pytest.approx(0.0)
    border_hm = np.zeros((100, 100), dtype=np.float32)
    border_hm[:5, :] = 1.0
    assert compute_border_focus_ratio(border_hm, border_frac=0.15) == pytest.approx(1.0)

    blended = overlay_gradcam(rgb, center_hm, alpha=0.5)
    assert blended.shape == rgb.shape and blended.dtype == np.uint8

    grid_out = tmp_path / "gradcam_h5_grid.png"
    items = [
        GradCAMGridItem(
            image_id="ISIC_TEST_001",
            image_rgb=rgb,
            overlay_rgb=res_with_meta.overlay_rgb,
            true_label="MEL",
            pred_label=res_with_meta.predicted_class_name,
            pred_confidence=float(res_with_meta.probs[res_with_meta.predicted_class]),
            p_refer=0.75,
            border_focus_ratio=res_with_meta.border_focus_ratio,
            note="unit-test",
        )
    ]
    saved = plot_gradcam_grid(items, grid_out, ncols_pairs=1)
    assert saved.is_file() and saved.stat().st_size > 1000


def test_normalized_entropy_bounds() -> None:
    certain = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    uniform = np.full(NUM_CLASSES, 1.0 / NUM_CLASSES, dtype=np.float64)
    assert float(compute_normalized_entropy(certain)[0]) == pytest.approx(0.0, abs=1e-6)
    assert float(compute_normalized_entropy(uniform)[0]) == pytest.approx(1.0, abs=1e-6)


def test_ood_detector_anti_leakage_fit_separation_and_serialization(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    dim = 16
    per_cls = 40
    centers = rng.normal(loc=0.0, scale=2.5, size=(NUM_CLASSES, dim))
    train_emb = np.vstack([centers[c] + rng.normal(scale=0.35, size=(per_cls, dim)) for c in range(NUM_CLASSES)])
    train_y = np.repeat(np.arange(NUM_CLASSES, dtype=np.int64), per_cls)

    # Anti-leakage guard: fitting on val or test must fail loudly.
    detector = DermoscopyOODDetector(percentile=99.0, shrinkage=0.05, entropy_threshold=0.78)
    with pytest.raises(ValueError, match="Anti-leakage violation"):
        detector.fit(train_emb, train_y, split_name="val")
    with pytest.raises(ValueError, match="Anti-leakage violation"):
        detector.fit(train_emb, train_y, split_name="test")

    detector.fit(train_emb, train_y, split_name="train")

    # Save & reload roundtrip with allow_pickle=False.
    npz_path = tmp_path / "ood_detector.npz"
    detector.save(npz_path)
    loaded = DermoscopyOODDetector.load(npz_path)

    # In-distribution sample with confident probabilities -> not OOD, no warning.
    id_vec = centers[0] + rng.normal(scale=0.2, size=(dim,))
    confident_probs = np.array([0.85, 0.05, 0.03, 0.02, 0.02, 0.01, 0.01, 0.01], dtype=np.float32)
    id_verdict = loaded.score_one(id_vec, probs=confident_probs)
    assert not id_verdict.is_ood
    assert not id_verdict.is_high_uncertainty
    assert id_verdict.warning_message is None

    # In-distribution sample with uniform high-entropy probabilities -> uncertainty warning.
    uniform_probs = np.full(NUM_CLASSES, 1.0 / NUM_CLASSES, dtype=np.float32)
    unc_verdict = loaded.score_one(id_vec, probs=uniform_probs)
    assert not unc_verdict.is_ood
    assert unc_verdict.is_high_uncertainty
    assert unc_verdict.warning_message == UNCERTAINTY_WARNING_MESSAGE

    # Far out-of-distribution vector -> OOD flag + exact mandatory clinical warning string.
    ood_vec = np.full(dim, 25.0, dtype=np.float64)
    ood_verdict = loaded.score_one(ood_vec, probs=confident_probs)
    assert ood_verdict.is_ood
    assert ood_verdict.warning_message == OOD_WARNING_MESSAGE
    assert "mahalanobis_exceeded" in ood_verdict.reasons

    # Batch separation metrics.
    val_id = np.vstack([centers[c] + rng.normal(scale=0.35, size=(10, dim)) for c in range(NUM_CLASSES)])
    val_ood = rng.normal(loc=15.0, scale=1.5, size=(40, dim))
    bench = evaluate_ood_separation(loaded, val_id, val_ood)
    assert bench.ood_detection_tpr == pytest.approx(1.0)
    assert bench.auroc_combined > 0.99
    assert bench.id_false_alarm_rate < 0.15


def test_build_non_dermoscopic_ood_probes_deterministic(tmp_path: Path) -> None:
    probes = build_non_dermoscopic_ood_probes(n_per_category=3, figures_dir=None, seed=42)
    assert len(probes) == 12
    for name, rgb in probes:
        assert isinstance(name, str) and len(name) > 0
        assert rgb.shape == (224, 224, 3) and rgb.dtype == np.uint8

    # Lesion photo grids and self-output charts must be excluded, while pure statistical charts are kept.
    dummy = Image.fromarray(np.full((64, 64, 3), 200, dtype=np.uint8), mode="RGB")
    for fname in (
        "eda_01_class_distribution.png",
        "eda_04_class_samples_8x10.png",
        "fe_03_roi_examples.png",
        "w5_03_unet_qualitative_val.png",
        "w5_05_ood_separation_val.png",
        "w5_06_gradcam_val_grid.png",
    ):
        dummy.save(tmp_path / fname)

    probes_with_charts = build_non_dermoscopic_ood_probes(n_per_category=1, figures_dir=tmp_path, seed=42)
    names = [n for n, _ in probes_with_charts]
    assert "chart_eda_01_class_distribution" in names
    assert all(
        "eda_04" not in n and "fe_03" not in n and "w5_03" not in n and "w5_05" not in n and "w5_06" not in n
        for n in names
    )


def test_gradcam_works_inside_inference_mode_and_on_mobilenetv3_and_ood_input_guard() -> None:
    # Calling Grad-CAM inside torch.inference_mode() must succeed without RuntimeError.
    model = VisualLesionClassifier(backbone_name="mobilenetv3_large_100", pretrained=False)
    layer, layer_name = resolve_gradcam_target_layer(model)
    assert layer_name == "backbone.blocks[-1]"

    rng = np.random.default_rng(11)
    rgb = rng.integers(20, 230, size=(224, 224, 3), dtype=np.uint8)
    with torch.inference_mode():
        res = compute_gradcam_for_rgb(model, rgb, target_layer=layer, device="cpu")
    assert res.heatmap.shape == (224, 224)
    assert float(res.heatmap.max()) > 0.0

    # Frozen OOD encoder carries backbone_name and validates RGB input cleanly while preserving train mode.
    ood_enc = load_frozen_ood_backbone("efficientnet_b0", pretrained=False, device="cpu")
    assert getattr(ood_enc, "backbone_name", None) == "efficientnet_b0"
    ood_enc.train()
    emb = extract_visual_embedding_for_rgb(ood_enc, rgb, device="cpu")
    assert emb.ndim == 1 and emb.shape[0] > 0
    assert ood_enc.training is True

    with pytest.raises(ValueError, match="uint8 RGB"):
        extract_visual_embedding_for_rgb(ood_enc, np.zeros((224, 224), dtype=np.uint8), device="cpu")  # type: ignore[arg-type]

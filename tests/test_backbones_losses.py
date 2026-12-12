"""Offline unit tests for VisualLesionClassifier backbones, class-imbalance losses, and WeightedRandomSampler."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.config import NUM_CLASSES
from src.models.backbones import VisualLesionClassifier, build_visual_classifier
from src.training.losses import (
    MultiClassFocalLoss,
    build_criterion_and_sampler,
    build_weighted_random_sampler,
    compute_class_counts,
    compute_effective_number_weights,
    compute_inverse_power_weights,
)


def _make_imbalanced_labels() -> np.ndarray:
    counts = [40, 120, 30, 15, 25, 4, 5, 11]
    parts = [np.full(cnt, cls_idx, dtype=np.int64) for cls_idx, cnt in enumerate(counts)]
    return np.concatenate(parts)


def test_visual_classifier_forward_freeze_unfreeze_and_param_groups() -> None:
    model = build_visual_classifier("efficientnet_b0", pretrained=False, head_dropout=0.2, drop_path_rate=0.1)
    assert isinstance(model, VisualLesionClassifier)
    model.eval()

    images = torch.randn(2, 3, 224, 224)
    feats = model.forward_features(images)
    logits = model(images)
    assert feats.shape == (2, model.visual_dim)
    assert logits.shape == (2, NUM_CLASSES)
    assert torch.isfinite(logits).all()

    model.freeze_backbone()
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())
    g1 = model.get_param_groups(lr_backbone=1e-4, lr_head=1e-3)
    assert len(g1) == 1 and g1[0]["lr"] == pytest.approx(1e-3)

    model.unfreeze_backbone()
    assert all(p.requires_grad for p in model.backbone.parameters())
    g2 = model.get_param_groups(lr_backbone=1e-4, lr_head=5e-4)
    assert len(g2) == 2
    assert g2[0]["lr"] == pytest.approx(1e-4)
    assert g2[1]["lr"] == pytest.approx(5e-4)


def test_effective_number_and_inverse_power_weights_upweight_rare_classes() -> None:
    y_train = _make_imbalanced_labels()
    counts = compute_class_counts(y_train)
    assert counts[1] == 120 and counts[5] == 4

    w_eff = compute_effective_number_weights(y_train, beta=0.999)
    assert w_eff.shape == (NUM_CLASSES,)
    assert float(w_eff.mean()) == pytest.approx(1.0, abs=1e-5)
    assert float(w_eff[5]) > float(w_eff[1]) * 10.0

    w_inv = compute_inverse_power_weights(y_train, alpha=0.5)
    assert w_inv.shape == (NUM_CLASSES,)
    assert float(w_inv.mean()) == pytest.approx(1.0, abs=1e-5)
    assert float(w_inv[5]) > float(w_inv[1]) * 4.0

    with pytest.raises(ValueError, match="missing samples"):
        compute_class_counts(np.array([0, 1, 2], dtype=np.int64))


def test_multiclass_focal_loss_matches_ce_at_gamma_zero_and_downweights_easy_samples() -> None:
    logits = torch.tensor([[3.5, -1.0, -1.0, -1.0], [0.2, 0.3, 0.1, 0.0]], dtype=torch.float32)
    targets = torch.tensor([0, 1], dtype=torch.int64)

    focal_g0 = MultiClassFocalLoss(gamma=0.0)
    ce = torch.nn.CrossEntropyLoss()
    assert float(focal_g0(logits, targets)) == pytest.approx(float(ce(logits, targets)), rel=1e-5)

    focal_g2 = MultiClassFocalLoss(gamma=2.0)
    assert float(focal_g2(logits, targets)) < float(focal_g0(logits, targets))

    # Easy sample (high confidence) should have much lower focal loss than hard sample.
    easy_loss = float(focal_g2(logits[:1], targets[:1]))
    hard_loss = float(focal_g2(logits[1:], targets[1:]))
    assert easy_loss < hard_loss * 0.05


def test_weighted_random_sampler_achieves_sqrt_smoothed_class_distribution() -> None:
    # Two-class imbalance 100:1 -> power=0.5 should give ~10:1 sampled ratio.
    y_train = np.concatenate([np.full(1000, 0, dtype=np.int64), np.full(10, 1, dtype=np.int64)])
    sampler = build_weighted_random_sampler(y_train, power=0.5, num_samples=20_000, num_classes=2, seed=42)
    drawn = y_train[list(sampler)]
    ratio = float((drawn == 0).sum()) / max(1.0, float((drawn == 1).sum()))
    assert 8.5 <= ratio <= 11.5


def test_build_criterion_and_sampler_dispatch() -> None:
    y_train = _make_imbalanced_labels()
    for strategy in ("unweighted_ce", "effective_num_ce", "focal_loss", "weighted_sampler"):
        crit, sampler = build_criterion_and_sampler(strategy, y_train, seed=42)
        assert isinstance(crit, torch.nn.Module)
        if strategy == "weighted_sampler":
            assert sampler is not None
        else:
            assert sampler is None


def test_visual_classifier_supports_mobilenetv3_head_hidden_size() -> None:
    model = build_visual_classifier("mobilenetv3_large", pretrained=False).eval()
    assert model.backbone_name == "mobilenetv3_large_100"
    assert model.visual_dim == 1280
    with torch.inference_mode():
        logits = model(torch.randn(2, 3, 224, 224))
    assert logits.shape == (2, NUM_CLASSES)
    assert torch.isfinite(logits).all()

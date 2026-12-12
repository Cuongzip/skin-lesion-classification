"""Offline unit tests for two-branch Gated Fusion multimodal classifier and Modality Dropout."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.config import NUM_CLASSES
from src.features.metadata import MetadataPreprocessor
from src.models.multimodal import MetadataMLP, MultimodalLesionClassifier


def _build_tiny_metadata_preprocessor() -> MetadataPreprocessor:
    train_df = pd.DataFrame(
        {
            "split": ["train", "train", "train", "train"],
            "age_approx": [35.0, 55.0, 70.0, np.nan],
            "sex": ["male", "female", "male", None],
            "anatom_site_general": ["anterior torso", "head/neck", "palms/soles", None],
        }
    )
    return MetadataPreprocessor(include_interactions=True).fit(train_df)


def test_metadata_mlp_shapes_and_validation() -> None:
    mlp = MetadataMLP(in_features=12, hidden_dim=64, dropout=0.2)
    out = mlp(torch.randn(4, 12))
    assert out.shape == (4, 64)
    assert torch.isfinite(out).all()

    with pytest.raises(ValueError, match="in_features"):
        MetadataMLP(in_features=0)
    with pytest.raises(ValueError, match="dropout"):
        MetadataMLP(in_features=12, dropout=1.0)


def test_multimodal_gated_and_concat_forward_with_and_without_metadata() -> None:
    prep = _build_tiny_metadata_preprocessor()
    missing_vec = prep.get_missing_metadata_vector()
    d_meta = prep.n_features_out_

    model = MultimodalLesionClassifier(
        backbone_name="efficientnet_b0",
        metadata_dim=d_meta,
        pretrained=False,
        modality_dropout_p=0.3,
        fusion_mode="gated",
        missing_metadata_vector=missing_vec,
    )
    model.eval()

    images = torch.randn(3, 3, 224, 224)
    meta = torch.from_numpy(
        prep.transform(
            [
                {"age_approx": 65.0, "sex": "male", "anatom_site_general": "head/neck"},
                {"age_approx": 40.0, "sex": "female", "anatom_site_general": "anterior torso"},
                {"age_approx": None, "sex": None, "anatom_site_general": None},
            ]
        )
    )

    logits_with_meta = model(images, meta)
    assert logits_with_meta.shape == (3, NUM_CLASSES)
    assert torch.isfinite(logits_with_meta).all()

    # Passing metadata=None must match passing the canonical all-missing metadata vector.
    logits_none = model(images, None)
    all_missing_batch = torch.from_numpy(np.repeat(missing_vec[None, :], 3, axis=0))
    logits_all_missing = model(images, all_missing_batch)
    assert torch.allclose(logits_none, logits_all_missing, atol=1e-6)

    # Gate activations must be strictly bounded in (0, 1).
    fused, gate = model.forward_features(images, meta)
    assert fused.shape == (3, model.visual_dim + 64)
    assert gate is not None and gate.shape == (3, 64)
    assert bool((gate > 0.0).all() and (gate < 1.0).all())

    # Concat mode returns None gate and valid logits.
    concat_model = MultimodalLesionClassifier(
        backbone_name="efficientnet_b0",
        metadata_dim=d_meta,
        pretrained=False,
        fusion_mode="concat",
        missing_metadata_vector=missing_vec,
    ).eval()
    fused_c, gate_c = concat_model.forward_features(images, meta)
    assert gate_c is None
    assert fused_c.shape == (3, concat_model.visual_dim + 64)
    assert concat_model(images, meta).shape == (3, NUM_CLASSES)


def test_modality_dropout_is_active_in_train_and_disabled_in_eval() -> None:
    missing_vec = np.full(10, -2.5, dtype=np.float32)
    model = MultimodalLesionClassifier(
        backbone_name="efficientnet_b0",
        metadata_dim=10,
        pretrained=False,
        modality_dropout_p=1.0,  # Force 100% drop during train to test deterministically.
        missing_metadata_vector=missing_vec,
    )

    meta = torch.ones((4, 10), dtype=torch.float32) * 3.0
    model.train()
    dropped = model._prepare_metadata_batch(4, meta, torch.device("cpu"))
    expected_missing = torch.from_numpy(np.repeat(missing_vec[None, :], 4, axis=0))
    assert torch.allclose(dropped, expected_missing)

    # In eval() mode, modality dropout must be completely off.
    model.eval()
    kept = model._prepare_metadata_batch(4, meta, torch.device("cpu"))
    assert torch.allclose(kept, meta)


def test_freeze_unfreeze_and_differential_param_groups() -> None:
    model = MultimodalLesionClassifier(
        backbone_name="efficientnet_b0",
        metadata_dim=8,
        pretrained=False,
    )

    model.freeze_backbone()
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert any(p.requires_grad for p in model.meta_mlp.parameters())
    assert any(p.requires_grad for p in model.classifier.parameters())

    stage1_groups = model.get_param_groups(lr_backbone=1e-4, lr_head=1e-3)
    assert len(stage1_groups) == 1
    assert stage1_groups[0]["lr"] == pytest.approx(1e-3)

    model.unfreeze_backbone()
    assert all(p.requires_grad for p in model.backbone.parameters())
    stage2_groups = model.get_param_groups(lr_backbone=1e-4, lr_head=5e-4)
    assert len(stage2_groups) == 2
    assert stage2_groups[0]["lr"] == pytest.approx(1e-4)
    assert stage2_groups[1]["lr"] == pytest.approx(5e-4)


def test_multimodal_rejects_invalid_inputs() -> None:
    model = MultimodalLesionClassifier(
        backbone_name="efficientnet_b0",
        metadata_dim=8,
        pretrained=False,
    ).eval()

    with pytest.raises(ValueError, match="images tensor"):
        model(torch.randn(2, 1, 224, 224))
    with pytest.raises(ValueError, match="Expected metadata shape"):
        model(torch.randn(2, 3, 224, 224), torch.randn(2, 5))
    with pytest.raises(ValueError, match="missing_metadata_vector"):
        MultimodalLesionClassifier(
            backbone_name="efficientnet_b0",
            metadata_dim=8,
            pretrained=False,
            missing_metadata_vector=np.zeros(4, dtype=np.float32),
        )


@pytest.mark.parametrize(
    ("backbone_name", "expected_canonical", "expected_visual_dim"),
    [
        ("mobilenetv3_large", "mobilenetv3_large_100", 1280),
        ("convnext_tiny", "convnext_tiny", 768),
        ("resnet50", "resnet50", 2048),
    ],
)
def test_multimodal_supports_mobilenetv3_and_other_backbones(
    backbone_name: str,
    expected_canonical: str,
    expected_visual_dim: int,
) -> None:
    model = MultimodalLesionClassifier(
        backbone_name=backbone_name,
        metadata_dim=10,
        pretrained=False,
        fusion_mode="gated",
    ).eval()
    assert model.backbone_name == expected_canonical
    assert model.visual_dim == expected_visual_dim

    images = torch.randn(2, 3, 224, 224)
    meta = torch.randn(2, 10)
    with torch.inference_mode():
        fused, gate = model.forward_features(images, meta)
        logits = model(images, meta)

    assert fused.shape == (2, expected_visual_dim + 64)
    assert gate is not None and gate.shape == (2, 64)
    assert logits.shape == (2, NUM_CLASSES)
    assert torch.isfinite(logits).all()

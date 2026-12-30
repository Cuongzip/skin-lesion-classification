"""Offline unit tests for symmetric 4x TTA, Temperature Scaling (T*), Reliability Diagram, and H4 artifact I/O."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.config import CLASS_NAMES, NUM_CLASSES
from src.evaluation.calibration import (
    CANDIDATE_DISPLAY_LABELS,
    apply_symmetric_tta_views,
    apply_temperature_scaling,
    combine_model_logits,
    compute_calibration_metrics,
    fit_temperature_scaling,
    load_calibration_temp_json,
    load_h4_logits_npz,
    parse_args,
    plot_reliability_diagram,
    plot_three_architectures_tta,
    predict_checkpoint_logits,
    save_calibration_temp_json,
    save_h4_logits_npz,
)
from src.training.trainer import TrainConfig, train_two_stage_visual_model


def test_symmetric_tta_views_preserve_shape_and_exact_flips() -> None:
    x = torch.arange(2 * 3 * 4 * 4, dtype=torch.float32).reshape(2, 3, 4, 4)
    v0, v_h, v_v, v_180 = apply_symmetric_tta_views(x)
    assert torch.equal(v0, x)
    assert torch.equal(v_h, torch.flip(x, dims=(-1,)))
    assert torch.equal(v_v, torch.flip(x, dims=(-2,)))
    assert torch.equal(v_180, torch.flip(x, dims=(-2, -1)))
    assert torch.equal(torch.flip(v_h, dims=(-2,)), v_180)

    with pytest.raises(ValueError, match="shape"):
        apply_symmetric_tta_views(torch.randn(2, 1, 4, 4))


def test_temperature_scaling_reduces_overconfident_nll_ece_and_preserves_argmax() -> None:
    rng = np.random.default_rng(42)
    n_samples = 400
    y_val = np.repeat(np.arange(NUM_CLASSES, dtype=np.int64), n_samples // NUM_CLASSES)

    # Construct strongly overconfident logits (scaled up by 4x) with ~75% top-1 accuracy.
    raw_logits = rng.normal(0.0, 0.8, size=(n_samples, NUM_CLASSES)).astype(np.float64)
    correct_mask = rng.random(n_samples) < 0.75
    raw_logits[correct_mask, y_val[correct_mask]] += 2.2
    raw_logits *= 4.0

    result = fit_temperature_scaling(raw_logits, y_val, split="val")
    assert result.temperature > 1.2
    assert result.argmax_preserved is True
    assert result.metrics_after.nll < result.metrics_before.nll
    assert result.metrics_after.ece < result.metrics_before.ece
    assert result.metrics_after.balanced_accuracy == pytest.approx(result.metrics_before.balanced_accuracy)
    assert sum(result.metrics_after.bin_counts) == n_samples

    # Anti-leakage lock: fitting T* on split == 'test' must be strictly blocked.
    with pytest.raises(ValueError, match="test split is locked"):
        fit_temperature_scaling(raw_logits, y_val, split="test")


def test_combine_model_logits_validation_and_weighted_average() -> None:
    a = np.ones((4, NUM_CLASSES), dtype=np.float32) * 2.0
    b = np.ones((4, NUM_CLASSES), dtype=np.float32) * 6.0
    equal = combine_model_logits([a, b])
    assert equal.dtype == np.float32
    np.testing.assert_allclose(equal, 4.0)

    weighted = combine_model_logits([a, b], weights=[3.0, 1.0])
    np.testing.assert_allclose(weighted, 3.0)

    with pytest.raises(ValueError, match="strictly positive"):
        combine_model_logits([a, b], weights=[1.0, 0.0])
    with pytest.raises(ValueError, match="shape"):
        combine_model_logits([a, np.ones((3, NUM_CLASSES), dtype=np.float32)])


def test_h4_npz_json_roundtrip_and_reliability_diagram(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    y_val = np.tile(np.arange(NUM_CLASSES, dtype=np.int64), 4)
    logits = rng.normal(0.0, 1.5, size=(len(y_val), NUM_CLASSES)).astype(np.float32)
    logits[np.arange(len(y_val)), y_val] += 1.8
    ids = np.array([f"ISIC_{i:05d}" for i in range(len(y_val))], dtype=str)

    result = fit_temperature_scaling(logits, y_val, split="val")
    npz_path = save_h4_logits_npz(
        tmp_path / "models" / "val_logits.npz",
        logits=logits,
        image_ids=ids,
        labels=y_val,
        temperature=result.temperature,
    )
    loaded = load_h4_logits_npz(npz_path, expected_image_ids=ids, expected_labels=y_val)
    np.testing.assert_allclose(loaded["logits"], logits)
    expected_probs = apply_temperature_scaling(logits, result.temperature)
    np.testing.assert_allclose(loaded["calibrated_probs"], expected_probs, atol=1e-5)
    assert loaded["temperature"] == pytest.approx(result.temperature)

    # Mismatched image_ids must fail loudly.
    swapped_ids = ids.copy()
    swapped_ids[0], swapped_ids[1] = swapped_ids[1], swapped_ids[0]
    with pytest.raises(ValueError, match="image_ids"):
        load_h4_logits_npz(npz_path, expected_image_ids=swapped_ids)

    json_path = save_calibration_temp_json(
        result,
        tmp_path / "models" / "calibration_temp.json",
        model_id="unit_test_tta4x",
        checkpoints=[tmp_path / "models" / "ckpt.pt"],
        weights=[1.0],
        use_tta=True,
    )
    loaded_json = load_calibration_temp_json(json_path)
    assert loaded_json["temperature"] == pytest.approx(result.temperature, abs=1e-5)
    assert loaded_json["split_fitted"] == "val"
    assert loaded_json["class_names"] == list(CLASS_NAMES)

    fig_path = plot_reliability_diagram(result, tmp_path / "figures" / "reliability_diagram.png")
    assert fig_path.is_file()
    assert fig_path.stat().st_size > 10_000


def test_predict_checkpoint_logits_tta_and_test_lock(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    rows: list[dict[str, object]] = []
    for split, n_per_cls in (("train", 2), ("val", 1)):
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            img_dir = tmp_path / "images" / split / cls_name
            img_dir.mkdir(parents=True, exist_ok=True)
            for k in range(n_per_cls):
                img_id = f"ISIC_{split}_{cls_idx}_{k}"
                rel_path = f"images/{split}/{cls_name}/{img_id}.jpg"
                Image.fromarray(rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)).save(tmp_path / rel_path)
                rows.append(
                    {
                        "image": img_id,
                        "label": cls_name,
                        "split": split,
                        "image_path": rel_path,
                    }
                )
    df = pd.DataFrame(rows)
    train_df = df.loc[df["split"] == "train"].reset_index(drop=True)
    val_df = df.loc[df["split"] == "val"].reset_index(drop=True)

    ckpt_path = tmp_path / "models" / "tiny.pt"
    cfg = TrainConfig(
        run_id="cal_unit_test",
        backbone_name="efficientnet_b0",
        stage1_epochs=1,
        stage2_epochs=0,
        batch_size=8,
        use_amp=False,
        pretrained=False,
        checkpoint_path=ckpt_path,
    )
    train_two_stage_visual_model(train_df, val_df, cfg, raw_dir=tmp_path, device=torch.device("cpu"), log_to_csv=False)

    logits_tta, ids, y_val, _ = predict_checkpoint_logits(
        ckpt_path,
        val_df,
        split="val",
        raw_dir=tmp_path,
        use_tta=True,
        use_amp=False,
        device=torch.device("cpu"),
    )
    assert logits_tta.shape == (len(val_df), NUM_CLASSES)
    assert np.isfinite(logits_tta).all()
    assert len(ids) == len(val_df)
    metrics = compute_calibration_metrics(y_val, apply_temperature_scaling(logits_tta, 1.0))
    assert 0.0 <= metrics.ece <= 1.0

    # Test split inference must be blocked by default.
    test_df = val_df.copy()
    test_df["split"] = "test"
    with pytest.raises(ValueError, match="locked"):
        predict_checkpoint_logits(
            ckpt_path,
            test_df,
            split="test",
            raw_dir=tmp_path,
            use_tta=True,
            use_amp=False,
            device=torch.device("cpu"),
        )


def test_parse_args_rejects_non_positive_or_non_finite_weights() -> None:
    for bad_weights in (["-1", "-1"], ["1", "-1"], ["1", "0"], ["1", "nan"], ["1", "inf"]):
        with pytest.raises(SystemExit):
            parse_args(["--checkpoints", "a.pt", "b.pt", "--weights", *bad_weights])

    valid = parse_args(["--checkpoints", "a.pt", "b.pt", "--weights", "0.6", "0.4"])
    assert valid.weights == [0.6, 0.4]
    assert valid.batch_size == 32


def test_calibration_metrics_clips_over_one_confidence_and_h4_guards(tmp_path: Path) -> None:
    # A row with max probability slightly > 1.0 (within atol=1e-4) must still land in the top ECE bin.
    probs = np.zeros((4, NUM_CLASSES), dtype=np.float64)
    probs[:, 0] = 1.00005
    y = np.zeros(4, dtype=np.int64)
    metrics = compute_calibration_metrics(y, probs)
    assert sum(metrics.bin_counts) == 4

    # 0-D scalar temperature must load cleanly, while out-of-range labels must be rejected.
    npz_scalar = tmp_path / "scalar_temp.npz"
    np.savez_compressed(
        npz_scalar,
        logits=np.zeros((4, NUM_CLASSES), dtype=np.float32),
        calibrated_probs=np.full((4, NUM_CLASSES), 1.0 / NUM_CLASSES, dtype=np.float32),
        image_ids=np.array(["a", "b", "c", "d"], dtype=str),
        labels=np.array([0, 1, 2, 3], dtype=np.int64),
        temperature=np.array(0.95, dtype=np.float64),
    )
    loaded = load_h4_logits_npz(npz_scalar)
    assert loaded["temperature"] == pytest.approx(0.95)

    npz_bad_label = tmp_path / "bad_label.npz"
    np.savez_compressed(
        npz_bad_label,
        logits=np.zeros((2, NUM_CLASSES), dtype=np.float32),
        calibrated_probs=np.full((2, NUM_CLASSES), 1.0 / NUM_CLASSES, dtype=np.float32),
        image_ids=np.array(["a", "b"], dtype=str),
        labels=np.array([0, NUM_CLASSES], dtype=np.int64),
        temperature=np.array([1.0], dtype=np.float64),
    )
    with pytest.raises(ValueError, match="labels must lie"):
        load_h4_logits_npz(npz_bad_label)

    # TTA comparison bar chart renderer must reproduce from summary DataFrame.
    summary_df = pd.DataFrame(
        [
            {
                "candidate": "w3_5_convnext_multimodal_ws_single",
                "val_bal_acc": 0.6300,
                "val_macro_f1": 0.5867,
                "val_malignant_auc": 0.9169,
                "val_mel_recall": 0.5207,
            },
            {
                "candidate": "ensemble_4models_tta4x",
                "val_bal_acc": 0.6532,
                "val_macro_f1": 0.6356,
                "val_malignant_auc": 0.9262,
                "val_mel_recall": 0.5596,
            },
        ]
    )
    out_fig = plot_three_architectures_tta(summary_df, tmp_path / "tta_chart.png")
    assert out_fig.is_file() and out_fig.stat().st_size > 10_000

    assert CANDIDATE_DISPLAY_LABELS["ensemble_4models_tta4x"] == "Ensemble 3 thế hệ (TTA 4x)"
    rel_named_fig = plot_reliability_diagram(
        fit_temperature_scaling(
            np.tile(np.array([[2.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]), (16, 1)), np.zeros(16, dtype=np.int64)
        ),
        tmp_path / "rel_named.png",
        model_label="ensemble_4models_tta4x",
    )
    assert rel_named_fig.is_file() and rel_named_fig.stat().st_size > 10_000

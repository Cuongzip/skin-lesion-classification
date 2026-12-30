"""Unit tests for Mini U-Net lesion segmentation and automatic ROI cropping (W5.1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.config import CLASS_NAMES
from src.features.roi_crop import RoiCropConfig
from src.models.unet_seg import (
    BCEDiceLoss,
    LesionSegmentationDataset,
    MiniUNetConfig,
    SoftDiceLoss,
    build_mini_unet,
    compute_bbox_iou,
    compute_sample_dice_iou,
    crop_roi_with_mini_unet,
    evaluate_roi_three_modes_locked_test,
    evaluate_roi_three_modes_val,
    evaluate_segmentation_split,
    load_mini_unet,
    predict_lesion_mask,
    train_mini_unet,
)


def _create_synthetic_seg_dataset(tmp_path: Path, n_train: int = 4, n_val: int = 2, n_test: int = 2) -> pd.DataFrame:
    """Create tiny synthetic RGB + binary lesion mask pairs on disk for fast unit tests."""
    rows: list[dict[str, object]] = []
    rng = np.random.default_rng(42)
    classes = ["MEL", "NV", "BCC", "BKL"]

    for split, count in (("train", n_train), ("val", n_val), ("test", n_test)):
        for i in range(count):
            cls_name = classes[i % len(classes)]
            img_id = f"SYN_{split}_{i:03d}"
            img_rel = f"images/{split}/{cls_name}/{img_id}.jpg"
            mask_rel = f"masks/{split}/{cls_name}/{img_id}.png"

            img_path = tmp_path / img_rel
            mask_path = tmp_path / mask_rel
            img_path.parent.mkdir(parents=True, exist_ok=True)
            mask_path.parent.mkdir(parents=True, exist_ok=True)

            rgb = rng.integers(80, 180, size=(224, 224, 3), dtype=np.uint8)
            mask = np.zeros((224, 224), dtype=np.uint8)
            mask[64:160, 64:160] = 255
            rgb[64:160, 64:160] = np.array([60, 40, 35], dtype=np.uint8)

            Image.fromarray(rgb, mode="RGB").save(img_path, format="JPEG")
            Image.fromarray(mask, mode="L").save(mask_path, format="PNG")
            rows.append(
                {
                    "image": img_id,
                    "label": cls_name,
                    "split": split,
                    "image_path": img_rel,
                    "mask_path": mask_rel,
                    "lesion_id": f"L_{split}_{i:03d}",
                }
            )
    return pd.DataFrame(rows)


def test_soft_dice_and_bce_dice_loss_behavior() -> None:
    targets = torch.zeros((2, 1, 16, 16), dtype=torch.float32)
    targets[:, :, 4:12, 4:12] = 1.0

    good_logits = torch.where(targets > 0.5, torch.full_like(targets, 8.0), torch.full_like(targets, -8.0))
    bad_logits = -good_logits

    dice_loss = SoftDiceLoss(smooth=1.0)
    combined_loss = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5, smooth=1.0)

    good_d = float(dice_loss(good_logits, targets).item())
    bad_d = float(dice_loss(bad_logits, targets).item())
    assert 0.0 <= good_d < 0.02
    assert bad_d > 0.90

    grad_logits = torch.zeros_like(targets, requires_grad=True)
    loss = combined_loss(grad_logits, targets)
    loss.backward()
    assert grad_logits.grad is not None
    assert torch.isfinite(grad_logits.grad).all()


def test_compute_sample_dice_iou_edge_cases() -> None:
    pred = np.zeros((3, 10, 10), dtype=np.uint8)
    gt = np.zeros((3, 10, 10), dtype=np.uint8)

    # Sample 0: exact match (area 25)
    pred[0, 0:5, 0:5] = 1
    gt[0, 0:5, 0:5] = 1
    # Sample 1: partial overlap (pred=20, gt=20, inter=10 -> dice=0.5, iou=1/3)
    pred[1, 0:4, 0:5] = 1
    gt[1, 2:6, 0:5] = 1
    # Sample 2: both empty -> convention dice=1.0, iou=1.0

    dice, iou, prec, rec = compute_sample_dice_iou(pred, gt)
    assert dice[0] == pytest.approx(1.0)
    assert iou[0] == pytest.approx(1.0)
    assert dice[1] == pytest.approx(0.5)
    assert iou[1] == pytest.approx(1.0 / 3.0)
    assert prec[1] == pytest.approx(0.5)
    assert rec[1] == pytest.approx(0.5)
    assert dice[2] == pytest.approx(1.0)
    assert iou[2] == pytest.approx(1.0)


def test_segmentation_dataset_guards_and_shapes(tmp_path: Path) -> None:
    df = _create_synthetic_seg_dataset(tmp_path)
    val_df = df.loc[df["split"] == "val"].reset_index(drop=True)

    ds = LesionSegmentationDataset(val_df, split="val", raw_dir=tmp_path)
    sample = ds[0]
    assert tuple(sample["image"].shape) == (3, 224, 224)
    assert tuple(sample["mask"].shape) == (1, 224, 224)
    assert set(np.unique(sample["mask"].numpy()).tolist()).issubset({0.0, 1.0})

    # Passing mixed splits must fail loudly.
    with pytest.raises(ValueError, match="unexpected splits"):
        LesionSegmentationDataset(df, split="val", raw_dir=tmp_path)


def test_train_load_predict_and_test_guard_smoke(tmp_path: Path) -> None:
    df = _create_synthetic_seg_dataset(tmp_path, n_train=4, n_val=2, n_test=2)
    ckpt_path = tmp_path / "models" / "mini_unet_smoke.pt"
    hist_path = tmp_path / "reports" / "w5_1_history.csv"

    cfg = MiniUNetConfig(
        encoder_name="mobilenet_v2",
        encoder_weights=None,
        epochs=1,
        batch_size=2,
        lr=1e-3,
        use_amp=False,
        num_workers=0,
        checkpoint_path=ckpt_path,
        history_csv_path=hist_path,
    )
    res = train_mini_unet(df, cfg, raw_dir=tmp_path, device="cpu")
    assert res.best_epoch == 1
    assert 0.0 <= res.best_val_dice <= 1.0
    assert ckpt_path.is_file()
    assert hist_path.is_file()

    model, payload = load_mini_unet(ckpt_path, device="cpu")
    assert payload["split_trained"] == "train"
    assert payload["split_selected"] == "val"

    # Non-224 input RGB image must return mask/prob matching original shape and valid ROI crop.
    non_square_rgb = np.full((180, 260, 3), 120, dtype=np.uint8)
    roi_res, pred_mask, prob_map = crop_roi_with_mini_unet(
        non_square_rgb,
        model,
        device="cpu",
        roi_config=RoiCropConfig(),
    )
    assert pred_mask.shape == (180, 260)
    assert prob_map.shape == (180, 260)
    assert roi_res.image.shape == (224, 224, 3)

    # Direct mask prediction validation guard.
    with pytest.raises(ValueError, match="uint8 RGB"):
        predict_lesion_mask(model, np.zeros((224, 224), dtype=np.uint8), device="cpu")  # type: ignore[arg-type]

    # Test-split evaluation must remain blocked unless explicitly unlocked after freezing model.
    with pytest.raises(ValueError, match="allow_test_eval=True"):
        evaluate_segmentation_split(model, df, split="test", raw_dir=tmp_path, batch_size=2, device="cpu")

    val_summary, val_per_cls = evaluate_segmentation_split(
        model,
        df,
        split="val",
        raw_dir=tmp_path,
        batch_size=2,
        device="cpu",
    )
    assert val_summary.split == "val"
    assert val_summary.n_samples == 2
    assert len(val_per_cls) >= 1


def test_build_mini_unet_forward_shape() -> None:
    model = build_mini_unet(encoder_name="mobilenet_v2", encoder_weights=None)
    model.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.inference_mode():
        y = model(x)
    assert tuple(y.shape) == (2, 1, 224, 224)


def test_train_segmentation_transform_is_deterministic_under_seed(tmp_path: Path) -> None:
    from src.utils import seed_everything

    df = _create_synthetic_seg_dataset(tmp_path, n_train=4, n_val=2, n_test=2)
    train_df = df.loc[df["split"] == "train"].reset_index(drop=True)

    seed_everything(42)
    ds_a = LesionSegmentationDataset(train_df, split="train", raw_dir=tmp_path, seed=42)
    sample_a = ds_a[0]

    seed_everything(42)
    ds_b = LesionSegmentationDataset(train_df, split="train", raw_dir=tmp_path, seed=42)
    sample_b = ds_b[0]

    assert torch.equal(sample_a["image"], sample_b["image"])
    assert torch.equal(sample_a["mask"], sample_b["mask"])


def test_soft_dice_and_bce_dice_loss_do_not_overflow_in_float16() -> None:
    # Full 224x224 mask has 50,176 ones -> 2*inter = 100,352 > float16 max (65,504).
    targets = torch.ones((2, 1, 224, 224), dtype=torch.float16)
    logits = torch.full((2, 1, 224, 224), 4.0, dtype=torch.float16)
    d_val = SoftDiceLoss()(logits, targets)
    c_val = BCEDiceLoss()(logits, targets)
    assert torch.isfinite(d_val)
    assert torch.isfinite(c_val)
    assert float(d_val.item()) < 0.05


def test_compute_bbox_iou_cases() -> None:
    assert compute_bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert compute_bbox_iou((0, 0, 10, 10), (10, 10, 20, 20)) == pytest.approx(0.0)
    assert compute_bbox_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50.0 / 150.0)


def test_evaluate_roi_three_modes_val_smoke(tmp_path: Path) -> None:
    from src.training.trainer import TrainConfig, train_two_stage_visual_model

    rng = np.random.default_rng(42)
    rows: list[dict[str, object]] = []
    for split in ("train", "val"):
        for cls_name in CLASS_NAMES:
            img_id = f"SYN_{split}_{cls_name}"
            img_rel = f"images/{split}/{cls_name}/{img_id}.jpg"
            mask_rel = f"masks/{split}/{cls_name}/{img_id}.png"
            (tmp_path / img_rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / mask_rel).parent.mkdir(parents=True, exist_ok=True)

            rgb = rng.integers(80, 180, size=(224, 224, 3), dtype=np.uint8)
            mask = np.zeros((224, 224), dtype=np.uint8)
            mask[64:160, 64:160] = 255
            Image.fromarray(rgb, mode="RGB").save(tmp_path / img_rel, format="JPEG")
            Image.fromarray(mask, mode="L").save(tmp_path / mask_rel, format="PNG")
            rows.append(
                {
                    "image": img_id,
                    "label": cls_name,
                    "split": split,
                    "image_path": img_rel,
                    "mask_path": mask_rel,
                    "lesion_id": f"L_{split}_{cls_name}",
                }
            )
    df = pd.DataFrame(rows)
    train_df = df.loc[df["split"] == "train"].reset_index(drop=True)
    val_df = df.loc[df["split"] == "val"].reset_index(drop=True)

    clf_ckpt = tmp_path / "models" / "tiny_clf.pt"
    train_two_stage_visual_model(
        train_df,
        val_df,
        TrainConfig(
            run_id="roi3_smoke",
            backbone_name="efficientnet_b0",
            imbalance_strategy="unweighted_ce",
            stage1_epochs=1,
            stage2_epochs=0,
            batch_size=4,
            use_amp=False,
            pretrained=False,
            checkpoint_path=clf_ckpt,
        ),
        raw_dir=tmp_path,
        device=torch.device("cpu"),
        log_to_csv=False,
    )

    unet = build_mini_unet(encoder_name="mobilenet_v2", encoder_weights=None)
    out_csv = tmp_path / "tables" / "w5_1_roi_3modes_val.csv"
    res = evaluate_roi_three_modes_val(
        unet,
        clf_ckpt,
        df,
        raw_dir=tmp_path,
        batch_size=4,
        device="cpu",
        use_amp=False,
        output_csv=out_csv,
    )
    assert res.n_val_samples == len(CLASS_NAMES)
    assert len(res.summary_df) == 3
    assert np.isnan(res.summary_df.loc[0, "roi_bbox_iou_vs_gt"])
    assert res.summary_df.loc[1, "roi_bbox_iou_vs_gt"] == pytest.approx(1.0)
    assert 0.0 <= float(res.mean_bbox_iou) <= 1.0
    assert out_csv.is_file()


def test_evaluate_roi_three_modes_locked_test_guard_and_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.evaluation.audits.raw_audit as raw_audit_mod
    from src.config import CLASS_TO_IDX, NUM_CLASSES
    from src.evaluation.calibration import (
        apply_temperature_scaling,
        fit_temperature_scaling,
        save_calibration_temp_json,
        save_h4_logits_npz,
    )
    from src.evaluation.thresholding import save_referral_config, select_referral_threshold

    rng = np.random.default_rng(7)
    rows: list[dict[str, object]] = []
    for cls_name in CLASS_NAMES:
        img_id = f"SYN_test_{cls_name}"
        img_rel = f"images/test/{cls_name}/{img_id}.jpg"
        mask_rel = f"masks/test/{cls_name}/{img_id}.png"
        (tmp_path / img_rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / mask_rel).parent.mkdir(parents=True, exist_ok=True)
        rgb = rng.integers(80, 180, size=(224, 224, 3), dtype=np.uint8)
        mask = np.zeros((224, 224), dtype=np.uint8)
        mask[64:160, 64:160] = 255
        Image.fromarray(rgb, mode="RGB").save(tmp_path / img_rel, format="JPEG")
        Image.fromarray(mask, mode="L").save(tmp_path / mask_rel, format="PNG")
        rows.append(
            {
                "image": img_id,
                "label": cls_name,
                "split": "test",
                "image_path": img_rel,
                "mask_path": mask_rel,
                "lesion_id": f"L_test_{cls_name}",
                "age_approx": 55.0,
                "sex": "male",
                "anatom_site_general": "anterior torso",
            }
        )
    df = pd.DataFrame(rows)
    y_test = df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    full_logits = rng.normal(0.0, 0.5, size=(len(df), NUM_CLASSES)).astype(np.float32)
    full_logits[np.arange(len(df)), y_test] += 1.5

    cal_res = fit_temperature_scaling(full_logits, y_test, split="val")
    probs = apply_temperature_scaling(full_logits, cal_res.temperature)
    sel = select_referral_threshold(y_test, probs, min_sensitivity=0.90, split="val")

    models_dir = tmp_path / "models"
    cal_json = save_calibration_temp_json(
        cal_res,
        models_dir / "calibration_temp.json",
        model_id="ensemble_4models_tta4x",
        checkpoints=[models_dir / "ckpt.pt"],
        weights=[1.0],
        use_tta=True,
    )
    ref_json = save_referral_config(
        sel,
        models_dir / "referral_config.json",
        temperature=cal_res.temperature,
        model_id="ensemble_4models_tta4x",
    )
    test_npz = save_h4_logits_npz(
        models_dir / "test_logits.npz",
        logits=full_logits,
        image_ids=df["image"].to_numpy(dtype=str),
        labels=y_test,
        temperature=cal_res.temperature,
    )

    unet = build_mini_unet(encoder_name="mobilenet_v2", encoder_weights=None)

    # Guard must block test evaluation when allow_test_eval=False.
    with pytest.raises(ValueError, match="allow_test_eval=True"):
        evaluate_roi_three_modes_locked_test(
            unet,
            df,
            allow_test_eval=False,
            raw_dir=tmp_path,
            test_logits_path=test_npz,
            calibration_temp_path=cal_json,
            referral_config_path=ref_json,
            device="cpu",
            use_amp=False,
        )

    def _fake_predict_ensemble(
        images_rgb: list[np.ndarray],
        meta_df: pd.DataFrame,
        **kwargs: object,
    ) -> np.ndarray:
        _ = (images_rgb, kwargs)
        return full_logits[: len(meta_df)].copy()

    monkeypatch.setattr(raw_audit_mod, "predict_locked_ensemble_on_rgb_list", _fake_predict_ensemble)

    out_csv = tmp_path / "tables" / "w5_1_roi_3modes_test.csv"
    res = evaluate_roi_three_modes_locked_test(
        unet,
        df,
        allow_test_eval=True,
        raw_dir=tmp_path,
        test_logits_path=test_npz,
        calibration_temp_path=cal_json,
        referral_config_path=ref_json,
        batch_size=4,
        parity_check_samples=4,
        device="cpu",
        use_amp=False,
        output_csv=out_csv,
    )
    expected_cols = [
        "mode",
        "requires_gt_mask",
        "fallback_rate_pct",
        "roi_bbox_iou_vs_gt",
        "test_bal_acc",
        "test_macro_f1",
        "test_mel_recall",
        "test_malignant_auc",
        "test_accuracy",
        "test_mal_sens",
        "test_mel_sens",
        "test_specificity",
        "test_referral_rate_pct",
        "test_ece",
        "infer_ms_per_img",
    ]
    assert list(res.summary_df.columns) == expected_cols
    assert len(res.summary_df) == 3
    assert np.isnan(res.summary_df.loc[0, "infer_ms_per_img"])
    assert float(res.summary_df.loc[1, "infer_ms_per_img"]) > 0.0
    assert float(res.summary_df.loc[2, "infer_ms_per_img"]) > 0.0
    assert res.n_test_samples == len(df)
    assert res.full_logits_max_diff == pytest.approx(0.0, abs=1e-6)
    assert out_csv.is_file()


def test_evaluate_roi_three_modes_locked_test_rejects_npz_temperature_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    import src.evaluation.audits.raw_audit as raw_audit_mod
    from src.config import CLASS_TO_IDX, NUM_CLASSES
    from src.evaluation.calibration import (
        apply_temperature_scaling,
        fit_temperature_scaling,
        save_calibration_temp_json,
        save_h4_logits_npz,
    )
    from src.evaluation.thresholding import save_referral_config, select_referral_threshold

    rng = np.random.default_rng(11)
    rows: list[dict[str, object]] = []
    for cls_name in CLASS_NAMES:
        img_id = f"SYN_test_{cls_name}"
        img_rel = f"images/test/{cls_name}/{img_id}.jpg"
        mask_rel = f"masks/test/{cls_name}/{img_id}.png"
        (tmp_path / img_rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / mask_rel).parent.mkdir(parents=True, exist_ok=True)
        rgb = rng.integers(80, 180, size=(224, 224, 3), dtype=np.uint8)
        mask = np.zeros((224, 224), dtype=np.uint8)
        mask[64:160, 64:160] = 255
        Image.fromarray(rgb, mode="RGB").save(tmp_path / img_rel, format="JPEG")
        Image.fromarray(mask, mode="L").save(tmp_path / mask_rel, format="PNG")
        rows.append(
            {
                "image": img_id,
                "label": cls_name,
                "split": "test",
                "image_path": img_rel,
                "mask_path": mask_rel,
                "lesion_id": f"L_test_{cls_name}",
                "age_approx": 55.0,
                "sex": "male",
                "anatom_site_general": "anterior torso",
            }
        )
    df = pd.DataFrame(rows)
    y_test = df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    full_logits = rng.normal(0.0, 0.5, size=(len(df), NUM_CLASSES)).astype(np.float32)
    full_logits[np.arange(len(df)), y_test] += 1.5

    cal_res = replace(fit_temperature_scaling(full_logits, y_test, split="val"), temperature=0.05)
    probs = apply_temperature_scaling(full_logits, 0.05)
    sel = select_referral_threshold(y_test, probs, min_sensitivity=0.90, split="val")

    models_dir = tmp_path / "models"
    cal_json = save_calibration_temp_json(
        cal_res,
        models_dir / "calibration_temp.json",
        model_id="ensemble_4models_tta4x",
        checkpoints=[models_dir / "ckpt.pt"],
        weights=[1.0],
        use_tta=True,
    )
    ref_json = save_referral_config(
        sel,
        models_dir / "referral_config.json",
        temperature=0.05,
        model_id="ensemble_4models_tta4x",
    )
    test_npz = save_h4_logits_npz(
        models_dir / "test_logits.npz",
        logits=full_logits,
        image_ids=df["image"].to_numpy(dtype=str),
        labels=y_test,
        temperature=0.10,
    )

    unet = build_mini_unet(encoder_name="mobilenet_v2", encoder_weights=None)
    unet_calls = 0
    ensemble_calls = 0

    def _fail_unet_forward(*args: object, **kwargs: object) -> torch.Tensor:
        nonlocal unet_calls
        unet_calls += 1
        raise AssertionError(f"unet.forward must not run on temperature mismatch: {args}, {kwargs}")

    def _fail_ensemble(*args: object, **kwargs: object) -> np.ndarray:
        nonlocal ensemble_calls
        ensemble_calls += 1
        raise AssertionError(f"predict_locked_ensemble_on_rgb_list must not run: {args}, {kwargs}")

    monkeypatch.setattr(unet, "forward", _fail_unet_forward)
    monkeypatch.setattr(raw_audit_mod, "predict_locked_ensemble_on_rgb_list", _fail_ensemble)

    out_csv = tmp_path / "tables" / "w5_1_roi_3modes_test.csv"
    with pytest.raises(ValueError, match="Temperature mismatch"):
        evaluate_roi_three_modes_locked_test(
            unet,
            df,
            allow_test_eval=True,
            raw_dir=tmp_path,
            test_logits_path=test_npz,
            calibration_temp_path=cal_json,
            referral_config_path=ref_json,
            batch_size=4,
            parity_check_samples=4,
            device="cpu",
            use_amp=False,
            output_csv=out_csv,
        )

    assert unet_calls == 0
    assert ensemble_calls == 0
    assert not out_csv.exists()

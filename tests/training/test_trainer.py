"""Offline unit tests for two-stage trainer, Val Balanced Accuracy checkpointing, and experiment_runs.csv logging."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.config import CLASS_NAMES, NUM_CLASSES
from src.models.backbones import VisualLesionClassifier, build_visual_classifier
from src.models.multimodal import MultimodalLesionClassifier
from src.training.trainer import (
    EXPERIMENT_RUNS_COLUMNS,
    TrainConfig,
    _train_one_epoch,
    append_experiment_run_csv,
    compute_val_metrics_from_logits,
    load_model_from_checkpoint,
    parse_args,
    train_two_stage_visual_model,
)


def _make_synthetic_dataset(
    root: Path, n_per_class_train: int = 2, n_per_class_val: int = 1
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows_train: list[dict[str, object]] = []
    rows_val: list[dict[str, object]] = []
    rng = np.random.default_rng(42)
    sexes = ("male", "female", None)
    sites = ("anterior torso", "head/neck", "palms/soles", None)

    for split, n_per_cls, target_rows in (("train", n_per_class_train, rows_train), ("val", n_per_class_val, rows_val)):
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            img_dir = root / "images" / split / cls_name
            img_dir.mkdir(parents=True, exist_ok=True)
            for k in range(n_per_cls):
                img_id = f"ISIC_{split}_{cls_idx}_{k}"
                rel_path = f"images/{split}/{cls_name}/{img_id}.jpg"
                arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
                Image.fromarray(arr).save(root / rel_path)
                target_rows.append(
                    {
                        "image": img_id,
                        "label": cls_name,
                        "split": split,
                        "image_path": rel_path,
                        "age_approx": float(30 + 5 * cls_idx) if k % 2 == 0 else np.nan,
                        "sex": sexes[(cls_idx + k) % len(sexes)],
                        "anatom_site_general": sites[(cls_idx + k) % len(sites)],
                    }
                )
    return pd.DataFrame(rows_train), pd.DataFrame(rows_val)


def test_compute_val_metrics_from_logits_perfect_and_majority() -> None:
    y_true = np.arange(NUM_CLASSES, dtype=np.int64)
    perfect_logits = np.full((NUM_CLASSES, NUM_CLASSES), -5.0, dtype=np.float32)
    perfect_logits[np.arange(NUM_CLASSES), y_true] = 5.0
    m_perf = compute_val_metrics_from_logits(y_true, perfect_logits)
    assert m_perf["val_bal_acc"] == pytest.approx(1.0)
    assert m_perf["val_macro_f1"] == pytest.approx(1.0)
    assert m_perf["val_mel_recall"] == pytest.approx(1.0)
    assert m_perf["val_malignant_auc"] == pytest.approx(1.0)

    # All-NV predictions yield Balanced Accuracy = 1/8 = 0.125 and MEL Recall = 0.0.
    nv_logits = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.float32)
    nv_logits[:, 1] = 10.0
    m_nv = compute_val_metrics_from_logits(y_true, nv_logits)
    assert m_nv["val_bal_acc"] == pytest.approx(0.125)
    assert m_nv["val_mel_recall"] == pytest.approx(0.0)


def test_append_experiment_run_csv_upserts_by_run_id(tmp_path: Path) -> None:
    csv_path = tmp_path / "experiment_runs.csv"
    append_experiment_run_csv({"run_id": "r1", "model": "effb0", "val_bal_acc": 0.55}, csv_path=csv_path)
    append_experiment_run_csv({"run_id": "r2", "model": "convnext", "val_bal_acc": 0.62}, csv_path=csv_path)
    append_experiment_run_csv({"run_id": "r1", "model": "effb0", "val_bal_acc": 0.66}, csv_path=csv_path)

    df = pd.read_csv(csv_path)
    assert list(df.columns) == list(EXPERIMENT_RUNS_COLUMNS)
    assert len(df) == 2
    assert float(df.loc[df["run_id"] == "r1", "val_bal_acc"].iloc[0]) == pytest.approx(0.66)


def test_train_two_stage_visual_model_end_to_end_and_blocks_test_split(tmp_path: Path) -> None:
    train_df, val_df = _make_synthetic_dataset(tmp_path, n_per_class_train=2, n_per_class_val=1)
    ckpt_path = tmp_path / "models" / "test_run.pt"
    runs_csv = tmp_path / "tables" / "experiment_runs.csv"

    cfg = TrainConfig(
        run_id="unit_test_effb0",
        backbone_name="efficientnet_b0",
        imbalance_strategy="effective_num_ce",
        aug_level="light",
        stage1_epochs=1,
        stage2_epochs=1,
        patience=2,
        batch_size=8,
        grad_accum_steps=1,
        use_amp=False,
        pretrained=False,
        checkpoint_path=ckpt_path,
        runs_csv_path=runs_csv,
        notes="offline unit test",
    )

    summary = train_two_stage_visual_model(
        train_df,
        val_df,
        cfg,
        raw_dir=tmp_path,
        device=torch.device("cpu"),
        log_to_csv=True,
    )

    assert summary.run_id == "unit_test_effb0"
    assert len(summary.history) == 2
    assert summary.history[0].stage == 1
    assert summary.history[1].stage == 2
    assert 1 <= summary.best_epoch <= 2
    assert ckpt_path.is_file()
    assert runs_csv.is_file()

    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert loaded["class_names"] == list(CLASS_NAMES)
    assert loaded["best_epoch"] == summary.best_epoch

    logged = pd.read_csv(runs_csv)
    assert len(logged) == 1
    assert logged.loc[0, "run_id"] == "unit_test_effb0"
    logged_params = json.loads(str(logged.loc[0, "params"]))
    assert logged_params["label_smoothing"] == pytest.approx(0.0)
    assert logged_params["drop_path_rate"] == pytest.approx(0.1)

    # Guardrail: passing split=='test' as validation DataFrame must be rejected immediately.
    bad_val_df = val_df.copy()
    bad_val_df["split"] = "test"
    with pytest.raises(ValueError, match="test split is locked"):
        train_two_stage_visual_model(
            train_df, bad_val_df, cfg, raw_dir=tmp_path, device=torch.device("cpu"), log_to_csv=False
        )


def test_parse_args_label_smoothing_and_stage1_freezes_backbone_bn() -> None:
    parsed = parse_args(["--run-id", "ls_test", "--label-smoothing", "0.05", "--drop-path-rate", "0.2"])
    assert parsed.label_smoothing == pytest.approx(0.05)
    assert parsed.drop_path_rate == pytest.approx(0.2)

    with pytest.raises(ValueError, match="label_smoothing"):
        TrainConfig(run_id="bad_ls", label_smoothing=1.0)

    # Verify freeze_backbone_eval=True keeps backbone BatchNorm running_mean frozen during Stage 1.
    model = build_visual_classifier("efficientnet_b0", pretrained=False)
    model.freeze_backbone()
    bn_layers = [m for m in model.backbone.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert bn_layers
    before_means = [bn.running_mean.detach().clone() for bn in bn_layers if bn.running_mean is not None]

    dummy_loader = [
        {
            "image": torch.randn(4, 3, 224, 224) * 5.0 + 3.0,
            "label": torch.tensor([0, 1, 2, 3], dtype=torch.long),
        }
    ]
    optimizer = torch.optim.AdamW(model.get_param_groups(lr_backbone=1e-4, lr_head=1e-3))
    scaler = torch.amp.GradScaler(device="cpu", enabled=False)
    _train_one_epoch(
        model,
        dummy_loader,  # type: ignore[arg-type]
        torch.nn.CrossEntropyLoss(),
        optimizer,
        scaler,
        device=torch.device("cpu"),
        use_amp=False,
        grad_accum_steps=1,
        max_grad_norm=1.0,
        freeze_backbone_eval=True,
    )
    assert not model.backbone.training
    assert model.classifier.training
    for bn, before in zip(bn_layers, before_means, strict=True):
        assert bn.running_mean is not None
        assert torch.allclose(bn.running_mean, before)


def test_trainer_persists_checkpoint_immediately_on_improvement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_df, val_df = _make_synthetic_dataset(tmp_path, n_per_class_train=2, n_per_class_val=1)
    ckpt_path = tmp_path / "models" / "interrupted_run.pt"

    call_count = 0
    real_train_epoch = _train_one_epoch

    def _interrupt_on_second_epoch(*args: object, **kwargs: object) -> float:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("Simulated mid-run GPU interruption")
        return real_train_epoch(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("src.training.trainer._train_one_epoch", _interrupt_on_second_epoch)

    cfg = TrainConfig(
        run_id="interrupt_test",
        backbone_name="efficientnet_b0",
        stage1_epochs=1,
        stage2_epochs=2,
        batch_size=8,
        use_amp=False,
        pretrained=False,
        checkpoint_path=ckpt_path,
    )
    with pytest.raises(RuntimeError, match="Simulated mid-run GPU interruption"):
        train_two_stage_visual_model(
            train_df, val_df, cfg, raw_dir=tmp_path, device=torch.device("cpu"), log_to_csv=False
        )

    assert ckpt_path.is_file()
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert loaded["best_epoch"] == 1
    assert loaded["run_id"] == "interrupt_test"

    reloaded_visual, payload_visual = load_model_from_checkpoint(ckpt_path, device="cpu")
    assert isinstance(reloaded_visual, VisualLesionClassifier)
    assert payload_visual["is_multimodal"] is False


def test_train_multimodal_two_stage_and_checkpoint_reload(tmp_path: Path) -> None:
    parsed = parse_args(
        ["--run-id", "mm_cli", "--use-metadata", "--fusion-mode", "concat", "--modality-dropout-p", "0.25"]
    )
    assert parsed.use_metadata is True
    assert parsed.fusion_mode == "concat"
    assert parsed.modality_dropout_p == pytest.approx(0.25)

    train_df, val_df = _make_synthetic_dataset(tmp_path, n_per_class_train=2, n_per_class_val=1)
    ckpt_path = tmp_path / "models" / "mm_run.pt"
    runs_csv = tmp_path / "tables" / "experiment_runs.csv"

    cfg = TrainConfig(
        run_id="unit_test_mm_effb0",
        backbone_name="efficientnet_b0",
        imbalance_strategy="weighted_sampler",
        label_smoothing=0.05,
        aug_level="light",
        stage1_epochs=1,
        stage2_epochs=1,
        patience=2,
        batch_size=8,
        use_metadata=True,
        fusion_mode="gated",
        modality_dropout_p=0.3,
        use_amp=False,
        pretrained=False,
        checkpoint_path=ckpt_path,
        runs_csv_path=runs_csv,
        notes="offline multimodal unit test",
    )
    summary = train_two_stage_visual_model(
        train_df,
        val_df,
        cfg,
        raw_dir=tmp_path,
        device=torch.device("cpu"),
        log_to_csv=True,
    )
    assert summary.checkpoint_path == ckpt_path
    assert ckpt_path.is_file()

    logged = pd.read_csv(runs_csv)
    assert logged.loc[0, "model"] == "efficientnet_b0+meta_gated"
    logged_params = json.loads(str(logged.loc[0, "params"]))
    assert logged_params["use_metadata"] is True
    assert logged_params["fusion_mode"] == "gated"

    reloaded_mm, payload_mm = load_model_from_checkpoint(ckpt_path, device="cpu")
    assert isinstance(reloaded_mm, MultimodalLesionClassifier)
    assert payload_mm["is_multimodal"] is True
    d_meta = int(payload_mm["metadata_dim"])
    with torch.inference_mode():
        logits_with_meta = reloaded_mm(torch.randn(2, 3, 224, 224), torch.randn(2, d_meta))
        logits_missing_meta = reloaded_mm(torch.randn(2, 3, 224, 224), None)
    assert logits_with_meta.shape == (2, NUM_CLASSES)
    assert torch.isfinite(logits_with_meta).all()
    assert torch.isfinite(logits_missing_meta).all()

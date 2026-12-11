"""Offline unit tests for two-stage trainer, Val Balanced Accuracy checkpointing, and experiment_runs.csv logging."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.config import CLASS_NAMES, NUM_CLASSES
from src.training.trainer import (
    EXPERIMENT_RUNS_COLUMNS,
    TrainConfig,
    append_experiment_run_csv,
    compute_val_metrics_from_logits,
    train_two_stage_visual_model,
)


def _make_synthetic_dataset(
    root: Path, n_per_class_train: int = 2, n_per_class_val: int = 1
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows_train: list[dict[str, object]] = []
    rows_val: list[dict[str, object]] = []
    rng = np.random.default_rng(42)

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

    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert loaded["class_names"] == list(CLASS_NAMES)
    assert loaded["best_epoch"] == summary.best_epoch

    logged = pd.read_csv(runs_csv)
    assert len(logged) == 1
    assert logged.loc[0, "run_id"] == "unit_test_effb0"

    # Guardrail: passing split=='test' as validation DataFrame must be rejected immediately.
    bad_val_df = val_df.copy()
    bad_val_df["split"] = "test"
    with pytest.raises(ValueError, match="test split is locked"):
        train_two_stage_visual_model(
            train_df, bad_val_df, cfg, raw_dir=tmp_path, device=torch.device("cpu"), log_to_csv=False
        )

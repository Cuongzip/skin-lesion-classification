"""Tests for controlled multimodal No-EDA vs EDA 2x2 comparison on validation split."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from scripts import run_eda_vs_no_eda_gpu
from src.config import CLASS_NAMES, CLASS_TO_IDX, LABELS_COLUMNS, NUM_CLASSES
from src.evaluation.calibration import apply_temperature_scaling, predict_checkpoint_logits
from src.evaluation.eda_impact import (
    CNN_2X2_CHART_GROUPS,
    CONTROLLED_CNN_ORDER,
    CONTROLLED_CNN_SPECS,
    EDA_COMPARISON_COLUMNS,
    EXPECTED_EDA_COMPARISON_IDS,
    TRACK_DL_CONVNEXT,
    TRACK_DL_EFFB0,
    TRACK_DL_RESNET50,
    TRACK_ENSEMBLE_REF,
    _expected_checkpoint_protocol_config,
    _file_sha256,
    _prepare_train_val,
    _record_completed_run_provenance,
    attach_track_deltas,
    build_cnn_controlled_configs,
    check_reusable_checkpoint,
    compute_comparison_row,
    compute_train_val_fingerprint,
    normalize_controlled_cnn_backbones,
    plot_eda_vs_no_eda_comparison,
    plot_eda_vs_no_eda_macro_f1,
    run_full_eda_vs_no_eda_comparison,
    select_best_tuning_trial,
    validate_cnn_group_invariants,
    validate_eda_comparison_table,
)
from src.evaluation.eda_impact import experiment as eda_impact_experiment
from src.features.metadata import MetadataPreprocessor
from src.training.trainer import (
    TrainConfig,
    TrainSummary,
    append_experiment_run_csv,
    load_model_from_checkpoint,
    train_two_stage_visual_model,
)

ALL_ISIC_SITES: tuple[str, ...] = (
    "anterior torso",
    "head/neck",
    "lateral torso",
    "lower extremity",
    "oral/genital",
    "palms/soles",
    "posterior torso",
    "upper extremity",
)


def _make_synthetic_labels(
    tmp_path: Path,
    *,
    n_train: int = 32,
    n_val: int = 16,
    n_test: int = 16,
    create_images: bool = False,
) -> tuple[pd.DataFrame, Path, Path]:
    raw_dir = tmp_path / "raw"
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(42)

    def _add_split(split_name: str, count: int, offset: int) -> None:
        for i in range(count):
            cls = CLASS_NAMES[i % NUM_CLASSES]
            img_id = f"ISIC_{offset + i:05d}"
            site = ALL_ISIC_SITES[i % len(ALL_ISIC_SITES)]
            sex = "female" if i % 2 == 0 else "male"
            age = np.nan if (split_name == "train" and i == 0) else float(25 + (i % 10) * 6)
            img_rel = f"images/{split_name}/{cls}/{img_id}.jpg"
            mask_rel = f"masks/{split_name}/{cls}/{img_id}.png"
            if create_images:
                img_file = raw_dir / img_rel
                img_file.parent.mkdir(parents=True, exist_ok=True)
                arr = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
                Image.fromarray(arr).save(img_file)
            rows.append(
                {
                    "image": img_id,
                    "label": cls,
                    "split": split_name,
                    "image_path": img_rel,
                    "mask_path": mask_rel,
                    "lesion_id": f"{split_name.upper()}_LES_{i:04d}",
                    "age_approx": age,
                    "sex": sex,
                    "anatom_site_general": site,
                }
            )

    _add_split("train", n_train, 1000)
    _add_split("val", n_val, 2000)
    _add_split("test", n_test, 3000)

    df = pd.DataFrame(rows, columns=list(LABELS_COLUMNS))
    labels_csv = raw_dir / "labels.csv"
    labels_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(labels_csv, index=False)
    return df, labels_csv, raw_dir


def _write_synthetic_locked_ensemble_artifacts(
    tmp_path: Path,
    val_df: pd.DataFrame,
) -> tuple[Path, Path, Path]:
    y_val = val_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    rng = np.random.default_rng(7)
    logits = rng.normal(0.0, 0.5, size=(len(val_df), NUM_CLASSES)).astype(np.float32)
    logits[np.arange(len(val_df)), y_val] += 1.8

    val_logits_path = tmp_path / "val_logits.npz"
    temp_val = 0.974349
    cal_probs = apply_temperature_scaling(logits, temp_val).astype(np.float32)
    np.savez(
        val_logits_path,
        logits=logits,
        calibrated_probs=cal_probs,
        temperature=np.asarray(temp_val, dtype=np.float32),
        image_ids=val_df["image"].astype(str).to_numpy(dtype=str),
        labels=y_val,
    )
    cal_temp_path = tmp_path / "calibration_temp.json"
    cal_temp_path.write_text(
        json.dumps(
            {
                "temperature": 0.974349,
                "model_id": "ensemble_4models_tta4x",
                "tta_views": 4,
                "checkpoints": ["m1.pt", "m2.pt", "m3.pt", "m4.pt"],
                "weights": [0.45, 0.25, 0.20, 0.10],
            }
        ),
        encoding="utf-8",
    )
    ref_cfg_path = tmp_path / "referral_config.json"
    ref_cfg_path.write_text(json.dumps({"tau_star": 0.323234}), encoding="utf-8")
    return val_logits_path, cal_temp_path, ref_cfg_path


def _synthetic_probs(y_val: np.ndarray, acc_target: float) -> np.ndarray:
    n_rows = len(y_val)
    n_correct = max(1, min(n_rows, int(round(n_rows * min(max(acc_target, 0.15), 0.98)))))
    logits = np.full((n_rows, NUM_CLASSES), -0.4, dtype=np.float64)
    for idx in range(n_rows):
        pred_cls = int(y_val[idx]) if idx < n_correct else int((y_val[idx] + 1) % NUM_CLASSES)
        logits[idx, pred_cls] = 2.0
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def _build_synthetic_13_row_df() -> pd.DataFrame:
    y_val = np.tile(np.arange(NUM_CLASSES, dtype=np.int64), 4)
    rows: list[dict[str, Any]] = []

    backbone_tracks = (
        ("efficientnet_b0", TRACK_DL_EFFB0, 0.44, 0.53, 0.63, 0.72),
        ("resnet50", TRACK_DL_RESNET50, 0.41, 0.50, 0.59, 0.69),
        ("convnext_tiny", TRACK_DL_CONVNEXT, 0.47, 0.56, 0.66, 0.75),
    )
    for bb, track, b_raw, b_rt, b_eda, b_et in backbone_tracks:
        spec = CONTROLLED_CNN_SPECS[bb]
        p_raw = _synthetic_probs(y_val, b_raw)
        p_rt = _synthetic_probs(y_val, b_rt)
        p_eda = _synthetic_probs(y_val, b_eda)
        p_et = _synthetic_probs(y_val, b_et)

        raw_params = {
            "aug_level": "none",
            "backbone_name": bb,
            "batch_size": spec.batch_size,
            "checkpoint": f"models/eda_ctrl_mm_{bb}_raw.pt",
            "effective_batch_size": 32,
            "fusion_mode": "concat",
            "grad_accum_steps": spec.grad_accum_steps,
            "imbalance_strategy": "unweighted_ce",
            "include_age_missing": False,
            "include_metadata_interactions": False,
            "lr_backbone": 1e-4,
            "metadata_dim": 13,
            "modality_dropout_p": 0.0,
            "pretrained": True,
            "stage1_epochs": 0,
            "stage2_epochs": 8,
            "total_epochs": 8,
            "tta_views": 1,
            "use_metadata": True,
        }
        r_raw = compute_comparison_row(
            experiment_id=spec.raw_run_id,
            track=track,
            label_vi=f"{spec.display_name}: raw",
            has_eda_preprocessing=False,
            has_imbalance_handling=False,
            has_tuning=False,
            model_family=spec.display_name,
            hardware="GPU",
            seed=42,
            best_epoch=4,
            train_time_sec=60.0,
            params=raw_params,
            y_val=y_val,
            val_probs=p_raw,
            notes="raw",
            model_group=spec.model_group,
            stage_role="no_eda",
        )
        r_rt_probe = compute_comparison_row(
            experiment_id=spec.raw_tuned_run_id,
            track=track,
            label_vi=f"{spec.display_name}: raw tuned",
            has_eda_preprocessing=False,
            has_imbalance_handling=False,
            has_tuning=True,
            model_family=spec.display_name,
            hardware="GPU",
            seed=42,
            best_epoch=5,
            train_time_sec=180.0,
            params={
                **raw_params,
                "lr_backbone": 3e-4,
                "selected_lr_backbone": 3e-4,
                "selected_run_id": f"{spec.raw_run_id}_lr3e4",
                "selection_criterion": "val_balanced_accuracy",
                "trial_log": [
                    {
                        "run_id": spec.raw_run_id,
                        "lr_backbone": 1e-4,
                        "val_balanced_accuracy": r_raw["val_balanced_accuracy"],
                        "val_macro_f1": r_raw["val_macro_f1"],
                        "checkpoint": f"models/eda_ctrl_mm_{bb}_raw.pt",
                    },
                    {
                        "run_id": f"{spec.raw_run_id}_lr3e4",
                        "lr_backbone": 3e-4,
                        "val_balanced_accuracy": 0.0,
                        "val_macro_f1": 0.0,
                        "checkpoint": f"models/eda_ctrl_mm_{bb}_raw_tune_lr3e4.pt",
                    },
                ],
            },
            y_val=y_val,
            val_probs=p_rt,
            notes="raw tuned",
            model_group=spec.model_group,
            stage_role="no_eda_tuned",
        )
        rt_params = json.loads(r_rt_probe["params_json"])
        rt_params["trial_log"][1]["val_balanced_accuracy"] = r_rt_probe["val_balanced_accuracy"]
        rt_params["trial_log"][1]["val_macro_f1"] = r_rt_probe["val_macro_f1"]
        r_rt_probe["params_json"] = json.dumps(rt_params, sort_keys=True)

        eda_params = {
            **raw_params,
            "aug_level": "medium",
            "checkpoint": f"models/eda_ctrl_mm_{bb}_eda_balanced.pt",
            "fusion_mode": "gated",
            "imbalance_strategy": "weighted_sampler",
            "include_age_missing": True,
            "include_metadata_interactions": True,
            "metadata_dim": 29,
            "modality_dropout_p": 0.3,
            "sampler_power": 0.5,
            "stage1_epochs": 2,
            "stage2_epochs": 6,
        }
        r_eda = compute_comparison_row(
            experiment_id=spec.eda_run_id,
            track=track,
            label_vi=f"{spec.display_name}: eda",
            has_eda_preprocessing=True,
            has_imbalance_handling=True,
            has_tuning=False,
            model_family=spec.display_name,
            hardware="GPU",
            seed=42,
            best_epoch=6,
            train_time_sec=65.0,
            params=eda_params,
            y_val=y_val,
            val_probs=p_eda,
            notes="eda",
            model_group=spec.model_group,
            stage_role="eda",
        )
        r_et_probe = compute_comparison_row(
            experiment_id=spec.tuned_run_id,
            track=track,
            label_vi=f"{spec.display_name}: eda tuned",
            has_eda_preprocessing=True,
            has_imbalance_handling=True,
            has_tuning=True,
            model_family=spec.display_name,
            hardware="GPU",
            seed=42,
            best_epoch=7,
            train_time_sec=190.0,
            params={
                **eda_params,
                "lr_backbone": 5e-5,
                "selected_lr_backbone": 5e-5,
                "selected_run_id": f"{spec.eda_run_id}_lr5e5",
                "selection_criterion": "val_balanced_accuracy",
                "trial_log": [
                    {
                        "run_id": spec.eda_run_id,
                        "lr_backbone": 1e-4,
                        "val_balanced_accuracy": r_eda["val_balanced_accuracy"],
                        "val_macro_f1": r_eda["val_macro_f1"],
                        "checkpoint": f"models/eda_ctrl_mm_{bb}_eda_balanced.pt",
                    },
                    {
                        "run_id": f"{spec.eda_run_id}_lr5e5",
                        "lr_backbone": 5e-5,
                        "val_balanced_accuracy": 0.0,
                        "val_macro_f1": 0.0,
                        "checkpoint": f"models/eda_ctrl_mm_{bb}_tune_lr5e5.pt",
                    },
                ],
            },
            y_val=y_val,
            val_probs=p_et,
            notes="eda tuned",
            model_group=spec.model_group,
            stage_role="eda_tuned",
        )
        et_params = json.loads(r_et_probe["params_json"])
        et_params["trial_log"][1]["val_balanced_accuracy"] = r_et_probe["val_balanced_accuracy"]
        et_params["trial_log"][1]["val_macro_f1"] = r_et_probe["val_macro_f1"]
        r_et_probe["params_json"] = json.dumps(et_params, sort_keys=True)

        rows.extend([r_raw, r_rt_probe, r_eda, r_et_probe])

    rows.append(
        compute_comparison_row(
            experiment_id="dl_eda_full_pipeline_tuned_ensemble",
            track=TRACK_ENSEMBLE_REF,
            label_vi="Ensemble reference",
            has_eda_preprocessing=True,
            has_imbalance_handling=True,
            has_tuning=True,
            model_family="Ensemble",
            hardware="GPU",
            seed=42,
            best_epoch=None,
            train_time_sec=None,
            params={"tta_views": 4, "use_metadata": True, "weights": [0.45, 0.25, 0.20, 0.10]},
            y_val=y_val,
            val_probs=_synthetic_probs(y_val, 0.90),
            tau_star=0.323234,
            notes="locked ensemble",
            model_group="ensemble_reference",
            stage_role="auxiliary_ensemble",
            source_origin="locked_h4_val_logits",
        )
    )
    return attach_track_deltas(rows)


def test_anti_leakage_blocks_test_split(tmp_path: Path) -> None:
    labels_df, _, _ = _make_synthetic_labels(tmp_path)
    with pytest.raises(ValueError, match="Test split is strictly locked"):
        _prepare_train_val(labels_df, eval_split="test", expected_splits=None)


def test_controlled_multimodal_configs_enforce_2x2_invariants_and_isolation(tmp_path: Path) -> None:
    for bb in CONTROLLED_CNN_ORDER:
        bundle = build_cnn_controlled_configs(
            bb,
            checkpoint_dir=tmp_path / "models",
            runs_csv_path=tmp_path / "gpu_runs.csv",
            pretrained=False,
            use_amp=False,
        )
        validate_cnn_group_invariants(bundle)

        for raw_cfg in (bundle["raw"], *bundle["raw_tune_trials"]):
            assert raw_cfg.use_metadata is True
            assert raw_cfg.fusion_mode == "concat"
            assert raw_cfg.modality_dropout_p == pytest.approx(0.0)
            assert raw_cfg.include_metadata_interactions is False
            assert raw_cfg.include_age_missing is False
            assert raw_cfg.aug_level == "none"
            assert raw_cfg.stage1_epochs == 0 and raw_cfg.stage2_epochs == 8
            assert raw_cfg.imbalance_strategy == "unweighted_ce"
            assert raw_cfg.checkpoint_path is not None and raw_cfg.checkpoint_path.name.startswith("eda_ctrl_mm_")

        for eda_cfg in (bundle["eda"], *bundle["tune_trials"]):
            assert eda_cfg.use_metadata is True
            assert eda_cfg.fusion_mode == "gated"
            assert eda_cfg.modality_dropout_p == pytest.approx(0.3)
            assert eda_cfg.include_metadata_interactions is True
            assert eda_cfg.include_age_missing is True
            assert eda_cfg.aug_level == "medium"
            assert eda_cfg.stage1_epochs == 2 and eda_cfg.stage2_epochs == 6
            assert eda_cfg.imbalance_strategy == "weighted_sampler"
            assert eda_cfg.checkpoint_path is not None and eda_cfg.checkpoint_path.name.startswith("eda_ctrl_mm_")

    # Tampering invariants must fail fast.
    bad_bundle = build_cnn_controlled_configs("efficientnet_b0", checkpoint_dir=tmp_path)
    bad_raw = dataclasses.replace(bad_bundle["raw"], fusion_mode="gated")
    with pytest.raises(ValueError, match="concat fusion"):
        validate_cnn_group_invariants({**bad_bundle, "raw": bad_raw})

    bad_img_only = dataclasses.replace(bad_bundle["eda"], use_metadata=False)
    with pytest.raises(ValueError, match="use_metadata=True"):
        validate_cnn_group_invariants({**bad_bundle, "eda": bad_img_only})

    bad_age_flag = dataclasses.replace(bad_bundle["raw"], include_age_missing=True)
    with pytest.raises(ValueError, match="include_age_missing=False"):
        validate_cnn_group_invariants({**bad_bundle, "raw": bad_age_flag})


def test_select_best_tuning_trial_keeps_default_when_best_or_tied() -> None:
    tied = [
        {"trial_entry": {"run_id": "default_run", "val_balanced_accuracy": 0.61}},
        {"trial_entry": {"run_id": "alt_run", "val_balanced_accuracy": 0.61}},
    ]
    winner, default_won = select_best_tuning_trial(tied, default_run_id="default_run")
    assert winner["trial_entry"]["run_id"] == "default_run"
    assert default_won is True

    improved = [
        {"trial_entry": {"run_id": "default_run", "val_balanced_accuracy": 0.61}},
        {"trial_entry": {"run_id": "alt_run", "val_balanced_accuracy": 0.63}},
    ]
    winner2, default_won2 = select_best_tuning_trial(improved, default_run_id="default_run")
    assert winner2["trial_entry"]["run_id"] == "alt_run"
    assert default_won2 is False


def test_validate_comparison_table_and_300_dpi_figures(tmp_path: Path) -> None:
    df = _build_synthetic_13_row_df()
    assert tuple(df.columns) == EDA_COMPARISON_COLUMNS
    assert tuple(df["experiment_id"].tolist()) == EXPECTED_EDA_COMPARISON_IDS
    validate_eda_comparison_table(df)

    # Reject missing row.
    with pytest.raises(ValueError, match="exact 13-row schema"):
        validate_eda_comparison_table(df.iloc[:-1].copy())

    # Reject image-only row in multimodal column.
    bad_df = df.copy()
    p0 = json.loads(str(bad_df.loc[0, "params_json"]))
    p0["use_metadata"] = False
    bad_df.loc[0, "params_json"] = json.dumps(p0)
    with pytest.raises(ValueError, match="use_metadata=True"):
        validate_eda_comparison_table(bad_df)

    # Render both 300 DPI PNGs and verify labels.
    assert [g.display_label for g in CNN_2X2_CHART_GROUPS] == [
        "EfficientNet-B0 + Meta",
        "ResNet-50 + Meta",
        "ConvNeXt-Tiny + Meta",
    ]
    ba_png = plot_eda_vs_no_eda_comparison(df, tmp_path / "ba.png", dpi=300)
    f1_png = plot_eda_vs_no_eda_macro_f1(df, tmp_path / "f1.png", dpi=300)
    assert ba_png.is_file() and ba_png.stat().st_size > 10_000
    assert f1_png.is_file() and f1_png.stat().st_size > 10_000
    with Image.open(ba_png) as im_ba, Image.open(f1_png) as im_f1:
        assert im_ba.info.get("dpi", (0, 0))[0] >= 299
        assert im_f1.info.get("dpi", (0, 0))[0] >= 299


def test_reusable_checkpoint_guard_rejects_image_only_and_mismatched_multimodal(tmp_path: Path) -> None:
    bundle = build_cnn_controlled_configs(
        "efficientnet_b0",
        checkpoint_dir=tmp_path / "models",
        runs_csv_path=tmp_path / "gpu_runs.csv",
        pretrained=False,
        use_amp=False,
    )
    cfg: TrainConfig = bundle["eda"]
    assert cfg.checkpoint_path is not None
    cfg.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    fp = "a" * 64

    def _write_ckpt(overrides: dict[str, Any] | None = None, cfg_overrides: dict[str, Any] | None = None) -> None:
        saved_cfg = dataclasses.asdict(cfg)
        saved_cfg["checkpoint_path"] = str(cfg.checkpoint_path)
        saved_cfg["runs_csv_path"] = str(cfg.runs_csv_path)
        if cfg_overrides:
            saved_cfg.update(cfg_overrides)
        payload: dict[str, Any] = {
            "run_id": cfg.run_id,
            "backbone_name": "efficientnet_b0",
            "class_names": list(CLASS_NAMES),
            "is_multimodal": True,
            "metadata_dim": 29,
            "fusion_mode": cfg.fusion_mode,
            "best_epoch": 5,
            "best_val_bal_acc": 0.6123,
            "best_val_metrics": {
                "val_bal_acc": 0.6123,
                "val_macro_f1": 0.5912,
                "val_mel_recall": 0.5400,
                "val_malignant_auc": 0.9012,
                "val_accuracy": 0.7200,
            },
            "config": saved_cfg,
            "model_state_dict": {},
        }
        if overrides:
            payload.update(overrides)
        torch.save(payload, cfg.checkpoint_path)

    _write_ckpt()
    params_log = {
        "strategy": cfg.imbalance_strategy,
        "sampler_power": cfg.sampler_power,
        "drop_path_rate": cfg.drop_path_rate,
        "aug": cfg.aug_level,
        "s1_ep": cfg.stage1_epochs,
        "s2_ep": cfg.stage2_epochs,
        "eff_bs": cfg.batch_size * cfg.grad_accum_steps,
        "lr_bb": cfg.lr_backbone,
        "lr_head": cfg.lr_head,
        "seed": cfg.seed,
        "use_metadata": True,
        "fusion_mode": cfg.fusion_mode,
        "modality_dropout_p": cfg.modality_dropout_p,
        "include_metadata_interactions": cfg.include_metadata_interactions,
        "include_age_missing": cfg.include_age_missing,
    }
    append_experiment_run_csv(
        {
            "run_id": cfg.run_id,
            "model": f"{cfg.backbone_name}+meta_{cfg.fusion_mode}",
            "params": json.dumps(params_log, sort_keys=True),
            "train_time_min": 1.2,
            "best_epoch": 5,
            "val_bal_acc": 0.6123,
            "val_macro_f1": 0.5912,
            "val_mel_recall": 0.5400,
            "val_df_recall": 0.5,
            "val_vasc_recall": 0.5,
            "val_malignant_auc": 0.9012,
            "val_accuracy": 0.7200,
            "notes": "",
        },
        csv_path=cfg.runs_csv_path,
    )
    summary = TrainSummary(
        run_id=cfg.run_id,
        backbone_name="efficientnet_b0",
        best_epoch=5,
        best_val_bal_acc=0.6123,
        best_val_macro_f1=0.5912,
        best_val_mel_recall=0.5400,
        best_val_malignant_auc=0.9012,
        best_val_accuracy=0.7200,
        train_time_min=1.2,
        checkpoint_path=cfg.checkpoint_path,
        history=(),
    )
    _record_completed_run_provenance(cfg, summary, partition_fingerprint=fp)
    completed = {cfg.run_id: pd.read_csv(cfg.runs_csv_path).iloc[0].to_dict()}

    ok, payload, reason = check_reusable_checkpoint(cfg, completed_runs=completed, expected_partition_fingerprint=fp)
    assert ok is True and payload is not None and reason == "matched"

    # Reject old image-only checkpoint.
    _write_ckpt(overrides={"is_multimodal": False})
    ok_img, _, reason_img = check_reusable_checkpoint(cfg, completed_runs=completed, expected_partition_fingerprint=fp)
    assert ok_img is False and reason_img == "checkpoint_not_multimodal"

    # Reject fusion_mode mismatch.
    _write_ckpt(overrides={"fusion_mode": "concat"})
    ok_fm, _, reason_fm = check_reusable_checkpoint(cfg, completed_runs=completed, expected_partition_fingerprint=fp)
    assert ok_fm is False and "fusion_mode_mismatch" in reason_fm

    # Reject include_age_missing mismatch.
    _write_ckpt(cfg_overrides={"include_age_missing": False})
    ok_am, _, reason_am = check_reusable_checkpoint(cfg, completed_runs=completed, expected_partition_fingerprint=fp)
    assert ok_am is False and reason_am == "config_mismatch:include_age_missing"

    # Reject modality_dropout_p mismatch.
    _write_ckpt(cfg_overrides={"modality_dropout_p": 0.0})
    ok_md, _, reason_md = check_reusable_checkpoint(cfg, completed_runs=completed, expected_partition_fingerprint=fp)
    assert ok_md is False and reason_md == "config_mismatch:modality_dropout_p"


def test_end_to_end_synthetic_13_row_comparison(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    labels_df, labels_csv, raw_dir = _make_synthetic_labels(tmp_path)
    val_df = labels_df.loc[labels_df["split"] == "val"].reset_index(drop=True)
    val_logits_path, cal_temp_path, ref_cfg_path = _write_synthetic_locked_ensemble_artifacts(tmp_path, val_df)

    def _fake_train(
        train_df: pd.DataFrame,
        v_df: pd.DataFrame,
        cfg: TrainConfig,
        *,
        raw_dir: Path,
        device: torch.device | None = None,
        log_to_csv: bool = True,
    ) -> TrainSummary:
        assert cfg.use_metadata is True
        assert cfg.checkpoint_path is not None
        prep = MetadataPreprocessor(
            include_interactions=cfg.include_metadata_interactions,
            include_age_missing=cfg.include_age_missing,
        ).fit(train_df)
        expected_dim = 29 if cfg.include_metadata_interactions else 13
        assert prep.n_features_out_ == expected_dim
        cfg.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"run_id": cfg.run_id, "metadata_dim": expected_dim, "is_multimodal": True}, cfg.checkpoint_path)
        return TrainSummary(
            run_id=cfg.run_id,
            backbone_name=cfg.backbone_name,
            best_epoch=4,
            best_val_bal_acc=0.60,
            best_val_macro_f1=0.58,
            best_val_mel_recall=0.55,
            best_val_malignant_auc=0.88,
            best_val_accuracy=0.70,
            train_time_min=0.1,
            checkpoint_path=cfg.checkpoint_path,
            history=(),
        )

    def _fake_eval(
        cfg: TrainConfig,
        train_df: pd.DataFrame,
        v_df: pd.DataFrame,
        y_v: np.ndarray,
        *,
        raw_dir: Path,
        device: torch.device,
        num_workers: int,
        use_amp: bool,
        seed: int,
    ) -> tuple[np.ndarray, int]:
        acc_target = 0.72 if cfg.imbalance_strategy == "weighted_sampler" else 0.50
        if np.isclose(cfg.lr_backbone, 5e-5):
            acc_target += 0.12
        meta_dim = 29 if cfg.include_metadata_interactions else 13
        return _synthetic_probs(y_v, acc_target), meta_dim

    monkeypatch.setattr(eda_impact_experiment, "train_two_stage_visual_model", _fake_train)
    monkeypatch.setattr(eda_impact_experiment, "_evaluate_cnn_checkpoint_val", _fake_eval)

    result_df = run_full_eda_vs_no_eda_comparison(
        labels_csv=labels_csv,
        raw_dir=raw_dir,
        checkpoint_dir=tmp_path / "models",
        val_logits_path=val_logits_path,
        calibration_temp_path=cal_temp_path,
        referral_config_path=ref_cfg_path,
        output_csv=tmp_path / "tables" / "eda_vs_no_eda_comparison.csv",
        gpu_runs_csv=tmp_path / "tables" / "eda_ctrl_gpu_runs.csv",
        figure_path=tmp_path / "figures" / "ba.png",
        macro_f1_figure_path=tmp_path / "figures" / "f1.png",
        device=torch.device("cpu"),
        num_workers=0,
        pretrained=False,
        use_amp=False,
        resume=False,
        expected_splits=None,
    )
    assert len(result_df) == 13
    assert tuple(result_df["experiment_id"].tolist()) == EXPECTED_EDA_COMPARISON_IDS
    validate_eda_comparison_table(result_df)
    assert Path(result_df.attrs["output_csv"]).is_file()
    assert Path(result_df.attrs["figure_path"]).is_file()
    assert Path(result_df.attrs["macro_f1_figure_path"]).is_file()
    # Custom splits must isolate artifacts under custom_splits/split_<fp>.
    fp = compute_train_val_fingerprint(labels_df)
    assert f"split_{fp[:12]}" in result_df.attrs["output_csv"]


def test_cli_rejects_backbone_subsets_and_duplicates_early(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbid_cuda() -> bool:
        raise AssertionError("CUDA check should not run on invalid --backbones.")

    monkeypatch.setattr(run_eda_vs_no_eda_gpu.torch.cuda, "is_available", _forbid_cuda)
    with pytest.raises(ValueError, match="requires all 3 controlled CNN backbones"):
        run_eda_vs_no_eda_gpu.main(["--backbones", "efficientnet_b0"])
    with pytest.raises(ValueError, match="Duplicate CNN backbones"):
        normalize_controlled_cnn_backbones(["efficientnet_b0", "efficientnet_b0"], require_full_set=False)


def test_real_pytorch_multimodal_concat_13dim_and_gated_29dim_smoke(tmp_path: Path) -> None:
    """Run real PyTorch forward/backward, checkpoint save/load, and predict_checkpoint_logits for 13-dim and 29-dim."""
    labels_df, _, raw_dir = _make_synthetic_labels(tmp_path, n_train=16, n_val=8, n_test=8, create_images=True)
    train_df = labels_df.loc[labels_df["split"] == "train"].reset_index(drop=True)
    val_df = labels_df.loc[labels_df["split"] == "val"].reset_index(drop=True)

    modes = (
        ("concat", False, False, 0.0, 13, 0, 1, "unweighted_ce"),
        ("gated", True, True, 0.3, 29, 1, 1, "weighted_sampler"),
    )
    for fusion_mode, inc_inter, inc_age_miss, mod_drop, expected_dim, s1_ep, s2_ep, strategy in modes:
        ckpt_path = tmp_path / f"smoke_{fusion_mode}.pt"
        runs_csv = tmp_path / "smoke_runs.csv"
        cfg = TrainConfig(
            run_id=f"smoke_{fusion_mode}",
            backbone_name="efficientnet_b0",
            imbalance_strategy=strategy,  # type: ignore[arg-type]
            aug_level="none",
            stage1_epochs=s1_ep,
            stage2_epochs=s2_ep,
            patience=2,
            batch_size=8,
            grad_accum_steps=1,
            use_metadata=True,
            fusion_mode=fusion_mode,  # type: ignore[arg-type]
            modality_dropout_p=mod_drop,
            include_metadata_interactions=inc_inter,
            include_age_missing=inc_age_miss,
            use_amp=False,
            pretrained=False,
            num_workers=0,
            seed=42,
            checkpoint_path=ckpt_path,
            runs_csv_path=runs_csv,
        )
        summary = train_two_stage_visual_model(
            train_df,
            val_df,
            cfg,
            raw_dir=raw_dir,
            device=torch.device("cpu"),
            log_to_csv=True,
        )
        assert summary.checkpoint_path == ckpt_path and ckpt_path.is_file()

        model, payload = load_model_from_checkpoint(ckpt_path, device="cpu")
        assert payload["is_multimodal"] is True
        assert payload["fusion_mode"] == fusion_mode
        assert payload["metadata_dim"] == expected_dim
        assert _expected_checkpoint_protocol_config(cfg)["include_age_missing"] is inc_age_miss
        assert len(_file_sha256(ckpt_path)) == 64

        meta_prep = MetadataPreprocessor(
            include_interactions=inc_inter,
            include_age_missing=inc_age_miss,
        ).fit(train_df)
        assert meta_prep.n_features_out_ == expected_dim
        x_val_meta = meta_prep.transform(val_df)
        logits, img_ids, y_eval, _ = predict_checkpoint_logits(
            ckpt_path,
            val_df,
            split="val",
            raw_dir=raw_dir,
            metadata_features=x_val_meta,
            batch_size=8,
            num_workers=0,
            use_tta=False,
            use_amp=False,
            device=torch.device("cpu"),
            allow_test_split=False,
            seed=42,
        )
        assert logits.shape == (len(val_df), NUM_CLASSES)
        assert np.isfinite(logits).all()
        assert len(img_ids) == len(val_df)
        assert len(y_eval) == len(val_df)
        assert model is not None

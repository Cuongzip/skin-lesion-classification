"""Offline unit tests for controlled 2x2 No-EDA vs EDA and Tuning evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.config import CLASS_NAMES, DEFAULT_SEED, LEAKY_CONTROL_PREFIX
from src.evaluation.eda_impact import (
    CNN_2X2_BAR_SPECS,
    CNN_2X2_CHART_GROUPS,
    CONTROLLED_CNN_ORDER,
    EDA_COMPARISON_COLUMNS,
    EXPECTED_EDA_COMPARISON_IDS,
    LEGACY_13_EDA_COMPARISON_IDS,
    LEGACY_23_EDA_COMPARISON_IDS,
    TRACK_DL_CONVNEXT,
    TRACK_DL_EFFB0,
    TRACK_DL_RESNET50,
    TRACK_ENSEMBLE_REF,
    TRACK_FROZEN,
    TRACK_FROZEN_MULTIMODAL,
    TRACK_REFERENCE,
    TRACK_TABULAR,
    MinimalLinearMetadataEncoder,
    RawTabularEncoder,
    attach_track_deltas,
    build_cnn_controlled_configs,
    build_controlled_dl_train_configs,
    compute_comparison_row,
    plot_eda_vs_no_eda_comparison,
    plot_eda_vs_no_eda_macro_f1,
    run_dummy_reference_experiment,
    run_frozen_2x2_experiments,
    run_tabular_2x2_experiments,
    save_comparison_csv_atomically,
    select_best_tuning_trial,
    validate_cnn_group_invariants,
    validate_controlled_dl_invariants,
    validate_eda_comparison_table,
)


def _make_synthetic_labels_and_embeddings(
    tmp_path: Path,
    *,
    n_train_per_class: int = 8,
    n_val_per_class: int = 3,
    n_test_per_class: int = 2,
    emb_dim: int = 16,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, Path]:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    sites = ["torso", "head/neck", "upper extremity", "lower extremity", "palms/soles", ""]
    sexes = ["male", "female", ""]

    for split_name, n_per_cls in (("train", n_train_per_class), ("val", n_val_per_class), ("test", n_test_per_class)):
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            for idx in range(n_per_cls):
                img_id = f"ISIC_{split_name}_{cls_name}_{idx:03d}"
                # Leave some lesion_id values missing to exercise singleton cluster mapping.
                lesion_id = "" if (idx % 4 == 0) else f"LES_{split_name}_{cls_name}_{idx // 2:03d}"
                age_val: object = "" if (idx % 5 == 0) else float(25 + (cls_idx * 7 + idx * 3) % 60)
                rows.append(
                    {
                        "image": img_id,
                        "label": cls_name,
                        "split": split_name,
                        "image_path": f"images/{split_name}/{cls_name}/{img_id}.jpg",
                        "mask_path": f"masks/{split_name}/{cls_name}/{img_id}_mask.png",
                        "lesion_id": lesion_id,
                        "age_approx": age_val,
                        "sex": sexes[(cls_idx + idx) % len(sexes)],
                        "anatom_site_general": sites[(cls_idx + idx) % len(sites)],
                    }
                )

    df = pd.DataFrame(rows)
    emb_dir = tmp_path / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)
    class_centers = rng.normal(0.0, 2.0, size=(len(CLASS_NAMES), emb_dim)).astype(np.float32)

    for split_name in ("train", "val"):
        sub = df.loc[df["split"] == split_name].reset_index(drop=True)
        labels = np.array([CLASS_NAMES.index(lbl) for lbl in sub["label"].tolist()], dtype=np.int64)
        noise = rng.normal(0.0, 0.7, size=(len(sub), emb_dim)).astype(np.float32)
        embs = class_centers[labels] + noise
        np.savez_compressed(
            emb_dir / f"mobilenetv3_large_100_{split_name}.npz",
            embeddings=embs,
            image_ids=sub["image"].to_numpy(dtype=str),
            labels=labels,
        )

    return df, emb_dir


def _build_synthetic_full_comparison_df() -> pd.DataFrame:
    track_by_id = {
        "dummy_most_frequent": (TRACK_REFERENCE, "dummy_reference", "reference"),
        "tabular_raw_default": (TRACK_TABULAR, "lightgbm_metadata", "no_eda"),
        "tabular_raw_tuned": (TRACK_TABULAR, "lightgbm_metadata", "auxiliary_raw_tuned"),
        "tabular_eda_default": (TRACK_TABULAR, "lightgbm_metadata", "eda"),
        "tabular_eda_tuned": (TRACK_TABULAR, "lightgbm_metadata", "eda_tuned"),
        "frozen_raw_default": (TRACK_FROZEN, "mobilenetv3_frozen_lr", "no_eda"),
        "frozen_raw_tuned": (TRACK_FROZEN, "mobilenetv3_frozen_lr", "auxiliary_raw_tuned"),
        "frozen_eda_default": (TRACK_FROZEN, "mobilenetv3_frozen_lr", "eda"),
        "frozen_eda_tuned": (TRACK_FROZEN, "mobilenetv3_frozen_lr", "eda_tuned"),
        "frozen_raw_multimodal_default": (TRACK_FROZEN_MULTIMODAL, "mobilenetv3_metadata_fe4_lr", "no_eda"),
        "frozen_eda_multimodal_default": (TRACK_FROZEN_MULTIMODAL, "mobilenetv3_metadata_fe4_lr", "eda"),
        "frozen_eda_multimodal_tuned": (TRACK_FROZEN_MULTIMODAL, "mobilenetv3_metadata_fe4_lr", "eda_tuned"),
        "dl_raw_effb0_no_eda": (TRACK_DL_EFFB0, "efficientnet_b0", "no_eda"),
        "dl_raw_effb0_tuned": (TRACK_DL_EFFB0, "efficientnet_b0", "no_eda_tuned"),
        "dl_eda_effb0_aug_2stage_unweighted": (TRACK_DL_EFFB0, "efficientnet_b0", "auxiliary_effb0_step1"),
        "dl_eda_effb0_aug_2stage_balanced": (TRACK_DL_EFFB0, "efficientnet_b0", "eda"),
        "dl_eda_effb0_tuned": (TRACK_DL_EFFB0, "efficientnet_b0", "eda_tuned"),
        "dl_raw_resnet50_no_eda": (TRACK_DL_RESNET50, "resnet50", "no_eda"),
        "dl_raw_resnet50_tuned": (TRACK_DL_RESNET50, "resnet50", "no_eda_tuned"),
        "dl_eda_resnet50_balanced": (TRACK_DL_RESNET50, "resnet50", "eda"),
        "dl_eda_resnet50_tuned": (TRACK_DL_RESNET50, "resnet50", "eda_tuned"),
        "dl_raw_convnext_no_eda": (TRACK_DL_CONVNEXT, "convnext_tiny", "no_eda"),
        "dl_raw_convnext_tuned": (TRACK_DL_CONVNEXT, "convnext_tiny", "no_eda_tuned"),
        "dl_eda_convnext_balanced": (TRACK_DL_CONVNEXT, "convnext_tiny", "eda"),
        "dl_eda_convnext_tuned": (TRACK_DL_CONVNEXT, "convnext_tiny", "eda_tuned"),
        "dl_eda_full_pipeline_tuned_ensemble": (TRACK_ENSEMBLE_REF, "ensemble_reference", "auxiliary_ensemble"),
    }

    default_id_map = {
        "dl_raw_effb0_tuned": ("dl_raw_effb0_no_eda", "effb0", "raw"),
        "dl_eda_effb0_tuned": ("dl_eda_effb0_aug_2stage_balanced", "effb0", "eda"),
        "dl_raw_resnet50_tuned": ("dl_raw_resnet50_no_eda", "resnet50", "raw"),
        "dl_eda_resnet50_tuned": ("dl_eda_resnet50_balanced", "resnet50", "eda"),
        "dl_raw_convnext_tuned": ("dl_raw_convnext_no_eda", "convnext", "raw"),
        "dl_eda_convnext_tuned": ("dl_eda_convnext_balanced", "convnext", "eda"),
    }

    rows: list[dict[str, object]] = []
    for idx, eid in enumerate(EXPECTED_EDA_COMPARISON_IDS):
        track, group, role = track_by_id[eid]
        base = 0.125 if eid == "dummy_most_frequent" else min(0.70, 0.20 + idx * 0.018)
        f1_val = round(max(0.08, base - 0.025), 4)
        bal_val = round(base, 4)
        params: dict[str, object] = {}

        if eid.startswith("frozen_"):
            params = {
                "backbone_name": "mobilenetv3_large_100",
                "include_metadata": "multimodal" in eid,
            }
        elif eid == "dl_eda_full_pipeline_tuned_ensemble":
            params = {"checkpoints": ["a.pt", "b.pt"], "tta_views": 4, "use_metadata": True}
        elif eid.startswith("dl_"):
            bb = "efficientnet_b0" if "effb0" in eid else ("resnet50" if "resnet50" in eid else "convnext_tiny")
            bs, accum = (32, 1) if bb == "efficientnet_b0" else (16, 2)
            is_raw_branch = "raw" in eid
            s1, s2 = (0, 8) if is_raw_branch else (2, 6)
            aug = "none" if is_raw_branch else "medium"
            imb = "unweighted_ce" if (is_raw_branch or "unweighted" in eid) else "weighted_sampler"
            params = {
                "aug_level": aug,
                "backbone_name": bb,
                "batch_size": bs,
                "grad_accum_steps": accum,
                "effective_batch_size": 32,
                "imbalance_strategy": imb,
                "stage1_epochs": s1,
                "stage2_epochs": s2,
                "total_epochs": 8,
                "pretrained": True,
                "use_metadata": False,
                "tta_views": 1,
                "lr_backbone": 1e-4,
            }
            if eid in default_id_map:
                def_id, short_bb, branch_tag = default_id_map[eid]
                ckpt_prefix = f"eda_ctrl_{short_bb}_raw_tune" if branch_tag == "raw" else f"eda_ctrl_{short_bb}_tune"
                win_run_id = f"dl_{branch_tag}_{short_bb}_tune_lr5e5"
                params["selection_criterion"] = "val_balanced_accuracy"
                params["selected_run_id"] = win_run_id
                params["selected_lr_backbone"] = 5e-5
                params["default_won"] = False
                params["trial_log"] = [
                    {
                        "run_id": def_id,
                        "lr_backbone": 1e-4,
                        "val_balanced_accuracy": round(bal_val - 0.01, 4),
                        "val_macro_f1": round(f1_val - 0.01, 4),
                        "checkpoint": f"eda_ctrl_{short_bb}_{branch_tag}.pt",
                    },
                    {
                        "run_id": win_run_id,
                        "lr_backbone": 5e-5,
                        "val_balanced_accuracy": bal_val,
                        "val_macro_f1": f1_val,
                        "checkpoint": f"{ckpt_prefix}_lr5e5.pt",
                    },
                    {
                        "run_id": f"dl_{branch_tag}_{short_bb}_tune_lr3e4",
                        "lr_backbone": 3e-4,
                        "val_balanced_accuracy": round(bal_val - 0.02, 4),
                        "val_macro_f1": round(f1_val - 0.02, 4),
                        "checkpoint": f"{ckpt_prefix}_lr3e4.pt",
                    },
                ]

        rows.append(
            {
                "experiment_id": eid,
                "track": track,
                "label_vi": f"Mốc {idx}",
                "has_eda_preprocessing": ("_eda_" in eid) and ("no_eda" not in eid),
                "has_imbalance_handling": ("_eda_" in eid) and ("no_eda" not in eid) and ("unweighted" not in eid),
                "has_tuning": "tuned" in eid,
                "model_family": group,
                "hardware": "CPU" if not eid.startswith("dl_") else "GPU",
                "seed": DEFAULT_SEED,
                "best_epoch": pd.NA if not eid.startswith("dl_") else 6,
                "train_time_sec": 1.0,
                "params_json": json.dumps(params, sort_keys=True),
                "val_accuracy": round(min(0.9, base + 0.12), 4),
                "val_balanced_accuracy": bal_val,
                "val_macro_f1": f1_val,
                "val_malignant_roc_auc": round(min(0.95, base + 0.20), 4),
                "val_ece": 0.04,
                "val_mel_recall": bal_val,
                "val_nv_recall": 0.75,
                "val_bcc_recall": 0.55,
                "val_ak_recall": 0.30,
                "val_bkl_recall": 0.40,
                "val_df_recall": round(max(0.05, base - 0.08), 4),
                "val_vasc_recall": 0.45,
                "val_scc_recall": 0.35,
                "val_malignant_sens_at_05": 0.70,
                "val_specificity_at_05": 0.80,
                "val_referral_rate_at_05_pct": 35.0,
                "val_malignant_sens_at_tau": 0.90 if eid == "dl_eda_full_pipeline_tuned_ensemble" else np.nan,
                "val_specificity_at_tau": 0.79 if eid == "dl_eda_full_pipeline_tuned_ensemble" else np.nan,
                "val_referral_rate_at_tau_pct": 44.5 if eid == "dl_eda_full_pipeline_tuned_ensemble" else np.nan,
                "delta_bal_acc_vs_track_raw": 0.0,
                "delta_macro_f1_vs_track_raw": 0.0,
                "delta_accuracy_vs_track_raw": 0.0,
                "notes": "Synthetic schema test row.",
                "model_group": group,
                "stage_role": role,
                "source_origin": "synthetic",
            }
        )
    return attach_track_deltas(rows)


def test_anti_leakage_blocks_test_split_and_non_train_raw_fit(tmp_path: Path) -> None:
    df, emb_dir = _make_synthetic_labels_and_embeddings(tmp_path)

    with pytest.raises(ValueError, match="locked"):
        run_dummy_reference_experiment(df, eval_split="test")

    with pytest.raises(ValueError, match="locked"):
        run_tabular_2x2_experiments(df, tau_star=0.32, eval_split="test", cv_splits=2)

    with pytest.raises(ValueError, match="locked"):
        run_frozen_2x2_experiments(df, tau_star=0.32, embeddings_dir=emb_dir, eval_split="test", cv_splits=2)

    val_only = df.loc[df["split"] == "val"].copy()
    with pytest.raises(ValueError, match="train"):
        RawTabularEncoder.fit_on_train(val_only)
    with pytest.raises(ValueError, match="train"):
        MinimalLinearMetadataEncoder.fit_on_train(val_only)


def test_tabular_and_frozen_suites_deterministic_with_seed_42(tmp_path: Path) -> None:
    df, emb_dir = _make_synthetic_labels_and_embeddings(tmp_path)
    small_grid = (
        {"learning_rate": 0.05, "max_depth": 3, "num_leaves": 7, "min_child_samples": 5, "n_estimators": 20},
        {"learning_rate": 0.10, "max_depth": 4, "num_leaves": 15, "min_child_samples": 5, "n_estimators": 20},
    )

    dummy_row = run_dummy_reference_experiment(df, seed=DEFAULT_SEED)
    assert dummy_row["experiment_id"] == "dummy_most_frequent"
    assert dummy_row["has_tuning"] is False
    assert np.isclose(float(dummy_row["val_balanced_accuracy"]), 0.125)

    tab_a = run_tabular_2x2_experiments(df, param_grid=small_grid, cv_splits=2, seed=DEFAULT_SEED)
    tab_b = run_tabular_2x2_experiments(df, param_grid=small_grid, cv_splits=2, seed=DEFAULT_SEED)
    assert [r["experiment_id"] for r in tab_a] == [
        "tabular_raw_default",
        "tabular_raw_tuned",
        "tabular_eda_default",
        "tabular_eda_tuned",
    ]
    for r_a, r_b in zip(tab_a, tab_b, strict=True):
        assert r_a["val_balanced_accuracy"] == r_b["val_balanced_accuracy"]
        assert r_a["val_accuracy"] == r_b["val_accuracy"]
        assert r_a["val_macro_f1"] == r_b["val_macro_f1"]
        assert np.isnan(r_a["val_malignant_sens_at_tau"])

    frz_a = run_frozen_2x2_experiments(df, embeddings_dir=emb_dir, c_grid=(0.1, 1.0), max_iter=100, cv_splits=2)
    frz_b = run_frozen_2x2_experiments(df, embeddings_dir=emb_dir, c_grid=(0.1, 1.0), max_iter=100, cv_splits=2)
    assert [r["experiment_id"] for r in frz_a] == [
        "frozen_raw_default",
        "frozen_raw_tuned",
        "frozen_eda_default",
        "frozen_eda_tuned",
        "frozen_raw_multimodal_default",
        "frozen_eda_multimodal_default",
        "frozen_eda_multimodal_tuned",
    ]
    for r_a, r_b in zip(frz_a, frz_b, strict=True):
        assert r_a["val_balanced_accuracy"] == r_b["val_balanced_accuracy"]
        assert r_a["val_ece"] == r_b["val_ece"]
        assert np.isnan(r_a["val_malignant_sens_at_tau"])

    y_val = np.array([i % len(CLASS_NAMES) for i in range(16)], dtype=np.int64)
    probs = np.full((len(y_val), len(CLASS_NAMES)), 1.0 / len(CLASS_NAMES), dtype=np.float64)
    cal_row = compute_comparison_row(
        experiment_id="dl_eda_full_pipeline_tuned_ensemble",
        track=TRACK_ENSEMBLE_REF,
        label_vi="Ensemble",
        has_eda_preprocessing=True,
        has_imbalance_handling=True,
        has_tuning=True,
        model_family="Ensemble",
        hardware="GPU",
        seed=DEFAULT_SEED,
        best_epoch=None,
        train_time_sec=None,
        params={},
        y_val=y_val,
        val_probs=probs,
        tau_star=0.323234,
        notes="Calibrated row test.",
    )
    assert np.isfinite(cal_row["val_malignant_sens_at_tau"])


def test_controlled_cnn_configs_enforce_2x2_invariants_and_isolated_raw_eda_trials(tmp_path: Path) -> None:
    legacy_configs = build_controlled_dl_train_configs(
        checkpoint_dir=tmp_path / "models",
        runs_csv_path=tmp_path / "eda_ctrl_gpu_runs.csv",
        num_workers=0,
        seed=DEFAULT_SEED,
        pretrained=False,
        use_amp=False,
    )
    validate_controlled_dl_invariants(legacy_configs)

    for bb in CONTROLLED_CNN_ORDER:
        bundle = build_cnn_controlled_configs(
            bb,
            checkpoint_dir=tmp_path / "models",
            runs_csv_path=tmp_path / "eda_ctrl_gpu_runs.csv",
            num_workers=0,
            seed=DEFAULT_SEED,
            pretrained=False,
            use_amp=False,
        )
        validate_cnn_group_invariants(bundle)
        raw_trials = bundle["raw_tune_trials"]
        eda_trials = bundle["tune_trials"]
        assert len(raw_trials) == 3
        assert len(eda_trials) == 3
        assert {cfg.run_id for cfg in raw_trials}.isdisjoint({cfg.run_id for cfg in eda_trials})
        assert {cfg.checkpoint_path.name for cfg in raw_trials}.isdisjoint(
            {cfg.checkpoint_path.name for cfg in eda_trials}
        )
        for cfg in raw_trials:
            assert cfg.backbone_name == bb
            assert (cfg.stage1_epochs, cfg.stage2_epochs, cfg.aug_level, cfg.imbalance_strategy) == (
                0,
                8,
                "none",
                "unweighted_ce",
            )
            assert cfg.batch_size * cfg.grad_accum_steps == 32
            assert cfg.use_metadata is False
            assert LEAKY_CONTROL_PREFIX not in cfg.checkpoint_path.name
        for cfg in eda_trials:
            assert cfg.backbone_name == bb
            assert (cfg.stage1_epochs, cfg.stage2_epochs, cfg.aug_level, cfg.imbalance_strategy) == (
                2,
                6,
                "medium",
                "weighted_sampler",
            )
            assert cfg.batch_size * cfg.grad_accum_steps == 32
            assert cfg.use_metadata is False

    # Reject mixed Raw/EDA trial overlap.
    eff_bundle = build_cnn_controlled_configs(
        "efficientnet_b0",
        checkpoint_dir=tmp_path / "models",
        runs_csv_path=tmp_path / "eda_ctrl_gpu_runs.csv",
        num_workers=0,
        seed=DEFAULT_SEED,
        pretrained=False,
        use_amp=False,
    )
    bad_bundle = dict(eff_bundle)
    bad_bundle["raw_tune_trials"] = (eff_bundle["raw"], eff_bundle["tune_trials"][1], eff_bundle["raw_tune_trials"][2])
    with pytest.raises(ValueError, match="raw branch config"):
        validate_cnn_group_invariants(bad_bundle)


def test_select_best_tuning_trial_keeps_default_when_best_or_tied() -> None:
    default_id = "dl_raw_effb0_no_eda"
    # Default strictly highest.
    trials_default_best = [
        {"trial_entry": {"run_id": default_id, "lr_backbone": 1e-4, "val_balanced_accuracy": 0.5100}},
        {"trial_entry": {"run_id": "dl_raw_effb0_tune_lr5e5", "lr_backbone": 5e-5, "val_balanced_accuracy": 0.4900}},
        {"trial_entry": {"run_id": "dl_raw_effb0_tune_lr3e4", "lr_backbone": 3e-4, "val_balanced_accuracy": 0.5000}},
    ]
    winner, default_won = select_best_tuning_trial(trials_default_best, default_run_id=default_id)
    assert winner["trial_entry"]["run_id"] == default_id
    assert default_won is True

    # Exact tie keeps default because default appears first in lr_grid.
    trials_tie = [
        {"trial_entry": {"run_id": default_id, "lr_backbone": 1e-4, "val_balanced_accuracy": 0.5200}},
        {"trial_entry": {"run_id": "dl_raw_effb0_tune_lr5e5", "lr_backbone": 5e-5, "val_balanced_accuracy": 0.5200}},
        {"trial_entry": {"run_id": "dl_raw_effb0_tune_lr3e4", "lr_backbone": 3e-4, "val_balanced_accuracy": 0.4800}},
    ]
    winner_tie, default_won_tie = select_best_tuning_trial(trials_tie, default_run_id=default_id)
    assert winner_tie["trial_entry"]["run_id"] == default_id
    assert default_won_tie is True

    # Alternative strictly higher wins cleanly.
    trials_alt_wins = [
        {"trial_entry": {"run_id": default_id, "lr_backbone": 1e-4, "val_balanced_accuracy": 0.5100}},
        {"trial_entry": {"run_id": "dl_raw_effb0_tune_lr5e5", "lr_backbone": 5e-5, "val_balanced_accuracy": 0.4900}},
        {"trial_entry": {"run_id": "dl_raw_effb0_tune_lr3e4", "lr_backbone": 3e-4, "val_balanced_accuracy": 0.5350}},
    ]
    winner_alt, default_won_alt = select_best_tuning_trial(trials_alt_wins, default_run_id=default_id)
    assert winner_alt["trial_entry"]["run_id"] == "dl_raw_effb0_tune_lr3e4"
    assert default_won_alt is False


def test_validation_preserves_23_legacy_rows_and_rejects_missing_duplicate_or_mixed_rows() -> None:
    df = _build_synthetic_full_comparison_df()
    assert set(LEGACY_13_EDA_COMPARISON_IDS).issubset(set(df["experiment_id"]))
    assert set(LEGACY_23_EDA_COMPARISON_IDS).issubset(set(df["experiment_id"]))
    assert len(df) == 26
    validate_eda_comparison_table(df)

    # Reject missing legacy row.
    missing_df = df.loc[df["experiment_id"] != "tabular_raw_tuned"].copy()
    with pytest.raises(ValueError, match="Missing preserved legacy 13"):
        validate_eda_comparison_table(missing_df)

    # Reject missing raw-tuned CNN row.
    missing_raw_tuned = df.loc[df["experiment_id"] != "dl_raw_resnet50_tuned"].copy()
    with pytest.raises(ValueError, match="Missing required 26-row"):
        validate_eda_comparison_table(missing_raw_tuned)

    # Reject duplicate experiment_id.
    dup_df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate experiment_id"):
        validate_eda_comparison_table(dup_df)

    # Reject wrong CNN backbone inside a CNN 2x2 group.
    wrong_bb_df = df.copy()
    mask_rn = wrong_bb_df["experiment_id"] == "dl_raw_resnet50_tuned"
    bad_params = json.loads(str(wrong_bb_df.loc[mask_rn, "params_json"].iloc[0]))
    bad_params["backbone_name"] = "convnext_tiny"
    wrong_bb_df.loc[mask_rn, "params_json"] = json.dumps(bad_params)
    with pytest.raises(ValueError, match="wrong CNN backbone"):
        validate_eda_comparison_table(wrong_bb_df)

    # Reject mismatched epoch budget within the same CNN group.
    wrong_ep_df = df.copy()
    mask_cx = wrong_ep_df["experiment_id"] == "dl_eda_convnext_tuned"
    bad_ep_params = json.loads(str(wrong_ep_df.loc[mask_cx, "params_json"].iloc[0]))
    bad_ep_params["stage2_epochs"] = 14
    wrong_ep_df.loc[mask_cx, "params_json"] = json.dumps(bad_ep_params)
    with pytest.raises(ValueError, match="mismatched epoch budgets"):
        validate_eda_comparison_table(wrong_ep_df)

    # Reject mixing an EDA trial into the Raw tuning trial_log.
    mixed_df = df.copy()
    mask_raw_eff = mixed_df["experiment_id"] == "dl_raw_effb0_tuned"
    mixed_params = json.loads(str(mixed_df.loc[mask_raw_eff, "params_json"].iloc[0]))
    mixed_params["trial_log"][2]["run_id"] = "dl_eda_effb0_tune_lr3e4"
    mixed_df.loc[mask_raw_eff, "params_json"] = json.dumps(mixed_params)
    with pytest.raises(ValueError, match="share run_ids"):
        validate_eda_comparison_table(mixed_df)

    # Reject cherry-picked Macro-F1 disagreeing with the winning BalAcc checkpoint.
    cherry_f1_df = df.copy()
    cherry_f1_df.loc[cherry_f1_df["experiment_id"] == "dl_raw_convnext_tuned", "val_macro_f1"] = 0.9123
    with pytest.raises(ValueError, match="val_macro_f1 must come from the same checkpoint"):
        validate_eda_comparison_table(cherry_f1_df)

    # Reject ensemble/metadata smuggling into a single-CNN tuning column.
    smuggled_df = df.copy()
    mask_eff = smuggled_df["experiment_id"] == "dl_eda_effb0_tuned"
    bad_eff_params = json.loads(str(smuggled_df.loc[mask_eff, "params_json"].iloc[0]))
    bad_eff_params["use_metadata"] = True
    smuggled_df.loc[mask_eff, "params_json"] = json.dumps(bad_eff_params)
    with pytest.raises(ValueError, match="must not use metadata"):
        validate_eda_comparison_table(smuggled_df)

    # Reject fake tuning on Dummy reference.
    bad_dummy_df = df.copy()
    bad_dummy_df.loc[bad_dummy_df["experiment_id"] == "dummy_most_frequent", "has_tuning"] = True
    with pytest.raises(ValueError, match="dummy_most_frequent"):
        validate_eda_comparison_table(bad_dummy_df)


def test_comparison_csv_schema_and_both_300_dpi_3x4_figures(tmp_path: Path) -> None:
    df = _build_synthetic_full_comparison_df()
    assert tuple(df.columns) == EDA_COMPARISON_COLUMNS
    assert len(df) == 26
    assert float(df.loc[df["experiment_id"] == "tabular_raw_default", "delta_bal_acc_vs_track_raw"].iloc[0]) == 0.0
    assert np.isnan(float(df.loc[df["experiment_id"] == "dummy_most_frequent", "delta_bal_acc_vs_track_raw"].iloc[0]))

    csv_path = save_comparison_csv_atomically(df, tmp_path / "eda_vs_no_eda_comparison.csv")
    reloaded = pd.read_csv(csv_path)
    assert tuple(reloaded.columns) == EDA_COMPARISON_COLUMNS
    assert len(reloaded) == 26

    bal_fig = plot_eda_vs_no_eda_comparison(reloaded, tmp_path / "eda_vs_no_eda_comparison.png", dpi=300)
    f1_fig = plot_eda_vs_no_eda_macro_f1(reloaded, tmp_path / "eda_vs_no_eda_comparison_macro_f1.png", dpi=300)
    for fig_path in (bal_fig, f1_fig):
        assert fig_path.is_file()
        with Image.open(fig_path) as img:
            dpi_info = img.info.get("dpi")
            assert dpi_info is not None
            assert dpi_info[0] >= 299.0 and dpi_info[1] >= 299.0


def test_cnn_2x2_chart_mapping_and_clean_labels() -> None:
    assert [g.display_label for g in CNN_2X2_CHART_GROUPS] == [
        "EfficientNet-B0",
        "ResNet-50",
        "ConvNeXt-Tiny",
    ]
    assert [attr for attr, _, _, _ in CNN_2X2_BAR_SPECS] == [
        "raw_default_id",
        "raw_tuned_id",
        "eda_default_id",
        "eda_tuned_id",
    ]
    all_labels = [
        *[g.display_label for g in CNN_2X2_CHART_GROUPS],
        *[lbl for _, lbl, _, _ in CNN_2X2_BAR_SPECS],
    ]
    forbidden_tokens = (
        "RTX",
        "GPU",
        "CPU",
        "W2.1",
        "W2.2",
        "W3.1",
        "W3.2",
        "W3.3",
        "H4",
        "Dummy",
        "LightGBM",
        "MobileNet",
        "Ensemble",
        "Tổ hợp",
        "—",
    )
    for lbl in all_labels:
        for token in forbidden_tokens:
            assert token not in lbl, f"Forbidden token {token!r} found in 3x4 chart label {lbl!r}."


def test_reusable_checkpoint_guard_verifies_protocol_and_completed_log(tmp_path: Path) -> None:
    import hashlib

    import torch

    from src.evaluation.eda_impact import check_reusable_checkpoint

    bundle = build_cnn_controlled_configs(
        "resnet50",
        checkpoint_dir=tmp_path / "models",
        runs_csv_path=tmp_path / "eda_ctrl_gpu_runs.csv",
        num_workers=0,
        seed=DEFAULT_SEED,
        pretrained=True,
        use_amp=True,
    )
    cfg = bundle["raw_tune_trials"][1]
    assert cfg.checkpoint_path is not None
    cfg.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = {
        "val_bal_acc": 0.4512,
        "val_macro_f1": 0.4610,
        "val_mel_recall": 0.4800,
        "val_malignant_auc": 0.8712,
        "val_accuracy": 0.6805,
    }
    payload = {
        "run_id": cfg.run_id,
        "backbone_name": "resnet50",
        "is_multimodal": False,
        "best_epoch": 5,
        "best_val_bal_acc": metrics["val_bal_acc"],
        "best_val_metrics": metrics,
        "config": {
            "stage1_epochs": cfg.stage1_epochs,
            "stage2_epochs": cfg.stage2_epochs,
            "batch_size": cfg.batch_size,
            "grad_accum_steps": cfg.grad_accum_steps,
            "lr_backbone": cfg.lr_backbone,
            "lr_head": cfg.lr_head,
            "weight_decay": cfg.weight_decay,
            "head_dropout": cfg.head_dropout,
            "drop_path_rate": cfg.drop_path_rate,
            "aug_level": cfg.aug_level,
            "imbalance_strategy": cfg.imbalance_strategy,
            "sampler_power": cfg.sampler_power,
            "seed": cfg.seed,
            "pretrained": cfg.pretrained,
            "use_metadata": False,
        },
        "model_state_dict": {"w": torch.tensor([1.0], dtype=torch.float32)},
    }
    torch.save(payload, cfg.checkpoint_path)
    ckpt_sha = hashlib.sha256(cfg.checkpoint_path.read_bytes()).hexdigest()
    partition_fp = "a" * 64
    log_row = {
        "run_id": cfg.run_id,
        "model": "resnet50",
        "params": json.dumps(
            {
                "strategy": cfg.imbalance_strategy,
                "sampler_power": None,
                "drop_path_rate": cfg.drop_path_rate,
                "aug": cfg.aug_level,
                "s1_ep": cfg.stage1_epochs,
                "s2_ep": cfg.stage2_epochs,
                "eff_bs": cfg.batch_size * cfg.grad_accum_steps,
                "lr_bb": cfg.lr_backbone,
                "lr_head": cfg.lr_head,
                "seed": cfg.seed,
            },
            sort_keys=True,
        ),
        "train_time_min": 12.5,
        "best_epoch": 5,
        **metrics,
    }
    prov_row = {
        "run_id": cfg.run_id,
        "backbone_name": "resnet50",
        "checkpoint_name": cfg.checkpoint_path.name,
        "checkpoint_sha256": ckpt_sha,
        "partition_fingerprint": partition_fp,
        "best_epoch": 5,
        **metrics,
        "protocol_config": {
            "backbone_name": "resnet50",
            "stage1_epochs": cfg.stage1_epochs,
            "stage2_epochs": cfg.stage2_epochs,
            "effective_batch_size": cfg.batch_size * cfg.grad_accum_steps,
            "lr_backbone": cfg.lr_backbone,
            "lr_head": cfg.lr_head,
            "weight_decay": cfg.weight_decay,
            "head_dropout": cfg.head_dropout,
            "drop_path_rate": cfg.drop_path_rate,
            "aug_level": cfg.aug_level,
            "imbalance_strategy": cfg.imbalance_strategy,
            "sampler_power": None,
            "seed": cfg.seed,
            "pretrained": cfg.pretrained,
            "use_metadata": False,
        },
    }

    ok, _, reason = check_reusable_checkpoint(cfg, completed_runs={})
    assert not ok
    assert reason == "run_not_in_completed_gpu_log"

    # Missing provenance evidence (legacy log-only entry) must fail closed.
    ok, _, reason = check_reusable_checkpoint(
        cfg,
        completed_runs={cfg.run_id: log_row},
        completed_provenance={},
        expected_partition_fingerprint=partition_fp,
    )
    assert not ok
    assert reason == "missing_checkpoint_provenance"

    # Full matching checkpoint + log + provenance + partition fingerprint succeeds.
    ok, loaded, reason = check_reusable_checkpoint(
        cfg,
        completed_runs={cfg.run_id: log_row},
        completed_provenance={cfg.run_id: prov_row},
        expected_partition_fingerprint=partition_fp,
    )
    assert ok and loaded is not None and reason == "matched"

    # Epoch log 7 vs checkpoint 1 must be rejected.
    torch.save({**payload, "best_epoch": 1}, cfg.checkpoint_path)
    ok, _, reason = check_reusable_checkpoint(
        cfg,
        completed_runs={cfg.run_id: {**log_row, "best_epoch": 7}},
        completed_provenance={cfg.run_id: {**prov_row, "best_epoch": 7}},
        expected_partition_fingerprint=partition_fp,
    )
    assert not ok
    assert "best_epoch_mismatch" in reason

    # Same epoch (5) and identical config/metrics, but different checkpoint weights -> rejected via digest.
    torch.save({**payload, "model_state_dict": {"w": torch.tensor([2.0], dtype=torch.float32)}}, cfg.checkpoint_path)
    ok, _, reason = check_reusable_checkpoint(
        cfg,
        completed_runs={cfg.run_id: log_row},
        completed_provenance={cfg.run_id: prov_row},
        expected_partition_fingerprint=partition_fp,
    )
    assert not ok
    assert reason == "checkpoint_digest_mismatch"

    # Wrong imbalance_strategy (EDA checkpoint passed as Raw trial) must be rejected.
    bad_payload = {**payload, "config": {**payload["config"], "imbalance_strategy": "weighted_sampler"}}
    torch.save(bad_payload, cfg.checkpoint_path)
    ok, _, reason = check_reusable_checkpoint(
        cfg,
        completed_runs={cfg.run_id: log_row},
        completed_provenance={cfg.run_id: prov_row},
        expected_partition_fingerprint=partition_fp,
    )
    assert not ok
    assert "config_mismatch:imbalance_strategy" in reason


def test_cpu_reuse_disabled_for_custom_splits_and_custom_datasets(tmp_path: Path) -> None:
    from src.config import EMBEDDINGS_DIR, EXPECTED_SPLIT_COUNTS, LABELS_CSV_PATH
    from src.evaluation.eda_impact import _load_reusable_cpu_rows, can_reuse_cpu_comparison_csv

    df, emb_dir = _make_synthetic_labels_and_embeddings(tmp_path)
    custom_labels = tmp_path / "custom_labels.csv"
    df.to_csv(custom_labels, index=False)

    poisoned_df = _build_synthetic_full_comparison_df()
    poisoned_df.loc[poisoned_df["experiment_id"] == "tabular_raw_default", "val_balanced_accuracy"] = 0.9999
    poisoned_csv = save_comparison_csv_atomically(poisoned_df, tmp_path / "eda_vs_no_eda_comparison.csv")

    allowed, reason = can_reuse_cpu_comparison_csv(
        existing_csv=poisoned_csv,
        labels_csv=LABELS_CSV_PATH,
        embeddings_dir=EMBEDDINGS_DIR,
        labels_df=df,
        expected_splits=None,
        resume=True,
        recompute_cpu=False,
    )
    assert not allowed
    assert reason == "custom_splits_disables_reuse"

    # Non-canonical split counts must disable CPU CSV reuse even when expected_splits is canonical.
    allowed, reason = can_reuse_cpu_comparison_csv(
        existing_csv=poisoned_csv,
        labels_csv=custom_labels,
        embeddings_dir=emb_dir,
        labels_df=df,
        expected_splits=EXPECTED_SPLIT_COUNTS,
        resume=True,
        recompute_cpu=False,
    )
    assert not allowed
    assert reason == "split_counts_mismatch"

    for recompute_flag, resume_flag, expected_reason in (
        (True, True, "recompute_cpu_requested"),
        (False, False, "resume_disabled"),
    ):
        allowed, reason = can_reuse_cpu_comparison_csv(
            existing_csv=poisoned_csv,
            labels_csv=LABELS_CSV_PATH,
            embeddings_dir=EMBEDDINGS_DIR,
            labels_df=df,
            expected_splits=EXPECTED_SPLIT_COUNTS,
            resume=resume_flag,
            recompute_cpu=recompute_flag,
        )
        assert not allowed
        assert reason == expected_reason

    rejected = _load_reusable_cpu_rows(
        poisoned_csv,
        seed=DEFAULT_SEED,
        expected_dummy_val_accuracy=0.9999,
    )
    assert rejected == {}


def test_notebook_03_models_embedded_figures_and_clean_outputs() -> None:
    import base64
    import hashlib

    from src.config import FIGURES_DIR, PROJECT_ROOT

    nb_path = PROJECT_ROOT / "notebooks" / "03_models.ipynb"
    bal_fig_path = FIGURES_DIR / "eda_vs_no_eda_comparison.png"
    f1_fig_path = FIGURES_DIR / "eda_vs_no_eda_comparison_macro_f1.png"
    assert nb_path.is_file()
    assert bal_fig_path.is_file()
    assert f1_fig_path.is_file()

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [cell for cell in nb["cells"] if cell.get("cell_type") == "code"]
    exec_counts = [cell.get("execution_count") for cell in code_cells]
    assert exec_counts == list(range(1, len(code_cells) + 1))

    by_exec = {int(cell["execution_count"]): cell for cell in code_cells}
    for exec_idx, cell in by_exec.items():
        for output in cell.get("outputs", []):
            out_type = output.get("output_type")
            assert out_type != "error", f"Execution cell {exec_idx} contains an error output."
            assert out_type != "stream", f"Execution cell {exec_idx} emitted unexpected stream output."
            serialized = json.dumps(output, ensure_ascii=False)
            assert "FigureCanvasAgg is non-interactive" not in serialized
            assert "C:\\Users\\" not in serialized
            assert "D:\\learnspace\\" not in serialized

    for img_exec in (4, 5, 7, 9, 11):
        png_outputs = [
            output["data"]["image/png"]
            for output in by_exec[img_exec].get("outputs", [])
            if output.get("output_type") == "display_data" and "image/png" in output.get("data", {})
        ]
        assert len(png_outputs) == 1, (
            f"Execution cell {img_exec} expected exactly 1 embedded PNG, got {len(png_outputs)}"
        )

    # Collect all embedded PNG SHA-256 digests from Section 7 (cells after exec 11) and verify both 300 DPI PNGs match.
    sec7_shas: set[str] = set()
    for exec_idx in sorted(by_exec):
        if exec_idx <= 11:
            continue
        for output in by_exec[exec_idx].get("outputs", []):
            if output.get("output_type") == "display_data" and "image/png" in output.get("data", {}):
                raw_b64 = output["data"]["image/png"]
                b64_str = "".join(raw_b64) if isinstance(raw_b64, list) else str(raw_b64)
                sec7_shas.add(hashlib.sha256(base64.b64decode(b64_str)).hexdigest())

    assert hashlib.sha256(bal_fig_path.read_bytes()).hexdigest() in sec7_shas
    assert hashlib.sha256(f1_fig_path.read_bytes()).hexdigest() in sec7_shas

    # Verify Section 7 markdown follows editorial and evidence guardrails for the new 2x2 section.
    sec7_md = "\n".join(
        "".join(cell.get("source", [])) for cell in nb["cells"][29:] if cell.get("cell_type") == "markdown"
    )
    assert "eda_vs_no_eda_comparison.png" in sec7_md
    assert "eda_vs_no_eda_comparison_macro_f1.png" in sec7_md
    assert "seed = 42" in sec7_md
    for banned in ("—", "W2.1", "W2.2", "W3.1", "W3.2", "W3.3", "train_loss", "LayerNorm", "BatchNorm"):
        assert banned not in sec7_md, f"Forbidden token {banned!r} found in Section 7 markdown."


def _write_synthetic_h4_artifacts(tmp_path: Path, labels_df: pd.DataFrame) -> tuple[Path, Path, Path]:
    from src.evaluation.calibration import apply_temperature_scaling

    val_df = labels_df.loc[labels_df["split"] == "val"].reset_index(drop=True)
    y_val = np.array([CLASS_NAMES.index(lbl) for lbl in val_df["label"].tolist()], dtype=np.int64)
    logits = np.full((len(val_df), len(CLASS_NAMES)), -1.0, dtype=np.float32)
    logits[np.arange(len(val_df)), y_val] = 2.0
    cal_probs = apply_temperature_scaling(logits, 1.0).astype(np.float32)

    val_logits_path = tmp_path / "val_logits.npz"
    np.savez_compressed(
        val_logits_path,
        logits=logits,
        calibrated_probs=cal_probs,
        image_ids=val_df["image"].to_numpy(dtype=str),
        labels=y_val,
        temperature=np.array([1.0], dtype=np.float64),
    )
    cal_path = tmp_path / "calibration_temp.json"
    cal_path.write_text(
        json.dumps({"temperature": 1.0, "model_id": "synthetic_ensemble", "tta_views": 4, "checkpoints": ["a.pt"]}),
        encoding="utf-8",
    )
    ref_path = tmp_path / "referral_config.json"
    ref_path.write_text(json.dumps({"tau_star": 0.35}), encoding="utf-8")
    return val_logits_path, cal_path, ref_path


def _install_fake_cnn_trainer(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_on_run_ids: set[str] | None = None,
    epoch_by_run_id: dict[str, int] | None = None,
    weight_tag: str = "v1",
) -> list[tuple[str, Path]]:
    """Patch CNN training and checkpoint evaluation with fast CPU fakes writing real .pt and CSV logs."""
    from dataclasses import asdict

    import torch

    from src.evaluation import eda_impact
    from src.training.trainer import (
        TrainConfig,
        TrainSummary,
        append_experiment_run_csv,
        compute_val_metrics_from_logits,
    )

    trained_calls: list[tuple[str, Path]] = []
    fail_ids = set(fail_on_run_ids or ())
    epochs = dict(epoch_by_run_id or {})

    def _fake_probs(run_id: str, y_val: np.ndarray, ckpt_salt: float = 0.0) -> np.ndarray:
        n_val = len(y_val)
        n_cls = len(CLASS_NAMES)
        probs = np.full((n_val, n_cls), 0.05 / (n_cls - 1), dtype=np.float64)
        base_hit = 0.85 if "eda" in run_id else 0.75
        if "lr3e4" in run_id:
            base_hit += 0.05
        elif "lr5e5" in run_id:
            base_hit -= 0.03
        base_hit = float(np.clip(base_hit + ckpt_salt, 0.2, 0.98))
        for idx, cls_idx in enumerate(y_val):
            probs[idx, :] = (1.0 - base_hit) / (n_cls - 1)
            probs[idx, int(cls_idx)] = base_hit
        return probs

    def _fake_train(
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        config: TrainConfig,
        *,
        raw_dir: Path,
        device: torch.device | None = None,
        log_to_csv: bool = True,
    ) -> TrainSummary:
        assert config.checkpoint_path is not None
        trained_calls.append((config.run_id, Path(config.checkpoint_path)))
        y_val = np.array([CLASS_NAMES.index(lbl) for lbl in val_df["label"].tolist()], dtype=np.int64)
        probs = _fake_probs(config.run_id, y_val)
        logits = np.log(np.clip(probs, 1e-6, 1.0)).astype(np.float32)
        metrics = compute_val_metrics_from_logits(y_val, logits)
        cfg_dict = asdict(config)
        cfg_dict["checkpoint_path"] = str(config.checkpoint_path)
        cfg_dict["runs_csv_path"] = str(config.runs_csv_path)

        config.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        if config.run_id in fail_ids:
            # Simulate saving an epoch-1 checkpoint before crashing mid-run.
            partial_payload = {
                "run_id": config.run_id,
                "backbone_name": config.backbone_name,
                "class_names": list(CLASS_NAMES),
                "is_multimodal": config.use_metadata,
                "best_epoch": 1,
                "best_val_bal_acc": metrics["val_bal_acc"],
                "best_val_metrics": metrics,
                "config": cfg_dict,
                "model_state_dict": {"marker": torch.tensor([1.0], dtype=torch.float32)},
                "weight_tag": f"{weight_tag}_partial",
            }
            torch.save(partial_payload, config.checkpoint_path)
            raise RuntimeError(f"Simulated mid-run interruption for {config.run_id}")

        best_epoch = int(epochs.get(config.run_id, 6))
        payload = {
            "run_id": config.run_id,
            "backbone_name": config.backbone_name,
            "class_names": list(CLASS_NAMES),
            "is_multimodal": config.use_metadata,
            "best_epoch": best_epoch,
            "best_val_bal_acc": metrics["val_bal_acc"],
            "best_val_metrics": metrics,
            "config": cfg_dict,
            "model_state_dict": {"marker": torch.tensor([float(best_epoch)], dtype=torch.float32)},
            "weight_tag": weight_tag,
        }
        torch.save(payload, config.checkpoint_path)

        if log_to_csv:
            params_dict = {
                "strategy": config.imbalance_strategy,
                "beta": None,
                "gamma": None,
                "sampler_power": config.sampler_power if config.imbalance_strategy == "weighted_sampler" else None,
                "label_smoothing": config.label_smoothing,
                "drop_path_rate": config.drop_path_rate,
                "aug": config.aug_level,
                "s1_ep": config.stage1_epochs,
                "s2_ep": config.stage2_epochs,
                "eff_bs": config.batch_size * config.grad_accum_steps,
                "lr_bb": config.lr_backbone,
                "lr_head": config.lr_head,
                "seed": config.seed,
            }
            append_experiment_run_csv(
                {
                    "run_id": config.run_id,
                    "model": config.backbone_name,
                    "params": json.dumps(params_dict, sort_keys=True),
                    "train_time_min": 0.25,
                    "best_epoch": best_epoch,
                    "val_bal_acc": round(metrics["val_bal_acc"], 4),
                    "val_macro_f1": round(metrics["val_macro_f1"], 4),
                    "val_mel_recall": round(metrics["val_mel_recall"], 4),
                    "val_df_recall": round(metrics["val_df_recall"], 4),
                    "val_vasc_recall": round(metrics["val_vasc_recall"], 4),
                    "val_malignant_auc": round(metrics["val_malignant_auc"], 4),
                    "val_accuracy": round(metrics["val_accuracy"], 4),
                    "notes": config.notes,
                },
                csv_path=config.runs_csv_path,
            )

        return TrainSummary(
            run_id=config.run_id,
            backbone_name=config.backbone_name,
            best_epoch=best_epoch,
            best_val_bal_acc=metrics["val_bal_acc"],
            best_val_macro_f1=metrics["val_macro_f1"],
            best_val_mel_recall=metrics["val_mel_recall"],
            best_val_malignant_auc=metrics["val_malignant_auc"],
            best_val_accuracy=metrics["val_accuracy"],
            train_time_min=0.25,
            checkpoint_path=config.checkpoint_path,
            history=(),
        )

    def _fake_eval(
        cfg: TrainConfig,
        val_df: pd.DataFrame,
        y_val: np.ndarray,
        *,
        raw_dir: Path,
        device: torch.device,
        num_workers: int,
        use_amp: bool,
        seed: int,
    ) -> np.ndarray:
        assert cfg.checkpoint_path is not None and cfg.checkpoint_path.is_file()
        return _fake_probs(cfg.run_id, y_val)

    monkeypatch.setattr(eda_impact, "train_two_stage_visual_model", _fake_train)
    monkeypatch.setattr(eda_impact, "_evaluate_cnn_checkpoint_val", _fake_eval)
    return trained_calls


def _patch_canonical_synthetic_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    df: pd.DataFrame,
    emb_dir: Path,
) -> tuple[Path, dict[str, int], dict[str, int]]:
    """Redirect canonical dataset constants in eda_impact and CLI to synthetic tmp_path fixtures."""
    from scripts import run_eda_vs_no_eda_gpu as cli_mod
    from src.evaluation import eda_impact

    labels_csv = tmp_path / "canonical_labels.csv"
    df.to_csv(labels_csv, index=False)
    split_counts = {s: int((df["split"] == s).sum()) for s in ("train", "val", "test")}
    class_counts = {c: int((df["label"] == c).sum()) for c in CLASS_NAMES}

    monkeypatch.setattr(eda_impact, "LABELS_CSV_PATH", labels_csv)
    monkeypatch.setattr(eda_impact, "EMBEDDINGS_DIR", emb_dir)
    monkeypatch.setattr(eda_impact, "EXPECTED_SPLIT_COUNTS", split_counts)
    monkeypatch.setattr(eda_impact, "EXPECTED_CLASS_COUNTS", class_counts)
    monkeypatch.setattr(cli_mod, "EXPECTED_SPLIT_COUNTS", split_counts)
    monkeypatch.setattr(
        eda_impact,
        "DEFAULT_LGBM_PARAM_GRID",
        (
            {"learning_rate": 0.05, "max_depth": 3, "num_leaves": 7, "min_child_samples": 5, "n_estimators": 15},
            {"learning_rate": 0.10, "max_depth": 4, "num_leaves": 15, "min_child_samples": 5, "n_estimators": 15},
        ),
    )
    monkeypatch.setattr(eda_impact, "DEFAULT_LR_C_GRID", (0.1, 1.0))
    return labels_csv, split_counts, class_counts


def test_custom_splits_blocks_resume_isolates_artifacts_and_binds_partition_fingerprint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from scripts import run_eda_vs_no_eda_gpu as cli_mod
    from src.evaluation.eda_impact import run_controlled_cnn_group

    std_df, std_emb_dir = _make_synthetic_labels_and_embeddings(
        tmp_path / "std",
        n_train_per_class=10,
        n_val_per_class=3,
        n_test_per_class=2,
    )
    std_labels_csv, std_splits, _ = _patch_canonical_synthetic_env(monkeypatch, tmp_path / "std", std_df, std_emb_dir)

    custom_df, _ = _make_synthetic_labels_and_embeddings(
        tmp_path / "custom",
        n_train_per_class=4,
        n_val_per_class=2,
        n_test_per_class=2,
        seed=99,
    )
    custom_labels_csv = tmp_path / "custom" / "custom_labels.csv"
    custom_df.to_csv(custom_labels_csv, index=False)

    ckpt_dir = tmp_path / "shared_models"
    runs_csv = tmp_path / "shared_tables" / "eda_ctrl_gpu_runs.csv"
    trained_calls = _install_fake_cnn_trainer(monkeypatch)

    # 1) Standard run trains fresh and records canonical artifacts (pretrained=True matches CLI default).
    rows_std_1 = run_controlled_cnn_group(
        std_df,
        "resnet50",
        raw_dir=tmp_path,
        checkpoint_dir=ckpt_dir,
        runs_csv_path=runs_csv,
        device=torch.device("cpu"),
        num_workers=0,
        pretrained=True,
        use_amp=False,
        resume=True,
        only_raw_tuning=True,
        expected_splits=std_splits,
    )
    assert len(trained_calls) == 3
    assert all(r["source_origin"] == "fresh_cpu_run" for r in rows_std_1)
    std_ckpts_before = {p.name: p.read_bytes() for p in ckpt_dir.glob("*.pt")}
    std_runs_csv_before = runs_csv.read_bytes()
    assert len(std_ckpts_before) == 3

    # 2) Valid resume on identical standard split reuses all checkpoints.
    trained_calls.clear()
    rows_std_resume = run_controlled_cnn_group(
        std_df,
        "resnet50",
        raw_dir=tmp_path,
        checkpoint_dir=ckpt_dir,
        runs_csv_path=runs_csv,
        device=torch.device("cpu"),
        num_workers=0,
        pretrained=True,
        use_amp=False,
        resume=True,
        only_raw_tuning=True,
        expected_splits=std_splits,
    )
    assert trained_calls == []
    assert all(r["source_origin"] == "reused_checkpoint" for r in rows_std_resume)

    # 3) Standard -> Custom via CLI --only-cnn-run --allow-custom-splits with identical paths:
    #    must block resume AND isolate custom checkpoints/logs without modifying standard artifacts.
    trained_calls.clear()
    exit_code = cli_mod.main(
        [
            "--labels-csv",
            str(custom_labels_csv),
            "--raw-dir",
            str(tmp_path),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--gpu-runs-csv",
            str(runs_csv),
            "--backbones",
            "resnet50",
            "--only-cnn-run",
            "--only-raw-tuning",
            "--allow-cpu",
            "--allow-custom-splits",
            "--num-workers",
            "0",
        ]
    )
    assert exit_code == 0
    assert len(trained_calls) == 3
    assert all(ckpt_path.parent != ckpt_dir for _, ckpt_path in trained_calls)
    assert {p.name: p.read_bytes() for p in ckpt_dir.glob("*.pt")} == std_ckpts_before
    assert runs_csv.read_bytes() == std_runs_csv_before

    # 4) Custom -> Standard: canonical artifacts remain intact and resume validly.
    trained_calls.clear()
    rows_back_to_std = run_controlled_cnn_group(
        std_df,
        "resnet50",
        raw_dir=tmp_path,
        checkpoint_dir=ckpt_dir,
        runs_csv_path=runs_csv,
        device=torch.device("cpu"),
        num_workers=0,
        pretrained=True,
        use_amp=False,
        resume=True,
        only_raw_tuning=True,
        expected_splits=std_splits,
    )
    assert trained_calls == []
    assert all(r["source_origin"] == "reused_checkpoint" for r in rows_back_to_std)

    # 5) Same-size split with swapped train/val members (identical counts, different membership):
    #    resume must be rejected because train/val partition fingerprint changed.
    from src.evaluation.eda_impact import compute_train_val_fingerprint

    # Row-order permutation must keep the fingerprint stable, while changing a lesion_id group must change it.
    fp_std = compute_train_val_fingerprint(std_df)
    assert compute_train_val_fingerprint(std_df.iloc[::-1].reset_index(drop=True)) == fp_std
    lesion_changed_df = std_df.copy()
    first_train_idx = lesion_changed_df.index[lesion_changed_df["split"] == "train"][0]
    lesion_changed_df.loc[first_train_idx, "lesion_id"] = "LES_GROUP_MUTATED"
    assert compute_train_val_fingerprint(lesion_changed_df) != fp_std

    swapped_df = std_df.copy()
    mel_train_idx = swapped_df.index[
        (swapped_df["split"] == "train") & (swapped_df["label"] == "MEL") & (swapped_df["lesion_id"] == "")
    ][0]
    mel_val_idx = swapped_df.index[
        (swapped_df["split"] == "val") & (swapped_df["label"] == "MEL") & (swapped_df["lesion_id"] == "")
    ][0]
    swapped_df.loc[mel_train_idx, "split"] = "val"
    swapped_df.loc[mel_val_idx, "split"] = "train"
    assert {s: int((swapped_df["split"] == s).sum()) for s in ("train", "val", "test")} == std_splits

    trained_calls.clear()
    rows_swapped = run_controlled_cnn_group(
        swapped_df,
        "resnet50",
        raw_dir=tmp_path,
        checkpoint_dir=ckpt_dir,
        runs_csv_path=runs_csv,
        device=torch.device("cpu"),
        num_workers=0,
        pretrained=True,
        use_amp=False,
        resume=True,
        only_raw_tuning=True,
        expected_splits=std_splits,
    )
    assert len(trained_calls) == 3
    assert all(r["source_origin"] == "fresh_cpu_run" for r in rows_swapped)

    # 6) Custom-split full run with canonical output paths must not overwrite canonical CSV/figures.
    assert std_labels_csv.is_file()
    out_csv = tmp_path / "shared_tables" / "eda_vs_no_eda_comparison.csv"
    bal_fig = tmp_path / "shared_figures" / "eda_vs_no_eda_comparison.png"
    f1_fig = tmp_path / "shared_figures" / "eda_vs_no_eda_comparison_macro_f1.png"
    std_out_df = _build_synthetic_full_comparison_df()
    save_comparison_csv_atomically(std_out_df, out_csv)
    plot_eda_vs_no_eda_comparison(std_out_df, bal_fig, dpi=300)
    plot_eda_vs_no_eda_macro_f1(std_out_df, f1_fig, dpi=300)
    canon_csv_bytes = out_csv.read_bytes()
    canon_bal_bytes = bal_fig.read_bytes()
    canon_f1_bytes = f1_fig.read_bytes()

    custom_full_df, custom_emb_dir = _make_synthetic_labels_and_embeddings(
        tmp_path / "custom_full",
        n_train_per_class=10,
        n_val_per_class=2,
        n_test_per_class=2,
        seed=123,
    )
    custom_full_csv = tmp_path / "custom_full" / "labels.csv"
    custom_full_df.to_csv(custom_full_csv, index=False)
    val_logits_p, cal_p, ref_p = _write_synthetic_h4_artifacts(tmp_path / "custom_full", custom_full_df)

    trained_calls.clear()
    exit_full = cli_mod.main(
        [
            "--labels-csv",
            str(custom_full_csv),
            "--raw-dir",
            str(tmp_path),
            "--embeddings-dir",
            str(custom_emb_dir),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--val-logits",
            str(val_logits_p),
            "--calibration-temp",
            str(cal_p),
            "--referral-config",
            str(ref_p),
            "--output-csv",
            str(out_csv),
            "--gpu-runs-csv",
            str(runs_csv),
            "--figure-path",
            str(bal_fig),
            "--macro-f1-figure-path",
            str(f1_fig),
            "--allow-cpu",
            "--allow-custom-splits",
            "--num-workers",
            "0",
        ]
    )
    assert exit_full == 0
    assert len(trained_calls) == 19
    assert out_csv.read_bytes() == canon_csv_bytes
    assert bal_fig.read_bytes() == canon_bal_bytes
    assert f1_fig.read_bytes() == canon_f1_bytes


def test_checkpoint_reuse_invalidates_stale_log_and_verifies_epoch_and_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from src.evaluation.eda_impact import run_controlled_cnn_group, run_controlled_dl_experiments

    df, emb_dir = _make_synthetic_labels_and_embeddings(
        tmp_path / "ckpt_guard",
        n_train_per_class=10,
        n_val_per_class=3,
        n_test_per_class=2,
    )
    _, std_splits, _ = _patch_canonical_synthetic_env(monkeypatch, tmp_path / "ckpt_guard", df, emb_dir)

    ckpt_dir = tmp_path / "models"
    runs_csv = tmp_path / "tables" / "eda_ctrl_gpu_runs.csv"
    trained_calls = _install_fake_cnn_trainer(
        monkeypatch,
        epoch_by_run_id={
            "dl_raw_resnet50_no_eda": 7,
            "dl_raw_resnet50_tune_lr5e5": 5,
            "dl_raw_resnet50_tune_lr3e4": 6,
        },
    )

    # Initial canonical training produces valid checkpoints + log + provenance.
    run_controlled_cnn_group(
        df,
        "resnet50",
        raw_dir=tmp_path,
        checkpoint_dir=ckpt_dir,
        runs_csv_path=runs_csv,
        device=torch.device("cpu"),
        num_workers=0,
        pretrained=False,
        use_amp=False,
        resume=True,
        only_raw_tuning=True,
        expected_splits=std_splits,
    )
    assert len(trained_calls) == 3

    # Valid match reuses all 3 checkpoints cleanly.
    trained_calls.clear()
    rows_valid = run_controlled_cnn_group(
        df,
        "resnet50",
        raw_dir=tmp_path,
        checkpoint_dir=ckpt_dir,
        runs_csv_path=runs_csv,
        device=torch.device("cpu"),
        num_workers=0,
        pretrained=False,
        use_amp=False,
        resume=True,
        only_raw_tuning=True,
        expected_splits=std_splits,
    )
    assert trained_calls == []
    assert all(r["source_origin"] == "reused_checkpoint" for r in rows_valid)

    # Case 1: Log says best_epoch=7, checkpoint file has best_epoch=1 -> must NOT reuse.
    raw_ckpt = ckpt_dir / "eda_ctrl_resnet50_raw.pt"
    orig_payload = torch.load(raw_ckpt, map_location="cpu", weights_only=True)
    assert int(orig_payload["best_epoch"]) == 7
    torch.save({**orig_payload, "best_epoch": 1}, raw_ckpt)

    trained_calls.clear()
    run_controlled_cnn_group(
        df,
        "resnet50",
        raw_dir=tmp_path,
        checkpoint_dir=ckpt_dir,
        runs_csv_path=runs_csv,
        device=torch.device("cpu"),
        num_workers=0,
        pretrained=False,
        use_amp=False,
        resume=True,
        only_raw_tuning=True,
        expected_splits=std_splits,
    )
    assert [run_id for run_id, _ in trained_calls] == ["dl_raw_resnet50_no_eda"]

    # Case 2: Same epoch (5) and identical config/metrics, but different checkpoint weights -> must NOT reuse.
    lr5_ckpt = ckpt_dir / "eda_ctrl_resnet50_raw_tune_lr5e5.pt"
    lr5_payload = torch.load(lr5_ckpt, map_location="cpu", weights_only=True)
    assert int(lr5_payload["best_epoch"]) == 5
    torch.save(
        {
            **lr5_payload,
            "model_state_dict": {"marker": torch.tensor([999.0], dtype=torch.float32)},
        },
        lr5_ckpt,
    )

    trained_calls.clear()
    run_controlled_cnn_group(
        df,
        "resnet50",
        raw_dir=tmp_path,
        checkpoint_dir=ckpt_dir,
        runs_csv_path=runs_csv,
        device=torch.device("cpu"),
        num_workers=0,
        pretrained=False,
        use_amp=False,
        resume=True,
        only_raw_tuning=True,
        expected_splits=std_splits,
    )
    assert [run_id for run_id, _ in trained_calls] == ["dl_raw_resnet50_tune_lr5e5"]

    # Case 3: Interrupted retrain with resume=False (no-resume) on one run_id must durably invalidate
    #         its prior completed record BEFORE writing epoch-1 checkpoint, while preserving other runs.
    _install_fake_cnn_trainer(
        monkeypatch,
        fail_on_run_ids={"dl_raw_resnet50_tune_lr5e5"},
        epoch_by_run_id={"dl_raw_resnet50_no_eda": 7, "dl_raw_resnet50_tune_lr3e4": 6},
    )
    with pytest.raises(RuntimeError, match="Simulated mid-run interruption"):
        run_controlled_cnn_group(
            df,
            "resnet50",
            raw_dir=tmp_path,
            checkpoint_dir=ckpt_dir,
            runs_csv_path=runs_csv,
            device=torch.device("cpu"),
            num_workers=0,
            pretrained=False,
            use_amp=False,
            resume=False,
            only_raw_tuning=True,
            expected_splits=std_splits,
        )

    # Prior completed row for interrupted run_id must be gone, while sibling runs stay preserved.
    runs_after_crash = pd.read_csv(runs_csv)
    assert "dl_raw_resnet50_tune_lr5e5" not in set(runs_after_crash["run_id"].astype(str))
    assert {"dl_raw_resnet50_no_eda", "dl_raw_resnet50_tune_lr3e4"}.issubset(
        set(runs_after_crash["run_id"].astype(str))
    )

    # Subsequent resume=True must retrain ONLY the interrupted run and still reuse the intact siblings.
    trained_after = _install_fake_cnn_trainer(
        monkeypatch,
        epoch_by_run_id={
            "dl_raw_resnet50_no_eda": 7,
            "dl_raw_resnet50_tune_lr5e5": 5,
            "dl_raw_resnet50_tune_lr3e4": 6,
        },
    )
    run_controlled_cnn_group(
        df,
        "resnet50",
        raw_dir=tmp_path,
        checkpoint_dir=ckpt_dir,
        runs_csv_path=runs_csv,
        device=torch.device("cpu"),
        num_workers=0,
        pretrained=False,
        use_amp=False,
        resume=True,
        only_raw_tuning=True,
        expected_splits=std_splits,
    )
    assert [run_id for run_id, _ in trained_after] == ["dl_raw_resnet50_tune_lr5e5"]

    # Case 4: Legacy 3-config trainer path (run_controlled_dl_experiments) also invalidates prior record on crash.
    eff_ckpt_dir = tmp_path / "eff_models"
    eff_runs_csv = tmp_path / "eff_tables" / "eda_ctrl_gpu_runs.csv"
    _install_fake_cnn_trainer(monkeypatch)
    run_controlled_dl_experiments(
        df,
        raw_dir=tmp_path,
        checkpoint_dir=eff_ckpt_dir,
        runs_csv_path=eff_runs_csv,
        device=torch.device("cpu"),
        num_workers=0,
        pretrained=False,
        use_amp=False,
        expected_splits=std_splits,
    )
    _install_fake_cnn_trainer(monkeypatch, fail_on_run_ids={"dl_eda_effb0_aug_2stage_unweighted"})
    with pytest.raises(RuntimeError, match="Simulated mid-run interruption"):
        run_controlled_dl_experiments(
            df,
            raw_dir=tmp_path,
            checkpoint_dir=eff_ckpt_dir,
            runs_csv_path=eff_runs_csv,
            device=torch.device("cpu"),
            num_workers=0,
            pretrained=False,
            use_amp=False,
            expected_splits=std_splits,
        )
    eff_runs_df = pd.read_csv(eff_runs_csv)
    assert "dl_eda_effb0_aug_2stage_unweighted" not in set(eff_runs_df["run_id"].astype(str))
    assert "dl_eda_effb0_aug_2stage_balanced" in set(eff_runs_df["run_id"].astype(str))


def test_cpu_csv_reuse_binds_csv_to_labels_train_val_embeddings_and_canonical_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import shutil

    import torch

    from src.evaluation.eda_impact import can_reuse_cpu_comparison_csv, run_full_eda_vs_no_eda_comparison

    df, emb_dir = _make_synthetic_labels_and_embeddings(
        tmp_path / "canon",
        n_train_per_class=10,
        n_val_per_class=3,
        n_test_per_class=2,
    )
    labels_csv, std_splits, _ = _patch_canonical_synthetic_env(monkeypatch, tmp_path / "canon", df, emb_dir)
    val_logits_p, cal_p, ref_p = _write_synthetic_h4_artifacts(tmp_path / "canon", df)
    _install_fake_cnn_trainer(monkeypatch)

    out_csv = tmp_path / "out" / "eda_vs_no_eda_comparison.csv"
    runs_csv = tmp_path / "out" / "eda_ctrl_gpu_runs.csv"
    bal_fig = tmp_path / "out" / "bal.png"
    f1_fig = tmp_path / "out" / "f1.png"

    def _check_reuse(
        *,
        labels_path: Path = labels_csv,
        embeddings_path: Path = emb_dir,
        current_df: pd.DataFrame = df,
    ) -> tuple[bool, str]:
        return can_reuse_cpu_comparison_csv(
            existing_csv=out_csv,
            labels_csv=labels_path,
            embeddings_dir=embeddings_path,
            labels_df=current_df,
            expected_splits=std_splits,
            resume=True,
            recompute_cpu=False,
        )

    # Legacy/unverified CSV with poisoned CPU row and NO provenance must not be reused or stamped.
    poisoned_df = _build_synthetic_full_comparison_df()
    poisoned_df.loc[poisoned_df["experiment_id"] == "tabular_raw_default", "val_balanced_accuracy"] = 0.9999
    save_comparison_csv_atomically(poisoned_df, out_csv)
    assert not _check_reuse()[0]

    # Full run must recompute CPU rows instead of reusing poisoned legacy values, then persist valid provenance.
    fresh_df = run_full_eda_vs_no_eda_comparison(
        labels_csv=labels_csv,
        raw_dir=tmp_path,
        embeddings_dir=emb_dir,
        checkpoint_dir=tmp_path / "models",
        val_logits_path=val_logits_p,
        calibration_temp_path=cal_p,
        referral_config_path=ref_p,
        output_csv=out_csv,
        gpu_runs_csv=runs_csv,
        figure_path=bal_fig,
        macro_f1_figure_path=f1_fig,
        device=torch.device("cpu"),
        num_workers=0,
        pretrained=False,
        use_amp=False,
        resume=True,
        expected_splits=std_splits,
    )
    recomputed_tab = float(
        fresh_df.loc[fresh_df["experiment_id"] == "tabular_raw_default", "val_balanced_accuracy"].iloc[0]
    )
    assert not np.isclose(recomputed_tab, 0.9999)

    # Valid cases: canonical directory and identical copied directory both match.
    assert _check_reuse() == (True, "compatible")
    alt_clean_labels = tmp_path / "alt_clean_labels.csv"
    alt_clean_labels.write_bytes(labels_csv.read_bytes())
    alt_clean_emb = tmp_path / "alt_clean_emb"
    shutil.copytree(emb_dir, alt_clean_emb)
    assert _check_reuse(labels_path=alt_clean_labels, embeddings_path=alt_clean_emb) == (True, "compatible")

    def _mutate_npz_shift(npz_path: Path) -> None:
        with np.load(npz_path, allow_pickle=False) as loaded:
            embs = loaded["embeddings"].copy()
            embs[0, 0] += 5.0
            image_ids = loaded["image_ids"].copy()
            labels_arr = loaded["labels"].copy()
        np.savez_compressed(npz_path, embeddings=embs, image_ids=image_ids, labels=labels_arr)

    def _mutate_npz_2x4(npz_path: Path) -> None:
        np.savez(npz_path, embeddings=np.zeros((2, 4), dtype=np.float32))

    # Alternate-directory mutations: train.npz (2x4), val.npz, and labels.csv each invalidate reuse.
    alt_train_dir = tmp_path / "alt_train_mut"
    shutil.copytree(emb_dir, alt_train_dir)
    _mutate_npz_2x4(alt_train_dir / "mobilenetv3_large_100_train.npz")
    assert not _check_reuse(embeddings_path=alt_train_dir)[0]

    alt_val_dir = tmp_path / "alt_val_mut"
    shutil.copytree(emb_dir, alt_val_dir)
    _mutate_npz_shift(alt_val_dir / "mobilenetv3_large_100_val.npz")
    assert not _check_reuse(embeddings_path=alt_val_dir)[0]

    mut_df = df.copy()
    mut_df.loc[0, "age_approx"] = 99.0
    alt_mut_labels = tmp_path / "alt_mut_labels.csv"
    mut_df.to_csv(alt_mut_labels, index=False)
    assert not _check_reuse(labels_path=alt_mut_labels, current_df=mut_df)[0]

    # In-place mutations (same canonical paths): train.npz (2x4), val.npz, and labels.csv each invalidate reuse.
    train_npz = emb_dir / "mobilenetv3_large_100_train.npz"
    val_npz = emb_dir / "mobilenetv3_large_100_val.npz"
    for target_file, mutate_fn, check_df in (
        (train_npz, _mutate_npz_2x4, df),
        (val_npz, _mutate_npz_shift, df),
        (labels_csv, lambda p: mut_df.to_csv(p, index=False), mut_df),
    ):
        backup = target_file.read_bytes()
        try:
            mutate_fn(target_file)
            assert not _check_reuse(current_df=check_df)[0]
        finally:
            target_file.write_bytes(backup)

    # Missing each canonical reference file while passing identical alternate copies -> fail closed.
    for canon_file, expected_reason in (
        (labels_csv, "canonical_labels_csv_missing"),
        (train_npz, "canonical_train_embeddings_missing"),
        (val_npz, "canonical_val_embeddings_missing"),
    ):
        backup = canon_file.read_bytes()
        try:
            canon_file.unlink()
            allowed, reason = _check_reuse(labels_path=alt_clean_labels, embeddings_path=alt_clean_emb)
            assert not allowed and reason == expected_reason
        finally:
            canon_file.write_bytes(backup)

    # Tampered CSV bytes -> rejected via csv_sha256 mismatch.
    orig_csv_bytes = out_csv.read_bytes()
    tampered_df = pd.read_csv(out_csv)
    tampered_df.loc[tampered_df["experiment_id"] == "tabular_raw_default", "val_balanced_accuracy"] = 0.8888
    tampered_df.to_csv(out_csv, index=False)
    assert _check_reuse() == (False, "cpu_csv_digest_mismatch")
    out_csv.write_bytes(orig_csv_bytes)

    # Missing provenance metadata sidecar -> rejected.
    meta_files = list(out_csv.parent.glob(f"{out_csv.stem}*.json"))
    assert meta_files, "Expected provenance metadata file to be persisted alongside verified comparison CSV."
    for meta_path in meta_files:
        meta_path.unlink()
    assert _check_reuse() == (False, "cpu_csv_provenance_missing")


def test_full_cli_and_api_reject_cnn_subsets_and_duplicates_early_and_normalize_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from scripts import run_eda_vs_no_eda_gpu as cli_mod
    from src.evaluation.eda_impact import run_full_eda_vs_no_eda_comparison

    # Pre-populate a stale valid 26-row CSV + two 300 DPI PNGs to verify subset runs NEVER report success from old CSV.
    stale_csv = tmp_path / "stale" / "eda_vs_no_eda_comparison.csv"
    stale_bal_fig = tmp_path / "stale" / "eda_vs_no_eda_comparison.png"
    stale_f1_fig = tmp_path / "stale" / "eda_vs_no_eda_comparison_macro_f1.png"
    stale_df = _build_synthetic_full_comparison_df()
    save_comparison_csv_atomically(stale_df, stale_csv)
    plot_eda_vs_no_eda_comparison(stale_df, stale_bal_fig, dpi=300)
    plot_eda_vs_no_eda_macro_f1(stale_df, stale_f1_fig, dpi=300)

    # Guard against GPU checks or file I/O occurring before subset rejection.
    def _forbid_cuda_check() -> bool:
        raise AssertionError("CUDA check must not run before rejecting an invalid full-mode CNN subset.")

    def _forbid_full_call(*args: object, **kwargs: object) -> pd.DataFrame:
        raise AssertionError("run_full_eda_vs_no_eda_comparison must not execute for an invalid subset.")

    monkeypatch.setattr(torch.cuda, "is_available", _forbid_cuda_check)
    monkeypatch.setattr(cli_mod, "run_full_eda_vs_no_eda_comparison", _forbid_full_call)

    # 1) Full CLI must reject single-backbone subsets (efficientnet_b0 and resnet50) early, mentioning --only-cnn-run.
    for subset in (["efficientnet_b0"], ["resnet50"], ["efficientnet_b0", "resnet50"]):
        with pytest.raises(ValueError, match="--only-cnn-run"):
            cli_mod.main(
                [
                    "--labels-csv",
                    str(tmp_path / "missing_labels.csv"),
                    "--output-csv",
                    str(stale_csv),
                    "--figure-path",
                    str(stale_bal_fig),
                    "--macro-f1-figure-path",
                    str(stale_f1_fig),
                    "--backbones",
                    *subset,
                ]
            )

    # 2) Full CLI and --only-cnn-run must reject duplicate backbones early.
    for dup_args in (
        ["--backbones", "efficientnet_b0", "efficientnet_b0", "resnet50"],
        ["--backbones", "efficientnet_b0", "resnet50", "convnext_tiny", "resnet50"],
        ["--only-cnn-run", "--backbones", "resnet50", "resnet50"],
    ):
        with pytest.raises(ValueError, match="[Dd]uplicate"):
            cli_mod.main(["--labels-csv", str(tmp_path / "missing_labels.csv"), *dup_args])

    # 3) Full API must reject subsets and duplicates before reading labels_csv or touching GPU.
    for bad_subset in (("efficientnet_b0",), ("resnet50",)):
        with pytest.raises(ValueError, match="--only-cnn-run"):
            run_full_eda_vs_no_eda_comparison(
                labels_csv=tmp_path / "nonexistent_labels.csv",
                cnn_backbones=bad_subset,
            )
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        run_full_eda_vs_no_eda_comparison(
            labels_csv=tmp_path / "nonexistent_labels.csv",
            cnn_backbones=("efficientnet_b0", "resnet50", "resnet50"),
        )

    # Restore real CLI -> full pipeline wiring and test valid --only-cnn-run + reordered full 3-CNN run.
    monkeypatch.undo()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    df, emb_dir = _make_synthetic_labels_and_embeddings(
        tmp_path / "e2e",
        n_train_per_class=10,
        n_val_per_class=3,
        n_test_per_class=2,
    )
    labels_csv, _, _ = _patch_canonical_synthetic_env(monkeypatch, tmp_path / "e2e", df, emb_dir)
    val_logits_p, cal_p, ref_p = _write_synthetic_h4_artifacts(tmp_path / "e2e", df)
    trained_calls = _install_fake_cnn_trainer(monkeypatch)

    # 4) --only-cnn-run with a single backbone remains supported.
    only_ckpt_dir = tmp_path / "only_models"
    only_runs_csv = tmp_path / "only_tables" / "eda_ctrl_gpu_runs.csv"
    rc_only = cli_mod.main(
        [
            "--labels-csv",
            str(labels_csv),
            "--raw-dir",
            str(tmp_path),
            "--checkpoint-dir",
            str(only_ckpt_dir),
            "--gpu-runs-csv",
            str(only_runs_csv),
            "--backbones",
            "resnet50",
            "--only-cnn-run",
            "--allow-cpu",
            "--num-workers",
            "0",
        ]
    )
    assert rc_only == 0
    assert len(trained_calls) == 6
    assert all("resnet50" in run_id for run_id, _ in trained_calls)

    # 5) Reordered full 3 backbones normalizes to CONTROLLED_CNN_ORDER and writes fresh 26-row CSV + 2 PNGs.
    trained_calls.clear()
    out_csv = tmp_path / "full_out" / "eda_vs_no_eda_comparison.csv"
    out_runs_csv = tmp_path / "full_out" / "eda_ctrl_gpu_runs.csv"
    out_bal_fig = tmp_path / "full_out" / "eda_vs_no_eda_comparison.png"
    out_f1_fig = tmp_path / "full_out" / "eda_vs_no_eda_comparison_macro_f1.png"

    rc_full = cli_mod.main(
        [
            "--labels-csv",
            str(labels_csv),
            "--raw-dir",
            str(tmp_path),
            "--embeddings-dir",
            str(emb_dir),
            "--checkpoint-dir",
            str(tmp_path / "full_models"),
            "--val-logits",
            str(val_logits_p),
            "--calibration-temp",
            str(cal_p),
            "--referral-config",
            str(ref_p),
            "--output-csv",
            str(out_csv),
            "--gpu-runs-csv",
            str(out_runs_csv),
            "--figure-path",
            str(out_bal_fig),
            "--macro-f1-figure-path",
            str(out_f1_fig),
            "--backbones",
            "convnext_tiny",
            "resnet50",
            "efficientnet_b0",
            "--allow-cpu",
            "--num-workers",
            "0",
        ]
    )
    assert rc_full == 0
    assert out_csv.is_file()
    assert out_bal_fig.is_file()
    assert out_f1_fig.is_file()

    # Execution order must be normalized to CONTROLLED_CNN_ORDER (effb0 -> resnet50 -> convnext).
    first_seen_order: list[str] = []
    for run_id, _ in trained_calls:
        tag = "efficientnet_b0" if "effb0" in run_id else ("resnet50" if "resnet50" in run_id else "convnext_tiny")
        if tag not in first_seen_order:
            first_seen_order.append(tag)
    assert tuple(first_seen_order) == CONTROLLED_CNN_ORDER

    written_df = pd.read_csv(out_csv)
    assert len(written_df) == 26
    assert tuple(written_df["experiment_id"].astype(str).tolist()) == EXPECTED_EDA_COMPARISON_IDS
    validate_eda_comparison_table(written_df)


def test_full_run_rejects_mid_run_input_mutation_or_deletion_before_publishing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from src.evaluation import eda_impact
    from src.evaluation.eda_impact import can_reuse_cpu_comparison_csv, run_full_eda_vs_no_eda_comparison

    df, emb_dir = _make_synthetic_labels_and_embeddings(
        tmp_path / "toctou",
        n_train_per_class=10,
        n_val_per_class=3,
        n_test_per_class=2,
    )
    labels_csv, std_splits, _ = _patch_canonical_synthetic_env(monkeypatch, tmp_path / "toctou", df, emb_dir)
    val_logits_p, cal_p, ref_p = _write_synthetic_h4_artifacts(tmp_path / "toctou", df)
    _install_fake_cnn_trainer(monkeypatch)

    # Reuse synthetic tabular/frozen rows so the regression test exercises the full pipeline without slow CV fits.
    synth_df = _build_synthetic_full_comparison_df()
    tab_rows = [
        dict(row)
        for _, row in synth_df.loc[
            synth_df["experiment_id"].isin(
                ("tabular_raw_default", "tabular_raw_tuned", "tabular_eda_default", "tabular_eda_tuned")
            )
        ].iterrows()
    ]
    frozen_rows = [
        dict(row)
        for _, row in synth_df.loc[
            synth_df["experiment_id"].isin(
                (
                    "frozen_raw_default",
                    "frozen_raw_tuned",
                    "frozen_eda_default",
                    "frozen_eda_tuned",
                    "frozen_raw_multimodal_default",
                    "frozen_eda_multimodal_default",
                    "frozen_eda_multimodal_tuned",
                )
            )
        ].iterrows()
    ]
    monkeypatch.setattr(eda_impact, "run_tabular_2x2_experiments", lambda *a, **kw: [dict(r) for r in tab_rows])
    monkeypatch.setattr(eda_impact, "run_frozen_2x2_experiments", lambda *a, **kw: [dict(r) for r in frozen_rows])

    out_csv = tmp_path / "out" / "eda_vs_no_eda_comparison.csv"
    runs_csv = tmp_path / "out" / "eda_ctrl_gpu_runs.csv"
    bal_fig = tmp_path / "out" / "bal.png"
    f1_fig = tmp_path / "out" / "f1.png"

    # Produce an initial clean baseline output + provenance + figures to verify they are not overwritten on abort.
    run_full_eda_vs_no_eda_comparison(
        labels_csv=labels_csv,
        raw_dir=tmp_path,
        embeddings_dir=emb_dir,
        checkpoint_dir=tmp_path / "models",
        val_logits_path=val_logits_p,
        calibration_temp_path=cal_p,
        referral_config_path=ref_p,
        output_csv=out_csv,
        gpu_runs_csv=runs_csv,
        figure_path=bal_fig,
        macro_f1_figure_path=f1_fig,
        device=torch.device("cpu"),
        num_workers=0,
        pretrained=False,
        use_amp=False,
        resume=False,
        expected_splits=std_splits,
    )
    prov_path = out_csv.with_name(f"{out_csv.stem}.provenance.json")
    assert prov_path.is_file()
    orig_csv_bytes = out_csv.read_bytes()
    orig_prov_bytes = prov_path.read_bytes()
    orig_bal_bytes = bal_fig.read_bytes()
    orig_f1_bytes = f1_fig.read_bytes()

    train_npz = emb_dir / "mobilenetv3_large_100_train.npz"
    orig_train_bytes = train_npz.read_bytes()
    real_run_cnn_group = eda_impact.run_controlled_cnn_group

    # Case 1: Mutate train.npz to zeros((2, 4)) during the first CNN call right after CPU stage finishes.
    mutated_once = {"done": False}

    def _mutate_train_on_first_cnn(*args: object, **kwargs: object) -> list[dict[str, object]]:
        if not mutated_once["done"]:
            mutated_once["done"] = True
            np.savez(train_npz, embeddings=np.zeros((2, 4), dtype=np.float32))
        return real_run_cnn_group(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(eda_impact, "run_controlled_cnn_group", _mutate_train_on_first_cnn)
    with pytest.raises(RuntimeError, match="changed|modified"):
        run_full_eda_vs_no_eda_comparison(
            labels_csv=labels_csv,
            raw_dir=tmp_path,
            embeddings_dir=emb_dir,
            checkpoint_dir=tmp_path / "models",
            val_logits_path=val_logits_p,
            calibration_temp_path=cal_p,
            referral_config_path=ref_p,
            output_csv=out_csv,
            gpu_runs_csv=runs_csv,
            figure_path=bal_fig,
            macro_f1_figure_path=f1_fig,
            device=torch.device("cpu"),
            num_workers=0,
            pretrained=False,
            use_amp=False,
            resume=True,
            recompute_cpu=True,
            expected_splits=std_splits,
        )

    assert out_csv.read_bytes() == orig_csv_bytes
    assert prov_path.read_bytes() == orig_prov_bytes
    assert bal_fig.read_bytes() == orig_bal_bytes
    assert f1_fig.read_bytes() == orig_f1_bytes
    allowed_after_mut, _ = can_reuse_cpu_comparison_csv(
        existing_csv=out_csv,
        labels_csv=labels_csv,
        embeddings_dir=emb_dir,
        labels_df=df,
        expected_splits=std_splits,
        resume=True,
        recompute_cpu=False,
    )
    assert not allowed_after_mut

    # Restore train.npz and test Case 2: val.npz deleted mid-run before publishing.
    train_npz.write_bytes(orig_train_bytes)
    val_npz = emb_dir / "mobilenetv3_large_100_val.npz"
    orig_val_bytes = val_npz.read_bytes()
    deleted_once = {"done": False}

    def _delete_val_on_first_cnn(*args: object, **kwargs: object) -> list[dict[str, object]]:
        if not deleted_once["done"]:
            deleted_once["done"] = True
            val_npz.unlink()
        return real_run_cnn_group(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(eda_impact, "run_controlled_cnn_group", _delete_val_on_first_cnn)
    with pytest.raises(RuntimeError, match="missing|changed|disappeared"):
        run_full_eda_vs_no_eda_comparison(
            labels_csv=labels_csv,
            raw_dir=tmp_path,
            embeddings_dir=emb_dir,
            checkpoint_dir=tmp_path / "models",
            val_logits_path=val_logits_p,
            calibration_temp_path=cal_p,
            referral_config_path=ref_p,
            output_csv=out_csv,
            gpu_runs_csv=runs_csv,
            figure_path=bal_fig,
            macro_f1_figure_path=f1_fig,
            device=torch.device("cpu"),
            num_workers=0,
            pretrained=False,
            use_amp=False,
            resume=True,
            expected_splits=std_splits,
        )

    assert out_csv.read_bytes() == orig_csv_bytes
    assert prov_path.read_bytes() == orig_prov_bytes
    assert bal_fig.read_bytes() == orig_bal_bytes
    assert f1_fig.read_bytes() == orig_f1_bytes
    val_npz.write_bytes(orig_val_bytes)

    # Case 3: Clean reuse run avoids redundant hashing of active inputs inside can_reuse/write_provenance.
    monkeypatch.setattr(eda_impact, "run_controlled_cnn_group", real_run_cnn_group)
    hash_counts: dict[Path, int] = {}
    real_sha256 = eda_impact._file_sha256

    def _counting_sha256(path: Path) -> str:
        resolved = Path(path).resolve()
        hash_counts[resolved] = hash_counts.get(resolved, 0) + 1
        return real_sha256(path)

    monkeypatch.setattr(eda_impact, "_file_sha256", _counting_sha256)
    run_full_eda_vs_no_eda_comparison(
        labels_csv=labels_csv,
        raw_dir=tmp_path,
        embeddings_dir=emb_dir,
        checkpoint_dir=tmp_path / "models",
        val_logits_path=val_logits_p,
        calibration_temp_path=cal_p,
        referral_config_path=ref_p,
        output_csv=out_csv,
        gpu_runs_csv=runs_csv,
        figure_path=bal_fig,
        macro_f1_figure_path=f1_fig,
        device=torch.device("cpu"),
        num_workers=0,
        pretrained=False,
        use_amp=False,
        resume=True,
        expected_splits=std_splits,
    )
    # Each active input file should be hashed exactly twice: pre-load snapshot + pre-publish recheck.
    for input_path in (labels_csv, train_npz, val_npz):
        assert hash_counts.get(input_path.resolve(), 0) == 2

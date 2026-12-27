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
    payload = {
        "run_id": cfg.run_id,
        "backbone_name": "resnet50",
        "is_multimodal": False,
        "best_epoch": 5,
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
    }
    torch.save(payload, cfg.checkpoint_path)

    ok, _, reason = check_reusable_checkpoint(cfg, completed_runs={})
    assert not ok
    assert reason == "run_not_in_completed_gpu_log"

    ok, loaded, reason = check_reusable_checkpoint(cfg, completed_runs={cfg.run_id: {"train_time_min": 12.5}})
    assert ok and loaded is not None and reason == "matched"

    # Wrong imbalance_strategy (EDA checkpoint passed as Raw trial) must be rejected.
    bad_payload = {**payload, "config": {**payload["config"], "imbalance_strategy": "weighted_sampler"}}
    torch.save(bad_payload, cfg.checkpoint_path)
    ok, _, reason = check_reusable_checkpoint(cfg, completed_runs={cfg.run_id: {"train_time_min": 12.5}})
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

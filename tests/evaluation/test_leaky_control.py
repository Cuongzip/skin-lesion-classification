"""Offline unit and integration tests for isolated W4.2 leaky-split control (SP 9)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

import src.evaluation.audits.leaky_control as leaky_control_mod
from src.config import CLASS_NAMES, CLASS_TO_IDX, LABELS_COLUMNS, LEAKY_CONTROL_PREFIX, NUM_CLASSES, PROJECT_ROOT
from src.data.leakage_check import LeakageAuditError
from src.evaluation.leaky_control import (
    LEAKY_CONTROL_COLUMNS,
    LeakyEfficientNetConfig,
    build_leaky_control_checkpoint_path,
    build_leaky_efficientnet_train_configs,
    build_leaky_image_split,
    identify_test_train_siblings,
    run_leaky_image_split_control,
)
from src.evaluation.leaky_control import main as leaky_control_main
from src.features.extract_embeddings import save_h2_npz
from src.training.trainer import EpochMetrics, TrainSummary


def _make_clustered_multilesion_dataset(
    *,
    seed: int = 42,
    emb_dim: int = 32,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Build a synthetic 8-class dataset with lesion-specific visual signatures for leakage tests."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    embeddings_all: list[np.ndarray] = []

    class_prototypes = rng.normal(0.0, 0.35, size=(NUM_CLASSES, emb_dim)).astype(np.float32)

    # Create 24 multi-image lesions (5 images each) in train, plus 8 singleton lesions per class across splits.
    img_counter = 0
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        # Train: 3 multi-image lesions (4 images each = 12) + 2 missing-lesion singletons = 14 per class.
        for les_idx in range(3):
            les_id = f"BCN_{cls_name}_{les_idx:03d}"
            les_sig = rng.normal(0.0, 2.2, size=emb_dim).astype(np.float32)
            for _ in range(4):
                img_id = f"ISIC_{img_counter:06d}"
                img_counter += 1
                vec = class_prototypes[cls_idx] + les_sig + rng.normal(0.0, 0.08, size=emb_dim).astype(np.float32)
                embeddings_all.append(vec)
                rows.append(
                    {
                        "image": img_id,
                        "label": cls_name,
                        "split": "train",
                        "image_path": f"images/train/{cls_name}/{img_id}.jpg",
                        "mask_path": f"masks/train/{cls_name}/{img_id}.png",
                        "lesion_id": les_id,
                        "age_approx": 55.0,
                        "sex": "male",
                        "anatom_site_general": "anterior torso",
                    }
                )
        for _ in range(2):
            img_id = f"ISIC_{img_counter:06d}"
            img_counter += 1
            vec = class_prototypes[cls_idx] + rng.normal(0.0, 1.0, size=emb_dim).astype(np.float32)
            embeddings_all.append(vec)
            rows.append(
                {
                    "image": img_id,
                    "label": cls_name,
                    "split": "train",
                    "image_path": f"images/train/{cls_name}/{img_id}.jpg",
                    "mask_path": f"masks/train/{cls_name}/{img_id}.png",
                    "lesion_id": np.nan,
                    "age_approx": 45.0,
                    "sex": "female",
                    "anatom_site_general": "lower extremity",
                }
            )

        # Val and Test: 2 distinct lesions per split (2 images each = 4) + 1 missing-lesion singleton = 5 per class.
        for split_name in ("val", "test"):
            for les_idx in range(2):
                les_id = f"HAM_{split_name}_{cls_name}_{les_idx:03d}"
                les_sig = rng.normal(0.0, 2.2, size=emb_dim).astype(np.float32)
                for _ in range(2):
                    img_id = f"ISIC_{img_counter:06d}"
                    img_counter += 1
                    vec = class_prototypes[cls_idx] + les_sig + rng.normal(0.0, 0.08, size=emb_dim).astype(np.float32)
                    embeddings_all.append(vec)
                    rows.append(
                        {
                            "image": img_id,
                            "label": cls_name,
                            "split": split_name,
                            "image_path": f"images/{split_name}/{cls_name}/{img_id}.jpg",
                            "mask_path": f"masks/{split_name}/{cls_name}/{img_id}.png",
                            "lesion_id": les_id,
                            "age_approx": 65.0,
                            "sex": "male",
                            "anatom_site_general": "head/neck",
                        }
                    )
            img_id = f"ISIC_{img_counter:06d}"
            img_counter += 1
            vec = class_prototypes[cls_idx] + rng.normal(0.0, 1.0, size=emb_dim).astype(np.float32)
            embeddings_all.append(vec)
            rows.append(
                {
                    "image": img_id,
                    "label": cls_name,
                    "split": split_name,
                    "image_path": f"images/{split_name}/{cls_name}/{img_id}.jpg",
                    "mask_path": f"masks/{split_name}/{cls_name}/{img_id}.png",
                    "lesion_id": np.nan,
                    "age_approx": 50.0,
                    "sex": "female",
                    "anatom_site_general": "palms/soles",
                }
            )

    df = pd.DataFrame(rows, columns=list(LABELS_COLUMNS))
    emb_matrix = np.vstack(embeddings_all).astype(np.float32)
    split_embeddings: dict[str, np.ndarray] = {}
    for split_name in ("train", "val", "test"):
        mask = (df["split"] == split_name).to_numpy()
        split_embeddings[split_name] = emb_matrix[mask]
    return df, split_embeddings


def _write_h2_embeddings(
    emb_dir: Path,
    df: pd.DataFrame,
    split_embeddings: dict[str, np.ndarray],
    *,
    backbone_name: str = "mobilenetv3_large_100",
) -> None:
    for split_name in ("train", "val", "test"):
        sub = df.loc[df["split"] == split_name]
        save_h2_npz(
            emb_dir / f"{backbone_name}_{split_name}.npz",
            embeddings=split_embeddings[split_name],
            image_ids=sub["image"].to_numpy(dtype=str),
            labels=sub["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64),
        )


def test_build_leaky_image_split_preserves_counts_and_stratification() -> None:
    df, _ = _make_clustered_multilesion_dataset(seed=42)
    leaky_a = build_leaky_image_split(df, expected_splits=None, seed=42)
    leaky_b = build_leaky_image_split(df, expected_splits=None, seed=42)

    assert leaky_a["split"].equals(leaky_b["split"])
    assert leaky_a["LEAKY_CONTROL_split"].equals(leaky_a["split"])
    assert leaky_a["LEAKY_CONTROL_original_split"].equals(df["split"])

    assert leaky_a["split"].value_counts().to_dict() == df["split"].value_counts().to_dict()
    for split_name in ("train", "val", "test"):
        orig_counts = df.loc[df["split"] == split_name, "label"].value_counts()
        leaky_counts = leaky_a.loc[leaky_a["split"] == split_name, "label"].value_counts()
        for cls_name in CLASS_NAMES:
            assert abs(int(leaky_counts.get(cls_name, 0)) - int(orig_counts.get(cls_name, 0))) <= 1


def test_build_leaky_image_split_rejects_placeholder_lesion_id() -> None:
    df, _ = _make_clustered_multilesion_dataset(seed=42)
    df.loc[0, "lesion_id"] = "unknown"
    with pytest.raises(LeakageAuditError, match="Forbidden placeholder"):
        build_leaky_image_split(df, expected_splits=None, seed=42)


def test_identify_test_train_siblings_ignores_missing_lesion_ids() -> None:
    leaky_df = pd.DataFrame(
        {
            "image": [f"ISIC_{i}" for i in range(13)],
            "split": ["train"] * 6 + ["test"] * 7,
            "lesion_id": [
                "LES_A",
                "LES_B",
                np.nan,
                None,
                "",
                "   ",
                "LES_A",
                "LES_ONLY_TEST",
                np.nan,
                None,
                "",
                "  ",
                "LES_B",
            ],
        }
    )
    has_sibling, overlap_count = identify_test_train_siblings(leaky_df)
    assert has_sibling.tolist() == [True, False, False, False, False, False, True]
    assert overlap_count == 2

    bad_df = leaky_df.copy()
    bad_df.loc[2, "lesion_id"] = "unknown"
    with pytest.raises(LeakageAuditError, match="Forbidden placeholder"):
        identify_test_train_siblings(bad_df)


def test_run_leaky_control_frozen_lr_prefixes_sibling_breakdown_and_train_only_scaler(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df, split_embs = _make_clustered_multilesion_dataset(seed=42)
    emb_dir = tmp_path / "embeddings"
    _write_h2_embeddings(emb_dir, df, split_embs, backbone_name="mobilenetv3_large_100")

    fitted_row_counts: list[int] = []
    orig_fit = StandardScaler.fit

    def _spy_fit(self: StandardScaler, X: Any, y: Any = None, sample_weight: Any = None) -> StandardScaler:
        fitted_row_counts.append(int(np.asarray(X).shape[0]))
        return orig_fit(self, X, y=y, sample_weight=sample_weight)

    monkeypatch.setattr(StandardScaler, "fit", _spy_fit)

    result = run_leaky_image_split_control(
        df,
        model_family="frozen_lr",
        backbone_name="mobilenetv3_large_100",
        embeddings_dir=emb_dir,
        embedding_norm="l2_standard",
        lr_c=1.0,
        lr_max_iter=300,
        expected_splits=None,
        seed=42,
    )

    # StandardScaler.fit must be called twice (clean train + leaky train), never on all N rows.
    n_train = int((df["split"] == "train").sum())
    assert fitted_row_counts == [n_train, n_train]
    assert n_train < len(df)

    assert result.experiment_id.startswith(LEAKY_CONTROL_PREFIX)
    assert result.leaky_split_strategy.startswith(LEAKY_CONTROL_PREFIX)
    assert result.leaky_test_sibling_count > 0
    assert result.leaky_test_non_sibling_count > 0
    assert result.leaky_test_sibling_count + result.leaky_test_non_sibling_count == result.n_test
    assert np.isclose(
        result.leaky_test_sibling_rate_pct,
        100.0 * result.leaky_test_sibling_count / result.n_test,
    )
    assert result.leaky_test_sibling_bal_acc > result.leaky_test_non_sibling_bal_acc
    assert result.leaky_bal_acc_delta > 0.0
    assert np.isclose(
        result.leaky_sibling_vs_non_sibling_bal_acc_gap,
        result.leaky_test_sibling_bal_acc - result.leaky_test_non_sibling_bal_acc,
    )

    record = result.to_record()
    assert tuple(record.keys()) == LEAKY_CONTROL_COLUMNS
    leaky_keys = [k for k in record if "leaky" in k.lower() or "sibling" in k.lower() or "overlap" in k.lower()]
    assert all(k.startswith(LEAKY_CONTROL_PREFIX) for k in leaky_keys)


def test_leaky_control_cli_writes_csv_and_append_upserts(tmp_path: Path) -> None:
    df, split_embs = _make_clustered_multilesion_dataset(seed=7)
    labels_path = tmp_path / "labels.csv"
    df.to_csv(labels_path, index=False)

    emb_dir = tmp_path / "embeddings"
    _write_h2_embeddings(emb_dir, df, split_embs, backbone_name="mobilenetv3_large_100")
    _write_h2_embeddings(emb_dir, df, split_embs, backbone_name="efficientnet_b0")

    out_csv = tmp_path / "leakage_comparison.csv"
    rc1 = leaky_control_main(
        [
            "--labels-csv",
            str(labels_path),
            "--embeddings-dir",
            str(emb_dir),
            "--models",
            "frozen_lr",
            "--backbones",
            "mobilenetv3_large_100",
            "--output-csv",
            str(out_csv),
            "--allow-custom-splits",
        ]
    )
    assert rc1 == 0
    df1 = pd.read_csv(out_csv)
    assert len(df1) == 1
    assert tuple(df1.columns) == LEAKY_CONTROL_COLUMNS
    assert df1.loc[0, "experiment_id"] == "LEAKY_CONTROL_frozen_lr_mobilenetv3_large_100"

    rc2 = leaky_control_main(
        [
            "--labels-csv",
            str(labels_path),
            "--embeddings-dir",
            str(emb_dir),
            "--models",
            "frozen_lr",
            "--backbones",
            "efficientnet_b0",
            "--output-csv",
            str(out_csv),
            "--append",
            "--allow-custom-splits",
        ]
    )
    assert rc2 == 0
    df2 = pd.read_csv(out_csv)
    assert len(df2) == 2

    # Re-running with --append for an existing experiment_id must upsert instead of duplicating rows.
    rc3 = leaky_control_main(
        [
            "--labels-csv",
            str(labels_path),
            "--embeddings-dir",
            str(emb_dir),
            "--models",
            "frozen_lr",
            "--backbones",
            "efficientnet_b0",
            "--output-csv",
            str(out_csv),
            "--append",
            "--allow-custom-splits",
        ]
    )
    assert rc3 == 0
    df3 = pd.read_csv(out_csv)
    assert len(df3) == 2


def test_efficientnet_leaky_control_configs_and_isolated_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt_dir = tmp_path / "models"
    eff_cfg = LeakyEfficientNetConfig(
        backbone_name="efficientnet_b0",
        stage1_epochs=1,
        stage2_epochs=2,
        batch_size=8,
        pretrained=False,
        checkpoint_dir=ckpt_dir,
        seed=42,
    )
    clean_cfg, leaky_cfg = build_leaky_efficientnet_train_configs(eff_cfg)

    assert clean_cfg.run_id.startswith(LEAKY_CONTROL_PREFIX)
    assert leaky_cfg.run_id.startswith(LEAKY_CONTROL_PREFIX)
    assert clean_cfg.checkpoint_path is not None
    assert leaky_cfg.checkpoint_path is not None
    assert clean_cfg.checkpoint_path.name.startswith(LEAKY_CONTROL_PREFIX)
    assert leaky_cfg.checkpoint_path.name.startswith(LEAKY_CONTROL_PREFIX)
    assert clean_cfg.stage1_epochs == leaky_cfg.stage1_epochs == 1
    assert clean_cfg.stage2_epochs == leaky_cfg.stage2_epochs == 2
    assert clean_cfg.lr_backbone == leaky_cfg.lr_backbone
    assert clean_cfg.imbalance_strategy == leaky_cfg.imbalance_strategy
    assert not clean_cfg.use_metadata and not leaky_cfg.use_metadata

    ckpt_path = build_leaky_control_checkpoint_path("efficientnet_b0", ckpt_dir, tag="custom")
    assert ckpt_path.name == f"{LEAKY_CONTROL_PREFIX}custom_efficientnet_b0.pt"

    df, _ = _make_clustered_multilesion_dataset(seed=42)
    logged_flags: list[bool] = []
    predict_calls: list[tuple[str, bool, bool]] = []

    def _fake_train(
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        config: Any,
        *,
        raw_dir: Path,
        device: Any,
        log_to_csv: bool = True,
    ) -> TrainSummary:
        _ = (train_df, val_df, raw_dir, device)
        logged_flags.append(bool(log_to_csv))
        assert config.checkpoint_path is not None
        config.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        config.checkpoint_path.write_bytes(b"stub")
        return TrainSummary(
            run_id=config.run_id,
            backbone_name=config.backbone_name,
            best_epoch=1,
            best_val_bal_acc=0.6,
            best_val_macro_f1=0.55,
            best_val_mel_recall=0.5,
            best_val_malignant_auc=0.85,
            best_val_accuracy=0.65,
            train_time_min=0.01,
            checkpoint_path=config.checkpoint_path,
            history=(
                EpochMetrics(
                    epoch=1,
                    stage=1,
                    train_loss=1.0,
                    val_loss=0.9,
                    val_bal_acc=0.6,
                    val_macro_f1=0.55,
                    val_mel_recall=0.5,
                    val_malignant_auc=0.85,
                    val_accuracy=0.65,
                ),
            ),
        )

    def _fake_predict(
        checkpoint_path: Path,
        split_df: pd.DataFrame,
        *,
        split: str = "val",
        allow_test_split: bool = False,
        use_tta: bool = True,
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        _ = kwargs
        predict_calls.append((split, allow_test_split, use_tta))
        y_arr = split_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
        logits = np.zeros((len(split_df), NUM_CLASSES), dtype=np.float32)
        if "leaky" in checkpoint_path.name and split == "test":
            logits[np.arange(len(y_arr)), y_arr] = 2.5
        else:
            logits[:, 1] = 0.8
        ids = split_df["image"].to_numpy(dtype=str)
        return logits, ids, y_arr, {"backbone_name": "efficientnet_b0"}

    monkeypatch.setattr(leaky_control_mod, "train_two_stage_visual_model", _fake_train)
    monkeypatch.setattr(leaky_control_mod, "predict_checkpoint_logits", _fake_predict)

    result = run_leaky_image_split_control(
        df,
        model_family="efficientnet_b0",
        backbone_name="efficientnet_b0",
        raw_dir=tmp_path / "raw",
        efficientnet_config=eff_cfg,
        expected_splits=None,
        device="cpu",
        seed=42,
    )

    assert logged_flags == [False, False]
    assert predict_calls == [
        ("val", False, False),
        ("test", True, False),
        ("val", False, False),
        ("test", True, False),
    ]
    assert result.experiment_id == "LEAKY_CONTROL_efficientnet_b0_efficientnet_b0"
    assert LEAKY_CONTROL_PREFIX in result.leaky_checkpoint
    assert result.leaky_bal_acc_delta > 0.0


def test_leaky_efficientnet_config_to_params_dict_logs_loss_params() -> None:
    default_params = LeakyEfficientNetConfig().to_params_dict()
    assert default_params["effective_beta"] == pytest.approx(0.999)
    assert default_params["focal_gamma"] == pytest.approx(2.0)

    effective_cfg = LeakyEfficientNetConfig(
        imbalance_strategy="effective_num_ce",
        effective_beta=0.9999,
        focal_gamma=1.5,
    )
    effective_params = effective_cfg.to_params_dict()
    assert effective_params["effective_beta"] == pytest.approx(0.9999)
    assert effective_params["focal_gamma"] == pytest.approx(1.5)

    focal_cfg = LeakyEfficientNetConfig(
        imbalance_strategy="focal_loss",
        effective_beta=0.995,
        focal_gamma=3.0,
    )
    focal_params = focal_cfg.to_params_dict()
    assert focal_params["effective_beta"] == pytest.approx(0.995)
    assert focal_params["focal_gamma"] == pytest.approx(3.0)


def test_app_and_main_eval_do_not_import_leaky_control() -> None:
    targets = list((PROJECT_ROOT / "app").glob("*.py")) + [
        PROJECT_ROOT / "src" / "evaluation" / "__init__.py",
        PROJECT_ROOT / "src" / "evaluation" / "bootstrap.py",
        PROJECT_ROOT / "src" / "evaluation" / "calibration.py",
        PROJECT_ROOT / "src" / "evaluation" / "evaluate_test.py",
        PROJECT_ROOT / "src" / "evaluation" / "gradcam.py",
        PROJECT_ROOT / "src" / "evaluation" / "metrics.py",
        PROJECT_ROOT / "src" / "evaluation" / "ood.py",
        PROJECT_ROOT / "src" / "evaluation" / "slice_audit.py",
        PROJECT_ROOT / "src" / "evaluation" / "thresholding.py",
    ]
    for file_path in targets:
        if file_path.is_file():
            content = file_path.read_text(encoding="utf-8")
            assert "leaky_control" not in content
            assert LEAKY_CONTROL_PREFIX not in content


def test_sp9_gpu_script_builds_exact_argv_and_blocks_cpu_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util

    script_path = PROJECT_ROOT / "scripts" / "run_sp9_leaky_efficientnet_gpu.py"
    assert script_path.is_file()
    spec = importlib.util.spec_from_file_location("run_sp9_leaky_efficientnet_gpu", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    argv = mod.build_sp9_efficientnet_argv(
        labels_csv=tmp_path / "labels.csv",
        raw_dir=tmp_path / "raw",
        checkpoint_dir=tmp_path / "models",
        output_csv=tmp_path / "leakage_comparison.csv",
    )
    expected_pairs = [
        ("--models", "efficientnet_b0"),
        ("--imbalance-strategy", "weighted_sampler"),
        ("--sampler-power", "0.5"),
        ("--aug-level", "medium"),
        ("--stage1-epochs", "2"),
        ("--stage2-epochs", "6"),
        ("--batch-size", "32"),
        ("--lr-stage1", "1e-3"),
        ("--lr-backbone", "1e-4"),
        ("--lr-head", "5e-4"),
        ("--num-workers", "2"),
        ("--device", "cuda"),
        ("--seed", "42"),
    ]
    for flag, val in expected_pairs:
        idx = argv.index(flag)
        assert argv[idx + 1] == val
    assert "--append" in argv

    monkeypatch.setattr(mod.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA GPU is not available"):
        mod.main(["--output-csv", str(tmp_path / "leakage_comparison.csv")])


def _load_sp9_gpu_script_module(module_name: str = "run_sp9_leaky_efficientnet_gpu_mod") -> Any:
    import importlib.util

    script_path = PROJECT_ROOT / "scripts" / "run_sp9_leaky_efficientnet_gpu.py"
    assert script_path.is_file()
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_sp9_rows() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    row_1: dict[str, Any] = {
        "experiment_id": "LEAKY_CONTROL_frozen_lr_mobilenetv3_large_100",
        "model_family": "frozen_lr",
        "backbone": "mobilenetv3_large_100",
        "hyperparams": "{}",
        "seed": 42,
        "n_total_images": 25331,
        "n_train": 20308,
        "n_val": 2448,
        "n_test": 2575,
        "clean_val_bal_acc": 0.49,
        "clean_val_macro_f1": 0.37,
        "clean_test_bal_acc": 0.45,
        "clean_test_macro_f1": 0.34,
        "clean_test_accuracy": 0.52,
        "clean_test_mel_recall": 0.53,
        "clean_test_malignant_roc_auc": 0.84,
        "LEAKY_CONTROL_split_strategy": "LEAKY_CONTROL_image_stratified_split",
        "LEAKY_CONTROL_val_bal_acc": 0.53,
        "LEAKY_CONTROL_val_macro_f1": 0.39,
        "LEAKY_CONTROL_test_bal_acc": 0.52,
        "LEAKY_CONTROL_test_macro_f1": 0.38,
        "LEAKY_CONTROL_test_accuracy": 0.54,
        "LEAKY_CONTROL_test_mel_recall": 0.47,
        "LEAKY_CONTROL_test_malignant_roc_auc": 0.84,
        "LEAKY_CONTROL_bal_acc_delta": 0.07,
        "LEAKY_CONTROL_macro_f1_delta": 0.04,
        "LEAKY_CONTROL_accuracy_delta": 0.02,
        "LEAKY_CONTROL_mel_recall_delta": -0.06,
        "LEAKY_CONTROL_overlapping_lesion_count": 1342,
        "LEAKY_CONTROL_test_sibling_count": 1568,
        "LEAKY_CONTROL_test_non_sibling_count": 1007,
        "LEAKY_CONTROL_test_sibling_rate": 0.608932,
        "LEAKY_CONTROL_test_sibling_rate_pct": 60.89,
        "LEAKY_CONTROL_test_sibling_bal_acc": 0.52,
        "LEAKY_CONTROL_test_sibling_macro_f1": 0.38,
        "LEAKY_CONTROL_test_non_sibling_bal_acc": 0.47,
        "LEAKY_CONTROL_test_non_sibling_macro_f1": 0.32,
        "LEAKY_CONTROL_sibling_vs_non_sibling_bal_acc_gap": 0.05,
        "LEAKY_CONTROL_checkpoint": "in_memory_sklearn_pipeline",
        "runtime_sec": 8.0,
        "notes": "synthetic",
    }
    row_2 = dict(row_1, experiment_id="LEAKY_CONTROL_frozen_lr_efficientnet_b0", backbone="efficientnet_b0")
    row_3 = dict(
        row_1,
        experiment_id="LEAKY_CONTROL_efficientnet_b0_efficientnet_b0",
        model_family="efficientnet_b0",
        backbone="efficientnet_b0",
        LEAKY_CONTROL_checkpoint="models/LEAKY_CONTROL_leaky_image_split_efficientnet_b0.pt",
    )
    return row_1, row_2, row_3


def test_sp9_gpu_script_verifies_three_row_schema_and_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_sp9_gpu_script_module("run_sp9_leaky_efficientnet_gpu_schema")
    base_row, row_2, row_3 = _make_sp9_rows()

    csv_path = tmp_path / "leakage_comparison.csv"
    # Missing third row must fail verification.
    pd.DataFrame([base_row, row_2], columns=list(LEAKY_CONTROL_COLUMNS)).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="Expected exactly 3 SP 9 rows"):
        mod.verify_sp9_leakage_comparison_csv(csv_path)

    # Full 3-row write goes to the staged --output-csv temp path, then replaces csv_path atomically.
    captured_argv: list[list[str]] = []

    def _fake_leaky_main(cli_argv: list[str]) -> int:
        captured_argv.append(list(cli_argv))
        staged_csv = Path(cli_argv[cli_argv.index("--output-csv") + 1])
        assert staged_csv != csv_path
        pd.DataFrame([base_row, row_2, row_3], columns=list(LEAKY_CONTROL_COLUMNS)).to_csv(staged_csv, index=False)
        return 0

    monkeypatch.setattr(mod.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(mod, "leaky_control_main", _fake_leaky_main)
    rc = mod.main(["--allow-cpu", "--output-csv", str(csv_path)])
    assert rc == 0
    assert len(captured_argv) == 1
    assert captured_argv[0][captured_argv[0].index("--device") + 1] == "cpu"
    assert len(pd.read_csv(csv_path)) == 3
    assert list(tmp_path.glob("*.tmp.csv")) == []


def test_sp9_gpu_script_rejects_missing_baseline_csv_before_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_sp9_gpu_script_module("run_sp9_leaky_efficientnet_gpu_missing")
    missing_csv = tmp_path / "nonexistent_leakage_comparison.csv"
    calls: list[list[str]] = []

    def _fail_if_called(cli_argv: list[str]) -> int:
        calls.append(list(cli_argv))
        return 0

    monkeypatch.setattr(mod.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(mod, "leaky_control_main", _fail_if_called)
    with pytest.raises(FileNotFoundError, match="Missing baseline leakage comparison CSV"):
        mod.main(["--allow-cpu", "--output-csv", str(missing_csv)])
    assert calls == []
    assert not missing_csv.exists()


@pytest.mark.parametrize(
    ("case_name", "cli_extra", "row2_override", "error_match"),
    [
        ("disagreeing_seed", [], {"seed": 43}, "Column 'seed' must match"),
        (
            "disagreeing_splits",
            [],
            {"n_train": 20307, "n_val": 2449},
            "must match across all rows",
        ),
        ("seed_cli_mismatch", ["--seed", "43"], {}, "Seed mismatch"),
        (
            "wrong_split_counts",
            [],
            None,
            "Split count mismatch",
        ),
        ("fractional_seed", [], {"seed": 42.5}, "must be an integer"),
    ],
)
def test_sp9_gpu_script_preflight_rejects_mismatched_baselines_before_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_name: str,
    cli_extra: list[str],
    row2_override: dict[str, Any] | None,
    error_match: str,
) -> None:
    mod = _load_sp9_gpu_script_module(f"run_sp9_leaky_efficientnet_gpu_pre_{case_name}")
    row_1, row_2, _ = _make_sp9_rows()
    if row2_override is None:
        row_1 = dict(
            row_1,
            n_total_images=100,
            n_train=70,
            n_val=15,
            n_test=15,
            LEAKY_CONTROL_test_sibling_count=9,
            LEAKY_CONTROL_test_non_sibling_count=6,
        )
        row_2 = dict(
            row_2,
            n_total_images=100,
            n_train=70,
            n_val=15,
            n_test=15,
            LEAKY_CONTROL_test_sibling_count=9,
            LEAKY_CONTROL_test_non_sibling_count=6,
        )
    else:
        row_2 = dict(row_2, **row2_override)

    csv_path = tmp_path / "leakage_comparison.csv"
    pd.DataFrame([row_1, row_2], columns=list(LEAKY_CONTROL_COLUMNS)).to_csv(csv_path, index=False)
    original_bytes = csv_path.read_bytes()
    calls: list[list[str]] = []

    def _fail_if_called(cli_argv: list[str]) -> int:
        calls.append(list(cli_argv))
        return 0

    monkeypatch.setattr(mod.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(mod, "leaky_control_main", _fail_if_called)
    with pytest.raises(ValueError, match=error_match):
        mod.main(["--allow-cpu", "--output-csv", str(csv_path), *cli_extra])
    assert calls == []
    assert csv_path.read_bytes() == original_bytes
    assert list(tmp_path.glob("*.tmp.csv")) == []


@pytest.mark.parametrize(
    ("case_name", "row3_override", "error_match"),
    [
        (
            "mismatched_seed_and_siblings",
            {
                "seed": 43,
                "LEAKY_CONTROL_test_sibling_count": 1549,
                "LEAKY_CONTROL_test_non_sibling_count": 1026,
            },
            "Column 'seed' must match",
        ),
        (
            "mismatched_siblings_same_seed",
            {
                "LEAKY_CONTROL_test_sibling_count": 1549,
                "LEAKY_CONTROL_test_non_sibling_count": 1026,
            },
            "LEAKY_CONTROL_test_sibling_count",
        ),
        (
            "mismatched_overlap_same_seed",
            {"LEAKY_CONTROL_overlapping_lesion_count": 1300},
            "LEAKY_CONTROL_overlapping_lesion_count",
        ),
        (
            "fractional_sibling_count",
            {"LEAKY_CONTROL_test_sibling_count": 1568.5},
            "must be an integer",
        ),
    ],
)
def test_sp9_gpu_script_postrun_rejects_mismatched_third_row_without_mutating_csv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_name: str,
    row3_override: dict[str, Any],
    error_match: str,
) -> None:
    mod = _load_sp9_gpu_script_module(f"run_sp9_leaky_efficientnet_gpu_post_{case_name}")
    row_1, row_2, row_3 = _make_sp9_rows()
    stale_row_3 = dict(row_3, seed=43, notes="stale")
    bad_row_3 = dict(row_3, **row3_override)

    csv_path = tmp_path / "leakage_comparison.csv"
    pd.DataFrame([row_1, row_2, stale_row_3], columns=list(LEAKY_CONTROL_COLUMNS)).to_csv(csv_path, index=False)
    original_bytes = csv_path.read_bytes()

    def _fake_leaky_main(cli_argv: list[str]) -> int:
        staged_csv = Path(cli_argv[cli_argv.index("--output-csv") + 1])
        pd.DataFrame([row_1, row_2, bad_row_3], columns=list(LEAKY_CONTROL_COLUMNS)).to_csv(staged_csv, index=False)
        return 0

    monkeypatch.setattr(mod.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(mod, "leaky_control_main", _fake_leaky_main)
    with pytest.raises(ValueError, match=error_match):
        mod.main(["--allow-cpu", "--seed", "42", "--output-csv", str(csv_path)])
    assert csv_path.read_bytes() == original_bytes
    assert list(tmp_path.glob("*.tmp.csv")) == []


def test_sp9_gpu_script_replaces_stale_mismatched_efficientnet_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_sp9_gpu_script_module("run_sp9_leaky_efficientnet_gpu_replace_stale")
    row_1, row_2, row_3 = _make_sp9_rows()
    stale_row_3 = dict(
        row_3,
        seed=43,
        LEAKY_CONTROL_test_sibling_count=1549,
        LEAKY_CONTROL_test_non_sibling_count=1026,
        notes="stale_seed_43",
    )
    csv_path = tmp_path / "leakage_comparison.csv"
    pd.DataFrame([row_1, row_2, stale_row_3], columns=list(LEAKY_CONTROL_COLUMNS)).to_csv(csv_path, index=False)

    def _fake_leaky_main(cli_argv: list[str]) -> int:
        staged_csv = Path(cli_argv[cli_argv.index("--output-csv") + 1])
        pd.DataFrame([row_1, row_2, dict(row_3, notes="fresh_seed_42")], columns=list(LEAKY_CONTROL_COLUMNS)).to_csv(
            staged_csv, index=False
        )
        return 0

    monkeypatch.setattr(mod.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(mod, "leaky_control_main", _fake_leaky_main)
    rc = mod.main(["--allow-cpu", "--seed", "42", "--output-csv", str(csv_path)])
    assert rc == 0
    updated_df = pd.read_csv(csv_path)
    assert len(updated_df) == 3
    assert updated_df["seed"].astype(int).tolist() == [42, 42, 42]
    assert updated_df["LEAKY_CONTROL_test_sibling_count"].astype(int).tolist() == [1568, 1568, 1568]
    assert updated_df.loc[2, "notes"] == "fresh_seed_42"
    assert list(tmp_path.glob("*.tmp.csv")) == []

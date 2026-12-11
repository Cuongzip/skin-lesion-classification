"""Offline tests for W2.1 validation baselines, H2 verification, and anti-leakage locks."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer

from src import config
from src.data.leakage_check import LeakageAuditError
from src.features.extract_embeddings import save_h2_npz
from src.models.baselines import (
    EmbeddingNorm,
    load_split_h2_embeddings,
    run_all_baselines,
    run_dummy_baseline,
    run_frozen_embedding_lr_baseline,
    run_metadata_lightgbm_baseline,
)
from src.models.baselines import main as baselines_main


def _build_synthetic_baseline_dataset(
    tmp_path: Path,
    *,
    backbone: str = "mobilenetv3_large_100",
    emb_dim: int = 16,
    seed: int = 42,
) -> tuple[pd.DataFrame, Path]:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    img_counter = 0

    sites = ["anterior torso", "head/neck", "lower extremity", "upper extremity", "palms/soles", None]
    sexes = ["male", "female", None]

    # Build 8 classes in train (NV majority), val, and test with disjoint clusters and singleton NaNs.
    for cls_idx, cls_name in enumerate(config.CLASS_NAMES):
        n_train = 24 if cls_name == "NV" else 12
        for item_idx in range(n_train):
            img_counter += 1
            lesion_id: object = np.nan if item_idx % 4 == 3 else f"HAM_TR_{cls_idx}_{item_idx // 2}"
            rows.append(
                {
                    "image": f"ISIC_{img_counter:06d}",
                    "label": cls_name,
                    "split": "train",
                    "image_path": f"images/train/{cls_name}/ISIC_{img_counter:06d}.jpg",
                    "mask_path": f"masks/train/{cls_name}/ISIC_{img_counter:06d}.png",
                    "lesion_id": lesion_id,
                    "age_approx": 25.0 + 7.0 * cls_idx if item_idx % 4 != 3 else np.nan,
                    "sex": sexes[(cls_idx + item_idx) % len(sexes)],
                    "anatom_site_general": sites[(cls_idx + item_idx) % len(sites)],
                }
            )

        for split_name in ("val", "test"):
            n_split = 8 if cls_name == "NV" else 3
            for item_idx in range(n_split):
                img_counter += 1
                lesion_id = np.nan if item_idx % 3 == 2 else f"BCN_{split_name}_{cls_idx}_{item_idx}"
                rows.append(
                    {
                        "image": f"ISIC_{img_counter:06d}",
                        "label": cls_name,
                        "split": split_name,
                        "image_path": f"images/{split_name}/{cls_name}/ISIC_{img_counter:06d}.jpg",
                        "mask_path": f"masks/{split_name}/{cls_name}/ISIC_{img_counter:06d}.png",
                        "lesion_id": lesion_id,
                        "age_approx": 25.0 + 7.0 * cls_idx if item_idx % 3 != 2 else np.nan,
                        "sex": sexes[(cls_idx + item_idx) % len(sexes)],
                        "anatom_site_general": sites[(cls_idx + item_idx) % len(sites)],
                    }
                )

    labels_df = pd.DataFrame(rows, columns=list(config.LABELS_COLUMNS))
    emb_dir = tmp_path / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)

    # Create informative class-centroid embeddings for train and val only.
    centroids = np.eye(config.NUM_CLASSES, emb_dim, dtype=np.float32) * 3.0
    for split_name in ("train", "val"):
        split_df = labels_df.loc[labels_df["split"] == split_name].reset_index(drop=True)
        y_split = split_df["label"].map(config.CLASS_TO_IDX).to_numpy(dtype=np.int64)
        noise = rng.normal(loc=0.0, scale=0.4, size=(len(split_df), emb_dim)).astype(np.float32)
        embs = (centroids[y_split] + noise + 0.05).astype(np.float32)
        save_h2_npz(
            emb_dir / f"{backbone}_{split_name}.npz",
            embeddings=embs,
            image_ids=split_df["image"].to_numpy(dtype=str),
            labels=y_split,
        )

    return labels_df, emb_dir


def test_dummy_and_metadata_lgbm_and_frozen_lr_baselines_on_val(tmp_path: Path) -> None:
    labels_df, emb_dir = _build_synthetic_baseline_dataset(tmp_path)

    dummy_res = run_dummy_baseline(labels_df, expected_splits=None, seed=42)
    assert dummy_res.val_balanced_accuracy == pytest.approx(0.125)
    assert dummy_res.val_mel_recall == pytest.approx(0.0)
    assert dummy_res.val_probabilities.shape == (int((labels_df["split"] == "val").sum()), config.NUM_CLASSES)
    np.testing.assert_allclose(dummy_res.val_probabilities.sum(axis=1), 1.0, atol=1e-6)

    small_lgbm_grid = [
        {"learning_rate": 0.05, "max_depth": 3, "num_leaves": 8, "min_child_samples": 2, "n_estimators": 20},
        {"learning_rate": 0.10, "max_depth": 4, "num_leaves": 12, "min_child_samples": 2, "n_estimators": 25},
    ]
    lgbm_res = run_metadata_lightgbm_baseline(
        labels_df,
        param_grid=small_lgbm_grid,
        cv_splits=3,
        expected_splits=None,
        seed=42,
    )
    assert 0.0 <= lgbm_res.val_balanced_accuracy <= 1.0
    assert 0.0 <= lgbm_res.val_macro_f1 <= 1.0
    assert np.isfinite(lgbm_res.val_mel_roc_auc)
    assert np.isfinite(lgbm_res.val_malignant_roc_auc)
    np.testing.assert_allclose(lgbm_res.val_probabilities.sum(axis=1), 1.0, atol=1e-6)

    # Alias 'mobilenetv3_large' must resolve cleanly to canonical 'mobilenetv3_large_100'.
    img_res = run_frozen_embedding_lr_baseline(
        labels_df,
        backbone_name="mobilenetv3_large",
        embeddings_dir=emb_dir,
        include_metadata=False,
        c_grid=(0.1, 1.0),
        cv_splits=3,
        expected_splits=None,
        seed=42,
    )
    assert img_res.backbone == "mobilenetv3_large_100"
    assert img_res.val_balanced_accuracy > dummy_res.val_balanced_accuracy
    np.testing.assert_allclose(img_res.val_probabilities.sum(axis=1), 1.0, atol=1e-6)

    mm_res = run_frozen_embedding_lr_baseline(
        labels_df,
        backbone_name="mobilenetv3_large",
        embeddings_dir=emb_dir,
        include_metadata=True,
        c_grid=(0.1, 1.0),
        cv_splits=3,
        expected_splits=None,
        seed=42,
    )
    assert mm_res.val_balanced_accuracy > dummy_res.val_balanced_accuracy
    assert mm_res.preprocessor is not None


def test_run_all_baselines_cli_and_reproducibility(tmp_path: Path) -> None:
    labels_df, emb_dir = _build_synthetic_baseline_dataset(tmp_path)
    labels_csv = tmp_path / "labels.csv"
    labels_df.to_csv(labels_csv, index=False)

    small_lgbm_grid = [
        {"learning_rate": 0.05, "max_depth": 3, "num_leaves": 8, "min_child_samples": 2, "n_estimators": 20},
    ]
    res_a, df_a = run_all_baselines(
        labels_df,
        backbone_name="mobilenetv3_large_100",
        embeddings_dir=emb_dir,
        c_grid=(0.1, 1.0),
        lgbm_param_grid=small_lgbm_grid,
        cv_splits=3,
        expected_splits=None,
        seed=42,
    )
    res_b, df_b = run_all_baselines(
        labels_df,
        backbone_name="mobilenetv3_large_100",
        embeddings_dir=emb_dir,
        c_grid=(0.1, 1.0),
        lgbm_param_grid=small_lgbm_grid,
        cv_splits=3,
        expected_splits=None,
        seed=42,
    )
    assert len(res_a) == 4
    assert list(df_a["model_name"]) == [
        "dummy_most_frequent",
        "metadata_lightgbm",
        "frozen_embedding_lr",
        "frozen_embedding_metadata_lr",
    ]
    for item_a, item_b in zip(res_a, res_b, strict=True):
        np.testing.assert_allclose(item_a.val_probabilities, item_b.val_probabilities, rtol=0.0, atol=1e-7)
        assert item_a.val_balanced_accuracy == pytest.approx(item_b.val_balanced_accuracy)
    assert df_a.drop(columns=["train_time_sec"]).equals(df_b.drop(columns=["train_time_sec"]))

    out_csv = tmp_path / "reports" / "val_baselines.csv"
    prep_path = tmp_path / "models" / "metadata_preprocessor.joblib"
    exit_code = baselines_main(
        [
            "--labels-csv",
            str(labels_csv),
            "--embeddings-dir",
            str(emb_dir),
            "--cv-splits",
            "3",
            "--allow-custom-splits",
            "--save-preprocessor",
            str(prep_path),
            "--output-csv",
            str(out_csv),
        ]
    )
    assert exit_code == 0
    assert out_csv.is_file()
    assert prep_path.is_file()


def test_h2_alignment_errors_test_lock_and_cross_split_leakage(tmp_path: Path) -> None:
    labels_df, emb_dir = _build_synthetic_baseline_dataset(tmp_path)

    # Test-set lock across all baseline entrypoints and embedding loader.
    with pytest.raises(ValueError, match="locked"):
        run_dummy_baseline(labels_df, eval_split="test", expected_splits=None)
    with pytest.raises(ValueError, match="locked"):
        run_metadata_lightgbm_baseline(labels_df, eval_split="test", expected_splits=None)
    with pytest.raises(ValueError, match="locked"):
        run_frozen_embedding_lr_baseline(labels_df, embeddings_dir=emb_dir, eval_split="test", expected_splits=None)
    test_df = labels_df.loc[labels_df["split"] == "test"].reset_index(drop=True)
    with pytest.raises(ValueError, match="locked"):
        load_split_h2_embeddings(test_df, split="test", backbone_name="mobilenetv3_large_100", embeddings_dir=emb_dir)

    # Cross-split lesion leakage must be blocked.
    leaky_df = labels_df.copy()
    val_idx = leaky_df.index[leaky_df["split"] == "val"][0]
    leaky_df.loc[val_idx, "lesion_id"] = "HAM_TR_0_0"
    with pytest.raises(LeakageAuditError):
        run_all_baselines(leaky_df, embeddings_dir=emb_dir, cv_splits=3, expected_splits=None)

    # H2 image_ids mismatch raises ValueError.
    val_df = labels_df.loc[labels_df["split"] == "val"].reset_index(drop=True)
    bad_emb_dir = tmp_path / "bad_emb_ids"
    bad_emb_dir.mkdir(parents=True, exist_ok=True)
    with np.load(emb_dir / "mobilenetv3_large_100_val.npz", allow_pickle=False) as archive:
        embs = archive["embeddings"]
        ids = archive["image_ids"].copy()
        lbls = archive["labels"].copy()
    ids[0], ids[1] = ids[1], ids[0]
    save_h2_npz(bad_emb_dir / "mobilenetv3_large_100_val.npz", embeddings=embs, image_ids=ids, labels=lbls)
    with pytest.raises(ValueError, match="image_ids"):
        load_split_h2_embeddings(val_df, split="val", backbone_name="mobilenetv3_large_100", embeddings_dir=bad_emb_dir)

    # H2 labels mismatch raises ValueError.
    bad_lbl_dir = tmp_path / "bad_emb_labels"
    bad_lbl_dir.mkdir(parents=True, exist_ok=True)
    with np.load(emb_dir / "mobilenetv3_large_100_val.npz", allow_pickle=False) as archive:
        embs = archive["embeddings"]
        ids = archive["image_ids"].copy()
        lbls = archive["labels"].copy()
    lbls[0] = (lbls[0] + 1) % config.NUM_CLASSES
    save_h2_npz(bad_lbl_dir / "mobilenetv3_large_100_val.npz", embeddings=embs, image_ids=ids, labels=lbls)
    with pytest.raises(ValueError, match="labels"):
        load_split_h2_embeddings(val_df, split="val", backbone_name="mobilenetv3_large_100", embeddings_dir=bad_lbl_dir)


@pytest.mark.parametrize("include_metadata", [False, True])
@pytest.mark.parametrize("embedding_norm", ["l2", "standard"])
def test_frozen_embedding_lr_estimator_predict_proba_matches_val_probabilities(
    tmp_path: Path,
    include_metadata: bool,
    embedding_norm: EmbeddingNorm,
) -> None:
    labels_df, emb_dir = _build_synthetic_baseline_dataset(tmp_path)
    res = run_frozen_embedding_lr_baseline(
        labels_df,
        backbone_name="mobilenetv3_large_100",
        embeddings_dir=emb_dir,
        include_metadata=include_metadata,
        embedding_norm=embedding_norm,
        c_grid=(0.1, 1.0),
        cv_splits=3,
        expected_splits=None,
        seed=42,
    )

    val_df = labels_df.loc[labels_df["split"] == "val"].reset_index(drop=True)
    _, emb_val = load_split_h2_embeddings(
        val_df,
        split="val",
        backbone_name="mobilenetv3_large_100",
        embeddings_dir=emb_dir,
    )

    if include_metadata:
        assert res.preprocessor is not None
        assert isinstance(res.estimator.named_steps["features"], ColumnTransformer)
        x_val_meta = res.preprocessor.transform(val_df)
        x_val_combined = np.hstack([emb_val, x_val_meta])
        est_proba = res.estimator.predict_proba(x_val_combined)
        assert np.allclose(est_proba, res.val_probabilities, rtol=1e-6, atol=1e-6)

        transformed = res.estimator.named_steps["features"].transform(x_val_combined)
        np.testing.assert_allclose(transformed[:, emb_val.shape[1] :], x_val_meta, rtol=0.0, atol=1e-6)

        with pytest.raises(ValueError):
            res.estimator.predict_proba(emb_val)
    else:
        assert res.preprocessor is None
        est_proba = res.estimator.predict_proba(emb_val)
        assert np.allclose(est_proba, res.val_probabilities, rtol=1e-6, atol=1e-6)


def test_load_split_h2_embeddings_rejects_invalid_split_df_without_warnings(tmp_path: Path) -> None:
    labels_df, emb_dir = _build_synthetic_baseline_dataset(tmp_path)
    val_df = labels_df.loc[labels_df["split"] == "val"].reset_index(drop=True)

    missing_img_col = val_df.drop(columns=["image"])
    missing_lbl_col = val_df.drop(columns=["label"])

    nan_img = val_df.copy()
    nan_img.loc[0, "image"] = np.nan

    none_img = val_df.copy()
    none_img.loc[0, "image"] = None

    empty_img = val_df.copy()
    empty_img.loc[0, "image"] = ""

    blank_img = val_df.copy()
    blank_img.loc[0, "image"] = "   "

    dup_img = val_df.copy()
    dup_img.loc[1, "image"] = dup_img.loc[0, "image"]

    ws_dup_img = val_df.copy()
    ws_dup_img.loc[1, "image"] = f" {ws_dup_img.loc[0, 'image']} "

    nan_lbl = val_df.copy()
    nan_lbl.loc[0, "label"] = np.nan

    none_lbl = val_df.copy()
    none_lbl.loc[0, "label"] = None

    invalid_lbl = val_df.copy()
    invalid_lbl.loc[0, "label"] = "INVALID_CLASS"

    invalid_cases = [
        ("missing 'image' column", missing_img_col, "missing required columns"),
        ("missing 'label' column", missing_lbl_col, "missing required columns"),
        ("NaN image", nan_img, "missing values"),
        ("None image", none_img, "missing values"),
        ("empty image", empty_img, "empty or whitespace-only"),
        ("whitespace image", blank_img, "empty or whitespace-only"),
        ("exact duplicate image", dup_img, "duplicate image IDs"),
        ("whitespace duplicate image", ws_dup_img, "duplicate image IDs"),
        ("NaN label", nan_lbl, "missing values"),
        ("None label", none_lbl, "missing values"),
        ("invalid label", invalid_lbl, "invalid class labels"),
    ]

    for case_name, bad_df, msg_pattern in invalid_cases:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match=msg_pattern):
                load_split_h2_embeddings(
                    bad_df,
                    split="val",
                    backbone_name="mobilenetv3_large_100",
                    embeddings_dir=emb_dir,
                )
        runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert not runtime_warnings, f"{case_name} emitted RuntimeWarning: {[str(w.message) for w in runtime_warnings]}"


def test_metadata_lightgbm_param_grid_overrides_default_kwargs(tmp_path: Path) -> None:
    labels_df, _ = _build_synthetic_baseline_dataset(tmp_path)

    default_res = run_metadata_lightgbm_baseline(
        labels_df,
        param_grid=[
            {"learning_rate": 0.05, "max_depth": 3, "num_leaves": 8, "min_child_samples": 2, "n_estimators": 15}
        ],
        cv_splits=3,
        expected_splits=None,
        seed=42,
    )
    default_params = default_res.estimator.get_params()
    assert default_params["subsample"] == pytest.approx(0.8)
    assert default_params["subsample_freq"] == 1

    override_grid: list[dict[str, Any]] = [
        {
            "learning_rate": 0.05,
            "max_depth": 3,
            "num_leaves": 8,
            "min_child_samples": 2,
            "n_estimators": 15,
            "subsample": 0.7,
            "subsample_freq": 2,
            "colsample_bytree": 0.6,
            "class_weight": None,
        },
        {
            "learning_rate": 0.10,
            "max_depth": 4,
            "num_leaves": 12,
            "min_child_samples": 2,
            "n_estimators": 20,
            "subsample": 0.9,
            "colsample_bytree": 0.7,
            "class_weight": "balanced",
        },
    ]
    res = run_metadata_lightgbm_baseline(
        labels_df,
        param_grid=override_grid,
        cv_splits=3,
        expected_splits=None,
        seed=42,
    )
    np.testing.assert_allclose(res.val_probabilities.sum(axis=1), 1.0, atol=1e-6)
    fitted_params = res.estimator.get_params()
    assert fitted_params["subsample"] == pytest.approx(res.best_params["subsample"])
    assert fitted_params["colsample_bytree"] == pytest.approx(res.best_params["colsample_bytree"])
    assert fitted_params["class_weight"] == res.best_params["class_weight"]
    expected_freq = res.best_params.get("subsample_freq", 1)
    assert fitted_params["subsample_freq"] == expected_freq
    assert fitted_params["subsample_freq"] >= 1

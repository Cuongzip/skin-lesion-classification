"""Offline unit and anti-leakage tests for H3 metadata preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from src import config
from src.data.leakage_check import LeakageAuditError
from src.features.metadata import (
    MetadataPreprocessor,
    fit_metadata_preprocessor_from_labels,
    transform_metadata,
)


def _make_train_metadata_df() -> pd.DataFrame:
    rows = [
        ("ISIC_0001", "MEL", "train", "HAM_01", 25.0, "female", "head/neck"),
        ("ISIC_0002", "NV", "train", "HAM_02", 40.0, "male", "anterior torso"),
        ("ISIC_0003", "BCC", "train", "BCN_03", 55.0, "FEMALE", "upper extremity"),
        ("ISIC_0004", "AK", "train", np.nan, 70.0, "  Male ", "lower extremity"),
        ("ISIC_0005", "BKL", "train", "MSK_05", np.nan, None, None),
        ("ISIC_0006", "NV", "train", "HAM_06", 55.0, "male", "palms/soles"),
    ]
    records = []
    for image_id, label, split, lesion_id, age, sex, site in rows:
        records.append(
            {
                "image": image_id,
                "label": label,
                "split": split,
                "image_path": f"images/{split}/{label}/{image_id}.jpg",
                "mask_path": f"masks/{split}/{label}/{image_id}.png",
                "lesion_id": lesion_id,
                "age_approx": age,
                "sex": sex,
                "anatom_site_general": site,
            }
        )
    return pd.DataFrame(records, columns=list(config.LABELS_COLUMNS))


def test_transform_metadata_input_forms_dtype_shape_and_finiteness() -> None:
    train_df = _make_train_metadata_df()
    prep = MetadataPreprocessor(include_interactions=True).fit(train_df)
    d_meta = prep.n_features_out_

    df_out = transform_metadata(train_df, preprocessor=prep)
    assert df_out.dtype == np.float32
    assert df_out.flags["C_CONTIGUOUS"]
    assert df_out.shape == (len(train_df), d_meta)
    assert np.isfinite(df_out).all()

    single_dict = {"age_approx": 55.0, "sex": "male", "anatom_site_general": "palms/soles"}
    dict_out = transform_metadata(single_dict, preprocessor=prep)
    assert dict_out.dtype == np.float32
    assert dict_out.flags["C_CONTIGUOUS"]
    assert dict_out.shape == (1, d_meta)
    np.testing.assert_allclose(dict_out[0], df_out[-1], rtol=0.0, atol=1e-6)

    seq_out = transform_metadata(
        [single_dict, {"age_approx": 25.0, "sex": "female", "anatom_site_general": "head/neck"}], prep
    )
    assert seq_out.dtype == np.float32
    assert seq_out.shape == (2, d_meta)
    np.testing.assert_allclose(seq_out[0], df_out[-1], rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(seq_out[1], df_out[0], rtol=0.0, atol=1e-6)

    empty_df_out = transform_metadata(train_df.iloc[:0], preprocessor=prep)
    assert empty_df_out.dtype == np.float32
    assert empty_df_out.shape == (0, d_meta)

    empty_list_out = transform_metadata([], preprocessor=prep)
    assert empty_list_out.dtype == np.float32
    assert empty_list_out.shape == (0, d_meta)


def test_missing_all_none_nan_empty_and_unseen_categories_fallback() -> None:
    train_df = _make_train_metadata_df()
    prep = MetadataPreprocessor(include_interactions=True).fit(train_df)
    names = prep.get_feature_names_out()

    # Train ages are [25, 40, 55, 70, 55] -> median = 55.0.
    assert prep.age_median_ == pytest.approx(55.0)

    canonical_missing = prep.get_missing_metadata_vector()
    assert canonical_missing.dtype == np.float32
    assert canonical_missing.shape == (prep.n_features_out_,)

    variants = [
        {},
        {"age_approx": None, "sex": None, "anatom_site_general": None},
        {"age_approx": np.nan, "sex": "", "anatom_site_general": "   "},
        {"age_approx": float("inf"), "sex": "nonbinary_unseen", "anatom_site_general": "scalp_unseen"},
        {"age_approx": "not_a_number", "sex": "N/A", "anatom_site_general": "null"},
        {"age_approx": True, "sex": "nan", "anatom_site_general": "none"},
    ]
    out = transform_metadata(variants, preprocessor=prep)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    for row_idx in range(len(variants)):
        np.testing.assert_allclose(out[row_idx], canonical_missing, rtol=0.0, atol=1e-6)

    # Row with missing age uses train median (55.0), age_missing == 1.0, and unknown one-hot flags.
    assert canonical_missing[names.index("age_missing")] == pytest.approx(1.0)
    assert canonical_missing[names.index("sex_unknown")] == pytest.approx(1.0)
    assert canonical_missing[names.index("anatom_site_general_unknown")] == pytest.approx(1.0)
    assert canonical_missing[names.index("age_bin_50_64")] == pytest.approx(1.0)
    assert canonical_missing[names.index("is_sun_exposed_site")] == pytest.approx(0.0)


def test_fe1_clinical_interactions_and_ablation_flag() -> None:
    train_df = _make_train_metadata_df()
    prep_base = MetadataPreprocessor(include_interactions=False).fit(train_df)
    prep_fe1 = MetadataPreprocessor(include_interactions=True).fit(train_df)

    assert prep_fe1.n_features_out_ > prep_base.n_features_out_
    base_names = prep_base.get_feature_names_out()
    fe1_names = prep_fe1.get_feature_names_out()
    assert "is_sun_exposed_site" not in base_names
    assert "is_sun_exposed_site" in fe1_names
    assert "age_x_sun_exposed" in fe1_names

    samples = [
        {"age_approx": 20.0, "sex": "  Female ", "anatom_site_general": "HEAD/NECK"},
        {"age_approx": 35.0, "sex": "male", "anatom_site_general": "Upper Extremity"},
        {"age_approx": 65.0, "sex": "male", "anatom_site_general": "anterior torso"},
    ]
    feats = transform_metadata(samples, preprocessor=prep_fe1)

    assert feats[0, fe1_names.index("age_missing")] == pytest.approx(0.0)
    assert feats[0, fe1_names.index("age_bin_lt_30")] == pytest.approx(1.0)
    assert feats[0, fe1_names.index("is_sun_exposed_site")] == pytest.approx(1.0)
    assert feats[0, fe1_names.index("age_x_sun_exposed")] == pytest.approx(feats[0, fe1_names.index("age_scaled")])
    assert feats[0, fe1_names.index("age_x_site_head_neck")] == pytest.approx(feats[0, fe1_names.index("age_scaled")])

    assert feats[1, fe1_names.index("age_bin_30_49")] == pytest.approx(1.0)
    assert feats[1, fe1_names.index("is_sun_exposed_site")] == pytest.approx(1.0)

    assert feats[2, fe1_names.index("age_bin_ge_65")] == pytest.approx(1.0)
    assert feats[2, fe1_names.index("is_sun_exposed_site")] == pytest.approx(0.0)
    assert feats[2, fe1_names.index("age_x_sun_exposed")] == pytest.approx(0.0)


def test_anti_leakage_guards_and_forbidden_columns() -> None:
    train_df = _make_train_metadata_df()
    prep_train = MetadataPreprocessor().fit(train_df)

    # Fit rejects non-train splits.
    val_df = train_df.copy()
    val_df.loc[0, "split"] = "val"
    with pytest.raises(ValueError, match="split == 'train'"):
        MetadataPreprocessor().fit(val_df)

    # Extreme val/test values and forbidden columns cannot alter train statistics or outputs.
    combined_df = pd.concat(
        [
            train_df,
            pd.DataFrame(
                [
                    {
                        "image": "BCN_9001",
                        "label": "SCC",
                        "split": "val",
                        "image_path": "images/val/SCC/BCN_9001.jpg",
                        "mask_path": "masks/val/SCC/BCN_9001.png",
                        "lesion_id": "BCN_VAL_1",
                        "age_approx": 9999.0,
                        "sex": "val_only_sex",
                        "anatom_site_general": "val_only_site",
                    },
                    {
                        "image": "MSK_9002",
                        "label": "MEL",
                        "split": "test",
                        "image_path": "images/test/MEL/MSK_9002.jpg",
                        "mask_path": "masks/test/MEL/MSK_9002.png",
                        "lesion_id": "MSK_TEST_1",
                        "age_approx": -9999.0,
                        "sex": "test_only_sex",
                        "anatom_site_general": "test_only_site",
                    },
                ],
                columns=list(config.LABELS_COLUMNS),
            ),
        ],
        ignore_index=True,
    )
    prep_from_labels = fit_metadata_preprocessor_from_labels(combined_df, expected_splits=None)
    assert prep_from_labels.age_median_ == pytest.approx(prep_train.age_median_)
    assert prep_from_labels.get_feature_names_out() == prep_train.get_feature_names_out()

    # Forbidden metadata columns (lesion_id, hospital prefixes, n_images_per_lesion) must have zero effect.
    mutated_train = train_df.copy()
    mutated_train["lesion_id"] = ["BCN_X" if i % 2 == 0 else "MSK_Y" for i in range(len(mutated_train))]
    mutated_train["image"] = [f"BCN_{i}" for i in range(len(mutated_train))]
    mutated_train["n_images_per_lesion"] = [31, 1, 15, 2, 1, 9]
    x_clean = transform_metadata(train_df, preprocessor=prep_from_labels)
    x_mutated = transform_metadata(mutated_train, preprocessor=prep_from_labels)
    np.testing.assert_array_equal(x_clean, x_mutated)

    for forbidden in config.FORBIDDEN_FEATURE_COLUMNS + ("ham", "bcn", "msk", "n_images_per_lesion"):
        assert all(forbidden not in name for name in prep_from_labels.get_feature_names_out())

    # Cross-split lesion leakage must raise LeakageAuditError.
    leaky_df = combined_df.copy()
    leaky_df.loc[len(leaky_df) - 1, "lesion_id"] = "HAM_01"
    with pytest.raises(LeakageAuditError):
        fit_metadata_preprocessor_from_labels(leaky_df, expected_splits=None)


def test_joblib_save_load_round_trip_and_unfitted_errors(tmp_path: Path) -> None:
    unfitted = MetadataPreprocessor()
    with pytest.raises(NotFittedError):
        unfitted.transform({})
    with pytest.raises(NotFittedError):
        unfitted.save(tmp_path / "unfitted.joblib")

    train_df = _make_train_metadata_df()
    prep = MetadataPreprocessor(include_interactions=True).fit(train_df)
    artifact_path = tmp_path / "models" / "metadata_preprocessor.joblib"
    saved_path = prep.save(artifact_path)
    assert saved_path == artifact_path
    assert artifact_path.is_file()

    reloaded = MetadataPreprocessor.load(artifact_path)
    assert reloaded.get_feature_names_out() == prep.get_feature_names_out()
    x_orig = transform_metadata(train_df, preprocessor=prep)
    x_reloaded = transform_metadata(train_df, preprocessor_path=artifact_path)
    np.testing.assert_array_equal(x_orig, x_reloaded)

    with pytest.raises(FileNotFoundError):
        MetadataPreprocessor.load(tmp_path / "does_not_exist.joblib")


def test_minimal_13dim_vs_eda_29dim_metadata_modes() -> None:
    sites = (
        "anterior torso",
        "head/neck",
        "lateral torso",
        "lower extremity",
        "oral/genital",
        "palms/soles",
        "posterior torso",
        "upper extremity",
    )
    rows = []
    for idx, site in enumerate(sites):
        rows.append(
            {
                "image": f"ISIC_90{idx:02d}",
                "label": config.CLASS_NAMES[idx % len(config.CLASS_NAMES)],
                "split": "train",
                "image_path": f"images/train/NV/ISIC_90{idx:02d}.jpg",
                "mask_path": f"masks/train/NV/ISIC_90{idx:02d}.png",
                "lesion_id": f"LES_90{idx:02d}",
                "age_approx": float(20 + idx * 8) if idx > 0 else np.nan,
                "sex": "female" if idx % 2 == 0 else "male",
                "anatom_site_general": site,
            }
        )
    train_df = pd.DataFrame(rows, columns=list(config.LABELS_COLUMNS))

    prep_min = MetadataPreprocessor(include_interactions=False, include_age_missing=False).fit(train_df)
    prep_eda = MetadataPreprocessor(include_interactions=True, include_age_missing=True).fit(train_df)

    # 1 age_scaled + 3 sex (female/male/unknown) + 9 sites (8 + unknown) = 13 features.
    assert prep_min.n_features_out_ == 13
    min_names = prep_min.get_feature_names_out()
    assert "age_missing" not in min_names
    assert not any(name.startswith(("age_bin_", "age_x_")) for name in min_names)
    assert "is_sun_exposed_site" not in min_names

    # Full EDA mode adds age_missing (1) + age_bin (4) + is_sun_exposed_site (1) + age_x_site (9) + age_x_sun (1) = 29.
    assert prep_eda.n_features_out_ == 29
    x_min = prep_min.transform(train_df)
    x_eda = prep_eda.transform(train_df)
    assert x_min.shape == (len(train_df), 13)
    assert x_eda.shape == (len(train_df), 29)
    assert np.isfinite(x_min).all() and np.isfinite(x_eda).all()

    prep_from_labels = fit_metadata_preprocessor_from_labels(
        train_df,
        include_interactions=False,
        include_age_missing=False,
        expected_splits=None,
    )
    assert prep_from_labels.n_features_out_ == 13
    np.testing.assert_array_equal(prep_from_labels.transform(train_df), x_min)

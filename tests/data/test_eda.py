"""Unit tests for W1.1 decision-oriented EDA analytics, mask audit, and H2 UMAP helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import config
from src.data.eda import (
    ENV_EMBEDDINGS_DIR,
    ENV_RAW_DIR,
    SOURCE_ORDER,
    build_class_distribution_table,
    build_missingness_table,
    build_site_label_tables,
    build_source_label_crosstab,
    build_split_label_crosstab,
    build_split_source_label_table,
    compute_age_kruskal_wallis,
    compute_cramers_v,
    compute_mask_area_ratios,
    compute_train_image_and_mask_audit,
    describe_data_location,
    discover_train_embedding_cache,
    discover_verified_320_train_embedding_cache,
    extract_mask_boundary,
    fit_train_dual_umap,
    infer_hospital_source,
    load_train_h2_embeddings,
    resolve_eda_paths,
    resolve_isic320_embeddings_dir,
    sample_class_grid_rows,
    sample_confusable_pairs,
    sample_multi_image_lesions,
    stratified_train_sample_indices,
    summarize_age_group_rates,
    summarize_age_quality,
    summarize_image_quality_proxies,
    summarize_lesion_multiplicity,
    summarize_mask_audit,
    summarize_referral_balance,
)
from src.data.leakage_check import LeakageAuditError


def _make_eda_df() -> pd.DataFrame:
    rows = [
        ("ISIC_0001", "MEL", "train", "HAM_0001", 70.0, "male", "palms/soles"),
        ("ISIC_0002", "MEL", "train", "HAM_0001", 70.0, "male", "palms/soles"),
        ("ISIC_0003", "NV", "train", "HAM_0002", 25.0, "female", "anterior torso"),
        ("ISIC_0004", "NV", "train", "HAM_0002", 25.0, "female", "anterior torso"),
        ("ISIC_0005", "NV", "train", "HAM_0002", 25.0, "female", "anterior torso"),
        ("ISIC_0006", "SCC", "train", "BCN_0001", 80.0, "male", "head/neck"),
        ("ISIC_0007", "AK", "train", "BCN_0002", 75.0, "female", "head/neck"),
        ("ISIC_0008", "BCC", "train", "BCN_0003", 65.0, "male", "anterior torso"),
        ("ISIC_0009", "BKL", "train", "MSK4_0001", 60.0, "female", "palms/soles"),
        ("ISIC_0010", "DF", "train", np.nan, 40.0, "female", np.nan),
        ("ISIC_0011", "VASC", "train", "HAM_0003", 0.0, np.nan, "lower extremity"),
        ("ISIC_0012", "MEL", "val", "BCN_0004", 90.0, "male", "palms/soles"),
        ("ISIC_0013", "NV", "val", np.nan, np.nan, "", ""),
        ("ISIC_0014", "SCC", "test", "BCN_0005", 75.0, "female", "head/neck"),
        ("ISIC_0015", "NV", "test", "MSK4_0002", 35.0, "male", "anterior torso"),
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


def test_resolve_eda_paths_and_redacted_location_description(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv(ENV_RAW_DIR, raising=False)
    monkeypatch.delenv(ENV_EMBEDDINGS_DIR, raising=False)
    raw_default, emb_default = resolve_eda_paths()
    assert raw_default == config.RAW_DATA_DIR
    assert emb_default == config.EMBEDDINGS_DIR
    assert describe_data_location(config.RAW_DATA_DIR, ENV_RAW_DIR) == "data/raw"

    ext_raw = tmp_path / "external_raw"
    ext_emb = tmp_path / "external_emb"
    monkeypatch.setenv(ENV_RAW_DIR, str(ext_raw))
    monkeypatch.setenv(ENV_EMBEDDINGS_DIR, str(ext_emb))
    raw_env, emb_env = resolve_eda_paths()
    assert raw_env == ext_raw
    assert emb_env == ext_emb

    display = describe_data_location(ext_raw, ENV_RAW_DIR)
    assert display == f"<{ENV_RAW_DIR}>/external_raw"
    assert str(tmp_path) not in display


def test_resolve_eda_paths_and_describe_location_worktree_link_guards(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import os
    import subprocess

    from src.data import eda as eda_module

    monkeypatch.delenv(ENV_RAW_DIR, raising=False)
    monkeypatch.delenv(ENV_EMBEDDINGS_DIR, raising=False)

    # Resolved real main-repo target still redacts to logical data/raw on a verified worktree.
    assert describe_data_location(config.RAW_DATA_DIR.resolve(), ENV_RAW_DIR) == "data/raw"
    assert describe_data_location(config.LABELS_CSV_PATH, ENV_RAW_DIR) == "data/raw/labels.csv"

    # Untrusted data/raw junction in a synthetic worktree must be rejected by resolve_eda_paths.
    fake_wt = tmp_path / "fake_wt"
    outside = tmp_path / "outside_raw"
    outside.mkdir(parents=True)
    wt_raw = fake_wt / "data" / "raw"
    wt_raw.parent.mkdir(parents=True)
    if os.name == "nt":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(wt_raw), str(outside)],
            check=True,
            capture_output=True,
            text=True,
        )
    else:
        wt_raw.symlink_to(outside, target_is_directory=True)
    try:
        monkeypatch.setattr(eda_module, "PROJECT_ROOT", fake_wt)
        monkeypatch.setattr(eda_module, "RAW_DATA_DIR", wt_raw)
        with pytest.raises(ValueError, match="untrusted data/raw link"):
            resolve_eda_paths()
        redacted = describe_data_location(wt_raw, ENV_RAW_DIR, root=fake_wt)
        assert redacted == f"<{ENV_RAW_DIR}>/raw"
        assert str(tmp_path) not in redacted
    finally:
        if os.name == "nt":
            os.rmdir(wt_raw)
        else:
            wt_raw.unlink()


def test_analysis1_missingness_age_multiplicity_and_class_balance() -> None:
    df = _make_eda_df()

    miss = build_missingness_table(df).set_index("column")
    assert int(miss.loc["lesion_id", "missing_count"]) == 2
    assert int(miss.loc["anatom_site_general", "missing_count"]) == 2
    assert int(miss.loc["sex", "missing_count"]) == 2
    assert int(miss.loc["age_approx", "missing_count"]) == 1
    assert int(miss.loc["image", "missing_count"]) == 0

    age_summary = summarize_age_quality(df)
    assert age_summary["count_zero"] == 1
    assert age_summary["count_gt_85"] == 1
    assert age_summary["is_multiple_of_5"] is True
    assert age_summary["missing_count"] == 1

    mult_summary, mult_bins = summarize_lesion_multiplicity(df)
    assert mult_summary["missing_lesion_images"] == 2
    assert mult_summary["unique_known_lesions"] == 10
    assert mult_summary["total_clusters"] == 12
    assert mult_summary["multi_image_lesions"] == 2
    assert mult_summary["multi_image_total_images"] == 5
    assert mult_summary["max_images_per_lesion"] == 3
    assert int(mult_bins["image_count"].sum()) == mult_summary["known_lesion_images"]

    cls_tbl = build_class_distribution_table(df)
    assert list(cls_tbl["label"]) == list(config.CLASS_NAMES)
    assert int(cls_tbl["total_count"].sum()) == len(df)

    ref_summary = summarize_referral_balance(df)
    assert ref_summary["referral_count"] == 7
    assert ref_summary["benign_count"] == 8
    assert ref_summary["majority_class"] == "NV"
    assert ref_summary["max_min_ratio"] == 5.0


def test_analysis1_rejects_forbidden_placeholder_lesion_id() -> None:
    df = _make_eda_df()
    df.loc[df.index[0], "lesion_id"] = "unknown"
    with pytest.raises(LeakageAuditError, match="placeholder"):
        summarize_lesion_multiplicity(df)


def test_analysis2_source_inference_and_crosstabs() -> None:
    df = _make_eda_df()
    df.loc[df.index[-1], "lesion_id"] = np.nan
    df.loc[df.index[-1], "image"] = "MSK_000999"

    sources = infer_hospital_source(df)
    assert list(sources.value_counts().reindex(SOURCE_ORDER, fill_value=0).index) == list(SOURCE_ORDER)
    assert sources.iloc[0] == "HAM"
    assert sources.iloc[5] == "BCN"
    assert sources.iloc[8] == "MSK"
    assert sources.iloc[9] == "Unknown_Source"
    assert sources.iloc[-1] == "MSK"

    sp_cnt, sp_pct = build_split_label_crosstab(df)
    assert list(sp_cnt.index) == list(config.SPLIT_NAMES)
    assert list(sp_cnt.columns) == list(config.CLASS_NAMES)
    assert np.allclose(sp_pct.sum(axis=1).to_numpy(), 100.0, atol=0.1)

    src_cnt, src_row_pct, src_col_pct = build_source_label_crosstab(df)
    assert int(src_cnt.loc["HAM", "SCC"]) == 0
    assert int(src_cnt.loc["BCN", "SCC"]) == 2
    assert float(src_col_pct.loc["BCN", "SCC"]) == 100.0
    assert np.allclose(src_row_pct.sum(axis=1).to_numpy(), 100.0, atol=0.1)

    full_ct = build_split_source_label_table(df)
    assert int(full_ct["Total"].sum()) == len(df)


def test_analysis3_cramers_v_kruskal_wallis_and_site_shortcut() -> None:
    df = _make_eda_df()
    site_cnt, site_pct = build_site_label_tables(df, include_unknown=True)
    assert site_pct.index[0] == "palms/soles"
    assert float(site_pct.loc["palms/soles", "MEL"]) == 75.0
    assert "unknown" in site_cnt.index

    site_cnt_known, _ = build_site_label_tables(df, include_unknown=False)
    assert "unknown" not in site_cnt_known.index

    cv = compute_cramers_v(site_cnt)
    assert cv["n_obs"] == len(df)
    assert 0.0 <= float(cv["cramers_v"]) <= 1.0
    assert 0.0 <= float(cv["cramers_v_corrected"]) <= 1.0
    assert 0.0 <= float(cv["p_value"]) <= 1.0

    with pytest.raises(ValueError, match="2x2"):
        compute_cramers_v(pd.DataFrame({"MEL": [3, 0], "NV": [0, 0]}))

    kw_res, kw_tbl = compute_age_kruskal_wallis(df)
    assert kw_res["n_obs"] == len(df) - 1
    assert kw_res["n_groups"] == 8
    assert float(kw_res["h_statistic"]) > 0.0
    assert 0.0 <= float(kw_res["epsilon_squared"]) <= 1.0
    assert list(kw_tbl["label"]) == list(config.CLASS_NAMES)

    age_bands = summarize_age_group_rates(df)
    assert age_bands.index.name == "age_band"
    assert list(age_bands.index) == ["<30", "30-49", "50-64", ">=65", "unknown"]
    assert int(age_bands["n_images"].sum()) == len(df)


def test_analysis4_mask_area_audit_thresholds_and_path_traversal(tmp_path: Path) -> None:
    specs = [
        ("ISIC_1", "MEL", "train", 0.01),
        ("ISIC_2", "NV", "train", 0.025),
        ("ISIC_3", "BCC", "val", 0.40),
        ("ISIC_4", "BKL", "val", 0.91),
        ("ISIC_5", "SCC", "test", 0.96),
    ]
    rows = []
    for image_id, label, split, frac in specs:
        mask_rel = f"masks/{split}/{label}/{image_id}.png"
        mask_file = tmp_path / mask_rel
        mask_file.parent.mkdir(parents=True, exist_ok=True)
        arr = np.zeros((100, 100), dtype=np.uint8)
        n_white = int(round(frac * arr.size))
        arr.flat[:n_white] = 255
        Image.fromarray(arr, mode="L").save(mask_file)
        rows.append(
            {
                "image": image_id,
                "label": label,
                "split": split,
                "image_path": f"images/{split}/{label}/{image_id}.jpg",
                "mask_path": mask_rel,
                "lesion_id": f"BCN_{image_id}",
                "age_approx": 50.0,
                "sex": "male",
                "anatom_site_general": "anterior torso",
            }
        )
    df = pd.DataFrame(rows, columns=list(config.LABELS_COLUMNS))

    mask_df = compute_mask_area_ratios(df, tmp_path, max_workers=2)
    overall, by_cls = summarize_mask_audit(mask_df)

    assert overall["total_masks"] == 5
    assert overall["lt_2pct_count"] == 1
    assert overall["lt_3pct_count"] == 2
    assert overall["gt_90pct_count"] == 2
    assert overall["gt_92pct_count"] == 1
    assert overall["extreme_lt2_or_gt90_count"] == 3
    assert overall["fallback_lt3_or_gt92_count"] == 3
    assert list(by_cls["label"]) == list(config.CLASS_NAMES)

    bad_df = df.copy()
    bad_df.loc[bad_df.index[0], "mask_path"] = "../outside.png"
    with pytest.raises(ValueError, match="escapes"):
        compute_mask_area_ratios(bad_df, tmp_path, max_workers=1)


def test_analysis4_visual_samplers_are_deterministic() -> None:
    df = _make_eda_df()
    grid_a = sample_class_grid_rows(df, n_per_class=2, seed=42)
    grid_b = sample_class_grid_rows(df, n_per_class=2, seed=42)
    for cls in config.CLASS_NAMES:
        assert list(grid_a[cls]["image"]) == list(grid_b[cls]["image"])

    multi = sample_multi_image_lesions(df, n_lesions=2, max_images_per_lesion=3, min_images=2, seed=42)
    assert len(multi) == 2
    assert {lid for lid, _ in multi} == {"HAM_0001", "HAM_0002"}

    pairs = sample_confusable_pairs(df, pairs=(("MEL", "NV"), ("SCC", "AK")), n_pairs_each=1, seed=42)
    assert len(pairs[("MEL", "NV")][0]) == 1
    assert len(pairs[("SCC", "AK")][1]) == 1


def test_analysis5_skips_safely_when_h2_cache_missing(tmp_path: Path) -> None:
    df = _make_eda_df()
    assert discover_train_embedding_cache(tmp_path) is None
    bundle = fit_train_dual_umap(df, embeddings_dir=tmp_path, sample_size=10, seed=42)
    assert bundle is None


def test_analysis5_cache_priority_validation_and_train_only_umap(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    records = []
    # Build 48 train rows across all 8 classes plus val/test rows that must never enter UMAP.
    for idx in range(48):
        cls = config.CLASS_NAMES[idx % len(config.CLASS_NAMES)]
        src_prefix = "HAM" if idx % 2 == 0 else "BCN"
        records.append(
            {
                "image": f"ISIC_TR_{idx:04d}",
                "label": cls,
                "split": "train",
                "image_path": f"images/train/{cls}/ISIC_TR_{idx:04d}.jpg",
                "mask_path": f"masks/train/{cls}/ISIC_TR_{idx:04d}.png",
                "lesion_id": f"{src_prefix}_{idx:04d}",
                "age_approx": 50.0,
                "sex": "male",
                "anatom_site_general": "anterior torso",
            }
        )
    records.append(
        {
            "image": "ISIC_VAL_0001",
            "label": "MEL",
            "split": "val",
            "image_path": "images/val/MEL/ISIC_VAL_0001.jpg",
            "mask_path": "masks/val/MEL/ISIC_VAL_0001.png",
            "lesion_id": "HAM_9991",
            "age_approx": 60.0,
            "sex": "female",
            "anatom_site_general": "palms/soles",
        }
    )
    records.append(
        {
            "image": "ISIC_TEST_0001",
            "label": "NV",
            "split": "test",
            "image_path": "images/test/NV/ISIC_TEST_0001.jpg",
            "mask_path": "masks/test/NV/ISIC_TEST_0001.png",
            "lesion_id": "BCN_9992",
            "age_approx": 30.0,
            "sex": "male",
            "anatom_site_general": "anterior torso",
        }
    )
    df = pd.DataFrame(records, columns=list(config.LABELS_COLUMNS))
    train_df = df.loc[df["split"] == "train"].reset_index(drop=True)

    # Generate class-structured embeddings so UMAP and kNN purity are well-defined.
    emb = rng.normal(loc=0.0, scale=0.25, size=(len(train_df), 16)).astype(np.float32)
    for row_idx, cls in enumerate(train_df["label"].tolist()):
        emb[row_idx, config.CLASS_TO_IDX[cls]] += 2.5
    image_ids = train_df["image"].to_numpy(dtype=str)
    labels = train_df["label"].map(config.CLASS_TO_IDX).to_numpy(dtype=np.int64)

    # Save fallback cache first, then higher-priority cache to verify priority resolution.
    conv_path = tmp_path / "convnext_tiny_train.npz"
    eff_path = tmp_path / "efficientnet_b0_train.npz"
    np.savez_compressed(conv_path, embeddings=emb, image_ids=image_ids, labels=labels)
    assert discover_train_embedding_cache(tmp_path) == ("convnext_tiny", conv_path)

    np.savez_compressed(eff_path, embeddings=emb, image_ids=image_ids, labels=labels)
    assert discover_train_embedding_cache(tmp_path) == ("efficientnet_b0", eff_path)

    # Verify strict train-only enforcement on loaders and samplers.
    with pytest.raises(ValueError, match="split == 'train'"):
        load_train_h2_embeddings(df, eff_path)
    with pytest.raises(ValueError, match="split == 'train'"):
        stratified_train_sample_indices(df, sample_size=16, seed=42)

    idx_a = stratified_train_sample_indices(train_df, sample_size=24, seed=42)
    idx_b = stratified_train_sample_indices(train_df, sample_size=24, seed=42)
    assert np.array_equal(idx_a, idx_b)
    assert len(idx_a) == 24
    assert set(train_df.iloc[idx_a]["label"].unique()) == set(config.CLASS_NAMES)

    # Verify corrupted dtype or misaligned order is rejected.
    bad_path = tmp_path / "bad_train.npz"
    np.savez_compressed(bad_path, embeddings=emb.astype(np.float64), image_ids=image_ids, labels=labels)
    with pytest.raises(ValueError, match="float32"):
        load_train_h2_embeddings(train_df, bad_path)

    bundle = fit_train_dual_umap(
        df,
        embeddings_dir=tmp_path,
        sample_size=32,
        n_neighbors=8,
        min_dist=0.1,
        seed=42,
    )
    assert bundle is not None
    assert bundle.backbone == "efficientnet_b0"
    assert bundle.cache_filename == "efficientnet_b0_train.npz"
    assert bundle.embedding_dim == 16
    assert bundle.coords.shape == (32, 2)
    assert bundle.coords.dtype == np.float32
    assert np.isfinite(bundle.coords).all()
    assert set(bundle.sample_df["split"].unique()) == {"train"}
    assert 0.0 <= bundle.knn_purity_label_orig <= 1.0
    assert 0.0 <= bundle.knn_purity_source_orig <= 1.0
    assert 0.0 <= bundle.chance_purity_label <= 1.0
    assert 0.0 <= bundle.chance_purity_source <= 1.0
    assert list(bundle.class_knn_pct.index) == list(config.CLASS_NAMES)
    assert list(bundle.source_knn_pct.index) == list(SOURCE_ORDER)
    assert int(bundle.class_knn_pct["n_sample"].sum()) == 32
    assert int(bundle.source_knn_pct["n_sample"].sum()) == 32


def test_infer_hospital_source_prioritizes_lesion_id_over_image_fallback() -> None:
    df = pd.DataFrame(
        [
            {"lesion_id": "HAM_0001", "image": "MSK_0001"},
            {"lesion_id": "BCN_0002", "image": "HAM_0002"},
            {"lesion_id": np.nan, "image": "MSK_0003"},
            {"lesion_id": "OTHER_0004", "image": "BCN_0004"},
            {"lesion_id": "OTHER_0005", "image": "ISIC_0005"},
        ]
    )
    sources = infer_hospital_source(df)
    assert list(sources) == ["HAM", "BCN", "MSK", "BCN", "Unknown_Source"]


def test_load_train_h2_embeddings_rejects_shape_dtype_and_label_errors(tmp_path: Path) -> None:
    train_df = pd.DataFrame(
        [
            {"image": "ISIC_0001", "label": "MEL", "split": "train"},
            {"image": "ISIC_0002", "label": "NV", "split": "train"},
            {"image": "ISIC_0003", "label": "BCC", "split": "train"},
        ]
    )
    valid_emb = np.ones((3, 8), dtype=np.float32)
    valid_ids = train_df["image"].to_numpy(dtype=str)
    valid_labels = train_df["label"].map(config.CLASS_TO_IDX).to_numpy(dtype=np.int64)

    valid_path = tmp_path / "valid_train.npz"
    np.savez_compressed(valid_path, embeddings=valid_emb, image_ids=valid_ids, labels=valid_labels)
    loaded = load_train_h2_embeddings(train_df, valid_path)
    assert loaded.shape == (3, 8)
    assert loaded.dtype == np.float32

    gt_path = tmp_path / "gt_rows_train.npz"
    np.savez_compressed(gt_path, embeddings=np.ones((5, 8), dtype=np.float32), image_ids=valid_ids, labels=valid_labels)
    with pytest.raises(ValueError, match="mismatches rows"):
        load_train_h2_embeddings(train_df, gt_path)

    lt_path = tmp_path / "lt_rows_train.npz"
    np.savez_compressed(lt_path, embeddings=np.ones((2, 8), dtype=np.float32), image_ids=valid_ids, labels=valid_labels)
    with pytest.raises(ValueError, match="mismatches rows"):
        load_train_h2_embeddings(train_df, lt_path)

    aligned_5_path = tmp_path / "aligned_5_train.npz"
    np.savez_compressed(
        aligned_5_path,
        embeddings=np.ones((5, 8), dtype=np.float32),
        image_ids=np.array(["ISIC_0001", "ISIC_0002", "ISIC_0003", "ISIC_0004", "ISIC_0005"], dtype=str),
        labels=np.array([0, 1, 2, 0, 1], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="align"):
        load_train_h2_embeddings(train_df, aligned_5_path)

    non_str_ids_path = tmp_path / "non_str_ids_train.npz"
    np.savez_compressed(
        non_str_ids_path,
        embeddings=valid_emb,
        image_ids=np.array([1, 2, 3], dtype=np.int64),
        labels=valid_labels,
    )
    with pytest.raises(ValueError, match="string"):
        load_train_h2_embeddings(train_df, non_str_ids_path)

    bad_label_df = train_df.copy()
    bad_label_df.loc[bad_label_df.index[1], "label"] = "INVALID"
    with pytest.raises(ValueError, match="invalid"):
        load_train_h2_embeddings(bad_label_df, valid_path)

    nan_label_df = train_df.copy()
    nan_label_df.loc[nan_label_df.index[2], "label"] = np.nan
    with pytest.raises(ValueError, match="missing or invalid"):
        load_train_h2_embeddings(nan_label_df, valid_path)


def test_stratified_train_sample_indices_converges_under_extreme_imbalance() -> None:
    rows = [("NV", "train")] * 1000
    for cls in config.CLASS_NAMES:
        if cls != "NV":
            rows.extend([(cls, "train")] * 5)
    imbalanced_df = pd.DataFrame(rows, columns=["label", "split"])

    indices = stratified_train_sample_indices(imbalanced_df, sample_size=10, seed=42)
    assert len(indices) == 10
    assert len(np.unique(indices)) == 10
    assert np.array_equal(indices, np.sort(indices))
    assert np.array_equal(indices, stratified_train_sample_indices(imbalanced_df, sample_size=10, seed=42))

    counts_10 = imbalanced_df.iloc[indices]["label"].value_counts().to_dict()
    assert set(counts_10.keys()) == set(config.CLASS_NAMES)
    assert counts_10["NV"] == 3
    for cls in config.CLASS_NAMES:
        if cls != "NV":
            assert counts_10[cls] == 1

    min_indices = stratified_train_sample_indices(imbalanced_df, sample_size=len(config.CLASS_NAMES), seed=42)
    assert len(min_indices) == len(config.CLASS_NAMES)
    counts_min = imbalanced_df.iloc[min_indices]["label"].value_counts().to_dict()
    assert all(counts_min[cls] == 1 for cls in config.CLASS_NAMES)

    dual_rows = [("NV", "train")] * 500 + [("MEL", "train")] * 500
    for cls in config.CLASS_NAMES:
        if cls not in {"NV", "MEL"}:
            dual_rows.extend([(cls, "train")] * 5)
    dual_df = pd.DataFrame(dual_rows, columns=["label", "split"])
    dual_indices = stratified_train_sample_indices(dual_df, sample_size=10, seed=42)
    assert len(dual_indices) == 10
    counts_dual = dual_df.iloc[dual_indices]["label"].value_counts().to_dict()
    assert counts_dual["NV"] == 2
    assert counts_dual["MEL"] == 2
    for cls in config.CLASS_NAMES:
        if cls not in {"NV", "MEL"}:
            assert counts_dual[cls] == 1


def test_train_image_and_mask_audit_blocks_non_train_and_measures_proxies(tmp_path: Path) -> None:
    import json

    raw_dir = tmp_path / "raw320"
    rows = []
    # Case 1: bright skin with dark corner vignette and thin dark line.
    rgb_a = np.full((64, 64, 3), (200, 160, 140), dtype=np.uint8)
    rgb_a[:14, :14] = (10, 10, 10)
    rgb_a[30, 10:55] = (20, 15, 15)
    mask_a = np.zeros((64, 64), dtype=np.uint8)
    mask_a[20:44, 20:44] = 255
    # Case 2: empty mask and uniform mid-gray image.
    rgb_b = np.full((64, 64, 3), (120, 110, 100), dtype=np.uint8)
    mask_b = np.zeros((64, 64), dtype=np.uint8)
    # Case 3: val row must be rejected.
    for image_id, label, split, rgb, mask in (
        ("ISIC_T1", "MEL", "train", rgb_a, mask_a),
        ("ISIC_T2", "NV", "train", rgb_b, mask_b),
    ):
        img_rel = f"images/{split}/{label}/{image_id}.png"
        mask_rel = f"masks/{split}/{label}/{image_id}.png"
        (raw_dir / img_rel).parent.mkdir(parents=True, exist_ok=True)
        (raw_dir / mask_rel).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb, mode="RGB").save(raw_dir / img_rel)
        Image.fromarray(mask, mode="L").save(raw_dir / mask_rel)
        rows.append(
            {
                "image": image_id,
                "label": label,
                "split": split,
                "image_path": img_rel,
                "mask_path": mask_rel,
                "lesion_id": f"BCN_{image_id}",
                "age_approx": 55.0,
                "sex": "male",
                "anatom_site_general": "anterior torso",
            }
        )
    train_df = pd.DataFrame(rows, columns=list(config.LABELS_COLUMNS))
    audit_df = compute_train_image_and_mask_audit(train_df, raw_dir, max_workers=2, expected_size=(64, 64))
    assert len(audit_df) == 2
    assert bool(audit_df["shape_ok"].all())
    assert bool(audit_df["is_rgb_3ch"].all())
    assert bool(audit_df["is_uint8"].all())
    assert bool(audit_df["is_mask_binary"].all())
    assert float(audit_df.loc[0, "dark_border_proxy_pct"]) > 0.0
    assert float(audit_df.loc[0, "thin_dark_line_proxy_pct"]) > 0.0
    assert bool(audit_df.loc[1, "is_mask_empty"]) is True
    assert bool(audit_df.loc[1, "triggers_roi_fallback"]) is True

    edge = extract_mask_boundary(mask_a, thickness=2)
    assert edge.shape == mask_a.shape
    assert edge.dtype == bool
    assert edge.any()
    assert not extract_mask_boundary(mask_b, thickness=2).any()

    overall_proxy, source_proxy = summarize_image_quality_proxies(audit_df)
    assert not overall_proxy.empty
    assert list(source_proxy["source"]) == ["BCN"]

    mixed_df = pd.concat(
        [
            train_df,
            pd.DataFrame(
                [
                    {
                        **rows[0],
                        "image": "ISIC_V1",
                        "split": "val",
                        "image_path": "images/val/MEL/ISIC_V1.png",
                        "mask_path": "masks/val/MEL/ISIC_V1.png",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="restricted to split == 'train'"):
        compute_train_image_and_mask_audit(mixed_df, raw_dir, max_workers=1)

    # Keep json import check lightweight for manifest-dependent test below.
    assert json.loads("{}") == {}


def test_verified_320_train_embedding_cache_and_umap_provenance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import json

    from src.features.extract_embeddings import (
        build_cache_provenance,
        compute_sha256_file,
        write_cache_provenance,
    )

    monkeypatch.delenv(ENV_EMBEDDINGS_DIR, raising=False)
    assert resolve_isic320_embeddings_dir() == config.ISIC320_EMBEDDINGS_DIR

    raw_dir = tmp_path / "raw_320"
    raw_dir.mkdir(parents=True)
    emb_dir = tmp_path / "emb_320"
    emb_dir.mkdir(parents=True)

    rng = np.random.default_rng(42)
    records = []
    for idx in range(32):
        cls = config.CLASS_NAMES[idx % len(config.CLASS_NAMES)]
        src_prefix = "HAM" if idx % 2 == 0 else "BCN"
        records.append(
            {
                "image": f"ISIC_T{idx:04d}",
                "label": cls,
                "split": "train",
                "image_path": f"images/train/{cls}/ISIC_T{idx:04d}.png",
                "mask_path": f"masks/train/{cls}/ISIC_T{idx:04d}.png",
                "lesion_id": f"{src_prefix}_{idx:04d}",
                "age_approx": 50.0,
                "sex": "male",
                "anatom_site_general": "anterior torso",
            }
        )
    df = pd.DataFrame(records, columns=list(config.LABELS_COLUMNS))
    labels_path = raw_dir / "labels.csv"
    df.to_csv(labels_path, index=False)
    manifest = {
        "dataset_format": config.RAW_DATASET_FORMAT_ISIC_320,
        "image_ext": ".png",
        "image_size": [320, 320],
        "resize_algorithm": "pil_exif_transpose_rgb_cv2_inter_area_full_frame_no_pad_no_crop",
        "partition_fingerprint_sha256": "abc123",
    }
    (raw_dir / config.RAW_BUILD_MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    labels_sha = compute_sha256_file(labels_path)

    # Empty 320 cache directory returns None cleanly.
    assert discover_verified_320_train_embedding_cache(emb_dir, df, raw_dir=raw_dir, sample_size=16, seed=42) is None

    # Save a stratified 16-row subset cache with valid 320 provenance.
    sample_idx = stratified_train_sample_indices(df, sample_size=16, seed=42)
    sample_df = df.iloc[sample_idx].reset_index(drop=True)
    emb = rng.normal(0.0, 0.25, size=(16, 12)).astype(np.float32)
    for row_idx, cls in enumerate(sample_df["label"].tolist()):
        emb[row_idx, config.CLASS_TO_IDX[cls]] += 2.0
    sample_npz = emb_dir / "efficientnet_b0_train_sample16.npz"
    np.savez_compressed(
        sample_npz,
        embeddings=emb,
        image_ids=sample_df["image"].to_numpy(dtype=str),
        labels=sample_df["label"].map(config.CLASS_TO_IDX).to_numpy(dtype=np.int64),
    )
    meta = build_cache_provenance(
        cache_filename=sample_npz.name,
        backbone_name="efficientnet_b0",
        split="train",
        image_size=config.RAW_IMAGE_SIZE,
        pretrained=True,
        labels_csv_sha256=labels_sha,
        image_ids=sample_df["image"].to_numpy(dtype=str),
        num_samples=16,
        embedding_dim=12,
        seed=42,
        raw_manifest=manifest,
        sample_size=16,
    )
    write_cache_provenance(sample_npz, meta)

    bundle = fit_train_dual_umap(
        df,
        embeddings_dir=emb_dir,
        sample_size=16,
        n_neighbors=5,
        seed=42,
        require_isic320_provenance=True,
        raw_dir=raw_dir,
    )
    assert bundle is not None
    assert bundle.dataset_format == config.RAW_DATASET_FORMAT_ISIC_320
    assert bundle.image_size == config.RAW_IMAGE_SIZE
    assert bundle.source_sample_mode == "stratified_train_sample_16"
    assert bundle.coords.shape == (16, 2)

    # Corrupt provenance image_size to 224 and confirm strict rejection.
    bad_meta = dict(meta)
    bad_meta["image_size"] = [224, 224]
    write_cache_provenance(sample_npz, bad_meta)
    with pytest.raises(ValueError, match="image_size"):
        discover_verified_320_train_embedding_cache(emb_dir, df, raw_dir=raw_dir, sample_size=16, seed=42)

    # Restore valid size but flip pretrained=False to reject uninitialized weights.
    bad_meta2 = dict(meta)
    bad_meta2["pretrained"] = False
    write_cache_provenance(sample_npz, bad_meta2)
    with pytest.raises(ValueError, match="pretrained"):
        discover_verified_320_train_embedding_cache(emb_dir, df, raw_dir=raw_dir, sample_size=16, seed=42)

    # Missing sidecar on a legacy .npz placed in 320 dir must fail loudly.
    sample_npz.with_suffix(".meta.json").unlink()
    with pytest.raises(FileNotFoundError, match="provenance"):
        discover_verified_320_train_embedding_cache(emb_dir, df, raw_dir=raw_dir, sample_size=16, seed=42)

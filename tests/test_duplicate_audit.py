"""Unit and integration tests for W0.2 perceptual and embedding duplicate audit."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from PIL import Image

from src import config
from src.data.duplicate_audit import (
    AUDIT_CSV_COLUMNS,
    DEFAULT_AUDIT_CSV_PATH,
    DEFAULT_AUDIT_SUMMARY_JSON_PATH,
    compute_image_phashes,
    extract_timm_embeddings,
    load_h2_embeddings,
    main,
    parse_args,
    run_leakage_audit,
)
from src.data.leakage_check import LeakageAuditError
from src.utils import load_json, seed_everything


def _make_labels_df(
    rows: Sequence[tuple[str, str, str, object]],
) -> pd.DataFrame:
    records = []
    for image_id, label, split, lesion_id in rows:
        records.append(
            {
                "image": image_id,
                "label": label,
                "split": split,
                "image_path": f"images/{split}/{label}/{image_id}.jpg",
                "mask_path": f"masks/{split}/{label}/{image_id}.png",
                "lesion_id": lesion_id,
                "age_approx": 55.0,
                "sex": "male",
                "anatom_site_general": "anterior torso",
            }
        )
    return pd.DataFrame(records, columns=list(config.LABELS_COLUMNS))


def _write_textured_rgb_dataset(
    root: Path,
    rows: Sequence[tuple[str, str, str, object]],
    patterns: Sequence[NDArray[np.uint8] | NDArray[np.float64] | NDArray[np.int_]],
) -> pd.DataFrame:
    df = _make_labels_df(rows)
    for (_, row), arr in zip(df.iterrows(), patterns, strict=True):
        img_file = root / str(row["image_path"])
        img_file.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr.astype(np.uint8), mode="RGB").save(img_file, format="PNG")
    df.to_csv(root / "labels.csv", index=False)
    return df


def _bits_from_indices(active_bits: list[int]) -> NDArray[np.uint8]:
    bits = np.zeros(64, dtype=np.uint8)
    for idx in active_bits:
        bits[idx] = 1
    return np.packbits(bits)


def test_compute_image_phashes_matches_imagehash_and_blocks_traversal(tmp_path: Path) -> None:
    grid_y, grid_x = np.meshgrid(
        np.linspace(0, 255, 224),
        np.linspace(0, 255, 224),
        indexing="ij",
    )
    grad_a = np.stack([grid_x, grid_y, 255 - grid_x], axis=-1)
    checker = (((np.arange(224)[:, None] // 28) + (np.arange(224)[None, :] // 28)) % 2) * 255
    grad_b = np.stack([checker, 255 - checker, grid_y], axis=-1)

    rows = [
        ("ISIC_0001", "MEL", "train", "HAM_00001"),
        ("ISIC_0002", "MEL", "val", np.nan),
        ("ISIC_0003", "NV", "test", np.nan),
    ]
    df = _write_textured_rgb_dataset(tmp_path, rows, [grad_a, grad_a, grad_b])

    packed = compute_image_phashes(df, raw_dir=tmp_path, max_workers=2)
    assert packed.shape == (3, 8)
    assert packed.dtype == np.uint8

    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    dist_01 = int(lut[packed[0] ^ packed[1]].sum())
    dist_02 = int(lut[packed[0] ^ packed[2]].sum())

    with Image.open(tmp_path / str(df.loc[0, "image_path"])) as img_0:
        ref_0 = imagehash.phash(img_0)
    with Image.open(tmp_path / str(df.loc[1, "image_path"])) as img_1:
        ref_1 = imagehash.phash(img_1)
    with Image.open(tmp_path / str(df.loc[2, "image_path"])) as img_2:
        ref_2 = imagehash.phash(img_2)

    assert dist_01 == 0
    assert dist_01 == (ref_0 - ref_1)
    assert dist_02 == (ref_0 - ref_2)
    assert dist_02 > 10

    with pytest.raises(ValueError, match="max_workers"):
        compute_image_phashes(df, raw_dir=tmp_path, max_workers=0)

    missing_df = df.copy()
    missing_df.loc[0, "image_path"] = "images/train/MEL/missing_sample.jpg"
    with pytest.raises(LeakageAuditError, match="Missing image"):
        compute_image_phashes(missing_df, raw_dir=tmp_path, max_workers=1)

    traversal_df = df.copy()
    traversal_df.loc[0, "image_path"] = "../outside.png"
    with pytest.raises(LeakageAuditError, match="escapes|relative"):
        compute_image_phashes(traversal_df, raw_dir=tmp_path, max_workers=1)

    null_path_df = df.copy()
    null_path_df.loc[0, "image_path"] = np.nan
    with pytest.raises(LeakageAuditError, match="image_path"):
        compute_image_phashes(null_path_df, raw_dir=tmp_path, max_workers=1)


def test_load_h2_embeddings_enforces_strict_h2_dtypes_keys_and_alignment(
    tmp_path: Path,
) -> None:
    # Interleave splits to verify row reassembly preserves exact DataFrame ordering.
    df = _make_labels_df(
        [
            ("ISIC_V1", "NV", "val", np.nan),
            ("ISIC_TR1", "MEL", "train", "HAM_001"),
            ("ISIC_TE1", "SCC", "test", "BCN_002"),
            ("ISIC_TR2", "AK", "train", np.nan),
        ],
    )
    emb_dir = tmp_path / "embeddings"
    emb_dir.mkdir(parents=True)

    assert load_h2_embeddings(df, embeddings_dir=emb_dir, backbone="mobilenetv3_large_100") is None

    np.savez(
        emb_dir / "mobilenetv3_large_train.npz",
        embeddings=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
        image_ids=np.array(["ISIC_TR1", "ISIC_TR2"]),
        labels=np.array([config.CLASS_TO_IDX["MEL"], config.CLASS_TO_IDX["AK"]], dtype=np.int64),
    )
    with pytest.raises(LeakageAuditError, match="Partial"):
        load_h2_embeddings(df, embeddings_dir=emb_dir, backbone="mobilenetv3_large_100")

    np.savez(
        emb_dir / "mobilenetv3_large_val.npz",
        embeddings=np.array([[7.0, 8.0, 9.0]], dtype=np.float32),
        image_ids=np.array(["ISIC_V1"]),
        labels=np.array([config.CLASS_TO_IDX["NV"]], dtype=np.int64),
    )
    np.savez(
        emb_dir / "mobilenetv3_large_test.npz",
        embeddings=np.array([[10.0, 11.0, 12.0]], dtype=np.float32),
        image_ids=np.array(["ISIC_TE1"]),
        labels=np.array([config.CLASS_TO_IDX["SCC"]], dtype=np.int64),
    )

    loaded = load_h2_embeddings(df, embeddings_dir=emb_dir, backbone="mobilenetv3_large_100")
    assert loaded is not None
    assert loaded.shape == (4, 3)
    assert loaded.dtype == np.float32
    assert np.allclose(loaded[0], [7.0, 8.0, 9.0])
    assert np.allclose(loaded[1], [1.0, 2.0, 3.0])
    assert np.allclose(loaded[2], [10.0, 11.0, 12.0])
    assert np.allclose(loaded[3], [4.0, 5.0, 6.0])

    bad_split_df = pd.concat(
        [df, _make_labels_df([("ISIC_EX1", "NV", "holdout", np.nan)])],
        ignore_index=True,
    )
    with pytest.raises(LeakageAuditError, match="split"):
        load_h2_embeddings(bad_split_df, embeddings_dir=emb_dir, backbone="mobilenetv3_large_100")

    np.savez(
        emb_dir / "mobilenetv3_large_train.npz",
        embeddings=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64),
        image_ids=np.array(["ISIC_TR1", "ISIC_TR2"]),
        labels=np.array([config.CLASS_TO_IDX["MEL"], config.CLASS_TO_IDX["AK"]], dtype=np.int64),
    )
    with pytest.raises(LeakageAuditError, match="float32"):
        load_h2_embeddings(df, embeddings_dir=emb_dir, backbone="mobilenetv3_large_100")

    np.savez(
        emb_dir / "mobilenetv3_large_train.npz",
        embeddings=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
        image_ids=np.array(["ISIC_TR1", "ISIC_TR2"]),
        labels=np.array([config.CLASS_TO_IDX["MEL"], config.CLASS_TO_IDX["AK"]], dtype=np.int64),
        unexpected=np.array([1]),
    )
    with pytest.raises(LeakageAuditError, match="extra"):
        load_h2_embeddings(df, embeddings_dir=emb_dir, backbone="mobilenetv3_large_100")

    np.savez(
        emb_dir / "mobilenetv3_large_train.npz",
        embeddings=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
        image_ids=np.array(["ISIC_TR2", "ISIC_TR1"]),
        labels=np.array([config.CLASS_TO_IDX["AK"], config.CLASS_TO_IDX["MEL"]], dtype=np.int64),
    )
    with pytest.raises(LeakageAuditError, match="image_ids"):
        load_h2_embeddings(df, embeddings_dir=emb_dir, backbone="mobilenetv3_large_100")

    np.savez(
        emb_dir / "mobilenetv3_large_train.npz",
        embeddings=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
        image_ids=np.array(["ISIC_TR1", "ISIC_TR2"]),
        labels=np.array([99, config.CLASS_TO_IDX["AK"]], dtype=np.int64),
    )
    with pytest.raises(LeakageAuditError, match="labels"):
        load_h2_embeddings(df, embeddings_dir=emb_dir, backbone="mobilenetv3_large_100")

    np.savez(
        emb_dir / "mobilenetv3_large_train.npz",
        embeddings=np.array([[0.0, 0.0, 0.0], [4.0, 5.0, 6.0]], dtype=np.float32),
        image_ids=np.array(["ISIC_TR1", "ISIC_TR2"]),
        labels=np.array([config.CLASS_TO_IDX["MEL"], config.CLASS_TO_IDX["AK"]], dtype=np.int64),
    )
    with pytest.raises(LeakageAuditError, match="norm"):
        load_h2_embeddings(df, embeddings_dir=emb_dir, backbone="mobilenetv3_large_100")


def test_extract_timm_embeddings_runs_deterministically_without_writing_npz(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(42)
    pat_a = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    pat_b = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    rows = [
        ("ISIC_0001", "MEL", "train", "HAM_001"),
        ("ISIC_0002", "MEL", "val", np.nan),
        ("ISIC_0003", "NV", "test", np.nan),
    ]
    df = _write_textured_rgb_dataset(tmp_path / "raw", rows, [pat_a, pat_a, pat_b])
    emb_dir = tmp_path / "embeddings"
    emb_dir.mkdir(parents=True)

    seed_everything(42)
    features = extract_timm_embeddings(
        df,
        raw_dir=tmp_path / "raw",
        backbone="mobilenetv3_large_100",
        pretrained=False,
        batch_size=2,
        max_workers=2,
        device="cpu",
    )
    assert features.shape == (3, 1280)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()
    assert np.allclose(features[0], features[1], atol=1e-5)
    assert not np.allclose(features[0], features[2], atol=1e-3)
    assert list(emb_dir.iterdir()) == []


def test_run_leakage_audit_rejects_vignette_collisions_and_covers_val_test_scope(
    tmp_path: Path,
) -> None:
    rows = [
        ("ISIC_TR_KNOWN", "NV", "train", "HAM_100"),
        ("ISIC_TR_MISS_A", "BCC", "train", np.nan),
        ("ISIC_TR_MISS_B", "AK", "train", np.nan),
        ("ISIC_TR_MISS_C", "DF", "train", np.nan),
        ("ISIC_TE_PHASH_TRUE", "MEL", "test", np.nan),
        ("ISIC_TE_VIGNETTE_FP", "MEL", "test", np.nan),
        ("ISIC_VA_COS", "SCC", "val", np.nan),
        ("ISIC_TE_SPLIT_NO_JOINT", "NV", "test", np.nan),
        ("ISIC_VA_JOINT", "BKL", "val", np.nan),
        ("ISIC_TE_KNOWN_DUP", "BCC", "test", "BCN_200"),
        ("ISIC_VA_KNOWN_REF", "AK", "val", "BCN_201"),
        ("ISIC_TE_VAL_DUP", "AK", "test", np.nan),
    ]
    df = _make_labels_df(rows)
    df.to_csv(tmp_path / "labels.csv", index=False)

    phashes = {
        "ISIC_TR_KNOWN": _bits_from_indices(list(range(0, 32))),
        "ISIC_TR_MISS_A": _bits_from_indices(list(range(16, 48))),
        "ISIC_TR_MISS_B": _bits_from_indices(list(range(0, 64, 2))),
        "ISIC_TR_MISS_C": _bits_from_indices(list(range(1, 64, 2))),
        "ISIC_TE_PHASH_TRUE": _bits_from_indices(list(range(0, 31))),
        "ISIC_TE_VIGNETTE_FP": _bits_from_indices(list(range(0, 28))),
        "ISIC_VA_COS": _bits_from_indices(list(range(0, 8)) + list(range(32, 40)) + list(range(48, 56))),
        "ISIC_TE_SPLIT_NO_JOINT": _bits_from_indices(list(range(16, 39))),
        "ISIC_VA_JOINT": _bits_from_indices(list(range(1, 64, 2))[9:]),
        "ISIC_TE_KNOWN_DUP": _bits_from_indices(list(range(16, 48))),
        "ISIC_VA_KNOWN_REF": _bits_from_indices(list(range(8, 40))),
        "ISIC_TE_VAL_DUP": _bits_from_indices(list(range(8, 40))),
    }

    embeddings = {
        "ISIC_TR_KNOWN": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "ISIC_TR_MISS_A": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        "ISIC_TR_MISS_B": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
        "ISIC_TR_MISS_C": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        "ISIC_TE_PHASH_TRUE": np.array([0.90, 0.43589, 0.0, 0.0], dtype=np.float32),
        "ISIC_TE_VIGNETTE_FP": np.array([0.25, 0.0, -0.968246, 0.0], dtype=np.float32),
        "ISIC_VA_COS": np.array([0.05, 0.998, 0.0, 0.0], dtype=np.float32),
        "ISIC_TE_SPLIT_NO_JOINT": np.array([0.0, 0.0, 0.95, 0.31225], dtype=np.float32),
        "ISIC_VA_JOINT": np.array([0.31225, 0.0, 0.0, 0.95], dtype=np.float32),
        "ISIC_TE_KNOWN_DUP": np.array([0.0, 0.99, 0.141, 0.0], dtype=np.float32),
        "ISIC_VA_KNOWN_REF": np.array([-0.8, 0.6, 0.0, 0.0], dtype=np.float32),
        "ISIC_TE_VAL_DUP": np.array([-0.8, 0.6, 0.0, 0.0], dtype=np.float32),
    }

    out_csv = tmp_path / "tables" / "audit.csv"
    report, audit_df = run_leakage_audit(
        raw_dir=tmp_path,
        output_csv=out_csv,
        phash_max_dist=6,
        phash_cosine_min_sim=0.85,
        cosine_min_sim=0.96,
        joint_phash_max_dist=10,
        cv_splits=0,
        expected_splits={"train": 4, "val": 3, "test": 5},
        precomputed_embeddings=embeddings,
        precomputed_phashes=phashes,
    )

    summary_json = tmp_path / "tables" / "audit_summary.json"
    assert out_csv.is_file()
    assert summary_json.is_file()
    persisted = load_json(summary_json)
    assert persisted["thresholds"]["phash_cosine_min_sim"] == 0.85
    assert tuple(audit_df.columns) == AUDIT_CSV_COLUMNS

    assert "ISIC_VA_KNOWN_REF" not in set(audit_df["query_image"])
    assert report.flagged_counts_by_split == {"val": 2, "test": 3, "total": 5}
    assert set(report.suspected_test_images) == {
        "ISIC_TE_PHASH_TRUE",
        "ISIC_TE_KNOWN_DUP",
        "ISIC_TE_VAL_DUP",
    }

    by_pair = audit_df.set_index(["query_image", "reference_split"])

    row_phash = by_pair.loc[("ISIC_TE_PHASH_TRUE", "train")]
    assert bool(row_phash["is_suspected_duplicate"]) is True
    assert row_phash["matched_image"] == "ISIC_TR_KNOWN"
    assert bool(row_phash["same_label"]) is False
    assert row_phash["flag_reason"] == "phash"

    row_vignette = by_pair.loc[("ISIC_TE_VIGNETTE_FP", "train")]
    assert bool(row_vignette["is_suspected_duplicate"]) is False
    assert int(row_vignette["min_phash_distance"]) == 4
    assert row_vignette["flag_reason"] == "none"

    row_no_joint = by_pair.loc[("ISIC_TE_SPLIT_NO_JOINT", "train")]
    assert bool(row_no_joint["is_suspected_duplicate"]) is False

    row_joint = by_pair.loc[("ISIC_VA_JOINT", "train")]
    assert bool(row_joint["is_suspected_duplicate"]) is True
    assert row_joint["flag_reason"] == "joint"

    row_val_dup = by_pair.loc[("ISIC_TE_VAL_DUP", "val")]
    assert bool(row_val_dup["is_suspected_duplicate"]) is True
    assert row_val_dup["audit_scope"] == "test_missing_vs_all_val"
    assert row_val_dup["matched_image"] == "ISIC_VA_KNOWN_REF"


def test_flagged_ranking_prioritizes_cosine_and_smaller_phash_without_masking(
    tmp_path: Path,
) -> None:
    rows = [
        ("ISIC_TR_PH2", "NV", "train", "HAM_01"),
        ("ISIC_TR_PH5", "NV", "train", "HAM_02"),
        ("ISIC_TR_HIGH_COS", "BCC", "train", "HAM_03"),
        ("ISIC_TR_MOD_PH2", "BCC", "train", "HAM_04"),
        ("ISIC_TE_PREFER_PH2", "NV", "test", np.nan),
        ("ISIC_VA_PREFER_COS", "BCC", "val", np.nan),
    ]
    df = _make_labels_df(rows)
    df.to_csv(tmp_path / "labels.csv", index=False)

    q1_bits = list(range(0, 32))
    q2_bits = list(range(32, 64))
    phashes = {
        "ISIC_TE_PREFER_PH2": _bits_from_indices(q1_bits),
        "ISIC_TR_PH2": _bits_from_indices(q1_bits[:30]),
        "ISIC_TR_PH5": _bits_from_indices(q1_bits[:27]),
        "ISIC_VA_PREFER_COS": _bits_from_indices(q2_bits),
        "ISIC_TR_HIGH_COS": _bits_from_indices(q2_bits[:10]),
        "ISIC_TR_MOD_PH2": _bits_from_indices(q2_bits[:30]),
    }
    embeddings = {
        "ISIC_TE_PREFER_PH2": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "ISIC_TR_PH2": np.array([0.86, 0.510294, 0.0, 0.0], dtype=np.float32),
        "ISIC_TR_PH5": np.array([0.91, 0.414608, 0.0, 0.0], dtype=np.float32),
        "ISIC_VA_PREFER_COS": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
        "ISIC_TR_HIGH_COS": np.array([0.0, 0.0, 0.99, 0.141067], dtype=np.float32),
        "ISIC_TR_MOD_PH2": np.array([0.0, 0.0, 0.86, 0.510294], dtype=np.float32),
    }

    _, audit_df = run_leakage_audit(
        raw_dir=tmp_path,
        output_csv=None,
        phash_max_dist=6,
        phash_cosine_min_sim=0.85,
        cosine_min_sim=0.96,
        joint_phash_max_dist=10,
        cv_splits=0,
        expected_splits=None,
        precomputed_embeddings=embeddings,
        precomputed_phashes=phashes,
    )
    by_query = audit_df.set_index("query_image")

    q1_row = by_query.loc["ISIC_TE_PREFER_PH2"]
    assert q1_row["matched_image"] == "ISIC_TR_PH2"
    assert int(q1_row["matched_phash_distance"]) == 2
    assert q1_row["flag_reason"] == "phash"

    q2_row = by_query.loc["ISIC_VA_PREFER_COS"]
    assert q2_row["matched_image"] == "ISIC_TR_HIGH_COS"
    assert q2_row["flag_reason"] == "cosine"


def test_run_leakage_audit_auto_calibrates_strictly_on_train_lesions(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    rows: list[tuple[str, str, str, object]] = []
    embeddings: dict[str, NDArray[np.float32]] = {}
    phashes: dict[str, NDArray[np.uint8]] = {}

    for idx in range(110):
        img_id = f"ISIC_TR_{idx:04d}"
        lesion_id = f"HAM_{idx:04d}"
        label = "MEL" if idx % 2 == 0 else "NV"
        rows.append((img_id, label, "train", lesion_id))
        embeddings[img_id] = rng.normal(size=32).astype(np.float32)
        phashes[img_id] = np.packbits((rng.random(64) > 0.5).astype(np.uint8))

    rows.append(("ISIC_TR_SIB", "MEL", "train", "HAM_0000"))
    embeddings["ISIC_TR_SIB"] = embeddings["ISIC_TR_0000"] + 0.12 * rng.normal(size=32).astype(np.float32)
    phashes["ISIC_TR_SIB"] = phashes["ISIC_TR_0000"].copy()

    rows.append(("ISIC_VA_0001", "NV", "val", np.nan))
    embeddings["ISIC_VA_0001"] = rng.normal(size=32).astype(np.float32)
    phashes["ISIC_VA_0001"] = np.packbits((rng.random(64) > 0.5).astype(np.uint8))

    rows.append(("ISIC_TE_0001", "BCC", "test", np.nan))
    embeddings["ISIC_TE_0001"] = rng.normal(size=32).astype(np.float32)
    phashes["ISIC_TE_0001"] = np.packbits((rng.random(64) > 0.5).astype(np.uint8))

    df = _make_labels_df(rows)
    df.to_csv(tmp_path / "labels.csv", index=False)

    report_a, _ = run_leakage_audit(
        raw_dir=tmp_path,
        output_csv=None,
        cosine_min_sim=None,
        phash_cosine_min_sim=None,
        cv_splits=5,
        expected_splits=None,
        precomputed_embeddings=embeddings,
        precomputed_phashes=phashes,
    )
    assert report_a.train_reference.n_sampled_inter_queries == 111
    assert report_a.train_reference.n_intra_queries == 2
    assert 0.94 <= report_a.thresholds.cosine_min_sim <= 0.995
    assert 0.80 <= report_a.thresholds.phash_cosine_min_sim <= 0.90

    df_flipped = df.copy()
    df_flipped.loc[df_flipped["split"] != "train", "label"] = "SCC"
    df_flipped.to_csv(tmp_path / "labels.csv", index=False)

    embeddings_perturbed = dict(embeddings)
    phashes_perturbed = dict(phashes)
    embeddings_perturbed["ISIC_VA_0001"] = embeddings["ISIC_TR_0000"].copy()
    embeddings_perturbed["ISIC_TE_0001"] = embeddings["ISIC_TR_0000"].copy()
    phashes_perturbed["ISIC_VA_0001"] = phashes["ISIC_TR_0000"].copy()
    phashes_perturbed["ISIC_TE_0001"] = phashes["ISIC_TR_0000"].copy()

    report_b, _ = run_leakage_audit(
        raw_dir=tmp_path,
        output_csv=None,
        cosine_min_sim=None,
        phash_cosine_min_sim=None,
        cv_splits=5,
        expected_splits=None,
        precomputed_embeddings=embeddings_perturbed,
        precomputed_phashes=phashes_perturbed,
    )
    assert report_b.train_reference == report_a.train_reference
    assert report_b.thresholds == report_a.thresholds


def test_cli_metadata_only_and_npz_backed_audit(tmp_path: Path) -> None:
    rows = [
        ("ISIC_TR1", "MEL", "train", "HAM_001"),
        ("ISIC_TR2", "NV", "train", "HAM_002"),
        ("ISIC_TR3", "MEL", "train", np.nan),
        ("ISIC_TR4", "NV", "train", np.nan),
        ("ISIC_VA1", "MEL", "val", np.nan),
        ("ISIC_TE1", "NV", "test", np.nan),
    ]
    rng = np.random.default_rng(7)
    patterns = [rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8) for _ in rows]
    raw_dir = tmp_path / "raw"
    df = _write_textured_rgb_dataset(raw_dir, rows, patterns)

    emb_dir = tmp_path / "embeddings"
    emb_dir.mkdir(parents=True)
    for split_name in config.SPLIT_NAMES:
        sub = df.loc[df["split"] == split_name]
        vecs = rng.normal(size=(len(sub), 8)).astype(np.float32)
        np.savez(
            emb_dir / f"mobilenetv3_large_100_{split_name}.npz",
            embeddings=vecs,
            image_ids=sub["image"].to_numpy(dtype=str),
            labels=sub["label"].map(config.CLASS_TO_IDX).to_numpy(dtype=np.int64),
        )

    out_csv = tmp_path / "out" / "missing_lesion_audit.csv"
    exit_meta = main(
        [
            "--raw-dir",
            str(raw_dir),
            "--output-csv",
            str(out_csv),
            "--cv-splits",
            "2",
            "--no-verify-split-counts",
            "--metadata-only",
        ]
    )
    assert exit_meta == 0
    assert not out_csv.exists()

    exit_full = main(
        [
            "--raw-dir",
            str(raw_dir),
            "--embeddings-dir",
            str(emb_dir),
            "--output-csv",
            str(out_csv),
            "--cv-splits",
            "2",
            "--workers",
            "2",
            "--no-verify-split-counts",
        ]
    )
    assert exit_full == 0
    assert out_csv.is_file()
    assert (tmp_path / "out" / "missing_lesion_audit_summary.json").is_file()
    written = pd.read_csv(out_csv)
    assert len(written) >= 2

    with pytest.raises(SystemExit):
        parse_args(["--phash-max-dist", "99"])


@pytest.mark.slow
def test_generated_missing_lesion_audit_artifacts_match_contract() -> None:
    if not DEFAULT_AUDIT_CSV_PATH.is_file():
        pytest.skip("missing_lesion_audit.csv has not been generated yet.")

    audit_df = pd.read_csv(DEFAULT_AUDIT_CSV_PATH, keep_default_na=False)
    assert tuple(audit_df.columns) == AUDIT_CSV_COLUMNS
    assert not audit_df.duplicated(subset=["query_image", "reference_split"]).any()
    assert set(audit_df["query_split"].unique()) <= {"val", "test"}
    assert set(audit_df["reference_split"].unique()) <= {"train", "val"}

    primary = audit_df.loc[audit_df["audit_scope"] == "eval_missing_vs_all_train"]
    assert len(primary) == 417
    assert int((primary["query_split"] == "val").sum()) == 206
    assert int((primary["query_split"] == "test").sum()) == 211
    assert primary["query_cluster_id"].str.startswith(config.SINGLETON_CLUSTER_PREFIX).all()

    secondary = audit_df.loc[audit_df["audit_scope"] != "eval_missing_vs_all_train"]
    if not secondary.empty:
        assert secondary["is_suspected_duplicate"].astype(bool).all()

    assert audit_df["matched_phash_distance"].between(0, 64).all()
    assert audit_df["min_phash_distance"].between(0, 64).all()
    assert audit_df["matched_cosine_similarity"].between(-1.0, 1.0).all()
    assert audit_df["max_cosine_similarity"].between(-1.0, 1.0).all()

    assert DEFAULT_AUDIT_SUMMARY_JSON_PATH.is_file()
    summary = load_json(DEFAULT_AUDIT_SUMMARY_JSON_PATH)
    phash_cos_floor = float(summary["thresholds"]["phash_cosine_min_sim"])
    phash_flagged = audit_df.loc[audit_df["flag_reason"] == "phash"]
    if not phash_flagged.empty:
        valid_phash_flag = (phash_flagged["matched_phash_distance"] == 0) | (
            phash_flagged["matched_cosine_similarity"] >= phash_cos_floor
        )
        assert valid_phash_flag.all()


def test_compute_image_phashes_handles_empty_df_corrupt_image_and_missing_imagehash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_df = _make_labels_df([])
    empty_out = compute_image_phashes(empty_df, raw_dir=tmp_path, max_workers=1)
    assert empty_out.shape == (0, 8)
    assert empty_out.dtype == np.uint8

    df = _make_labels_df([("ISIC_0001", "MEL", "train", "HAM_00001")])
    corrupt_path = tmp_path / str(df.loc[0, "image_path"])
    corrupt_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_path.write_bytes(b"not-a-valid-image")

    with pytest.raises(LeakageAuditError, match="Corrupted image"):
        compute_image_phashes(df, raw_dir=tmp_path, max_workers=1)

    abs_df = df.copy()
    abs_df.loc[0, "image_path"] = str(corrupt_path.resolve())
    with pytest.raises(LeakageAuditError, match="relative|Invalid image_path"):
        compute_image_phashes(abs_df, raw_dir=tmp_path, max_workers=1)

    monkeypatch.setitem(sys.modules, "imagehash", None)
    with pytest.raises(LeakageAuditError, match="imagehash"):
        compute_image_phashes(df, raw_dir=tmp_path, max_workers=1)


def test_load_h2_embeddings_rejects_nan_inf_corrupt_npz_bad_shape_and_invalid_labels(
    tmp_path: Path,
) -> None:
    df = _make_labels_df(
        [
            ("ISIC_TR1", "MEL", "train", "HAM_001"),
            ("ISIC_V1", "NV", "val", np.nan),
            ("ISIC_TE1", "BCC", "test", "BCN_002"),
        ]
    )
    emb_dir = tmp_path / "embeddings"
    emb_dir.mkdir(parents=True)

    def _write_valid_cache() -> None:
        for split_name, img_id, label in (
            ("train", "ISIC_TR1", "MEL"),
            ("val", "ISIC_V1", "NV"),
            ("test", "ISIC_TE1", "BCC"),
        ):
            np.savez(
                emb_dir / f"mobilenetv3_large_100_{split_name}.npz",
                embeddings=np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
                image_ids=np.array([img_id]),
                labels=np.array([config.CLASS_TO_IDX[label]], dtype=np.int64),
            )

    _write_valid_cache()
    bad_label_df = df.copy()
    bad_label_df.loc[0, "label"] = "UNKNOWN_CLASS"
    with pytest.raises(LeakageAuditError, match="Unexpected class labels"):
        load_h2_embeddings(bad_label_df, embeddings_dir=emb_dir)

    np.savez(
        emb_dir / "mobilenetv3_large_100_train.npz",
        embeddings=np.array([[np.nan, 1.0, 2.0]], dtype=np.float32),
        image_ids=np.array(["ISIC_TR1"]),
        labels=np.array([config.CLASS_TO_IDX["MEL"]], dtype=np.int64),
    )
    with pytest.raises(LeakageAuditError, match="NaN or infinite"):
        load_h2_embeddings(df, embeddings_dir=emb_dir)

    np.savez(
        emb_dir / "mobilenetv3_large_100_train.npz",
        embeddings=np.array([1.0, 2.0, 3.0], dtype=np.float32),
        image_ids=np.array(["ISIC_TR1"]),
        labels=np.array([config.CLASS_TO_IDX["MEL"]], dtype=np.int64),
    )
    with pytest.raises(LeakageAuditError, match="2D embeddings"):
        load_h2_embeddings(df, embeddings_dir=emb_dir)

    _write_valid_cache()
    np.savez(
        emb_dir / "mobilenetv3_large_100_val.npz",
        embeddings=np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32),
        image_ids=np.array(["ISIC_V1"]),
        labels=np.array([config.CLASS_TO_IDX["NV"]], dtype=np.int64),
    )
    with pytest.raises(LeakageAuditError, match="mismatches"):
        load_h2_embeddings(df, embeddings_dir=emb_dir)

    _write_valid_cache()
    (emb_dir / "mobilenetv3_large_100_test.npz").write_bytes(b"corrupted-zip-bytes")
    with pytest.raises(LeakageAuditError, match="could not be loaded safely"):
        load_h2_embeddings(df, embeddings_dir=emb_dir)


def test_run_leakage_audit_validates_precomputed_inputs_and_atomic_write_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = _make_labels_df(
        [
            ("ISIC_TR1", "MEL", "train", "HAM_001"),
            ("ISIC_VA1", "NV", "val", np.nan),
            ("ISIC_TE1", "BCC", "test", np.nan),
        ]
    )
    df.to_csv(tmp_path / "labels.csv", index=False)

    valid_phashes: dict[str, NDArray[np.uint8] | imagehash.ImageHash] = {
        "ISIC_TR1": _bits_from_indices([0, 1, 2]),
        "ISIC_VA1": _bits_from_indices([10, 11, 12]),
        "ISIC_TE1": _bits_from_indices([20, 21, 22]),
    }
    valid_embs: dict[str, NDArray[np.float32]] = {
        "ISIC_TR1": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "ISIC_VA1": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "ISIC_TE1": np.array([0.0, 0.0, 1.0], dtype=np.float32),
    }

    bad_hash = imagehash.ImageHash(np.zeros((16, 16), dtype=bool))
    bad_phashes = dict(valid_phashes)
    bad_phashes["ISIC_TE1"] = bad_hash
    with pytest.raises(LeakageAuditError, match="64-bit ImageHash"):
        run_leakage_audit(
            raw_dir=tmp_path,
            output_csv=None,
            cv_splits=0,
            expected_splits=None,
            precomputed_embeddings=valid_embs,
            precomputed_phashes=bad_phashes,
        )

    bad_embs = dict(valid_embs)
    bad_embs["ISIC_TE1"] = np.array([np.inf, 0.0, 0.0], dtype=np.float32)
    with pytest.raises(LeakageAuditError, match="NaN or infinite"):
        run_leakage_audit(
            raw_dir=tmp_path,
            output_csv=None,
            cv_splits=0,
            expected_splits=None,
            precomputed_embeddings=bad_embs,
            precomputed_phashes=valid_phashes,
        )

    out_dir = tmp_path / "out"
    out_csv = out_dir / "audit.csv"
    out_dir.mkdir(parents=True)
    out_csv.write_text("existing-content\n", encoding="utf-8")

    def _fail_replace(src: object, dst: object) -> None:
        raise OSError("simulated atomic replace failure")

    monkeypatch.setattr(os, "replace", _fail_replace)
    with pytest.raises(OSError, match="simulated atomic replace failure"):
        run_leakage_audit(
            raw_dir=tmp_path,
            output_csv=out_csv,
            cv_splits=0,
            expected_splits=None,
            precomputed_embeddings=valid_embs,
            precomputed_phashes=valid_phashes,
        )

    assert out_csv.read_text(encoding="utf-8") == "existing-content\n"
    assert list(out_dir.glob("*.tmp")) == []


def test_extract_timm_embeddings_rejects_bad_args_corrupt_image_and_missing_timm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = _make_labels_df([("ISIC_0001", "MEL", "train", "HAM_001")])
    corrupt_path = tmp_path / str(df.loc[0, "image_path"])
    corrupt_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_path.write_bytes(b"corrupt")

    with pytest.raises(ValueError, match="batch_size"):
        extract_timm_embeddings(df, raw_dir=tmp_path, batch_size=0, device="cpu")
    with pytest.raises(ValueError, match="Unsupported device"):
        extract_timm_embeddings(df, raw_dir=tmp_path, device="tpu")

    with pytest.raises(LeakageAuditError, match="Corrupted image"):
        extract_timm_embeddings(df, raw_dir=tmp_path, pretrained=False, device="cpu", max_workers=1)

    monkeypatch.setitem(sys.modules, "timm", None)
    with pytest.raises(LeakageAuditError, match="timm"):
        extract_timm_embeddings(df, raw_dir=tmp_path, pretrained=False, device="cpu")


def test_cli_returns_nonzero_on_audit_errors_and_metadata_only_skips_imagehash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exit_missing = main(["--raw-dir", str(tmp_path / "missing_dir"), "--metadata-only"])
    assert exit_missing == 1

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)
    df = _make_labels_df(
        [
            ("ISIC_TR1", "MEL", "train", "HAM_001"),
            ("ISIC_TR2", "NV", "train", "HAM_002"),
            ("ISIC_TR3", "MEL", "train", np.nan),
            ("ISIC_TR4", "NV", "train", np.nan),
            ("ISIC_VA1", "MEL", "val", "BCN_001"),
            ("ISIC_TE1", "NV", "test", np.nan),
        ]
    )
    df.to_csv(raw_dir / "labels.csv", index=False)

    monkeypatch.setitem(sys.modules, "imagehash", None)
    exit_meta = main(
        [
            "--raw-dir",
            str(raw_dir),
            "--cv-splits",
            "2",
            "--no-verify-split-counts",
            "--metadata-only",
        ]
    )
    assert exit_meta == 0

    leaky_df = _make_labels_df(
        [
            ("ISIC_TR1", "MEL", "train", "LEAK_01"),
            ("ISIC_TR2", "NV", "train", "HAM_002"),
            ("ISIC_VA1", "MEL", "val", "LEAK_01"),
        ]
    )
    leaky_df.to_csv(raw_dir / "labels.csv", index=False)
    exit_leaky = main(
        [
            "--raw-dir",
            str(raw_dir),
            "--cv-splits",
            "2",
            "--no-verify-split-counts",
            "--metadata-only",
        ]
    )
    assert exit_leaky == 1

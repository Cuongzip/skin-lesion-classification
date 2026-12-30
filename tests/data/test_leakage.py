"""Unit and integration tests for W0.2 leakage verification, singleton clusters, and train CV."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data.leakage_check import (
    LeakageAuditError,
    assign_cluster_ids,
    load_verified_labels,
    make_train_cv_splits,
    verify_zero_leakage,
)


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


def test_assign_cluster_ids_maps_missing_to_singleton_and_handles_duplicate_index() -> None:
    df = _make_labels_df(
        [
            ("ISIC_0001", "MEL", "train", "HAM_00001"),
            ("ISIC_0002", "MEL", "train", "  HAM_00001  "),
            ("ISIC_0003", "NV", "val", np.nan),
            ("ISIC_0004", "BCC", "test", ""),
            ("ISIC_0005", "AK", "test", "   "),
        ],
    )
    df.index = pd.Index([10, 10, 20, 30, 30])

    clusters = assign_cluster_ids(df)
    assert clusters.name == "cluster_id"
    assert list(clusters.index) == [10, 10, 20, 30, 30]
    assert list(clusters) == [
        "HAM_00001",
        "HAM_00001",
        "singleton_ISIC_0003",
        "singleton_ISIC_0004",
        "singleton_ISIC_0005",
    ]


@pytest.mark.parametrize(
    "bad_placeholder",
    ["unknown", "UNKNOWN", "nan", "None", "null", "missing"],
)
def test_assign_cluster_ids_rejects_fillna_placeholders(bad_placeholder: str) -> None:
    df = _make_labels_df(
        [
            ("ISIC_0001", "MEL", "train", "HAM_00001"),
            ("ISIC_0002", "NV", "val", bad_placeholder),
        ],
    )
    with pytest.raises(LeakageAuditError, match="placeholder"):
        assign_cluster_ids(df)


def test_assign_cluster_ids_rejects_singleton_prefix_collision_and_duplicate_images() -> None:
    collision_df = _make_labels_df(
        [
            ("ISIC_0001", "MEL", "train", "singleton_ISIC_0002"),
            ("ISIC_0002", "NV", "val", np.nan),
        ],
    )
    with pytest.raises(LeakageAuditError, match="singleton_"):
        assign_cluster_ids(collision_df)

    dup_img_df = _make_labels_df(
        [
            ("ISIC_0001", "MEL", "train", "HAM_00001"),
            ("ISIC_0001", "NV", "val", "HAM_00002"),
        ],
    )
    with pytest.raises(LeakageAuditError, match="duplicate"):
        assign_cluster_ids(dup_img_df)


def test_verify_zero_leakage_passes_clean_splits_and_catches_all_pair_overlaps() -> None:
    clean_df = _make_labels_df(
        [
            ("ISIC_0001", "MEL", "train", "HAM_00001"),
            ("ISIC_0002", "MEL", "train", "HAM_00001"),
            ("ISIC_0003", "NV", "train", np.nan),
            ("ISIC_0004", "NV", "val", "BCN_00002"),
            ("ISIC_0005", "BCC", "val", np.nan),
            ("ISIC_0006", "SCC", "test", "MSK4_0003"),
        ],
    )
    report = verify_zero_leakage(
        clean_df,
        expected_splits={"train": 3, "val": 2, "test": 1},
    )
    assert report.total_rows == 6
    assert report.split_counts == {"train": 3, "val": 2, "test": 1}
    assert report.missing_lesion_counts == {"train": 1, "val": 1, "test": 0, "total": 2}
    assert report.unique_known_lesions == {"train": 1, "val": 1, "test": 1, "total": 3}
    assert report.unique_clusters == {"train": 2, "val": 2, "test": 1, "total": 5}

    for split_a, split_b in (("train", "val"), ("train", "test"), ("val", "test")):
        rows = [
            (
                "ISIC_0001",
                "MEL",
                "train",
                "SHARED_99" if "train" in (split_a, split_b) else "HAM_1",
            ),
            (
                "ISIC_0002",
                "NV",
                "val",
                "SHARED_99" if "val" in (split_a, split_b) else "BCN_2",
            ),
            (
                "ISIC_0003",
                "BCC",
                "test",
                "SHARED_99" if "test" in (split_a, split_b) else "MSK_3",
            ),
        ]
        leaky_df = _make_labels_df(rows)
        with pytest.raises(LeakageAuditError, match="SHARED_99"):
            verify_zero_leakage(leaky_df, expected_splits=None)


def test_load_verified_labels_attaches_cluster_id_and_h1_label_idx(tmp_path: Path) -> None:
    csv_path = tmp_path / "labels.csv"
    df = _make_labels_df(
        [
            ("ISIC_0001", "MEL", "train", "HAM_00001"),
            ("ISIC_0002", "SCC", "val", np.nan),
            ("ISIC_0003", "NV", "test", "BCN_00009"),
        ],
    )
    df.to_csv(csv_path, index=False)

    loaded = load_verified_labels(
        csv_path,
        expected_splits={"train": 1, "val": 1, "test": 1},
    )
    assert list(loaded["cluster_id"]) == ["HAM_00001", "singleton_ISIC_0002", "BCN_00009"]
    assert list(loaded["label_idx"]) == [
        config.CLASS_TO_IDX["MEL"],
        config.CLASS_TO_IDX["SCC"],
        config.CLASS_TO_IDX["NV"],
    ]
    assert loaded["label_idx"].dtype == np.int64

    bad_csv = tmp_path / "bad_labels.csv"
    df.drop(columns=["anatom_site_general"]).to_csv(bad_csv, index=False)
    with pytest.raises(LeakageAuditError, match="columns"):
        load_verified_labels(bad_csv, expected_splits=None)


def test_make_train_cv_splits_keeps_lesion_clusters_disjoint_and_deterministic() -> None:
    rows: list[tuple[str, str, str, object]] = []
    for idx in range(6):
        label = "MEL" if idx % 2 == 0 else "NV"
        lesion = f"HAM_00{idx}"
        rows.append((f"ISIC_A{idx}_1", label, "train", lesion))
        rows.append((f"ISIC_A{idx}_2", label, "train", lesion))
        rows.append((f"ISIC_S{idx}", label, "train", np.nan))

    train_df = _make_labels_df(rows)
    clusters = assign_cluster_ids(train_df)

    folds_first = make_train_cv_splits(train_df, n_splits=3, shuffle=True, seed=42)
    folds_second = make_train_cv_splits(train_df, n_splits=3, shuffle=True, seed=42)
    assert len(folds_first) == 3

    seen_val: list[int] = []
    for (tr_a, va_a), (tr_b, va_b) in zip(folds_first, folds_second, strict=True):
        assert np.array_equal(tr_a, tr_b)
        assert np.array_equal(va_a, va_b)
        assert set(tr_a).isdisjoint(set(va_a))
        tr_clusters = set(clusters.iloc[tr_a])
        va_clusters = set(clusters.iloc[va_a])
        assert tr_clusters.isdisjoint(va_clusters)
        seen_val.extend(va_a.tolist())

    assert sorted(seen_val) == list(range(len(train_df)))


def test_make_train_cv_splits_rejects_non_train_rows_and_invalid_n_splits() -> None:
    mixed_df = _make_labels_df(
        [
            ("ISIC_0001", "MEL", "train", "HAM_00001"),
            ("ISIC_0002", "NV", "val", "BCN_00002"),
            ("ISIC_0003", "MEL", "train", np.nan),
        ],
    )
    with pytest.raises(LeakageAuditError, match="train"):
        make_train_cv_splits(mixed_df, n_splits=2)

    train_only = mixed_df.loc[mixed_df["split"] == "train"].copy()
    with pytest.raises(ValueError, match="n_splits"):
        make_train_cv_splits(train_only, n_splits=1)

    with pytest.raises(LeakageAuditError, match="empty"):
        make_train_cv_splits(train_only.iloc[0:0], n_splits=2)


def test_leakage_check_import_stays_isolated_from_duplicate_audit() -> None:
    probe = (
        "import sys; "
        "from src.data.leakage_check import assign_cluster_ids, verify_zero_leakage; "
        "assert 'src.data.duplicate_audit' not in sys.modules; "
        "assert 'imagehash' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=config.PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.slow
def test_real_labels_zero_leakage_singleton_clusters_and_train_cv() -> None:
    if not config.LABELS_CSV_PATH.is_file():
        pytest.skip("Raw dataset labels.csv is not staged locally.")

    loaded = load_verified_labels(config.LABELS_CSV_PATH)
    report = verify_zero_leakage(loaded)
    assert report.total_rows == config.EXPECTED_TOTAL_IMAGES
    assert report.split_counts == config.EXPECTED_SPLIT_COUNTS
    assert report.missing_lesion_counts == {
        "train": 1_667,
        "val": 206,
        "test": 211,
        "total": 2_084,
    }
    singleton_mask = loaded["cluster_id"].str.startswith(config.SINGLETON_CLUSTER_PREFIX)
    assert int(singleton_mask.sum()) == 2_084

    train_df = loaded.loc[loaded["split"] == "train"].reset_index(drop=True)
    folds = make_train_cv_splits(train_df, n_splits=5, shuffle=True, seed=config.DEFAULT_SEED)
    assert len(folds) == 5


@pytest.mark.parametrize("literal_placeholder", ["nan", "null", "NA", "None", "unknown"])
def test_load_verified_labels_rejects_csv_literal_placeholders_and_missing_file(
    tmp_path: Path,
    literal_placeholder: str,
) -> None:
    csv_path = tmp_path / "labels.csv"
    df = _make_labels_df(
        [
            ("ISIC_0001", "MEL", "train", "HAM_00001"),
            ("ISIC_0002", "NV", "val", literal_placeholder),
            ("ISIC_0003", "BCC", "test", ""),
        ],
    )
    df.to_csv(csv_path, index=False)

    with pytest.raises(LeakageAuditError, match="placeholder"):
        load_verified_labels(csv_path, expected_splits=None)

    with pytest.raises(LeakageAuditError, match="Missing labels.csv"):
        load_verified_labels(tmp_path / "does_not_exist.csv", expected_splits=None)


def test_assign_cluster_ids_handles_empty_df_and_rejects_invalid_columns_or_images() -> None:
    empty_df = _make_labels_df([])
    empty_clusters = assign_cluster_ids(empty_df)
    assert empty_clusters.name == "cluster_id"
    assert empty_clusters.empty

    with pytest.raises(LeakageAuditError, match="Missing required columns"):
        assign_cluster_ids(empty_df.drop(columns=["lesion_id"]))

    null_img_df = _make_labels_df([("ISIC_0001", "MEL", "train", "HAM_00001")])
    null_img_df.loc[0, "image"] = np.nan
    with pytest.raises(LeakageAuditError, match="missing values"):
        assign_cluster_ids(null_img_df)

    blank_img_df = _make_labels_df([("   ", "MEL", "train", "HAM_00001")])
    with pytest.raises(LeakageAuditError, match="empty"):
        assign_cluster_ids(blank_img_df)


def test_verify_zero_leakage_rejects_empty_df_and_invalid_splits_or_labels() -> None:
    empty_df = _make_labels_df([])
    with pytest.raises(LeakageAuditError, match="empty"):
        verify_zero_leakage(empty_df, expected_splits=None)

    with pytest.raises(LeakageAuditError, match="Missing required columns"):
        verify_zero_leakage(empty_df.drop(columns=["split"]), expected_splits=None)

    mixed_split_df = _make_labels_df(
        [
            ("ISIC_0001", "MEL", "train", "HAM_00001"),
            ("ISIC_0002", "NV", "holdout", "BCN_00002"),
        ]
    )
    mixed_split_df["split"] = mixed_split_df["split"].astype(object)
    mixed_split_df.loc[0, "split"] = 123
    with pytest.raises(LeakageAuditError, match="Unexpected split"):
        verify_zero_leakage(mixed_split_df, expected_splits=None)

    mixed_label_df = _make_labels_df(
        [
            ("ISIC_0001", "MEL", "train", "HAM_00001"),
            ("ISIC_0002", "BAD_CLASS", "val", "BCN_00002"),
        ]
    )
    mixed_label_df["label"] = mixed_label_df["label"].astype(object)
    mixed_label_df.loc[0, "label"] = 999
    with pytest.raises(LeakageAuditError, match="Unexpected class labels"):
        verify_zero_leakage(mixed_label_df, expected_splits=None)

    null_label_df = _make_labels_df([("ISIC_0001", "MEL", "train", "HAM_00001")])
    null_label_df.loc[0, "label"] = np.nan
    with pytest.raises(LeakageAuditError, match="missing values"):
        verify_zero_leakage(null_label_df, expected_splits=None)


def test_make_train_cv_splits_edge_cases_and_missing_sklearn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    few_clusters_df = _make_labels_df(
        [
            ("ISIC_0001", "MEL", "train", "HAM_00001"),
            ("ISIC_0002", "MEL", "train", "HAM_00001"),
            ("ISIC_0003", "NV", "train", "HAM_00002"),
            ("ISIC_0004", "NV", "train", "HAM_00002"),
        ]
    )
    with pytest.raises(LeakageAuditError, match="unique clusters"):
        make_train_cv_splits(few_clusters_df, n_splits=3)

    unshuffled_df = _make_labels_df(
        [
            ("ISIC_0001", "MEL", "train", "HAM_00001"),
            ("ISIC_0002", "MEL", "train", "HAM_00002"),
            ("ISIC_0003", "NV", "train", "HAM_00003"),
            ("ISIC_0004", "NV", "train", "HAM_00004"),
        ]
    )
    unshuffled = make_train_cv_splits(unshuffled_df, n_splits=2, shuffle=False)
    assert len(unshuffled) == 2

    bad_label_df = _make_labels_df(
        [
            ("ISIC_0001", "MEL", "train", "HAM_00001"),
            ("ISIC_0002", "NOT_A_CLASS", "train", "HAM_00002"),
        ]
    )
    with pytest.raises(LeakageAuditError, match="Unexpected class labels"):
        make_train_cv_splits(bad_label_df, n_splits=2)

    monkeypatch.setitem(sys.modules, "sklearn.model_selection", None)
    with pytest.raises(LeakageAuditError, match="scikit-learn"):
        make_train_cv_splits(few_clusters_df, n_splits=2)

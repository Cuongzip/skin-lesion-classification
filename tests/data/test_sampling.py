"""Unit tests for neutral train-only stratified sampling helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data.eda import stratified_train_sample_indices as eda_reexport
from src.data.sampling import stratified_train_sample_indices


def test_eda_reexports_neutral_sampling_helper() -> None:
    assert eda_reexport is stratified_train_sample_indices


def test_stratified_train_sample_indices_validation_guards() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        stratified_train_sample_indices(pd.DataFrame({"label": ["NV", "MEL"]}), sample_size=2)

    mixed_df = pd.DataFrame({"label": ["NV", "MEL"], "split": ["train", "val"]})
    with pytest.raises(ValueError, match="split == 'train'"):
        stratified_train_sample_indices(mixed_df, sample_size=2)

    train_df = pd.DataFrame(
        {
            "label": list(config.CLASS_NAMES) * 2,
            "split": ["train"] * (len(config.CLASS_NAMES) * 2),
        }
    )
    with pytest.raises(ValueError, match="sample_size must be >= 2"):
        stratified_train_sample_indices(train_df, sample_size=1)
    with pytest.raises(ValueError, match="smaller than class count"):
        stratified_train_sample_indices(train_df, sample_size=len(config.CLASS_NAMES) - 1)


def test_stratified_train_sample_indices_deterministic_sorted_and_passthrough() -> None:
    small_df = pd.DataFrame({"label": ["NV", "MEL", "BCC"], "split": ["train", "train", "train"]})
    assert np.array_equal(
        stratified_train_sample_indices(small_df, sample_size=3, seed=42),
        np.array([0, 1, 2], dtype=np.int64),
    )
    assert np.array_equal(
        stratified_train_sample_indices(small_df, sample_size=10, seed=42),
        np.array([0, 1, 2], dtype=np.int64),
    )

    rows = [("NV", "train")] * 100 + [("MEL", "train")] * 20
    for cls in config.CLASS_NAMES:
        if cls not in {"NV", "MEL"}:
            rows.extend([(cls, "train")] * 4)
    df = pd.DataFrame(rows, columns=["label", "split"])

    idx_a = stratified_train_sample_indices(df, sample_size=20, seed=42)
    idx_b = stratified_train_sample_indices(df, sample_size=20, seed=42)
    assert idx_a.dtype == np.int64
    assert len(idx_a) == 20
    assert len(np.unique(idx_a)) == 20
    assert np.array_equal(idx_a, np.sort(idx_a))
    assert np.array_equal(idx_a, idx_b)
    counts = df.iloc[idx_a]["label"].value_counts().to_dict()
    assert set(counts.keys()) == set(config.CLASS_NAMES)
    assert all(count >= 1 for count in counts.values())

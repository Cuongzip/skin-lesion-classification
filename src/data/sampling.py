"""Deterministic train-only stratified sampling helpers shared across data and feature modules."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.config import DEFAULT_SEED


def stratified_train_sample_indices(
    train_df: pd.DataFrame,
    *,
    sample_size: int = 5000,
    seed: int = DEFAULT_SEED,
) -> NDArray[np.int64]:
    """Select deterministic stratified row positions strictly inside split == 'train'."""
    missing = [col for col in ("label", "split") if col not in train_df.columns]
    if missing:
        raise ValueError(f"stratified_train_sample_indices missing required columns: {missing}")

    non_train = sorted(set(train_df["split"].astype(str).unique()) - {"train"})
    if non_train:
        raise ValueError(f"stratified_train_sample_indices requires split == 'train'; found {non_train}")
    if sample_size < 2:
        raise ValueError(f"sample_size must be >= 2, got {sample_size}")

    n_total = len(train_df)
    if n_total <= sample_size:
        return np.arange(n_total, dtype=np.int64)

    rng = np.random.default_rng(seed)
    labels = train_df["label"].astype(str).to_numpy()
    unique_classes, class_counts = np.unique(labels, return_counts=True)
    if len(unique_classes) > sample_size:
        raise ValueError(f"sample_size ({sample_size}) is smaller than class count ({len(unique_classes)}).")

    exact_quotas = (class_counts / float(n_total)) * float(sample_size)
    quotas = np.maximum(1, np.floor(exact_quotas).astype(np.int64))
    quotas = np.minimum(quotas, class_counts)

    # Adjust rounding residual iteratively while keeping each class within [1, class_count].
    residual = sample_size - int(quotas.sum())
    while residual > 0:
        candidates = np.flatnonzero(quotas < class_counts)
        if candidates.size == 0:
            raise RuntimeError("Failed to allocate positive stratified sampling residual.")
        remainders = exact_quotas[candidates] - quotas[candidates]
        best_idx = int(candidates[int(np.argmax(remainders))])
        quotas[best_idx] += 1
        residual -= 1
    while residual < 0:
        candidates = np.flatnonzero(quotas > 1)
        if candidates.size == 0:
            raise RuntimeError("Failed to reduce negative stratified sampling residual.")
        overshoot = quotas[candidates] - exact_quotas[candidates]
        best_idx = int(candidates[int(np.argmax(overshoot))])
        quotas[best_idx] -= 1
        residual += 1

    picked: list[NDArray[np.int64]] = []
    for cls, quota in zip(unique_classes, quotas, strict=True):
        cls_positions = np.flatnonzero(labels == cls).astype(np.int64)
        chosen = np.sort(rng.choice(cls_positions, size=int(quota), replace=False)).astype(np.int64)
        picked.append(chosen)

    return np.sort(np.concatenate(picked)).astype(np.int64)

"""Unit and H2 interoperability tests for W0.3 frozen embedding extraction."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src import config
from src.data.duplicate_audit import load_h2_embeddings
from src.data.leakage_check import LeakageAuditError, load_verified_labels
from src.features import extract_embeddings as extract_mod
from src.features.extract_embeddings import (
    DEFAULT_BACKBONES,
    DEFAULT_CLI_WORKERS,
    EmbeddingCacheArtifact,
    extract_and_cache_embeddings,
    get_embedding_cache_path,
    main,
    parse_args,
    resolve_device,
    save_h2_npz,
    validate_h2_arrays,
    verify_h2_npz_file,
)


def _create_synthetic_raw_dataset(
    root: Path,
    *,
    lesion_ids: tuple[str, str, str, str] = ("HAM_01", "HAM_02", "BCN_03", ""),
) -> tuple[Path, pd.DataFrame]:
    specs = [
        ("ISIC_0001", "MEL", "train", lesion_ids[0]),
        ("ISIC_0002", "NV", "train", lesion_ids[1]),
        ("ISIC_0003", "BCC", "val", lesion_ids[2]),
        ("ISIC_0004", "SCC", "test", lesion_ids[3]),
    ]
    rows = []
    for idx, (image_id, label, split, lesion_id) in enumerate(specs):
        img_rel = f"images/{split}/{label}/{image_id}.jpg"
        mask_rel = f"masks/{split}/{label}/{image_id}.png"
        img_path = root / img_rel
        mask_path = root / mask_rel
        img_path.parent.mkdir(parents=True, exist_ok=True)
        mask_path.parent.mkdir(parents=True, exist_ok=True)

        rgb = np.full((224, 224, 3), 50 + idx * 35, dtype=np.uint8)
        rgb[30:130, 40:140] = (200 - idx * 20, 80 + idx * 25, 110)
        Image.fromarray(rgb, mode="RGB").save(img_path, format="JPEG", quality=95)
        Image.new("L", (224, 224), color=255).save(mask_path, format="PNG")

        rows.append(
            {
                "image": image_id,
                "label": label,
                "split": split,
                "image_path": img_rel,
                "mask_path": mask_rel,
                "lesion_id": lesion_id,
                "age_approx": 55.0,
                "sex": "male",
                "anatom_site_general": "posterior torso",
            }
        )

    df = pd.DataFrame(rows, columns=list(config.LABELS_COLUMNS))
    df.to_csv(root / "labels.csv", index=False)
    return root, df


def test_get_embedding_cache_path_resolves_alias_and_rejects_bad_split(tmp_path: Path) -> None:
    resolved = get_embedding_cache_path("mobilenetv3_large", "train", embeddings_dir=tmp_path)
    assert resolved == tmp_path / "mobilenetv3_large_100_train.npz"

    with pytest.raises(ValueError, match="split"):
        get_embedding_cache_path("efficientnet_b0", "holdout", embeddings_dir=tmp_path)


def test_save_and_verify_h2_npz_interoperates_with_duplicate_audit_loader(tmp_path: Path) -> None:
    raw_dir, df = _create_synthetic_raw_dataset(tmp_path / "raw")
    emb_dir = tmp_path / "embeddings"
    rng = np.random.default_rng(42)

    expected_full = np.empty((len(df), 8), dtype=np.float32)
    for split_name in config.SPLIT_NAMES:
        mask = (df["split"] == split_name).to_numpy()
        split_df = df.loc[mask].reset_index(drop=True)
        feats = rng.normal(loc=1.0, scale=0.2, size=(len(split_df), 8)).astype(np.float32)
        ids = split_df["image"].to_numpy(dtype=str)
        labels = split_df["label"].map(config.CLASS_TO_IDX).to_numpy(dtype=np.int64)

        out_path = get_embedding_cache_path("mobilenetv3_large", split_name, emb_dir)
        save_h2_npz(out_path, embeddings=feats, image_ids=ids, labels=labels)
        rows, dim = verify_h2_npz_file(out_path, split_df)
        assert (rows, dim) == (len(split_df), 8)
        expected_full[mask] = feats

    # Confirm W0.2 load_h2_embeddings() accepts our saved H2 cache verbatim.
    loaded = load_h2_embeddings(df, embeddings_dir=emb_dir, backbone="mobilenetv3_large_100")
    assert loaded is not None
    assert loaded.dtype == np.float32
    assert np.allclose(loaded, expected_full)


def test_validate_h2_arrays_rejects_empty_out_of_range_bad_dtypes_and_misalignment() -> None:
    good_emb = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    good_ids = np.array(["ISIC_1", "ISIC_2"], dtype=str)
    good_labels = np.array([0, 1], dtype=np.int64)

    # Empty (0, D) and zero-feature (N, 0) matrices are rejected.
    with pytest.raises(ValueError, match="N >= 1"):
        validate_h2_arrays(
            np.empty((0, 8), dtype=np.float32),
            np.array([], dtype=str),
            np.array([], dtype=np.int64),
        )
    with pytest.raises(ValueError, match="D >= 2"):
        validate_h2_arrays(np.empty((2, 0), dtype=np.float32), good_ids, good_labels)

    # Label bounds are enforced even when expected_labels is None.
    with pytest.raises(ValueError, match="labels must be in"):
        validate_h2_arrays(good_emb, good_ids, np.array([-1, 0], dtype=np.int64))
    with pytest.raises(ValueError, match="labels must be in"):
        validate_h2_arrays(good_emb, good_ids, np.array([0, config.NUM_CLASSES], dtype=np.int64))

    with pytest.raises(ValueError, match="float32"):
        validate_h2_arrays(good_emb.astype(np.float64), good_ids, good_labels)

    nan_emb = good_emb.copy()
    nan_emb[0, 1] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        validate_h2_arrays(nan_emb, good_ids, good_labels)

    zero_emb = good_emb.copy()
    zero_emb[1] = 0.0
    with pytest.raises(ValueError, match="zero-norm"):
        validate_h2_arrays(zero_emb, good_ids, good_labels)

    with pytest.raises(ValueError, match="int64"):
        validate_h2_arrays(good_emb, good_ids, good_labels.astype(np.int32))

    with pytest.raises(ValueError, match="empty or whitespace-only"):
        validate_h2_arrays(good_emb, np.array(["ISIC_1", "   "], dtype=str), good_labels)

    with pytest.raises(ValueError, match="duplicate"):
        validate_h2_arrays(good_emb, np.array(["ISIC_1", "ISIC_1"], dtype=str), good_labels)

    with pytest.raises(ValueError, match="row order"):
        validate_h2_arrays(
            good_emb,
            good_ids,
            good_labels,
            expected_image_ids=np.array(["ISIC_2", "ISIC_1"], dtype=str),
        )

    with pytest.raises(ValueError, match="H1 CLASS_TO_IDX"):
        validate_h2_arrays(
            good_emb,
            good_ids,
            good_labels,
            expected_labels=np.array([1, 0], dtype=np.int64),
        )


def test_save_h2_npz_rejects_lossy_casts_without_coercion(tmp_path: Path) -> None:
    good_emb = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    good_ids = np.array(["ISIC_1", "ISIC_2"], dtype=str)
    good_labels = np.array([0, 1], dtype=np.int64)
    out_path = tmp_path / "bad.npz"

    with pytest.raises(ValueError, match="int64"):
        save_h2_npz(out_path, embeddings=good_emb, image_ids=good_ids, labels=np.array([0.7, 1.2], dtype=np.float64))

    with pytest.raises(ValueError, match="int64"):
        save_h2_npz(out_path, embeddings=good_emb, image_ids=good_ids, labels=np.array([True, False], dtype=np.bool_))

    with pytest.raises(ValueError, match="string dtype"):
        save_h2_npz(
            out_path,
            embeddings=good_emb,
            image_ids=np.array([None, "ISIC_2"], dtype=object),
            labels=good_labels,
        )

    with pytest.raises(ValueError, match="string dtype"):
        save_h2_npz(
            out_path,
            embeddings=good_emb,
            image_ids=np.array([np.nan, "ISIC_2"], dtype=object),
            labels=good_labels,
        )

    with pytest.raises(ValueError, match="float32"):
        save_h2_npz(out_path, embeddings=good_emb.astype(np.float64), image_ids=good_ids, labels=good_labels)

    assert not out_path.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_save_h2_npz_cleans_up_temp_file_on_write_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    good_emb = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    good_ids = np.array(["ISIC_1", "ISIC_2"], dtype=str)
    good_labels = np.array([0, 1], dtype=np.int64)
    out_path = tmp_path / "atomic_fail.npz"

    def _boom(_src: Any, _dst: Any) -> None:
        raise OSError("simulated atomic replace failure")

    monkeypatch.setattr(os, "replace", _boom)

    with pytest.raises(OSError, match="simulated atomic replace failure"):
        save_h2_npz(out_path, embeddings=good_emb, image_ids=good_ids, labels=good_labels)

    assert not out_path.exists()
    assert list(tmp_path.iterdir()) == []


def test_verify_h2_npz_file_rejects_pickled_and_corrupt_archives(tmp_path: Path) -> None:
    _, df = _create_synthetic_raw_dataset(tmp_path / "raw")
    val_df = df.loc[df["split"] == "val"].reset_index(drop=True)

    pickled_path = tmp_path / "pickled_val.npz"
    np.savez(
        pickled_path,
        embeddings=np.array([[1.0, 2.0]], dtype=np.float32),
        image_ids=np.array(["ISIC_0003"], dtype=object),
        labels=np.array([config.CLASS_TO_IDX["BCC"]], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="allow_pickle=False"):
        verify_h2_npz_file(pickled_path, val_df)

    corrupt_path = tmp_path / "corrupt_val.npz"
    corrupt_path.write_bytes(b"corrupt-non-zip-content")
    with pytest.raises((ValueError, OSError, zipfile.BadZipFile)):
        verify_h2_npz_file(corrupt_path, val_df)


def test_extract_and_cache_embeddings_cpu_end_to_end_idempotent_and_repeatable(tmp_path: Path) -> None:
    raw_dir, df = _create_synthetic_raw_dataset(tmp_path / "raw")
    emb_dir = tmp_path / "embeddings"
    expected_splits = {"train": 2, "val": 1, "test": 1}

    # Passing use_amp=True on CPU must gracefully deactivate AMP without raising.
    first_run = extract_and_cache_embeddings(
        backbones=["efficientnet_b0"],
        raw_dir=raw_dir,
        labels_path=raw_dir / "labels.csv",
        embeddings_dir=emb_dir,
        expected_splits=expected_splits,
        pretrained=False,
        batch_size=2,
        num_workers=0,
        device="cpu",
        use_amp=True,
        seed=42,
    )
    assert len(first_run) == 3
    assert all(not item.skipped for item in first_run)
    assert all(not item.use_amp for item in first_run)
    assert all(item.embedding_dim == 1280 for item in first_run)

    loaded_first = load_h2_embeddings(df, embeddings_dir=emb_dir, backbone="efficientnet_b0")
    assert loaded_first is not None
    assert loaded_first.shape == (4, 1280)

    # Re-running without force=True verifies existing caches and skips recomputation.
    second_run = extract_and_cache_embeddings(
        backbones=["efficientnet_b0"],
        raw_dir=raw_dir,
        labels_path=raw_dir / "labels.csv",
        embeddings_dir=emb_dir,
        expected_splits=expected_splits,
        pretrained=False,
        batch_size=2,
        num_workers=0,
        device="cpu",
        use_amp=False,
        force=False,
        seed=42,
    )
    assert len(second_run) == 3
    assert all(item.skipped for item in second_run)

    # Re-running with force=True and a different batch_size produces deterministic embeddings.
    third_run = extract_and_cache_embeddings(
        backbones=["efficientnet_b0"],
        raw_dir=raw_dir,
        labels_path=raw_dir / "labels.csv",
        embeddings_dir=emb_dir,
        expected_splits=expected_splits,
        pretrained=False,
        batch_size=1,
        num_workers=0,
        device="cpu",
        use_amp=False,
        force=True,
        seed=42,
    )
    assert len(third_run) == 3
    assert all(not item.skipped for item in third_run)

    loaded_third = load_h2_embeddings(df, embeddings_dir=emb_dir, backbone="efficientnet_b0")
    assert loaded_third is not None
    assert np.allclose(loaded_first, loaded_third, atol=1e-5)


def test_resolve_device_and_input_validation_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_dir, _ = _create_synthetic_raw_dataset(tmp_path / "raw")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == torch.device("cpu")
    with pytest.raises(RuntimeError, match="cuda"):
        resolve_device("cuda")
    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device("tpu")

    with pytest.raises(ValueError, match="backbones must contain at least one"):
        extract_and_cache_embeddings(
            backbones=[],
            raw_dir=raw_dir,
            labels_path=raw_dir / "labels.csv",
            embeddings_dir=tmp_path / "embeddings",
            device="cpu",
        )

    with pytest.raises(ValueError, match="Duplicate backbones"):
        extract_and_cache_embeddings(
            backbones=["mobilenetv3_large", "mobilenetv3_large_100"],
            raw_dir=raw_dir,
            labels_path=raw_dir / "labels.csv",
            embeddings_dir=tmp_path / "embeddings",
            device="cpu",
        )

    with pytest.raises(ValueError, match="splits must contain at least one"):
        extract_and_cache_embeddings(
            backbones=["efficientnet_b0"],
            splits=[],
            raw_dir=raw_dir,
            labels_path=raw_dir / "labels.csv",
            embeddings_dir=tmp_path / "embeddings",
            device="cpu",
        )

    with pytest.raises(ValueError, match="Duplicate splits"):
        extract_and_cache_embeddings(
            backbones=["efficientnet_b0"],
            splits=["train", "train"],
            raw_dir=raw_dir,
            labels_path=raw_dir / "labels.csv",
            embeddings_dir=tmp_path / "embeddings",
            device="cpu",
        )


def test_extract_and_cache_embeddings_blocks_cross_split_leakage(tmp_path: Path) -> None:
    leaky_dir, _ = _create_synthetic_raw_dataset(
        tmp_path / "leaky",
        lesion_ids=("HAM_01", "HAM_02", "HAM_01", ""),
    )
    with pytest.raises(LeakageAuditError, match="leakage"):
        extract_and_cache_embeddings(
            backbones=["efficientnet_b0"],
            raw_dir=leaky_dir,
            labels_path=leaky_dir / "labels.csv",
            embeddings_dir=tmp_path / "embeddings",
            expected_splits={"train": 2, "val": 1, "test": 1},
            pretrained=False,
            device="cpu",
        )


def test_cli_parse_args_and_main_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    defaults = parse_args([])
    assert defaults.backbones == list(DEFAULT_BACKBONES)
    assert defaults.splits == list(config.SPLIT_NAMES)
    assert defaults.batch_size == 64
    assert defaults.workers == DEFAULT_CLI_WORKERS
    assert defaults.device == "auto"
    assert defaults.seed == config.DEFAULT_SEED
    assert not defaults.no_amp
    assert not defaults.force
    assert not defaults.uncompressed

    with pytest.raises(SystemExit):
        parse_args(["--batch-size", "0"])
    with pytest.raises(SystemExit):
        parse_args(["--workers", "-1"])

    captured_kwargs: dict[str, Any] = {}

    def _fake_extract(**kwargs: Any) -> list[EmbeddingCacheArtifact]:
        captured_kwargs.update(kwargs)
        return [
            EmbeddingCacheArtifact(
                backbone="efficientnet_b0",
                split="val",
                output_path="data/embeddings/efficientnet_b0_val.npz",
                num_samples=1,
                embedding_dim=1280,
                device="cpu",
                use_amp=False,
                elapsed_seconds=0.1,
                skipped=False,
            )
        ]

    monkeypatch.setattr(extract_mod, "extract_and_cache_embeddings", _fake_extract)

    exit_code = main(
        [
            "--backbones",
            "efficientnet_b0",
            "--splits",
            "val",
            "--raw-dir",
            str(tmp_path / "raw"),
            "--labels-csv",
            str(tmp_path / "labels.csv"),
            "--embeddings-dir",
            str(tmp_path / "emb"),
            "--batch-size",
            "16",
            "--workers",
            "0",
            "--device",
            "cpu",
            "--no-amp",
            "--force",
            "--uncompressed",
            "--progress",
            "--seed",
            "7",
        ]
    )
    assert exit_code == 0
    assert captured_kwargs["backbones"] == ["efficientnet_b0"]
    assert captured_kwargs["splits"] == ["val"]
    assert captured_kwargs["batch_size"] == 16
    assert captured_kwargs["num_workers"] == 0
    assert captured_kwargs["device"] == "cpu"
    assert captured_kwargs["use_amp"] is False
    assert captured_kwargs["force"] is True
    assert captured_kwargs["compressed"] is False
    assert captured_kwargs["show_progress"] is True
    assert captured_kwargs["seed"] == 7


@pytest.mark.slow
def test_real_h2_embedding_caches_pass_duplicate_audit_loader() -> None:
    if not config.LABELS_CSV_PATH.is_file():
        pytest.skip("Raw dataset is not staged locally.")

    missing = [
        get_embedding_cache_path(backbone, split)
        for backbone in DEFAULT_BACKBONES
        for split in config.SPLIT_NAMES
        if not get_embedding_cache_path(backbone, split).is_file()
    ]
    if missing:
        pytest.skip(f"H2 embedding caches not fully generated yet ({len(missing)} missing).")

    verified_df = load_verified_labels()
    expected_dims = {
        "mobilenetv3_large_100": 1280,
        "efficientnet_b0": 1280,
        "convnext_tiny": 768,
    }
    for backbone, exp_dim in expected_dims.items():
        loaded = load_h2_embeddings(verified_df, embeddings_dir=config.EMBEDDINGS_DIR, backbone=backbone)
        assert loaded is not None
        assert loaded.shape == (config.EXPECTED_TOTAL_IMAGES, exp_dim)
        assert loaded.dtype == np.float32
        assert np.isfinite(loaded).all()

"""Unit and integration tests for W0.1 config, reproducibility, and dataset verification."""

from __future__ import annotations

import json
import logging
import os
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import config
from src.data import download_data
from src.data.download_data import (
    DatasetVerificationError,
    download_dataset,
    verify_raw_dataset,
)
from src.utils import (
    format_display_path,
    get_logger,
    load_json,
    resolve_project_path,
    resolve_relative_path,
    save_json,
    seed_everything,
)
from tests.conftest import build_synthetic_raw_dir


def test_config_h1_class_contract_and_referral_mapping() -> None:
    assert config.CLASS_NAMES == ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
    assert config.NUM_CLASSES == 8
    assert config.REFERRAL_CLASSES == ("MEL", "BCC", "SCC", "AK")
    assert config.BENIGN_CLASSES == ("NV", "BKL", "VASC", "DF")
    assert set(config.REFERRAL_CLASSES).isdisjoint(config.BENIGN_CLASSES)
    assert set(config.REFERRAL_CLASSES) | set(config.BENIGN_CLASSES) == set(config.CLASS_NAMES)
    assert config.REFERRAL_CLASS_INDICES == (0, 2, 7, 3)


def test_config_paths_anchor_inside_project_root() -> None:
    tracked_paths = (
        config.DATA_DIR,
        config.RAW_DATA_DIR,
        config.LABELS_CSV_PATH,
        config.PROCESSED_DATA_DIR,
        config.EMBEDDINGS_DIR,
        config.MODELS_DIR,
        config.REPORTS_DIR,
        config.APP_DIR,
    )
    for path in tracked_paths:
        assert path.is_relative_to(config.PROJECT_ROOT)


def test_resolve_project_path_rejects_absolute_and_parent_traversal(tmp_path: Path) -> None:
    resolved = resolve_project_path("data/raw/labels.csv")
    assert resolved == config.LABELS_CSV_PATH

    with pytest.raises(ValueError, match="relative"):
        resolve_project_path(tmp_path.resolve())

    with pytest.raises(ValueError, match="escapes"):
        resolve_project_path("../outside_file.csv")

    with pytest.raises(ValueError, match="non-empty"):
        resolve_project_path("   ")

    with pytest.raises(ValueError, match="relative"):
        resolve_project_path("/outside_file.csv")

    if os.name == "nt":
        with pytest.raises(ValueError, match="relative"):
            resolve_project_path("D:outside_file.csv")
        with pytest.raises(ValueError, match="relative"):
            resolve_project_path("\\outside_file.csv")


def test_resolve_relative_path_and_format_display_path(tmp_path: Path) -> None:
    nested = resolve_relative_path("images/train/a.jpg", root=tmp_path)
    assert nested == (tmp_path / "images" / "train" / "a.jpg").resolve()

    with pytest.raises(ValueError, match="escapes"):
        resolve_relative_path("../escape.jpg", root=tmp_path)

    assert format_display_path(None) == ""
    assert format_display_path(config.LABELS_CSV_PATH) == "data/raw/labels.csv"
    assert format_display_path(tmp_path / "external_report.json") == "external_report.json"


def test_seed_everything_produces_deterministic_random_sequences() -> None:
    import torch

    seed_everything(42)
    py_first = [random.random() for _ in range(4)]
    np_first = np.random.rand(4)
    torch_first = torch.rand(4)

    seed_everything(42)
    py_second = [random.random() for _ in range(4)]
    np_second = np.random.rand(4)
    torch_second = torch.rand(4)

    assert py_first == py_second
    assert np.array_equal(np_first, np_second)
    assert torch.equal(torch_first, torch_second)


def test_get_logger_updates_existing_handler_level() -> None:
    name = "tests.test_data_setup.logger_level_check"
    logger = get_logger(name, level=logging.INFO)
    assert logger.level == logging.INFO
    assert len(logger.handlers) == 1
    assert logger.handlers[0].level == logging.INFO

    reloaded = get_logger(name, level=logging.DEBUG)
    assert reloaded is logger
    assert len(reloaded.handlers) == 1
    assert reloaded.level == logging.DEBUG
    assert reloaded.handlers[0].level == logging.DEBUG


def test_save_and_load_json_roundtrip_and_numpy_types(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "config.json"
    payload = {
        "tau_star": np.float32(0.25),
        "total": np.int64(25331),
        "verified": np.bool_(True),
        "classes": ["MEL", "BCC", "SCC", "AK"],
        "source": Path("data/raw/labels.csv"),
    }
    save_json(payload, target)
    loaded = load_json(target)
    assert loaded == {
        "tau_star": 0.25,
        "total": 25331,
        "verified": True,
        "classes": ["MEL", "BCC", "SCC", "AK"],
        "source": "data/raw/labels.csv",
    }

    bad_json = tmp_path / "list.json"
    bad_json.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        load_json(bad_json)


def test_download_dataset_auto_falls_back_to_cli_and_stages_nested_archive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nested_source = build_synthetic_raw_dir(tmp_path / "archive" / "nested_v1")
    target_raw = tmp_path / "staged_raw"

    def _fail_kagglehub(_slug: str) -> Path:
        raise RuntimeError("Simulated kagglehub outage")

    def _fake_cli(_slug: str, _staging: Path) -> Path:
        return download_data._locate_extracted_root(nested_source.parent)

    monkeypatch.setattr(download_data, "_download_with_kagglehub", _fail_kagglehub)
    monkeypatch.setattr(download_data, "_download_with_kaggle_cli", _fake_cli)

    staged = download_dataset(raw_dir=target_raw, method="auto", force=False)
    assert staged == target_raw
    assert (target_raw / "labels.csv").is_file()
    assert (target_raw / "images" / "train" / "MEL" / "ISIC_0000001.jpg").is_file()
    assert (target_raw / "masks" / "train" / "MEL" / "ISIC_0000001.png").is_file()


def test_download_dataset_auto_chains_errors_when_both_backends_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail_kagglehub(_slug: str) -> Path:
        raise RuntimeError("hub timeout")

    def _fail_cli(_slug: str, _staging: Path) -> Path:
        raise FileNotFoundError("kaggle cli missing")

    monkeypatch.setattr(download_data, "_download_with_kagglehub", _fail_kagglehub)
    monkeypatch.setattr(download_data, "_download_with_kaggle_cli", _fail_cli)

    with pytest.raises(RuntimeError, match="hub timeout") as exc_info:
        download_dataset(raw_dir=tmp_path / "target", method="auto", force=False)
    assert isinstance(exc_info.value.__cause__, FileNotFoundError)


def test_download_dataset_recovers_from_partial_staging_when_force_false(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthetic_expected_splits: dict[str, int],
    synthetic_expected_classes: dict[str, int],
) -> None:
    source_raw = build_synthetic_raw_dir(tmp_path / "source_raw")
    partial_raw = tmp_path / "partial_raw"
    (partial_raw / "images" / "train" / "MEL").mkdir(parents=True, exist_ok=True)
    (partial_raw / "labels.csv").write_text("truncated", encoding="utf-8")

    monkeypatch.setattr(download_data, "_download_with_kagglehub", lambda _slug: source_raw)

    download_dataset(raw_dir=partial_raw, method="kagglehub", force=False)
    report = verify_raw_dataset(
        raw_dir=partial_raw,
        expected_total=3,
        expected_splits=synthetic_expected_splits,
        expected_classes=synthetic_expected_classes,
    )
    assert report.total_rows == 3


def test_download_dataset_recovers_after_mid_masks_interruption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthetic_expected_splits: dict[str, int],
    synthetic_expected_classes: dict[str, int],
) -> None:
    source_raw = build_synthetic_raw_dir(tmp_path / "source_raw")
    target_raw = tmp_path / "interrupted_raw"
    real_copytree = shutil.copytree

    def _interrupt_on_masks(src: Path, dst: Path, *args: Any, **kwargs: Any) -> Any:
        if Path(src).name == "masks":
            Path(dst).mkdir(parents=True, exist_ok=True)
            raise OSError("Simulated interruption mid-masks copy")
        return real_copytree(src, dst, *args, **kwargs)

    monkeypatch.setattr(download_data, "_download_with_kagglehub", lambda _slug: source_raw)
    monkeypatch.setattr(shutil, "copytree", _interrupt_on_masks)

    with pytest.raises(OSError, match="mid-masks"):
        download_dataset(raw_dir=target_raw, method="kagglehub", force=False)

    # labels.csv is staged last, so mid-masks interruption leaves markers incomplete.
    assert (target_raw / "images").is_dir()
    assert (target_raw / "masks").is_dir()
    assert not (target_raw / "labels.csv").exists()

    monkeypatch.setattr(shutil, "copytree", real_copytree)
    download_dataset(raw_dir=target_raw, method="kagglehub", force=False)

    report = verify_raw_dataset(
        raw_dir=target_raw,
        expected_total=3,
        expected_splits=synthetic_expected_splits,
        expected_classes=synthetic_expected_classes,
    )
    assert report.total_rows == 3


def test_download_dataset_auto_does_not_fallback_on_staging_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_raw = build_synthetic_raw_dir(tmp_path / "source_raw")
    target_raw = tmp_path / "target_raw"
    cli_called = False

    def _fail_stage(_src: Path, _dst: Path, force: bool = False) -> None:
        raise OSError("Simulated disk full")

    def _unexpected_cli(_slug: str, _staging: Path) -> Path:
        nonlocal cli_called
        cli_called = True
        return source_raw

    monkeypatch.setattr(download_data, "_download_with_kagglehub", lambda _slug: source_raw)
    monkeypatch.setattr(download_data, "_stage_dataset_files", _fail_stage)
    monkeypatch.setattr(download_data, "_download_with_kaggle_cli", _unexpected_cli)

    with pytest.raises(OSError, match="disk full"):
        download_dataset(raw_dir=target_raw, method="auto", force=False)
    assert not cli_called


def test_verify_raw_dataset_detects_cross_split_lesion_leakage(
    tmp_path: Path,
    synthetic_expected_splits: dict[str, int],
    synthetic_expected_classes: dict[str, int],
) -> None:
    clean_dir = build_synthetic_raw_dir(tmp_path / "clean")
    report = verify_raw_dataset(
        raw_dir=clean_dir,
        expected_total=3,
        expected_splits=synthetic_expected_splits,
        expected_classes=synthetic_expected_classes,
    )
    assert report.total_rows == 3
    assert report.unique_non_null_lesions == 2
    assert report.missing_counts["lesion_id"] == 1
    assert report.mask_modes == ("L",)

    leaky_dir = build_synthetic_raw_dir(
        tmp_path / "leaky",
        lesion_ids=("HAM_0000001", "HAM_0000002", "HAM_0000001"),
    )
    with pytest.raises(DatasetVerificationError, match="leakage"):
        verify_raw_dataset(
            raw_dir=leaky_dir,
            expected_total=3,
            expected_splits=synthetic_expected_splits,
            expected_classes=synthetic_expected_classes,
        )


@pytest.mark.parametrize(
    "placeholder",
    ["unknown", "UNKNOWN", "nan", "None", "null", "N/A", "missing"],
)
def test_verify_raw_dataset_rejects_forbidden_lesion_placeholder(
    tmp_path: Path,
    placeholder: str,
    synthetic_expected_splits: dict[str, int],
    synthetic_expected_classes: dict[str, int],
) -> None:
    safe_dir = placeholder.replace("/", "_")
    bad_dir = build_synthetic_raw_dir(
        tmp_path / f"placeholder_{safe_dir}",
        lesion_ids=("HAM_0000001", placeholder, ""),
    )
    with pytest.raises(DatasetVerificationError, match="placeholder"):
        verify_raw_dataset(
            raw_dir=bad_dir,
            expected_total=3,
            expected_splits=synthetic_expected_splits,
            expected_classes=synthetic_expected_classes,
        )


def test_verify_raw_dataset_detects_wrong_image_dimensions(
    tmp_path: Path,
    synthetic_expected_splits: dict[str, int],
    synthetic_expected_classes: dict[str, int],
) -> None:
    bad_dir = build_synthetic_raw_dir(tmp_path / "bad_size", image_size=(200, 224))
    with pytest.raises(DatasetVerificationError, match="Invalid image"):
        verify_raw_dataset(
            raw_dir=bad_dir,
            expected_total=3,
            expected_splits=synthetic_expected_splits,
            expected_classes=synthetic_expected_classes,
        )


def test_verify_raw_dataset_rejects_corrupted_image(
    tmp_path: Path,
    synthetic_expected_splits: dict[str, int],
    synthetic_expected_classes: dict[str, int],
) -> None:
    corrupt_dir = build_synthetic_raw_dir(tmp_path / "corrupt")
    (corrupt_dir / "images/train/MEL/ISIC_0000001.jpg").write_bytes(b"not-a-jpeg")
    with pytest.raises(DatasetVerificationError, match="Corrupted image"):
        verify_raw_dataset(
            raw_dir=corrupt_dir,
            expected_total=3,
            expected_splits=synthetic_expected_splits,
            expected_classes=synthetic_expected_classes,
        )


def test_verify_raw_dataset_rejects_non_grayscale_mask(
    tmp_path: Path,
    synthetic_expected_splits: dict[str, int],
    synthetic_expected_classes: dict[str, int],
) -> None:
    rgb_mask_dir = build_synthetic_raw_dir(tmp_path / "rgb_mask")
    Image.new("RGB", (224, 224), color=(255, 255, 255)).save(
        rgb_mask_dir / "masks/train/MEL/ISIC_0000001.png",
        format="PNG",
    )
    with pytest.raises(DatasetVerificationError, match="Invalid mask"):
        verify_raw_dataset(
            raw_dir=rgb_mask_dir,
            expected_total=3,
            expected_splits=synthetic_expected_splits,
            expected_classes=synthetic_expected_classes,
        )


def test_verify_raw_dataset_rejects_orphan_image_file(
    tmp_path: Path,
    synthetic_expected_splits: dict[str, int],
    synthetic_expected_classes: dict[str, int],
) -> None:
    orphan_dir = build_synthetic_raw_dir(tmp_path / "orphan")
    (orphan_dir / "images/train/MEL/stray.png").write_bytes(b"extra")
    with pytest.raises(DatasetVerificationError, match="Disk image count mismatch"):
        verify_raw_dataset(
            raw_dir=orphan_dir,
            expected_total=3,
            expected_splits=synthetic_expected_splits,
            expected_classes=synthetic_expected_classes,
        )


def test_verify_raw_dataset_rejects_non_positive_max_workers(
    tmp_path: Path,
    synthetic_expected_splits: dict[str, int],
    synthetic_expected_classes: dict[str, int],
) -> None:
    raw_dir = build_synthetic_raw_dir(tmp_path / "workers")
    with pytest.raises(ValueError, match="max_workers"):
        verify_raw_dataset(
            raw_dir=raw_dir,
            expected_total=3,
            expected_splits=synthetic_expected_splits,
            expected_classes=synthetic_expected_classes,
            max_workers=0,
        )


def test_verify_raw_dataset_rejects_empty_expected_classes_mapping(
    tmp_path: Path,
    synthetic_expected_splits: dict[str, int],
) -> None:
    raw_dir = build_synthetic_raw_dir(tmp_path / "empty_classes")
    with pytest.raises(DatasetVerificationError, match="Class counts mismatch"):
        verify_raw_dataset(
            raw_dir=raw_dir,
            expected_total=3,
            expected_splits=synthetic_expected_splits,
            expected_classes={},
        )


def test_verify_raw_dataset_rejects_bad_schema_and_duplicate_image_id(
    tmp_path: Path,
    synthetic_expected_splits: dict[str, int],
    synthetic_expected_classes: dict[str, int],
) -> None:
    bad_schema_dir = build_synthetic_raw_dir(tmp_path / "bad_schema")
    df = pd.read_csv(bad_schema_dir / "labels.csv")
    df.drop(columns=["sex"]).to_csv(bad_schema_dir / "labels.csv", index=False)
    with pytest.raises(DatasetVerificationError, match="columns mismatch"):
        verify_raw_dataset(
            raw_dir=bad_schema_dir,
            expected_total=3,
            expected_splits=synthetic_expected_splits,
            expected_classes=synthetic_expected_classes,
        )

    dup_dir = build_synthetic_raw_dir(tmp_path / "dup_id")
    df_dup = pd.read_csv(dup_dir / "labels.csv")
    df_dup.loc[1, "image"] = df_dup.loc[0, "image"]
    df_dup.to_csv(dup_dir / "labels.csv", index=False)
    with pytest.raises(DatasetVerificationError, match="duplicate image IDs"):
        verify_raw_dataset(
            raw_dir=dup_dir,
            expected_total=3,
            expected_splits=synthetic_expected_splits,
            expected_classes=synthetic_expected_classes,
        )


def test_verify_raw_dataset_rejects_traversal_in_image_path_and_image_id(
    tmp_path: Path,
    synthetic_expected_splits: dict[str, int],
    synthetic_expected_classes: dict[str, int],
) -> None:
    path_trav_dir = build_synthetic_raw_dir(tmp_path / "traversal_path")
    df_path = pd.read_csv(path_trav_dir / "labels.csv")
    df_path.loc[0, "image_path"] = "../outside.jpg"
    df_path.to_csv(path_trav_dir / "labels.csv", index=False)
    with pytest.raises(DatasetVerificationError, match="Non-canonical"):
        verify_raw_dataset(
            raw_dir=path_trav_dir,
            expected_total=3,
            expected_splits=synthetic_expected_splits,
            expected_classes=synthetic_expected_classes,
        )

    id_trav_dir = build_synthetic_raw_dir(tmp_path / "traversal_id")
    df_id = pd.read_csv(id_trav_dir / "labels.csv")
    bad_image_id = "../../../../outside"
    df_id.loc[0, "image"] = bad_image_id
    df_id.loc[0, "image_path"] = f"images/train/MEL/{bad_image_id}.jpg"
    df_id.loc[0, "mask_path"] = f"masks/train/MEL/{bad_image_id}.png"
    df_id.to_csv(id_trav_dir / "labels.csv", index=False)
    with pytest.raises(DatasetVerificationError, match="Unsafe image ID"):
        verify_raw_dataset(
            raw_dir=id_trav_dir,
            expected_total=3,
            expected_splits=synthetic_expected_splits,
            expected_classes=synthetic_expected_classes,
        )


def _make_dir_link(link_path: Path, target_path: Path) -> None:
    """Create a Windows NTFS directory junction or POSIX symlink for link regression tests."""
    import subprocess

    link_path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link_path), str(target_path)],
            check=True,
            capture_output=True,
            text=True,
        )
    else:
        link_path.symlink_to(target_path, target_is_directory=True)


def _remove_dir_link(link_path: Path) -> None:
    if not link_path.exists() and not link_path.is_symlink():
        return
    if os.name == "nt":
        os.rmdir(link_path)
    else:
        link_path.unlink()


def _create_linked_worktree_fixture(
    tmp_path: Path,
    *,
    create_backlink: bool = True,
) -> tuple[Path, Path, Path]:
    main_repo = tmp_path / "main_repo"
    wt_repo = tmp_path / "wt_repo"
    main_raw = main_repo / "data" / "raw"
    main_raw.mkdir(parents=True)
    (main_raw / "labels.csv").write_text("image\n", encoding="utf-8")
    (main_repo / "data" / "embeddings").mkdir(parents=True)

    wt_gitdir = main_repo / ".git" / "worktrees" / "wt_repo"
    wt_gitdir.mkdir(parents=True)
    (wt_gitdir / "commondir").write_text("../..\n", encoding="utf-8")
    wt_repo.mkdir(parents=True)
    (wt_repo / ".git").write_text(f"gitdir: {wt_gitdir.as_posix()}\n", encoding="utf-8")
    if create_backlink:
        (wt_gitdir / "gitdir").write_text(f"{(wt_repo / '.git').as_posix()}\n", encoding="utf-8")
    return main_repo, wt_repo, main_raw


def test_worktree_raw_link_allows_verified_raw_and_blocks_escapes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src import utils

    main_repo, wt_repo, main_raw = _create_linked_worktree_fixture(tmp_path)
    outside = tmp_path / "outside_dir"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    wt_raw = wt_repo / "data" / "raw"
    wt_emb = wt_repo / "data" / "embeddings"
    nested_escape = main_raw / "evil_nested"
    _make_dir_link(wt_raw, main_raw)
    _make_dir_link(wt_emb, main_repo / "data" / "embeddings")
    _make_dir_link(nested_escape, outside)
    try:
        monkeypatch.setattr(utils, "PROJECT_ROOT", wt_repo)

        # Positive cases: logical data/raw path preserved and display hides host path.
        assert resolve_project_path("data/raw") == wt_raw
        resolved_labels = resolve_project_path("data/raw/labels.csv")
        assert resolved_labels == wt_raw / "labels.csv"
        assert format_display_path(wt_raw / "labels.csv", root=wt_repo) == "data/raw/labels.csv"
        assert format_display_path(main_raw / "labels.csv", root=wt_repo) == "data/raw/labels.csv"
        assert format_display_path(wt_raw, root=wt_repo) == "data/raw"
        assert format_display_path(main_raw, root=wt_repo) == "data/raw"

        # Negative cases: general resolve_relative_path stays strict even for data/raw.
        with pytest.raises(ValueError, match="escapes"):
            resolve_relative_path("data/raw/labels.csv", root=wt_repo)

        # Other junctions, nested escapes, .. traversal, and absolute paths are blocked.
        with pytest.raises(ValueError, match="escapes"):
            resolve_project_path("data/embeddings/cache.npz")
        with pytest.raises(ValueError, match="escapes"):
            resolve_project_path("data/raw/evil_nested/secret.txt")
        with pytest.raises(ValueError, match="escapes"):
            resolve_project_path("data/raw/../README.md")
        with pytest.raises(ValueError, match="escapes"):
            resolve_project_path("data/raw/images/../../../outside_dir/secret.txt")
        with pytest.raises(ValueError, match="relative"):
            resolve_project_path(main_raw / "labels.csv")

        # Display must never pretend a nested escape or outside file lives in data/raw.
        assert format_display_path(wt_raw / "evil_nested" / "secret.txt", root=wt_repo) == "secret.txt"
        assert format_display_path(outside / "secret.txt", root=wt_repo) == "secret.txt"
        assert format_display_path(wt_emb / "cache.npz", root=wt_repo) == "cache.npz"
    finally:
        _remove_dir_link(nested_escape)
        _remove_dir_link(wt_emb)
        _remove_dir_link(wt_raw)


def test_worktree_raw_link_rejects_unidirectional_git_and_wrong_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src import utils

    # Missing bidirectional backlink inside .git/worktrees/<name>/gitdir must fail closed.
    _main_repo, wt_no_backlink, main_raw = _create_linked_worktree_fixture(tmp_path / "noback", create_backlink=False)
    wt_raw_a = wt_no_backlink / "data" / "raw"
    _make_dir_link(wt_raw_a, main_raw)
    try:
        monkeypatch.setattr(utils, "PROJECT_ROOT", wt_no_backlink)
        with pytest.raises(ValueError, match="escapes"):
            resolve_project_path("data/raw/labels.csv")
        assert format_display_path(wt_raw_a / "labels.csv", root=wt_no_backlink) == "labels.csv"
    finally:
        _remove_dir_link(wt_raw_a)

    # Valid worktree whose data/raw points to a backup/other directory must fail closed.
    _main_repo2, wt_wrong, _main_raw2 = _create_linked_worktree_fixture(tmp_path / "wrong")
    other_dir = tmp_path / "wrong" / "other_raw"
    other_dir.mkdir()
    (other_dir / "labels.csv").write_text("other\n", encoding="utf-8")
    wt_raw_b = wt_wrong / "data" / "raw"
    _make_dir_link(wt_raw_b, other_dir)
    try:
        monkeypatch.setattr(utils, "PROJECT_ROOT", wt_wrong)
        with pytest.raises(ValueError, match="escapes"):
            resolve_project_path("data/raw/labels.csv")
        assert format_display_path(wt_raw_b / "labels.csv", root=wt_wrong) == "labels.csv"
    finally:
        _remove_dir_link(wt_raw_b)


def test_download_dataset_refuses_to_overwrite_isic_320_even_with_force(tmp_path: Path) -> None:
    raw_320 = tmp_path / "raw_320"
    (raw_320 / "images" / "train" / "MEL").mkdir(parents=True)
    (raw_320 / "masks" / "train" / "MEL").mkdir(parents=True)
    (raw_320 / config.RAW_BUILD_MANIFEST_NAME).write_text(
        json.dumps({"dataset_format": config.RAW_DATASET_FORMAT_ISIC_320}),
        encoding="utf-8",
    )
    (raw_320 / "labels.csv").write_text(
        "image,label,split,image_path,mask_path,lesion_id,age_approx,sex,anatom_site_general\n"
        "ISIC_0001,MEL,train,images/train/MEL/ISIC_0001.png,masks/train/MEL/ISIC_0001.png,HAM_1,50,male,torso\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Refusing to overwrite ISIC 320"):
        download_dataset(raw_dir=raw_320, force=True)

    with pytest.raises(RuntimeError, match="disabled by default"):
        download_data.main(["--raw-dir", str(raw_320)])


@pytest.mark.slow
def test_verify_raw_dataset_passes_on_project_raw_data() -> None:
    if not config.LABELS_CSV_PATH.is_file():
        pytest.skip("Raw dataset is not staged locally.")

    expected_size = (
        config.RAW_IMAGE_SIZE if download_data.is_isic_320_raw_dir(config.RAW_DATA_DIR) else config.IMAGE_SIZE
    )
    report = verify_raw_dataset(raw_dir=config.RAW_DATA_DIR, check_dimensions=True)
    assert report.total_rows == config.EXPECTED_TOTAL_IMAGES
    assert report.split_counts == config.EXPECTED_SPLIT_COUNTS
    assert report.class_counts == config.EXPECTED_CLASS_COUNTS
    assert report.image_size == expected_size
    assert report.mask_modes == ("L",)
    assert report.missing_counts["lesion_id"] == 2_084

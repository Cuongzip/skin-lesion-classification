"""Unit and integration tests for W0.1 config, reproducibility, and dataset verification."""

import json
import logging
import random
from pathlib import Path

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
    get_logger,
    load_json,
    resolve_project_path,
    save_json,
    seed_everything,
)


def _build_synthetic_raw_dir(
    root: Path,
    lesion_ids: tuple[str, str, str] = ("HAM_0000001", "HAM_0000002", ""),
    image_size: tuple[int, int] = (224, 224),
) -> Path:
    rows = []
    specs = [
        ("ISIC_0000001", "MEL", "train", lesion_ids[0], 65, "male", "posterior torso"),
        ("ISIC_0000002", "NV", "val", lesion_ids[1], 30, "female", "lower extremity"),
        ("ISIC_0000003", "BCC", "test", lesion_ids[2], "", "", ""),
    ]
    for image_id, label, split, lesion_id, age, sex, site in specs:
        img_rel = f"images/{split}/{label}/{image_id}.jpg"
        mask_rel = f"masks/{split}/{label}/{image_id}.png"
        img_file = root / img_rel
        mask_file = root / mask_rel
        img_file.parent.mkdir(parents=True, exist_ok=True)
        mask_file.parent.mkdir(parents=True, exist_ok=True)

        Image.new("RGB", image_size, color=(180, 120, 110)).save(img_file, format="JPEG")
        Image.new("L", (224, 224), color=255).save(mask_file, format="PNG")

        rows.append(
            {
                "image": image_id,
                "label": label,
                "split": split,
                "image_path": img_rel,
                "mask_path": mask_rel,
                "lesion_id": lesion_id,
                "age_approx": age,
                "sex": sex,
                "anatom_site_general": site,
            }
        )

    pd.DataFrame(rows, columns=list(config.LABELS_COLUMNS)).to_csv(
        root / "labels.csv", index=False
    )
    return root


def test_config_h1_class_contract_and_referral_mapping() -> None:
    assert config.CLASS_NAMES == ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
    assert config.NUM_CLASSES == 8
    assert config.REFERRAL_CLASSES == ("MEL", "BCC", "SCC", "AK")
    assert config.BENIGN_CLASSES == ("NV", "BKL", "VASC", "DF")
    assert set(config.REFERRAL_CLASSES).isdisjoint(config.BENIGN_CLASSES)
    assert set(config.REFERRAL_CLASSES) | set(config.BENIGN_CLASSES) == set(
        config.CLASS_NAMES
    )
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


def test_resolve_project_path_rejects_absolute_and_parent_traversal(
    tmp_path: Path,
) -> None:
    resolved = resolve_project_path("data/raw/labels.csv")
    assert resolved == config.LABELS_CSV_PATH

    with pytest.raises(ValueError, match="relative"):
        resolve_project_path(tmp_path.resolve())

    with pytest.raises(ValueError, match="escapes"):
        resolve_project_path("../outside_file.csv")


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


def test_save_and_load_json_roundtrip(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "config.json"
    payload = {"tau_star": 0.245, "classes": ["MEL", "BCC", "SCC", "AK"]}
    save_json(payload, target)
    assert load_json(target) == payload

    bad_json = tmp_path / "list.json"
    bad_json.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        load_json(bad_json)


def test_verify_raw_dataset_detects_cross_split_lesion_leakage(tmp_path: Path) -> None:
    clean_dir = _build_synthetic_raw_dir(tmp_path / "clean")
    expected_classes = {
        cls: (1 if cls in {"MEL", "NV", "BCC"} else 0) for cls in config.CLASS_NAMES
    }
    report = verify_raw_dataset(
        raw_dir=clean_dir,
        expected_total=3,
        expected_splits={"train": 1, "val": 1, "test": 1},
        expected_classes=expected_classes,
    )
    assert report.total_rows == 3
    assert report.unique_non_null_lesions == 2
    assert report.missing_counts["lesion_id"] == 1
    assert report.mask_modes == ("L",)

    leaky_dir = _build_synthetic_raw_dir(
        tmp_path / "leaky",
        lesion_ids=("HAM_0000001", "HAM_0000002", "HAM_0000001"),
    )
    with pytest.raises(DatasetVerificationError, match="leakage"):
        verify_raw_dataset(
            raw_dir=leaky_dir,
            expected_total=3,
            expected_splits={"train": 1, "val": 1, "test": 1},
            expected_classes=expected_classes,
        )


def test_verify_raw_dataset_detects_wrong_image_dimensions(tmp_path: Path) -> None:
    bad_dir = _build_synthetic_raw_dir(
        tmp_path / "bad_size",
        image_size=(200, 224),
    )
    expected_classes = {
        cls: (1 if cls in {"MEL", "NV", "BCC"} else 0) for cls in config.CLASS_NAMES
    }
    with pytest.raises(DatasetVerificationError, match="Invalid image"):
        verify_raw_dataset(
            raw_dir=bad_dir,
            expected_total=3,
            expected_splits={"train": 1, "val": 1, "test": 1},
            expected_classes=expected_classes,
        )


def test_download_dataset_auto_falls_back_to_cli_and_stages_nested_archive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nested_source = _build_synthetic_raw_dir(tmp_path / "archive" / "nested_v1")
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


def test_download_dataset_recovers_from_partial_staging_when_force_false(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_raw = _build_synthetic_raw_dir(tmp_path / "source_raw")
    partial_raw = tmp_path / "partial_raw"
    (partial_raw / "images" / "train" / "MEL").mkdir(parents=True, exist_ok=True)
    (partial_raw / "labels.csv").write_text("truncated", encoding="utf-8")

    monkeypatch.setattr(download_data, "_download_with_kagglehub", lambda _slug: source_raw)

    download_dataset(raw_dir=partial_raw, method="kagglehub", force=False)
    expected_classes = {
        cls: (1 if cls in {"MEL", "NV", "BCC"} else 0) for cls in config.CLASS_NAMES
    }
    report = verify_raw_dataset(
        raw_dir=partial_raw,
        expected_total=3,
        expected_splits={"train": 1, "val": 1, "test": 1},
        expected_classes=expected_classes,
    )
    assert report.total_rows == 3


def test_download_dataset_auto_does_not_fallback_on_staging_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_raw = _build_synthetic_raw_dir(tmp_path / "source_raw")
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


def test_verify_raw_dataset_rejects_corrupted_image_non_grayscale_mask_and_orphan_file(
    tmp_path: Path,
) -> None:
    expected_classes = {
        cls: (1 if cls in {"MEL", "NV", "BCC"} else 0) for cls in config.CLASS_NAMES
    }

    corrupt_dir = _build_synthetic_raw_dir(tmp_path / "corrupt")
    (corrupt_dir / "images/train/MEL/ISIC_0000001.jpg").write_bytes(b"not-a-jpeg")
    with pytest.raises(DatasetVerificationError, match="Corrupted image"):
        verify_raw_dataset(
            raw_dir=corrupt_dir,
            expected_total=3,
            expected_splits={"train": 1, "val": 1, "test": 1},
            expected_classes=expected_classes,
        )

    rgb_mask_dir = _build_synthetic_raw_dir(tmp_path / "rgb_mask")
    Image.new("RGB", (224, 224), color=(255, 255, 255)).save(
        rgb_mask_dir / "masks/train/MEL/ISIC_0000001.png", format="PNG"
    )
    with pytest.raises(DatasetVerificationError, match="Invalid mask"):
        verify_raw_dataset(
            raw_dir=rgb_mask_dir,
            expected_total=3,
            expected_splits={"train": 1, "val": 1, "test": 1},
            expected_classes=expected_classes,
        )

    orphan_dir = _build_synthetic_raw_dir(tmp_path / "orphan")
    (orphan_dir / "images/train/MEL/stray.png").write_bytes(b"extra")
    with pytest.raises(DatasetVerificationError, match="Disk image count mismatch"):
        verify_raw_dataset(
            raw_dir=orphan_dir,
            expected_total=3,
            expected_splits={"train": 1, "val": 1, "test": 1},
            expected_classes=expected_classes,
        )

    with pytest.raises(ValueError, match="max_workers"):
        verify_raw_dataset(
            raw_dir=orphan_dir,
            expected_total=3,
            expected_splits={"train": 1, "val": 1, "test": 1},
            expected_classes=expected_classes,
            max_workers=0,
        )


def test_verify_raw_dataset_rejects_bad_schema_duplicate_id_and_traversal_path(
    tmp_path: Path,
) -> None:
    expected_classes = {
        cls: (1 if cls in {"MEL", "NV", "BCC"} else 0) for cls in config.CLASS_NAMES
    }

    bad_schema_dir = _build_synthetic_raw_dir(tmp_path / "bad_schema")
    df = pd.read_csv(bad_schema_dir / "labels.csv")
    df.drop(columns=["sex"]).to_csv(bad_schema_dir / "labels.csv", index=False)
    with pytest.raises(DatasetVerificationError, match="columns mismatch"):
        verify_raw_dataset(
            raw_dir=bad_schema_dir,
            expected_total=3,
            expected_splits={"train": 1, "val": 1, "test": 1},
            expected_classes=expected_classes,
        )

    dup_dir = _build_synthetic_raw_dir(tmp_path / "dup_id")
    df_dup = pd.read_csv(dup_dir / "labels.csv")
    df_dup.loc[1, "image"] = df_dup.loc[0, "image"]
    df_dup.to_csv(dup_dir / "labels.csv", index=False)
    with pytest.raises(DatasetVerificationError, match="duplicate image IDs"):
        verify_raw_dataset(
            raw_dir=dup_dir,
            expected_total=3,
            expected_splits={"train": 1, "val": 1, "test": 1},
            expected_classes=expected_classes,
        )

    traversal_dir = _build_synthetic_raw_dir(tmp_path / "traversal")
    df_trav = pd.read_csv(traversal_dir / "labels.csv")
    df_trav.loc[0, "image_path"] = "../outside.jpg"
    df_trav.to_csv(traversal_dir / "labels.csv", index=False)
    with pytest.raises(DatasetVerificationError, match="Non-canonical"):
        verify_raw_dataset(
            raw_dir=traversal_dir,
            expected_total=3,
            expected_splits={"train": 1, "val": 1, "test": 1},
            expected_classes=expected_classes,
        )


@pytest.mark.slow
def test_verify_raw_dataset_passes_on_project_raw_data() -> None:
    if not config.LABELS_CSV_PATH.is_file():
        pytest.skip("Raw dataset is not staged locally.")

    report = verify_raw_dataset(raw_dir=config.RAW_DATA_DIR, check_dimensions=True)
    assert report.total_rows == config.EXPECTED_TOTAL_IMAGES
    assert report.split_counts == config.EXPECTED_SPLIT_COUNTS
    assert report.class_counts == config.EXPECTED_CLASS_COUNTS
    assert report.image_size == config.IMAGE_SIZE
    assert report.mask_modes == ("L",)
    assert report.missing_counts["lesion_id"] == 2_084

"""Unit and integration tests for W0.3 PyTorch Dataset and dermoscopy transforms."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from albumentations.pytorch import ToTensorV2
from numpy.typing import NDArray
from PIL import Image
from torch.utils.data import Subset, WeightedRandomSampler

from src import config
from src.data import dataset as dataset_module
from src.data.dataset import (
    ISICDataset,
    build_dataloader,
    build_transforms,
    load_split_dataframe,
    resolve_backbone_norm_config,
    seed_dataloader_worker,
)
from src.data.leakage_check import LeakageAuditError
from src.utils import seed_everything


def _create_synthetic_dataset(
    root: Path,
    *,
    lesion_ids: tuple[str, str, str, str] = ("HAM_0001", "HAM_0002", "BCN_0003", ""),
) -> tuple[Path, pd.DataFrame]:
    """Create a minimal 4-image synthetic dataset with asymmetric RGB images and masks."""
    specs = [
        ("ISIC_0001", "MEL", "train", lesion_ids[0], 65.0, "male", "posterior torso"),
        ("ISIC_0002", "DF", "train", lesion_ids[1], 45.0, "female", "lower extremity"),
        ("ISIC_0003", "NV", "val", lesion_ids[2], 30.0, "female", "anterior torso"),
        ("ISIC_0004", "SCC", "test", lesion_ids[3], np.nan, np.nan, np.nan),
    ]
    rows = []
    for idx, (image_id, label, split, lesion_id, age, sex, site) in enumerate(specs):
        img_rel = f"images/{split}/{label}/{image_id}.jpg"
        mask_rel = f"masks/{split}/{label}/{image_id}.png"
        img_path = root / img_rel
        mask_path = root / mask_rel
        img_path.parent.mkdir(parents=True, exist_ok=True)
        mask_path.parent.mkdir(parents=True, exist_ok=True)

        # Paint an asymmetric corner block so geometric flips visibly move image and mask together.
        rgb = np.full((224, 224, 3), 40 + idx * 15, dtype=np.uint8)
        rgb[10:90, 10:70] = (220, 90 + idx * 20, 60)
        Image.fromarray(rgb, mode="RGB").save(img_path, format="JPEG", quality=95)

        mask = np.zeros((224, 224), dtype=np.uint8)
        mask[10:90, 10:70] = 255
        Image.fromarray(mask, mode="L").save(mask_path, format="PNG")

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

    df = pd.DataFrame(rows, columns=list(config.LABELS_COLUMNS))
    df.to_csv(root / "labels.csv", index=False)
    return root, df


def _flatten_transforms(compose: A.BaseCompose) -> list[A.BasicTransform]:
    """Recursively flatten Albumentations Compose and OneOf children for inspection."""
    result: list[A.BasicTransform] = []
    for op in compose.transforms:
        if isinstance(op, A.BaseCompose):
            result.extend(_flatten_transforms(op))
        else:
            result.append(op)
    return result


def test_resolve_backbone_norm_config_supports_aliases_and_core_backbones() -> None:
    alias_cfg = resolve_backbone_norm_config("mobilenetv3_large")
    canonical_cfg = resolve_backbone_norm_config("mobilenetv3_large_100")
    assert alias_cfg == canonical_cfg
    assert alias_cfg.backbone_name == "mobilenetv3_large_100"
    assert alias_cfg.image_size == (224, 224)

    for backbone in ("efficientnet_b0", "resnet50", "convnext_tiny"):
        cfg = resolve_backbone_norm_config(backbone)
        assert cfg.backbone_name == backbone
        assert len(cfg.mean) == 3 and len(cfg.std) == 3
        assert all(val > 0.0 for val in cfg.std)

    with pytest.raises(ValueError, match="non-empty"):
        resolve_backbone_norm_config("   ")


def test_build_transforms_eval_splits_are_deterministic_and_block_augmentation() -> None:
    rng = np.random.default_rng(42)
    sample_img = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)

    for split in ("val", "test"):
        eval_tf = build_transforms(split=split, backbone_name="convnext_tiny")
        op_types = [type(op) for op in eval_tf.transforms]
        assert op_types == [A.Resize, A.Normalize, ToTensorV2]

        resize_op = eval_tf.transforms[0]
        assert isinstance(resize_op, A.Resize)
        assert resize_op.interpolation == cv2.INTER_LINEAR
        assert resize_op.mask_interpolation == cv2.INTER_NEAREST

        out_a = eval_tf(image=sample_img)["image"]
        out_b = eval_tf(image=sample_img)["image"]
        assert torch.equal(out_a, out_b)
        assert tuple(out_a.shape) == (3, 224, 224)

        for bad_level in ("light", "medium"):
            with pytest.raises(ValueError, match="forbidden"):
                build_transforms(split=split, aug_level=bad_level)


def test_build_transforms_enforces_dermoscopy_abcd_bounds_and_interpolations() -> None:
    for level in ("light", "medium"):
        tf = build_transforms(split="train", aug_level=level, seed=42)
        flat_ops = _flatten_transforms(tf)
        crops = [op for op in flat_ops if isinstance(op, A.RandomResizedCrop)]
        jitters = [op for op in flat_ops if isinstance(op, A.ColorJitter)]
        resizes = [op for op in flat_ops if isinstance(op, A.Resize)]
        affines = [op for op in flat_ops if isinstance(op, A.Affine)]

        assert len(crops) == 1
        assert crops[0].scale[0] >= 0.85
        assert crops[0].interpolation == cv2.INTER_LINEAR
        assert crops[0].mask_interpolation == cv2.INTER_NEAREST

        assert len(resizes) == 1
        assert resizes[0].interpolation == cv2.INTER_LINEAR
        assert resizes[0].mask_interpolation == cv2.INTER_NEAREST

        assert len(jitters) == 1
        assert abs(jitters[0].hue[0]) <= 0.02 and abs(jitters[0].hue[1]) <= 0.02
        assert jitters[0].brightness[0] >= 0.88 and jitters[0].brightness[1] <= 1.12

        if level == "medium":
            # Verify Affine and RandomResizedCrop are mutually exclusive inside OneOf.
            one_ofs = [op for op in tf.transforms if isinstance(op, A.OneOf)]
            assert len(one_ofs) == 1
            one_of_types = {type(child) for child in one_ofs[0].transforms}
            assert one_of_types == {A.Affine, A.RandomResizedCrop}

            assert len(affines) == 1
            assert affines[0].interpolation == cv2.INTER_LINEAR
            assert affines[0].mask_interpolation == cv2.INTER_NEAREST
            scale_cfg = affines[0].scale
            assert isinstance(scale_cfg, dict)
            max_scale = max(scale_cfg["x"][1], scale_cfg["y"][1])
            assert (1.0 / (max_scale**2)) >= 0.85

            dropouts = [op for op in flat_ops if isinstance(op, A.CoarseDropout)]
            assert len(dropouts) == 1
            assert dropouts[0].fill_mask is None

    with pytest.raises(ValueError, match="crop_scale_min"):
        build_transforms(split="train", aug_level="medium", crop_scale_min=0.70)

    with pytest.raises(ValueError, match="hue"):
        build_transforms(split="train", aug_level="medium", hue=0.05)

    with pytest.raises(ValueError, match="brightness"):
        build_transforms(split="train", aug_level="medium", brightness=0.25)

    with pytest.raises(ValueError, match="seed must be >= 0"):
        build_transforms(split="train", aug_level="medium", seed=-1)


def test_build_transforms_train_augmentation_is_deterministic_with_seed() -> None:
    rng = np.random.default_rng(7)
    sample_img = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)

    seed_everything(42)
    tf_a = build_transforms("train", aug_level="medium")
    outputs_a = [tf_a(image=sample_img)["image"] for _ in range(5)]

    seed_everything(42)
    tf_b = build_transforms("train", aug_level="medium")
    outputs_b = [tf_b(image=sample_img)["image"] for _ in range(5)]

    for out_a, out_b in zip(outputs_a, outputs_b, strict=True):
        assert torch.equal(out_a, out_b)

    # Explicit seed parameter reproduces the same output sequence regardless of global RNG state.
    tf_explicit_a = build_transforms("train", aug_level="medium", seed=123)
    tf_explicit_b = build_transforms("train", aug_level="medium", seed=123)
    assert torch.equal(tf_explicit_a(image=sample_img)["image"], tf_explicit_b(image=sample_img)["image"])


def test_seed_dataloader_worker_propagates_distinct_seeds_to_transform(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_dir, df = _create_synthetic_dataset(tmp_path / "raw")
    train_df = df.loc[df["split"] == "train"].reset_index(drop=True)
    ds_worker_0 = ISICDataset(train_df, split="train", raw_dir=raw_dir, aug_level="medium", seed=42)
    ds_worker_1 = ISICDataset(train_df, split="train", raw_dir=raw_dir, aug_level="medium", seed=42)

    recorded_seeds: list[int] = []

    def _wrap_set_seed(compose: A.Compose) -> None:
        orig_set_seed = compose.set_random_seed

        def _tracked(seed: int) -> None:
            recorded_seeds.append(seed)
            orig_set_seed(seed)

        monkeypatch.setattr(compose, "set_random_seed", _tracked)

    _wrap_set_seed(ds_worker_0.transform)
    _wrap_set_seed(ds_worker_1.transform)

    # Verify Subset unwrapping works as well as direct ISICDataset access.
    monkeypatch.setattr(torch, "initial_seed", lambda: 10_000)
    monkeypatch.setattr(dataset_module, "get_worker_info", lambda: SimpleNamespace(dataset=Subset(ds_worker_0, [0])))
    seed_dataloader_worker(0)

    monkeypatch.setattr(torch, "initial_seed", lambda: 10_001)
    monkeypatch.setattr(dataset_module, "get_worker_info", lambda: SimpleNamespace(dataset=ds_worker_1))
    seed_dataloader_worker(1)

    assert recorded_seeds == [10_000, 10_001]

    # Different worker seeds produce distinct augmentation streams over multiple draws.
    draws_0 = [ds_worker_0[0]["image"] for _ in range(6)]
    draws_1 = [ds_worker_1[0]["image"] for _ in range(6)]
    assert any(not torch.equal(a, b) for a, b in zip(draws_0, draws_1, strict=True))


def test_dataset_h1_label_mapping_and_eval_determinism(tmp_path: Path) -> None:
    raw_dir, df = _create_synthetic_dataset(tmp_path / "raw")
    train_df = df.loc[df["split"] == "train"].reset_index(drop=True)
    val_df = df.loc[df["split"] == "val"].reset_index(drop=True)
    test_df = df.loc[df["split"] == "test"].reset_index(drop=True)

    train_ds = ISICDataset(train_df, split="train", raw_dir=raw_dir, aug_level="none")
    val_ds = ISICDataset(val_df, split="val", raw_dir=raw_dir)
    test_ds = ISICDataset(test_df, split="test", raw_dir=raw_dir)

    assert len(train_ds) == 2
    assert int(train_ds[0]["label"]) == config.CLASS_TO_IDX["MEL"]
    assert int(train_ds[1]["label"]) == config.CLASS_TO_IDX["DF"]
    assert int(val_ds[0]["label"]) == config.CLASS_TO_IDX["NV"]
    assert int(test_ds[0]["label"]) == config.CLASS_TO_IDX["SCC"]
    assert test_ds[0]["image_id"] == "ISIC_0004"

    first_val = val_ds[0]["image"]
    second_val = val_ds[0]["image"]
    assert first_val.dtype == torch.float32
    assert tuple(first_val.shape) == (3, 224, 224)
    assert torch.equal(first_val, second_val)


def test_dataset_explicit_320_preserves_pixels_without_double_resize(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw320"
    img_rel = "images/train/MEL/ISIC_320_01.png"
    mask_rel = "masks/train/MEL/ISIC_320_01.png"
    (raw_dir / img_rel).parent.mkdir(parents=True, exist_ok=True)
    (raw_dir / mask_rel).parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, size=(320, 320, 3), dtype=np.uint8)
    mask = np.zeros((320, 320), dtype=np.uint8)
    mask[80:220, 90:240] = 255
    Image.fromarray(rgb, mode="RGB").save(raw_dir / img_rel, format="PNG")
    Image.fromarray(mask, mode="L").save(raw_dir / mask_rel, format="PNG")

    df = pd.DataFrame(
        [
            {
                "image": "ISIC_320_01",
                "label": "MEL",
                "split": "train",
                "image_path": img_rel,
                "mask_path": mask_rel,
                "lesion_id": "HAM_320_01",
                "age_approx": 60.0,
                "sex": "male",
                "anatom_site_general": "posterior torso",
            }
        ],
        columns=list(config.LABELS_COLUMNS),
    )

    cfg = resolve_backbone_norm_config("efficientnet_b0")
    ds_eval = ISICDataset(
        df,
        split="train",
        raw_dir=raw_dir,
        backbone_name="efficientnet_b0",
        aug_level="none",
        image_size=config.RAW_IMAGE_SIZE,
        return_mask=True,
    )
    sample_a = ds_eval[0]
    sample_b = ds_eval[0]
    expected = ((rgb.astype(np.float32) / 255.0) - np.asarray(cfg.mean, dtype=np.float32)) / np.asarray(
        cfg.std, dtype=np.float32
    )
    expected = np.transpose(expected, (2, 0, 1))

    assert tuple(sample_a["image"].shape) == (3, 320, 320)
    assert sample_a["image"].dtype == torch.float32
    assert tuple(sample_a["mask"].shape) == (1, 320, 320)
    assert set(torch.unique(sample_a["mask"]).tolist()) == {0.0, 1.0}
    assert torch.equal(sample_a["image"], sample_b["image"])
    assert float(np.max(np.abs(sample_a["image"].numpy() - expected))) < 1e-6

    ds_light = ISICDataset(
        df,
        split="train",
        raw_dir=raw_dir,
        backbone_name="efficientnet_b0",
        aug_level="light",
        image_size=config.RAW_IMAGE_SIZE,
        seed=42,
    )
    assert tuple(ds_light[0]["image"].shape) == (3, 320, 320)


def test_dataset_train_augmentation_preserves_mask_alignment(tmp_path: Path) -> None:
    raw_dir, df = _create_synthetic_dataset(tmp_path / "raw")
    train_df = df.loc[df["split"] == "train"].reset_index(drop=True)

    # Use deterministic horizontal flip (p=1.0) to verify synchronized image and mask alignment.
    flip_tf = A.Compose(
        [
            A.HorizontalFlip(p=1.0),
            A.Resize(height=224, width=224, interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST),
            A.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)),
            ToTensorV2(),
        ]
    )
    ds = ISICDataset(
        train_df,
        split="train",
        raw_dir=raw_dir,
        transform=flip_tf,
        return_mask=True,
    )
    sample = ds[0]
    mask = sample["mask"]
    assert mask.dtype == torch.float32
    assert tuple(mask.shape) == (1, 224, 224)
    assert set(torch.unique(mask).tolist()).issubset({0.0, 1.0})

    # Original white block was at columns [10:70]; after horizontal flip it moves to [154:214].
    assert float(mask[0, 50, 30]) == 0.0
    assert float(mask[0, 50, 180]) == 1.0
    # Red channel inside flipped lesion block stays much brighter than background.
    assert float(sample["image"][0, 50, 180]) > float(sample["image"][0, 50, 30])


def test_dataset_medium_augmentation_with_mask_keeps_binary_and_intact_under_dropout(tmp_path: Path) -> None:
    raw_dir, df = _create_synthetic_dataset(tmp_path / "raw")
    train_df = df.loc[df["split"] == "train"].reset_index(drop=True)

    ds = ISICDataset(
        train_df,
        split="train",
        raw_dir=raw_dir,
        aug_level="medium",
        return_mask=True,
        seed=42,
    )
    for _ in range(6):
        sample = ds[0]
        mask = sample["mask"]
        assert mask.dtype == torch.float32
        assert tuple(mask.shape) == (1, 224, 224)
        assert set(torch.unique(mask).tolist()).issubset({0.0, 1.0})

    # Isolate the configured CoarseDropout(fill_mask=None) at p=1.0 on an all-ones mask to prove no holes appear.
    dropouts = [op for op in _flatten_transforms(ds.transform) if isinstance(op, A.CoarseDropout)]
    assert len(dropouts) == 1
    assert dropouts[0].fill_mask is None
    forced_dropout = A.Compose(
        [
            A.CoarseDropout(
                num_holes_range=dropouts[0].num_holes_range,
                hole_height_range=dropouts[0].hole_height_range,
                hole_width_range=dropouts[0].hole_width_range,
                fill=0,
                fill_mask=dropouts[0].fill_mask,
                p=1.0,
            ),
            ToTensorV2(),
        ],
        seed=42,
    )
    solid_img = np.full((224, 224, 3), 180, dtype=np.uint8)
    solid_mask = np.ones((224, 224), dtype=np.uint8)
    dropped = forced_dropout(image=solid_img, mask=solid_mask)
    assert int((dropped["image"] == 0).sum()) > 0
    assert int((dropped["mask"] == 1).sum()) == 224 * 224


def test_dataset_validates_image_ids_empty_df_and_invalid_paths(tmp_path: Path) -> None:
    raw_dir, df = _create_synthetic_dataset(tmp_path / "raw")
    train_df = df.loc[df["split"] == "train"].reset_index(drop=True)

    # Empty DataFrame is rejected.
    with pytest.raises(ValueError, match="empty DataFrame"):
        ISICDataset(train_df.iloc[0:0], split="train", raw_dir=raw_dir)

    # Whitespace around image_id is normalized cleanly.
    padded_df = train_df.copy()
    padded_df["image"] = ["  ISIC_0001  ", "\tISIC_0002 "]
    padded_ds = ISICDataset(padded_df, split="train", raw_dir=raw_dir, aug_level="none")
    assert padded_ds.image_ids == ("ISIC_0001", "ISIC_0002")
    assert padded_ds[0]["image_id"] == "ISIC_0001"

    # NaN image_id must raise instead of turning into "nan".
    nan_id_df = train_df.copy()
    nan_id_df.iloc[0, nan_id_df.columns.get_loc("image")] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        ISICDataset(nan_id_df, split="train", raw_dir=raw_dir)

    # Empty or whitespace-only image_id is rejected.
    empty_id_df = train_df.copy()
    empty_id_df.iloc[1, empty_id_df.columns.get_loc("image")] = "   "
    with pytest.raises(ValueError, match="empty or whitespace-only"):
        ISICDataset(empty_id_df, split="train", raw_dir=raw_dir)

    # Duplicate image_ids (including after stripping) are rejected.
    dup_id_df = train_df.copy()
    dup_id_df["image"] = ["ISIC_0001", " ISIC_0001 "]
    with pytest.raises(ValueError, match="duplicate image IDs"):
        ISICDataset(dup_id_df, split="train", raw_dir=raw_dir)

    # Rooted or drive-prefixed paths are rejected via shared resolve_relative_path.
    rooted_df = df.loc[df["split"] == "val"].copy()
    rooted_df.iloc[0, rooted_df.columns.get_loc("image_path")] = "/images/val/NV/ISIC_0003.jpg"
    with pytest.raises(ValueError, match="relative"):
        ISICDataset(rooted_df, split="val", raw_dir=raw_dir)


def test_dataset_rejects_mixed_splits_bad_labels_traversal_and_conflicting_hooks(
    tmp_path: Path,
) -> None:
    raw_dir, df = _create_synthetic_dataset(tmp_path / "raw")

    with pytest.raises(ValueError, match="mismatched split"):
        ISICDataset(df, split="train", raw_dir=raw_dir)

    bad_label_df = df.loc[df["split"] == "train"].copy()
    bad_label_df.iloc[0, bad_label_df.columns.get_loc("label")] = "UNKNOWN_CLS"
    with pytest.raises(ValueError, match="class labels"):
        ISICDataset(bad_label_df, split="train", raw_dir=raw_dir)

    trav_df = df.loc[df["split"] == "val"].copy()
    trav_df.iloc[0, trav_df.columns.get_loc("image_path")] = "../outside.jpg"
    with pytest.raises(ValueError, match="escapes"):
        ISICDataset(trav_df, split="val", raw_dir=raw_dir)

    abs_df = df.loc[df["split"] == "val"].copy()
    abs_df.iloc[0, abs_df.columns.get_loc("image_path")] = str((tmp_path / "abs.jpg").resolve())
    with pytest.raises(ValueError, match="relative"):
        ISICDataset(abs_df, split="val", raw_dir=raw_dir)

    val_df = df.loc[df["split"] == "val"].reset_index(drop=True)
    with pytest.raises(ValueError, match="Cannot combine return_mask"):
        ISICDataset(
            val_df,
            split="val",
            raw_dir=raw_dir,
            return_mask=True,
            roi_crop_fn=lambda img, _mask: img,
        )


def test_dataset_missing_or_corrupt_image_and_mask_include_image_id_context(tmp_path: Path) -> None:
    raw_dir, df = _create_synthetic_dataset(tmp_path / "raw")
    val_df = df.loc[df["split"] == "val"].reset_index(drop=True)
    img_path = raw_dir / str(val_df.loc[0, "image_path"])
    mask_path = raw_dir / str(val_df.loc[0, "mask_path"])

    # Missing image raises FileNotFoundError with image_id and relative path.
    img_path.unlink()
    ds = ISICDataset(val_df, split="val", raw_dir=raw_dir)
    with pytest.raises(FileNotFoundError, match=r"ISIC_0003.*images/val/NV/ISIC_0003\.jpg"):
        _ = ds[0]

    # Corrupted image raises ValueError with image_id and relative path.
    img_path.write_bytes(b"not-a-valid-jpeg-file")
    with pytest.raises(ValueError, match=r"ISIC_0003.*images/val/NV/ISIC_0003\.jpg"):
        _ = ds[0]

    # Restore valid image and test missing/corrupted mask.
    Image.new("RGB", (224, 224), color=(100, 100, 100)).save(img_path, format="JPEG")
    mask_ds = ISICDataset(val_df, split="val", raw_dir=raw_dir, return_mask=True)

    mask_path.unlink()
    with pytest.raises(FileNotFoundError, match=r"ISIC_0003.*masks/val/NV/ISIC_0003\.png"):
        _ = mask_ds[0]

    mask_path.write_bytes(b"corrupt-png-bytes")
    with pytest.raises(ValueError, match=r"ISIC_0003.*masks/val/NV/ISIC_0003\.png"):
        _ = mask_ds[0]


def test_dataset_supports_optional_metadata_and_roi_crop_hook(tmp_path: Path) -> None:
    raw_dir, df = _create_synthetic_dataset(tmp_path / "raw")
    val_df = df.loc[df["split"] == "val"].reset_index(drop=True)
    meta = np.array([[0.5, 1.0, 0.0, 0.0]], dtype=np.float32)

    hook_called = False

    def _mock_roi_crop(image_np: NDArray[np.uint8], mask_np: NDArray[np.uint8]) -> NDArray[np.uint8]:
        nonlocal hook_called
        hook_called = True
        assert image_np.shape == (224, 224, 3)
        assert image_np.dtype == np.uint8
        assert mask_np.shape == (224, 224)
        assert mask_np.dtype == np.uint8
        assert set(np.unique(mask_np).tolist()).issubset({0, 1})
        return image_np[10:90, 10:70]

    ds = ISICDataset(
        val_df,
        split="val",
        raw_dir=raw_dir,
        metadata_features=meta,
        roi_crop_fn=_mock_roi_crop,
    )
    sample = ds[0]
    assert hook_called
    assert tuple(sample["image"].shape) == (3, 224, 224)
    assert sample["metadata"].dtype == torch.float32
    assert torch.allclose(sample["metadata"], torch.tensor([0.5, 1.0, 0.0, 0.0]))

    with pytest.raises(ValueError, match="NaN or Inf"):
        ISICDataset(
            val_df,
            split="val",
            raw_dir=raw_dir,
            metadata_features=np.array([[np.nan, 0.0]], dtype=np.float32),
        )

    with pytest.raises(ValueError, match="d_meta >= 1"):
        ISICDataset(
            val_df,
            split="val",
            raw_dir=raw_dir,
            metadata_features=np.empty((len(val_df), 0), dtype=np.float32),
        )


@pytest.mark.parametrize(
    "bad_output",
    [
        np.zeros((32, 32), dtype=np.uint8),
        np.zeros((0, 32, 3), dtype=np.uint8),
        np.zeros((32, 32, 4), dtype=np.uint8),
        np.zeros((32, 32, 3), dtype=np.float32),
        None,
    ],
)
def test_dataset_rejects_invalid_roi_crop_fn_outputs(tmp_path: Path, bad_output: Any) -> None:
    raw_dir, df = _create_synthetic_dataset(tmp_path / "raw")
    val_df = df.loc[df["split"] == "val"].reset_index(drop=True)

    ds = ISICDataset(
        val_df,
        split="val",
        raw_dir=raw_dir,
        roi_crop_fn=lambda _img, _mask: bad_output,
    )
    with pytest.raises(ValueError, match=r"roi_crop_fn.*ISIC_0003.*3D RGB uint8"):
        _ = ds[0]


def test_build_dataloader_enforces_eval_guards_and_supports_train_sampler(
    tmp_path: Path,
) -> None:
    raw_dir, df = _create_synthetic_dataset(tmp_path / "raw")
    train_df = df.loc[df["split"] == "train"].reset_index(drop=True)
    val_df = df.loc[df["split"] == "val"].reset_index(drop=True)
    test_df = df.loc[df["split"] == "test"].reset_index(drop=True)

    for split_name, split_df in (("val", val_df), ("test", test_df)):
        eval_ds = ISICDataset(split_df, split=split_name, raw_dir=raw_dir)
        with pytest.raises(ValueError, match="shuffle=True is forbidden"):
            build_dataloader(eval_ds, batch_size=1, shuffle=True)

        sampler = WeightedRandomSampler(weights=[1.0], num_samples=1, replacement=True)
        with pytest.raises(ValueError, match="Custom sampler is forbidden"):
            build_dataloader(eval_ds, batch_size=1, sampler=sampler)

        with pytest.raises(ValueError, match="drop_last=True is forbidden"):
            build_dataloader(eval_ds, batch_size=1, drop_last=True)

    train_ds = ISICDataset(train_df, split="train", raw_dir=raw_dir, aug_level="none")
    seed_everything(42)
    loader_a = build_dataloader(train_ds, batch_size=1, shuffle=True, drop_last=True, seed=42)
    ids_a = [batch["image_id"][0] for batch in loader_a]

    seed_everything(42)
    loader_b = build_dataloader(train_ds, batch_size=1, shuffle=True, drop_last=True, seed=42)
    ids_b = [batch["image_id"][0] for batch in loader_b]
    assert ids_a == ids_b

    train_sampler = WeightedRandomSampler(weights=[0.2, 0.8], num_samples=2, replacement=True)
    sampled_loader = build_dataloader(train_ds, batch_size=2, sampler=train_sampler, seed=42)
    batch = next(iter(sampled_loader))
    assert tuple(batch["image"].shape) == (2, 3, 224, 224)


def test_build_dataloader_persistent_workers_and_prefetch_factor_guards(tmp_path: Path) -> None:
    raw_dir, df = _create_synthetic_dataset(tmp_path / "raw")
    train_df = df.loc[df["split"] == "train"].reset_index(drop=True)
    train_ds = ISICDataset(train_df, split="train", raw_dir=raw_dir, aug_level="none")

    # Safe no-op when num_workers == 0 (PyTorch forbids non-default values with 0 workers).
    loader_zero = build_dataloader(
        train_ds,
        batch_size=1,
        num_workers=0,
        persistent_workers=True,
        prefetch_factor=4,
        seed=42,
    )
    assert loader_zero.persistent_workers is False
    assert loader_zero.prefetch_factor is None

    loader_one = build_dataloader(
        train_ds,
        batch_size=1,
        num_workers=1,
        persistent_workers=True,
        prefetch_factor=4,
        seed=42,
    )
    assert loader_one.persistent_workers is True
    assert loader_one.prefetch_factor == 4
    del loader_one

    with pytest.raises(ValueError, match="prefetch_factor must be >= 1"):
        build_dataloader(train_ds, batch_size=1, num_workers=1, prefetch_factor=0)


def test_load_split_dataframe_enforces_zero_leakage(tmp_path: Path) -> None:
    clean_dir, _ = _create_synthetic_dataset(tmp_path / "clean")
    train_df = load_split_dataframe(
        "train",
        labels_path=clean_dir / "labels.csv",
        expected_splits={"train": 2, "val": 1, "test": 1},
    )
    assert list(train_df["image"]) == ["ISIC_0001", "ISIC_0002"]
    assert "cluster_id" in train_df.columns and "label_idx" in train_df.columns

    leaky_dir, _ = _create_synthetic_dataset(
        tmp_path / "leaky",
        lesion_ids=("HAM_0001", "HAM_0002", "HAM_0001", ""),
    )
    with pytest.raises(LeakageAuditError, match="leakage"):
        load_split_dataframe(
            "train",
            labels_path=leaky_dir / "labels.csv",
            expected_splits={"train": 2, "val": 1, "test": 1},
        )


@pytest.mark.slow
def test_dataset_loads_real_raw_splits_and_preserves_h1_contract() -> None:
    if not config.LABELS_CSV_PATH.is_file():
        pytest.skip("Raw dataset is not staged locally.")

    for split_name, expected_count in config.EXPECTED_SPLIT_COUNTS.items():
        split_df = load_split_dataframe(split_name)
        assert len(split_df) == expected_count

        aug_level = "medium" if split_name == "train" else "none"
        ds = ISICDataset(
            split_df.head(4).copy(),
            split=split_name,
            backbone_name="efficientnet_b0",
            aug_level=aug_level,
            return_mask=(split_name == "train"),
        )
        sample = ds[0]
        assert tuple(sample["image"].shape) == (3, 224, 224)
        assert sample["image"].dtype == torch.float32
        assert torch.isfinite(sample["image"]).all()
        assert 0 <= int(sample["label"]) < config.NUM_CLASSES
        if split_name == "train":
            assert tuple(sample["mask"].shape) == (1, 224, 224)
            assert set(torch.unique(sample["mask"]).tolist()).issubset({0.0, 1.0})

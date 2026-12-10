"""Unit and integration tests for W0.3 PyTorch Dataset and dermoscopy transforms."""

from __future__ import annotations

from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd
import pytest
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import WeightedRandomSampler

from src import config
from src.data.dataset import (
    ISICDataset,
    build_dataloader,
    build_transforms,
    load_split_dataframe,
    resolve_backbone_norm_config,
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

        out_a = eval_tf(image=sample_img)["image"]
        out_b = eval_tf(image=sample_img)["image"]
        assert torch.equal(out_a, out_b)
        assert tuple(out_a.shape) == (3, 224, 224)

        for bad_level in ("light", "medium"):
            with pytest.raises(ValueError, match="forbidden"):
                build_transforms(split=split, aug_level=bad_level)


def test_build_transforms_enforces_dermoscopy_abcd_bounds() -> None:
    for level in ("light", "medium"):
        tf = build_transforms(split="train", aug_level=level)
        crops = [op for op in tf.transforms if isinstance(op, A.RandomResizedCrop)]
        jitters = [op for op in tf.transforms if isinstance(op, A.ColorJitter)]
        assert len(crops) == 1
        assert crops[0].scale[0] >= 0.85
        assert len(jitters) == 1
        assert abs(jitters[0].hue[0]) <= 0.02 and abs(jitters[0].hue[1]) <= 0.02
        assert jitters[0].brightness[0] >= 0.88 and jitters[0].brightness[1] <= 1.12

    with pytest.raises(ValueError, match="crop_scale_min"):
        build_transforms(split="train", aug_level="medium", crop_scale_min=0.70)

    with pytest.raises(ValueError, match="hue"):
        build_transforms(split="train", aug_level="medium", hue=0.05)

    with pytest.raises(ValueError, match="brightness"):
        build_transforms(split="train", aug_level="medium", brightness=0.25)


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


def test_dataset_train_augmentation_preserves_mask_alignment(tmp_path: Path) -> None:
    raw_dir, df = _create_synthetic_dataset(tmp_path / "raw")
    train_df = df.loc[df["split"] == "train"].reset_index(drop=True)

    # Use deterministic horizontal flip (p=1.0) to verify synchronized image and mask alignment.
    flip_tf = A.Compose(
        [
            A.HorizontalFlip(p=1.0),
            A.Resize(height=224, width=224),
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
    with pytest.raises(ValueError, match="escapes raw_dir"):
        ISICDataset(trav_df, split="val", raw_dir=raw_dir)

    abs_df = df.loc[df["split"] == "val"].copy()
    abs_df.iloc[0, abs_df.columns.get_loc("image_path")] = str((tmp_path / "abs.jpg").resolve())
    with pytest.raises(ValueError, match="relative path"):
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


def test_dataset_supports_optional_metadata_and_roi_crop_hook(tmp_path: Path) -> None:
    raw_dir, df = _create_synthetic_dataset(tmp_path / "raw")
    val_df = df.loc[df["split"] == "val"].reset_index(drop=True)
    meta = np.array([[0.5, 1.0, 0.0, 0.0]], dtype=np.float32)

    hook_called = False

    def _mock_roi_crop(image_np: np.ndarray, mask_np: np.ndarray) -> np.ndarray:
        nonlocal hook_called
        hook_called = True
        assert image_np.shape == (224, 224, 3)
        assert mask_np.shape == (224, 224)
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


def test_build_dataloader_enforces_eval_order_and_supports_train_sampler(
    tmp_path: Path,
) -> None:
    raw_dir, df = _create_synthetic_dataset(tmp_path / "raw")
    train_df = df.loc[df["split"] == "train"].reset_index(drop=True)
    val_df = df.loc[df["split"] == "val"].reset_index(drop=True)

    val_ds = ISICDataset(val_df, split="val", raw_dir=raw_dir)
    with pytest.raises(ValueError, match="shuffle=True is forbidden"):
        build_dataloader(val_ds, batch_size=1, shuffle=True)

    sampler = WeightedRandomSampler(weights=[1.0], num_samples=1, replacement=True)
    with pytest.raises(ValueError, match="Custom sampler is forbidden"):
        build_dataloader(val_ds, batch_size=1, sampler=sampler)

    train_ds = ISICDataset(train_df, split="train", raw_dir=raw_dir, aug_level="none")
    seed_everything(42)
    loader_a = build_dataloader(train_ds, batch_size=1, shuffle=True, seed=42)
    ids_a = [batch["image_id"][0] for batch in loader_a]

    seed_everything(42)
    loader_b = build_dataloader(train_ds, batch_size=1, shuffle=True, seed=42)
    ids_b = [batch["image_id"][0] for batch in loader_b]
    assert ids_a == ids_b

    train_sampler = WeightedRandomSampler(weights=[0.2, 0.8], num_samples=2, replacement=True)
    sampled_loader = build_dataloader(train_ds, batch_size=2, sampler=train_sampler, seed=42)
    batch = next(iter(sampled_loader))
    assert tuple(batch["image"].shape) == (2, 3, 224, 224)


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

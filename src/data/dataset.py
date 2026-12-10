"""PyTorch Dataset, backbone normalization, and train-only dermoscopy augmentations."""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import timm
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler

from src.config import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_SEED,
    EXPECTED_SPLIT_COUNTS,
    IMAGE_SIZE,
    LABELS_CSV_PATH,
    RAW_DATA_DIR,
    SPLIT_NAMES,
)
from src.data.leakage_check import load_verified_labels

# Map short project backbone names to canonical timm model identifiers.
BACKBONE_ALIASES: Final[dict[str, str]] = {
    "mobilenetv3_large": "mobilenetv3_large_100",
}

# Hard dermoscopy augmentation bounds from AGENTS.md Section 2.3.
MIN_CROP_SCALE: Final[float] = 0.85
MAX_COLOR_JITTER_HUE: Final[float] = 0.02
MAX_COLOR_JITTER_BCS: Final[float] = 0.12
VALID_AUG_LEVELS: Final[tuple[str, ...]] = ("none", "light", "medium")
EVAL_SPLITS: Final[frozenset[str]] = frozenset({"val", "test"})


@dataclass(frozen=True)
class BackboneNormConfig:
    """Pretrained channel normalization and spatial size for a timm backbone."""

    backbone_name: str
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    image_size: tuple[int, int]


def canonicalize_backbone_name(backbone_name: str) -> str:
    """Resolve short backbone aliases to canonical timm identifiers."""
    cleaned = backbone_name.strip()
    if not cleaned:
        raise ValueError("backbone_name must be a non-empty string.")
    return BACKBONE_ALIASES.get(cleaned, cleaned)


def resolve_backbone_norm_config(backbone_name: str = "efficientnet_b0") -> BackboneNormConfig:
    """Resolve pretrained RGB mean, std, and input size from timm without downloading weights."""
    canonical = canonicalize_backbone_name(backbone_name)
    pretrained_cfg = timm.get_pretrained_cfg(canonical)

    if pretrained_cfg is not None:
        mean_raw = pretrained_cfg.mean
        std_raw = pretrained_cfg.std
        input_size = pretrained_cfg.input_size
    else:
        model = timm.create_model(canonical, pretrained=False)
        data_cfg = timm.data.resolve_data_config({}, model=model)
        mean_raw = data_cfg["mean"]
        std_raw = data_cfg["std"]
        input_size = data_cfg["input_size"]

    mean = (float(mean_raw[0]), float(mean_raw[1]), float(mean_raw[2]))
    std = (float(std_raw[0]), float(std_raw[1]), float(std_raw[2]))
    height, width = int(input_size[1]), int(input_size[2])
    return BackboneNormConfig(
        backbone_name=canonical,
        mean=mean,
        std=std,
        image_size=(height, width),
    )


def build_transforms(
    split: str,
    *,
    backbone_name: str = "efficientnet_b0",
    aug_level: str | None = None,
    image_size: tuple[int, int] = IMAGE_SIZE,
    crop_scale_min: float = MIN_CROP_SCALE,
    brightness: float = 0.10,
    contrast: float = 0.10,
    saturation: float = 0.10,
    hue: float = 0.02,
) -> A.Compose:
    """Build backbone-normalized transforms with random augmentation restricted to train."""
    if split not in SPLIT_NAMES:
        raise ValueError(f"Expected split in {SPLIT_NAMES}, got: {split!r}")

    level = ("medium" if split == "train" else "none") if aug_level is None else aug_level
    if level not in VALID_AUG_LEVELS:
        raise ValueError(f"Expected aug_level in {VALID_AUG_LEVELS}, got: {level!r}")

    # Prevent accidental stochastic transforms on validation or test evaluation splits.
    if split in EVAL_SPLITS and level != "none":
        raise ValueError(
            f"Random augmentation is forbidden on split={split!r}; got aug_level={level!r}."
        )

    height, width = int(image_size[0]), int(image_size[1])
    if height < 1 or width < 1:
        raise ValueError(f"image_size must contain positive integers, got: {image_size}")

    norm_cfg = resolve_backbone_norm_config(backbone_name)

    if level == "none":
        return A.Compose(
            [
                A.Resize(height=height, width=width, interpolation=cv2.INTER_AREA),
                A.Normalize(mean=norm_cfg.mean, std=norm_cfg.std),
                ToTensorV2(),
            ]
        )

    # Guard ABCD lesion border and pigment invariants before constructing train transforms.
    if not (MIN_CROP_SCALE <= crop_scale_min <= 1.0):
        raise ValueError(
            f"crop_scale_min must be in [{MIN_CROP_SCALE}, 1.0] to preserve lesion borders; "
            f"got {crop_scale_min}"
        )
    if not (0.0 <= hue <= MAX_COLOR_JITTER_HUE):
        raise ValueError(
            f"hue must be in [0.0, {MAX_COLOR_JITTER_HUE}] to preserve pigment cues; got {hue}"
        )
    for param_name, param_val in (
        ("brightness", brightness),
        ("contrast", contrast),
        ("saturation", saturation),
    ):
        if not (0.0 <= param_val <= MAX_COLOR_JITTER_BCS):
            raise ValueError(
                f"{param_name} must be in [0.0, {MAX_COLOR_JITTER_BCS}]; got {param_val}"
            )

    if level == "light":
        ops: list[A.BasicTransform] = [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomResizedCrop(
                size=(height, width),
                scale=(crop_scale_min, 1.0),
                ratio=(0.9, 1.1),
                p=0.5,
            ),
            A.ColorJitter(
                brightness=min(brightness, 0.08),
                contrast=min(contrast, 0.08),
                saturation=min(saturation, 0.08),
                hue=min(hue, 0.01),
                p=0.3,
            ),
        ]
    else:
        ops = [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(
                scale=(0.88, 1.12),
                translate_percent=(-0.06, 0.06),
                rotate=(-180.0, 180.0),
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=0,
                p=0.7,
            ),
            A.RandomResizedCrop(
                size=(height, width),
                scale=(crop_scale_min, 1.0),
                ratio=(0.9, 1.1),
                p=0.5,
            ),
            A.ColorJitter(
                brightness=brightness,
                contrast=contrast,
                saturation=saturation,
                hue=hue,
                p=0.4,
            ),
            # Keep fill_mask=None so occlusion patches never corrupt segmentation targets.
            A.CoarseDropout(
                num_holes_range=(1, 4),
                hole_height_range=(8, 20),
                hole_width_range=(8, 20),
                fill=0,
                fill_mask=None,
                p=0.3,
            ),
        ]

    ops.extend(
        [
            A.Resize(height=height, width=width, interpolation=cv2.INTER_AREA),
            A.Normalize(mean=norm_cfg.mean, std=norm_cfg.std),
            ToTensorV2(),
        ]
    )
    return A.Compose(ops)


def _resolve_safe_relative_path(raw_dir: Path, rel_path_value: Any, column_name: str) -> Path:
    """Resolve a dataset-relative file path and reject absolute or escaping paths."""
    if pd.isna(rel_path_value):
        raise ValueError(f"Column '{column_name}' contains a missing path.")
    rel_text = str(rel_path_value).strip()
    if not rel_text:
        raise ValueError(f"Column '{column_name}' contains an empty path.")

    candidate = Path(rel_text)
    if candidate.is_absolute():
        raise ValueError(f"Expected relative path in '{column_name}', got: {rel_text}")

    raw_root = raw_dir.resolve()
    resolved = (raw_root / candidate).resolve()
    try:
        resolved.relative_to(raw_root)
    except ValueError as exc:
        raise ValueError(
            f"Path in '{column_name}' escapes raw_dir ({raw_root}): {rel_text}"
        ) from exc
    return resolved


def load_split_dataframe(
    split: str,
    *,
    labels_path: Path = LABELS_CSV_PATH,
    expected_splits: Mapping[str, int] | None = EXPECTED_SPLIT_COUNTS,
) -> pd.DataFrame:
    """Load leakage-verified labels.csv and slice a single split preserving row order."""
    if split not in SPLIT_NAMES:
        raise ValueError(f"Expected split in {SPLIT_NAMES}, got: {split!r}")

    verified_df = load_verified_labels(
        labels_path=labels_path,
        expected_splits=expected_splits,
    )
    split_df = verified_df.loc[verified_df["split"] == split].reset_index(drop=True)
    return split_df


class ISICDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset for ISIC 2019 dermoscopy images with optional masks and metadata."""

    def __init__(
        self,
        df: pd.DataFrame,
        split: str,
        *,
        raw_dir: Path = RAW_DATA_DIR,
        transform: A.Compose | None = None,
        backbone_name: str = "efficientnet_b0",
        aug_level: str | None = None,
        image_size: tuple[int, int] = IMAGE_SIZE,
        return_mask: bool = False,
        metadata_features: np.ndarray | None = None,
        roi_crop_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    ) -> None:
        if split not in SPLIT_NAMES:
            raise ValueError(f"Expected split in {SPLIT_NAMES}, got: {split!r}")
        if return_mask and roi_crop_fn is not None:
            raise ValueError(
                "Cannot combine return_mask=True with roi_crop_fn because cropping alters image coordinates."
            )

        required_cols = {"image", "label", "split", "image_path"}
        if return_mask or roi_crop_fn is not None:
            required_cols.add("mask_path")
        missing_cols = sorted(required_cols - set(df.columns))
        if missing_cols:
            raise ValueError(f"DataFrame missing required columns: {missing_cols}")

        if df.empty:
            raise ValueError(f"Cannot construct ISICDataset from an empty DataFrame (split={split}).")

        actual_splits = set(df["split"].dropna().astype(str).unique())
        if df["split"].isna().any() or actual_splits != {split}:
            raise ValueError(
                f"ISICDataset(split={split!r}) received mismatched split values: "
                f"{sorted(actual_splits)}"
            )

        invalid_labels = set(df["label"].dropna().astype(str).unique()) - set(CLASS_NAMES)
        if df["label"].isna().any() or invalid_labels:
            raise ValueError(f"Unexpected or missing class labels: {sorted(invalid_labels)}")

        self.split = split
        self.raw_dir = Path(raw_dir)
        self.return_mask = return_mask
        self.roi_crop_fn = roi_crop_fn
        self.transform = (
            transform
            if transform is not None
            else build_transforms(
                split=split,
                backbone_name=backbone_name,
                aug_level=aug_level,
                image_size=image_size,
            )
        )

        # Preserve exact DataFrame ordering for H2 embedding alignment and deterministic eval.
        self.image_ids: tuple[str, ...] = tuple(df["image"].astype(str).tolist())
        self.labels: np.ndarray = df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
        self.image_paths: tuple[Path, ...] = tuple(
            _resolve_safe_relative_path(self.raw_dir, path_val, "image_path")
            for path_val in df["image_path"]
        )
        self.mask_paths: tuple[Path, ...] | None = (
            tuple(
                _resolve_safe_relative_path(self.raw_dir, path_val, "mask_path")
                for path_val in df["mask_path"]
            )
            if (return_mask or roi_crop_fn is not None)
            else None
        )

        if metadata_features is not None:
            meta_arr = np.asarray(metadata_features, dtype=np.float32)
            if meta_arr.ndim != 2 or meta_arr.shape[0] != len(df):
                raise ValueError(
                    f"metadata_features must have shape ({len(df)}, d_meta); got {meta_arr.shape}"
                )
            if not np.isfinite(meta_arr).all():
                raise ValueError("metadata_features contains NaN or Inf values.")
            self.metadata_features: np.ndarray | None = meta_arr
        else:
            self.metadata_features = None

    def __len__(self) -> int:
        return len(self.image_ids)

    def _load_rgb_image(self, path: Path) -> np.ndarray:
        with Image.open(path) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)

    def _load_binary_mask(self, path: Path) -> np.ndarray:
        with Image.open(path) as mask_img:
            mask_arr = np.asarray(mask_img.convert("L"), dtype=np.uint8)
        return (mask_arr > 0).astype(np.uint8)

    def __getitem__(self, index: int) -> dict[str, Any]:
        image_np = self._load_rgb_image(self.image_paths[index])
        mask_np: np.ndarray | None = None

        if self.mask_paths is not None:
            mask_np = self._load_binary_mask(self.mask_paths[index])

        if self.roi_crop_fn is not None:
            if mask_np is None:
                raise RuntimeError("roi_crop_fn requires mask_paths to be loaded.")
            image_np = self.roi_crop_fn(image_np, mask_np)

        if self.return_mask:
            if mask_np is None:
                raise RuntimeError("return_mask=True requires mask_paths to be loaded.")
            # Transform image and mask together so geometric flips/rotations stay aligned.
            transformed = self.transform(image=image_np, mask=mask_np)
            image_tensor: torch.Tensor = transformed["image"].to(dtype=torch.float32)
            raw_mask = transformed["mask"]
            if isinstance(raw_mask, torch.Tensor):
                mask_tensor = (raw_mask > 0).to(dtype=torch.float32).unsqueeze(0)
            else:
                mask_tensor = torch.from_numpy((np.asarray(raw_mask) > 0).astype(np.float32)).unsqueeze(0)
        else:
            transformed = self.transform(image=image_np)
            image_tensor = transformed["image"].to(dtype=torch.float32)
            mask_tensor = None

        sample: dict[str, Any] = {
            "image": image_tensor,
            "label": torch.tensor(int(self.labels[index]), dtype=torch.int64),
            "image_id": self.image_ids[index],
        }
        if mask_tensor is not None:
            sample["mask"] = mask_tensor
        if self.metadata_features is not None:
            sample["metadata"] = torch.from_numpy(self.metadata_features[index].copy())
        return sample


def seed_dataloader_worker(worker_id: int) -> None:
    """Seed NumPy and Python RNGs inside each DataLoader worker deterministically."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataloader(
    dataset: ISICDataset,
    *,
    batch_size: int = 32,
    shuffle: bool | None = None,
    sampler: Sampler[int] | None = None,
    num_workers: int = 0,
    pin_memory: bool | None = None,
    drop_last: bool = False,
    seed: int = DEFAULT_SEED,
) -> DataLoader[dict[str, Any]]:
    """Build a reproducible DataLoader while blocking shuffle or resampling on val/test."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}")

    if dataset.split in EVAL_SPLITS:
        if shuffle:
            raise ValueError(f"shuffle=True is forbidden on evaluation split={dataset.split!r}.")
        if sampler is not None:
            raise ValueError(f"Custom sampler is forbidden on evaluation split={dataset.split!r}.")
        use_shuffle = False
    else:
        if sampler is not None and shuffle:
            raise ValueError("Cannot enable shuffle=True when a custom sampler is provided.")
        use_shuffle = (sampler is None) if shuffle is None else shuffle

    generator = torch.Generator()
    generator.manual_seed(seed)

    use_pin_memory = torch.cuda.is_available() if pin_memory is None else pin_memory
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=use_shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        drop_last=drop_last,
        worker_init_fn=seed_dataloader_worker,
        generator=generator,
    )

"""PyTorch Dataset, backbone normalization, and train-only dermoscopy augmentations."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import timm
import torch
from albumentations.pytorch import ToTensorV2
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError
from timm.data.config import resolve_data_config
from torch.utils.data import DataLoader, Dataset, Sampler, get_worker_info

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
from src.utils import format_display_path, resolve_relative_path

# Map short project backbone names to canonical timm model identifiers.
BACKBONE_ALIASES: Final[dict[str, str]] = {
    "mobilenetv3_large": "mobilenetv3_large_100",
}

# Hard dermoscopy augmentation bounds preserving ABCD lesion borders and pigment cues.
MIN_CROP_SCALE: Final[float] = 0.85
MAX_COLOR_JITTER_HUE: Final[float] = 0.02
MAX_COLOR_JITTER_BCS: Final[float] = 0.12
VALID_AUG_LEVELS: Final[tuple[str, ...]] = ("none", "light", "medium")
EVAL_SPLITS: Final[frozenset[str]] = frozenset({"val", "test"})

RoiCropFn = Callable[[NDArray[np.uint8], NDArray[np.uint8]], NDArray[np.uint8]]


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
        resolve_cfg = cast(Callable[..., dict[str, Any]], resolve_data_config)
        data_cfg = resolve_cfg({}, model=model)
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


def _max_affine_zoom_for_area(crop_scale_min: float) -> float:
    """Compute upper affine zoom factor so retained visible area stays >= crop_scale_min."""
    area_bound = math.floor((1.0 / math.sqrt(crop_scale_min)) * 10_000) / 10_000
    return min(1.08, area_bound)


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
    seed: int | None = None,
) -> A.Compose:
    """Build backbone-normalized transforms with deterministic seeding and train-only augmentation."""
    if split not in SPLIT_NAMES:
        raise ValueError(f"Expected split in {SPLIT_NAMES}, got: {split!r}")

    level = ("medium" if split == "train" else "none") if aug_level is None else aug_level
    if level not in VALID_AUG_LEVELS:
        raise ValueError(f"Expected aug_level in {VALID_AUG_LEVELS}, got: {level!r}")

    # Prevent accidental stochastic transforms on validation or test evaluation splits.
    if split in EVAL_SPLITS and level != "none":
        raise ValueError(f"Random augmentation is forbidden on split={split!r}; got aug_level={level!r}.")

    height, width = int(image_size[0]), int(image_size[1])
    if height < 1 or width < 1:
        raise ValueError(f"image_size must contain positive integers, got: {image_size}")

    if seed is not None and seed < 0:
        raise ValueError(f"seed must be >= 0 when provided, got: {seed}")

    norm_cfg = resolve_backbone_norm_config(backbone_name)

    if level == "none":
        return A.Compose(
            [
                A.Resize(
                    height=height,
                    width=width,
                    interpolation=cv2.INTER_LINEAR,
                    mask_interpolation=cv2.INTER_NEAREST,
                ),
                A.Normalize(mean=norm_cfg.mean, std=norm_cfg.std),
                ToTensorV2(),
            ],
            seed=seed,
        )

    # Guard ABCD lesion border and pigment invariants before constructing train transforms.
    if not (MIN_CROP_SCALE <= crop_scale_min <= 1.0):
        raise ValueError(
            f"crop_scale_min must be in [{MIN_CROP_SCALE}, 1.0] to preserve lesion borders; got {crop_scale_min}"
        )
    if not (0.0 <= hue <= MAX_COLOR_JITTER_HUE):
        raise ValueError(f"hue must be in [0.0, {MAX_COLOR_JITTER_HUE}] to preserve pigment cues; got {hue}")
    for param_name, param_val in (
        ("brightness", brightness),
        ("contrast", contrast),
        ("saturation", saturation),
    ):
        if not (0.0 <= param_val <= MAX_COLOR_JITTER_BCS):
            raise ValueError(f"{param_name} must be in [0.0, {MAX_COLOR_JITTER_BCS}]; got {param_val}")

    # Derive an explicit seed from Python's RNG so seed_everything() makes Albumentations 2.x deterministic.
    compose_seed = random.randrange(0, 2**32) if seed is None else int(seed)

    if level == "light":
        ops: list[A.BasicTransform | A.BaseCompose] = [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomResizedCrop(
                size=(height, width),
                scale=(crop_scale_min, 1.0),
                ratio=(0.9, 1.1),
                interpolation=cv2.INTER_LINEAR,
                mask_interpolation=cv2.INTER_NEAREST,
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
        max_affine_scale = _max_affine_zoom_for_area(crop_scale_min)
        ops = [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            # Keep Affine and RandomResizedCrop mutually exclusive so scale cuts never compound below 0.85 area.
            A.OneOf(
                [
                    A.Affine(
                        scale=(0.90, max_affine_scale),
                        translate_percent=(-0.05, 0.05),
                        rotate=(-180.0, 180.0),
                        interpolation=cv2.INTER_LINEAR,
                        mask_interpolation=cv2.INTER_NEAREST,
                        border_mode=cv2.BORDER_CONSTANT,
                        fill=0,
                        fill_mask=0,
                        p=0.6,
                    ),
                    A.RandomResizedCrop(
                        size=(height, width),
                        scale=(crop_scale_min, 1.0),
                        ratio=(0.9, 1.1),
                        interpolation=cv2.INTER_LINEAR,
                        mask_interpolation=cv2.INTER_NEAREST,
                        p=0.4,
                    ),
                ],
                p=0.8,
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
            A.Resize(
                height=height,
                width=width,
                interpolation=cv2.INTER_LINEAR,
                mask_interpolation=cv2.INTER_NEAREST,
            ),
            A.Normalize(mean=norm_cfg.mean, std=norm_cfg.std),
            ToTensorV2(),
        ]
    )
    return A.Compose(ops, seed=compose_seed)


def _resolve_column_paths(series: pd.Series, raw_root: Path, column_name: str) -> tuple[Path, ...]:
    """Validate and resolve a DataFrame path column relative to an already-resolved raw_root."""
    if series.isna().any():
        raise ValueError(f"Column '{column_name}' contains a missing path.")
    resolved_paths: list[Path] = []
    for raw_val in series.astype(str).str.strip():
        try:
            resolved_paths.append(resolve_relative_path(raw_val, root=raw_root))
        except ValueError as exc:
            raise ValueError(f"Invalid path in '{column_name}': {exc}") from exc
    return tuple(resolved_paths)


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
    """PyTorch Dataset for ISIC 2019 dermoscopy images with optional masks and metadata.

    When ``roi_crop_fn`` is provided, it receives ``(image_np, mask_np)`` before
    ``transform``, where ``image_np`` is an ``(H, W, 3)`` RGB ``uint8`` array and
    ``mask_np`` is a binary ``(H, W)`` ``uint8`` array with values in ``{0, 1}``
    (not ``{0, 255}``). ``roi_crop_fn`` must return a non-empty ``(H', W', 3)``
    RGB ``uint8`` array.
    """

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
        metadata_features: NDArray[Any] | None = None,
        roi_crop_fn: RoiCropFn | None = None,
        seed: int | None = None,
    ) -> None:
        if split not in SPLIT_NAMES:
            raise ValueError(f"Expected split in {SPLIT_NAMES}, got: {split!r}")
        if return_mask and roi_crop_fn is not None:
            raise ValueError(
                "Cannot combine return_mask=True with roi_crop_fn because cropping alters image coordinates."
            )
        if seed is not None and seed < 0:
            raise ValueError(f"seed must be >= 0 when provided, got: {seed}")

        required_cols = {"image", "label", "split", "image_path"}
        if return_mask or roi_crop_fn is not None:
            required_cols.add("mask_path")
        missing_cols = sorted(required_cols - set(df.columns))
        if missing_cols:
            raise ValueError(f"DataFrame missing required columns: {missing_cols}")

        if df.empty:
            raise ValueError(f"Cannot construct ISICDataset from an empty DataFrame (split={split}).")

        if df["image"].isna().any():
            raise ValueError("Column 'image' contains missing values.")
        normalized_images = df["image"].astype(str).str.strip()
        if (normalized_images == "").any():
            raise ValueError("Column 'image' contains empty or whitespace-only image IDs.")
        if not normalized_images.is_unique:
            duplicate_ids = sorted(normalized_images[normalized_images.duplicated()].unique())[:5]
            raise ValueError(f"Column 'image' contains duplicate image IDs: {duplicate_ids}")

        actual_splits = set(df["split"].dropna().astype(str).unique())
        if df["split"].isna().any() or actual_splits != {split}:
            raise ValueError(f"ISICDataset(split={split!r}) received mismatched split values: {sorted(actual_splits)}")

        invalid_labels = set(df["label"].dropna().astype(str).unique()) - set(CLASS_NAMES)
        if df["label"].isna().any() or invalid_labels:
            raise ValueError(f"Unexpected or missing class labels: {sorted(invalid_labels)}")

        self.split = split
        self.raw_dir = Path(raw_dir).resolve()
        self.return_mask = return_mask
        self.roi_crop_fn = roi_crop_fn
        if transform is not None:
            self.transform = transform
            if seed is not None:
                set_seed_fn = getattr(self.transform, "set_random_seed", None)
                if callable(set_seed_fn):
                    set_seed_fn(int(seed))
        else:
            self.transform = build_transforms(
                split=split,
                backbone_name=backbone_name,
                aug_level=aug_level,
                image_size=image_size,
                seed=seed,
            )

        # Preserve exact DataFrame ordering for frozen embedding alignment and deterministic eval.
        self.image_ids: tuple[str, ...] = tuple(normalized_images.tolist())
        self.labels: NDArray[np.int64] = df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
        self.image_paths: tuple[Path, ...] = _resolve_column_paths(df["image_path"], self.raw_dir, "image_path")
        self.mask_paths: tuple[Path, ...] | None = (
            _resolve_column_paths(df["mask_path"], self.raw_dir, "mask_path")
            if (return_mask or roi_crop_fn is not None)
            else None
        )

        if metadata_features is not None:
            meta_arr = np.asarray(metadata_features, dtype=np.float32)
            if meta_arr.ndim != 2 or meta_arr.shape[0] != len(df) or meta_arr.shape[1] < 1:
                raise ValueError(
                    f"metadata_features must have shape ({len(df)}, d_meta) with d_meta >= 1; got {meta_arr.shape}"
                )
            if not np.isfinite(meta_arr).all():
                raise ValueError("metadata_features contains NaN or Inf values.")
            self.metadata_features: NDArray[np.float32] | None = meta_arr
        else:
            self.metadata_features = None

    def __len__(self) -> int:
        return len(self.image_ids)

    def _load_rgb_image(self, path: Path, image_id: str) -> NDArray[np.uint8]:
        display_path = format_display_path(path, root=self.raw_dir)
        if not path.is_file():
            raise FileNotFoundError(f"Missing image file for image_id={image_id!r} at '{display_path}'.")
        try:
            with Image.open(path) as img:
                return np.asarray(img.convert("RGB"), dtype=np.uint8)
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            raise ValueError(f"Failed to read image for image_id={image_id!r} at '{display_path}': {exc}") from exc

    def _load_binary_mask(self, path: Path, image_id: str) -> NDArray[np.uint8]:
        display_path = format_display_path(path, root=self.raw_dir)
        if not path.is_file():
            raise FileNotFoundError(f"Missing mask file for image_id={image_id!r} at '{display_path}'.")
        try:
            with Image.open(path) as mask_img:
                mask_arr = np.asarray(mask_img.convert("L"), dtype=np.uint8)
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            raise ValueError(f"Failed to read mask for image_id={image_id!r} at '{display_path}': {exc}") from exc
        return (mask_arr > 0).astype(np.uint8)

    def __getitem__(self, index: int) -> dict[str, Any]:
        image_id = self.image_ids[index]
        image_np = self._load_rgb_image(self.image_paths[index], image_id)
        mask_np: NDArray[np.uint8] | None = None

        if self.mask_paths is not None:
            mask_np = self._load_binary_mask(self.mask_paths[index], image_id)

        if self.roi_crop_fn is not None:
            if mask_np is None:
                raise RuntimeError("roi_crop_fn requires mask_paths to be loaded.")
            cropped = self.roi_crop_fn(image_np, mask_np)
            if (
                not isinstance(cropped, np.ndarray)
                or cropped.ndim != 3
                or cropped.shape[2] != 3
                or cropped.shape[0] < 1
                or cropped.shape[1] < 1
                or cropped.dtype != np.uint8
            ):
                got_desc = (
                    f"shape={cropped.shape}, dtype={cropped.dtype}"
                    if isinstance(cropped, np.ndarray)
                    else f"type={type(cropped).__name__}"
                )
                raise ValueError(
                    f"roi_crop_fn for image_id={image_id!r} must return a non-empty 3D RGB uint8 array "
                    f"(H, W, 3) with H >= 1 and W >= 1; got {got_desc}."
                )
            image_np = cropped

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
            "image_id": image_id,
        }
        if mask_tensor is not None:
            sample["mask"] = mask_tensor
        if self.metadata_features is not None:
            sample["metadata"] = torch.from_numpy(self.metadata_features[index].copy())
        return sample


def seed_dataloader_worker(worker_id: int) -> None:
    """Seed NumPy, Python, and Albumentations transform RNGs deterministically per worker."""
    _ = worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)

    worker_info = get_worker_info()
    if worker_info is None:
        return
    dataset: Any = worker_info.dataset
    while hasattr(dataset, "dataset"):
        dataset = dataset.dataset
    transform = getattr(dataset, "transform", None)
    set_seed_fn = getattr(transform, "set_random_seed", None)
    if callable(set_seed_fn):
        set_seed_fn(worker_seed)


def build_dataloader(
    dataset: ISICDataset,
    *,
    batch_size: int = 32,
    shuffle: bool | None = None,
    sampler: Sampler[int] | None = None,
    num_workers: int = 0,
    pin_memory: bool | None = None,
    drop_last: bool = False,
    persistent_workers: bool = False,
    prefetch_factor: int | None = None,
    seed: int = DEFAULT_SEED,
) -> DataLoader[dict[str, Any]]:
    """Build a reproducible DataLoader while blocking shuffle, resampling, or drop_last on val/test."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}")
    if prefetch_factor is not None and prefetch_factor < 1:
        raise ValueError(f"prefetch_factor must be >= 1 when provided, got {prefetch_factor}")

    if dataset.split in EVAL_SPLITS:
        if shuffle:
            raise ValueError(f"shuffle=True is forbidden on evaluation split={dataset.split!r}.")
        if sampler is not None:
            raise ValueError(f"Custom sampler is forbidden on evaluation split={dataset.split!r}.")
        if drop_last:
            raise ValueError(f"drop_last=True is forbidden on evaluation split={dataset.split!r}.")
        use_shuffle = False
    else:
        if sampler is not None and shuffle:
            raise ValueError("Cannot enable shuffle=True when a custom sampler is provided.")
        use_shuffle = (sampler is None) if shuffle is None else shuffle

    generator = torch.Generator()
    generator.manual_seed(seed)

    use_pin_memory = torch.cuda.is_available() if pin_memory is None else pin_memory
    use_persistent_workers = bool(persistent_workers) and num_workers > 0
    effective_prefetch = prefetch_factor if num_workers > 0 else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=use_shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        drop_last=drop_last,
        persistent_workers=use_persistent_workers,
        prefetch_factor=effective_prefetch,
        worker_init_fn=seed_dataloader_worker,
        generator=generator,
    )

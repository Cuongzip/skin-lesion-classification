"""Mini U-Net lesion segmentation (W5.1) for automatic ROI cropping without ground-truth masks."""

from __future__ import annotations

import argparse
import os
import random
import tempfile
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Final, cast

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from src.config import (
    CLASS_NAMES,
    DEFAULT_SEED,
    EXPECTED_SPLIT_COUNTS,
    IMAGE_SIZE,
    LABELS_CSV_PATH,
    MODELS_DIR,
    RAW_DATA_DIR,
    TABLES_DIR,
)
from src.data.dataset import ISICDataset, seed_dataloader_worker
from src.data.leakage_check import load_verified_labels
from src.features.metadata import MetadataPreprocessor
from src.features.roi_crop import RoiCropConfig, RoiCropResult, crop_lesion_roi_with_info
from src.training.trainer import compute_val_metrics_from_logits, load_model_from_checkpoint
from src.utils import ensure_dir, format_display_path, resolve_relative_path, seed_everything

DEFAULT_UNET_ENCODER: Final[str] = "mobilenet_v2"
DEFAULT_UNET_CHECKPOINT_PATH: Final[Path] = MODELS_DIR / "mini_unet.pt"
DEFAULT_UNET_HISTORY_PATH: Final[Path] = TABLES_DIR / "w5_1_unet_history.csv"
DEFAULT_UNET_METRICS_PATH: Final[Path] = TABLES_DIR / "w5_1_unet_metrics.csv"
DEFAULT_ROI_THREE_MODES_TEST_PATH: Final[Path] = TABLES_DIR / "w5_1_roi_3modes_test.csv"
DEFAULT_SEG_THRESHOLD: Final[float] = 0.5
IMAGENET_MEAN: Final[tuple[float, float, float]] = (0.485, 0.456, 0.406)
IMAGENET_STD: Final[tuple[float, float, float]] = (0.229, 0.224, 0.225)
VALID_SEG_SPLITS: Final[frozenset[str]] = frozenset({"train", "val", "test"})


@dataclass(frozen=True)
class MiniUNetConfig:
    """Hyperparameters and output paths for Mini U-Net binary lesion segmentation."""

    encoder_name: str = DEFAULT_UNET_ENCODER
    encoder_weights: str | None = "imagenet"
    epochs: int = 12
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    bce_weight: float = 0.5
    dice_weight: float = 0.5
    threshold: float = DEFAULT_SEG_THRESHOLD
    patience: int = 4
    max_grad_norm: float = 1.0
    use_amp: bool = True
    num_workers: int = 0
    seed: int = DEFAULT_SEED
    checkpoint_path: Path | None = DEFAULT_UNET_CHECKPOINT_PATH
    history_csv_path: Path | None = DEFAULT_UNET_HISTORY_PATH

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}.")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}.")
        if self.lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {self.lr}.")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}.")
        if self.bce_weight < 0.0 or self.dice_weight < 0.0 or (self.bce_weight + self.dice_weight) <= 0.0:
            raise ValueError(
                f"bce_weight and dice_weight must be >= 0 with positive sum; got ({self.bce_weight}, {self.dice_weight})."
            )
        if not (0.0 < self.threshold < 1.0):
            raise ValueError(f"threshold must lie in (0, 1), got {self.threshold}.")
        if self.patience < 1:
            raise ValueError(f"patience must be >= 1, got {self.patience}.")
        if self.num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {self.num_workers}.")


@dataclass(frozen=True)
class SegmentationEpochRecord:
    """Single-epoch training and validation metrics for Mini U-Net."""

    epoch: int
    train_loss: float
    val_loss: float
    val_dice: float
    val_iou: float
    val_precision: float
    val_recall: float
    lr: float
    epoch_time_sec: float


@dataclass(frozen=True)
class SegmentationSplitSummary:
    """Aggregated binary segmentation and ROI-fallback audit metrics for one split."""

    split: str
    n_samples: int
    mean_dice: float
    median_dice: float
    mean_iou: float
    median_iou: float
    pixel_precision: float
    pixel_recall: float
    pred_fallback_rate: float
    gt_fallback_rate: float
    infer_ms_per_image: float


@dataclass(frozen=True)
class MiniUNetTrainingResult:
    """Final output returned by `train_mini_unet` (strictly train/val only)."""

    best_epoch: int
    best_val_dice: float
    best_val_iou: float
    train_time_min: float
    checkpoint_path: Path | None
    history_csv_path: Path | None
    history: list[SegmentationEpochRecord]


@dataclass(frozen=True)
class RoiThreeModesResult:
    """Validation comparison across full-image, GT-mask ROI, and Mini U-Net ROI modes."""

    summary_df: pd.DataFrame
    mean_bbox_iou: float
    median_bbox_iou: float
    gt_fallback_count: int
    pred_fallback_count: int
    n_val_samples: int


@dataclass(frozen=True)
class RoiThreeModesTestResult:
    """Locked test comparison across full-image, GT-mask ROI, and Mini U-Net ROI modes."""

    summary_df: pd.DataFrame
    mean_bbox_iou: float
    median_bbox_iou: float
    gt_fallback_count: int
    pred_fallback_count: int
    n_test_samples: int
    full_logits_max_diff: float
    output_csv: Path | None


class SoftDiceLoss(nn.Module):
    """Per-sample differentiable Soft Dice loss operating on raw segmentation logits."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        if smooth <= 0.0:
            raise ValueError(f"smooth must be > 0, got {smooth}.")
        self.smooth = float(smooth)

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        # Compute Soft Dice in float32 to prevent float16 sum overflow (> 65,504) on large 224x224 masks.
        probs = torch.sigmoid(logits.float())
        targets_f = targets.float()
        # Flatten spatial axes per sample so every lesion contributes equally regardless of area.
        probs_flat = probs.reshape(probs.shape[0], -1)
        targets_flat = targets_f.reshape(targets_f.shape[0], -1)
        intersection = (probs_flat * targets_flat).sum(dim=1)
        denom = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        return (1.0 - dice).mean()


class BCEDiceLoss(nn.Module):
    """Combined Binary Cross-Entropy with Logits and Soft Dice loss for lesion masks."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, smooth: float = 1.0) -> None:
        super().__init__()
        if bce_weight < 0.0 or dice_weight < 0.0 or (bce_weight + dice_weight) <= 0.0:
            raise ValueError(
                f"bce_weight and dice_weight must be >= 0 with positive sum; got ({bce_weight}, {dice_weight})."
            )
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = SoftDiceLoss(smooth=smooth)

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        logits_f = logits.float()
        targets_f = targets.float()
        loss_bce: Tensor = self.bce(logits_f, targets_f)
        loss_dice: Tensor = self.dice(logits_f, targets_f)
        return self.bce_weight * loss_bce + self.dice_weight * loss_dice


def build_mini_unet(
    encoder_name: str = DEFAULT_UNET_ENCODER,
    *,
    encoder_weights: str | None = "imagenet",
    in_channels: int = 3,
    classes: int = 1,
) -> nn.Module:
    """Instantiate a lightweight SMP U-Net with MobileNetV2 encoder (~6.6M parameters)."""
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
    )
    return cast(nn.Module, model)


def _normalize_binary_mask(mask_array: NDArray[Any]) -> NDArray[np.uint8]:
    """Normalize a 2D mask array ({0, 1} or {0..255}) into strict binary {0, 1} uint8."""
    if mask_array.ndim != 2:
        raise ValueError(f"Expected 2D lesion mask, got shape {mask_array.shape}.")
    if mask_array.size == 0:
        raise ValueError("Lesion mask array cannot be empty.")
    if float(mask_array.max()) <= 1.0:
        return (mask_array > 0.5).astype(np.uint8)
    return (mask_array >= 128).astype(np.uint8)


def build_segmentation_transform(
    split: str,
    *,
    image_size: tuple[int, int] = IMAGE_SIZE,
    seed: int | None = None,
) -> A.Compose:
    """Build synchronized image+mask transforms (augmentations strictly enabled on train only)."""
    if split not in VALID_SEG_SPLITS:
        raise ValueError(f"split must be one of {sorted(VALID_SEG_SPLITS)}, got {split!r}.")
    height, width = int(image_size[0]), int(image_size[1])

    ops: list[Any] = [A.Resize(height=height, width=width, interpolation=cv2.INTER_LINEAR)]
    if split == "train":
        # Geometric transforms apply identically to image & mask; color jitter applies only to RGB image.
        ops.extend(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Affine(
                    scale=(0.90, 1.10),
                    translate_percent=(-0.05, 0.05),
                    rotate=(-20.0, 20.0),
                    border_mode=cv2.BORDER_REFLECT_101,
                    p=0.5,
                ),
                A.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.12, hue=0.02, p=0.4),
            ]
        )
    ops.append(A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0))
    compose_seed = random.randrange(0, 2**32) if seed is None else int(seed)
    return A.Compose(ops, seed=compose_seed)


@lru_cache(maxsize=8)
def _get_val_segmentation_transform(image_size: tuple[int, int]) -> A.Compose:
    """Cache deterministic validation/inference transforms to avoid rebuilding A.Compose per image."""
    return build_segmentation_transform("val", image_size=image_size, seed=DEFAULT_SEED)


class LesionSegmentationDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset pairing dermoscopy RGB images with binary lesion masks for Mini U-Net."""

    def __init__(
        self,
        df: pd.DataFrame,
        *,
        split: str,
        raw_dir: Path = RAW_DATA_DIR,
        image_size: tuple[int, int] = IMAGE_SIZE,
        return_raw_rgb: bool = False,
        seed: int | None = None,
    ) -> None:
        if split not in VALID_SEG_SPLITS:
            raise ValueError(f"split must be one of {sorted(VALID_SEG_SPLITS)}, got {split!r}.")
        required_cols = {"image", "image_path", "mask_path", "split"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"Segmentation dataframe is missing required columns: {sorted(missing_cols)}")

        self.df = df.reset_index(drop=True)
        if len(self.df) == 0:
            raise ValueError(f"Segmentation dataframe for split {split!r} cannot be empty.")
        split_values = set(self.df["split"].astype(str).unique())
        if split_values != {split}:
            raise ValueError(
                f"LesionSegmentationDataset(split={split!r}) received rows from unexpected splits: {sorted(split_values)}."
            )

        self.split = split
        self.raw_dir = Path(raw_dir)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.return_raw_rgb = return_raw_rgb
        self.transform = build_segmentation_transform(split, image_size=self.image_size, seed=seed)

    def __len__(self) -> int:
        return len(self.df)

    def _load_rgb(self, rel_path: str) -> NDArray[np.uint8]:
        path = resolve_relative_path(rel_path, root=self.raw_dir)
        if not path.is_file():
            raise FileNotFoundError(f"Missing lesion image at {format_display_path(path)}")
        try:
            with Image.open(path) as img:
                return np.ascontiguousarray(np.asarray(img.convert("RGB"), dtype=np.uint8))
        except (UnidentifiedImageError, OSError) as exc:
            raise RuntimeError(f"Corrupt lesion image at {format_display_path(path)}") from exc

    def _load_mask(self, rel_path: str) -> NDArray[np.uint8]:
        path = resolve_relative_path(rel_path, root=self.raw_dir)
        if not path.is_file():
            raise FileNotFoundError(f"Missing lesion mask at {format_display_path(path)}")
        try:
            with Image.open(path) as img:
                raw_mask = np.asarray(img.convert("L"))
                return _normalize_binary_mask(raw_mask)
        except (UnidentifiedImageError, OSError) as exc:
            raise RuntimeError(f"Corrupt lesion mask at {format_display_path(path)}") from exc

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.df.iloc[index]
        rgb = self._load_rgb(str(row["image_path"]))
        mask = self._load_mask(str(row["mask_path"]))
        if mask.shape != rgb.shape[:2]:
            resized_mask = np.asarray(cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST))
            mask = (resized_mask > 0).astype(np.uint8)

        transformed = self.transform(image=rgb, mask=mask)
        img_chw = np.ascontiguousarray(np.transpose(transformed["image"], (2, 0, 1)), dtype=np.float32)
        mask_chw = np.ascontiguousarray(transformed["mask"][None, :, :], dtype=np.float32)

        sample: dict[str, Any] = {
            "image": torch.from_numpy(img_chw),
            "mask": torch.from_numpy(mask_chw),
            "image_id": str(row["image"]),
            "label": str(row["label"]) if "label" in self.df.columns else "",
        }
        if self.return_raw_rgb:
            sample["raw_rgb"] = rgb
            sample["raw_mask"] = mask
        return sample


def compute_sample_dice_iou(
    pred_masks: NDArray[np.uint8],
    gt_masks: NDArray[np.uint8],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute per-sample binary Dice, IoU, pixel precision, and pixel recall for batches of masks."""
    pred = (np.asarray(pred_masks) > 0).astype(np.bool_)
    gt = (np.asarray(gt_masks) > 0).astype(np.bool_)
    if pred.shape != gt.shape or pred.ndim != 3:
        raise ValueError(f"Expected matching (N, H, W) mask arrays, got {pred.shape} and {gt.shape}.")

    n = pred.shape[0]
    pred_flat = pred.reshape(n, -1)
    gt_flat = gt.reshape(n, -1)

    inter = np.logical_and(pred_flat, gt_flat).sum(axis=1).astype(np.float64)
    pred_sum = pred_flat.sum(axis=1).astype(np.float64)
    gt_sum = gt_flat.sum(axis=1).astype(np.float64)
    union = pred_sum + gt_sum - inter

    both_empty = (pred_sum == 0.0) & (gt_sum == 0.0)
    dice = np.where(both_empty, 1.0, (2.0 * inter) / np.maximum(pred_sum + gt_sum, 1.0))
    iou = np.where(both_empty, 1.0, inter / np.maximum(union, 1.0))
    precision = np.where(pred_sum == 0.0, np.where(gt_sum == 0.0, 1.0, 0.0), inter / np.maximum(pred_sum, 1.0))
    recall = np.where(gt_sum == 0.0, np.where(pred_sum == 0.0, 1.0, 0.0), inter / np.maximum(gt_sum, 1.0))
    return dice, iou, precision, recall


def _save_checkpoint_atomically(payload: dict[str, Any], path: Path) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def _save_csv_atomically(df: pd.DataFrame, path: Path) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            df.to_csv(handle, index=False)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def _evaluate_loader_segmentation(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    criterion: nn.Module,
    *,
    device: torch.device,
    use_amp: bool,
    threshold: float,
) -> tuple[float, float, float, float, float]:
    """Evaluate segmentation loss, mean Dice, mean IoU, precision, and recall over a loader."""
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"
    total_loss = 0.0
    total_samples = 0
    dice_chunks: list[NDArray[np.float64]] = []
    iou_chunks: list[NDArray[np.float64]] = []
    prec_chunks: list[NDArray[np.float64]] = []
    rec_chunks: list[NDArray[np.float64]] = []

    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                logits: Tensor = model(images)
                loss: Tensor = criterion(logits, masks)
            bs = int(images.shape[0])
            total_loss += float(loss.detach().cpu().item()) * bs
            total_samples += bs

            probs = torch.sigmoid(logits.float()).squeeze(1).cpu().numpy()
            pred_bin = (probs >= threshold).astype(np.uint8)
            gt_bin = (masks.squeeze(1).cpu().numpy() > 0.5).astype(np.uint8)
            d, j, p, r = compute_sample_dice_iou(pred_bin, gt_bin)
            dice_chunks.append(d)
            iou_chunks.append(j)
            prec_chunks.append(p)
            rec_chunks.append(r)

    mean_loss = total_loss / max(total_samples, 1)
    return (
        mean_loss,
        float(np.concatenate(dice_chunks).mean()),
        float(np.concatenate(iou_chunks).mean()),
        float(np.concatenate(prec_chunks).mean()),
        float(np.concatenate(rec_chunks).mean()),
    )


def _build_seg_dataloader(
    dataset: LesionSegmentationDataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> DataLoader[dict[str, Any]]:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_dataloader_worker if num_workers > 0 else None,
        generator=generator if shuffle else None,
    )


def train_mini_unet(
    labels_df: pd.DataFrame,
    config: MiniUNetConfig,
    *,
    raw_dir: Path = RAW_DATA_DIR,
    device: torch.device | str | None = None,
) -> MiniUNetTrainingResult:
    """Train Mini U-Net strictly on split == 'train' and select best checkpoint strictly on split == 'val'."""
    seed_everything(config.seed)
    train_df = labels_df.loc[labels_df["split"] == "train"].reset_index(drop=True)
    val_df = labels_df.loc[labels_df["split"] == "val"].reset_index(drop=True)
    if len(train_df) == 0 or len(val_df) == 0:
        raise ValueError("labels_df must contain non-empty 'train' and 'val' splits.")

    # Hard anti-leakage guard: verify non-null lesion_id values do not overlap between train and val.
    if "lesion_id" in labels_df.columns:
        train_lesions = set(train_df["lesion_id"].dropna().astype(str))
        val_lesions = set(val_df["lesion_id"].dropna().astype(str))
        if not train_lesions.isdisjoint(val_lesions):
            raise ValueError("Detected overlapping lesion_id values between train and val splits.")

    run_device = (
        torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    train_ds = LesionSegmentationDataset(train_df, split="train", raw_dir=raw_dir, seed=config.seed)
    val_ds = LesionSegmentationDataset(val_df, split="val", raw_dir=raw_dir, seed=config.seed)

    train_loader = _build_seg_dataloader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        seed=config.seed,
    )
    val_loader = _build_seg_dataloader(
        val_ds,
        batch_size=max(config.batch_size, 32),
        shuffle=False,
        num_workers=config.num_workers,
        seed=config.seed,
    )

    model = build_mini_unet(
        encoder_name=config.encoder_name,
        encoder_weights=config.encoder_weights,
        in_channels=3,
        classes=1,
    ).to(run_device)

    criterion = BCEDiceLoss(bce_weight=config.bce_weight, dice_weight=config.dice_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.epochs,
        eta_min=config.lr * 0.01,
    )
    amp_enabled = config.use_amp and run_device.type == "cuda"
    scaler = torch.amp.GradScaler(device=run_device.type, enabled=amp_enabled)

    cfg_dict = asdict(config)
    cfg_dict["checkpoint_path"] = (
        format_display_path(config.checkpoint_path) if config.checkpoint_path is not None else None
    )
    cfg_dict["history_csv_path"] = (
        format_display_path(config.history_csv_path) if config.history_csv_path is not None else None
    )

    best_val_dice = -1.0
    best_val_iou = -1.0
    best_epoch = 0
    epochs_without_improve = 0
    saved_ckpt: Path | None = None
    history: list[SegmentationEpochRecord] = []
    t_total = time.perf_counter()

    for epoch in range(1, config.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        running_loss = 0.0
        seen = 0
        current_lr = float(optimizer.param_groups[0]["lr"])

        for batch in train_loader:
            images = batch["image"].to(run_device, non_blocking=True)
            masks = batch["mask"].to(run_device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=run_device.type, dtype=torch.float16, enabled=amp_enabled):
                logits: Tensor = model(images)
                loss: Tensor = criterion(logits, masks)

            if amp_enabled:
                cast(Any, scaler.scale(loss)).backward()
                scaler.unscale_(optimizer)
                if config.max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                cast(Any, loss).backward()
                if config.max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()

            bs = int(images.shape[0])
            running_loss += float(loss.detach().cpu().item()) * bs
            seen += bs

        scheduler.step()
        train_loss = running_loss / max(seen, 1)
        val_loss, val_dice, val_iou, val_prec, val_rec = _evaluate_loader_segmentation(
            model,
            val_loader,
            criterion,
            device=run_device,
            use_amp=config.use_amp,
            threshold=config.threshold,
        )
        ep_sec = time.perf_counter() - t_ep

        history.append(
            SegmentationEpochRecord(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                val_dice=val_dice,
                val_iou=val_iou,
                val_precision=val_prec,
                val_recall=val_rec,
                lr=current_lr,
                epoch_time_sec=ep_sec,
            )
        )

        improved = val_dice > best_val_dice + 1e-5
        if improved:
            best_val_dice = val_dice
            best_val_iou = val_iou
            best_epoch = epoch
            epochs_without_improve = 0
            if config.checkpoint_path is not None:
                payload: dict[str, Any] = {
                    "encoder_name": config.encoder_name,
                    "threshold": float(config.threshold),
                    "image_size": list(IMAGE_SIZE),
                    "best_epoch": best_epoch,
                    "best_val_dice": best_val_dice,
                    "best_val_iou": best_val_iou,
                    "split_trained": "train",
                    "split_selected": "val",
                    "config": cfg_dict,
                    "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                }
                saved_ckpt = _save_checkpoint_atomically(payload, config.checkpoint_path)
        else:
            epochs_without_improve += 1

        print(
            f"[MiniUNet] Epoch {epoch:02d}/{config.epochs:02d} ({ep_sec:.1f}s) | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_dice={val_dice:.4f} | val_iou={val_iou:.4f} | best={best_val_dice:.4f} (ep {best_epoch})",
            flush=True,
        )

        if epochs_without_improve >= config.patience:
            print(f"[MiniUNet] Early stopping triggered after {config.patience} stagnant epochs.", flush=True)
            break

    saved_history: Path | None = None
    if config.history_csv_path is not None:
        hist_df = pd.DataFrame([asdict(rec) for rec in history])
        saved_history = _save_csv_atomically(hist_df, config.history_csv_path)

    return MiniUNetTrainingResult(
        best_epoch=best_epoch,
        best_val_dice=best_val_dice,
        best_val_iou=best_val_iou,
        train_time_min=(time.perf_counter() - t_total) / 60.0,
        checkpoint_path=saved_ckpt,
        history_csv_path=saved_history,
        history=history,
    )


def load_mini_unet(
    checkpoint_path: Path = DEFAULT_UNET_CHECKPOINT_PATH,
    *,
    device: torch.device | str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Safely load a saved Mini U-Net checkpoint without downloading encoder weights."""
    source = Path(checkpoint_path)
    if not source.is_file():
        raise FileNotFoundError(f"Missing Mini U-Net checkpoint at {format_display_path(source)}")

    run_device = (
        torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    payload = cast(dict[str, Any], torch.load(source, map_location="cpu", weights_only=True))
    if "model_state_dict" not in payload:
        raise ValueError(f"Checkpoint {source.name} is missing 'model_state_dict'.")

    encoder_name = str(payload.get("encoder_name", DEFAULT_UNET_ENCODER))
    model = build_mini_unet(encoder_name=encoder_name, encoder_weights=None, in_channels=3, classes=1)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model = model.to(run_device)
    model.eval()
    return model, payload


def predict_lesion_mask(
    model: nn.Module,
    image_rgb: NDArray[np.uint8],
    *,
    device: torch.device | str | None = None,
    threshold: float = DEFAULT_SEG_THRESHOLD,
    image_size: tuple[int, int] = IMAGE_SIZE,
    use_amp: bool = True,
) -> tuple[NDArray[np.uint8], NDArray[np.float32]]:
    """Predict a binary lesion mask (0/1 uint8) and probability map matching the input RGB shape."""
    if (
        not isinstance(image_rgb, np.ndarray)
        or image_rgb.ndim != 3
        or image_rgb.shape[2] != 3
        or image_rgb.dtype != np.uint8
    ):
        raise ValueError(
            "image_rgb must be an (H, W, 3) uint8 RGB array; "
            f"got shape={getattr(image_rgb, 'shape', None)}, dtype={getattr(image_rgb, 'dtype', None)}."
        )
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"threshold must lie in (0, 1), got {threshold}.")

    orig_h, orig_w = int(image_rgb.shape[0]), int(image_rgb.shape[1])
    target_size = (int(image_size[0]), int(image_size[1]))
    model_device = torch.device(device) if device is not None else next(model.parameters()).device
    if device is not None:
        model = model.to(model_device)

    transform = _get_val_segmentation_transform(target_size)
    norm_img = transform(image=image_rgb)["image"]
    tensor = torch.from_numpy(np.ascontiguousarray(np.transpose(norm_img, (2, 0, 1)), dtype=np.float32)).unsqueeze(0)
    tensor = tensor.to(model_device)

    was_training = model.training
    amp_enabled = use_amp and model_device.type == "cuda"
    model.eval()
    try:
        with (
            torch.inference_mode(),
            torch.amp.autocast(device_type=model_device.type, dtype=torch.float16, enabled=amp_enabled),
        ):
            logits: Tensor = model(tensor)
            probs_small = torch.sigmoid(logits.float()).squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
    finally:
        if was_training:
            model.train()

    if probs_small.shape != (orig_h, orig_w):
        prob_map = np.asarray(
            cv2.resize(probs_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR),
            dtype=np.float32,
        )
    else:
        prob_map = probs_small

    binary_mask = (prob_map >= threshold).astype(np.uint8)
    return binary_mask, prob_map


def crop_roi_with_mini_unet(
    image_rgb: NDArray[np.uint8],
    model: nn.Module,
    *,
    device: torch.device | str | None = None,
    threshold: float = DEFAULT_SEG_THRESHOLD,
    roi_config: RoiCropConfig | None = None,
    use_amp: bool = True,
) -> tuple[RoiCropResult, NDArray[np.uint8], NDArray[np.float32]]:
    """Run Mini U-Net mask prediction followed by morphological ROI cropping and safe fallback."""
    binary_mask, prob_map = predict_lesion_mask(
        model,
        image_rgb,
        device=device,
        threshold=threshold,
        use_amp=use_amp,
    )
    roi_result = crop_lesion_roi_with_info(image_rgb, binary_mask, config=roi_config)
    return roi_result, binary_mask, prob_map


def evaluate_segmentation_split(
    model: nn.Module,
    labels_df: pd.DataFrame,
    *,
    split: str = "val",
    allow_test_eval: bool = False,
    raw_dir: Path = RAW_DATA_DIR,
    batch_size: int = 32,
    num_workers: int = 0,
    threshold: float = DEFAULT_SEG_THRESHOLD,
    roi_config: RoiCropConfig | None = None,
    device: torch.device | str | None = None,
    use_amp: bool = True,
    seed: int = DEFAULT_SEED,
) -> tuple[SegmentationSplitSummary, pd.DataFrame]:
    """Evaluate a frozen Mini U-Net on val (or frozen one-shot test masks) with per-class breakdown."""
    if split not in VALID_SEG_SPLITS:
        raise ValueError(f"split must be one of {sorted(VALID_SEG_SPLITS)}, got {split!r}.")
    if split == "test" and not allow_test_eval:
        raise ValueError(
            "Evaluating on split == 'test' requires explicit allow_test_eval=True after freezing Mini U-Net on val."
        )

    split_df = labels_df.loc[labels_df["split"] == split].reset_index(drop=True)
    if len(split_df) == 0:
        raise ValueError(f"No rows found for split {split!r}.")

    run_device = torch.device(device) if device is not None else next(model.parameters()).device
    if device is not None:
        model = model.to(run_device)
    cfg = roi_config or RoiCropConfig()
    ds = LesionSegmentationDataset(split_df, split=split, raw_dir=raw_dir, seed=seed)
    loader = _build_seg_dataloader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, seed=seed)

    was_training = model.training
    model.eval()
    amp_enabled = use_amp and run_device.type == "cuda"
    dice_all: list[NDArray[np.float64]] = []
    iou_all: list[NDArray[np.float64]] = []
    prec_all: list[NDArray[np.float64]] = []
    rec_all: list[NDArray[np.float64]] = []
    pred_fallbacks = 0
    gt_fallbacks = 0
    total_infer_sec = 0.0

    # Dummy RGB image used purely to check fallback rate through the exact roi_crop rules.
    dummy_rgb = np.zeros((IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=np.uint8)

    try:
        with torch.inference_mode():
            for batch in loader:
                images = batch["image"].to(run_device, non_blocking=True)
                gt_masks = (batch["mask"].squeeze(1).cpu().numpy() > 0.5).astype(np.uint8)

                if run_device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.amp.autocast(device_type=run_device.type, dtype=torch.float16, enabled=amp_enabled):
                    logits: Tensor = model(images)
                if run_device.type == "cuda":
                    torch.cuda.synchronize()
                total_infer_sec += time.perf_counter() - t0

                probs = torch.sigmoid(logits.float()).squeeze(1).cpu().numpy()
                pred_masks = (probs >= threshold).astype(np.uint8)

                d, j, p, r = compute_sample_dice_iou(pred_masks, gt_masks)
                dice_all.append(d)
                iou_all.append(j)
                prec_all.append(p)
                rec_all.append(r)

                for idx_in_batch in range(pred_masks.shape[0]):
                    if crop_lesion_roi_with_info(dummy_rgb, pred_masks[idx_in_batch], config=cfg).used_fallback:
                        pred_fallbacks += 1
                    if crop_lesion_roi_with_info(dummy_rgb, gt_masks[idx_in_batch], config=cfg).used_fallback:
                        gt_fallbacks += 1
    finally:
        if was_training:
            model.train()

    dice_vec = np.concatenate(dice_all)
    iou_vec = np.concatenate(iou_all)
    prec_vec = np.concatenate(prec_all)
    rec_vec = np.concatenate(rec_all)

    n = len(split_df)
    summary = SegmentationSplitSummary(
        split=split,
        n_samples=n,
        mean_dice=float(dice_vec.mean()),
        median_dice=float(np.median(dice_vec)),
        mean_iou=float(iou_vec.mean()),
        median_iou=float(np.median(iou_vec)),
        pixel_precision=float(prec_vec.mean()),
        pixel_recall=float(rec_vec.mean()),
        pred_fallback_rate=float(pred_fallbacks / max(n, 1)),
        gt_fallback_rate=float(gt_fallbacks / max(n, 1)),
        infer_ms_per_image=float((total_infer_sec * 1000.0) / max(n, 1)),
    )

    per_class_rows: list[dict[str, Any]] = []
    if "label" in split_df.columns:
        label_series = split_df["label"].astype(str)
        for cls_name in CLASS_NAMES:
            mask_cls = (label_series == cls_name).to_numpy()
            if not mask_cls.any():
                continue
            per_class_rows.append(
                {
                    "split": split,
                    "class": cls_name,
                    "n_samples": int(mask_cls.sum()),
                    "mean_dice": round(float(dice_vec[mask_cls].mean()), 4),
                    "median_dice": round(float(np.median(dice_vec[mask_cls])), 4),
                    "mean_iou": round(float(iou_vec[mask_cls].mean()), 4),
                    "pixel_precision": round(float(prec_vec[mask_cls].mean()), 4),
                    "pixel_recall": round(float(rec_vec[mask_cls].mean()), 4),
                }
            )
    return summary, pd.DataFrame(per_class_rows)


def compute_bbox_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Compute intersection-over-union between two (x1, y1, x2, y2) bounding boxes."""
    ix1, iy1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    ix2, iy2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 1.0


def evaluate_roi_three_modes_val(
    unet_model: nn.Module,
    classifier_checkpoint: Path,
    labels_df: pd.DataFrame,
    *,
    raw_dir: Path = RAW_DATA_DIR,
    roi_config: RoiCropConfig | None = None,
    batch_size: int = 32,
    num_workers: int = 0,
    threshold: float = DEFAULT_SEG_THRESHOLD,
    device: torch.device | str | None = None,
    use_amp: bool = True,
    output_csv: Path | None = None,
    seed: int = DEFAULT_SEED,
) -> RoiThreeModesResult:
    """Compare full-image, GT-mask ROI, and Mini U-Net ROI classification on split == 'val'."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"threshold must lie in (0, 1), got {threshold}.")

    train_df = labels_df.loc[labels_df["split"] == "train"].reset_index(drop=True)
    val_df = labels_df.loc[labels_df["split"] == "val"].reset_index(drop=True)
    if train_df.empty or val_df.empty:
        raise ValueError("labels_df must contain non-empty 'train' and 'val' splits.")

    run_device = (
        torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    amp_on = use_amp and run_device.type == "cuda"
    cfg = roi_config or RoiCropConfig()

    clf, payload = load_model_from_checkpoint(classifier_checkpoint, device=run_device)
    is_multimodal = bool(payload.get("is_multimodal", False))
    backbone_name = str(payload["backbone_name"])

    x_val_meta: NDArray[np.float32] | None = None
    if is_multimodal:
        # Fit clinical preprocessor strictly on train rows to prevent validation leakage.
        cfg_meta = payload.get("config")
        include_interactions = (
            bool(cfg_meta.get("include_metadata_interactions", cfg_meta.get("include_interactions", True)))
            if isinstance(cfg_meta, dict)
            else True
        )
        prep_h3 = MetadataPreprocessor(include_interactions=include_interactions).fit(train_df)
        x_val_meta = prep_h3.transform(val_df)

    y_val = val_df["label_idx"].to_numpy(dtype=np.int64) if "label_idx" in val_df.columns else None
    if y_val is None:
        from src.config import CLASS_TO_IDX

        y_val = val_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)

    seg_val_ds = LesionSegmentationDataset(val_df, split="val", raw_dir=raw_dir, seed=seed)
    seg_val_loader = _build_seg_dataloader(
        seg_val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        seed=seed,
    )

    was_training = unet_model.training
    unet_model = unet_model.to(run_device)
    unet_model.eval()
    pred_masks_val: dict[str, NDArray[np.uint8]] = {}
    seg_gpu_sec = 0.0

    try:
        with torch.inference_mode():
            warm_imgs = next(iter(seg_val_loader))["image"].to(run_device, non_blocking=True)
            with torch.amp.autocast(device_type=run_device.type, dtype=torch.float16, enabled=amp_on):
                _ = unet_model(warm_imgs)
            if run_device.type == "cuda":
                torch.cuda.synchronize()

            for batch in seg_val_loader:
                imgs_b = batch["image"].to(run_device, non_blocking=True)
                if run_device.type == "cuda":
                    torch.cuda.synchronize()
                t_s = time.perf_counter()
                with torch.amp.autocast(device_type=run_device.type, dtype=torch.float16, enabled=amp_on):
                    seg_logits: Tensor = unet_model(imgs_b)
                if run_device.type == "cuda":
                    torch.cuda.synchronize()
                seg_gpu_sec += time.perf_counter() - t_s

                probs_b = torch.sigmoid(seg_logits.float()).squeeze(1).cpu().numpy()
                masks_b = (probs_b >= threshold).astype(np.uint8)
                for img_id, mask_arr in zip(batch["image_id"], masks_b, strict=True):
                    pred_masks_val[str(img_id)] = mask_arr
    finally:
        if was_training:
            unet_model.train()

    seg_ms_per_img = (seg_gpu_sec * 1000.0) / len(val_df)

    # Cache val RGB/masks outside timed classification loop so I/O does not skew mode latency.
    val_rgb_cache: list[NDArray[np.uint8]] = []
    gt_mask_cache: list[NDArray[np.uint8]] = []
    bbox_ious: list[float] = []
    gt_fb_count = 0
    pred_fb_count = 0
    for row in val_df.itertuples(index=False):
        rgb_path = resolve_relative_path(str(row.image_path), root=raw_dir)
        mask_path = resolve_relative_path(str(row.mask_path), root=raw_dir)
        with Image.open(rgb_path) as im_rgb, Image.open(mask_path) as im_mask:
            rgb = np.ascontiguousarray(np.asarray(im_rgb.convert("RGB"), dtype=np.uint8))
            gt_bin = _normalize_binary_mask(np.asarray(im_mask.convert("L")))
        val_rgb_cache.append(rgb)
        gt_mask_cache.append(gt_bin)

        gt_roi = crop_lesion_roi_with_info(rgb, gt_bin, config=cfg)
        pred_roi = crop_lesion_roi_with_info(rgb, pred_masks_val[str(row.image)], config=cfg)
        gt_fb_count += int(gt_roi.used_fallback)
        pred_fb_count += int(pred_roi.used_fallback)
        bbox_ious.append(compute_bbox_iou(gt_roi.bbox, pred_roi.bbox))

    ds_base = ISICDataset(
        val_df,
        split="val",
        raw_dir=raw_dir,
        backbone_name=backbone_name,
        aug_level="none",
        metadata_features=x_val_meta,
        seed=seed,
    )
    warm_n = min(batch_size, len(val_rgb_cache))
    with torch.inference_mode():
        warm_t = torch.stack([ds_base.transform(image=val_rgb_cache[i])["image"] for i in range(warm_n)], dim=0).to(
            run_device
        )
        with torch.amp.autocast(device_type=run_device.type, dtype=torch.float16, enabled=amp_on):
            if is_multimodal and x_val_meta is not None:
                warm_m = torch.from_numpy(x_val_meta[:warm_n]).to(run_device)
                _ = clf(warm_t, warm_m)
            else:
                _ = clf(warm_t)
        if run_device.type == "cuda":
            torch.cuda.synchronize()

    def _run_timed_mode(masks_list: list[NDArray[np.uint8]] | None) -> tuple[dict[str, float], float]:
        chunks: list[NDArray[np.float32]] = []
        batch_imgs: list[Tensor] = []
        batch_metas: list[Tensor] = []
        if run_device.type == "cuda":
            torch.cuda.synchronize()
        t_start = time.perf_counter()
        with torch.inference_mode():
            for idx, rgb in enumerate(val_rgb_cache):
                img_in = (
                    crop_lesion_roi_with_info(rgb, masks_list[idx], config=cfg).image if masks_list is not None else rgb
                )
                batch_imgs.append(ds_base.transform(image=img_in)["image"])
                if is_multimodal and x_val_meta is not None:
                    batch_metas.append(torch.from_numpy(x_val_meta[idx]))
                if len(batch_imgs) == batch_size or idx == len(val_rgb_cache) - 1:
                    imgs_b = torch.stack(batch_imgs, dim=0).to(run_device, non_blocking=True)
                    with torch.amp.autocast(device_type=run_device.type, dtype=torch.float16, enabled=amp_on):
                        if is_multimodal and x_val_meta is not None:
                            metas_b = torch.stack(batch_metas, dim=0).to(run_device, non_blocking=True)
                            logits = clf(imgs_b, metas_b)
                        else:
                            logits = clf(imgs_b)
                    chunks.append(logits.float().cpu().numpy().astype(np.float32))
                    batch_imgs.clear()
                    batch_metas.clear()
        if run_device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0 / len(val_rgb_cache)
        metrics = compute_val_metrics_from_logits(y_val, np.concatenate(chunks, axis=0))
        return metrics, elapsed_ms

    pred_mask_list = [pred_masks_val[str(img_id)] for img_id in val_df["image"].astype(str)]
    m_full, ms_full = _run_timed_mode(None)
    m_gt_roi, ms_gt = _run_timed_mode(gt_mask_cache)
    m_unet_roi, ms_unet_crop_clf = _run_timed_mode(pred_mask_list)
    ms_unet_total = ms_unet_crop_clf + seg_ms_per_img

    mean_bbox_iou = float(np.mean(bbox_ious))
    median_bbox_iou = float(np.median(bbox_ious))
    summary_df = pd.DataFrame(
        [
            {
                "mode": "1. Không cắt (Full Image 224x224)",
                "requires_gt_mask": False,
                "fallback_rate_pct": 0.0,
                "roi_bbox_iou_vs_gt": np.nan,
                "val_bal_acc": round(m_full["val_bal_acc"], 4),
                "val_macro_f1": round(m_full["val_macro_f1"], 4),
                "val_mel_recall": round(m_full["val_mel_recall"], 4),
                "val_malignant_auc": round(m_full["val_malignant_auc"], 4),
                "val_accuracy": round(m_full["val_accuracy"], 4),
                "infer_ms_per_img": round(ms_full, 2),
            },
            {
                "mode": "2. Cắt ROI từ mặt nạ gốc (GT Mask)",
                "requires_gt_mask": True,
                "fallback_rate_pct": round(100.0 * gt_fb_count / len(val_df), 2),
                "roi_bbox_iou_vs_gt": 1.0000,
                "val_bal_acc": round(m_gt_roi["val_bal_acc"], 4),
                "val_macro_f1": round(m_gt_roi["val_macro_f1"], 4),
                "val_mel_recall": round(m_gt_roi["val_mel_recall"], 4),
                "val_malignant_auc": round(m_gt_roi["val_malignant_auc"], 4),
                "val_accuracy": round(m_gt_roi["val_accuracy"], 4),
                "infer_ms_per_img": round(ms_gt, 2),
            },
            {
                "mode": "3. Cắt ROI tự động Mini U-Net (+15% biên)",
                "requires_gt_mask": False,
                "fallback_rate_pct": round(100.0 * pred_fb_count / len(val_df), 2),
                "roi_bbox_iou_vs_gt": round(mean_bbox_iou, 4),
                "val_bal_acc": round(m_unet_roi["val_bal_acc"], 4),
                "val_macro_f1": round(m_unet_roi["val_macro_f1"], 4),
                "val_mel_recall": round(m_unet_roi["val_mel_recall"], 4),
                "val_malignant_auc": round(m_unet_roi["val_malignant_auc"], 4),
                "val_accuracy": round(m_unet_roi["val_accuracy"], 4),
                "infer_ms_per_img": round(ms_unet_total, 2),
            },
        ]
    )

    if output_csv is not None:
        _save_csv_atomically(summary_df, output_csv)

    return RoiThreeModesResult(
        summary_df=summary_df,
        mean_bbox_iou=mean_bbox_iou,
        median_bbox_iou=median_bbox_iou,
        gt_fallback_count=gt_fb_count,
        pred_fallback_count=pred_fb_count,
        n_val_samples=len(val_df),
    )


def evaluate_roi_three_modes_locked_test(
    unet_model: nn.Module,
    labels_df: pd.DataFrame,
    *,
    allow_test_eval: bool = False,
    raw_dir: Path = RAW_DATA_DIR,
    test_logits_path: Path = MODELS_DIR / "test_logits.npz",
    calibration_temp_path: Path = MODELS_DIR / "calibration_temp.json",
    referral_config_path: Path = MODELS_DIR / "referral_config.json",
    metadata_preprocessor_path: Path = MODELS_DIR / "metadata_preprocessor.joblib",
    roi_config: RoiCropConfig | None = None,
    batch_size: int = 32,
    num_workers: int = 0,
    threshold: float = DEFAULT_SEG_THRESHOLD,
    parity_check_samples: int = 8,
    # Allow ~1e-2 drift when comparing CPU fp32 live inference against CUDA AMP fp16 test_logits.npz.
    parity_atol: float = 2e-2,
    device: torch.device | str | None = None,
    use_amp: bool = True,
    output_csv: Path | None = DEFAULT_ROI_THREE_MODES_TEST_PATH,
    seed: int = DEFAULT_SEED,
) -> RoiThreeModesTestResult:
    """Compare full-image, GT-mask ROI, and Mini U-Net ROI modes on the locked test split."""
    if not allow_test_eval:
        raise ValueError(
            "Evaluating 3-mode ROI on split == 'test' requires explicit allow_test_eval=True "
            "after freezing Mini U-Net and the locked ensemble."
        )
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"threshold must lie in (0, 1), got {threshold}.")

    from sklearn.metrics import roc_auc_score

    from src.config import CLASS_TO_IDX
    from src.evaluation.calibration import (
        apply_temperature_scaling,
        compute_calibration_metrics,
        load_calibration_temp_json,
        load_h4_logits_npz,
    )
    from src.evaluation.metrics import (
        build_malignant_targets,
        compute_multiclass_summary,
        compute_referral_metrics,
        compute_referral_probabilities,
    )
    from src.evaluation.raw_audit import predict_locked_ensemble_on_rgb_list
    from src.evaluation.thresholding import load_referral_config

    seed_everything(seed)
    test_df = labels_df.loc[labels_df["split"] == "test"].reset_index(drop=True)
    if test_df.empty:
        raise ValueError("labels_df must contain a non-empty 'test' split.")

    ref_cfg = load_referral_config(referral_config_path)
    tau_star = float(ref_cfg["tau_star"])
    cal_cfg = load_calibration_temp_json(calibration_temp_path)
    temperature = float(cal_cfg["temperature"])
    if not np.isclose(temperature, float(ref_cfg["temperature"]), rtol=1e-4, atol=1e-5):
        raise ValueError(
            f"Temperature mismatch between {calibration_temp_path} ({temperature}) "
            f"and {referral_config_path} ({ref_cfg['temperature']})."
        )

    expected_test_ids = test_df["image"].astype(str).str.strip().to_numpy(dtype=str)
    y_test = test_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    test_npz = load_h4_logits_npz(
        test_logits_path,
        expected_image_ids=expected_test_ids,
        expected_labels=y_test,
    )
    if not np.isclose(float(test_npz["temperature"]), temperature, rtol=1e-4, atol=1e-5):
        raise ValueError(
            f"Temperature mismatch between {calibration_temp_path} ({temperature}) "
            f"and {test_logits_path} ({test_npz['temperature']})."
        )
    full_logits = np.asarray(test_npz["logits"], dtype=np.float32)

    run_device = (
        torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    amp_on = use_amp and run_device.type == "cuda"
    cfg = roi_config or RoiCropConfig()

    seg_test_ds = LesionSegmentationDataset(test_df, split="test", raw_dir=raw_dir, seed=seed)
    seg_test_loader = _build_seg_dataloader(
        seg_test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        seed=seed,
    )

    was_training = unet_model.training
    unet_model = unet_model.to(run_device)
    unet_model.eval()
    pred_masks_test: dict[str, NDArray[np.uint8]] = {}
    seg_sec = 0.0
    try:
        with torch.inference_mode():
            for batch in seg_test_loader:
                imgs_b = batch["image"].to(run_device, non_blocking=True)
                if run_device.type == "cuda":
                    torch.cuda.synchronize()
                t_s = time.perf_counter()
                with torch.amp.autocast(device_type=run_device.type, dtype=torch.float16, enabled=amp_on):
                    seg_logits: Tensor = unet_model(imgs_b)
                if run_device.type == "cuda":
                    torch.cuda.synchronize()
                seg_sec += time.perf_counter() - t_s

                probs_b = torch.sigmoid(seg_logits.float()).squeeze(1).cpu().numpy()
                masks_b = (probs_b >= threshold).astype(np.uint8)
                for img_id, mask_arr in zip(batch["image_id"], masks_b, strict=True):
                    pred_masks_test[str(img_id)] = mask_arr
    finally:
        if was_training:
            unet_model.train()

    seg_ms_per_img = (seg_sec * 1000.0) / len(test_df)

    test_rgb_cache: list[NDArray[np.uint8]] = []
    gt_roi_images: list[NDArray[np.uint8]] = []
    unet_roi_images: list[NDArray[np.uint8]] = []
    bbox_ious: list[float] = []
    gt_fb_count = 0
    pred_fb_count = 0
    gt_crop_sec = 0.0
    unet_crop_sec = 0.0

    for row in test_df.itertuples(index=False):
        rgb_path = resolve_relative_path(str(row.image_path), root=raw_dir)
        mask_path = resolve_relative_path(str(row.mask_path), root=raw_dir)
        with Image.open(rgb_path) as im_rgb, Image.open(mask_path) as im_mask:
            rgb = np.ascontiguousarray(np.asarray(im_rgb.convert("RGB"), dtype=np.uint8))
            gt_bin = _normalize_binary_mask(np.asarray(im_mask.convert("L")))
        test_rgb_cache.append(rgb)

        t_gc = time.perf_counter()
        gt_roi = crop_lesion_roi_with_info(rgb, gt_bin, config=cfg)
        gt_crop_sec += time.perf_counter() - t_gc

        t_uc = time.perf_counter()
        pred_roi = crop_lesion_roi_with_info(rgb, pred_masks_test[str(row.image)], config=cfg)
        unet_crop_sec += time.perf_counter() - t_uc

        gt_roi_images.append(gt_roi.image)
        unet_roi_images.append(pred_roi.image)
        gt_fb_count += int(gt_roi.used_fallback)
        pred_fb_count += int(pred_roi.used_fallback)
        bbox_ious.append(compute_bbox_iou(gt_roi.bbox, pred_roi.bbox))

    # Verify live ensemble parity against locked test_logits.npz on the first N test images.
    k_parity = min(max(int(parity_check_samples), 0), len(test_df))
    full_logits_max_diff = 0.0
    if k_parity > 0:
        parity_logits = predict_locked_ensemble_on_rgb_list(
            test_rgb_cache[:k_parity],
            test_df.iloc[:k_parity].reset_index(drop=True),
            calibration_temp_path=calibration_temp_path,
            metadata_preprocessor_path=metadata_preprocessor_path,
            batch_size=min(batch_size, k_parity),
            device=run_device,
        )
        full_logits_max_diff = float(np.max(np.abs(parity_logits - full_logits[:k_parity])))
        if full_logits_max_diff >= parity_atol:
            raise ValueError(
                f"Live full-image ensemble logits diverged from {test_logits_path.name} on first {k_parity} "
                f"test images (max_diff={full_logits_max_diff:.6f} >= {parity_atol})."
            )
        print(
            f"[MiniUNet][3-mode ROI test] Parity verified on {k_parity} images (max_diff={full_logits_max_diff:.6f}).",
            flush=True,
        )

    print(f"[MiniUNet][3-mode ROI test] Running Mode 2 (GT Mask ROI) on {len(test_df)} images...", flush=True)
    t_gt = time.perf_counter()
    gt_logits = predict_locked_ensemble_on_rgb_list(
        gt_roi_images,
        test_df,
        calibration_temp_path=calibration_temp_path,
        metadata_preprocessor_path=metadata_preprocessor_path,
        batch_size=batch_size,
        device=run_device,
    )
    ms_gt = ((time.perf_counter() - t_gt) + gt_crop_sec) * 1000.0 / len(test_df)
    print(f"[MiniUNet][3-mode ROI test] Mode 2 complete ({ms_gt:.1f} ms/img).", flush=True)

    print(f"[MiniUNet][3-mode ROI test] Running Mode 3 (Mini U-Net ROI) on {len(test_df)} images...", flush=True)
    t_un = time.perf_counter()
    unet_logits = predict_locked_ensemble_on_rgb_list(
        unet_roi_images,
        test_df,
        calibration_temp_path=calibration_temp_path,
        metadata_preprocessor_path=metadata_preprocessor_path,
        batch_size=batch_size,
        device=run_device,
    )
    ms_unet = seg_ms_per_img + ((time.perf_counter() - t_un) + unet_crop_sec) * 1000.0 / len(test_df)
    print(f"[MiniUNet][3-mode ROI test] Mode 3 complete ({ms_unet:.1f} ms/img).", flush=True)

    mel_idx = CLASS_TO_IDX["MEL"]

    def _summarize_mode_logits(logits_arr: NDArray[np.float32]) -> dict[str, float]:
        probs = apply_temperature_scaling(logits_arr, temperature)
        y_pred = probs.argmax(axis=1).astype(np.int64)
        ms = compute_multiclass_summary(y_test, probs)
        rm = compute_referral_metrics(y_test, probs, tau_star)
        cm = compute_calibration_metrics(y_test, probs)
        mel_mask = y_test == mel_idx
        mel_recall = float(np.mean(y_pred[mel_mask] == mel_idx)) if mel_mask.any() else float("nan")
        y_mal = build_malignant_targets(y_test)
        p_mal = compute_referral_probabilities(probs)
        mal_auc = float(roc_auc_score(y_mal, p_mal)) if np.unique(y_mal).size == 2 else float("nan")
        return {
            "test_bal_acc": round(ms.balanced_accuracy, 6),
            "test_macro_f1": round(ms.macro_f1, 6),
            "test_mel_recall": round(mel_recall, 6),
            "test_malignant_auc": round(mal_auc, 6),
            "test_accuracy": round(ms.accuracy, 6),
            "test_mal_sens": round(rm.malignant_sensitivity, 6),
            "test_mel_sens": round(rm.mel_sensitivity, 6),
            "test_specificity": round(rm.specificity, 6),
            "test_referral_rate_pct": round(rm.referral_rate_pct, 4),
            "test_ece": round(cm.ece, 6),
        }

    m_full = _summarize_mode_logits(full_logits)
    m_gt = _summarize_mode_logits(gt_logits)
    m_unet = _summarize_mode_logits(unet_logits)

    mean_bbox_iou = float(np.mean(bbox_ious))
    median_bbox_iou = float(np.median(bbox_ious))
    summary_df = pd.DataFrame(
        [
            {
                "mode": "1. Không cắt (Full Image 224x224)",
                "requires_gt_mask": False,
                "fallback_rate_pct": 0.0,
                "roi_bbox_iou_vs_gt": np.nan,
                **m_full,
                # Mode 1 reuses locked test_logits.npz instead of timing a full 2,575-image pass.
                "infer_ms_per_img": np.nan,
            },
            {
                "mode": "2. Cắt ROI từ mặt nạ gốc (GT Mask)",
                "requires_gt_mask": True,
                "fallback_rate_pct": round(100.0 * gt_fb_count / len(test_df), 2),
                "roi_bbox_iou_vs_gt": 1.0000,
                **m_gt,
                "infer_ms_per_img": round(ms_gt, 2),
            },
            {
                "mode": "3. Cắt ROI tự động Mini U-Net (+15% biên)",
                "requires_gt_mask": False,
                "fallback_rate_pct": round(100.0 * pred_fb_count / len(test_df), 2),
                "roi_bbox_iou_vs_gt": round(mean_bbox_iou, 4),
                **m_unet,
                "infer_ms_per_img": round(ms_unet, 2),
            },
        ]
    )

    saved_csv: Path | None = None
    if output_csv is not None:
        saved_csv = _save_csv_atomically(summary_df, output_csv)

    return RoiThreeModesTestResult(
        summary_df=summary_df,
        mean_bbox_iou=mean_bbox_iou,
        median_bbox_iou=median_bbox_iou,
        gt_fallback_count=gt_fb_count,
        pred_fallback_count=pred_fb_count,
        n_test_samples=len(test_df),
        full_logits_max_diff=full_logits_max_diff,
        output_csv=saved_csv,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Mini U-Net training and frozen segmentation audit."""
    parser = argparse.ArgumentParser(description="Train Mini U-Net (MobileNetV2) on train masks and evaluate on val.")
    parser.add_argument("--encoder", type=str, default=DEFAULT_UNET_ENCODER)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_UNET_CHECKPOINT_PATH)
    parser.add_argument("--history-csv", type=Path, default=DEFAULT_UNET_HISTORY_PATH)
    parser.add_argument("--metrics-csv", type=Path, default=DEFAULT_UNET_METRICS_PATH)
    parser.add_argument(
        "--eval-frozen-test-masks",
        action="store_true",
        help="After freezing best_val_dice checkpoint, run a single frozen segmentation Dice/IoU audit on test masks.",
    )
    parser.add_argument(
        "--eval-roi-three-modes-test",
        action="store_true",
        help="Run a single read-only 3-mode ROI comparison on the locked test split using the saved Mini U-Net.",
    )
    parser.add_argument("--roi-three-modes-test-csv", type=Path, default=DEFAULT_ROI_THREE_MODES_TEST_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for training Mini U-Net and saving segmentation metrics."""
    args = parse_args(argv)
    labels_df = load_verified_labels(labels_path=LABELS_CSV_PATH, expected_splits=EXPECTED_SPLIT_COUNTS)

    if args.eval_roi_three_modes_test:
        best_model, _payload = load_mini_unet(args.checkpoint)
        roi_test_res = evaluate_roi_three_modes_locked_test(
            best_model,
            labels_df,
            allow_test_eval=True,
            raw_dir=RAW_DATA_DIR,
            batch_size=max(args.batch_size, 32),
            num_workers=args.num_workers,
            use_amp=not args.no_amp,
            output_csv=args.roi_three_modes_test_csv,
            seed=args.seed,
        )
        print(
            f"[MiniUNet][3-mode ROI test] N={roi_test_res.n_test_samples} | "
            f"bbox_IoU={roi_test_res.mean_bbox_iou:.4f} (median {roi_test_res.median_bbox_iou:.4f}) | "
            f"parity_max_diff={roi_test_res.full_logits_max_diff:.2e}",
            flush=True,
        )
        print(roi_test_res.summary_df.to_string(index=False), flush=True)
        return 0

    cfg = MiniUNetConfig(
        encoder_name=args.encoder,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        use_amp=not args.no_amp,
        num_workers=args.num_workers,
        seed=args.seed,
        checkpoint_path=args.checkpoint,
        history_csv_path=args.history_csv,
    )
    train_result = train_mini_unet(labels_df, cfg, raw_dir=RAW_DATA_DIR)
    print(
        f"[MiniUNet] Done in {train_result.train_time_min:.2f} min | "
        f"best_epoch={train_result.best_epoch} | best_val_dice={train_result.best_val_dice:.4f} | "
        f"best_val_iou={train_result.best_val_iou:.4f}",
        flush=True,
    )

    if train_result.checkpoint_path is None:
        return 0

    best_model, _payload = load_mini_unet(train_result.checkpoint_path)
    val_summary, _val_per_cls = evaluate_segmentation_split(
        best_model,
        labels_df,
        split="val",
        raw_dir=RAW_DATA_DIR,
        batch_size=max(args.batch_size, 32),
        num_workers=args.num_workers,
        threshold=cfg.threshold,
        seed=args.seed,
    )
    rows = [asdict(val_summary)]
    print(
        f"[MiniUNet][val] Dice={val_summary.mean_dice:.4f} (median {val_summary.median_dice:.4f}) | "
        f"IoU={val_summary.mean_iou:.4f} | fallback_pred={val_summary.pred_fallback_rate:.2%} vs "
        f"gt={val_summary.gt_fallback_rate:.2%} | {val_summary.infer_ms_per_image:.2f} ms/img",
        flush=True,
    )

    if args.eval_frozen_test_masks:
        test_summary, _test_per_cls = evaluate_segmentation_split(
            best_model,
            labels_df,
            split="test",
            allow_test_eval=True,
            raw_dir=RAW_DATA_DIR,
            batch_size=max(args.batch_size, 32),
            num_workers=args.num_workers,
            threshold=cfg.threshold,
            seed=args.seed,
        )
        rows.append(asdict(test_summary))
        print(
            f"[MiniUNet][test - frozen masks only] Dice={test_summary.mean_dice:.4f} "
            f"(median {test_summary.median_dice:.4f}) | IoU={test_summary.mean_iou:.4f} | "
            f"fallback_pred={test_summary.pred_fallback_rate:.2%} vs gt={test_summary.gt_fallback_rate:.2%}",
            flush=True,
        )

    _save_csv_atomically(pd.DataFrame(rows), args.metrics_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Two-stage AMP fine-tuning trainer selecting best checkpoints strictly by Validation Balanced Accuracy."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from torch import Tensor, nn
from torch.utils.data import DataLoader

from src.config import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_SEED,
    EXPECTED_SPLIT_COUNTS,
    LABELS_CSV_PATH,
    MODELS_DIR,
    NUM_CLASSES,
    RAW_DATA_DIR,
    REFERRAL_CLASS_INDICES,
    TABLES_DIR,
)
from src.data.dataset import ISICDataset, build_dataloader
from src.data.leakage_check import load_verified_labels
from src.models.backbones import VisualLesionClassifier, build_visual_classifier
from src.training.losses import (
    VALID_IMBALANCE_STRATEGIES,
    ImbalanceStrategy,
    build_criterion_and_sampler,
)
from src.utils import ensure_dir, format_display_path, get_logger, seed_everything

logger = get_logger("src.training.trainer")

DEFAULT_EXPERIMENT_RUNS_CSV: Final[Path] = TABLES_DIR / "experiment_runs.csv"
EXPERIMENT_RUNS_COLUMNS: Final[tuple[str, ...]] = (
    "run_id",
    "model",
    "params",
    "train_time_min",
    "best_epoch",
    "val_bal_acc",
    "val_macro_f1",
    "val_mel_recall",
    "val_df_recall",
    "val_vasc_recall",
    "val_malignant_auc",
    "val_accuracy",
    "notes",
)


@dataclass(frozen=True)
class TrainConfig:
    """Configuration for a reproducible two-stage fine-tuning run on train/val splits."""

    run_id: str
    backbone_name: str = "efficientnet_b0"
    imbalance_strategy: ImbalanceStrategy = "effective_num_ce"
    effective_beta: float = 0.999
    focal_gamma: float = 2.0
    sampler_power: float = 0.5
    label_smoothing: float = 0.0
    aug_level: str = "medium"
    stage1_epochs: int = 3
    stage2_epochs: int = 12
    patience: int = 5
    batch_size: int = 32
    grad_accum_steps: int = 1
    lr_stage1: float = 1e-3
    lr_backbone: float = 1e-4
    lr_head: float = 5e-4
    weight_decay: float = 1e-2
    head_dropout: float = 0.2
    drop_path_rate: float = 0.1
    max_grad_norm: float = 1.0
    use_amp: bool = True
    pretrained: bool = True
    num_workers: int = 0
    seed: int = DEFAULT_SEED
    checkpoint_path: Path | None = None
    runs_csv_path: Path = DEFAULT_EXPERIMENT_RUNS_CSV
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.run_id.strip():
            raise ValueError("run_id must be a non-empty string.")
        if self.imbalance_strategy not in VALID_IMBALANCE_STRATEGIES:
            raise ValueError(
                f"Expected imbalance_strategy in {VALID_IMBALANCE_STRATEGIES}, got {self.imbalance_strategy!r}."
            )
        if self.stage1_epochs < 0 or self.stage2_epochs < 0 or (self.stage1_epochs + self.stage2_epochs) < 1:
            raise ValueError("stage1_epochs and stage2_epochs must be >= 0 with total epochs >= 1.")
        if self.patience < 1:
            raise ValueError(f"patience must be >= 1, got {self.patience}.")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}.")
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}.")
        if self.lr_stage1 <= 0 or self.lr_backbone <= 0 or self.lr_head <= 0:
            raise ValueError("Learning rates must be strictly positive.")
        if not (0.0 <= self.label_smoothing < 1.0):
            raise ValueError(f"label_smoothing must be in [0.0, 1.0), got {self.label_smoothing}.")


@dataclass(frozen=True)
class EpochMetrics:
    """Validation metrics logged at the end of a training epoch."""

    epoch: int
    stage: int
    train_loss: float
    val_loss: float
    val_bal_acc: float
    val_macro_f1: float
    val_mel_recall: float
    val_malignant_auc: float
    val_accuracy: float


@dataclass(frozen=True)
class TrainSummary:
    """Final validation summary and saved checkpoint location for a completed training run."""

    run_id: str
    backbone_name: str
    best_epoch: int
    best_val_bal_acc: float
    best_val_macro_f1: float
    best_val_mel_recall: float
    best_val_malignant_auc: float
    best_val_accuracy: float
    train_time_min: float
    checkpoint_path: Path | None
    history: tuple[EpochMetrics, ...]


def compute_val_metrics_from_logits(
    y_true: NDArray[np.int64],
    logits: NDArray[np.float32],
) -> dict[str, float]:
    """Compute multiclass Balanced Accuracy, Macro-F1, MEL Recall, and malignant ROC-AUC on val."""
    if logits.ndim != 2 or logits.shape != (len(y_true), NUM_CLASSES):
        raise ValueError(f"Expected logits shape ({len(y_true)}, {NUM_CLASSES}), got {logits.shape}.")
    if not np.isfinite(logits).all():
        raise ValueError("Validation logits contain NaN or Inf values.")

    shifted = logits.astype(np.float64) - logits.astype(np.float64).max(axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    preds = probs.argmax(axis=1).astype(np.int64)

    bal_acc = float(balanced_accuracy_score(y_true, preds))
    macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    acc = float(accuracy_score(y_true, preds))

    mel_idx = CLASS_TO_IDX["MEL"]
    df_idx = CLASS_TO_IDX["DF"]
    vasc_idx = CLASS_TO_IDX["VASC"]
    mel_recall = float(
        recall_score((y_true == mel_idx).astype(np.int64), (preds == mel_idx).astype(np.int64), zero_division=0)
    )
    df_recall = float(
        recall_score((y_true == df_idx).astype(np.int64), (preds == df_idx).astype(np.int64), zero_division=0)
    )
    vasc_recall = float(
        recall_score((y_true == vasc_idx).astype(np.int64), (preds == vasc_idx).astype(np.int64), zero_division=0)
    )

    y_mal = np.isin(y_true, REFERRAL_CLASS_INDICES).astype(np.int64)
    p_mal = probs[:, list(REFERRAL_CLASS_INDICES)].sum(axis=1)
    mal_auc = float(roc_auc_score(y_mal, p_mal)) if len(np.unique(y_mal)) == 2 else float("nan")

    return {
        "val_bal_acc": bal_acc,
        "val_macro_f1": macro_f1,
        "val_mel_recall": mel_recall,
        "val_df_recall": df_recall,
        "val_vasc_recall": vasc_recall,
        "val_malignant_auc": mal_auc,
        "val_accuracy": acc,
    }


def append_experiment_run_csv(
    row: dict[str, Any],
    csv_path: Path = DEFAULT_EXPERIMENT_RUNS_CSV,
) -> Path:
    """Atomically upsert a single experiment run row keyed by run_id into experiment_runs.csv."""
    target = Path(csv_path)
    ensure_dir(target.parent)

    ordered = {col: row.get(col, "") for col in EXPERIMENT_RUNS_COLUMNS}
    new_df = pd.DataFrame([ordered], columns=list(EXPERIMENT_RUNS_COLUMNS))

    if target.is_file() and target.stat().st_size > 0:
        existing = pd.read_csv(target)
        existing = existing.loc[existing["run_id"].astype(str) != str(ordered["run_id"])]
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df

    combined = combined[list(EXPERIMENT_RUNS_COLUMNS)]
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
            encoding="utf-8",
            newline="",
        ) as handle:
            tmp_path = Path(handle.name)
            combined.to_csv(handle, index=False)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def _save_checkpoint_atomically(payload: dict[str, Any], path: Path) -> Path:
    """Write a PyTorch checkpoint atomically via a temporary file in the destination directory."""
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


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    *,
    device: torch.device,
    use_amp: bool,
    grad_accum_steps: int,
    max_grad_norm: float,
    freeze_backbone_eval: bool = False,
) -> float:
    """Run one training epoch with optional AMP fp16, gradient accumulation, and frozen backbone BN stats."""
    model.train()
    if freeze_backbone_eval and hasattr(model, "backbone"):
        # Keep frozen backbone BatchNorm running statistics intact during Stage 1 head warm-up.
        cast(nn.Module, model.backbone).eval()
    optimizer.zero_grad(set_to_none=True)
    amp_enabled = use_amp and device.type == "cuda"

    total_loss = 0.0
    total_samples = 0
    num_batches = len(loader)

    for step_idx, batch in enumerate(loader, start=1):
        images: Tensor = batch["image"].to(device, non_blocking=True)
        targets: Tensor = batch["label"].to(device, non_blocking=True)
        batch_size = int(targets.shape[0])

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            logits: Tensor = model(images)
            raw_loss: Tensor = criterion(logits, targets)
            scaled_loss = raw_loss / float(grad_accum_steps)

        if not torch.isfinite(raw_loss):
            raise FloatingPointError(f"Non-finite training loss encountered at step {step_idx}: {raw_loss.item()}")

        cast(Any, scaler.scale(scaled_loss)).backward()
        total_loss += float(raw_loss.detach().item()) * batch_size
        total_samples += batch_size

        should_step = (step_idx % grad_accum_steps == 0) or (step_idx == num_batches)
        if should_step:
            if max_grad_norm > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

    return total_loss / max(1, total_samples)


@torch.inference_mode()
def evaluate_validation_loader(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    criterion: nn.Module,
    *,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, dict[str, float], NDArray[np.float32]]:
    """Evaluate a model deterministically on the validation loader and return loss, metrics, and logits."""
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"

    total_loss = 0.0
    total_samples = 0
    logits_chunks: list[NDArray[np.float32]] = []
    targets_chunks: list[NDArray[np.int64]] = []

    for batch in loader:
        images: Tensor = batch["image"].to(device, non_blocking=True)
        targets: Tensor = batch["label"].to(device, non_blocking=True)
        batch_size = int(targets.shape[0])

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            logits: Tensor = model(images)
            loss: Tensor = criterion(logits, targets)

        total_loss += float(loss.detach().item()) * batch_size
        total_samples += batch_size
        logits_chunks.append(logits.float().cpu().numpy().astype(np.float32))
        targets_chunks.append(targets.cpu().numpy().astype(np.int64))

    all_logits = np.concatenate(logits_chunks, axis=0)
    all_targets = np.concatenate(targets_chunks, axis=0)
    metrics = compute_val_metrics_from_logits(all_targets, all_logits)
    return total_loss / max(1, total_samples), metrics, all_logits


def train_two_stage_visual_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    config: TrainConfig,
    *,
    raw_dir: Path = RAW_DATA_DIR,
    device: torch.device | None = None,
    log_to_csv: bool = True,
) -> TrainSummary:
    """Execute two-stage fine-tuning on train/val, saving best checkpoint by Validation Balanced Accuracy."""
    if set(train_df["split"].astype(str).unique()) != {"train"}:
        raise ValueError("train_df must contain strictly split == 'train' rows.")
    if set(val_df["split"].astype(str).unique()) != {"val"}:
        raise ValueError("val_df must contain strictly split == 'val' rows (test split is locked).")

    seed_everything(config.seed)
    run_device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    y_train = train_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    criterion, train_sampler = build_criterion_and_sampler(
        config.imbalance_strategy,
        y_train,
        effective_beta=config.effective_beta,
        focal_gamma=config.focal_gamma,
        sampler_power=config.sampler_power,
        label_smoothing=config.label_smoothing,
        seed=config.seed,
    )
    criterion = criterion.to(run_device)

    train_ds = ISICDataset(
        train_df,
        split="train",
        raw_dir=raw_dir,
        backbone_name=config.backbone_name,
        aug_level=config.aug_level,
        seed=config.seed,
    )
    val_ds = ISICDataset(
        val_df,
        split="val",
        raw_dir=raw_dir,
        backbone_name=config.backbone_name,
        aug_level="none",
        seed=config.seed,
    )

    train_loader = build_dataloader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=config.num_workers,
        seed=config.seed,
    )
    val_loader = build_dataloader(
        val_ds,
        batch_size=max(config.batch_size, 32),
        shuffle=False,
        num_workers=config.num_workers,
        seed=config.seed,
    )

    model: VisualLesionClassifier = build_visual_classifier(
        backbone_name=config.backbone_name,
        num_classes=NUM_CLASSES,
        pretrained=config.pretrained,
        head_dropout=config.head_dropout,
        drop_path_rate=config.drop_path_rate,
    ).to(run_device)

    amp_enabled = config.use_amp and run_device.type == "cuda"
    scaler = torch.amp.GradScaler(device=run_device.type, enabled=amp_enabled)

    best_val_bal_acc = -1.0
    best_metrics: dict[str, float] = {}
    best_epoch = 0
    saved_ckpt: Path | None = None
    history: list[EpochMetrics] = []
    start_time = time.perf_counter()

    cfg_dict = asdict(config)
    cfg_dict["checkpoint_path"] = (
        format_display_path(config.checkpoint_path) if config.checkpoint_path is not None else None
    )
    cfg_dict["runs_csv_path"] = format_display_path(config.runs_csv_path)

    def _record_and_maybe_save(
        epoch_idx: int, stage: int, tr_loss: float, va_loss: float, va_m: dict[str, float]
    ) -> bool:
        nonlocal best_val_bal_acc, best_metrics, best_epoch, saved_ckpt
        history.append(
            EpochMetrics(
                epoch=epoch_idx,
                stage=stage,
                train_loss=tr_loss,
                val_loss=va_loss,
                val_bal_acc=va_m["val_bal_acc"],
                val_macro_f1=va_m["val_macro_f1"],
                val_mel_recall=va_m["val_mel_recall"],
                val_malignant_auc=va_m["val_malignant_auc"],
                val_accuracy=va_m["val_accuracy"],
            )
        )
        improved = va_m["val_bal_acc"] > best_val_bal_acc + 1e-6
        if improved:
            best_val_bal_acc = va_m["val_bal_acc"]
            best_metrics = dict(va_m)
            best_epoch = epoch_idx
            if config.checkpoint_path is not None:
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                payload = {
                    "run_id": config.run_id,
                    "backbone_name": model.backbone_name,
                    "class_names": list(CLASS_NAMES),
                    "best_epoch": best_epoch,
                    "best_val_bal_acc": best_val_bal_acc,
                    "best_val_metrics": best_metrics,
                    "config": cfg_dict,
                    "model_state_dict": best_state_dict,
                }
                # Persist atomically on every new best epoch so interrupted GPU sessions never lose best weights.
                saved_ckpt = _save_checkpoint_atomically(payload, config.checkpoint_path)
        logger.info(
            "[%s] Stage %d Epoch %02d | train_loss=%.4f val_loss=%.4f | val_bal_acc=%.4f val_f1=%.4f mel_rec=%.4f mal_auc=%.4f%s",
            config.run_id,
            stage,
            epoch_idx,
            tr_loss,
            va_loss,
            va_m["val_bal_acc"],
            va_m["val_macro_f1"],
            va_m["val_mel_recall"],
            va_m["val_malignant_auc"],
            " *" if improved else "",
        )
        for handler in logger.handlers:
            handler.flush()
        return improved

    current_epoch = 0

    # Stage 1: Freeze backbone (including BatchNorm stats) and warm up classifier head.
    if config.stage1_epochs > 0:
        model.freeze_backbone()
        opt_s1 = torch.optim.AdamW(
            model.get_param_groups(
                lr_backbone=config.lr_backbone,
                lr_head=config.lr_stage1,
                weight_decay=config.weight_decay,
            )
        )
        for _ in range(config.stage1_epochs):
            current_epoch += 1
            tr_loss = _train_one_epoch(
                model,
                train_loader,
                criterion,
                opt_s1,
                scaler,
                device=run_device,
                use_amp=amp_enabled,
                grad_accum_steps=config.grad_accum_steps,
                max_grad_norm=config.max_grad_norm,
                freeze_backbone_eval=True,
            )
            va_loss, va_metrics, _ = evaluate_validation_loader(
                model,
                val_loader,
                criterion,
                device=run_device,
                use_amp=amp_enabled,
            )
            _record_and_maybe_save(current_epoch, 1, tr_loss, va_loss, va_metrics)

    # Stage 2: Unfreeze full network with differential learning rates and CosineAnnealingLR.
    if config.stage2_epochs > 0:
        model.unfreeze_backbone()
        opt_s2 = torch.optim.AdamW(
            model.get_param_groups(
                lr_backbone=config.lr_backbone,
                lr_head=config.lr_head,
                weight_decay=config.weight_decay,
            )
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_s2,
            T_max=config.stage2_epochs,
            eta_min=1e-6,
        )
        no_improve = 0
        for _ in range(config.stage2_epochs):
            current_epoch += 1
            tr_loss = _train_one_epoch(
                model,
                train_loader,
                criterion,
                opt_s2,
                scaler,
                device=run_device,
                use_amp=amp_enabled,
                grad_accum_steps=config.grad_accum_steps,
                max_grad_norm=config.max_grad_norm,
            )
            scheduler.step()
            va_loss, va_metrics, _ = evaluate_validation_loader(
                model,
                val_loader,
                criterion,
                device=run_device,
                use_amp=amp_enabled,
            )
            improved = _record_and_maybe_save(current_epoch, 2, tr_loss, va_loss, va_metrics)
            if improved:
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= config.patience:
                    logger.info(
                        "[%s] Early stopping at epoch %d (patience=%d reached on val_bal_acc).",
                        config.run_id,
                        current_epoch,
                        config.patience,
                    )
                    break

    elapsed_min = (time.perf_counter() - start_time) / 60.0

    if saved_ckpt is not None:
        logger.info(
            "[%s] Best checkpoint persisted (epoch %d, val_bal_acc=%.4f) -> %s",
            config.run_id,
            best_epoch,
            best_val_bal_acc,
            format_display_path(saved_ckpt),
        )

    if log_to_csv:
        params_summary = json.dumps(
            {
                "strategy": config.imbalance_strategy,
                "beta": config.effective_beta
                if config.imbalance_strategy in ("effective_num_ce", "focal_loss")
                else None,
                "gamma": config.focal_gamma if config.imbalance_strategy == "focal_loss" else None,
                "sampler_power": config.sampler_power if config.imbalance_strategy == "weighted_sampler" else None,
                "label_smoothing": config.label_smoothing,
                "drop_path_rate": config.drop_path_rate,
                "aug": config.aug_level,
                "s1_ep": config.stage1_epochs,
                "s2_ep": config.stage2_epochs,
                "eff_bs": config.batch_size * config.grad_accum_steps,
                "lr_bb": config.lr_backbone,
                "lr_head": config.lr_head,
                "seed": config.seed,
            },
            sort_keys=True,
        )
        append_experiment_run_csv(
            {
                "run_id": config.run_id,
                "model": model.backbone_name,
                "params": params_summary,
                "train_time_min": round(elapsed_min, 2),
                "best_epoch": best_epoch,
                "val_bal_acc": round(best_metrics["val_bal_acc"], 4),
                "val_macro_f1": round(best_metrics["val_macro_f1"], 4),
                "val_mel_recall": round(best_metrics["val_mel_recall"], 4),
                "val_df_recall": round(best_metrics["val_df_recall"], 4),
                "val_vasc_recall": round(best_metrics["val_vasc_recall"], 4),
                "val_malignant_auc": round(best_metrics["val_malignant_auc"], 4),
                "val_accuracy": round(best_metrics["val_accuracy"], 4),
                "notes": config.notes,
            },
            csv_path=config.runs_csv_path,
        )

    return TrainSummary(
        run_id=config.run_id,
        backbone_name=model.backbone_name,
        best_epoch=best_epoch,
        best_val_bal_acc=best_metrics["val_bal_acc"],
        best_val_macro_f1=best_metrics["val_macro_f1"],
        best_val_mel_recall=best_metrics["val_mel_recall"],
        best_val_malignant_auc=best_metrics["val_malignant_auc"],
        best_val_accuracy=best_metrics["val_accuracy"],
        train_time_min=elapsed_min,
        checkpoint_path=saved_ckpt,
        history=tuple(history),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for two-stage visual fine-tuning on train/val splits."""
    parser = argparse.ArgumentParser(description="Two-stage AMP fine-tuning trainer for ISIC 2019 (train/val only).")
    parser.add_argument(
        "--run-id", type=str, required=True, help="Unique run identifier recorded in experiment_runs.csv."
    )
    parser.add_argument("--backbone", type=str, default="efficientnet_b0", help="timm backbone name.")
    parser.add_argument(
        "--strategy",
        choices=VALID_IMBALANCE_STRATEGIES,
        default="effective_num_ce",
        help="Class-imbalance training strategy.",
    )
    parser.add_argument("--beta", type=float, default=0.999, help="Effective number beta parameter.")
    parser.add_argument("--gamma", type=float, default=2.0, help="Focal loss focusing parameter gamma.")
    parser.add_argument("--sampler-power", type=float, default=0.5, help="WeightedRandomSampler power alpha.")
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="Label smoothing epsilon in [0.0, 1.0).")
    parser.add_argument("--aug-level", choices=("none", "light", "medium"), default="medium")
    parser.add_argument("--stage1-epochs", type=int, default=3)
    parser.add_argument("--stage2-epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--lr-stage1", type=float, default=1e-3)
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--lr-head", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--head-dropout", type=float, default=0.2)
    parser.add_argument("--drop-path-rate", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--checkpoint", type=Path, default=None, help="Output .pt path (defaults to models/<run_id>.pt)."
    )
    parser.add_argument("--runs-csv", type=Path, default=DEFAULT_EXPERIMENT_RUNS_CSV)
    parser.add_argument("--notes", type=str, default="")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA AMP fp16.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for training a single two-stage visual model strictly on train/val."""
    args = parse_args(argv)
    labels_df = load_verified_labels(labels_path=LABELS_CSV_PATH, expected_splits=EXPECTED_SPLIT_COUNTS)
    train_df = labels_df.loc[labels_df["split"] == "train"].reset_index(drop=True)
    val_df = labels_df.loc[labels_df["split"] == "val"].reset_index(drop=True)

    ckpt_path = args.checkpoint if args.checkpoint is not None else (MODELS_DIR / f"{args.run_id}.pt")
    cfg = TrainConfig(
        run_id=args.run_id,
        backbone_name=args.backbone,
        imbalance_strategy=args.strategy,
        effective_beta=args.beta,
        focal_gamma=args.gamma,
        sampler_power=args.sampler_power,
        label_smoothing=args.label_smoothing,
        aug_level=args.aug_level,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr_stage1=args.lr_stage1,
        lr_backbone=args.lr_backbone,
        lr_head=args.lr_head,
        weight_decay=args.weight_decay,
        head_dropout=args.head_dropout,
        drop_path_rate=args.drop_path_rate,
        use_amp=not args.no_amp,
        num_workers=args.num_workers,
        seed=args.seed,
        checkpoint_path=ckpt_path,
        runs_csv_path=args.runs_csv,
        notes=args.notes,
    )
    summary = train_two_stage_visual_model(train_df, val_df, cfg, raw_dir=RAW_DATA_DIR, log_to_csv=True)
    print(
        f"COMPLETED {summary.run_id}: best_epoch={summary.best_epoch} "
        f"val_bal_acc={summary.best_val_bal_acc:.4f} val_macro_f1={summary.best_val_macro_f1:.4f} "
        f"val_mel_recall={summary.best_val_mel_recall:.4f} val_mal_auc={summary.best_val_malignant_auc:.4f} "
        f"time={summary.train_time_min:.2f}m"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

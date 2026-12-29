"""Train-only class-imbalance losses (Effective Number CE, Focal Loss) and WeightedRandomSampler."""

from __future__ import annotations

from typing import Final, Literal

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.utils.data import WeightedRandomSampler

from src.config import DEFAULT_SEED, NUM_CLASSES

ImbalanceStrategy = Literal[
    "unweighted_ce",
    "effective_num_ce",
    "focal_loss",
    "weighted_sampler",
]

VALID_IMBALANCE_STRATEGIES: Final[tuple[str, ...]] = (
    "unweighted_ce",
    "effective_num_ce",
    "focal_loss",
    "weighted_sampler",
)


def compute_class_counts(y_train: NDArray[np.int64], num_classes: int = NUM_CLASSES) -> NDArray[np.int64]:
    """Validate training labels and count samples per canonical class index strictly on y_train."""
    labels = np.asarray(y_train, dtype=np.int64)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError(f"y_train must be a non-empty 1D array, got shape {labels.shape}.")
    if int(labels.min()) < 0 or int(labels.max()) >= num_classes:
        raise ValueError(f"y_train class indices must lie in [0, {num_classes - 1}].")

    counts = np.bincount(labels, minlength=num_classes).astype(np.int64)
    if (counts <= 0).any():
        missing = np.where(counts <= 0)[0].tolist()
        raise ValueError(f"y_train is missing samples for class indices: {missing}")
    return counts


def compute_effective_number_weights(
    y_train: NDArray[np.int64],
    *,
    beta: float = 0.999,
    num_classes: int = NUM_CLASSES,
) -> Tensor:
    """Compute Cui et al. (2019) Effective Number class weights normalized to mean 1.0."""
    if not (0.0 < beta < 1.0):
        raise ValueError(f"beta must lie strictly in (0, 1), got {beta}.")

    counts = compute_class_counts(y_train, num_classes=num_classes).astype(np.float64)
    effective_num = 1.0 - np.power(beta, counts)
    raw_weights = (1.0 - beta) / effective_num
    normalized = raw_weights / raw_weights.mean()
    return torch.tensor(normalized, dtype=torch.float32)


def compute_inverse_power_weights(
    y_train: NDArray[np.int64],
    *,
    alpha: float = 0.5,
    num_classes: int = NUM_CLASSES,
) -> Tensor:
    """Compute smoothed inverse-frequency weights (N / n_c)^alpha normalized to mean 1.0."""
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must lie in (0, 1], got {alpha}.")

    counts = compute_class_counts(y_train, num_classes=num_classes).astype(np.float64)
    raw_weights = np.power(float(counts.sum()) / counts, alpha)
    normalized = raw_weights / raw_weights.mean()
    return torch.tensor(normalized, dtype=torch.float32)


class MultiClassFocalLoss(nn.Module):
    """Multi-class Focal Loss with optional train-only per-class alpha weights."""

    alpha: Tensor | None

    def __init__(
        self,
        *,
        gamma: float = 2.0,
        alpha: Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        if gamma < 0.0:
            raise ValueError(f"gamma must be >= 0.0, got {gamma}.")
        if not (0.0 <= label_smoothing < 1.0):
            raise ValueError(f"label_smoothing must be in [0.0, 1.0), got {label_smoothing}.")

        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        if alpha is not None:
            alpha_t = alpha.detach().to(dtype=torch.float32).clone()
            if alpha_t.ndim != 1 or not torch.isfinite(alpha_t).all() or bool((alpha_t <= 0).any()):
                raise ValueError("alpha must be a 1D positive finite tensor.")
            self.register_buffer("alpha", alpha_t)
        else:
            self.register_buffer("alpha", None)

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Compute mean multi-class focal loss over a batch of logits (B, C) and int64 targets (B,)."""
        if logits.ndim != 2:
            raise ValueError(f"Expected 2D logits of shape (B, C), got {tuple(logits.shape)}.")
        if targets.ndim != 1 or targets.shape[0] != logits.shape[0]:
            raise ValueError(f"Expected 1D targets of shape ({logits.shape[0]},), got {tuple(targets.shape)}.")

        log_probs = F.log_softmax(logits, dim=1)
        probs = log_probs.exp()
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-7, max=1.0)
        modulating = torch.pow(1.0 - pt, self.gamma)

        ce_per_sample = F.cross_entropy(
            logits,
            targets,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        loss = modulating * ce_per_sample
        if self.alpha is not None:
            class_alpha = self.alpha.to(device=logits.device, dtype=logits.dtype)[targets]
            loss = class_alpha * loss
        return loss.mean()


def build_weighted_random_sampler(
    y_train: NDArray[np.int64],
    *,
    power: float = 0.5,
    num_samples: int | None = None,
    num_classes: int = NUM_CLASSES,
    seed: int = DEFAULT_SEED,
) -> WeightedRandomSampler:
    """Build a train-only WeightedRandomSampler with smoothed class sampling rate p_c proportional to n_c^power.

    Because class c has n_c samples, assigning per-sample weight w_i = n_c^(power - 1) yields
    total class sampling probability proportional to n_c * n_c^(power - 1) = n_c^power.
    """
    if not (0.0 <= power <= 1.0):
        raise ValueError(f"power must lie in [0.0, 1.0], got {power}.")

    labels = np.asarray(y_train, dtype=np.int64)
    counts = compute_class_counts(labels, num_classes=num_classes).astype(np.float64)
    per_class_sample_weight = np.power(counts, power - 1.0)
    sample_weights = per_class_sample_weight[labels]

    total_draws = len(labels) if num_samples is None else int(num_samples)
    if total_draws < 1:
        raise ValueError(f"num_samples must be >= 1, got {total_draws}.")

    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return WeightedRandomSampler(
        weights=sample_weights.tolist(),
        num_samples=total_draws,
        replacement=True,
        generator=generator,
    )


def build_criterion_and_sampler(
    strategy: ImbalanceStrategy,
    y_train: NDArray[np.int64],
    *,
    effective_beta: float = 0.999,
    focal_gamma: float = 2.0,
    sampler_power: float = 0.5,
    label_smoothing: float = 0.0,
    seed: int = DEFAULT_SEED,
    num_classes: int = NUM_CLASSES,
) -> tuple[nn.Module, WeightedRandomSampler | None]:
    """Construct the matching loss criterion and optional train sampler strictly from y_train."""
    if strategy not in VALID_IMBALANCE_STRATEGIES:
        raise ValueError(f"Expected strategy in {VALID_IMBALANCE_STRATEGIES}, got {strategy!r}.")

    if strategy == "unweighted_ce":
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing), None

    if strategy == "effective_num_ce":
        weights = compute_effective_number_weights(y_train, beta=effective_beta, num_classes=num_classes)
        return nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing), None

    if strategy == "focal_loss":
        alpha = compute_effective_number_weights(y_train, beta=effective_beta, num_classes=num_classes)
        return MultiClassFocalLoss(gamma=focal_gamma, alpha=alpha, label_smoothing=label_smoothing), None

    # WeightedRandomSampler handles class balance at sampling level; pair with unweighted CE.
    sampler = build_weighted_random_sampler(
        y_train,
        power=sampler_power,
        num_classes=num_classes,
        seed=seed,
    )
    return nn.CrossEntropyLoss(label_smoothing=label_smoothing), sampler

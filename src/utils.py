"""Reproducibility seeding, relative path resolution, and JSON serialization helpers."""

import json
import logging
import os
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from src.config import DEFAULT_SEED, PROJECT_ROOT


def seed_everything(seed: int = DEFAULT_SEED, deterministic: bool = True) -> int:
    """Fix PRNG states across Python, NumPy, and PyTorch for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
    except ImportError:
        return seed

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic

    return seed


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_project_path(relative_path: str | Path) -> Path:
    """Resolve a strictly relative path against PROJECT_ROOT and block traversal."""
    candidate = Path(relative_path)
    if candidate.is_absolute():
        raise ValueError(
            f"Expected a path relative to project root, got: {candidate}")

    resolved = (PROJECT_ROOT / candidate).resolve()
    try:
        resolved.relative_to(PROJECT_ROOT)
    except ValueError as exc:
        raise ValueError(
            f"Path escapes project root: {relative_path}") from exc
    return resolved


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Configure a stream logger without attaching duplicate handlers on reload."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    for handler in logger.handlers:
        handler.setLevel(level)
    logger.propagate = False
    return logger


def save_json(data: Mapping[str, Any], path: Path) -> Path:
    """Write a mapping to UTF-8 JSON with deterministic key ordering."""
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(dict(data), handle, indent=2,
                  sort_keys=True, ensure_ascii=False)
        handle.write("\n")
    return path


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON object from disk and validate its top-level type."""
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected top-level JSON object in {path}")
    return payload

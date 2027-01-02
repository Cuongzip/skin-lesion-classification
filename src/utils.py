"""Reproducibility seeding, relative path resolution, and JSON serialization helpers."""

from __future__ import annotations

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
    """Create a directory and any missing parent directories, then return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def is_link_or_junction(path: Path) -> bool:
    """Return True when path is a symbolic link or Windows directory junction."""
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    return bool(callable(is_junction) and is_junction())


def _read_single_line_text(path: Path) -> str | None:
    if not path.is_file() or is_link_or_junction(path):
        return None
    try:
        text = path.read_text(encoding="utf-8-sig").strip()
    except OSError:
        return None
    if not text or "\n" in text or "\r" in text or "\x00" in text:
        return None
    return text


def _resolve_linked_path(base_dir: Path, raw_target: str) -> Path | None:
    if not raw_target or "\x00" in raw_target:
        return None
    candidate = Path(raw_target)
    return (candidate if candidate.is_absolute() else (base_dir / candidate)).resolve()


def resolve_trusted_worktree_raw_dir(root: Path = PROJECT_ROOT) -> tuple[Path, Path] | None:
    """Verify a linked Git worktree's data/raw link points strictly to its main repo data/raw.

    Requires bidirectional .git/worktrees/<name> ownership and non-link data/raw on the main repo.
    Returns (logical_raw_dir, resolved_main_raw_dir) or None when unverified.
    """
    resolved_root = root.resolve()
    dotgit = resolved_root / ".git"
    gitdir_line = _read_single_line_text(dotgit)
    if gitdir_line is None or not gitdir_line.startswith("gitdir:"):
        return None

    worktree_gitdir_raw = gitdir_line[len("gitdir:") :].strip()
    worktree_gitdir = _resolve_linked_path(resolved_root, worktree_gitdir_raw)
    if worktree_gitdir is None or not worktree_gitdir.is_dir() or is_link_or_junction(worktree_gitdir):
        return None

    commondir_raw = _read_single_line_text(worktree_gitdir / "commondir")
    if commondir_raw is None:
        return None
    common_gitdir = _resolve_linked_path(worktree_gitdir, commondir_raw)
    if (
        common_gitdir is None
        or common_gitdir.name != ".git"
        or not common_gitdir.is_dir()
        or is_link_or_junction(common_gitdir)
    ):
        return None

    if worktree_gitdir.parent != (common_gitdir / "worktrees").resolve():
        return None

    backlink_raw = _read_single_line_text(worktree_gitdir / "gitdir")
    if backlink_raw is None:
        return None
    backlink_path = _resolve_linked_path(worktree_gitdir, backlink_raw)
    if backlink_path is None or backlink_path != dotgit.resolve():
        return None

    main_repo_root = common_gitdir.parent
    if main_repo_root == resolved_root:
        return None

    wt_data_dir = resolved_root / "data"
    wt_raw_dir = wt_data_dir / "raw"
    if not wt_data_dir.is_dir() or is_link_or_junction(wt_data_dir):
        return None
    if not wt_raw_dir.exists() or not is_link_or_junction(wt_raw_dir):
        return None

    main_data_dir = main_repo_root / "data"
    main_raw_dir = main_data_dir / "raw"
    if not main_data_dir.is_dir() or is_link_or_junction(main_data_dir):
        return None
    if not main_raw_dir.is_dir() or is_link_or_junction(main_raw_dir):
        return None

    resolved_main_raw = main_raw_dir.resolve()
    if wt_raw_dir.resolve() != resolved_main_raw:
        return None
    return wt_raw_dir, resolved_main_raw


def is_trusted_worktree_raw_link(path: Path, root: Path = PROJECT_ROOT) -> bool:
    """Return True only when path is the verified data/raw link of a linked Git worktree."""
    if not is_link_or_junction(path):
        return False
    trusted = resolve_trusted_worktree_raw_dir(root)
    if trusted is None:
        return False
    logical_raw, resolved_main_raw = trusted
    return (
        path.parent.resolve() == logical_raw.parent.resolve()
        and path.name == "raw"
        and path.resolve() == resolved_main_raw
    )


def format_logical_relative_path(path: Path, root: Path = PROJECT_ROOT) -> str | None:
    """Return root-relative POSIX path, honoring only a verified worktree data/raw link."""
    resolved_root = root.resolve()
    resolved_path = path.resolve()
    try:
        return resolved_path.relative_to(resolved_root).as_posix()
    except ValueError:
        pass

    trusted = resolve_trusted_worktree_raw_dir(resolved_root)
    if trusted is None or ".." in path.parts:
        return None
    logical_raw, resolved_main_raw = trusted

    # Accept resolved paths only when strictly inside the verified main repo data/raw target.
    try:
        sub_rel = resolved_path.relative_to(resolved_main_raw)
    except ValueError:
        return None

    logical_candidate = path if path.is_absolute() else (resolved_root / path)
    if logical_candidate.is_relative_to(logical_raw):
        try:
            lex_sub = logical_candidate.relative_to(logical_raw)
        except ValueError:
            return None
        return (Path("data") / "raw" / lex_sub).as_posix()

    if resolved_path == resolved_main_raw:
        return "data/raw"
    return (Path("data") / "raw" / sub_rel).as_posix()


def resolve_relative_path(relative_path: str | Path, root: Path = PROJECT_ROOT) -> Path:
    """Resolve a strictly relative path inside root and block directory traversal."""
    if isinstance(relative_path, str) and not relative_path.strip():
        raise ValueError("Expected a non-empty relative path.")

    candidate = Path(relative_path)
    if candidate.is_absolute() or candidate.drive or candidate.root:
        raise ValueError(f"Expected a path relative to {root}, got: {candidate}")

    resolved_root = root.resolve()
    resolved = (resolved_root / candidate).resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"Path escapes root directory {resolved_root}: {relative_path}") from exc
    return resolved


def resolve_project_path(relative_path: str | Path) -> Path:
    """Resolve a strictly relative path against PROJECT_ROOT, allowing only verified worktree data/raw."""
    raw_text = str(relative_path)
    if not raw_text.strip() or "\x00" in raw_text:
        raise ValueError("Expected a non-empty relative path.")
    candidate = Path(relative_path)
    if candidate.is_absolute() or candidate.drive or candidate.root:
        raise ValueError(f"Expected a path relative to {PROJECT_ROOT}, got: {candidate}")
    if ".." in candidate.parts:
        raise ValueError(f"Path escapes root directory {PROJECT_ROOT.resolve()}: {relative_path}")
    try:
        return resolve_relative_path(relative_path, root=PROJECT_ROOT)
    except ValueError:
        if len(candidate.parts) < 2 or candidate.parts[:2] != ("data", "raw"):
            raise

        trusted = resolve_trusted_worktree_raw_dir(PROJECT_ROOT)
        if trusted is None:
            raise
        logical_raw, resolved_main_raw = trusted
        resolved_target = (PROJECT_ROOT.resolve() / candidate).resolve()
        try:
            resolved_target.relative_to(resolved_main_raw)
        except ValueError as nested_exc:
            raise ValueError(f"Path escapes root directory {PROJECT_ROOT.resolve()}: {relative_path}") from nested_exc
        return logical_raw.joinpath(*candidate.parts[2:])


def format_display_path(path: Path | None, root: Path = PROJECT_ROOT) -> str:
    """Format a path as root-relative POSIX text to avoid leaking host paths in reports."""
    if path is None:
        return ""
    rel = format_logical_relative_path(path, root=root)
    if rel is not None:
        return rel
    return path.name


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
    for existing_handler in logger.handlers:
        existing_handler.setLevel(level)
    logger.propagate = False
    return logger


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_json(data: Mapping[str, Any], path: Path) -> Path:
    """Write a mapping to UTF-8 JSON with deterministic key ordering."""
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            dict(data),
            handle,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            default=_json_default,
        )
        handle.write("\n")
    return path


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON object from disk and validate its top-level type."""
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected top-level JSON object in {path}")
    return payload

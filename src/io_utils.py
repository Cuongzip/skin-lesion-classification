"""Shared atomic CSV and JSON persistence helpers."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils import ensure_dir


def sanitize_json_value(value: Any) -> Any:
    """Recursively convert NumPy/Path objects and non-finite floats into strict JSON values."""
    if isinstance(value, Mapping):
        return {str(k): sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_value(v) for v in value]
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        scalar = float(value)
        return scalar if math.isfinite(scalar) else None
    return value


def save_json_atomically(
    payload: Mapping[str, Any],
    output_path: Path,
    *,
    sanitize: bool = True,
    sort_keys: bool = True,
    ensure_ascii: bool = False,
    allow_nan: bool = False,
    trailing_newline: bool = True,
    suffix: str = ".tmp",
) -> Path:
    """Write a JSON mapping atomically via a same-directory temporary file and os.replace."""
    target = Path(output_path)
    ensure_dir(target.parent)
    data = sanitize_json_value(payload) if sanitize else payload
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=suffix,
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(
                data,
                handle,
                indent=2,
                sort_keys=sort_keys,
                ensure_ascii=ensure_ascii,
                allow_nan=allow_nan,
            )
            if trailing_newline:
                handle.write("\n")
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def save_csv_atomically(
    df: pd.DataFrame,
    output_path: Path,
    *,
    suffix: str = ".tmp",
) -> Path:
    """Write a DataFrame to UTF-8 CSV without index atomically via os.replace."""
    target = Path(output_path)
    ensure_dir(target.parent)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=suffix,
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

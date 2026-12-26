"""Compact interactive case thumbnail strip backed by Streamlit Custom Components v2."""

from __future__ import annotations

import base64
import io
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import numpy as np
import streamlit as st
from numpy.typing import NDArray
from PIL import Image, ImageOps

_ASSET_DIR: Final[Path] = Path(__file__).resolve().parent
_STRIP_HTML: Final[str] = (_ASSET_DIR / "strip.html").read_text(encoding="utf-8")
_STRIP_CSS: Final[str] = (_ASSET_DIR / "strip.css").read_text(encoding="utf-8")
_STRIP_JS: Final[str] = (_ASSET_DIR / "strip.js").read_text(encoding="utf-8")

_COMPONENT_NAME: Final[str] = "ml13_case_thumbnail_strip"
_REGISTERED_STRIP: Any = None


def is_ccv2_available() -> bool:
    """Return True when the current Streamlit runtime exposes Custom Components v2."""
    components_mod = getattr(st, "components", None)
    v2_mod = getattr(components_mod, "v2", None)
    return callable(getattr(v2_mod, "component", None))


def _get_or_register_strip() -> Any:
    """Register the inline CCv2 thumbnail strip once per process."""
    global _REGISTERED_STRIP
    if not is_ccv2_available():
        return None
    if _REGISTERED_STRIP is None:
        v2_mod = st.components.v2
        _REGISTERED_STRIP = v2_mod.component(
            _COMPONENT_NAME,
            html=_STRIP_HTML,
            css=_STRIP_CSS,
            js=_STRIP_JS,
            isolate_styles=True,
        )
    return _REGISTERED_STRIP


def encode_thumbnail_data_uri(image_rgb: NDArray[np.uint8], *, size: int = 104) -> str:
    """Encode a square RGB thumbnail into a compact JPEG data URI for fast strip rendering."""
    pil_img = ImageOps.fit(
        Image.fromarray(np.ascontiguousarray(image_rgb, dtype=np.uint8), mode="RGB"),
        (size, size),
        method=Image.Resampling.BILINEAR,
    )
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=86, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def mount_case_strip(
    payload: dict[str, Any],
    *,
    key: str,
    on_select_change: Callable[[], None] | None = None,
) -> Any | None:
    """Mount the CCv2 case thumbnail strip when available; return None for native fallback."""
    strip = _get_or_register_strip()
    if strip is None:
        return None
    callback = on_select_change if on_select_change is not None else (lambda: None)
    return strip(
        data=payload,
        key=key,
        width="stretch",
        on_select_change=callback,
    )


__all__ = [
    "encode_thumbnail_data_uri",
    "is_ccv2_available",
    "mount_case_strip",
]

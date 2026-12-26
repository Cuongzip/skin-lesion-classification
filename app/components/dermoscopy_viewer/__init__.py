"""Interactive dermoscopy compare/pan/zoom viewer backed by Streamlit Custom Components v2."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Final

import numpy as np
import streamlit as st
from numpy.typing import NDArray
from PIL import Image

_ASSET_DIR: Final[Path] = Path(__file__).resolve().parent
_VIEWER_HTML: Final[str] = (_ASSET_DIR / "viewer.html").read_text(encoding="utf-8")
_VIEWER_CSS: Final[str] = (_ASSET_DIR / "viewer.css").read_text(encoding="utf-8")
_VIEWER_JS: Final[str] = (_ASSET_DIR / "viewer.js").read_text(encoding="utf-8")

_COMPONENT_NAME: Final[str] = "ml13_dermoscopy_viewer"
_MAX_DISPLAY_EDGE: Final[int] = 1024
_REGISTERED_VIEWER: Any = None


def is_ccv2_available() -> bool:
    """Return True when the current Streamlit runtime exposes Custom Components v2."""
    components_mod = getattr(st, "components", None)
    v2_mod = getattr(components_mod, "v2", None)
    return callable(getattr(v2_mod, "component", None))


def _get_or_register_viewer() -> Any:
    """Register the inline CCv2 viewer once per process when CCv2 is available."""
    global _REGISTERED_VIEWER
    if not is_ccv2_available():
        return None
    if _REGISTERED_VIEWER is None:
        v2_mod = st.components.v2
        _REGISTERED_VIEWER = v2_mod.component(
            _COMPONENT_NAME,
            html=_VIEWER_HTML,
            css=_VIEWER_CSS,
            js=_VIEWER_JS,
            isolate_styles=True,
        )
    return _REGISTERED_VIEWER


def encode_rgb_to_data_uri(image_rgb: NDArray[np.uint8], *, max_edge: int = _MAX_DISPLAY_EDGE) -> str:
    """Encode a uint8 RGB array into a local PNG data URI, downscaling oversized uploads for display."""
    pil_img = Image.fromarray(np.ascontiguousarray(image_rgb, dtype=np.uint8), mode="RGB")
    if max(pil_img.size) > max_edge:
        pil_img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def mount_dermoscopy_viewer(
    payload: dict[str, Any],
    *,
    key: str,
) -> bool:
    """Mount the CCv2 viewer when available; return False so callers can render the native fallback."""
    viewer = _get_or_register_viewer()
    if viewer is None:
        return False
    viewer(data=payload, key=key, width="stretch")
    return True


__all__ = [
    "encode_rgb_to_data_uri",
    "is_ccv2_available",
    "mount_dermoscopy_viewer",
]

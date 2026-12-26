"""Interactive neutral 5x2 case library grid backed by Streamlit Custom Components v2."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import streamlit as st

_ASSET_DIR: Final[Path] = Path(__file__).resolve().parent
_LIBRARY_HTML: Final[str] = (_ASSET_DIR / "library.html").read_text(encoding="utf-8")
_LIBRARY_CSS: Final[str] = (_ASSET_DIR / "library.css").read_text(encoding="utf-8")
_LIBRARY_JS: Final[str] = (_ASSET_DIR / "library.js").read_text(encoding="utf-8")

_COMPONENT_NAME: Final[str] = "ml13_case_library_grid"
_REGISTERED_LIBRARY: Any = None


def is_ccv2_available() -> bool:
    """Return True when the current Streamlit runtime exposes Custom Components v2."""
    components_mod = getattr(st, "components", None)
    v2_mod = getattr(components_mod, "v2", None)
    return callable(getattr(v2_mod, "component", None))


def _get_or_register_library() -> Any:
    """Register the inline CCv2 library grid once per process."""
    global _REGISTERED_LIBRARY
    if not is_ccv2_available():
        return None
    if _REGISTERED_LIBRARY is None:
        v2_mod = st.components.v2
        _REGISTERED_LIBRARY = v2_mod.component(
            _COMPONENT_NAME,
            html=_LIBRARY_HTML,
            css=_LIBRARY_CSS,
            js=_LIBRARY_JS,
            isolate_styles=True,
        )
    return _REGISTERED_LIBRARY


def mount_case_library(
    payload: dict[str, Any],
    *,
    key: str,
    on_select_change: Callable[[], None] | None = None,
) -> Any | None:
    """Mount the CCv2 case library grid when available; return None for native fallback."""
    lib = _get_or_register_library()
    if lib is None:
        return None
    callback = on_select_change if on_select_change is not None else (lambda: None)
    return lib(
        data=payload,
        key=key,
        width="stretch",
        on_select_change=callback,
    )


__all__ = [
    "is_ccv2_available",
    "mount_case_library",
]

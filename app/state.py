"""Session state management, case switching, metadata resolution, and isolated caches."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
import pandas as pd
import streamlit as st
from numpy.typing import NDArray

from app.components import case_strip
from app.ui.styles import SEX_CLEAN_LABELS, SITE_CLEAN_LABELS, neutral_case_label, supports_kwarg

if TYPE_CHECKING:
    from src.app_inference import LoadedScreeningBundle, ScreeningPrediction

DEFAULT_CURATED_CASE_ID: Final[str] = "case_02_mel_borderline_rescued"
MAX_SESSION_CACHE_ENTRIES: Final[int] = 16
MAX_UPLOAD_CACHE_ENTRIES: Final[int] = 4


@st.cache_resource(show_spinner="Đang nạp bộ mô hình sàng lọc, hiệu chỉnh T*, OOD và Mini U-Net...")
def get_cached_bundle() -> LoadedScreeningBundle:
    """Load and cache the screening bundle once per server process."""
    import src.app_inference as app_inference

    return app_inference.load_screening_bundle()


@st.cache_data(max_entries=64, show_spinner=False)
def get_cached_thumbnail_uri(image_path_str: str, mtime_ns: int, size: int = 108) -> str | None:
    """Cache small square JPEG thumbnails so reruns never re-read or re-encode sample cards."""
    import src.app_inference as app_inference

    _ = mtime_ns
    try:
        rgb = app_inference.load_rgb_image(Path(image_path_str))
    except Exception:
        return None
    return case_strip.encode_thumbnail_data_uri(rgb, size=size)


def load_sample_cases_safe() -> dict[str, Any] | None:
    """Load curated sample cases metadata or return None when the manifest is absent."""
    import src.app_inference as app_inference

    try:
        return app_inference.load_sample_cases()
    except FileNotFoundError:
        return None


def reverse_lookup(mapping: dict[str, str | None], raw_value: str | None) -> str:
    """Map a canonical metadata value back to its Vietnamese display label."""
    for display_label, canonical in mapping.items():
        if canonical == raw_value:
            return display_label
    return next(iter(mapping.keys()))


def validate_canonical_meta(value: str | None, allowed_map: dict[str, str | None]) -> str | None:
    """Keep only canonical metadata values recognized by the inference contract."""
    allowed = set(allowed_map.values())
    return value if value in allowed else None


def format_metadata_value_vi(raw_value: Any, mapping: dict[str, str | None]) -> str:
    """Format an optional sex or anatomical site value in Vietnamese."""
    if raw_value is None:
        return "Không rõ"
    text = str(raw_value).strip()
    if not text or text.lower() in {"unknown", "none", "nan"}:
        return "Không rõ"
    return reverse_lookup(mapping, text)


def format_age_vi(raw_age: Any, *, median_age: float | None = None) -> str:
    """Format patient age or note the training median fallback when missing."""
    if raw_age is None:
        return f"Không rõ (trung vị {median_age:.0f} tuổi)" if median_age is not None else "Không rõ"
    try:
        age_num = float(raw_age)
    except (TypeError, ValueError):
        return f"Không rõ (trung vị {median_age:.0f} tuổi)" if median_age is not None else "Không rõ"
    if pd.isna(age_num):
        return f"Không rõ (trung vị {median_age:.0f} tuổi)" if median_age is not None else "Không rõ"
    return f"{age_num:.0f} tuổi"


def format_inline_metadata(
    *,
    age: Any,
    sex: Any,
    site: Any,
    omitted: bool = False,
    include_empty_placeholder: bool = True,
) -> str:
    """Build a compact comma-separated clinical metadata summary for context bars."""
    if omitted:
        return "Bỏ trống thông tin lâm sàng"
    parts: list[str] = []
    if age is not None and not pd.isna(age):
        with contextlib.suppress(TypeError, ValueError):
            parts.append(f"{float(age):.0f} tuổi")
    sex_vi = format_metadata_value_vi(sex, SEX_CLEAN_LABELS)
    if sex_vi != "Không rõ":
        parts.append(sex_vi)
    site_vi = format_metadata_value_vi(site, SITE_CLEAN_LABELS)
    if site_vi != "Không rõ":
        parts.append(site_vi)
    if parts:
        return ", ".join(parts)
    return "Chưa nhập thông tin lâm sàng" if include_empty_placeholder else ""


def build_available_curated_cases(payload: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Return curated cases that have an existing image on disk, enriched with neutral display metadata."""
    import src.app_inference as app_inference

    if payload is None:
        return []
    available: list[dict[str, Any]] = []
    raw_cases: list[dict[str, Any]] = list(payload.get("cases", []))
    for idx, entry in enumerate(raw_cases, start=1):
        img_path = app_inference.resolve_sample_case_image_path(entry)
        if not img_path.is_file():
            continue
        available.append(
            {
                "slot": idx,
                "neutral_label": neutral_case_label(idx),
                "case_id": str(entry["case_id"]),
                "image_path": img_path,
                "entry": entry,
            }
        )
    return available


def choose_default_case_id(available_cases: list[dict[str, Any]]) -> str | None:
    """Select Ca 02 when its image exists, otherwise the first available curated case."""
    for item in available_cases:
        if item["case_id"] == DEFAULT_CURATED_CASE_ID:
            return str(item["case_id"])
    if available_cases:
        return str(available_cases[0]["case_id"])
    return None


def ensure_session_defaults(
    bundle: LoadedScreeningBundle | None,
    available_cases: list[dict[str, Any]],
) -> None:
    """Initialize all per-session state keys and recover cleanly if a selected case disappears."""
    default_case_id = choose_default_case_id(available_cases)
    if "input_mode" not in st.session_state:
        st.session_state["input_mode"] = "case" if default_case_id is not None else "upload"
    if "selected_case_id" not in st.session_state:
        st.session_state["selected_case_id"] = default_case_id
    elif st.session_state["selected_case_id"] is not None:
        valid_ids = {item["case_id"] for item in available_cases}
        if st.session_state["selected_case_id"] not in valid_ids:
            st.session_state["selected_case_id"] = default_case_id
            if st.session_state["input_mode"] == "case" and default_case_id is None:
                st.session_state["input_mode"] = "upload"

    st.session_state.setdefault("active_panel", None)
    st.session_state.setdefault("prediction_cache", {})
    st.session_state.setdefault("prediction_errors", {})
    st.session_state.setdefault("upload_prediction_cache", {})
    st.session_state.setdefault("upload_prediction_errors", {})
    st.session_state.setdefault("viewer_payload_cache", {})
    st.session_state.setdefault("upload_viewer_payload_cache", {})
    st.session_state.setdefault("case_metadata_overrides", {})
    st.session_state.setdefault("meta_edit_nonce", 0)
    st.session_state.setdefault("upload_nonce", 0)
    st.session_state.setdefault("upload_state", None)
    st.session_state.setdefault("upload_error", None)
    st.session_state.setdefault("last_uploader_had_file", False)
    st.session_state.setdefault("input_switch_seq", 0)
    st.session_state.setdefault("last_strip_select_event_id", "")
    st.session_state.setdefault("last_library_select_event_id", "")
    st.session_state.setdefault("library_selection_pending_rerun", False)
    st.session_state.setdefault("strip_scroll_nonce", 0)

    if "analysis_config" not in st.session_state:
        st.session_state["analysis_config"] = {
            "use_tta": bundle.default_use_tta if bundle is not None else True,
            "use_mini_unet_roi": False,
            "gradcam_target_idx": None,
            "omit_all_meta": False,
        }
    elif bundle is not None and bundle.mini_unet is None:
        st.session_state["analysis_config"]["use_mini_unet_roi"] = False


def purge_upload_cache(fingerprint: str | None = None) -> None:
    """Remove upload-only cached predictions, viewer payloads, and errors without disturbing curated caches."""
    up_cache: dict[tuple[Any, ...], ScreeningPrediction] = st.session_state.get("upload_prediction_cache", {})
    up_errors: dict[tuple[Any, ...], str] = st.session_state.get("upload_prediction_errors", {})
    up_viewer: dict[str, dict[str, Any]] = st.session_state.get("upload_viewer_payload_cache", {})
    if fingerprint is None:
        up_cache.clear()
        up_errors.clear()
        up_viewer.clear()
        return
    target_source = f"upload:{fingerprint}"
    for key in [k for k in up_cache if k and k[0] == target_source]:
        del up_cache[key]
    for key in [k for k in up_errors if k and k[0] == target_source]:
        del up_errors[key]
    for vkey in [k for k, v in up_viewer.items() if v.get("_sourceFingerprint") == target_source]:
        del up_viewer[vkey]


def extract_case_reference_metadata(case_entry: dict[str, Any]) -> dict[str, Any]:
    """Extract normalized reference clinical metadata from a curated sample entry."""
    import src.app_inference as app_inference

    meta = case_entry.get("metadata", {})
    raw_age = meta.get("age_approx")
    age_val: float | None = None
    if raw_age is not None and not pd.isna(raw_age):
        with contextlib.suppress(TypeError, ValueError):
            age_val = float(raw_age)
    return {
        "age_approx": age_val,
        "sex": validate_canonical_meta(meta.get("sex"), app_inference.SEX_DISPLAY_TO_VALUE),
        "anatom_site_general": validate_canonical_meta(
            meta.get("anatom_site_general"),
            app_inference.SITE_DISPLAY_TO_VALUE,
        ),
    }


def resolve_case_metadata(case_id: str, case_entry: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Return effective metadata, reference metadata, and override flag for a curated case."""
    ref_meta = extract_case_reference_metadata(case_entry)
    overrides: dict[str, dict[str, Any]] = st.session_state.get("case_metadata_overrides", {})
    if case_id in overrides:
        eff_meta = dict(overrides[case_id])
        return eff_meta, ref_meta, eff_meta != ref_meta
    return dict(ref_meta), ref_meta, False


def bump_input_switch_seq() -> None:
    """Increment the input switch counter so disclosure toggles reset on new inputs."""
    st.session_state["input_switch_seq"] = int(st.session_state.get("input_switch_seq", 0)) + 1


def _clear_active_panel() -> None:
    """Dismiss the currently open modal or side-drawer panel."""
    st.session_state["active_panel"] = None


def switch_to_case(case_id: str) -> None:
    """Activate a curated sample case and dismiss any open panel."""
    st.session_state["input_mode"] = "case"
    st.session_state["selected_case_id"] = case_id
    st.session_state["active_panel"] = None
    bump_input_switch_seq()


def switch_to_ood() -> None:
    """Activate the bundled OOD demonstration sample and dismiss any open panel."""
    st.session_state["input_mode"] = "ood"
    st.session_state["active_panel"] = None
    bump_input_switch_seq()


def switch_to_upload(*, clear_existing: bool = False) -> None:
    """Switch to upload mode and optionally purge the previous private upload from memory."""
    st.session_state["input_mode"] = "upload"
    st.session_state["active_panel"] = None
    bump_input_switch_seq()
    if clear_existing:
        existing = st.session_state.get("upload_state")
        old_fp = str(existing["fingerprint"]) if isinstance(existing, dict) and existing.get("fingerprint") else None
        purge_upload_cache(old_fp)
        st.session_state["upload_state"] = None
        st.session_state["upload_error"] = None
        st.session_state["last_uploader_had_file"] = False
        st.session_state["upload_nonce"] = int(st.session_state.get("upload_nonce", 0)) + 1


def clear_upload_and_return_to_case(available_cases: list[dict[str, Any]]) -> None:
    """Purge all uploaded image state/caches and return to the active curated sample when available."""
    existing = st.session_state.get("upload_state")
    old_fp = str(existing["fingerprint"]) if isinstance(existing, dict) and existing.get("fingerprint") else None
    purge_upload_cache(old_fp)
    st.session_state["upload_state"] = None
    st.session_state["upload_error"] = None
    st.session_state["last_uploader_had_file"] = False
    st.session_state["upload_nonce"] = int(st.session_state.get("upload_nonce", 0)) + 1
    valid_ids = {str(item["case_id"]) for item in available_cases}
    saved_id = st.session_state.get("selected_case_id")
    target_id = str(saved_id) if saved_id in valid_ids else choose_default_case_id(available_cases)
    if target_id is not None:
        switch_to_case(target_id)
    else:
        st.session_state["input_mode"] = "upload"
        st.session_state["active_panel"] = None
        bump_input_switch_seq()


def invoke_in_dialog(
    title: str,
    body_fn: Callable[[], None],
    *,
    width: Literal["small", "medium", "large"] = "small",
    side_drawer: bool = False,
) -> bool:
    """Open a native st.dialog or side drawer when available; return False for inline fallback."""
    dialog_fn = getattr(st, "dialog", None)
    if not callable(dialog_fn):
        return False
    kwargs: dict[str, Any] = {"width": width}
    if side_drawer and supports_kwarg(dialog_fn, "position"):
        kwargs["position"] = "right"
    if supports_kwarg(dialog_fn, "on_dismiss"):
        kwargs["on_dismiss"] = _clear_active_panel
    decorated: Callable[[], None] = dialog_fn(title, **kwargs)(body_fn)
    decorated()
    return True


def lookup_cached_prediction(cache_key: tuple[Any, ...]) -> tuple[bool, ScreeningPrediction | None, str | None]:
    """Look up a prediction or error in the isolated curated or upload session cache."""
    is_upload = bool(cache_key and str(cache_key[0]).startswith("upload:"))
    cache_name = "upload_prediction_cache" if is_upload else "prediction_cache"
    error_name = "upload_prediction_errors" if is_upload else "prediction_errors"
    cache: dict[tuple[Any, ...], ScreeningPrediction] = st.session_state[cache_name]
    errors: dict[tuple[Any, ...], str] = st.session_state[error_name]
    if cache_key in cache:
        errors.pop(cache_key, None)
        return True, cache[cache_key], None
    if cache_key in errors:
        return True, None, errors[cache_key]
    return False, None, None


def compute_and_cache_prediction(
    bundle: LoadedScreeningBundle,
    *,
    cache_key: tuple[Any, ...],
    image_rgb: NDArray[np.uint8],
    age_input: float | None,
    sex_input: str | None,
    site_input: str | None,
    analysis_config: dict[str, Any],
) -> tuple[ScreeningPrediction | None, str | None]:
    """Compute prediction once and store in isolated session cache (upload vs curated)."""
    import src.app_inference as app_inference

    is_upload = bool(cache_key and str(cache_key[0]).startswith("upload:"))
    cache_name = "upload_prediction_cache" if is_upload else "prediction_cache"
    error_name = "upload_prediction_errors" if is_upload else "prediction_errors"
    max_entries = MAX_UPLOAD_CACHE_ENTRIES if is_upload else MAX_SESSION_CACHE_ENTRIES

    cache: dict[tuple[Any, ...], ScreeningPrediction] = st.session_state[cache_name]
    errors: dict[tuple[Any, ...], str] = st.session_state[error_name]

    try:
        prediction = app_inference.predict_single_image(
            bundle,
            image_rgb,
            age_approx=age_input,
            sex=sex_input,
            anatom_site_general=site_input,
            use_tta=bool(analysis_config["use_tta"]),
            use_mini_unet_roi=bool(analysis_config["use_mini_unet_roi"]),
            gradcam_target_class=analysis_config["gradcam_target_idx"],
        )
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        errors[cache_key] = err_msg
        return None, err_msg

    while len(cache) >= max_entries:
        del cache[next(iter(cache))]
    cache[cache_key] = prediction
    errors.pop(cache_key, None)
    return prediction, None

"""Streamlit dermoscopy screening workstation for ISIC 2019."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import html
import inspect
import io
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import pandas as pd
import streamlit as st
from numpy.typing import NDArray
from PIL import Image, ImageOps, UnidentifiedImageError

# Anchor imports to repository root using relative path resolution only.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.case_library import mount_case_library  # noqa: E402
from app.components.case_strip import (  # noqa: E402
    encode_thumbnail_data_uri,
    mount_case_strip,
)
from app.components.dermoscopy_viewer import (  # noqa: E402
    encode_rgb_to_data_uri,
    is_ccv2_available,
    mount_dermoscopy_viewer,
)
from src.app_inference import (  # noqa: E402
    CLASS_LABELS_VI,
    CLINICAL_DISCLAIMER_VI,
    DEFAULT_OOD_SAMPLE_IMAGE_PATH,
    SEX_DISPLAY_TO_VALUE,
    SITE_DISPLAY_TO_VALUE,
    LoadedScreeningBundle,
    ScreeningPrediction,
    build_probability_bar_figure,
    draw_mask_contour_overlay,
    load_rgb_image,
    load_sample_cases,
    load_screening_bundle,
    predict_single_image,
    resolve_sample_case_image_path,
)
from src.config import CLASS_NAMES, CLASS_TO_IDX, REFERRAL_CLASSES  # noqa: E402
from src.evaluation.ood import OOD_WARNING_MESSAGE, UNCERTAINTY_WARNING_MESSAGE  # noqa: E402

# Pure-white clinical palette with verified >=6.1:1 text contrast on all surfaces.
_BG_WHITE: Final[str] = "#FFFFFF"
_BG_SUBTLE: Final[str] = "#F7F8F9"
_VIEWER_BG: Final[str] = "#12171A"
_VIEWER_BORDER: Final[str] = "#242E34"
_VIEWER_TEXT: Final[str] = "#F1F5F6"
_VIEWER_MUTED: Final[str] = "#B4C2C7"
_INK: Final[str] = "#11181C"
_MUTED: Final[str] = "#4A565E"
_SUBTLE_INK: Final[str] = "#525E66"
_ACCENT: Final[str] = "#0F6B66"
_ACCENT_HOVER: Final[str] = "#0B5652"
_ACCENT_TINT: Final[str] = "#EFF7F6"
_REFERRAL_RED: Final[str] = "#B4232A"
_REFERRAL_RED_DARK: Final[str] = "#9E1F25"
_WARN_AMBER: Final[str] = "#8A5300"
_WARN_TINT: Final[str] = "#FEFBF3"
_WARN_BORDER: Final[str] = "#E5C98B"
_BORDER: Final[str] = "#E5E8EB"
_BORDER_SOFT: Final[str] = "#F0F2F4"
_TRACK_BG: Final[str] = "#ECEFF1"

_SANS_FONT: Final[str] = (
    '-apple-system, BlinkMacSystemFont, "Segoe UI", "SF Pro Display", "Helvetica Neue", Arial, sans-serif'
)
_MONO_FONT: Final[str] = 'ui-monospace, "SFMono-Regular", "Cascadia Mono", Consolas, monospace'

_DEFAULT_CURATED_CASE_ID: Final[str] = "case_02_mel_borderline_rescued"
_BORDER_FOCUS_WARN_PCT: Final[float] = 35.0
_MAX_SESSION_CACHE_ENTRIES: Final[int] = 16
_MAX_UPLOAD_CACHE_ENTRIES: Final[int] = 4
_MAX_UPLOAD_PIXELS: Final[int] = 24_000_000
_ALLOWED_UPLOAD_EXTENSIONS: Final[frozenset[str]] = frozenset({".jpg", ".jpeg", ".png"})
_ALLOWED_PIL_FORMATS: Final[frozenset[str]] = frozenset({"JPEG", "PNG"})
_REFERRAL_SET: Final[frozenset[str]] = frozenset(REFERRAL_CLASSES)

_EMPTY_GRADCAM_NOTICE_VI: Final[str] = (
    "Bản đồ Grad-CAM không có tín hiệu dương; hiển thị ảnh gốc và không tính tỷ lệ chú ý vùng viền."
)

_SHORT_CLASS_NAMES_VI: Final[dict[str, str]] = {
    "MEL": "U hắc tố ác tính",
    "NV": "Nốt ruồi lành tính",
    "BCC": "Ung thư tế bào đáy",
    "AK": "Dày sừng quang hóa",
    "BKL": "Dày sừng lành tính",
    "DF": "U xơ da lành tính",
    "VASC": "Tổn thương mạch máu",
    "SCC": "Ung thư tế bào vảy",
}

_SEX_CLEAN_LABELS: Final[dict[str, str | None]] = {
    "Không rõ": None,
    "Nam": "male",
    "Nữ": "female",
}

_SITE_CLEAN_LABELS: Final[dict[str, str | None]] = {
    "Không rõ": None,
    "Thân trước": "anterior torso",
    "Thân sau": "posterior torso",
    "Thân bên": "lateral torso",
    "Đầu và cổ": "head/neck",
    "Chi trên": "upper extremity",
    "Chi dưới": "lower extremity",
    "Lòng bàn tay / bàn chân": "palms/soles",
    "Vùng miệng / sinh dục": "oral/genital",
}

_META_MODE_USE: Final[str] = "Dùng thông tin đi kèm (nếu có)"
_META_MODE_OMIT: Final[str] = "Bỏ trống (dùng trung vị tuổi và không rõ)"


def _fmt_vi_decimal(value: float, decimals: int = 2) -> str:
    """Format a number with Vietnamese decimal comma for consistent tabular display."""
    return f"{value:.{decimals}f}".replace(".", ",")


def _fmt_vi_pct(prob: float, decimals: int = 2) -> str:
    """Format a [0, 1] probability as a Vietnamese percentage string."""
    return f"{_fmt_vi_decimal(prob * 100.0, decimals)}%"


def _fmt_pp_delta(raw_diff_pp: float) -> str:
    abs_pp = abs(raw_diff_pp)
    if abs_pp == 0.0:
        return "0,00 điểm phần trăm"
    if abs_pp < 0.005:
        return "dưới 0,01 điểm phần trăm"
    return f"{_fmt_vi_decimal(abs_pp, 2)} điểm phần trăm"


@st.cache_resource(show_spinner="Đang nạp bộ mô hình sàng lọc, hiệu chỉnh T*, OOD và Mini U-Net...")
def _get_cached_bundle() -> LoadedScreeningBundle:
    return load_screening_bundle()


@st.cache_data(max_entries=64, show_spinner=False)
def _get_cached_thumbnail_uri(image_path_str: str, mtime_ns: int, size: int = 108) -> str | None:
    """Cache small square JPEG thumbnails so reruns never re-read or re-encode sample cards."""
    _ = mtime_ns
    try:
        rgb = load_rgb_image(Path(image_path_str))
    except Exception:
        return None
    return encode_thumbnail_data_uri(rgb, size=size)


def _format_short_filename(filename: str, max_len: int = 28) -> str:
    """Middle-ellipsize long upload filenames while preserving the file extension."""
    clean_name = Path(filename or "image.png").name
    if len(clean_name) <= max_len:
        return clean_name
    suffix = Path(clean_name).suffix
    if not suffix or len(suffix) > 10 or len(suffix) >= max_len - 4:
        keep = max(4, max_len - 1)
        head = (keep + 1) // 2
        tail = keep - head
        return f"{clean_name[:head]}…{clean_name[-tail:]}" if tail > 0 else f"{clean_name[:head]}…"
    stem = clean_name[: len(clean_name) - len(suffix)]
    budget = max(4, max_len - len(suffix) - 1)
    head = max(2, (budget * 3) // 5)
    tail = max(2, budget - head)
    if head + tail >= len(stem):
        return clean_name
    return f"{stem[:head]}…{stem[-tail:]}{suffix}"


def _load_sample_cases_safe() -> dict[str, Any] | None:
    try:
        return load_sample_cases()
    except FileNotFoundError:
        return None


def _supports_kwarg(func: Any, name: str) -> bool:
    try:
        return name in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False


def _render_image(image: Any, *, alt: str, width: str | int = "stretch") -> None:
    kwargs: dict[str, Any] = {"width": width}
    if _supports_kwarg(st.image, "alt"):
        kwargs["alt"] = alt
    st.image(image, **kwargs)


def _render_table(df: pd.DataFrame, *, alt: str) -> None:
    try:
        params = inspect.signature(st.table).parameters
    except (TypeError, ValueError):
        params = {}  # type: ignore[assignment]
    kwargs: dict[str, Any] = {"border": "horizontal"}
    if "hide_index" in params:
        kwargs["hide_index"] = True
    if "width" in params:
        kwargs["width"] = "stretch"
    if "alt" in params:
        kwargs["alt"] = alt
    st.table(df, **kwargs)


def _encode_pending_preview_uri(image_rgb: NDArray[np.uint8], *, max_edge: int = 512) -> str:
    """Encode the selected input photo into a lightweight JPEG data URI for the pending viewer."""
    pil_img = Image.fromarray(np.ascontiguousarray(image_rgb, dtype=np.uint8), mode="RGB")
    if max(pil_img.size) > max_edge:
        pil_img.thumbnail((max_edge, max_edge), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=86, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _build_pending_workspace_html(
    *,
    selected_rgb: NDArray[np.uint8],
    neutral_subject: str,
    is_ood_input: bool,
) -> str:
    """Build an aligned two-column pending view that replaces any prior case subtree before compute."""
    preview_src = _encode_pending_preview_uri(selected_rgb)
    safe_subject = html.escape(neutral_subject)
    layer_label = "Ảnh đầu vào"
    status_title = "Đang kiểm định ảnh đầu vào..." if is_ood_input else f"Đang phân tích {neutral_subject}..."
    status_detail = (
        "Kiểm tra độ tương đồng với ảnh soi da chuẩn trước khi quyết định hiển thị kết quả."
        if is_ood_input
        else "Tính xác suất hiệu chỉnh 8 lớp, bản đồ vùng chú ý Grad-CAM và kiểm định OOD."
    )
    img_alt = f"Ảnh đầu vào của {neutral_subject} đang chờ hoàn tất phân tích"

    return f"""
    <style>
    @keyframes ml13PendingSpin {{
        to {{ transform: rotate(360deg); }}
    }}
    .ml13-pending-grid {{
        display: grid;
        grid-template-columns: minmax(0, 568fr) minmax(0, 572fr);
        column-gap: 4rem;
        row-gap: 1rem;
        align-items: start;
        width: 100%;
        font-family: {_SANS_FONT};
    }}
    .ml13-pending-viewer-col {{
        min-width: 0;
    }}
    .ml13-pending-shell {{
        width: 100%;
        max-width: 568px;
        background: {_VIEWER_BG};
        color: {_VIEWER_TEXT};
        border: 1px solid {_VIEWER_BORDER};
        border-radius: 8px;
        overflow: hidden;
        display: flex;
        flex-direction: column;
    }}
    .ml13-pending-toolbar {{
        min-height: 44px;
        padding: 6px 12px;
        background: #171E22;
        border-bottom: 1px solid {_VIEWER_BORDER};
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        font-size: 0.78125rem;
        color: {_VIEWER_MUTED};
    }}
    .ml13-pending-layer-bar {{
        min-height: 29px;
        padding: 6px 12px;
        background: #141A1E;
        border-bottom: 1px solid #1E272C;
        display: flex;
        align-items: center;
        gap: 6px;
        font-size: 0.78125rem;
        font-weight: 500;
        color: #DCE5E8;
    }}
    .ml13-pending-stage {{
        padding: 10px 12px;
        display: flex;
        justify-content: center;
        align-items: center;
    }}
    .ml13-pending-viewport {{
        width: min(100%, clamp(404px, calc(100vh - 308px), 464px));
        aspect-ratio: 1 / 1;
        background: #0C1012;
        border: 1px solid #222C31;
        border-radius: 6px;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: center;
    }}
    .ml13-pending-img {{
        display: block;
        width: 100%;
        height: 100%;
        object-fit: contain;
    }}
    .ml13-pending-footer {{
        min-height: 30px;
        padding: 6px 12px;
        background: #101518;
        border-top: 1px solid #1E272C;
        font-size: 0.75rem;
        color: #9FB0B6;
        display: flex;
        align-items: center;
    }}
    .ml13-pending-note-slot {{
        height: 20px;
        margin-top: 6px;
        max-width: 568px;
        display: flex;
        align-items: center;
    }}
    .ml13-pending-outcome-col {{
        min-width: 0;
        max-width: 620px;
        width: 100%;
    }}
    .ml13-pending-status {{
        padding: 2px 0 14px 0;
        border-bottom: 1px solid {_BORDER};
    }}
    .ml13-pending-status-row {{
        display: flex;
        align-items: center;
        gap: 9px;
    }}
    .ml13-pending-spinner {{
        width: 14px;
        height: 14px;
        border-radius: 50%;
        border: 2px solid #D2D8DC;
        border-top-color: {_ACCENT};
        flex-shrink: 0;
        animation: ml13PendingSpin 700ms linear infinite;
    }}
    .ml13-pending-title {{
        font-size: 1.0625rem;
        font-weight: 600;
        letter-spacing: -0.01em;
        color: {_INK};
        line-height: 1.3;
    }}
    .ml13-pending-detail {{
        font-size: 0.84375rem;
        color: {_MUTED};
        line-height: 1.45;
        margin-top: 6px;
    }}
    .ml13-ph {{
        display: block;
        border-radius: 4px;
        background: #EEF1F3;
    }}
    .ml13-pending-gauge-slot {{
        margin-top: 16px;
    }}
    .ml13-pending-rows {{
        padding: 14px 0 4px 0;
    }}
    .ml13-pending-row {{
        padding: 10px 0;
        border-bottom: 1px solid {_BORDER_SOFT};
    }}
    .ml13-pending-row:last-child {{
        border-bottom: none;
    }}
    .ml13-pending-row-head {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
    }}
    .ml13-pending-exp-slot {{
        margin-top: 14px;
        display: flex;
        flex-direction: column;
        gap: 10px;
    }}
    .ml13-pending-exp-bar {{
        height: 40px;
        border: 1px solid {_BORDER};
        border-radius: 6px;
        background: {_BG_WHITE};
        display: flex;
        align-items: center;
        padding: 0 14px;
    }}
    @media (max-width: 640px) {{
        .ml13-pending-grid {{
            grid-template-columns: minmax(0, 1fr);
            column-gap: 0;
        }}
        .ml13-pending-shell {{
            max-width: 100%;
        }}
        .ml13-pending-viewport {{
            width: 100%;
        }}
    }}
    @media (prefers-reduced-motion: reduce) {{
        .ml13-pending-spinner {{
            animation: none;
            border-color: {_ACCENT};
        }}
    }}
    </style>
    <div class="ml13-pending-grid" data-pending-workspace="true" aria-busy="true">
        <div class="ml13-pending-viewer-col">
            <div class="ml13-pending-shell">
                <div class="ml13-pending-toolbar">
                    <span>Đang phân tích {safe_subject}</span>
                    <span>Chưa bật lớp phủ</span>
                </div>
                <div class="ml13-pending-layer-bar">
                    <span style="width: 7px; height: 7px; border-radius: 50%; background: #9EB0B8; flex-shrink: 0;" aria-hidden="true"></span>
                    <span>{html.escape(layer_label)}</span>
                </div>
                <div class="ml13-pending-stage">
                    <div class="ml13-pending-viewport">
                        <img class="ml13-pending-img" src="{preview_src}" alt="{html.escape(img_alt)}" draggable="false" />
                    </div>
                </div>
                <div class="ml13-pending-footer">
                    <span>Ảnh đầu vào đang chờ bản đồ Grad-CAM và kiểm định OOD</span>
                </div>
            </div>
            <div class="ml13-pending-note-slot" aria-hidden="true">
                <span class="ml13-ph" style="width: 64%; height: 12px;"></span>
            </div>
        </div>
        <div class="ml13-pending-outcome-col">
            <div class="ml13-pending-status" role="status" aria-live="polite">
                <div class="ml13-pending-status-row">
                    <span class="ml13-pending-spinner" aria-hidden="true"></span>
                    <span class="ml13-pending-title">{html.escape(status_title)}</span>
                </div>
                <div class="ml13-pending-detail">{html.escape(status_detail)}</div>
                <div class="ml13-pending-gauge-slot" aria-hidden="true">
                    <div style="display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 10px;">
                        <span class="ml13-ph" style="width: 52%; height: 13px;"></span>
                        <span class="ml13-ph" style="width: 84px; height: 26px;"></span>
                    </div>
                    <span class="ml13-ph" style="width: 100%; height: 8px; border-radius: 4px;"></span>
                    <div style="display: flex; justify-content: space-between; margin-top: 8px;">
                        <span class="ml13-ph" style="width: 24px; height: 11px;"></span>
                        <span class="ml13-ph" style="width: 68px; height: 11px;"></span>
                        <span class="ml13-ph" style="width: 30px; height: 11px;"></span>
                    </div>
                    <span class="ml13-ph" style="width: 82%; height: 13px; margin-top: 12px;"></span>
                </div>
            </div>
            <div class="ml13-pending-rows" aria-hidden="true">
                <span class="ml13-ph" style="width: 168px; height: 14px; margin-bottom: 6px;"></span>
                <div class="ml13-pending-row">
                    <div class="ml13-pending-row-head">
                        <span class="ml13-ph" style="width: 62%; height: 15px;"></span>
                        <span class="ml13-ph" style="width: 56px; height: 17px;"></span>
                    </div>
                    <span class="ml13-ph" style="width: 100%; height: 4px; margin-top: 9px;"></span>
                </div>
                <div class="ml13-pending-row">
                    <div class="ml13-pending-row-head">
                        <span class="ml13-ph" style="width: 56%; height: 15px;"></span>
                        <span class="ml13-ph" style="width: 52px; height: 15px;"></span>
                    </div>
                    <span class="ml13-ph" style="width: 100%; height: 4px; margin-top: 9px;"></span>
                </div>
                <div class="ml13-pending-row">
                    <div class="ml13-pending-row-head">
                        <span class="ml13-ph" style="width: 48%; height: 15px;"></span>
                        <span class="ml13-ph" style="width: 48px; height: 15px;"></span>
                    </div>
                    <span class="ml13-ph" style="width: 100%; height: 4px; margin-top: 9px;"></span>
                </div>
            </div>
            <div class="ml13-pending-exp-slot" aria-hidden="true">
                <div class="ml13-pending-exp-bar"><span class="ml13-ph" style="width: 184px; height: 13px;"></span></div>
                <div class="ml13-pending-exp-bar"><span class="ml13-ph" style="width: 142px; height: 13px;"></span></div>
            </div>
        </div>
    </div>
    """


def _has_gradcam_signal(heatmap: Any) -> bool:
    """Match src/evaluation/gradcam.py positive attribution check before reporting border ratio."""
    hm = np.asarray(heatmap, dtype=np.float64)
    if hm.ndim != 2 or hm.size == 0 or not np.isfinite(hm).all():
        return False
    return float(np.maximum(hm, 0.0).sum()) > 1e-12


def _has_valid_roi(prediction: ScreeningPrediction) -> bool:
    return bool(prediction.used_mini_unet and prediction.roi_result is not None and prediction.roi_mask is not None)


def _inject_scoped_styles() -> None:
    # Scope visual polish strictly to keyed containers and document-level scrollbar stability.
    st.html(
        f"""
        <style>
        html {{
            scrollbar-gutter: stable;
        }}
        .st-key-workstation_shell {{
            width: 100%;
            max-width: 1200px;
            margin-left: auto;
            margin-right: auto;
            align-self: center;
        }}
        .st-key-workspace_top_bar h1 {{
            letter-spacing: -0.02em;
            line-height: 1.2;
            padding-top: 0;
            padding-bottom: 0;
            margin: 0;
        }}
        .st-key-workspace_top_bar button,
        .st-key-context_nav_bar button,
        .st-key-case_meta_panel button,
        .st-key-library_panel button,
        .st-key-thumbnail_rail button,
        .st-key-upload_panel button,
        .st-key-settings_panel button,
        .st-key-ood_recovery_actions button {{
            min-height: 36px;
            font-size: 0.875rem;
            touch-action: manipulation;
            transition: background-color 140ms cubic-bezier(0.23, 1, 0.32, 1),
                        border-color 140ms cubic-bezier(0.23, 1, 0.32, 1),
                        color 140ms cubic-bezier(0.23, 1, 0.32, 1),
                        transform 110ms cubic-bezier(0.23, 1, 0.32, 1);
        }}
        .st-key-workspace_top_bar button:active,
        .st-key-context_nav_bar button:active,
        .st-key-case_meta_panel button:active,
        .st-key-library_panel button:active,
        .st-key-thumbnail_rail button:active,
        .st-key-upload_panel button:active,
        .st-key-settings_panel button:active,
        .st-key-ood_recovery_actions button:active {{
            transform: scale(0.98);
        }}
        .st-key-workspace_top_bar button:focus-visible,
        .st-key-context_nav_bar button:focus-visible,
        .st-key-case_meta_panel button:focus-visible,
        .st-key-library_panel button:focus-visible,
        .st-key-thumbnail_rail button:focus-visible,
        .st-key-upload_panel button:focus-visible,
        .st-key-settings_panel button:focus-visible,
        .st-key-ood_recovery_actions button:focus-visible,
        .st-key-outcome_stack input:focus-visible,
        .st-key-outcome_stack summary:focus-visible {{
            outline: 2px solid {_ACCENT};
            outline-offset: 2px;
        }}
        .st-key-top_btn_library button,
        .st-key-top_btn_settings button,
        .st-key-ctx_edit_meta button,
        .st-key-ctx_prev_case button,
        .st-key-ctx_next_case button,
        .st-key-ctx_replace_upload button,
        .st-key-ctx_remove_upload button,
        .st-key-upload_back_to_cases button {{
            color: {_MUTED};
            font-weight: 500;
            padding-left: 10px;
            padding-right: 10px;
        }}
        @media (hover: hover) and (pointer: fine) {{
            .st-key-top_btn_library button:hover,
            .st-key-top_btn_settings button:hover,
            .st-key-ctx_edit_meta button:hover,
            .st-key-ctx_prev_case button:hover,
            .st-key-ctx_next_case button:hover,
            .st-key-ctx_replace_upload button:hover,
            .st-key-ctx_remove_upload button:hover,
            .st-key-upload_back_to_cases button:hover {{
                background-color: {_BG_SUBTLE};
                color: {_INK};
            }}
        }}
        .st-key-top_btn_upload button {{
            font-weight: 600;
            padding-left: 14px;
            padding-right: 14px;
        }}
        .st-key-native_viewer_toolbar,
        .st-key-native_viewer_toolbar_ood_raw {{
            background-color: #171E22;
            border: 1px solid {_VIEWER_BORDER};
            border-bottom: none;
            border-radius: 8px 8px 0 0;
            padding: 8px 10px;
        }}
        .st-key-native_viewer_stage,
        .st-key-native_viewer_stage_ood_raw {{
            background-color: {_VIEWER_BG};
            border: 1px solid {_VIEWER_BORDER};
            border-radius: 0 0 8px 8px;
            padding: 12px;
        }}
        .st-key-native_viewer_stage_ood,
        .st-key-upload_preview_stage {{
            background-color: {_VIEWER_BG};
            border: 1px solid {_VIEWER_BORDER};
            border-radius: 8px;
            padding: 12px;
        }}
        .st-key-outcome_stack {{
            background-color: {_BG_WHITE};
        }}
        @media (max-width: 768px), (pointer: coarse) {{
            .st-key-workspace_top_bar button,
            .st-key-context_nav_bar button,
            .st-key-case_meta_panel button,
            .st-key-library_panel button,
            .st-key-thumbnail_rail button,
            .st-key-upload_panel button,
            .st-key-settings_panel button,
            .st-key-ood_recovery_actions button {{
                min-height: 44px;
            }}
        }}
        @media (prefers-reduced-motion: reduce) {{
            .st-key-workspace_top_bar button,
            .st-key-context_nav_bar button,
            .st-key-case_meta_panel button,
            .st-key-library_panel button,
            .st-key-thumbnail_rail button,
            .st-key-upload_panel button,
            .st-key-settings_panel button,
            .st-key-ood_recovery_actions button {{
                transition-duration: 0.01ms !important;
            }}
        }}
        </style>
        """
    )


def _reverse_lookup(mapping: dict[str, str | None], raw_value: str | None) -> str:
    for display_label, canonical in mapping.items():
        if canonical == raw_value:
            return display_label
    return next(iter(mapping.keys()))


def _validate_canonical_meta(value: str | None, allowed_map: dict[str, str | None]) -> str | None:
    allowed = set(allowed_map.values())
    return value if value in allowed else None


def _normalize_tau_text(text: str) -> str:
    return text.replace("tau*", "τ*")


def _format_metadata_value_vi(raw_value: Any, mapping: dict[str, str | None]) -> str:
    if raw_value is None:
        return "Không rõ"
    text = str(raw_value).strip()
    if not text or text.lower() in {"unknown", "none", "nan"}:
        return "Không rõ"
    return _reverse_lookup(mapping, text)


def _format_age_vi(raw_age: Any, *, median_age: float | None = None) -> str:
    if raw_age is None:
        return f"Không rõ (trung vị {median_age:.0f} tuổi)" if median_age is not None else "Không rõ"
    try:
        age_num = float(raw_age)
    except (TypeError, ValueError):
        return f"Không rõ (trung vị {median_age:.0f} tuổi)" if median_age is not None else "Không rõ"
    if pd.isna(age_num):
        return f"Không rõ (trung vị {median_age:.0f} tuổi)" if median_age is not None else "Không rõ"
    return f"{age_num:.0f} tuổi"


def _format_inline_metadata(
    *,
    age: Any,
    sex: Any,
    site: Any,
    omitted: bool = False,
    include_empty_placeholder: bool = True,
) -> str:
    if omitted:
        return "Bỏ trống thông tin lâm sàng"
    parts: list[str] = []
    if age is not None and not pd.isna(age):
        with contextlib.suppress(TypeError, ValueError):
            parts.append(f"{float(age):.0f} tuổi")
    sex_vi = _format_metadata_value_vi(sex, _SEX_CLEAN_LABELS)
    if sex_vi != "Không rõ":
        parts.append(sex_vi)
    site_vi = _format_metadata_value_vi(site, _SITE_CLEAN_LABELS)
    if site_vi != "Không rõ":
        parts.append(site_vi)
    if parts:
        return ", ".join(parts)
    return "Chưa nhập thông tin lâm sàng" if include_empty_placeholder else ""


def _neutral_case_label(index_1based: int) -> str:
    return f"Ca {index_1based:02d}"


def _build_available_curated_cases(payload: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Return curated cases that have an existing image on disk, enriched with neutral display metadata."""
    if payload is None:
        return []
    available: list[dict[str, Any]] = []
    raw_cases: list[dict[str, Any]] = list(payload.get("cases", []))
    for idx, entry in enumerate(raw_cases, start=1):
        img_path = resolve_sample_case_image_path(entry)
        if not img_path.is_file():
            continue
        available.append(
            {
                "slot": idx,
                "neutral_label": _neutral_case_label(idx),
                "case_id": str(entry["case_id"]),
                "image_path": img_path,
                "entry": entry,
            }
        )
    return available


def _choose_default_case_id(available_cases: list[dict[str, Any]]) -> str | None:
    """Select Ca 02 when its image exists, otherwise the first available curated case."""
    for item in available_cases:
        if item["case_id"] == _DEFAULT_CURATED_CASE_ID:
            return str(item["case_id"])
    if available_cases:
        return str(available_cases[0]["case_id"])
    return None


def _ensure_session_defaults(
    bundle: LoadedScreeningBundle | None,
    available_cases: list[dict[str, Any]],
) -> None:
    default_case_id = _choose_default_case_id(available_cases)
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


def _purge_upload_cache(fingerprint: str | None = None) -> None:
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


def _extract_case_reference_metadata(case_entry: dict[str, Any]) -> dict[str, Any]:
    meta = case_entry.get("metadata", {})
    raw_age = meta.get("age_approx")
    age_val: float | None = None
    if raw_age is not None and not pd.isna(raw_age):
        with contextlib.suppress(TypeError, ValueError):
            age_val = float(raw_age)
    return {
        "age_approx": age_val,
        "sex": _validate_canonical_meta(meta.get("sex"), SEX_DISPLAY_TO_VALUE),
        "anatom_site_general": _validate_canonical_meta(meta.get("anatom_site_general"), SITE_DISPLAY_TO_VALUE),
    }


def _resolve_case_metadata(case_id: str, case_entry: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], bool]:
    ref_meta = _extract_case_reference_metadata(case_entry)
    overrides: dict[str, dict[str, Any]] = st.session_state.get("case_metadata_overrides", {})
    if case_id in overrides:
        eff_meta = dict(overrides[case_id])
        return eff_meta, ref_meta, eff_meta != ref_meta
    return dict(ref_meta), ref_meta, False


def _bump_input_switch_seq() -> None:
    st.session_state["input_switch_seq"] = int(st.session_state.get("input_switch_seq", 0)) + 1


def _clear_active_panel() -> None:
    st.session_state["active_panel"] = None


def _switch_to_case(case_id: str) -> None:
    st.session_state["input_mode"] = "case"
    st.session_state["selected_case_id"] = case_id
    st.session_state["active_panel"] = None
    _bump_input_switch_seq()


def _switch_to_ood() -> None:
    st.session_state["input_mode"] = "ood"
    st.session_state["active_panel"] = None
    _bump_input_switch_seq()


def _switch_to_upload(*, clear_existing: bool = False) -> None:
    st.session_state["input_mode"] = "upload"
    st.session_state["active_panel"] = None
    _bump_input_switch_seq()
    if clear_existing:
        existing = st.session_state.get("upload_state")
        old_fp = str(existing["fingerprint"]) if isinstance(existing, dict) and existing.get("fingerprint") else None
        _purge_upload_cache(old_fp)
        st.session_state["upload_state"] = None
        st.session_state["upload_error"] = None
        st.session_state["last_uploader_had_file"] = False
        st.session_state["upload_nonce"] = int(st.session_state.get("upload_nonce", 0)) + 1


def _clear_upload_and_return_to_case(available_cases: list[dict[str, Any]]) -> None:
    """Purge all uploaded image state/caches and return to the active curated sample when available."""
    existing = st.session_state.get("upload_state")
    old_fp = str(existing["fingerprint"]) if isinstance(existing, dict) and existing.get("fingerprint") else None
    _purge_upload_cache(old_fp)
    st.session_state["upload_state"] = None
    st.session_state["upload_error"] = None
    st.session_state["last_uploader_had_file"] = False
    st.session_state["upload_nonce"] = int(st.session_state.get("upload_nonce", 0)) + 1
    valid_ids = {str(item["case_id"]) for item in available_cases}
    saved_id = st.session_state.get("selected_case_id")
    target_id = str(saved_id) if saved_id in valid_ids else _choose_default_case_id(available_cases)
    if target_id is not None:
        _switch_to_case(target_id)
    else:
        st.session_state["input_mode"] = "upload"
        st.session_state["active_panel"] = None
        _bump_input_switch_seq()


def _render_top_bar(*, has_curated_cases: bool, bundle_ready: bool, input_mode: str) -> None:
    active_panel = st.session_state.get("active_panel")
    show_upload_action = input_mode not in {"upload", "ood"}

    with st.container(key="workspace_top_bar", border=False):
        col_title, col_actions = st.columns([1.55, 1.0], vertical_alignment="center", gap="small")
        with col_title:
            st.title("Sàng lọc tổn thương da từ ảnh soi da", anchor=False)
        with (
            col_actions,
            st.container(
                horizontal=True,
                horizontal_alignment="right",
                vertical_alignment="center",
                gap="small",
            ),
        ):
            if st.button(
                "Thư viện ca",
                key="top_btn_library",
                type="tertiary",
                icon=":material/photo_library:",
                disabled=not (bundle_ready and (has_curated_cases or DEFAULT_OOD_SAMPLE_IMAGE_PATH.is_file())),
            ):
                st.session_state["active_panel"] = None if active_panel == "library" else "library"
                st.rerun()

            if st.button(
                "Cài đặt",
                key="top_btn_settings",
                type="tertiary",
                icon=":material/tune:",
                disabled=not bundle_ready,
            ):
                st.session_state["active_panel"] = None if active_panel == "settings" else "settings"
                st.rerun()

            if show_upload_action and st.button(
                "Tải ảnh",
                key="top_btn_upload",
                type="primary",
                icon=":material/upload:",
                disabled=not bundle_ready,
            ):
                _switch_to_upload(clear_existing=False)
                st.rerun()


def _render_clinical_disclaimer() -> None:
    escaped = html.escape(CLINICAL_DISCLAIMER_VI)
    st.html(
        f"""
        <aside role="note" aria-label="Lưu ý giới hạn sử dụng y tế" style="
            padding: 2px 0 9px 0;
            margin: 0 0 4px 0;
            border-bottom: 1px solid {_BORDER};
            color: {_MUTED};
            font-family: {_SANS_FONT};
            font-size: 0.84375rem;
            line-height: 1.4;
        ">{escaped}</aside>
        """
    )


def _invoke_in_dialog(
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
    if side_drawer and _supports_kwarg(dialog_fn, "position"):
        kwargs["position"] = "right"
    if _supports_kwarg(dialog_fn, "on_dismiss"):
        kwargs["on_dismiss"] = _clear_active_panel
    decorated: Callable[[], None] = dialog_fn(title, **kwargs)(body_fn)
    decorated()
    return True


def _render_case_meta_editor_body(
    bundle: LoadedScreeningBundle,
    current_case_item: dict[str, Any],
    *,
    omit_all_meta: bool,
    in_dialog: bool,
) -> None:
    case_id = str(current_case_item["case_id"])
    slot = int(current_case_item["slot"])
    neutral_label = str(current_case_item["neutral_label"])
    eff_meta, ref_meta, is_overridden = _resolve_case_metadata(case_id, current_case_item["entry"])
    median_age = f"{bundle.metadata_preprocessor.age_median_:.0f}"
    edit_nonce = int(st.session_state.get("meta_edit_nonce", 0))
    field_suffix = f"ca_{slot:02d}_{edit_nonce}"

    with st.container(key="case_meta_panel", border=not in_dialog, gap="small"):
        if not in_dialog:
            head_l, head_r = st.columns([3.0, 1.0], vertical_alignment="center")
            with head_l:
                st.subheader(f"Thông tin lâm sàng ({neutral_label})", anchor=False)
            with head_r, st.container(horizontal=True, horizontal_alignment="right"):
                if st.button("Đóng", key="close_case_meta_btn", type="tertiary"):
                    st.session_state["active_panel"] = None
                    st.rerun()

        if omit_all_meta:
            st.info("Cài đặt hiện bỏ trống siêu dữ liệu khi suy luận. Thay đổi vẫn được lưu riêng cho ca này.")

        with st.form(f"case_meta_form_{field_suffix}", border=False):
            init_age = (
                max(0, min(95, int(round(float(eff_meta["age_approx"])))))
                if eff_meta.get("age_approx") is not None
                else None
            )
            age_val = st.number_input(
                "Tuổi (năm)",
                min_value=0,
                max_value=95,
                value=init_age,
                step=5,
                placeholder=f"Không rõ (trung vị {median_age})",
                key=f"case_meta_age_{field_suffix}",
            )
            sex_options = list(_SEX_CLEAN_LABELS.keys())
            sex_default = _reverse_lookup(_SEX_CLEAN_LABELS, eff_meta.get("sex"))
            sex_lbl = str(
                st.selectbox(
                    "Giới tính",
                    options=sex_options,
                    index=sex_options.index(sex_default),
                    key=f"case_meta_sex_{field_suffix}",
                )
                or sex_default
            )
            site_options = list(_SITE_CLEAN_LABELS.keys())
            site_default = _reverse_lookup(_SITE_CLEAN_LABELS, eff_meta.get("anatom_site_general"))
            site_lbl = str(
                st.selectbox(
                    "Vị trí giải phẫu",
                    options=site_options,
                    index=site_options.index(site_default),
                    key=f"case_meta_site_{field_suffix}",
                )
                or site_default
            )

            apply_clicked = st.form_submit_button("Áp dụng thông tin", type="primary", width="stretch")
            if apply_clicked:
                updated_meta = {
                    "age_approx": float(age_val) if age_val is not None else None,
                    "sex": _validate_canonical_meta(_SEX_CLEAN_LABELS[sex_lbl], SEX_DISPLAY_TO_VALUE),
                    "anatom_site_general": _validate_canonical_meta(
                        _SITE_CLEAN_LABELS[site_lbl], SITE_DISPLAY_TO_VALUE
                    ),
                }
                overrides: dict[str, dict[str, Any]] = st.session_state["case_metadata_overrides"]
                if updated_meta == ref_meta:
                    overrides.pop(case_id, None)
                else:
                    overrides[case_id] = updated_meta
                st.session_state["active_panel"] = None
                st.rerun()

        if st.button(
            "Khôi phục mặc định của ca",
            key=f"reset_case_meta_ca_{slot:02d}",
            type="secondary",
            width="stretch",
            disabled=not is_overridden,
        ):
            st.session_state["case_metadata_overrides"].pop(case_id, None)
            st.session_state["meta_edit_nonce"] = edit_nonce + 1
            st.session_state["active_panel"] = None
            st.rerun()


def _open_case_meta_editor(
    bundle: LoadedScreeningBundle,
    current_case_item: dict[str, Any],
    *,
    omit_all_meta: bool,
) -> None:
    neutral_label = str(current_case_item["neutral_label"])
    opened = _invoke_in_dialog(
        f"Thông tin lâm sàng ({neutral_label})",
        lambda: _render_case_meta_editor_body(
            bundle,
            current_case_item,
            omit_all_meta=omit_all_meta,
            in_dialog=True,
        ),
        width="small",
        side_drawer=True,
    )
    if not opened:
        _render_case_meta_editor_body(bundle, current_case_item, omit_all_meta=omit_all_meta, in_dialog=False)


def _render_settings_body(bundle: LoadedScreeningBundle, *, in_dialog: bool) -> None:
    cfg = dict(st.session_state["analysis_config"])
    median_age = f"{bundle.metadata_preprocessor.age_median_:.0f}"

    with st.container(key="settings_panel", border=not in_dialog, gap="small"):
        if not in_dialog:
            head_l, head_r = st.columns([3.0, 1.0], vertical_alignment="center")
            with head_l:
                st.subheader("Cài đặt phân tích", anchor=False)
            with head_r, st.container(horizontal=True, horizontal_alignment="right"):
                if st.button("Đóng", key="close_settings_btn", type="tertiary"):
                    st.session_state["active_panel"] = None
                    st.rerun()

        with st.form("analysis_settings_form", border=False):
            use_tta = st.toggle(
                "TTA 4x đối xứng",
                value=bool(cfg["use_tta"]),
                help="Mặc định theo cấu hình khóa của mô hình.",
                key="form_use_tta",
            )
            use_roi = st.toggle(
                "Cắt ROI bằng Mini U-Net",
                value=bool(cfg["use_mini_unet_roi"]) and bundle.mini_unet is not None,
                disabled=bundle.mini_unet is None,
                help="Phân đoạn tổn thương và đệm biên 15%; tự giữ ảnh gốc nếu mặt nạ ngoài ngưỡng 3%-92%.",
                key="form_use_roi",
            )
            if bundle.mini_unet is None:
                st.caption("Chưa nạp trọng số Mini U-Net trong thư mục models/.")

            gradcam_options = ["Lớp dự đoán Top-1"] + [f"{c} ({_SHORT_CLASS_NAMES_VI[c]})" for c in CLASS_NAMES]
            current_idx = cfg["gradcam_target_idx"]
            default_gc_index = 0
            if isinstance(current_idx, int) and 0 <= current_idx < len(CLASS_NAMES):
                default_gc_index = current_idx + 1
            gradcam_choice = str(
                st.selectbox(
                    "Lớp mục tiêu Grad-CAM",
                    options=gradcam_options,
                    index=default_gc_index,
                    key="form_gradcam_target",
                )
                or gradcam_options[0]
            )

            meta_options = [_META_MODE_USE, _META_MODE_OMIT]
            meta_default_idx = 1 if bool(cfg["omit_all_meta"]) else 0
            meta_choice = st.radio(
                f"Thông tin lâm sàng (trung vị tuổi: {median_age})",
                options=meta_options,
                index=meta_default_idx,
                key="form_meta_behavior",
            )

            submit_apply = st.form_submit_button("Áp dụng cài đặt", type="primary", width="stretch")
            if submit_apply:
                next_gc_idx = (
                    None
                    if gradcam_choice == "Lớp dự đoán Top-1"
                    else CLASS_TO_IDX[gradcam_choice.split(" ", maxsplit=1)[0]]
                )
                st.session_state["analysis_config"] = {
                    "use_tta": bool(use_tta),
                    "use_mini_unet_roi": bool(use_roi) and bundle.mini_unet is not None,
                    "gradcam_target_idx": next_gc_idx,
                    "omit_all_meta": meta_choice == _META_MODE_OMIT,
                }
                st.session_state["active_panel"] = None
                st.rerun()


def _open_settings_panel(bundle: LoadedScreeningBundle) -> None:
    opened = _invoke_in_dialog(
        "Cài đặt phân tích",
        lambda: _render_settings_body(bundle, in_dialog=True),
        width="small",
        side_drawer=True,
    )
    if not opened:
        _render_settings_body(bundle, in_dialog=False)


def _make_square_thumbnail(image_path: Path, size: int = 160) -> Image.Image | None:
    try:
        rgb = load_rgb_image(image_path)
    except Exception:
        return None
    return ImageOps.fit(Image.fromarray(rgb, mode="RGB"), (size, size), method=Image.Resampling.BILINEAR)


def _handle_case_library_select() -> None:
    """Process CCv2 library grid clicks inside callback and request full rerun to close modal."""
    comp_val = st.session_state.get("case_library_grid")
    if comp_val is None:
        return
    sel = getattr(comp_val, "select", None)
    if sel is None and isinstance(comp_val, dict):
        sel = comp_val.get("select")
    if not isinstance(sel, dict):
        return
    event_id = str(sel.get("event_id", "")).strip()
    if not event_id or event_id == str(st.session_state.get("last_library_select_event_id", "")):
        return
    st.session_state["last_library_select_event_id"] = event_id

    kind = str(sel.get("kind", ""))
    if kind == "case" and sel.get("case_id"):
        _switch_to_case(str(sel["case_id"]))
        st.session_state["library_selection_pending_rerun"] = True
    elif kind == "ood":
        _switch_to_ood()
        st.session_state["library_selection_pending_rerun"] = True


def _build_case_library_payload(
    available_cases: list[dict[str, Any]],
    *,
    active_case_id: str | None,
    is_ood_active: bool,
) -> dict[str, Any]:
    case_items: list[dict[str, Any]] = []
    for item in available_cases:
        img_path: Path = item["image_path"]
        try:
            mtime_ns = img_path.stat().st_mtime_ns
        except OSError:
            mtime_ns = 0
        thumb_src = _get_cached_thumbnail_uri(str(img_path), mtime_ns, size=224)
        case_items.append(
            {
                "caseId": str(item["case_id"]),
                "label": str(item["neutral_label"]),
                "shortNum": f"{int(item['slot']):02d}",
                "thumbSrc": thumb_src,
            }
        )

    ood_item: dict[str, Any] | None = None
    if DEFAULT_OOD_SAMPLE_IMAGE_PATH.is_file():
        try:
            ood_mtime = DEFAULT_OOD_SAMPLE_IMAGE_PATH.stat().st_mtime_ns
        except OSError:
            ood_mtime = 0
        ood_item = {
            "thumbSrc": _get_cached_thumbnail_uri(str(DEFAULT_OOD_SAMPLE_IMAGE_PATH), ood_mtime, size=112),
        }

    return {
        "cases": case_items,
        "ood": ood_item,
        "activeCaseId": active_case_id,
        "isOodActive": is_ood_active,
    }


def _render_library_grid(
    available_cases: list[dict[str, Any]],
    *,
    key_prefix: str,
    active_case_id: str | None,
) -> None:
    """Native grid fallback when Custom Components v2 is unavailable."""
    if not available_cases:
        st.info("Không tìm thấy tệp ảnh ca mẫu trên máy cục bộ. Bạn có thể chuyển sang mục Tải ảnh.")
        return

    grid_fn = getattr(st, "grid", None)
    if callable(grid_fn):
        grid = grid_fn(5, min_column_width=136, gap="small")
        for item in available_cases:
            slot = int(item["slot"])
            neutral_label = str(item["neutral_label"])
            is_active = active_case_id == item["case_id"]
            with grid.cell(), st.container(border=False, gap="small"):
                thumb = _make_square_thumbnail(item["image_path"], size=160)
                if thumb is not None:
                    _render_image(thumb, alt=f"Ảnh soi da mẫu {neutral_label}", width="stretch")
                else:
                    st.caption(f"Không đọc được {neutral_label}.")
                if st.button(
                    neutral_label,
                    key=f"{key_prefix}_ca_{slot:02d}",
                    type="primary" if is_active else "secondary",
                    icon=":material/check:" if is_active else None,
                    width="stretch",
                ):
                    _switch_to_case(str(item["case_id"]))
                    st.rerun()
        return

    for row_start in range(0, len(available_cases), 5):
        row_items = available_cases[row_start : row_start + 5]
        cols = st.columns(5, gap="small")
        for col, item in zip(cols, row_items, strict=False):
            slot = int(item["slot"])
            neutral_label = str(item["neutral_label"])
            is_active = active_case_id == item["case_id"]
            with col, st.container(border=False, gap="small"):
                thumb = _make_square_thumbnail(item["image_path"], size=160)
                if thumb is not None:
                    _render_image(thumb, alt=f"Ảnh soi da mẫu {neutral_label}", width="stretch")
                if st.button(
                    neutral_label,
                    key=f"{key_prefix}_ca_{slot:02d}",
                    type="primary" if is_active else "secondary",
                    icon=":material/check:" if is_active else None,
                    width="stretch",
                ):
                    _switch_to_case(str(item["case_id"]))
                    st.rerun()


def _render_ood_library_row(*, key_prefix: str, is_active: bool) -> None:
    """Native OOD sample selector fallback when Custom Components v2 is unavailable."""
    if not DEFAULT_OOD_SAMPLE_IMAGE_PATH.is_file():
        return
    st.html(f'<hr style="border: none; border-top: 1px solid {_BORDER}; margin: 8px 0;" />')
    c_img, c_btn = st.columns([0.25, 2.75], vertical_alignment="center", gap="small")
    with c_img:
        thumb = _make_square_thumbnail(DEFAULT_OOD_SAMPLE_IMAGE_PATH, size=96)
        if thumb is not None:
            _render_image(thumb, alt="Ảnh mẫu kiểm tra ngoài phân phối OOD", width="stretch")
    with c_btn:
        if st.button(
            "Mẫu kiểm tra ngoài phân phối (OOD)",
            key=f"{key_prefix}_open_ood",
            type="primary" if is_active else "secondary",
            icon=":material/check:" if is_active else None,
            width="stretch",
        ):
            _switch_to_ood()
            st.rerun()


def _render_library_body(available_cases: list[dict[str, Any]], *, in_dialog: bool) -> None:
    if st.session_state.pop("library_selection_pending_rerun", False):
        st.rerun()

    active_case_id = (
        str(st.session_state["selected_case_id"])
        if st.session_state.get("input_mode") == "case" and st.session_state.get("selected_case_id")
        else None
    )
    is_ood_active = st.session_state.get("input_mode") == "ood"

    with st.container(key="library_panel", border=not in_dialog, gap="small"):
        if not in_dialog:
            head_l, head_r = st.columns([3.0, 1.0], vertical_alignment="center")
            with head_l:
                st.subheader("Thư viện ca mẫu", anchor=False)
            with head_r, st.container(horizontal=True, horizontal_alignment="right"):
                if st.button("Đóng", key="close_library_btn", type="tertiary"):
                    st.session_state["active_panel"] = None
                    st.rerun()

        if is_ccv2_available() and (available_cases or DEFAULT_OOD_SAMPLE_IMAGE_PATH.is_file()):
            payload = _build_case_library_payload(
                available_cases,
                active_case_id=active_case_id,
                is_ood_active=is_ood_active,
            )
            mounted = mount_case_library(
                payload,
                key="case_library_grid",
                on_select_change=_handle_case_library_select,
            )
            if mounted is not None:
                return

        _render_library_grid(available_cases, key_prefix="lib", active_case_id=active_case_id)
        _render_ood_library_row(key_prefix="lib", is_active=is_ood_active)


def _open_library_panel(available_cases: list[dict[str, Any]]) -> None:
    opened = _invoke_in_dialog(
        "Thư viện ca mẫu",
        lambda: _render_library_body(available_cases, in_dialog=True),
        width="large",
    )
    if not opened:
        _render_library_body(available_cases, in_dialog=False)


def _validate_and_decode_upload(raw_name: str, raw_bytes: bytes) -> NDArray[np.uint8]:
    """Validate upload extension, PIL format, and 24 MP ceiling before allocating RGB pixels."""
    suffix = Path(raw_name or "upload.png").suffix.lower()
    if suffix not in _ALLOWED_UPLOAD_EXTENSIONS:
        raise ValueError("Chỉ hỗ trợ định dạng ảnh JPEG (.jpg, .jpeg) hoặc PNG (.png).")

    if not raw_bytes:
        raise ValueError("Tệp ảnh rỗng, không có dữ liệu.")

    with Image.open(io.BytesIO(raw_bytes)) as handle:
        img_format = str(handle.format or "").upper()
        if img_format not in _ALLOWED_PIL_FORMATS:
            raise ValueError(
                f"Định dạng nội dung tệp không hợp lệ ({img_format or 'không xác định'}); cần JPEG hoặc PNG."
            )
        width, height = handle.size
        total_pixels = int(width) * int(height)
        if total_pixels > _MAX_UPLOAD_PIXELS:
            mp = total_pixels / 1_000_000.0
            raise ValueError(
                f"Ảnh tải lên có độ phân giải quá lớn ({width} × {height} px, {_fmt_vi_decimal(mp, 1)} MP), "
                "vượt giới hạn tối đa 24 MP. Vui lòng thu nhỏ ảnh rồi thử lại."
            )
        if width < 16 or height < 16:
            raise ValueError("Kích thước ảnh quá nhỏ để phân tích soi da.")
        return load_rgb_image(handle)


def _render_upload_workspace(bundle: LoadedScreeningBundle, *, available_cases: list[dict[str, Any]]) -> None:
    nonce = int(st.session_state.get("upload_nonce", 0))
    upload_state: dict[str, Any] | None = st.session_state.get("upload_state")
    median_age = f"{bundle.metadata_preprocessor.age_median_:.0f}"

    with st.container(key="upload_panel", border=False):
        head_l, head_r = st.columns([2.2, 1.0], vertical_alignment="center", gap="small")
        with head_l:
            st.subheader("Tải ảnh soi da cục bộ", anchor=False)
            st.caption("JPEG hoặc PNG (tối đa 24 MP). Ảnh chỉ xử lý cục bộ trong phiên hiện tại.")
        with head_r, st.container(horizontal=True, horizontal_alignment="right"):
            if available_cases and st.button(
                "Quay lại ca mẫu",
                key="upload_back_to_cases",
                type="tertiary",
                icon=":material/arrow_back:",
            ):
                target_id = str(st.session_state.get("selected_case_id") or _choose_default_case_id(available_cases))
                _switch_to_case(target_id)
                st.rerun()

        uploaded = st.file_uploader(
            "Chọn ảnh soi da (.jpg, .jpeg, .png)",
            type=["jpg", "jpeg", "png"],
            key=f"dermoscopy_file_uploader_{nonce}",
        )

        if uploaded is None:
            if upload_state is not None and not bool(upload_state.get("analyzed")):
                _purge_upload_cache(str(upload_state.get("fingerprint", "")) or None)
                st.session_state["upload_state"] = None
                upload_state = None
            if st.session_state.get("last_uploader_had_file"):
                st.session_state["upload_error"] = None
            st.session_state["last_uploader_had_file"] = False
        else:
            st.session_state["last_uploader_had_file"] = True
            raw_bytes = bytes(uploaded.getvalue())
            fp_preview = hashlib.sha256(raw_bytes).hexdigest()[:16]
            if upload_state is None or upload_state.get("fingerprint") != fp_preview:
                old_fp = (
                    str(upload_state["fingerprint"])
                    if isinstance(upload_state, dict) and upload_state.get("fingerprint")
                    else None
                )
                if old_fp is not None:
                    _purge_upload_cache(old_fp)
                try:
                    rgb = _validate_and_decode_upload(str(uploaded.name), raw_bytes)
                    st.session_state["upload_state"] = {
                        "fingerprint": fp_preview,
                        "name": Path(str(uploaded.name)).name,
                        "rgb": rgb,
                        "age": None,
                        "sex": None,
                        "site": None,
                        "analyzed": False,
                    }
                    st.session_state["upload_error"] = None
                    _bump_input_switch_seq()
                    upload_state = st.session_state["upload_state"]
                except UnidentifiedImageError:
                    st.session_state["upload_state"] = None
                    st.session_state["upload_error"] = (
                        "Không thể đọc tệp ảnh tải lên: tệp không phải ảnh JPEG hoặc PNG hợp lệ hoặc dữ liệu bị hỏng."
                    )
                    upload_state = None
                except Image.DecompressionBombError:
                    st.session_state["upload_state"] = None
                    st.session_state["upload_error"] = (
                        "Ảnh tải lên có độ phân giải vượt giới hạn an toàn tối đa 24 MP. Vui lòng thu nhỏ ảnh rồi thử lại."
                    )
                    upload_state = None
                except (OSError, ValueError) as exc:
                    st.session_state["upload_state"] = None
                    st.session_state["upload_error"] = f"Không thể đọc tệp ảnh tải lên: {exc}"
                    upload_state = None

        if st.session_state.get("upload_error"):
            st.error(str(st.session_state["upload_error"]))

        if upload_state is None:
            return

        rgb_img: NDArray[np.uint8] = upload_state["rgb"]
        full_name = str(upload_state["name"])
        short_name = _format_short_filename(full_name)
        col_prev, col_form = st.columns([1.05, 1.0], gap="large")
        with col_prev:
            with st.container(key="upload_preview_stage", border=False):
                _render_image(rgb_img, alt="Ảnh soi da tải lên đang chờ phân tích", width="stretch")
                h, w = int(rgb_img.shape[0]), int(rgb_img.shape[1])
                st.html(
                    f"""
                    <div
                        title="{html.escape(full_name, quote=True)}"
                        style="
                            color: {_VIEWER_MUTED};
                            font-size: 0.8125rem;
                            text-align: center;
                            margin-top: 6px;
                            font-variant-numeric: tabular-nums;
                        "
                    >
                        {html.escape(short_name)} ({w} × {h} px)
                    </div>
                    """
                )
            if st.button("Xóa ảnh", key="upload_remove_preview_btn", type="tertiary", width="stretch"):
                _switch_to_upload(clear_existing=True)
                st.rerun()

        with col_form, st.form("upload_analyze_form", border=False):
            st.markdown("**Thông tin lâm sàng tùy chọn**")
            init_age = (
                max(0, min(95, int(round(float(upload_state["age"]))))) if upload_state.get("age") is not None else None
            )
            age_val = st.number_input(
                "Tuổi (năm)",
                min_value=0,
                max_value=95,
                value=init_age,
                step=5,
                placeholder=f"Không rõ (trung vị {median_age})",
                key=f"upload_age_{upload_state['fingerprint']}",
            )
            sex_options = list(_SEX_CLEAN_LABELS.keys())
            sex_default = _reverse_lookup(_SEX_CLEAN_LABELS, upload_state.get("sex"))
            sex_lbl = str(
                st.selectbox(
                    "Giới tính",
                    options=sex_options,
                    index=sex_options.index(sex_default),
                    key=f"upload_sex_{upload_state['fingerprint']}",
                )
                or sex_default
            )
            site_options = list(_SITE_CLEAN_LABELS.keys())
            site_default = _reverse_lookup(_SITE_CLEAN_LABELS, upload_state.get("site"))
            site_lbl = str(
                st.selectbox(
                    "Vị trí giải phẫu",
                    options=site_options,
                    index=site_options.index(site_default),
                    key=f"upload_site_{upload_state['fingerprint']}",
                )
                or site_default
            )

            analyze_clicked = st.form_submit_button("Phân tích ảnh", type="primary", width="stretch")
            if analyze_clicked:
                upload_state["age"] = float(age_val) if age_val is not None else None
                upload_state["sex"] = _validate_canonical_meta(_SEX_CLEAN_LABELS[sex_lbl], SEX_DISPLAY_TO_VALUE)
                upload_state["site"] = _validate_canonical_meta(_SITE_CLEAN_LABELS[site_lbl], SITE_DISPLAY_TO_VALUE)
                upload_state["analyzed"] = True
                st.session_state["upload_state"] = upload_state
                st.rerun()


def _build_pending_context_html(
    *,
    available_cases: list[dict[str, Any]],
    current_case_item: dict[str, Any] | None,
    input_mode: str,
    upload_state: dict[str, Any] | None,
    meta_summary: str,
) -> str:
    """Render static pending context bar without keyed widgets so final render avoids duplicate keys."""
    if input_mode == "case" and current_case_item is not None:
        title_html = html.escape(f"{current_case_item['neutral_label']} / {len(available_cases)}")
    elif input_mode == "ood":
        title_html = "Mẫu kiểm tra OOD"
    elif input_mode == "upload" and upload_state is not None:
        full_name = str(upload_state["name"])
        short_name = _format_short_filename(full_name)
        safe_attr = html.escape(full_name, quote=True)
        title_html = f'<span title="{safe_attr}">{html.escape(short_name)}</span>'
    else:
        title_html = "Đang tải..."

    detail_html = (
        f'<span style="color: {_BORDER};" aria-hidden="true">·</span>'
        f'<span style="font-size: 0.875rem; color: {_MUTED};">{html.escape(meta_summary)}</span>'
        if meta_summary
        else ""
    )
    return f"""
    <div style="
        min-height: 36px;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 4px 10px;
        font-family: {_SANS_FONT};
        line-height: 1.35;
    ">
        <span style="font-size: 0.9375rem; font-weight: 600; color: {_INK}; font-variant-numeric: tabular-nums;">
            {title_html}
        </span>
        {detail_html}
    </div>
    """


def _render_context_row(
    *,
    available_cases: list[dict[str, Any]],
    current_case_item: dict[str, Any] | None,
    input_mode: str,
    upload_state: dict[str, Any] | None,
    meta_summary: str,
    has_case_meta_override: bool,
    analysis_config: dict[str, Any],
    bundle: LoadedScreeningBundle,
    is_ood_flagged: bool = False,
) -> None:
    cfg_tags: list[str] = []
    if has_case_meta_override and not bool(analysis_config["omit_all_meta"]):
        cfg_tags.append("đã chỉnh sửa")
    if bool(analysis_config["use_tta"]) != bool(bundle.default_use_tta):
        cfg_tags.append("TTA 4x" if analysis_config["use_tta"] else "Không TTA")
    if bool(analysis_config["use_mini_unet_roi"]):
        cfg_tags.append("Mini U-Net ROI")
    gc_idx = analysis_config["gradcam_target_idx"]
    if isinstance(gc_idx, int) and 0 <= gc_idx < len(CLASS_NAMES):
        cfg_tags.append(f"Grad-CAM {CLASS_NAMES[gc_idx]}")
    cfg_suffix = f" ({', '.join(cfg_tags)})" if cfg_tags else ""
    detail_text = f"{meta_summary}{cfg_suffix}".strip()
    if detail_text.startswith("("):
        detail_text = detail_text[1:-1] if detail_text.endswith(")") else detail_text

    active_panel = st.session_state.get("active_panel")
    with st.container(key="context_nav_bar", border=False):
        c_info, c_nav = st.columns([1.6, 1.15], vertical_alignment="center", gap="small")
        if input_mode == "case" and current_case_item is not None:
            idx_pos = next(
                (i for i, it in enumerate(available_cases) if it["case_id"] == current_case_item["case_id"]),
                0,
            )
            neutral_lbl = str(current_case_item["neutral_label"])
            total_n = len(available_cases)
            detail_html = (
                f'<span style="color: {_BORDER};" aria-hidden="true">·</span>'
                f'<span style="font-size: 0.875rem; color: {_MUTED};">{html.escape(detail_text)}</span>'
                if detail_text
                else ""
            )
            with c_info:
                st.html(
                    f"""
                    <div style="
                        display: flex;
                        flex-wrap: wrap;
                        align-items: baseline;
                        gap: 4px 10px;
                        font-family: {_SANS_FONT};
                        line-height: 1.35;
                    ">
                        <span style="
                            font-size: 0.9375rem;
                            font-weight: 600;
                            color: {_INK};
                            font-variant-numeric: tabular-nums;
                        ">{html.escape(neutral_lbl)} / {total_n}</span>
                        {detail_html}
                    </div>
                    """
                )
            with c_nav, st.container(horizontal=True, horizontal_alignment="right", gap="small"):
                if st.button(
                    "Sửa thông tin",
                    key="ctx_edit_meta",
                    type="tertiary",
                    icon=":material/edit:",
                ):
                    st.session_state["active_panel"] = None if active_panel == "edit_meta" else "edit_meta"
                    st.rerun()
                prev_disabled = idx_pos <= 0
                next_disabled = idx_pos >= total_n - 1
                if st.button(
                    "Ca trước",
                    key="ctx_prev_case",
                    type="tertiary",
                    icon=":material/chevron_left:",
                    disabled=prev_disabled,
                ):
                    _switch_to_case(str(available_cases[idx_pos - 1]["case_id"]))
                    st.rerun()
                if st.button(
                    "Ca tiếp",
                    key="ctx_next_case",
                    type="tertiary",
                    icon=":material/chevron_right:",
                    icon_position="right",
                    disabled=next_disabled,
                ):
                    _switch_to_case(str(available_cases[idx_pos + 1]["case_id"]))
                    st.rerun()
        elif input_mode == "ood":
            with c_info:
                st.html(
                    f"""
                    <div style="
                        display: flex;
                        flex-wrap: wrap;
                        align-items: baseline;
                        gap: 4px 10px;
                        font-family: {_SANS_FONT};
                        line-height: 1.35;
                    ">
                        <span style="font-size: 0.9375rem; font-weight: 600; color: {_INK};">
                            Mẫu kiểm tra OOD
                        </span>
                    </div>
                    """
                )
        elif input_mode == "upload" and upload_state is not None:
            full_name = str(upload_state["name"])
            short_name = _format_short_filename(full_name)
            safe_full_attr = html.escape(full_name, quote=True)
            detail_html = (
                f'<span style="color: {_BORDER};" aria-hidden="true">·</span>'
                f'<span style="font-size: 0.875rem; color: {_MUTED};">{html.escape(detail_text)}</span>'
                if detail_text
                else ""
            )
            with c_info:
                st.html(
                    f"""
                    <div style="
                        display: flex;
                        flex-wrap: wrap;
                        align-items: baseline;
                        gap: 4px 10px;
                        font-family: {_SANS_FONT};
                        line-height: 1.35;
                    ">
                        <span
                            title="{safe_full_attr}"
                            aria-label="Ảnh tải lên: {safe_full_attr}"
                            style="font-size: 0.9375rem; font-weight: 600; color: {_INK};"
                        >{html.escape(short_name)}</span>
                        {detail_html}
                    </div>
                    """
                )
            with c_nav, st.container(horizontal=True, horizontal_alignment="right", gap="small"):
                if not is_ood_flagged and st.button(
                    "Chọn ảnh khác",
                    key="ctx_replace_upload",
                    type="tertiary",
                    icon=":material/swap_horiz:",
                ):
                    _switch_to_upload(clear_existing=True)
                    st.rerun()
                if available_cases and st.button(
                    "Xóa và về ca mẫu",
                    key="ctx_remove_upload",
                    type="tertiary",
                    icon=":material/delete_outline:",
                ):
                    _clear_upload_and_return_to_case(available_cases)
                    st.rerun()


def _get_or_build_viewer_payload(
    prediction: ScreeningPrediction,
    *,
    instance_id: str,
    source_fingerprint: str,
    neutral_subject: str,
    ood_hold: bool,
) -> dict[str, Any]:
    """Build and cache base64 image payloads per instance so cosmetic reruns never re-encode PNGs."""
    is_upload = source_fingerprint.startswith("upload:")
    store_name = "upload_viewer_payload_cache" if is_upload else "viewer_payload_cache"
    max_entries = _MAX_UPLOAD_CACHE_ENTRIES if is_upload else _MAX_SESSION_CACHE_ENTRIES
    payload_store: dict[str, dict[str, Any]] = st.session_state[store_name]
    payload_key = f"{instance_id}:{'ood' if ood_hold else 'std'}"

    if payload_key in payload_store:
        return payload_store[payload_key]

    has_gradcam = _has_gradcam_signal(prediction.gradcam.heatmap)
    has_roi = _has_valid_roi(prediction)
    target_cls = prediction.gradcam.target_class_name
    roi_fallback = bool(prediction.roi_result.used_fallback) if prediction.roi_result is not None else False

    if has_roi and not roi_fallback:
        compare_base_label = "Ảnh cắt ROI (+15% biên)"
        compare_base_alt = f"Ảnh cắt vùng tổn thương ROI của {neutral_subject}"
    elif has_roi and roi_fallback:
        compare_base_label = "Ảnh gốc (giữ nguyên)"
        compare_base_alt = f"Ảnh soi da giữ nguyên kích thước của {neutral_subject}"
    else:
        compare_base_label = "Ảnh gốc"
        compare_base_alt = f"Ảnh soi da đầu vào của {neutral_subject}"

    original_src = encode_rgb_to_data_uri(prediction.input_rgb)
    compare_base_rgb = prediction.effective_rgb if has_roi else prediction.input_rgb
    compare_base_src = (
        original_src
        if np.array_equal(compare_base_rgb, prediction.input_rgb)
        else encode_rgb_to_data_uri(compare_base_rgb)
    )

    gradcam_src: str | None = None
    if not ood_hold and has_gradcam:
        gradcam_src = encode_rgb_to_data_uri(prediction.gradcam.overlay_rgb)

    roi_contour_src: str | None = None
    roi_effective_src: str | None = None
    roi_effective_label = "Ảnh cắt ROI (+15% biên)"
    roi_effective_alt = f"Ảnh cắt vùng tổn thương ROI của {neutral_subject}"
    if not ood_hold and has_roi and prediction.roi_mask is not None:
        contour_rgb = draw_mask_contour_overlay(prediction.input_rgb, prediction.roi_mask)
        roi_contour_src = encode_rgb_to_data_uri(contour_rgb)
        if roi_fallback:
            roi_effective_src = original_src
            roi_effective_label = "Ảnh gốc giữ nguyên (diện tích mặt nạ ngoài ngưỡng 3%-92%)"
            roi_effective_alt = f"Ảnh soi da gốc giữ nguyên do mặt nạ Mini U-Net ngoài ngưỡng của {neutral_subject}"
        else:
            roi_effective_src = compare_base_src

    payload: dict[str, Any] = {
        "_sourceFingerprint": source_fingerprint,
        "instanceId": instance_id,
        "defaultMode": "original" if ood_hold else "compare",
        "oodHold": ood_hold,
        "hasGradcam": has_gradcam,
        "hasRoi": has_roi and not ood_hold,
        "roiUsedFallback": roi_fallback,
        "targetClass": target_cls,
        "targetLayer": prediction.gradcam.target_layer_name,
        "originalSrc": original_src,
        "compareBaseSrc": compare_base_src,
        "gradcamSrc": gradcam_src,
        "roiContourSrc": roi_contour_src,
        "roiEffectiveSrc": roi_effective_src,
        "labels": {
            "compareBase": compare_base_label,
            "original": "Ảnh soi da gốc",
            "gradcam": f"Grad-CAM ({target_cls})",
            "roiContour": "Viền phân đoạn Mini U-Net",
            "roiEffective": roi_effective_label,
            "oodImageLabel": "Ảnh đầu vào",
            "originalAlt": f"Ảnh đầu vào của {neutral_subject}",
            "compareBaseAlt": compare_base_alt,
            "gradcamAlt": f"Bản đồ vùng chú ý Grad-CAM lớp {target_cls} của {neutral_subject}",
            "roiContourAlt": f"Ảnh gốc có đường viền phân đoạn Mini U-Net của {neutral_subject}",
            "roiEffectiveAlt": roi_effective_alt,
            "emptyGradcamNotice": _EMPTY_GRADCAM_NOTICE_VI,
        },
    }

    while len(payload_store) >= max_entries:
        del payload_store[next(iter(payload_store))]
    payload_store[payload_key] = payload
    return payload


def _render_native_dark_caption(text: str) -> None:
    st.html(
        f"""
        <div style="
            font-size: 0.8125rem;
            color: {_VIEWER_TEXT};
            text-align: center;
            margin-top: 4px;
            line-height: 1.35;
        ">{html.escape(text)}</div>
        """
    )


def _render_native_viewer_fallback(
    prediction: ScreeningPrediction,
    *,
    neutral_subject: str,
    toolbar_key: str,
    stage_key: str,
    view_mode_key: str,
    ood_hold: bool,
) -> None:
    """Native side-by-side fallback when Streamlit Custom Components v2 is unavailable."""
    if ood_hold:
        with st.container(key=stage_key, border=False):
            _render_image(
                prediction.input_rgb,
                alt=f"Ảnh đầu vào của {neutral_subject}",
            )
        return

    has_gradcam = _has_gradcam_signal(prediction.gradcam.heatmap)
    has_roi = _has_valid_roi(prediction)
    target_cls = prediction.gradcam.target_class_name
    roi_fallback = bool(prediction.roi_result.used_fallback) if prediction.roi_result is not None else False
    compare_base_rgb = prediction.effective_rgb if has_roi else prediction.input_rgb
    compare_base_lbl = (
        "Ảnh cắt ROI (+15% biên)"
        if (has_roi and not roi_fallback)
        else ("Ảnh gốc (giữ nguyên)" if has_roi else "Ảnh gốc")
    )

    view_options = ["Song song", "Ảnh gốc", "Grad-CAM"]
    if has_roi:
        view_options.append("ROI")

    last_key = f"last_{view_mode_key}"
    if last_key not in st.session_state or st.session_state[last_key] not in view_options:
        st.session_state[last_key] = view_options[0]

    with st.container(gap=None):
        with st.container(
            key=toolbar_key,
            horizontal=True,
            vertical_alignment="center",
            horizontal_alignment="distribute",
            border=False,
        ):
            st.html(
                f"""
                <div style="color: {_VIEWER_TEXT}; font-size: 0.8125rem; font-weight: 600;">
                    Khung xem ảnh soi da (chế độ dự phòng)
                </div>
                """
            )
            chosen_view = st.segmented_control(
                "Chế độ xem ảnh",
                options=view_options,
                default=st.session_state[last_key],
                label_visibility="collapsed",
                key=view_mode_key,
            )
            active_view = str(chosen_view) if chosen_view in view_options else str(st.session_state[last_key])
            st.session_state[last_key] = active_view

        with st.container(key=stage_key, border=False):
            if active_view == "Song song":
                if has_gradcam:
                    c1, c2 = st.columns(2, gap="small")
                    with c1:
                        _render_image(compare_base_rgb, alt=f"{compare_base_lbl} của {neutral_subject}")
                        _render_native_dark_caption(compare_base_lbl)
                    with c2:
                        _render_image(
                            prediction.gradcam.overlay_rgb,
                            alt=f"Bản đồ vùng chú ý Grad-CAM lớp {target_cls} của {neutral_subject}",
                        )
                        _render_native_dark_caption(f"Grad-CAM ({target_cls})")
                else:
                    _render_image(compare_base_rgb, alt=f"{compare_base_lbl} của {neutral_subject}")
                    _render_native_dark_caption(compare_base_lbl)
            elif active_view == "Ảnh gốc":
                _render_image(prediction.input_rgb, alt=f"Ảnh soi da gốc của {neutral_subject}")
                _render_native_dark_caption("Ảnh soi da gốc")
            elif active_view == "Grad-CAM":
                if has_gradcam:
                    _render_image(
                        prediction.gradcam.overlay_rgb,
                        alt=f"Bản đồ vùng chú ý Grad-CAM lớp {target_cls} của {neutral_subject}",
                    )
                    _render_native_dark_caption(f"Grad-CAM ({target_cls})")
                else:
                    _render_image(compare_base_rgb, alt=f"{compare_base_lbl} của {neutral_subject}")
                    _render_native_dark_caption(compare_base_lbl)
            elif active_view == "ROI" and has_roi and prediction.roi_mask is not None:
                contour_img = draw_mask_contour_overlay(prediction.input_rgb, prediction.roi_mask)
                roi_img = prediction.input_rgb if roi_fallback else prediction.effective_rgb
                roi_cap = (
                    "Ảnh gốc giữ nguyên (diện tích mặt nạ ngoài ngưỡng 3%-92%)"
                    if roi_fallback
                    else "Ảnh cắt ROI (+15% biên)"
                )
                c1, c2 = st.columns(2, gap="small")
                with c1:
                    _render_image(contour_img, alt=f"Đường viền phân đoạn Mini U-Net của {neutral_subject}")
                    _render_native_dark_caption("Viền phân đoạn Mini U-Net")
                with c2:
                    _render_image(roi_img, alt=f"{roi_cap} của {neutral_subject}")
                    _render_native_dark_caption(roi_cap)


def _render_gradcam_and_roi_notes(prediction: ScreeningPrediction) -> None:
    """Render honest Grad-CAM border focus status and Mini U-Net summary below the viewer."""
    has_signal = _has_gradcam_signal(prediction.gradcam.heatmap)
    border_pct = prediction.gradcam.border_focus_ratio * 100.0
    border_txt = f"{_fmt_vi_decimal(border_pct, 1)}%"
    target_cls = html.escape(prediction.gradcam.target_class_name)

    if not has_signal:
        st.html(
            f"""
            <div role="status" style="
                background-color: {_WARN_TINT};
                border: 1px solid {_WARN_BORDER};
                border-left: 3px solid {_WARN_AMBER};
                border-radius: 6px;
                padding: 7px 10px;
                margin-top: 6px;
                font-size: 0.8125rem;
                color: {_INK};
                line-height: 1.45;
                max-width: 580px;
            ">{html.escape(_EMPTY_GRADCAM_NOTICE_VI)}</div>
            """
        )
    elif border_pct >= _BORDER_FOCUS_WARN_PCT:
        st.html(
            f"""
            <div role="alert" style="
                background-color: {_WARN_TINT};
                border: 1px solid {_WARN_BORDER};
                border-left: 3px solid {_WARN_AMBER};
                border-radius: 6px;
                padding: 7px 10px;
                margin-top: 6px;
                font-size: 0.8125rem;
                color: {_INK};
                line-height: 1.45;
                max-width: 580px;
            ">
                <strong style="color: {_WARN_AMBER};">Cảnh báo chú ý vùng viền ({border_txt})</strong>:
                tỷ lệ tín hiệu Grad-CAM lớp {target_cls} ở dải viền 15% cao, cần kiểm tra nhiễu viền tối, thước đo hoặc tóc.
            </div>
            """
        )
    else:
        st.html(
            f"""
            <div style="
                font-size: 0.8125rem;
                color: {_MUTED};
                margin-top: 6px;
                line-height: 1.4;
                font-variant-numeric: tabular-nums;
                max-width: 580px;
            ">
                Grad-CAM lớp <strong style="color: {_INK};">{target_cls}</strong>:
                tỷ lệ tín hiệu dải viền 15% là
                <strong style="color: {_INK};">{border_txt}</strong>
                (không thay thế phân đoạn tổn thương).
            </div>
            """
        )

    if _has_valid_roi(prediction) and prediction.roi_result is not None:
        mask_txt = f"{_fmt_vi_decimal(prediction.roi_result.raw_area_ratio * 100.0, 1)}%"
        fb_note = (
            "giữ nguyên ảnh gốc do diện tích ngoài ngưỡng 3%-92%"
            if prediction.roi_result.used_fallback
            else "đã cắt ROI đệm biên 15%"
        )
        st.html(
            f"""
            <div style="
                font-size: 0.8125rem;
                color: {_MUTED};
                margin-top: 3px;
                line-height: 1.4;
                font-variant-numeric: tabular-nums;
                max-width: 580px;
            ">
                Mặt nạ Mini U-Net: <strong style="color: {_INK};">{mask_txt}</strong> ({fb_note}).
            </div>
            """
        )


def _render_viewer_column(
    prediction: ScreeningPrediction,
    *,
    instance_id: str,
    source_fingerprint: str,
    neutral_subject: str,
    key_suffix: str,
    ood_hold: bool,
) -> None:
    if is_ccv2_available():
        payload = _get_or_build_viewer_payload(
            prediction,
            instance_id=instance_id,
            source_fingerprint=source_fingerprint,
            neutral_subject=neutral_subject,
            ood_hold=ood_hold,
        )
        mounted = mount_dermoscopy_viewer(payload, key=f"ccv2_viewer_{key_suffix}")
        if not mounted:
            _render_native_viewer_fallback(
                prediction,
                neutral_subject=neutral_subject,
                toolbar_key="native_viewer_toolbar_ood_raw"
                if key_suffix.startswith("ood_raw")
                else "native_viewer_toolbar",
                stage_key=(
                    "native_viewer_stage_ood"
                    if ood_hold
                    else ("native_viewer_stage_ood_raw" if key_suffix.startswith("ood_raw") else "native_viewer_stage")
                ),
                view_mode_key=f"native_view_mode_{key_suffix}",
                ood_hold=ood_hold,
            )
    else:
        _render_native_viewer_fallback(
            prediction,
            neutral_subject=neutral_subject,
            toolbar_key="native_viewer_toolbar_ood_raw"
            if key_suffix.startswith("ood_raw")
            else "native_viewer_toolbar",
            stage_key=(
                "native_viewer_stage_ood"
                if ood_hold
                else ("native_viewer_stage_ood_raw" if key_suffix.startswith("ood_raw") else "native_viewer_stage")
            ),
            view_mode_key=f"native_view_mode_{key_suffix}",
            ood_hold=ood_hold,
        )

    if not ood_hold:
        _render_gradcam_and_roi_notes(prediction)


def _render_verdict_and_top3(
    prediction: ScreeningPrediction,
    *,
    min_sensitivity_target: float,
) -> None:
    # Compare raw unrounded floats for decision and equality wording; format with Vietnamese decimal comma.
    raw_p = float(prediction.p_refer)
    raw_tau = float(prediction.tau_star)
    raw_diff_pp = (raw_p - raw_tau) * 100.0
    p_pct = max(0.0, min(100.0, raw_p * 100.0))
    tau_pct = max(0.0, min(100.0, raw_tau * 100.0))
    tau_label_left = max(14.0, min(86.0, tau_pct))
    sens_pct = int(round(min_sensitivity_target * 100.0))

    p_str = _fmt_vi_pct(raw_p, 2)
    tau_str = _fmt_vi_pct(raw_tau, 2)

    if raw_p >= raw_tau:
        dot_color = _REFERRAL_RED
        verdict_color = _REFERRAL_RED_DARK
        bar_color = _REFERRAL_RED
        verdict_title = "Khuyến nghị chuyển khám chuyên khoa"
        if raw_p == raw_tau:
            explanation = (
                f"Bằng đúng ngưỡng khóa τ* = {tau_str} "
                f"(chênh lệch 0,00 điểm phần trăm, độ nhạy mục tiêu ≥ {sens_pct}%)."
            )
        else:
            explanation = (
                f"Cao hơn ngưỡng khóa {_fmt_pp_delta(raw_diff_pp)} (τ* = {tau_str}, độ nhạy mục tiêu ≥ {sens_pct}%)."
            )
    else:
        dot_color = _SUBTLE_INK
        verdict_color = _INK
        bar_color = _SUBTLE_INK
        verdict_title = "Dưới ngưỡng khuyến nghị chuyển khám"
        explanation = (
            f"Thấp hơn ngưỡng khóa {_fmt_pp_delta(raw_diff_pp)} "
            f"(τ* = {tau_str}). Vẫn cần khám bác sĩ nếu tổn thương thay đổi."
        )

    ood = prediction.ood
    ood_notice_html = ""
    if ood is None:
        ood_notice_html = (
            f'<div style="font-size: 0.8125rem; color: {_MUTED}; margin-top: 8px;">'
            "Chưa nạp bộ kiểm định ảnh ngoài phân phối (OOD)."
            "</div>"
        )
    elif ood.is_high_uncertainty:
        ent_txt = _fmt_vi_decimal(ood.normalized_entropy, 3) if ood.normalized_entropy is not None else "N/A"
        thr_txt = _fmt_vi_decimal(ood.entropy_threshold, 2)
        ood_notice_html = (
            f'<div role="status" style="'
            f"background-color: {_WARN_TINT}; border: 1px solid {_WARN_BORDER}; border-left: 3px solid {_WARN_AMBER}; "
            f'border-radius: 6px; padding: 8px 10px; margin-top: 10px; font-size: 0.84375rem; color: {_INK};">'
            f'<strong style="color: {_WARN_AMBER};">{html.escape(UNCERTAINTY_WARNING_MESSAGE)}</strong> '
            f'<span style="font-variant-numeric: tabular-nums; color: {_MUTED};">'
            f"(Entropy chuẩn hóa {ent_txt} vượt ngưỡng {thr_txt})."
            "</span></div>"
        )

    top3_rows: list[str] = []
    for rank, (cls_name, prob) in enumerate(prediction.top3, start=1):
        in_referral = cls_name in _REFERRAL_SET
        group_txt = "Chuyển khám" if in_referral else "Lành tính"
        group_color = _REFERRAL_RED_DARK if in_referral else _SUBTLE_INK
        bar_fill = _REFERRAL_RED if in_referral else "#6E7C84"
        pct_val = max(0.0, min(100.0, float(prob) * 100.0))
        pct_str = _fmt_vi_pct(float(prob), 2)
        short_vi = html.escape(_SHORT_CLASS_NAMES_VI[cls_name])
        border_bottom = f"1px solid {_BORDER_SOFT}" if rank < 3 else "none"
        pct_weight = "700" if rank == 1 else "600"
        pct_size = "1.0625rem" if rank == 1 else "0.9375rem"

        top3_rows.append(
            f"""
            <div style="
                padding: 9px 0;
                border-bottom: {border_bottom};
            ">
                <div style="
                    display: grid;
                    grid-template-columns: 20px minmax(0, 1fr) auto;
                    align-items: baseline;
                    column-gap: 8px;
                ">
                    <span style="
                        font-size: 0.8125rem;
                        font-weight: 600;
                        color: {_SUBTLE_INK};
                        font-variant-numeric: tabular-nums;
                    ">{rank}.</span>
                    <div style="min-width: 0; line-height: 1.35;">
                        <span style="font-size: 0.9375rem; font-weight: 600; color: {_INK};">
                            {html.escape(cls_name)}
                        </span>
                        <span style="font-size: 0.875rem; color: {_MUTED}; margin-left: 4px;">
                            {short_vi}
                        </span>
                        <span style="
                            display: inline-block;
                            margin-left: 8px;
                            font-size: 0.78125rem;
                            font-weight: 500;
                            color: {group_color};
                        ">{group_txt}</span>
                    </div>
                    <span style="
                        font-size: {pct_size};
                        font-weight: {pct_weight};
                        color: {group_color if in_referral else _INK};
                        font-variant-numeric: tabular-nums;
                        white-space: nowrap;
                        text-align: right;
                    ">{pct_str}</span>
                </div>
                <div style="
                    margin: 6px 0 0 28px;
                    height: 4px;
                    background: {_TRACK_BG};
                    border-radius: 2px;
                    overflow: hidden;
                ">
                    <div style="width: {pct_val:.4f}%; height: 100%; background: {bar_fill}; border-radius: 2px;"></div>
                </div>
            </div>
            """
        )

    st.html(
        f"""
        <section aria-label="Kết quả sàng lọc chính" style="
            background-color: {_BG_WHITE};
            font-family: {_SANS_FONT};
            max-width: 620px;
        ">
            <div role="status" style="padding: 2px 0 14px 0; border-bottom: 1px solid {_BORDER};">
                <div style="display: flex; align-items: center; gap: 9px;">
                    <span aria-hidden="true" style="
                        width: 9px;
                        height: 9px;
                        border-radius: 50%;
                        background-color: {dot_color};
                        flex-shrink: 0;
                    "></span>
                    <div style="
                        font-size: 1.1875rem;
                        font-weight: 600;
                        letter-spacing: -0.015em;
                        color: {verdict_color};
                        line-height: 1.3;
                    ">{verdict_title}</div>
                </div>

                <div style="margin-top: 12px;" aria-label="Thước đo xác suất chuyển khám từ 0 đến 100 phần trăm">
                    <div style="
                        display: flex;
                        flex-wrap: wrap;
                        justify-content: space-between;
                        align-items: baseline;
                        gap: 4px 12px;
                        margin-bottom: 7px;
                    ">
                        <span style="font-size: 0.84375rem; color: {_MUTED};">
                            Xác suất chuyển khám (MEL, BCC, SCC, AK)
                        </span>
                        <span style="
                            font-size: 1.75rem;
                            font-weight: 700;
                            letter-spacing: -0.02em;
                            color: {verdict_color};
                            line-height: 1.05;
                            font-variant-numeric: tabular-nums;
                        ">{p_str}</span>
                    </div>
                    <div style="position: relative; height: 20px; display: flex; align-items: center;">
                        <div style="
                            position: relative;
                            width: 100%;
                            height: 6px;
                            background: {_TRACK_BG};
                            border-radius: 3px;
                        ">
                            <div style="
                                position: absolute;
                                left: 0;
                                top: 0;
                                bottom: 0;
                                width: {p_pct:.4f}%;
                                background: {bar_color};
                                border-radius: 3px;
                            "></div>
                        </div>
                        <div
                            title="Ngưỡng khóa τ* = {tau_str}"
                            style="
                                position: absolute;
                                left: {tau_pct:.4f}%;
                                top: 1px;
                                bottom: 1px;
                                width: 2px;
                                transform: translateX(-50%);
                                background: {_INK};
                            "
                        >
                            <span style="
                                position: absolute;
                                top: -2px;
                                left: 50%;
                                width: 6px;
                                height: 6px;
                                background: {_INK};
                                transform: translateX(-50%) rotate(45deg);
                            "></span>
                        </div>
                        <div
                            title="Xác suất chuyển khám = {p_str}"
                            style="
                                position: absolute;
                                left: {p_pct:.4f}%;
                                top: 50%;
                                width: 12px;
                                height: 12px;
                                border-radius: 50%;
                                background: {bar_color};
                                border: 2px solid {_BG_WHITE};
                                box-shadow: 0 0 0 1.5px {bar_color};
                                transform: translate(-50%, -50%);
                            "
                        ></div>
                    </div>
                    <div style="
                        position: relative;
                        height: 18px;
                        margin-top: 2px;
                        font-size: 0.78125rem;
                        color: {_SUBTLE_INK};
                        font-variant-numeric: tabular-nums;
                    ">
                        <span style="position: absolute; left: 0;">0%</span>
                        <span style="
                            position: absolute;
                            left: {tau_label_left:.2f}%;
                            transform: translateX(-50%);
                            color: {_INK};
                            font-weight: 600;
                            white-space: nowrap;
                        ">τ* = {tau_str}</span>
                        <span style="position: absolute; right: 0;">100%</span>
                    </div>
                </div>

                <div style="
                    font-size: 0.875rem;
                    color: {_MUTED};
                    line-height: 1.45;
                    margin-top: 8px;
                    font-variant-numeric: tabular-nums;
                ">{html.escape(explanation)}</div>
                {ood_notice_html}
            </div>

            <div style="padding: 12px 0 4px 0;">
                <div style="
                    font-size: 0.875rem;
                    font-weight: 600;
                    color: {_INK};
                    margin-bottom: 2px;
                ">Top 3 chẩn đoán khả dĩ</div>
                <div>{"".join(top3_rows)}</div>
            </div>
        </section>
        """
    )


def _render_eight_class_section(prediction: ScreeningPrediction, *, key_suffix: str) -> None:
    echarts_fn = getattr(st, "echarts_chart", None)
    top1_cls, top1_prob = prediction.top3[0]
    chart_alt = (
        f"Phân bố xác suất đã hiệu chỉnh 8 lớp tổn thương da, cao nhất là {top1_cls} ({_fmt_vi_pct(float(top1_prob), 2)}), "
        f"tổng xác suất chuyển khám {_fmt_vi_pct(prediction.p_refer, 2)} so với ngưỡng khóa {_fmt_vi_pct(prediction.tau_star, 2)}"
    )

    if callable(echarts_fn):
        order = sorted(range(len(CLASS_NAMES)), key=lambda i: float(prediction.calibrated_probs[i]))
        y_labels = [f"{CLASS_NAMES[i]} ({_SHORT_CLASS_NAMES_VI[CLASS_NAMES[i]]})" for i in order]
        bar_items: list[dict[str, Any]] = []
        for idx in order:
            cls_name = CLASS_NAMES[idx]
            prob_val = float(prediction.calibrated_probs[idx])
            pct = round(prob_val * 100.0, 2)
            in_referral = cls_name in _REFERRAL_SET
            bar_items.append(
                {
                    "value": pct,
                    "name": f"{cls_name} ({'Chuyển khám' if in_referral else 'Lành tính'})",
                    "itemStyle": {
                        "color": _REFERRAL_RED if in_referral else "#6E7C84",
                        "borderRadius": [0, 3, 3, 0],
                    },
                    "label": {
                        "show": True,
                        "position": "right",
                        "formatter": _fmt_vi_pct(prob_val, 2),
                        "color": _INK,
                        "fontSize": 12,
                    },
                }
            )

        option: dict[str, Any] = {
            "animation": False,
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "grid": {"left": 8, "right": 60, "top": 8, "bottom": 24, "containLabel": True},
            "xAxis": {
                "type": "value",
                "min": 0,
                "max": 100,
                "interval": 25,
                "axisLabel": {"formatter": "{value}%", "color": _SUBTLE_INK, "fontSize": 12},
                "splitLine": {"lineStyle": {"color": _BORDER_SOFT}},
            },
            "yAxis": {
                "type": "category",
                "data": y_labels,
                "axisLine": {"lineStyle": {"color": _BORDER}},
                "axisTick": {"show": False},
                "axisLabel": {"color": _INK, "fontWeight": 500, "fontSize": 12},
            },
            "series": [
                {
                    "name": "Xác suất hiệu chỉnh",
                    "type": "bar",
                    "barWidth": 14,
                    "showBackground": True,
                    "backgroundStyle": {"color": _BG_SUBTLE, "borderRadius": 3},
                    "data": bar_items,
                }
            ],
        }
        echarts_kwargs: dict[str, Any] = {"height": 260, "key": f"prob_chart_{key_suffix}"}
        if _supports_kwarg(echarts_fn, "alt"):
            echarts_kwargs["alt"] = chart_alt
        echarts_fn(option, **echarts_kwargs)
    else:
        fig = build_probability_bar_figure(
            prediction.calibrated_probs,
            temperature=prediction.temperature,
            tau_star=prediction.tau_star,
            p_refer=prediction.p_refer,
        )
        pyplot_kwargs: dict[str, Any] = {"width": "stretch"}
        if _supports_kwarg(st.pyplot, "alt"):
            pyplot_kwargs["alt"] = chart_alt
        try:
            st.pyplot(fig, **pyplot_kwargs)
        finally:
            fig.clear()

    order_desc = sorted(range(len(CLASS_NAMES)), key=lambda i: float(prediction.calibrated_probs[i]), reverse=True)
    prob_df = pd.DataFrame(
        [
            {
                "Lớp": CLASS_NAMES[idx],
                "Tên lâm sàng": CLASS_LABELS_VI[CLASS_NAMES[idx]],
                "Nhóm": "Chuyển khám" if CLASS_NAMES[idx] in _REFERRAL_SET else "Lành tính",
                "Xác suất hiệu chỉnh": _fmt_vi_pct(float(prediction.calibrated_probs[idx]), 2),
            }
            for idx in order_desc
        ]
    )
    _render_table(prob_df, alt="Bảng xác suất hiệu chỉnh 8 lớp tổn thương da")


def _render_kv_rows(rows: list[tuple[str, str]]) -> None:
    items_html = "".join(
        f"""
        <div style="
            display: grid;
            grid-template-columns: minmax(136px, 200px) minmax(0, 1fr);
            gap: 4px 14px;
            padding: 7px 0;
            border-bottom: 1px solid {_BORDER_SOFT};
            font-size: 0.84375rem;
            line-height: 1.45;
        ">
            <span style="color: {_MUTED};">{html.escape(label)}</span>
            <span style="color: {_INK}; min-width: 0; overflow-wrap: anywhere; font-variant-numeric: tabular-nums;">
                {value_html}
            </span>
        </div>
        """
        for label, value_html in rows
    )
    st.html(f'<div style="font-family: {_SANS_FONT};">{items_html}</div>')


def _mono_span(text: str) -> str:
    return f'<span style="font-family: {_MONO_FONT}; font-variant-numeric: tabular-nums;">{html.escape(text)}</span>'


def _render_technical_details(bundle: LoadedScreeningBundle, prediction: ScreeningPrediction) -> None:
    ood_html = "Chưa nạp bộ kiểm định OOD"
    if prediction.ood is not None:
        ent_txt = (
            _fmt_vi_decimal(prediction.ood.normalized_entropy, 3)
            if prediction.ood.normalized_entropy is not None
            else "N/A"
        )
        ood_html = _mono_span(
            f"Cosine {_fmt_vi_decimal(prediction.ood.cosine_distance, 4)} / ngưỡng {_fmt_vi_decimal(prediction.ood.cosine_threshold, 4)}; "
            f"Mahalanobis ({prediction.ood.nearest_class_name}) {_fmt_vi_decimal(prediction.ood.maha_distance, 2)} / ngưỡng {_fmt_vi_decimal(prediction.ood.maha_threshold, 2)}; "
            f"Entropy {ent_txt} / ngưỡng {_fmt_vi_decimal(prediction.ood.entropy_threshold, 2)}"
        )

    age_vi = _format_age_vi(
        prediction.metadata_used.get("age_approx"),
        median_age=bundle.metadata_preprocessor.age_median_,
    )
    sex_vi = _format_metadata_value_vi(prediction.metadata_used.get("sex"), _SEX_CLEAN_LABELS)
    site_vi = _format_metadata_value_vi(prediction.metadata_used.get("anatom_site_general"), _SITE_CLEAN_LABELS)

    rows: list[tuple[str, str]] = [
        (
            "Tổ hợp mô hình",
            _mono_span(
                f"{bundle.model_id}, {len(bundle.classifiers)} checkpoint, "
                f"TTA 4x: {'bật' if prediction.use_tta else 'tắt'}, {bundle.device}, {prediction.infer_time_ms:.0f} ms"
            ),
        ),
        (
            "Hiệu chỉnh và ngưỡng khóa",
            _mono_span(
                f"T* = {_fmt_vi_decimal(prediction.temperature, 6)}, "
                f"τ* = {_fmt_vi_pct(prediction.tau_star, 2)} ({_fmt_vi_decimal(prediction.tau_star, 6)})"
            ),
        ),
        (
            "Grad-CAM",
            _mono_span(
                f"Lớp mục tiêu: {prediction.gradcam.target_class_name}, tầng: {prediction.gradcam.target_layer_name}"
            ),
        ),
        ("Chỉ số OOD", ood_html),
        ("Siêu dữ liệu đưa vào", html.escape(f"Tuổi: {age_vi}; giới tính: {sex_vi}; vị trí: {site_vi}")),
    ]
    if _has_valid_roi(prediction) and prediction.roi_result is not None:
        roi_status = (
            "Giữ ảnh gốc (ngoài ngưỡng 3%-92%)" if prediction.roi_result.used_fallback else "Đã cắt ROI (+15% biên)"
        )
        rows.append(
            (
                "Mini U-Net ROI",
                html.escape(
                    f"Diện tích mặt nạ {_fmt_vi_decimal(prediction.roi_result.raw_area_ratio * 100.0, 1)}%, "
                    f"trạng thái: {roi_status}"
                ),
            )
        )
    _render_kv_rows(rows)


def _render_reference_comparison(
    prediction: ScreeningPrediction,
    *,
    selected_case: dict[str, Any],
    sample_cases_meta: dict[str, Any],
    analysis_config: dict[str, Any],
    effective_case_meta: dict[str, Any],
    reference_case_meta: dict[str, Any],
    has_case_meta_override: bool,
) -> None:
    """Compare live prediction to true_label and true_is_referral separately and label stored baseline."""
    true_label = str(selected_case["true_label"])
    true_is_referral = bool(selected_case.get("true_is_referral", true_label in _REFERRAL_SET))
    live_label = prediction.predicted_class
    live_refer = bool(prediction.refer_recommended)

    label_match = live_label == true_label
    label_cmp_text = (
        f"Khớp nhãn lớp ({live_label} = {true_label})"
        if label_match
        else f"Khác nhãn lớp (dự đoán trực tiếp {live_label}, nhãn tham chiếu {true_label})"
    )

    if live_refer and true_is_referral:
        referral_cmp_text = "Khớp quyết định chuyển khám (dương tính đúng)"
    elif not live_refer and not true_is_referral:
        referral_cmp_text = "Khớp dưới ngưỡng chuyển khám (âm tính đúng)"
    elif live_refer and not true_is_referral:
        referral_cmp_text = "Chuyển khám dư so với nhãn lành tính (dương tính giả)"
    else:
        referral_cmp_text = "Lọt dưới ngưỡng chuyển khám so với nhóm cần chuyển khám (âm tính giả)"

    exp = selected_case["expected_prediction"]
    baseline_model = str(sample_cases_meta.get("model_id", "ensemble_4models_tta4x"))
    baseline_refer = "Khuyến nghị chuyển khám" if bool(exp["refer_recommended"]) else "Dưới ngưỡng chuyển khám"
    baseline_s_refer = _fmt_vi_pct(float(exp["s_refer"]), 2)
    note_vi = _normalize_tau_text(str(selected_case["clinical_note_vi"]))

    omit_all_meta = bool(analysis_config["omit_all_meta"])
    diff_notes: list[str] = []
    if not bool(analysis_config["use_tta"]):
        diff_notes.append("đang tắt TTA 4x")
    if bool(analysis_config["use_mini_unet_roi"]):
        diff_notes.append("đang bật cắt ROI Mini U-Net")
    if omit_all_meta:
        diff_notes.append("đang bỏ trống siêu dữ liệu")
    elif has_case_meta_override:
        diff_notes.append("đã chỉnh sửa thông tin lâm sàng của ca")
    diff_suffix = (
        f" Lưu ý: cấu hình trực tiếp hiện khác cấu hình chuẩn ({', '.join(diff_notes)})." if diff_notes else ""
    )

    rows: list[tuple[str, str]] = [
        ("Đối chiếu lớp dự đoán (Top-1)", html.escape(label_cmp_text)),
        ("Đối chiếu quyết định chuyển khám", html.escape(referral_cmp_text)),
        (
            "Nhãn tham chiếu (tập test)",
            html.escape(
                f"{true_label} ({CLASS_LABELS_VI[true_label]}), "
                f"nhóm tham chiếu: {'cần chuyển khám' if true_is_referral else 'lành tính'}"
            ),
        ),
        ("Mã ảnh và cụm tổn thương", _mono_span(f"{selected_case['image']}, cụm {selected_case['cluster_id']}")),
        ("Tình huống minh họa", html.escape(str(selected_case["title_vi"]))),
        ("Ghi chú lâm sàng", html.escape(note_vi)),
    ]

    if omit_all_meta or has_case_meta_override:
        live_meta_txt = _format_inline_metadata(
            age=effective_case_meta.get("age_approx"),
            sex=effective_case_meta.get("sex"),
            site=effective_case_meta.get("anatom_site_general"),
            omitted=omit_all_meta,
        )
        ref_meta_txt = _format_inline_metadata(
            age=reference_case_meta.get("age_approx"),
            sex=reference_case_meta.get("sex"),
            site=reference_case_meta.get("anatom_site_general"),
            omitted=False,
        )
        rows.append(
            (
                "Thông tin lâm sàng trực tiếp so với gốc ca mẫu",
                html.escape(f"Trực tiếp: {live_meta_txt}; gốc ca mẫu: {ref_meta_txt}."),
            )
        )

    rows.append(
        (
            f"Dự đoán lưu sẵn theo cấu hình chuẩn ({baseline_model}, TTA 4x, ảnh đầy đủ, kèm siêu dữ liệu mẫu)",
            html.escape(
                f"Top-1 lưu sẵn: {exp['pred_label']}, p_refer lưu sẵn: {baseline_s_refer}, "
                f"kết luận lưu sẵn: {baseline_refer}. Đây là mốc tham chiếu tĩnh, không phải đầu ra trực tiếp.{diff_suffix}"
            ),
        )
    )
    _render_kv_rows(rows)


def _render_ood_mode_exit_buttons(
    available_cases: list[dict[str, Any]],
    *,
    prefer_primary_exit: bool,
) -> None:
    """Render consistent return-to-case and upload exit actions for bundled OOD mode."""
    if available_cases and st.button(
        "Về ca mẫu",
        key="ood_back_to_cases_btn",
        type="primary" if prefer_primary_exit else "secondary",
    ):
        valid_ids = {str(item["case_id"]) for item in available_cases}
        saved_id = st.session_state.get("selected_case_id")
        target_id = str(saved_id) if saved_id in valid_ids else _choose_default_case_id(available_cases)
        if target_id is not None:
            _switch_to_case(target_id)
            st.rerun()
    if st.button(
        "Tải ảnh soi da",
        key="ood_pick_upload_btn",
        type="primary" if (prefer_primary_exit and not available_cases) else "secondary",
    ):
        _switch_to_upload(clear_existing=True)
        st.rerun()


def _render_ood_hold_outcome(
    bundle: LoadedScreeningBundle,
    prediction: ScreeningPrediction,
    *,
    input_mode: str,
    available_cases: list[dict[str, Any]],
    instance_id: str,
    reveal_scope_key: str,
    source_fingerprint: str,
    neutral_subject: str,
) -> None:
    detector_ood_flagged = bool(prediction.ood is not None and prediction.ood.is_ood)
    if detector_ood_flagged:
        alert_title = OOD_WARNING_MESSAGE
        alert_body = "Không hiển thị kết quả cho ảnh này. Hãy chọn ảnh chụp bằng đèn soi da."
    elif prediction.ood is None:
        alert_title = "Ảnh mẫu minh họa ngoài phân phối (không phải ảnh soi da)"
        alert_body = (
            "Không hiển thị kết luận sàng lọc cho ảnh mẫu minh họa đã biết này. "
            "Chưa nạp bộ kiểm định OOD nên cảnh báo này dựa trên mẫu minh họa có sẵn, "
            "không phải kết quả phát hiện tự động. Hãy chọn ảnh chụp bằng đèn soi da."
        )
    else:
        alert_title = "Ảnh mẫu minh họa ngoài phân phối (không phải ảnh soi da)"
        alert_body = (
            "Không hiển thị kết luận sàng lọc cho ảnh mẫu minh họa đã biết này. "
            "Bộ kiểm định OOD không gắn cờ tự động ở lần chạy này, nhưng kết quả vẫn bị chặn "
            "vì đây là ảnh mẫu minh họa ngoài phân phối. Hãy chọn ảnh chụp bằng đèn soi da."
        )

    st.html(
        f"""
        <section role="alert" aria-label="Cảnh báo ảnh ngoài phân phối OOD" style="
            background-color: {_BG_WHITE};
            padding: 4px 0 12px 0;
            font-family: {_SANS_FONT};
            max-width: 620px;
        ">
            <div style="display: flex; align-items: flex-start; gap: 10px;">
                <span
                    aria-hidden="true"
                    data-ood-icon="true"
                    style="
                        display: inline-flex;
                        align-items: center;
                        justify-content: center;
                        width: 20px;
                        height: 20px;
                        border-radius: 50%;
                        border: 1.75px solid #9A5B00;
                        color: #9A5B00;
                        font-size: 0.8125rem;
                        font-weight: 700;
                        line-height: 1;
                        flex-shrink: 0;
                        margin-top: 3px;
                    "
                >!</span>
                <div style="min-width: 0;">
                    <div style="
                        font-size: 1.1875rem;
                        font-weight: 600;
                        letter-spacing: -0.015em;
                        color: {_INK};
                        line-height: 1.35;
                    ">
                        {html.escape(alert_title)}
                    </div>
                    <div style="
                        font-size: 0.9375rem;
                        color: {_MUTED};
                        margin-top: 8px;
                        line-height: 1.5;
                    ">
                        {html.escape(alert_body)}
                    </div>
                </div>
            </div>
        </section>
        """
    )

    if input_mode == "upload":
        with st.container(key="ood_recovery_actions", horizontal=True, gap="small"):
            if st.button("Chọn ảnh khác", key="ood_pick_upload_btn", type="primary"):
                _switch_to_upload(clear_existing=True)
                st.rerun()
    elif input_mode == "ood":
        with st.container(key="ood_recovery_actions", horizontal=True, gap="small"):
            _render_ood_mode_exit_buttons(available_cases, prefer_primary_exit=True)

    st.html(f'<hr style="border: none; border-top: 1px solid {_BORDER}; margin: 14px 0 10px 0; max-width: 620px;" />')
    show_ood_raw = st.toggle(
        "Chi tiết kỹ thuật OOD (chỉ kiểm chứng, không dùng lâm sàng)",
        value=False,
        key=f"ood_optin_tech_{reveal_scope_key}",
    )
    if show_ood_raw:
        with st.container(border=False):
            st.caption(
                f"Chỉ phục vụ kiểm chứng kỹ thuật OOD, không dùng lâm sàng: p_refer thô = {_fmt_vi_pct(prediction.p_refer, 2)} "
                f"(ngưỡng khóa τ* = {_fmt_vi_pct(prediction.tau_star, 2)})."
            )
            _render_technical_details(bundle, prediction)
            st.space("small")
            _render_gradcam_and_roi_notes(prediction)
            st.space("small")
            _render_eight_class_section(prediction, key_suffix=f"ood_raw_{instance_id}")
            st.space("small")
            _render_viewer_column(
                prediction,
                instance_id=f"ood_raw_{instance_id}",
                source_fingerprint=source_fingerprint,
                neutral_subject=neutral_subject,
                key_suffix=f"ood_raw_{reveal_scope_key}",
                ood_hold=False,
            )


@st.fragment
def _render_outcome_fragment(
    bundle: LoadedScreeningBundle,
    prediction: ScreeningPrediction,
    *,
    instance_id: str,
    reveal_scope_key: str,
    selected_case: dict[str, Any] | None,
    sample_cases_payload: dict[str, Any] | None,
    analysis_config: dict[str, Any],
    effective_case_meta: dict[str, Any],
    reference_case_meta: dict[str, Any],
    has_case_meta_override: bool,
) -> None:
    """Isolate right-column cosmetic toggles (reference reveal, expanders) from the photo viewer."""
    with st.container(key="outcome_stack", gap="small", border=False):
        _render_verdict_and_top3(prediction, min_sensitivity_target=bundle.min_sensitivity_target)

        if selected_case is not None and sample_cases_payload is not None:
            reveal_ref = st.toggle(
                "Đối chiếu nhãn tham chiếu",
                value=False,
                key=f"reveal_ref_{reveal_scope_key}",
            )
            if reveal_ref:
                with st.container(border=False):
                    _render_reference_comparison(
                        prediction,
                        selected_case=selected_case,
                        sample_cases_meta=sample_cases_payload,
                        analysis_config=analysis_config,
                        effective_case_meta=effective_case_meta,
                        reference_case_meta=reference_case_meta,
                        has_case_meta_override=has_case_meta_override,
                    )

        with st.expander("Phân bố 8 lớp đã hiệu chỉnh", expanded=False):
            _render_eight_class_section(prediction, key_suffix=f"main_{instance_id}")

        with st.expander("Thông số kỹ thuật", expanded=False):
            _render_technical_details(bundle, prediction)


def _lookup_cached_prediction(cache_key: tuple[Any, ...]) -> tuple[bool, ScreeningPrediction | None, str | None]:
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


def _compute_and_cache_prediction(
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
    is_upload = bool(cache_key and str(cache_key[0]).startswith("upload:"))
    cache_name = "upload_prediction_cache" if is_upload else "prediction_cache"
    error_name = "upload_prediction_errors" if is_upload else "prediction_errors"
    max_entries = _MAX_UPLOAD_CACHE_ENTRIES if is_upload else _MAX_SESSION_CACHE_ENTRIES

    cache: dict[tuple[Any, ...], ScreeningPrediction] = st.session_state[cache_name]
    errors: dict[tuple[Any, ...], str] = st.session_state[error_name]

    try:
        prediction = predict_single_image(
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


def _handle_case_strip_select() -> None:
    """Process CCv2 thumbnail strip clicks immediately inside the callback before rerun."""
    comp_val = st.session_state.get("case_thumbnail_strip")
    if comp_val is None:
        return
    sel = getattr(comp_val, "select", None)
    if sel is None and isinstance(comp_val, dict):
        sel = comp_val.get("select")
    if not isinstance(sel, dict):
        return
    event_id = str(sel.get("event_id", "")).strip()
    if not event_id:
        seq = int(sel.get("seq", 0))
        if seq <= 0:
            return
        event_id = f"seq:{seq}"
    if event_id == str(st.session_state.get("last_strip_select_event_id", "")):
        return
    st.session_state["last_strip_select_event_id"] = event_id

    kind = str(sel.get("kind", ""))
    if kind == "case" and sel.get("case_id"):
        _switch_to_case(str(sel["case_id"]))
        st.session_state["strip_scroll_nonce"] = int(st.session_state.get("strip_scroll_nonce", 0)) + 1
    elif kind == "ood":
        _switch_to_ood()
        st.session_state["strip_scroll_nonce"] = int(st.session_state.get("strip_scroll_nonce", 0)) + 1
    elif kind == "library":
        st.session_state["active_panel"] = "library"


def _build_case_strip_payload(
    available_cases: list[dict[str, Any]],
    *,
    active_case_id: str | None,
    is_ood_active: bool,
) -> dict[str, Any]:
    case_items: list[dict[str, Any]] = []
    for item in available_cases:
        img_path: Path = item["image_path"]
        try:
            mtime_ns = img_path.stat().st_mtime_ns
        except OSError:
            mtime_ns = 0
        thumb_src = _get_cached_thumbnail_uri(str(img_path), mtime_ns)
        case_items.append(
            {
                "caseId": str(item["case_id"]),
                "label": str(item["neutral_label"]),
                "shortNum": f"{int(item['slot']):02d}",
                "thumbSrc": thumb_src,
            }
        )

    ood_item: dict[str, Any] | None = None
    if DEFAULT_OOD_SAMPLE_IMAGE_PATH.is_file():
        try:
            ood_mtime = DEFAULT_OOD_SAMPLE_IMAGE_PATH.stat().st_mtime_ns
        except OSError:
            ood_mtime = 0
        ood_item = {
            "thumbSrc": _get_cached_thumbnail_uri(str(DEFAULT_OOD_SAMPLE_IMAGE_PATH), ood_mtime),
        }

    return {
        "cases": case_items,
        "ood": ood_item,
        "activeCaseId": active_case_id,
        "isOodActive": is_ood_active,
        "scrollNonce": int(st.session_state.get("strip_scroll_nonce", 0)),
    }


def _render_native_thumbnail_strip(
    available_cases: list[dict[str, Any]],
    *,
    active_case_id: str | None,
    is_ood_active: bool,
) -> None:
    """Compact native strip fallback when CCv2 is unavailable."""
    st.html(f'<hr style="border: none; border-top: 1px solid {_BORDER}; margin: 18px 0 10px 0;" />')
    with st.container(key="thumbnail_rail", border=False):
        st.caption("Chuyển nhanh ca mẫu")

        with st.container(horizontal=True, gap="small"):
            for item in available_cases:
                slot = int(item["slot"])
                neutral_label = str(item["neutral_label"])
                is_active = active_case_id == item["case_id"]
                if st.button(
                    neutral_label,
                    key=f"rail_ca_{slot:02d}",
                    type="primary" if is_active else "secondary",
                ):
                    _switch_to_case(str(item["case_id"]))
                    st.rerun()
            if DEFAULT_OOD_SAMPLE_IMAGE_PATH.is_file() and st.button(
                "Mẫu OOD",
                key="rail_open_ood",
                type="primary" if is_ood_active else "secondary",
            ):
                _switch_to_ood()
                st.rerun()


def _render_thumbnail_rail(available_cases: list[dict[str, Any]]) -> None:
    if not available_cases and not DEFAULT_OOD_SAMPLE_IMAGE_PATH.is_file():
        return

    active_case_id = (
        str(st.session_state["selected_case_id"])
        if st.session_state.get("input_mode") == "case" and st.session_state.get("selected_case_id")
        else None
    )
    is_ood_active = st.session_state.get("input_mode") == "ood"

    if is_ccv2_available():
        payload = _build_case_strip_payload(
            available_cases,
            active_case_id=active_case_id,
            is_ood_active=is_ood_active,
        )
        mounted = mount_case_strip(
            payload,
            key="case_thumbnail_strip",
            on_select_change=_handle_case_strip_select,
        )
        if mounted is not None:
            return

    _render_native_thumbnail_strip(
        available_cases,
        active_case_id=active_case_id,
        is_ood_active=is_ood_active,
    )


def _render_workspace_footer(bundle: LoadedScreeningBundle) -> None:
    st.html(
        f"""
        <footer style="
            border-top: 1px solid {_BORDER};
            margin-top: 16px;
            padding-top: 10px;
            font-family: {_SANS_FONT};
            font-size: 0.8125rem;
            color: {_SUBTLE_INK};
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            gap: 6px 16px;
            font-variant-numeric: tabular-nums;
        ">
            <span>Ngưỡng khóa τ* = {_fmt_vi_pct(bundle.tau_star, 2)}, hiệu chỉnh nhiệt độ T* = {_fmt_vi_decimal(bundle.temperature, 3)}.</span>
            <span>Nguồn dữ liệu: ISIC 2019 (HAM10000, BCN20000, MSK), giấy phép CC BY-NC 4.0.</span>
        </footer>
        """
    )


def main() -> None:
    """Render the redesigned single-workspace dermoscopy screening application."""
    st.set_page_config(
        page_title="Sàng lọc tổn thương da từ ảnh soi da (ML13)",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_scoped_styles()

    sample_cases_payload = _load_sample_cases_safe()
    available_cases = _build_available_curated_cases(sample_cases_payload)
    _ensure_session_defaults(None, available_cases)

    with st.container(key="workstation_shell", border=False):
        # Render top bar and mandatory disclaimer first so they appear immediately in every state.
        _render_top_bar(
            has_curated_cases=bool(available_cases),
            bundle_ready=True,
            input_mode=str(st.session_state["input_mode"]),
        )
        _render_clinical_disclaimer()

        try:
            bundle = _get_cached_bundle()
        except Exception as exc:
            st.error(
                f"Chưa nạp được bộ mô hình và cấu hình khóa trong thư mục `models/`: {exc}\n\n"
                "Kiểm tra các tệp `calibration_temp.json`, `referral_config.json`, `metadata_preprocessor.joblib`, "
                "`convnext_multimodal_best.pt`, `effb0_multimodal_best.pt`, `w3_3_effb0_weighted_sampler.pt`, "
                "`resnet50_multimodal_best.pt`, `ood_detector.npz` và `mini_unet.pt` theo hướng dẫn trong `README.md`."
            )
            if st.button("Thử nạp lại mô hình", key="retry_bundle_load_btn", type="primary"):
                _get_cached_bundle.clear()
                st.rerun()
            return

        if not st.session_state.get("analysis_config_synced_with_bundle", False):
            st.session_state["analysis_config"]["use_tta"] = bool(bundle.default_use_tta)
            if bundle.mini_unet is None:
                st.session_state["analysis_config"]["use_mini_unet_roi"] = False
            st.session_state["analysis_config_synced_with_bundle"] = True
        elif bundle.mini_unet is None:
            st.session_state["analysis_config"]["use_mini_unet_roi"] = False

        for warn_msg in bundle.warnings:
            st.warning(warn_msg)

        active_panel = st.session_state.get("active_panel")
        if active_panel == "settings":
            _open_settings_panel(bundle)
        elif active_panel == "library":
            _open_library_panel(available_cases)

        input_mode = str(st.session_state["input_mode"])
        analysis_config: dict[str, Any] = dict(st.session_state["analysis_config"])
        omit_all_meta = bool(analysis_config["omit_all_meta"])

        current_case_item: dict[str, Any] | None = None
        selected_case: dict[str, Any] | None = None
        selected_rgb: NDArray[np.uint8] | None = None
        age_input: float | None = None
        sex_input: str | None = None
        site_input: str | None = None
        effective_case_meta: dict[str, Any] = {"age_approx": None, "sex": None, "anatom_site_general": None}
        reference_case_meta: dict[str, Any] = {"age_approx": None, "sex": None, "anatom_site_general": None}
        has_case_meta_override = False
        source_fingerprint = ""
        neutral_subject = "ảnh soi da"
        upload_state: dict[str, Any] | None = st.session_state.get("upload_state")

        if input_mode == "case":
            selected_id = st.session_state.get("selected_case_id")
            current_case_item = next((it for it in available_cases if it["case_id"] == selected_id), None)
            if current_case_item is None and available_cases:
                current_case_item = available_cases[0]
                st.session_state["selected_case_id"] = current_case_item["case_id"]
            if current_case_item is not None:
                selected_case = current_case_item["entry"]
                neutral_subject = str(current_case_item["neutral_label"])
                source_fingerprint = f"case:{current_case_item['case_id']}"
                try:
                    selected_rgb = load_rgb_image(current_case_item["image_path"])
                except Exception:
                    # Never expose underlying sample paths or exception details that can leak the reference label.
                    st.error(
                        f"Không thể đọc tệp ảnh của {neutral_subject}. "
                        "Vui lòng kiểm tra dữ liệu ca mẫu cục bộ hoặc chuyển sang mục Tải ảnh."
                    )
                    selected_rgb = None
                effective_case_meta, reference_case_meta, has_case_meta_override = _resolve_case_metadata(
                    str(current_case_item["case_id"]),
                    selected_case,
                )
                if not omit_all_meta:
                    age_input = effective_case_meta.get("age_approx")
                    sex_input = effective_case_meta.get("sex")
                    site_input = effective_case_meta.get("anatom_site_general")
            else:
                st.session_state["input_mode"] = "upload"
                input_mode = "upload"

        if input_mode == "ood":
            if DEFAULT_OOD_SAMPLE_IMAGE_PATH.is_file():
                neutral_subject = "mẫu kiểm tra OOD"
                source_fingerprint = "ood:bundled"
                try:
                    selected_rgb = load_rgb_image(DEFAULT_OOD_SAMPLE_IMAGE_PATH)
                except Exception:
                    st.error("Không thể đọc tệp ảnh mẫu ngoài phân phối (OOD).")
                    selected_rgb = None
            else:
                st.error("Không tìm thấy tệp ảnh mẫu ngoài phân phối (OOD).")
                selected_rgb = None

        if input_mode == "upload":
            if upload_state is None or not bool(upload_state.get("analyzed")):
                _render_upload_workspace(bundle, available_cases=available_cases)
                _render_thumbnail_rail(available_cases)
                _render_workspace_footer(bundle)
                return
            selected_rgb = upload_state["rgb"]
            neutral_subject = _format_short_filename(str(upload_state["name"]))
            source_fingerprint = f"upload:{upload_state['fingerprint']}"
            if not omit_all_meta:
                age_input = upload_state.get("age")
                sex_input = upload_state.get("sex")
                site_input = upload_state.get("site")

        if active_panel == "edit_meta" and input_mode != "case":
            st.session_state["active_panel"] = None
            active_panel = None

        meta_summary = _format_inline_metadata(
            age=age_input,
            sex=sex_input,
            site=site_input,
            omitted=omit_all_meta,
            include_empty_placeholder=False,
        )

        if selected_rgb is None:
            _render_context_row(
                available_cases=available_cases,
                current_case_item=current_case_item,
                input_mode=input_mode,
                upload_state=upload_state,
                meta_summary=meta_summary,
                has_case_meta_override=has_case_meta_override,
                analysis_config=analysis_config,
                bundle=bundle,
            )
            if input_mode == "ood":
                with st.container(key="ood_recovery_actions", horizontal=True, gap="small"):
                    if st.button("Thử đọc lại mẫu OOD", key="ood_retry_read_btn", type="secondary"):
                        st.rerun()
                    _render_ood_mode_exit_buttons(available_cases, prefer_primary_exit=True)
            if input_mode == "case" and current_case_item is not None and active_panel == "edit_meta":
                _open_case_meta_editor(bundle, current_case_item, omit_all_meta=omit_all_meta)
            _render_thumbnail_rail(available_cases)
            _render_workspace_footer(bundle)
            return

        cache_key: tuple[Any, ...] = (
            source_fingerprint,
            bool(analysis_config["use_tta"]),
            bool(analysis_config["use_mini_unet_roi"]),
            analysis_config["gradcam_target_idx"],
            omit_all_meta,
            age_input,
            sex_input,
            site_input,
        )
        switch_seq = int(st.session_state.get("input_switch_seq", 0))
        active_input_key = hashlib.sha256(repr(source_fingerprint).encode("utf-8")).hexdigest()[:12]
        reveal_scope_key = f"{active_input_key}_{switch_seq}"
        instance_id = hashlib.sha256(repr(cache_key).encode("utf-8")).hexdigest()[:16]
        is_cached, prediction, infer_error = _lookup_cached_prediction(cache_key)

        context_slot = st.empty()
        if not is_cached:
            context_slot.html(
                _build_pending_context_html(
                    available_cases=available_cases,
                    current_case_item=current_case_item,
                    input_mode=input_mode,
                    upload_state=upload_state,
                    meta_summary=meta_summary,
                )
            )

        if input_mode == "case" and current_case_item is not None and active_panel == "edit_meta":
            _open_case_meta_editor(bundle, current_case_item, omit_all_meta=omit_all_meta)

        # Single replaceable placeholder so uncached transitions unmount prior viewer/verdict/reference immediately.
        workspace_slot = st.empty()
        if not is_cached:
            workspace_slot.html(
                _build_pending_workspace_html(
                    selected_rgb=selected_rgb,
                    neutral_subject=neutral_subject,
                    is_ood_input=(input_mode == "ood"),
                )
            )

        _render_thumbnail_rail(available_cases)
        _render_workspace_footer(bundle)

        if not is_cached:
            prediction, infer_error = _compute_and_cache_prediction(
                bundle,
                cache_key=cache_key,
                image_rgb=selected_rgb,
                age_input=age_input,
                sex_input=sex_input,
                site_input=site_input,
                analysis_config=analysis_config,
            )

        detector_ood_flagged = bool(prediction is not None and prediction.ood is not None and prediction.ood.is_ood)
        should_hold_ood = bool(detector_ood_flagged or input_mode == "ood")
        with context_slot.container(border=False):
            _render_context_row(
                available_cases=available_cases,
                current_case_item=current_case_item,
                input_mode=input_mode,
                upload_state=upload_state,
                meta_summary=meta_summary,
                has_case_meta_override=has_case_meta_override,
                analysis_config=analysis_config,
                bundle=bundle,
                is_ood_flagged=should_hold_ood,
            )

        if infer_error is not None or prediction is None:
            with workspace_slot.container(key="workspace_error", border=False):
                st.error(f"Không thể hoàn tất phân tích cho {neutral_subject}: {infer_error}")
                with st.container(
                    key="ood_recovery_actions" if input_mode == "ood" else "workspace_error_actions",
                    horizontal=True,
                    gap="small",
                ):
                    if st.button("Thử phân tích lại", key=f"retry_infer_{instance_id}", type="primary"):
                        err_store_name = "upload_prediction_errors" if input_mode == "upload" else "prediction_errors"
                        st.session_state[err_store_name].pop(cache_key, None)
                        st.rerun()
                    if input_mode == "ood":
                        _render_ood_mode_exit_buttons(available_cases, prefer_primary_exit=False)
            return

        with workspace_slot.container(key="workspace_result", border=False):
            col_viewer, col_outcome = st.columns([568, 572], gap="large")
            with col_viewer:
                _render_viewer_column(
                    prediction,
                    instance_id=instance_id,
                    source_fingerprint=source_fingerprint,
                    neutral_subject=neutral_subject,
                    key_suffix=f"main_{active_input_key}",
                    ood_hold=should_hold_ood,
                )

            with col_outcome:
                if should_hold_ood:
                    _render_ood_hold_outcome(
                        bundle,
                        prediction,
                        input_mode=input_mode,
                        available_cases=available_cases,
                        instance_id=instance_id,
                        reveal_scope_key=reveal_scope_key,
                        source_fingerprint=source_fingerprint,
                        neutral_subject=neutral_subject,
                    )
                else:
                    _render_outcome_fragment(
                        bundle,
                        prediction,
                        instance_id=instance_id,
                        reveal_scope_key=reveal_scope_key,
                        selected_case=selected_case,
                        sample_cases_payload=sample_cases_payload,
                        analysis_config=analysis_config,
                        effective_case_meta=effective_case_meta,
                        reference_case_meta=reference_case_meta,
                        has_case_meta_override=has_case_meta_override,
                    )


if __name__ == "__main__":
    main()

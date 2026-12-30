"""Design tokens, scoped CSS, formatting helpers, and pending workspace views."""

from __future__ import annotations

import base64
import html
import inspect
import io
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pandas as pd
import streamlit as st
from numpy.typing import NDArray
from PIL import Image

from src.config import REFERRAL_CLASSES

if TYPE_CHECKING:
    from src.app_inference import LoadedScreeningBundle

# Pure-white clinical palette with verified >=6.1:1 text contrast on all surfaces.
BG_WHITE: Final[str] = "#FFFFFF"
BG_SUBTLE: Final[str] = "#F7F8F9"
VIEWER_BG: Final[str] = "#12171A"
VIEWER_BORDER: Final[str] = "#242E34"
VIEWER_TEXT: Final[str] = "#F1F5F6"
VIEWER_MUTED: Final[str] = "#B4C2C7"
INK: Final[str] = "#11181C"
MUTED: Final[str] = "#4A565E"
SUBTLE_INK: Final[str] = "#525E66"
ACCENT: Final[str] = "#0F6B66"
ACCENT_HOVER: Final[str] = "#0B5652"
ACCENT_TINT: Final[str] = "#EFF7F6"
REFERRAL_RED: Final[str] = "#B4232A"
REFERRAL_RED_DARK: Final[str] = "#9E1F25"
WARN_AMBER: Final[str] = "#8A5300"
WARN_TINT: Final[str] = "#FEFBF3"
WARN_BORDER: Final[str] = "#E5C98B"
BORDER: Final[str] = "#E5E8EB"
BORDER_SOFT: Final[str] = "#F0F2F4"
TRACK_BG: Final[str] = "#ECEFF1"

SANS_FONT: Final[str] = (
    '-apple-system, BlinkMacSystemFont, "Segoe UI", "SF Pro Display", "Helvetica Neue", Arial, sans-serif'
)
MONO_FONT: Final[str] = 'ui-monospace, "SFMono-Regular", "Cascadia Mono", Consolas, monospace'

BORDER_FOCUS_WARN_PCT: Final[float] = 35.0
REFERRAL_SET: Final[frozenset[str]] = frozenset(REFERRAL_CLASSES)

EMPTY_GRADCAM_NOTICE_VI: Final[str] = (
    "Bản đồ Grad-CAM không có tín hiệu dương; hiển thị ảnh gốc và không tính tỷ lệ chú ý vùng viền."
)

SHORT_CLASS_NAMES_VI: Final[dict[str, str]] = {
    "MEL": "U hắc tố ác tính",
    "NV": "Nốt ruồi lành tính",
    "BCC": "Ung thư tế bào đáy",
    "AK": "Dày sừng quang hóa",
    "BKL": "Dày sừng lành tính",
    "DF": "U xơ da lành tính",
    "VASC": "Tổn thương mạch máu",
    "SCC": "Ung thư tế bào vảy",
}

SEX_CLEAN_LABELS: Final[dict[str, str | None]] = {
    "Không rõ": None,
    "Nam": "male",
    "Nữ": "female",
}

SITE_CLEAN_LABELS: Final[dict[str, str | None]] = {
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


def fmt_vi_decimal(value: float, decimals: int = 2) -> str:
    """Format a number with Vietnamese decimal comma for consistent tabular display."""
    return f"{value:.{decimals}f}".replace(".", ",")


def fmt_vi_pct(prob: float, decimals: int = 2) -> str:
    """Format a [0, 1] probability as a Vietnamese percentage string."""
    return f"{fmt_vi_decimal(prob * 100.0, decimals)}%"


def fmt_pp_delta(raw_diff_pp: float) -> str:
    """Format a percentage-point difference without misleading 0,00 rounding for tiny non-zero gaps."""
    abs_pp = abs(raw_diff_pp)
    if abs_pp == 0.0:
        return "0,00 điểm phần trăm"
    if abs_pp < 0.005:
        return "dưới 0,01 điểm phần trăm"
    return f"{fmt_vi_decimal(abs_pp, 2)} điểm phần trăm"


def format_short_filename(filename: str, max_len: int = 28) -> str:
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


def normalize_tau_text(text: str) -> str:
    """Replace ASCII tau* tokens with Unicode τ* in clinical notes."""
    return text.replace("tau*", "τ*")


def neutral_case_label(index_1based: int) -> str:
    """Return a blind case label without revealing the ground-truth diagnosis."""
    return f"Ca {index_1based:02d}"


def supports_kwarg(func: Any, name: str) -> bool:
    """Check whether a Streamlit command accepts a keyword parameter across versions."""
    try:
        return name in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False


def render_image(image: Any, *, alt: str, width: str | int = "stretch") -> None:
    """Render a Streamlit image while passing alt text when supported."""
    kwargs: dict[str, Any] = {"width": width}
    if supports_kwarg(st.image, "alt"):
        kwargs["alt"] = alt
    st.image(image, **kwargs)


def render_table(df: pd.DataFrame, *, alt: str) -> None:
    """Render a static table with horizontal dividers and version-safe keyword arguments."""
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


def render_kv_rows(rows: list[tuple[str, str]]) -> None:
    """Render aligned key-value technical or reference metadata rows."""
    items_html = "".join(
        f"""
        <div style="
            display: grid;
            grid-template-columns: minmax(136px, 200px) minmax(0, 1fr);
            gap: 4px 14px;
            padding: 7px 0;
            border-bottom: 1px solid {BORDER_SOFT};
            font-size: 0.84375rem;
            line-height: 1.45;
        ">
            <span style="color: {MUTED};">{html.escape(label)}</span>
            <span style="color: {INK}; min-width: 0; overflow-wrap: anywhere; font-variant-numeric: tabular-nums;">
                {value_html}
            </span>
        </div>
        """
        for label, value_html in rows
    )
    st.html(f'<div style="font-family: {SANS_FONT};">{items_html}</div>')


def mono_span(text: str) -> str:
    """Wrap escaped text in a tabular monospace inline span."""
    return f'<span style="font-family: {MONO_FONT}; font-variant-numeric: tabular-nums;">{html.escape(text)}</span>'


def inject_scoped_styles() -> None:
    """Inject visual polish scoped strictly to keyed containers and scrollbar stability."""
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
            outline: 2px solid {ACCENT};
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
            color: {MUTED};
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
                background-color: {BG_SUBTLE};
                color: {INK};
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
            border: 1px solid {VIEWER_BORDER};
            border-bottom: none;
            border-radius: 8px 8px 0 0;
            padding: 8px 10px;
        }}
        .st-key-native_viewer_stage,
        .st-key-native_viewer_stage_ood_raw {{
            background-color: {VIEWER_BG};
            border: 1px solid {VIEWER_BORDER};
            border-radius: 0 0 8px 8px;
            padding: 12px;
        }}
        .st-key-native_viewer_stage_ood,
        .st-key-upload_preview_stage {{
            background-color: {VIEWER_BG};
            border: 1px solid {VIEWER_BORDER};
            border-radius: 8px;
            padding: 12px;
        }}
        .st-key-outcome_stack {{
            background-color: {BG_WHITE};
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


def render_clinical_disclaimer() -> None:
    """Render the mandatory fixed medical disclaimer immediately after the title bar."""
    import src.app_inference as app_inference

    escaped = html.escape(app_inference.CLINICAL_DISCLAIMER_VI)
    st.html(
        f"""
        <aside role="note" aria-label="Lưu ý giới hạn sử dụng y tế" style="
            padding: 2px 0 9px 0;
            margin: 0 0 4px 0;
            border-bottom: 1px solid {BORDER};
            color: {MUTED};
            font-family: {SANS_FONT};
            font-size: 0.84375rem;
            line-height: 1.4;
        ">{escaped}</aside>
        """
    )


def render_workspace_footer(bundle: LoadedScreeningBundle) -> None:
    """Render locked threshold/temperature metadata and dataset attribution footer."""
    st.html(
        f"""
        <footer style="
            border-top: 1px solid {BORDER};
            margin-top: 16px;
            padding-top: 10px;
            font-family: {SANS_FONT};
            font-size: 0.8125rem;
            color: {SUBTLE_INK};
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            gap: 6px 16px;
            font-variant-numeric: tabular-nums;
        ">
            <span>Ngưỡng khóa τ* = {fmt_vi_pct(bundle.tau_star, 2)}, hiệu chỉnh nhiệt độ T* = {fmt_vi_decimal(bundle.temperature, 3)}.</span>
            <span>Nguồn dữ liệu: ISIC 2019 (HAM10000, BCN20000, MSK), giấy phép CC BY-NC 4.0.</span>
        </footer>
        """
    )


def encode_pending_preview_uri(image_rgb: NDArray[np.uint8], *, max_edge: int = 512) -> str:
    """Encode the selected input photo into a lightweight JPEG data URI for the pending viewer."""
    pil_img = Image.fromarray(np.ascontiguousarray(image_rgb, dtype=np.uint8), mode="RGB")
    if max(pil_img.size) > max_edge:
        pil_img.thumbnail((max_edge, max_edge), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=86, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def build_pending_context_html(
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
        short_name = format_short_filename(full_name)
        safe_attr = html.escape(full_name, quote=True)
        title_html = f'<span title="{safe_attr}">{html.escape(short_name)}</span>'
    else:
        title_html = "Đang tải..."

    detail_html = (
        f'<span style="color: {BORDER};" aria-hidden="true">·</span>'
        f'<span style="font-size: 0.875rem; color: {MUTED};">{html.escape(meta_summary)}</span>'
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
        font-family: {SANS_FONT};
        line-height: 1.35;
    ">
        <span style="font-size: 0.9375rem; font-weight: 600; color: {INK}; font-variant-numeric: tabular-nums;">
            {title_html}
        </span>
        {detail_html}
    </div>
    """


def build_pending_workspace_html(
    *,
    selected_rgb: NDArray[np.uint8],
    neutral_subject: str,
    is_ood_input: bool,
) -> str:
    """Build an aligned two-column pending view that replaces any prior case subtree before compute."""
    preview_src = encode_pending_preview_uri(selected_rgb)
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
        font-family: {SANS_FONT};
    }}
    .ml13-pending-viewer-col {{
        min-width: 0;
    }}
    .ml13-pending-shell {{
        width: 100%;
        max-width: 568px;
        background: {VIEWER_BG};
        color: {VIEWER_TEXT};
        border: 1px solid {VIEWER_BORDER};
        border-radius: 8px;
        overflow: hidden;
        display: flex;
        flex-direction: column;
    }}
    .ml13-pending-toolbar {{
        min-height: 44px;
        padding: 6px 12px;
        background: #171E22;
        border-bottom: 1px solid {VIEWER_BORDER};
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        font-size: 0.78125rem;
        color: {VIEWER_MUTED};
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
        border-bottom: 1px solid {BORDER};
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
        border-top-color: {ACCENT};
        flex-shrink: 0;
        animation: ml13PendingSpin 700ms linear infinite;
    }}
    .ml13-pending-title {{
        font-size: 1.0625rem;
        font-weight: 600;
        letter-spacing: -0.01em;
        color: {INK};
        line-height: 1.3;
    }}
    .ml13-pending-detail {{
        font-size: 0.84375rem;
        color: {MUTED};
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
        border-bottom: 1px solid {BORDER_SOFT};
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
        border: 1px solid {BORDER};
        border-radius: 6px;
        background: {BG_WHITE};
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
            border-color: {ACCENT};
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

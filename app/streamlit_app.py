"""Streamlit dermoscopy screening demo application (ML13)."""

from __future__ import annotations

import contextlib
import html
import inspect
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

# Anchor imports to repository root using relative path resolution only.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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

# Flat Neutral/Zinc workstation palette with a single high-risk danger red.
_INK: Final[str] = "#18181B"
_BODY: Final[str] = "#3F3F46"
_MUTED: Final[str] = "#52525B"
_BG_WHITE: Final[str] = "#FFFFFF"
_BG_SUBTLE: Final[str] = "#FAFAFA"
_BG_TOOLBAR: Final[str] = "#F4F4F5"
_BORDER: Final[str] = "#E4E4E7"
_BORDER_STRONG: Final[str] = "#D4D4D8"
_GRID_LINE: Final[str] = "#F4F4F5"
_TRACK_BG: Final[str] = "#F4F4F5"
_BENIGN_BAR: Final[str] = "#71717A"

# Single danger red reserved for referral verdicts, OOD holds, and high border-focus warnings.
_DANGER: Final[str] = "#B91C1C"
_DANGER_TEXT: Final[str] = "#991B1B"

# Neutral dark Zinc optical viewport strictly for dermoscopy and Grad-CAM imagery.
_OPTICAL_BG: Final[str] = "#18181B"
_OPTICAL_DIVIDER: Final[str] = "#27272A"
_OPTICAL_TEXT: Final[str] = "#E4E4E7"
_OPTICAL_MUTED: Final[str] = "#A1A1AA"

_MONO_FONT: Final[str] = "'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace"

_BORDER_FOCUS_WARN_PCT: Final[float] = 35.0
_REFERRAL_SET: Final[frozenset[str]] = frozenset(REFERRAL_CLASSES)

_CASE_SHORT_LABELS: Final[dict[str, str]] = {
    "case_01_mel_typical_tp": "Ca 01: MEL điển hình",
    "case_02_mel_borderline_rescued": "Ca 02: MEL vùng biên",
    "case_03_mel_early_missed_fn": "Ca 03: MEL sớm dưới ngưỡng",
    "case_04_bcc_typical_tp": "Ca 04: BCC điển hình",
    "case_05_scc_typical_tp": "Ca 05: SCC điển hình",
    "case_06_ak_precancer_referred": "Ca 06: AK tiền ung thư",
    "case_07_nv_clear_benign_tn": "Ca 07: NV lành tính",
    "case_08_benign_borderline_tradeoff": "Ca 08: BKL sát ngưỡng",
    "case_09_df_rare_class": "Ca 09: DF lớp hiếm",
    "case_10_vasc_rare_class": "Ca 10: VASC lớp hiếm",
}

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

_COMPACT_CLASS_NAMES_VI: Final[dict[str, str]] = {
    "MEL": "MEL · U hắc tố",
    "NV": "NV · Nốt ruồi",
    "BCC": "BCC · TB đáy",
    "AK": "AK · Dày sừng QH",
    "BKL": "BKL · Dày sừng LT",
    "DF": "DF · U xơ da",
    "VASC": "VASC · Mạch máu",
    "SCC": "SCC · TB vảy",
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


@st.cache_resource(show_spinner="Đang nạp mô hình, bộ hiệu chỉnh T*, OOD và Mini U-Net...")
def _get_cached_bundle() -> LoadedScreeningBundle:
    return load_screening_bundle()


@st.cache_data(show_spinner=False)
def _get_cached_sample_cases() -> dict[str, Any] | None:
    try:
        return load_sample_cases()
    except FileNotFoundError:
        return None


def _supports_kwarg(func: Any, name: str) -> bool:
    try:
        return name in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False


def _open_expander(label: str, *, expanded: bool = False) -> Any:
    kwargs: dict[str, Any] = {"expanded": expanded}
    if _supports_kwarg(st.expander, "type"):
        kwargs["type"] = "compact"
    return st.expander(label, **kwargs)


def _render_image(image: Any, *, alt: str, width: str = "stretch") -> None:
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


def _open_loading_slot(*, height: int) -> Any:
    skeleton_fn = getattr(st, "skeleton", None)
    if callable(skeleton_fn):
        return skeleton_fn(height=height)
    return contextlib.nullcontext()


def _render_two_column_pair(render_left: Callable[[], None], render_right: Callable[[], None]) -> None:
    grid_fn = getattr(st, "grid", None)
    if callable(grid_fn):
        layout = grid_fn(2, min_column_width=340, gap="large")
        with layout.cell():
            render_left()
        with layout.cell():
            render_right()
        return
    col_left, col_right = st.columns(2, gap="large")
    with col_left:
        render_left()
    with col_right:
        render_right()


def _has_gradcam_signal(heatmap: Any) -> bool:
    """Match src/evaluation/gradcam.py positive attribution mass check before quoting border ratio."""
    hm = np.asarray(heatmap, dtype=np.float64)
    if hm.ndim != 2 or hm.size == 0 or not np.isfinite(hm).all():
        return False
    return float(np.maximum(hm, 0.0).sum()) > 1e-12


def _inject_scoped_optical_styles() -> None:
    # Scoped strictly to keyed toolbar and optical viewport containers without outer box borders.
    st.html(
        f"""
        <style>
        .st-key-optical_toolbar_main,
        .st-key-optical_toolbar_ood_raw {{
            background-color: {_BG_TOOLBAR};
            border-radius: 4px 4px 0 0;
            padding: 6px 10px;
        }}
        .st-key-optical_stage_main,
        .st-key-optical_stage_ood_raw {{
            background-color: {_OPTICAL_BG};
            border-radius: 0 0 4px 4px;
            padding: 12px 14px;
        }}
        .st-key-optical_stage_ood {{
            background-color: {_OPTICAL_BG};
            border-radius: 4px;
            padding: 12px 14px;
        }}
        .st-key-optical_stage_main img,
        .st-key-optical_stage_ood img,
        .st-key-optical_stage_ood_raw img {{
            border-radius: 2px;
        }}
        </style>
        """
    )


def _reverse_lookup(mapping: dict[str, str | None], raw_value: str | None) -> str:
    for display_label, canonical in mapping.items():
        if canonical == raw_value:
            return display_label
    return next(iter(mapping.keys()))


def _format_case_label(case_entry: dict[str, Any]) -> str:
    case_id = str(case_entry.get("case_id", ""))
    if case_id in _CASE_SHORT_LABELS:
        return _CASE_SHORT_LABELS[case_id]
    raw_name = str(case_entry.get("display_name", case_id))
    return raw_name.split("(", maxsplit=1)[0].strip()


def _normalize_tau_text(text: str) -> str:
    return text.replace("tau*", "τ*")


def _validate_canonical_meta(value: str | None, allowed_map: dict[str, str | None]) -> str | None:
    allowed = set(allowed_map.values())
    return value if value in allowed else None


def _format_metadata_value_vi(raw_value: Any, mapping: dict[str, str | None]) -> str:
    if raw_value is None:
        return "Không rõ"
    text = str(raw_value).strip()
    if not text or text.lower() in {"unknown", "none", "nan"}:
        return "Không rõ"
    return _reverse_lookup(mapping, text)


def _format_age_vi(raw_age: Any) -> str:
    if raw_age is None:
        return "Không rõ (dùng trung vị tập huấn luyện)"
    try:
        age_num = float(raw_age)
    except (TypeError, ValueError):
        return "Không rõ (dùng trung vị tập huấn luyện)"
    if pd.isna(age_num):
        return "Không rõ (dùng trung vị tập huấn luyện)"
    return f"{age_num:.0f} tuổi"


def _format_compact_metadata_summary(prediction: ScreeningPrediction) -> str:
    if prediction.metadata_missing_all:
        return "Không kèm siêu dữ liệu"
    parts: list[str] = []
    raw_age = prediction.metadata_used.get("age_approx")
    if raw_age is not None and not pd.isna(raw_age):
        with contextlib.suppress(TypeError, ValueError):
            parts.append(f"{float(raw_age):.0f} tuổi")
    sex_vi = _format_metadata_value_vi(prediction.metadata_used.get("sex"), _SEX_CLEAN_LABELS)
    if sex_vi != "Không rõ":
        parts.append(sex_vi)
    site_vi = _format_metadata_value_vi(prediction.metadata_used.get("anatom_site_general"), _SITE_CLEAN_LABELS)
    if site_vi != "Không rõ":
        parts.append(site_vi)
    return ", ".join(parts) if parts else "Không kèm siêu dữ liệu"


def _render_kv_rows(rows: list[tuple[str, str]]) -> None:
    row_html = "".join(
        f"""
        <div style="
            display: grid;
            grid-template-columns: minmax(140px, 210px) minmax(0, 1fr);
            gap: 4px 16px;
            padding: 7px 0;
            border-bottom: 1px solid {_BORDER};
            font-size: 0.82rem;
            line-height: 1.45;
            align-items: baseline;
        ">
            <span style="color: {_MUTED};">{html.escape(label)}</span>
            <span style="color: {_INK}; min-width: 0; overflow-wrap: anywhere;">{value_html}</span>
        </div>
        """
        for label, value_html in rows
    )
    st.html(f'<div style="margin-top: 8px;">{row_html}</div>')


def _render_sidebar_footer(bundle: LoadedScreeningBundle) -> None:
    st.html(
        f"""
        <div style="border-top: 1px solid {_BORDER}; padding-top: 10px; margin-top: 4px;">
            <div style="
                font-family: {_MONO_FONT};
                font-variant-numeric: tabular-nums;
                font-size: 0.74rem;
                color: {_BODY};
                line-height: 1.5;
            ">
                τ* = {bundle.tau_star * 100.0:.2f}% · T* = {bundle.temperature:.3f}
            </div>
            <div style="font-size: 0.73rem; color: {_MUTED}; line-height: 1.45; margin-top: 4px;">
                ISIC 2019 (HAM10000, BCN20000, MSK), CC BY-NC 4.0.
            </div>
        </div>
        """
    )


def _render_context_strip(
    prediction: ScreeningPrediction,
    *,
    source_label: str,
) -> None:
    mono_style = f"font-family:{_MONO_FONT}; font-variant-numeric:tabular-nums; color:{_INK}; font-weight:500;"
    config_text = "TTA 4x" if prediction.use_tta else "No TTA"
    if prediction.used_mini_unet:
        config_text = f"{config_text} · ROI"

    items = [
        f"<strong style='color:{_INK}; font-weight:600;'>{html.escape(source_label)}</strong>",
        f"<span style='{mono_style}'>{config_text}</span>",
        f"<span>{html.escape(_format_compact_metadata_summary(prediction))}</span>",
        f"<span style='{mono_style}'>{prediction.infer_time_ms:.0f} ms</span>",
    ]
    joined = f'<span style="color:{_BORDER_STRONG};" aria-hidden="true">|</span>'.join(
        f'<span style="white-space: nowrap;">{item}</span>' for item in items
    )
    st.html(
        f"""
        <div style="
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 6px 10px;
            font-size: 0.8rem;
            color: {_MUTED};
            padding-bottom: 12px;
            border-bottom: 1px solid {_BORDER};
            margin: 0 0 16px 0;
        ">
            {joined}
        </div>
        """
    )


def _render_clinical_disclaimer() -> None:
    escaped = html.escape(CLINICAL_DISCLAIMER_VI)
    st.html(
        f"""
        <aside role="note" style="
            border-left: 3px solid {_BORDER_STRONG};
            border-bottom: 1px solid {_BORDER};
            padding: 6px 0 10px 12px;
            margin: -6px 0 16px 0;
            color: {_MUTED};
            font-size: 0.8rem;
            line-height: 1.45;
        ">{escaped}</aside>
        """
    )


def _render_ood_hold_card(prediction: ScreeningPrediction) -> None:
    ood = prediction.ood
    if ood is None:
        return
    ent_txt = f"{ood.normalized_entropy:.3f}" if ood.normalized_entropy is not None else "N/A"
    warning_title = html.escape(OOD_WARNING_MESSAGE)
    nearest_cls = html.escape(str(ood.nearest_class_name))

    st.html(
        f"""
        <div role="alert" style="
            background-color: {_BG_SUBTLE};
            border-left: 3px solid {_DANGER};
            padding: 14px 18px;
            margin: 0 0 18px 0;
            color: {_BODY};
        ">
            <div style="font-size: 1.1rem; font-weight: 600; color: {_DANGER_TEXT}; line-height: 1.35;">
                {warning_title}
            </div>
            <div style="font-size: 0.86rem; margin-top: 4px; line-height: 1.5; color: {_BODY}; max-width: 72ch;">
                Xác suất chẩn đoán và cờ chuyển khám bị ẩn. Chụp lại qua đèn soi da với tổn thương ở trung tâm và đủ ánh sáng.
            </div>
            <div style="
                display: flex;
                flex-wrap: wrap;
                gap: 8px 24px;
                margin-top: 10px;
                padding-top: 10px;
                border-top: 1px solid {_BORDER};
                font-family: {_MONO_FONT};
                font-variant-numeric: tabular-nums;
                font-size: 0.78rem;
                color: {_MUTED};
            ">
                <span>Cosine: <strong style="color: {_INK};">{ood.cosine_distance:.4f}</strong> (ngưỡng {ood.cosine_threshold:.4f})</span>
                <span>Mahalanobis ({nearest_cls}): <strong style="color: {_INK};">{ood.maha_distance:.2f}</strong> (ngưỡng {ood.maha_threshold:.2f})</span>
                <span>Entropy: <strong style="color: {_INK};">{ent_txt}</strong> (ngưỡng {ood.entropy_threshold:.2f})</span>
            </div>
        </div>
        """
    )


def _render_verdict_hero(prediction: ScreeningPrediction, *, min_sensitivity_target: float) -> None:
    p_ref_pct = max(0.0, min(100.0, prediction.p_refer * 100.0))
    tau_pct = max(0.0, min(100.0, prediction.tau_star * 100.0))
    delta_pp = p_ref_pct - tau_pct
    clamped_tau_axis = max(18.0, min(82.0, tau_pct))
    sens_pct = int(round(min_sensitivity_target * 100.0))

    if prediction.refer_recommended:
        accent_bar = _DANGER
        title_color = _DANGER_TEXT
        value_color = _DANGER
        bar_fill = _DANGER
        verdict_title = "Khuyến nghị chuyển khám chuyên khoa"
        verdict_note = (
            f"Tổng xác suất nhóm chuyển khám đạt hoặc vượt ngưỡng khóa "
            f'<span style="font-family:{_MONO_FONT};font-variant-numeric:tabular-nums;color:{_INK};">'
            f"τ* = {tau_pct:.2f}%</span> "
            f"(mục tiêu độ nhạy ≥ {sens_pct}% trên tập kiểm định)."
        )
        delta_text = f"+{delta_pp:.2f} đ.% trên ngưỡng"
    else:
        accent_bar = _MUTED
        title_color = _INK
        value_color = _INK
        bar_fill = _BODY
        verdict_title = "Dưới ngưỡng khuyến nghị chuyển khám"
        verdict_note = (
            f"Tổng xác suất thấp hơn ngưỡng khóa "
            f'<span style="font-family:{_MONO_FONT};font-variant-numeric:tabular-nums;color:{_INK};">'
            f"τ* = {tau_pct:.2f}%</span>. "
            "Vẫn cần khám bác sĩ nếu tổn thương thay đổi."
        )
        delta_text = f"{delta_pp:.2f} đ.% dưới ngưỡng"

    ood = prediction.ood
    ood_line_html = ""
    if ood is None:
        ood_line_html = (
            f'<div style="font-size:0.8rem; color:{_MUTED}; margin-top:8px;">'
            "Chưa nạp bộ kiểm định ảnh ngoài phân phối (OOD)."
            "</div>"
        )
    elif ood.is_high_uncertainty:
        ent_txt = f"{ood.normalized_entropy:.3f}" if ood.normalized_entropy is not None else "N/A"
        unc_msg = html.escape(UNCERTAINTY_WARNING_MESSAGE)
        ood_line_html = (
            f'<div style="border-left:2px solid {_DANGER}; padding-left:8px; margin-top:8px; '
            f'font-size:0.8rem; color:{_BODY};">'
            f"{unc_msg} "
            f'<span style="font-family:{_MONO_FONT};font-variant-numeric:tabular-nums;color:{_INK};">'
            f"(Entropy {ent_txt} &gt; {ood.entropy_threshold:.2f})</span>"
            "</div>"
        )

    st.html(
        f"""
        <div role="status" style="
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 16px 32px;
            background-color: {_BG_SUBTLE};
            border-left: 3px solid {accent_bar};
            padding: 14px 18px;
            margin: 0 0 22px 0;
            color: {_BODY};
        ">
            <div style="flex: 1 1 320px; min-width: 0;">
                <div style="font-size: 1.12rem; font-weight: 600; color: {title_color}; line-height: 1.3;">
                    {verdict_title}
                </div>
                <div style="font-size: 0.88rem; margin-top: 4px; line-height: 1.5; color: {_BODY}; max-width: 68ch;">
                    {verdict_note}
                </div>
                {ood_line_html}
            </div>
            <div style="
                flex: 0 1 320px;
                min-width: 248px;
                font-variant-numeric: tabular-nums;
            ">
                <div style="font-size: 0.76rem; font-weight: 500; color: {_MUTED};">
                    Xác suất chuyển khám (MEL, BCC, SCC, AK)
                </div>
                <div style="display: flex; align-items: baseline; justify-content: space-between; gap: 10px; margin-top: 2px;">
                    <span style="
                        font-size: 1.9rem;
                        font-weight: 600;
                        color: {value_color};
                        line-height: 1.15;
                        font-variant-numeric: tabular-nums;
                    ">{p_ref_pct:.2f}%</span>
                    <span style="
                        font-family: {_MONO_FONT};
                        font-variant-numeric: tabular-nums;
                        font-size: 0.75rem;
                        color: {_MUTED};
                        white-space: nowrap;
                    ">{delta_text}</span>
                </div>
                <div style="
                    position: relative;
                    height: 8px;
                    background: {_BORDER};
                    border-radius: 2px;
                    margin: 9px 0 4px 0;
                    overflow: visible;
                ">
                    <div style="
                        position: absolute;
                        left: {tau_pct:.2f}%;
                        right: 0;
                        top: 0;
                        bottom: 0;
                        background: {_BORDER_STRONG};
                        border-radius: 0 2px 2px 0;
                    "></div>
                    <div style="
                        position: relative;
                        width: {p_ref_pct:.2f}%;
                        height: 100%;
                        background: {bar_fill};
                        border-radius: 2px;
                    "></div>
                    <div title="Ngưỡng khóa τ* = {tau_pct:.2f}%" style="
                        position: absolute;
                        left: {tau_pct:.2f}%;
                        top: -4px;
                        bottom: -4px;
                        width: 2px;
                        transform: translateX(-50%);
                        background: {_INK};
                        outline: 1px solid {_BG_WHITE};
                    "></div>
                </div>
                <div style="
                    position: relative;
                    height: 18px;
                    font-family: {_MONO_FONT};
                    font-variant-numeric: tabular-nums;
                    font-size: 0.72rem;
                    color: {_MUTED};
                ">
                    <span style="position: absolute; left: 0; top: 2px;">0%</span>
                    <span style="
                        position: absolute;
                        left: {clamped_tau_axis:.2f}%;
                        top: 2px;
                        transform: translateX(-50%);
                        white-space: nowrap;
                    ">τ* = <strong style="color: {_INK};">{tau_pct:.2f}%</strong></span>
                    <span style="position: absolute; right: 0; top: 2px;">100%</span>
                </div>
            </div>
        </div>
        """
    )


def _render_optical_image_label(label: str) -> None:
    st.html(
        f"""
        <div style="
            font-size: 0.76rem;
            font-weight: 500;
            color: {_OPTICAL_TEXT};
            text-align: center;
            margin-top: -6px;
            margin-bottom: 2px;
            line-height: 1.35;
        ">
            {html.escape(label)}
        </div>
        """
    )


def _render_gradcam_scale_legend() -> None:
    st.html(
        f"""
        <div aria-label="Thang màu Grad-CAM từ ít ảnh hưởng đến tập trung cao" style="
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 8px;
            padding-top: 9px;
            border-top: 1px solid {_OPTICAL_DIVIDER};
            font-size: 0.74rem;
            color: {_OPTICAL_MUTED};
        ">
            <span style="font-family: {_MONO_FONT}; color: {_OPTICAL_TEXT};">Grad-CAM scale</span>
            <div style="display: inline-flex; align-items: center; gap: 8px; flex: 1 1 120px; min-width: 0; max-width: 210px;">
                <span>Thấp</span>
                <div style="
                    flex: 1 1 48px;
                    min-width: 40px;
                    max-width: 132px;
                    height: 5px;
                    border-radius: 2px;
                    background: linear-gradient(90deg, #1E3A8A 0%, #0EA5E9 30%, #84CC16 55%, #F59E0B 78%, #DC2626 100%);
                "></div>
                <span>Cao</span>
            </div>
        </div>
        """
    )


def _render_visual_panel(
    prediction: ScreeningPrediction,
    *,
    toolbar_key: str,
    stage_key: str,
    view_mode_key: str,
) -> None:
    target_cls = prediction.gradcam.target_class_name
    border_pct = prediction.gradcam.border_focus_ratio * 100.0
    has_roi = bool(prediction.used_mini_unet and prediction.roi_result is not None and prediction.roi_mask is not None)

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
                <div style="display: inline-flex; align-items: center; gap: 8px; min-width: 0; white-space: nowrap;">
                    <span style="font-size: 0.84rem; font-weight: 600; color: {_INK};">Ảnh soi da</span>
                    <span style="
                        font-family: {_MONO_FONT};
                        font-size: 0.74rem;
                        color: {_MUTED};
                    ">target={html.escape(target_cls)}</span>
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
            # Retain previous view when user clicks the active segment.
            active_view = str(chosen_view) if chosen_view in view_options else str(st.session_state[last_key])
            st.session_state[last_key] = active_view

        with st.container(key=stage_key, border=False):
            if active_view == "Song song":
                if has_roi and prediction.roi_result is not None and prediction.roi_mask is not None:
                    contour_img = draw_mask_contour_overlay(prediction.input_rgb, prediction.roi_mask)
                    roi_cap = "Ảnh đầy đủ" if prediction.roi_result.used_fallback else "ROI (+15% biên)"
                    col1, col2, col3 = st.columns(3, gap="small")
                    with col1:
                        _render_image(
                            contour_img,
                            alt="Ảnh soi da gốc có phủ đường viền phân đoạn tổn thương từ Mini U-Net",
                        )
                        _render_optical_image_label("Viền tổn thương")
                    with col2:
                        _render_image(
                            prediction.effective_rgb,
                            alt=f"Ảnh đầu vào sau bước xử lý Mini U-Net: {roi_cap.lower()}",
                        )
                        _render_optical_image_label(roi_cap)
                    with col3:
                        _render_image(
                            prediction.gradcam.overlay_rgb,
                            alt=f"Bản đồ nhiệt Grad-CAM lớp {target_cls} chồng trên ảnh vùng tổn thương",
                        )
                        _render_optical_image_label(f"Grad-CAM {target_cls}")
                else:
                    col1, col2 = st.columns(2, gap="small")
                    with col1:
                        _render_image(
                            prediction.input_rgb,
                            alt="Ảnh soi da đầu vào dùng cho phân tích sàng lọc",
                        )
                        _render_optical_image_label("Ảnh soi da đầu vào")
                    with col2:
                        _render_image(
                            prediction.gradcam.overlay_rgb,
                            alt=f"Bản đồ nhiệt Grad-CAM làm nổi bật vùng ảnh hưởng đến dự đoán lớp {target_cls}",
                        )
                        _render_optical_image_label(f"Grad-CAM lớp {target_cls}")
            elif active_view == "Ảnh gốc":
                _render_image(
                    prediction.input_rgb,
                    alt="Ảnh soi da gốc phóng lớn để kiểm tra chi tiết tổn thương",
                )
                _render_optical_image_label("Ảnh soi da gốc")
            elif active_view == "Grad-CAM":
                _render_image(
                    prediction.gradcam.overlay_rgb,
                    alt=f"Bản đồ nhiệt Grad-CAM lớp {target_cls} phóng lớn",
                )
                _render_optical_image_label(f"Grad-CAM lớp {target_cls}")
            elif has_roi and prediction.roi_result is not None and prediction.roi_mask is not None:
                contour_img = draw_mask_contour_overlay(prediction.input_rgb, prediction.roi_mask)
                roi_cap = "Ảnh đầy đủ" if prediction.roi_result.used_fallback else "ROI (+15% biên)"
                col1, col2 = st.columns(2, gap="small")
                with col1:
                    _render_image(
                        contour_img,
                        alt="Ảnh soi da gốc có đường viền mặt nạ phân đoạn tổn thương",
                    )
                    _render_optical_image_label("Viền phân đoạn Mini U-Net")
                with col2:
                    _render_image(
                        prediction.effective_rgb,
                        alt=f"Ảnh cắt theo vùng tổn thương: {roi_cap.lower()}",
                    )
                    _render_optical_image_label(roi_cap)

            _render_gradcam_scale_legend()

    has_signal = _has_gradcam_signal(prediction.gradcam.heatmap)
    if not has_signal:
        st.html(
            f"""
            <div style="font-size: 0.8rem; color: {_MUTED}; margin-top: 10px;">
                Bản đồ Grad-CAM không có tín hiệu dương; không tính tỷ lệ chú ý vùng viền.
            </div>
            """
        )
    elif border_pct >= _BORDER_FOCUS_WARN_PCT:
        st.html(
            f"""
            <div role="alert" style="
                background-color: {_BG_SUBTLE};
                border-left: 3px solid {_DANGER};
                padding: 9px 12px;
                margin-top: 10px;
                font-size: 0.82rem;
                line-height: 1.45;
                color: {_BODY};
            ">
                <strong style="color: {_DANGER_TEXT};">Cảnh báo chú ý vùng viền</strong>
                <span style="font-family: {_MONO_FONT}; font-variant-numeric: tabular-nums; color: {_INK}; font-weight: 600;">
                    ({border_pct:.1f}%)</span>:
                tỷ lệ tín hiệu Grad-CAM ở dải viền 15% cao, cần kiểm tra nhiễu viền tối, thước đo hoặc tóc.
            </div>
            """
        )
    else:
        st.html(
            f"""
            <div style="font-size: 0.8rem; color: {_MUTED}; margin-top: 10px;">
                Tỷ lệ tín hiệu Grad-CAM ở dải viền 15%:
                <span style="font-family: {_MONO_FONT}; font-variant-numeric: tabular-nums; color: {_INK}; font-weight: 500;">
                    {border_pct:.1f}%</span>.
            </div>
            """
        )

    if has_roi and prediction.roi_result is not None:
        mask_pct = prediction.roi_result.raw_area_ratio * 100.0
        fb_note = (
            "giữ nguyên ảnh đầy đủ do diện tích ngoài ngưỡng"
            if prediction.roi_result.used_fallback
            else "đã cắt ROI đệm biên 15%"
        )
        st.html(
            f"""
            <div style="font-size: 0.78rem; color: {_MUTED}; margin-top: 4px;">
                Mặt nạ Mini U-Net:
                <span style="font-family: {_MONO_FONT}; font-variant-numeric: tabular-nums; color: {_INK};">
                    {mask_pct:.1f}%</span>
                ({fb_note}).
            </div>
            """
        )


def _render_probability_echarts(
    prediction: ScreeningPrediction,
    *,
    echarts_fn: Any,
    key_suffix: str,
) -> None:
    order = sorted(range(len(CLASS_NAMES)), key=lambda i: float(prediction.calibrated_probs[i]))
    y_labels = [_COMPACT_CLASS_NAMES_VI[CLASS_NAMES[i]] for i in order]
    bar_items: list[dict[str, Any]] = []
    for idx in order:
        cls_name = CLASS_NAMES[idx]
        pct = round(float(prediction.calibrated_probs[idx]) * 100.0, 2)
        in_referral = cls_name in _REFERRAL_SET
        group_name = "Nhóm chuyển khám" if in_referral else "Nhóm lành tính"
        bar_items.append(
            {
                "value": pct,
                "name": f"{cls_name} ({group_name}): {_SHORT_CLASS_NAMES_VI[cls_name]}",
                "itemStyle": {
                    "color": _DANGER if in_referral else _BENIGN_BAR,
                    "borderRadius": [0, 2, 2, 0],
                },
            }
        )

    st.html(
        f"""
        <div style="
            display: flex;
            flex-wrap: wrap;
            gap: 8px 18px;
            font-size: 0.76rem;
            color: {_MUTED};
            margin: 14px 0 4px 0;
        ">
            <span style="display: inline-flex; align-items: center; gap: 6px;">
                <span aria-hidden="true" style="display:inline-block;width:12px;height:3px;background:{_DANGER};"></span>
                <span>Chuyển khám (MEL, BCC, SCC, AK)</span>
            </span>
            <span style="display: inline-flex; align-items: center; gap: 6px;">
                <span aria-hidden="true" style="display:inline-block;width:12px;height:3px;background:{_BENIGN_BAR};"></span>
                <span>Lành tính (NV, BKL, DF, VASC)</span>
            </span>
        </div>
        """
    )

    top1_cls, top1_prob = prediction.top3[0]
    option: dict[str, Any] = {
        "animation": False,
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
            "valueFormatter": "%.2f%%",
        },
        "grid": {
            "left": 6,
            "right": 56,
            "top": 6,
            "bottom": 24,
            "containLabel": True,
        },
        "xAxis": {
            "type": "value",
            "min": 0,
            "max": 100,
            "interval": 25,
            "axisLabel": {
                "formatter": "{value}%",
                "color": _MUTED,
                "fontSize": 10.5,
                "fontFamily": "IBM Plex Mono, monospace",
                "showMinLabel": True,
                "showMaxLabel": True,
            },
            "splitLine": {"lineStyle": {"color": _GRID_LINE}},
        },
        "yAxis": {
            "type": "category",
            "data": y_labels,
            "axisLine": {"lineStyle": {"color": _BORDER}},
            "axisTick": {"show": False},
            "axisLabel": {"color": _INK, "fontWeight": 500, "fontSize": 11.5},
        },
        "series": [
            {
                "name": "Xác suất hiệu chỉnh",
                "type": "bar",
                "barWidth": 14,
                "showBackground": True,
                "backgroundStyle": {"color": _TRACK_BG, "borderRadius": 2},
                "data": bar_items,
                "label": {
                    "show": True,
                    "position": "right",
                    "formatter": "%.2f%%",
                    "color": _INK,
                    "fontSize": 10.5,
                    "fontFamily": "IBM Plex Mono, monospace",
                },
            }
        ],
    }
    echarts_kwargs: dict[str, Any] = {
        "height": 264,
        "key": f"prob_chart_{key_suffix}",
    }
    if _supports_kwarg(echarts_fn, "alt"):
        echarts_kwargs["alt"] = (
            f"Xác suất hiệu chỉnh 8 lớp tổn thương da, cao nhất là {top1_cls} ({top1_prob * 100.0:.2f}%), "
            f"tổng xác suất nhóm chuyển khám {prediction.p_refer * 100.0:.2f}% so với ngưỡng khóa {prediction.tau_star * 100.0:.2f}%"
        )
    echarts_fn(option, **echarts_kwargs)


def _render_probability_chart(prediction: ScreeningPrediction, *, key_suffix: str) -> None:
    echarts_fn = getattr(st, "echarts_chart", None)
    if callable(echarts_fn):
        _render_probability_echarts(prediction, echarts_fn=echarts_fn, key_suffix=key_suffix)
        return

    # Matplotlib fallback keeps calibrated 8-class bars functional on Streamlit 1.51-1.63.
    import matplotlib.pyplot as plt

    top1_cls, top1_prob = prediction.top3[0]
    fig = build_probability_bar_figure(
        prediction.calibrated_probs,
        temperature=prediction.temperature,
        tau_star=prediction.tau_star,
        p_refer=prediction.p_refer,
    )
    pyplot_kwargs: dict[str, Any] = {"width": "stretch"}
    if _supports_kwarg(st.pyplot, "alt"):
        pyplot_kwargs["alt"] = (
            f"Xác suất hiệu chỉnh 8 lớp tổn thương da, cao nhất là {top1_cls} ({top1_prob * 100.0:.2f}%), "
            f"tổng xác suất nhóm chuyển khám {prediction.p_refer * 100.0:.2f}% so với ngưỡng khóa {prediction.tau_star * 100.0:.2f}%"
        )
    try:
        st.pyplot(fig, **pyplot_kwargs)
    finally:
        plt.close(fig)


def _render_probability_panel(prediction: ScreeningPrediction, *, key_suffix: str) -> None:
    st.html(
        f"""
        <div style="
            font-size: 0.95rem;
            font-weight: 600;
            color: {_INK};
            padding-bottom: 8px;
            border-bottom: 1px solid {_BORDER};
            margin-bottom: 4px;
        ">
            Chẩn đoán khả dĩ và phân bố 8 lớp
        </div>
        """
    )

    rows_html: list[str] = []
    for rank, (cls_name, prob) in enumerate(prediction.top3, start=1):
        in_referral = cls_name in _REFERRAL_SET
        group_tag = "Chuyển khám" if in_referral else "Lành tính"
        tag_color = _DANGER_TEXT if in_referral else _MUTED
        short_name = html.escape(_SHORT_CLASS_NAMES_VI[cls_name])

        if rank == 1:
            row_bg = _BG_SUBTLE
            padding = "10px 8px"
            prob_size = "1.32rem"
            prob_weight = "600"
            prob_color = _DANGER if in_referral else _INK
        else:
            row_bg = _BG_WHITE
            padding = "8px 8px"
            prob_size = "0.98rem"
            prob_weight = "500"
            prob_color = _BODY

        rows_html.append(
            f"""
            <div style="
                display: flex;
                flex-wrap: wrap;
                align-items: center;
                justify-content: space-between;
                gap: 4px 12px;
                padding: {padding};
                background-color: {row_bg};
                border-bottom: 1px solid {_BORDER};
            ">
                <div style="display: flex; align-items: baseline; gap: 10px; min-width: 0; flex: 1 1 190px;">
                    <span style="
                        font-family: {_MONO_FONT};
                        font-variant-numeric: tabular-nums;
                        font-size: 0.76rem;
                        font-weight: 600;
                        color: {_MUTED};
                        flex-shrink: 0;
                    ">{rank:02d}</span>
                    <div style="min-width: 0;">
                        <div style="font-size: 0.88rem; font-weight: 600; color: {_INK}; line-height: 1.3;">
                            {html.escape(cls_name)} · {short_name}
                        </div>
                        <div style="font-size: 0.75rem; color: {tag_color}; margin-top: 2px;">
                            {group_tag}
                        </div>
                    </div>
                </div>
                <div style="
                    font-size: {prob_size};
                    font-weight: {prob_weight};
                    color: {prob_color};
                    font-variant-numeric: tabular-nums;
                    white-space: nowrap;
                    flex-shrink: 0;
                ">{prob * 100.0:.2f}%</div>
            </div>
            """
        )

    st.html(f"<div>{''.join(rows_html)}</div>")
    _render_probability_chart(prediction, key_suffix=key_suffix)


def _mono_span(text: str) -> str:
    return f'<span style="font-family:{_MONO_FONT};font-variant-numeric:tabular-nums;">{html.escape(text)}</span>'


def _render_audit_content(bundle: LoadedScreeningBundle, prediction: ScreeningPrediction) -> None:
    order = sorted(range(len(CLASS_NAMES)), key=lambda i: float(prediction.calibrated_probs[i]), reverse=True)
    prob_df = pd.DataFrame(
        [
            {
                "Lớp": CLASS_NAMES[idx],
                "Tên lâm sàng": CLASS_LABELS_VI[CLASS_NAMES[idx]],
                "Nhóm": "Chuyển khám" if CLASS_NAMES[idx] in _REFERRAL_SET else "Lành tính",
                "Xác suất hiệu chỉnh": f"{float(prediction.calibrated_probs[idx]) * 100.0:.2f}%",
            }
            for idx in order
        ]
    )
    _render_table(
        prob_df,
        alt="Bảng xác suất hiệu chỉnh nhiệt độ đầy đủ cho 8 lớp tổn thương da",
    )

    ood_html = "Chưa nạp bộ kiểm định OOD"
    if prediction.ood is not None:
        ent_txt = f"{prediction.ood.normalized_entropy:.3f}" if prediction.ood.normalized_entropy is not None else "N/A"
        ood_html = _mono_span(
            f"Cosine {prediction.ood.cosine_distance:.4f}/{prediction.ood.cosine_threshold:.4f} | "
            f"Mahalanobis ({prediction.ood.nearest_class_name}) {prediction.ood.maha_distance:.2f}/{prediction.ood.maha_threshold:.2f} | "
            f"Entropy {ent_txt}/{prediction.ood.entropy_threshold:.2f}"
        )

    age_vi = _format_age_vi(prediction.metadata_used.get("age_approx"))
    sex_vi = _format_metadata_value_vi(prediction.metadata_used.get("sex"), _SEX_CLEAN_LABELS)
    site_vi = _format_metadata_value_vi(prediction.metadata_used.get("anatom_site_general"), _SITE_CLEAN_LABELS)

    tta_label = "ON" if prediction.use_tta else "OFF"
    _render_kv_rows(
        [
            (
                "Tổ hợp mô hình",
                _mono_span(
                    f"{bundle.model_id} | {len(bundle.classifiers)} ckpt | TTA 4x: {tta_label} | "
                    f"{bundle.device} | {prediction.infer_time_ms:.0f} ms"
                ),
            ),
            (
                "Hiệu chỉnh và ngưỡng khóa",
                _mono_span(
                    f"T* = {prediction.temperature:.6f} | τ* = {prediction.tau_star * 100.0:.2f}% ({prediction.tau_star:.6f})"
                ),
            ),
            ("Tầng Grad-CAM", _mono_span(prediction.gradcam.target_layer_name)),
            ("Chỉ số OOD", ood_html),
            ("Siêu dữ liệu đưa vào", html.escape(f"Tuổi {age_vi}, giới tính {sex_vi}, vị trí {site_vi}")),
        ]
    )


def _render_reference_content(selected_case: dict[str, Any]) -> None:
    exp = selected_case["expected_prediction"]
    note_vi = _normalize_tau_text(str(selected_case["clinical_note_vi"]))
    refer_txt = "Có" if exp["refer_recommended"] else "Không"
    s_refer_txt = f"{float(exp['s_refer']) * 100.0:.2f}%"
    _render_kv_rows(
        [
            ("Mã ảnh và cụm tổn thương", _mono_span(f"{selected_case['image']} | {selected_case['cluster_id']}")),
            (
                "Chẩn đoán thật",
                html.escape(f"{selected_case['true_label']} ({CLASS_LABELS_VI[selected_case['true_label']]})"),
            ),
            ("Tình huống minh họa", html.escape(str(selected_case["title_vi"]))),
            ("Ghi chú lâm sàng", html.escape(note_vi)),
            (
                "Tham chiếu gốc (ensemble_4models_tta4x)",
                f"Dự đoán {_mono_span(str(exp['pred_label']))}, "
                f"xác suất chuyển khám {_mono_span(s_refer_txt)}, "
                f"khuyến nghị chuyển khám: {refer_txt}.",
            ),
        ]
    )


def _render_audit_and_reference_expanders(
    bundle: LoadedScreeningBundle,
    prediction: ScreeningPrediction,
    *,
    selected_case: dict[str, Any] | None,
) -> None:
    st.html(f'<div style="border-top: 1px solid {_BORDER}; margin: 18px 0 10px 0;"></div>')

    with _open_expander("Bảng xác suất chi tiết 8 lớp và thông số kỹ thuật", expanded=False):
        _render_audit_content(bundle, prediction)

    if selected_case is not None:
        with _open_expander("Thông tin tham chiếu ca kiểm chứng (tập test)", expanded=False):
            _render_reference_content(selected_case)


def _render_results(
    bundle: LoadedScreeningBundle,
    prediction: ScreeningPrediction,
    *,
    selected_case: dict[str, Any] | None = None,
    source_label: str,
    key_suffix: str,
) -> None:
    _render_context_strip(prediction, source_label=source_label)
    is_ood_flagged = prediction.ood is not None and prediction.ood.is_ood

    if is_ood_flagged:
        # Clinical safety gate: suppress referral/benign verdict cards for out-of-distribution inputs.
        _render_ood_hold_card(prediction)
        col_img, _ = st.columns([1.0, 1.4], gap="large")
        with col_img, st.container(key="optical_stage_ood", border=False):
            _render_image(
                prediction.input_rgb,
                alt="Ảnh đầu vào không giống ảnh soi da chuẩn và đã bị bộ kiểm định OOD gắn cờ",
            )
            _render_optical_image_label("Ảnh đầu vào bị gắn cờ OOD")

        st.html(f'<div style="border-top: 1px solid {_BORDER}; margin: 18px 0 10px 0;"></div>')
        with _open_expander("Xem đầu ra thô (chỉ kiểm chứng OOD, không dùng lâm sàng)", expanded=False):
            st.html(
                f"""
                <div style="font-size: 0.8rem; color: {_MUTED}; margin-bottom: 10px;">
                    Tham khảo nội bộ: xác suất chuyển khám
                    <span style="font-family:{_MONO_FONT};font-variant-numeric:tabular-nums;color:{_INK};">
                        {prediction.p_refer * 100.0:.2f}%</span>
                    (ngưỡng khóa
                    <span style="font-family:{_MONO_FONT};font-variant-numeric:tabular-nums;color:{_INK};">
                        τ* = {prediction.tau_star * 100.0:.2f}%</span>).
                </div>
                """
            )
            _render_two_column_pair(
                lambda: _render_visual_panel(
                    prediction,
                    toolbar_key="optical_toolbar_ood_raw",
                    stage_key="optical_stage_ood_raw",
                    view_mode_key="optical_view_mode_ood_raw",
                ),
                lambda: _render_probability_panel(prediction, key_suffix=f"ood_{key_suffix}"),
            )
            st.html(f'<div style="border-top: 1px solid {_BORDER}; margin: 16px 0 8px 0;"></div>')
            _render_audit_content(bundle, prediction)
            if selected_case is not None:
                st.html(f'<div style="border-top: 1px solid {_BORDER}; margin: 14px 0 8px 0;"></div>')
                _render_reference_content(selected_case)
        return

    _render_verdict_hero(prediction, min_sensitivity_target=bundle.min_sensitivity_target)

    _render_two_column_pair(
        lambda: _render_visual_panel(
            prediction,
            toolbar_key="optical_toolbar_main",
            stage_key="optical_stage_main",
            view_mode_key="optical_view_mode_main",
        ),
        lambda: _render_probability_panel(prediction, key_suffix=key_suffix),
    )

    _render_audit_and_reference_expanders(bundle, prediction, selected_case=selected_case)


def main() -> None:
    """Render the clinical dermoscopy screening Streamlit application."""
    st.set_page_config(
        page_title="Sàng lọc tổn thương da từ ảnh soi da (ML13)",
        page_icon=":material/dermatology:",
        layout="wide",
        initial_sidebar_state="auto",
    )
    _inject_scoped_optical_styles()

    st.title("Sàng lọc tổn thương da từ ảnh soi da", anchor=False)
    # Render the mandatory disclaimer once above model loading, inputs, and inference outputs.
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
        return

    for warn_msg in bundle.warnings:
        st.warning(warn_msg)

    sample_cases_payload = _get_cached_sample_cases()
    has_sample_cases = sample_cases_payload is not None

    source_options: list[str] = []
    if has_sample_cases:
        source_options.append("Ca mẫu")
    source_options.append("Tải ảnh")
    if DEFAULT_OOD_SAMPLE_IMAGE_PATH.is_file():
        source_options.append("Mẫu OOD")

    if "last_input_mode" not in st.session_state or st.session_state["last_input_mode"] not in source_options:
        st.session_state["last_input_mode"] = source_options[0]

    with st.sidebar:
        st.header("Đầu vào", anchor=False)
        chosen_mode = st.segmented_control(
            "Nguồn ảnh",
            options=source_options,
            default=st.session_state["last_input_mode"],
            width="stretch",
            key="input_mode_control",
        )
        # Keep the previous mode active if the user clicks the already-selected segment.
        input_mode = str(chosen_mode) if chosen_mode in source_options else str(st.session_state["last_input_mode"])
        st.session_state["last_input_mode"] = input_mode

        selected_case: dict[str, Any] | None = None
        selected_rgb = None
        source_label = input_mode

        default_age: float | None = None
        default_sex: str | None = None
        default_site: str | None = None

        if input_mode == "Ca mẫu" and sample_cases_payload is not None:
            cases: list[dict[str, Any]] = list(sample_cases_payload["cases"])
            display_labels = [_format_case_label(c) for c in cases]
            chosen_label = str(
                st.selectbox("Chọn ca kiểm chứng", options=display_labels, index=0, key="sample_case_select")
                or display_labels[0]
            )
            selected_case = cases[display_labels.index(chosen_label)]
            source_label = chosen_label
            case_img_path = resolve_sample_case_image_path(selected_case)
            if case_img_path.is_file():
                selected_rgb = load_rgb_image(case_img_path)
            meta = selected_case.get("metadata", {})
            default_age = meta.get("age_approx")
            default_sex = meta.get("sex")
            default_site = meta.get("anatom_site_general")
        elif input_mode == "Mẫu OOD":
            source_label = "Mẫu OOD minh họa"
            selected_rgb = load_rgb_image(DEFAULT_OOD_SAMPLE_IMAGE_PATH)

        st.space("small")
        st.subheader("Thông tin lâm sàng (tùy chọn)", anchor=False)

        median_age = f"{bundle.metadata_preprocessor.age_median_:.0f}"
        case_key_suffix = str(selected_case["case_id"]) if selected_case is not None else input_mode
        omit_all_meta = st.toggle(
            "Bỏ trống thông tin lâm sàng",
            value=False,
            help=f"Khi bật, mô hình dùng nhãn 'unknown' và tuổi trung vị tập huấn luyện ({median_age} tuổi).",
            key=f"omit_all_{case_key_suffix}",
        )

        if omit_all_meta:
            age_input: float | None = None
            sex_input: str | None = None
            site_input: str | None = None
        else:
            init_age = max(0, min(95, int(round(float(default_age))))) if default_age is not None else None
            age_val = st.number_input(
                "Tuổi (năm)",
                min_value=0,
                max_value=95,
                value=init_age,
                step=5,
                placeholder=f"Không rõ ({median_age})",
                help=f"Để trống nếu không rõ; mô hình dùng trung vị tập huấn luyện ({median_age} tuổi).",
                key=f"age_{case_key_suffix}",
            )
            age_input = float(age_val) if age_val is not None else None

            sex_options = list(_SEX_CLEAN_LABELS.keys())
            sex_default_lbl = _reverse_lookup(_SEX_CLEAN_LABELS, default_sex)
            chosen_sex_lbl = str(
                st.selectbox(
                    "Giới tính",
                    options=sex_options,
                    index=sex_options.index(sex_default_lbl),
                    key=f"sex_{case_key_suffix}",
                )
                or sex_default_lbl
            )
            sex_input = _validate_canonical_meta(_SEX_CLEAN_LABELS[chosen_sex_lbl], SEX_DISPLAY_TO_VALUE)

            site_options = list(_SITE_CLEAN_LABELS.keys())
            site_default_lbl = _reverse_lookup(_SITE_CLEAN_LABELS, default_site)
            chosen_site_lbl = str(
                st.selectbox(
                    "Vị trí tổn thương",
                    options=site_options,
                    index=site_options.index(site_default_lbl),
                    key=f"site_{case_key_suffix}",
                )
                or site_default_lbl
            )
            site_input = _validate_canonical_meta(_SITE_CLEAN_LABELS[chosen_site_lbl], SITE_DISPLAY_TO_VALUE)

        st.space("small")
        with _open_expander("Tùy chọn phân tích nâng cao", expanded=False):
            use_tta = st.toggle("Bật TTA 4x đối xứng", value=bundle.default_use_tta, key="opt_use_tta")
            use_mini_unet_roi = st.toggle(
                "Cắt ROI (Mini U-Net)",
                value=False,
                disabled=bundle.mini_unet is None,
                help="Phân đoạn tổn thương bằng Mini U-Net và cắt vùng đệm biên 15%.",
                key="opt_use_unet",
            )
            gradcam_options = ["Lớp dự đoán Top-1"] + [f"{c} ({_SHORT_CLASS_NAMES_VI[c]})" for c in CLASS_NAMES]
            gradcam_choice = str(
                st.selectbox("Lớp mục tiêu Grad-CAM", options=gradcam_options, index=0, key="opt_gradcam_target")
                or gradcam_options[0]
            )
            gradcam_target_idx = (
                None
                if gradcam_choice == "Lớp dự đoán Top-1"
                else CLASS_TO_IDX[gradcam_choice.split(" ", maxsplit=1)[0]]
            )

        st.space("small")
        _render_sidebar_footer(bundle)

    if input_mode == "Tải ảnh":
        st.html(f'<div style="border-top: 1px solid {_BORDER}; margin: 0 0 18px 0;"></div>')
        # Keep the uploader in a fixed column slot so uploading does not unmount and reset state.
        col_up, _ = st.columns([1.2, 1.0], gap="large")
        with col_up:
            uploaded = st.file_uploader(
                "Tải ảnh soi da (.jpg, .jpeg, .png)",
                type=["jpg", "jpeg", "png"],
                key="main_dermoscopy_uploader",
            )
            if uploaded is not None:
                try:
                    with Image.open(uploaded) as handle:
                        selected_rgb = load_rgb_image(handle)
                        source_label = f"Ảnh tải lên ({uploaded.name})"
                except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
                    st.error(
                        f"Không thể đọc tệp ảnh đã tải lên ({exc}). Vui lòng chọn tệp JPG hoặc PNG hợp lệ và thử lại."
                    )
                    selected_rgb = None
            else:
                st.caption("Chụp qua đèn soi da, tổn thương ở trung tâm.")
    elif input_mode == "Ca mẫu" and selected_case is not None and selected_rgb is None:
        st.error(
            f"Không tìm thấy tệp ảnh ca mẫu `{selected_case['image_path']}`. "
            "Chạy `python -m src.data.download_data` để tải dữ liệu hoặc chọn mục **Tải ảnh**."
        )

    if selected_rgb is not None:
        with _open_loading_slot(height=480):
            with st.spinner("Đang phân tích ảnh soi da, tính Grad-CAM và kiểm định OOD..."):
                prediction = predict_single_image(
                    bundle,
                    selected_rgb,
                    age_approx=age_input,
                    sex=sex_input,
                    anatom_site_general=site_input,
                    use_tta=use_tta,
                    use_mini_unet_roi=use_mini_unet_roi,
                    gradcam_target_class=gradcam_target_idx,
                )
            _render_results(
                bundle,
                prediction,
                selected_case=selected_case,
                source_label=source_label,
                key_suffix=case_key_suffix,
            )


if __name__ == "__main__":
    main()

"""Dermoscopy viewer payload caching, CCv2/native rendering, and Grad-CAM/ROI notes."""

from __future__ import annotations

import html
from typing import TYPE_CHECKING, Any

import numpy as np
import streamlit as st

from app.components import dermoscopy_viewer
from app.state import MAX_SESSION_CACHE_ENTRIES, MAX_UPLOAD_CACHE_ENTRIES
from app.ui.styles import (
    BORDER_FOCUS_WARN_PCT,
    EMPTY_GRADCAM_NOTICE_VI,
    INK,
    MUTED,
    VIEWER_TEXT,
    WARN_AMBER,
    WARN_BORDER,
    WARN_TINT,
    fmt_vi_decimal,
    render_image,
)

if TYPE_CHECKING:
    from src.app_inference import ScreeningPrediction


def has_gradcam_signal(heatmap: Any) -> bool:
    """Match src/evaluation/gradcam.py positive attribution check before reporting border ratio."""
    hm = np.asarray(heatmap, dtype=np.float64)
    if hm.ndim != 2 or hm.size == 0 or not np.isfinite(hm).all():
        return False
    return float(np.maximum(hm, 0.0).sum()) > 1e-12


def has_valid_roi(prediction: ScreeningPrediction) -> bool:
    """Return True when Mini U-Net produced both a mask and ROI crop metadata."""
    return bool(prediction.used_mini_unet and prediction.roi_result is not None and prediction.roi_mask is not None)


def get_or_build_viewer_payload(
    prediction: ScreeningPrediction,
    *,
    instance_id: str,
    source_fingerprint: str,
    neutral_subject: str,
    ood_hold: bool,
) -> dict[str, Any]:
    """Build and cache base64 image payloads per instance so cosmetic reruns never re-encode PNGs."""
    import src.app_inference as app_inference

    is_upload = source_fingerprint.startswith("upload:")
    store_name = "upload_viewer_payload_cache" if is_upload else "viewer_payload_cache"
    max_entries = MAX_UPLOAD_CACHE_ENTRIES if is_upload else MAX_SESSION_CACHE_ENTRIES
    payload_store: dict[str, dict[str, Any]] = st.session_state[store_name]
    payload_key = f"{instance_id}:{'ood' if ood_hold else 'std'}"

    if payload_key in payload_store:
        return payload_store[payload_key]

    has_gradcam = has_gradcam_signal(prediction.gradcam.heatmap)
    has_roi = has_valid_roi(prediction)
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

    original_src = dermoscopy_viewer.encode_rgb_to_data_uri(prediction.input_rgb)
    compare_base_rgb = prediction.effective_rgb if has_roi else prediction.input_rgb
    compare_base_src = (
        original_src
        if np.array_equal(compare_base_rgb, prediction.input_rgb)
        else dermoscopy_viewer.encode_rgb_to_data_uri(compare_base_rgb)
    )

    gradcam_src: str | None = None
    if not ood_hold and has_gradcam:
        gradcam_src = dermoscopy_viewer.encode_rgb_to_data_uri(prediction.gradcam.overlay_rgb)

    roi_contour_src: str | None = None
    roi_effective_src: str | None = None
    roi_effective_label = "Ảnh cắt ROI (+15% biên)"
    roi_effective_alt = f"Ảnh cắt vùng tổn thương ROI của {neutral_subject}"
    if not ood_hold and has_roi and prediction.roi_mask is not None:
        contour_rgb = app_inference.draw_mask_contour_overlay(prediction.input_rgb, prediction.roi_mask)
        roi_contour_src = dermoscopy_viewer.encode_rgb_to_data_uri(contour_rgb)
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
            "emptyGradcamNotice": EMPTY_GRADCAM_NOTICE_VI,
        },
    }

    while len(payload_store) >= max_entries:
        del payload_store[next(iter(payload_store))]
    payload_store[payload_key] = payload
    return payload


def render_native_dark_caption(text: str) -> None:
    """Render a centered caption inside the dark native viewer stage."""
    st.html(
        f"""
        <div style="
            font-size: 0.8125rem;
            color: {VIEWER_TEXT};
            text-align: center;
            margin-top: 4px;
            line-height: 1.35;
        ">{html.escape(text)}</div>
        """
    )


def render_native_viewer_fallback(
    prediction: ScreeningPrediction,
    *,
    neutral_subject: str,
    toolbar_key: str,
    stage_key: str,
    view_mode_key: str,
    ood_hold: bool,
) -> None:
    """Native side-by-side fallback when Streamlit Custom Components v2 is unavailable."""
    import src.app_inference as app_inference

    if ood_hold:
        with st.container(key=stage_key, border=False):
            render_image(
                prediction.input_rgb,
                alt=f"Ảnh đầu vào của {neutral_subject}",
            )
        return

    has_gradcam = has_gradcam_signal(prediction.gradcam.heatmap)
    has_roi = has_valid_roi(prediction)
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
                <div style="color: {VIEWER_TEXT}; font-size: 0.8125rem; font-weight: 600;">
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
                        render_image(compare_base_rgb, alt=f"{compare_base_lbl} của {neutral_subject}")
                        render_native_dark_caption(compare_base_lbl)
                    with c2:
                        render_image(
                            prediction.gradcam.overlay_rgb,
                            alt=f"Bản đồ vùng chú ý Grad-CAM lớp {target_cls} của {neutral_subject}",
                        )
                        render_native_dark_caption(f"Grad-CAM ({target_cls})")
                else:
                    render_image(compare_base_rgb, alt=f"{compare_base_lbl} của {neutral_subject}")
                    render_native_dark_caption(compare_base_lbl)
            elif active_view == "Ảnh gốc":
                render_image(prediction.input_rgb, alt=f"Ảnh soi da gốc của {neutral_subject}")
                render_native_dark_caption("Ảnh soi da gốc")
            elif active_view == "Grad-CAM":
                if has_gradcam:
                    render_image(
                        prediction.gradcam.overlay_rgb,
                        alt=f"Bản đồ vùng chú ý Grad-CAM lớp {target_cls} của {neutral_subject}",
                    )
                    render_native_dark_caption(f"Grad-CAM ({target_cls})")
                else:
                    render_image(compare_base_rgb, alt=f"{compare_base_lbl} của {neutral_subject}")
                    render_native_dark_caption(compare_base_lbl)
            elif active_view == "ROI" and has_roi and prediction.roi_mask is not None:
                contour_img = app_inference.draw_mask_contour_overlay(prediction.input_rgb, prediction.roi_mask)
                roi_img = prediction.input_rgb if roi_fallback else prediction.effective_rgb
                roi_cap = (
                    "Ảnh gốc giữ nguyên (diện tích mặt nạ ngoài ngưỡng 3%-92%)"
                    if roi_fallback
                    else "Ảnh cắt ROI (+15% biên)"
                )
                c1, c2 = st.columns(2, gap="small")
                with c1:
                    render_image(contour_img, alt=f"Đường viền phân đoạn Mini U-Net của {neutral_subject}")
                    render_native_dark_caption("Viền phân đoạn Mini U-Net")
                with c2:
                    render_image(roi_img, alt=f"{roi_cap} của {neutral_subject}")
                    render_native_dark_caption(roi_cap)


def render_gradcam_and_roi_notes(prediction: ScreeningPrediction) -> None:
    """Render honest Grad-CAM border focus status and Mini U-Net summary below the viewer."""
    has_signal = has_gradcam_signal(prediction.gradcam.heatmap)
    border_pct = prediction.gradcam.border_focus_ratio * 100.0
    border_txt = f"{fmt_vi_decimal(border_pct, 1)}%"
    target_cls = html.escape(prediction.gradcam.target_class_name)

    if not has_signal:
        st.html(
            f"""
            <div role="status" style="
                background-color: {WARN_TINT};
                border: 1px solid {WARN_BORDER};
                border-left: 3px solid {WARN_AMBER};
                border-radius: 6px;
                padding: 7px 10px;
                margin-top: 6px;
                font-size: 0.8125rem;
                color: {INK};
                line-height: 1.45;
                max-width: 580px;
            ">{html.escape(EMPTY_GRADCAM_NOTICE_VI)}</div>
            """
        )
    elif border_pct >= BORDER_FOCUS_WARN_PCT:
        st.html(
            f"""
            <div role="alert" style="
                background-color: {WARN_TINT};
                border: 1px solid {WARN_BORDER};
                border-left: 3px solid {WARN_AMBER};
                border-radius: 6px;
                padding: 7px 10px;
                margin-top: 6px;
                font-size: 0.8125rem;
                color: {INK};
                line-height: 1.45;
                max-width: 580px;
            ">
                <strong style="color: {WARN_AMBER};">Cảnh báo chú ý vùng viền ({border_txt})</strong>:
                tỷ lệ tín hiệu Grad-CAM lớp {target_cls} ở dải viền 15% cao, cần kiểm tra nhiễu viền tối, thước đo hoặc tóc.
            </div>
            """
        )
    else:
        st.html(
            f"""
            <div style="
                font-size: 0.8125rem;
                color: {MUTED};
                margin-top: 6px;
                line-height: 1.4;
                font-variant-numeric: tabular-nums;
                max-width: 580px;
            ">
                Grad-CAM lớp <strong style="color: {INK};">{target_cls}</strong>:
                tỷ lệ tín hiệu dải viền 15% là
                <strong style="color: {INK};">{border_txt}</strong>
                (không thay thế phân đoạn tổn thương).
            </div>
            """
        )

    if has_valid_roi(prediction) and prediction.roi_result is not None:
        mask_txt = f"{fmt_vi_decimal(prediction.roi_result.raw_area_ratio * 100.0, 1)}%"
        fb_note = (
            "giữ nguyên ảnh gốc do diện tích ngoài ngưỡng 3%-92%"
            if prediction.roi_result.used_fallback
            else "đã cắt ROI đệm biên 15%"
        )
        st.html(
            f"""
            <div style="
                font-size: 0.8125rem;
                color: {MUTED};
                margin-top: 3px;
                line-height: 1.4;
                font-variant-numeric: tabular-nums;
                max-width: 580px;
            ">
                Mặt nạ Mini U-Net: <strong style="color: {INK};">{mask_txt}</strong> ({fb_note}).
            </div>
            """
        )


def render_viewer_column(
    prediction: ScreeningPrediction,
    *,
    instance_id: str,
    source_fingerprint: str,
    neutral_subject: str,
    key_suffix: str,
    ood_hold: bool,
) -> None:
    """Mount the interactive CCv2 viewer or fall back to native Streamlit image tabs."""
    toolbar_key = "native_viewer_toolbar_ood_raw" if key_suffix.startswith("ood_raw") else "native_viewer_toolbar"
    stage_key = (
        "native_viewer_stage_ood"
        if ood_hold
        else ("native_viewer_stage_ood_raw" if key_suffix.startswith("ood_raw") else "native_viewer_stage")
    )
    if dermoscopy_viewer.is_ccv2_available():
        payload = get_or_build_viewer_payload(
            prediction,
            instance_id=instance_id,
            source_fingerprint=source_fingerprint,
            neutral_subject=neutral_subject,
            ood_hold=ood_hold,
        )
        mounted = dermoscopy_viewer.mount_dermoscopy_viewer(payload, key=f"ccv2_viewer_{key_suffix}")
        if not mounted:
            render_native_viewer_fallback(
                prediction,
                neutral_subject=neutral_subject,
                toolbar_key=toolbar_key,
                stage_key=stage_key,
                view_mode_key=f"native_view_mode_{key_suffix}",
                ood_hold=ood_hold,
            )
    else:
        render_native_viewer_fallback(
            prediction,
            neutral_subject=neutral_subject,
            toolbar_key=toolbar_key,
            stage_key=stage_key,
            view_mode_key=f"native_view_mode_{key_suffix}",
            ood_hold=ood_hold,
        )

    if not ood_hold:
        render_gradcam_and_roi_notes(prediction)

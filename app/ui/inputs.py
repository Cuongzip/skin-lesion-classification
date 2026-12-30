"""Top bar, context bar, local upload workflow, curated case library, and thumbnail strip."""

from __future__ import annotations

import hashlib
import html
import io
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import streamlit as st
from numpy.typing import NDArray
from PIL import Image, ImageOps, UnidentifiedImageError

from app.components import case_library, case_strip, dermoscopy_viewer
from app.state import (
    bump_input_switch_seq,
    choose_default_case_id,
    clear_upload_and_return_to_case,
    get_cached_thumbnail_uri,
    invoke_in_dialog,
    purge_upload_cache,
    reverse_lookup,
    switch_to_case,
    switch_to_ood,
    switch_to_upload,
    validate_canonical_meta,
)
from app.ui.styles import (
    BORDER,
    INK,
    MUTED,
    SANS_FONT,
    SEX_CLEAN_LABELS,
    SITE_CLEAN_LABELS,
    VIEWER_MUTED,
    fmt_vi_decimal,
    format_short_filename,
    render_image,
)
from src.config import CLASS_NAMES

if TYPE_CHECKING:
    from src.app_inference import LoadedScreeningBundle

MAX_UPLOAD_PIXELS: Final[int] = 24_000_000
ALLOWED_UPLOAD_EXTENSIONS: Final[frozenset[str]] = frozenset({".jpg", ".jpeg", ".png"})
ALLOWED_PIL_FORMATS: Final[frozenset[str]] = frozenset({"JPEG", "PNG"})


def render_top_bar(*, has_curated_cases: bool, bundle_ready: bool, input_mode: str) -> None:
    """Render the single-row workstation header and primary action buttons."""
    import src.app_inference as app_inference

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
                disabled=not (
                    bundle_ready and (has_curated_cases or app_inference.DEFAULT_OOD_SAMPLE_IMAGE_PATH.is_file())
                ),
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
                switch_to_upload(clear_existing=False)
                st.rerun()


def render_context_row(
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
    """Render the active case/upload context line with metadata and navigation actions."""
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
                f'<span style="color: {BORDER};" aria-hidden="true">·</span>'
                f'<span style="font-size: 0.875rem; color: {MUTED};">{html.escape(detail_text)}</span>'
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
                        font-family: {SANS_FONT};
                        line-height: 1.35;
                    ">
                        <span style="
                            font-size: 0.9375rem;
                            font-weight: 600;
                            color: {INK};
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
                    switch_to_case(str(available_cases[idx_pos - 1]["case_id"]))
                    st.rerun()
                if st.button(
                    "Ca tiếp",
                    key="ctx_next_case",
                    type="tertiary",
                    icon=":material/chevron_right:",
                    icon_position="right",
                    disabled=next_disabled,
                ):
                    switch_to_case(str(available_cases[idx_pos + 1]["case_id"]))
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
                        font-family: {SANS_FONT};
                        line-height: 1.35;
                    ">
                        <span style="font-size: 0.9375rem; font-weight: 600; color: {INK};">
                            Mẫu kiểm tra OOD
                        </span>
                    </div>
                    """
                )
        elif input_mode == "upload" and upload_state is not None:
            full_name = str(upload_state["name"])
            short_name = format_short_filename(full_name)
            safe_full_attr = html.escape(full_name, quote=True)
            detail_html = (
                f'<span style="color: {BORDER};" aria-hidden="true">·</span>'
                f'<span style="font-size: 0.875rem; color: {MUTED};">{html.escape(detail_text)}</span>'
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
                        font-family: {SANS_FONT};
                        line-height: 1.35;
                    ">
                        <span
                            title="{safe_full_attr}"
                            aria-label="Ảnh tải lên: {safe_full_attr}"
                            style="font-size: 0.9375rem; font-weight: 600; color: {INK};"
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
                    switch_to_upload(clear_existing=True)
                    st.rerun()
                if available_cases and st.button(
                    "Xóa và về ca mẫu",
                    key="ctx_remove_upload",
                    type="tertiary",
                    icon=":material/delete_outline:",
                ):
                    clear_upload_and_return_to_case(available_cases)
                    st.rerun()


def make_square_thumbnail(image_path: Path, size: int = 160) -> Image.Image | None:
    """Load and center-crop a sample image into a square thumbnail for native grid fallback."""
    import src.app_inference as app_inference

    try:
        rgb = app_inference.load_rgb_image(image_path)
    except Exception:
        return None
    return ImageOps.fit(Image.fromarray(rgb, mode="RGB"), (size, size), method=Image.Resampling.BILINEAR)


def handle_case_library_select() -> None:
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
        switch_to_case(str(sel["case_id"]))
        st.session_state["library_selection_pending_rerun"] = True
    elif kind == "ood":
        switch_to_ood()
        st.session_state["library_selection_pending_rerun"] = True


def build_case_library_payload(
    available_cases: list[dict[str, Any]],
    *,
    active_case_id: str | None,
    is_ood_active: bool,
) -> dict[str, Any]:
    """Assemble thumbnail payload for the CCv2 case library grid."""
    import src.app_inference as app_inference

    case_items: list[dict[str, Any]] = []
    for item in available_cases:
        img_path: Path = item["image_path"]
        try:
            mtime_ns = img_path.stat().st_mtime_ns
        except OSError:
            mtime_ns = 0
        thumb_src = get_cached_thumbnail_uri(str(img_path), mtime_ns, size=224)
        case_items.append(
            {
                "caseId": str(item["case_id"]),
                "label": str(item["neutral_label"]),
                "shortNum": f"{int(item['slot']):02d}",
                "thumbSrc": thumb_src,
            }
        )

    ood_path = app_inference.DEFAULT_OOD_SAMPLE_IMAGE_PATH
    ood_item: dict[str, Any] | None = None
    if ood_path.is_file():
        try:
            ood_mtime = ood_path.stat().st_mtime_ns
        except OSError:
            ood_mtime = 0
        ood_item = {
            "thumbSrc": get_cached_thumbnail_uri(str(ood_path), ood_mtime, size=112),
        }

    return {
        "cases": case_items,
        "ood": ood_item,
        "activeCaseId": active_case_id,
        "isOodActive": is_ood_active,
    }


def render_library_grid(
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
                thumb = make_square_thumbnail(item["image_path"], size=160)
                if thumb is not None:
                    render_image(thumb, alt=f"Ảnh soi da mẫu {neutral_label}", width="stretch")
                else:
                    st.caption(f"Không đọc được {neutral_label}.")
                if st.button(
                    neutral_label,
                    key=f"{key_prefix}_ca_{slot:02d}",
                    type="primary" if is_active else "secondary",
                    icon=":material/check:" if is_active else None,
                    width="stretch",
                ):
                    switch_to_case(str(item["case_id"]))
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
                thumb = make_square_thumbnail(item["image_path"], size=160)
                if thumb is not None:
                    render_image(thumb, alt=f"Ảnh soi da mẫu {neutral_label}", width="stretch")
                if st.button(
                    neutral_label,
                    key=f"{key_prefix}_ca_{slot:02d}",
                    type="primary" if is_active else "secondary",
                    icon=":material/check:" if is_active else None,
                    width="stretch",
                ):
                    switch_to_case(str(item["case_id"]))
                    st.rerun()


def render_ood_library_row(*, key_prefix: str, is_active: bool) -> None:
    """Native OOD sample selector fallback when Custom Components v2 is unavailable."""
    import src.app_inference as app_inference

    ood_path = app_inference.DEFAULT_OOD_SAMPLE_IMAGE_PATH
    if not ood_path.is_file():
        return
    st.html(f'<hr style="border: none; border-top: 1px solid {BORDER}; margin: 8px 0;" />')
    c_img, c_btn = st.columns([0.25, 2.75], vertical_alignment="center", gap="small")
    with c_img:
        thumb = make_square_thumbnail(ood_path, size=96)
        if thumb is not None:
            render_image(thumb, alt="Ảnh mẫu kiểm tra ngoài phân phối OOD", width="stretch")
    with c_btn:
        if st.button(
            "Mẫu kiểm tra ngoài phân phối (OOD)",
            key=f"{key_prefix}_open_ood",
            type="primary" if is_active else "secondary",
            icon=":material/check:" if is_active else None,
            width="stretch",
        ):
            switch_to_ood()
            st.rerun()


def render_library_body(available_cases: list[dict[str, Any]], *, in_dialog: bool) -> None:
    """Render the neutral sample case library inside a dialog or inline fallback container."""
    import src.app_inference as app_inference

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

        if dermoscopy_viewer.is_ccv2_available() and (
            available_cases or app_inference.DEFAULT_OOD_SAMPLE_IMAGE_PATH.is_file()
        ):
            payload = build_case_library_payload(
                available_cases,
                active_case_id=active_case_id,
                is_ood_active=is_ood_active,
            )
            mounted = case_library.mount_case_library(
                payload,
                key="case_library_grid",
                on_select_change=handle_case_library_select,
            )
            if mounted is not None:
                return

        render_library_grid(available_cases, key_prefix="lib", active_case_id=active_case_id)
        render_ood_library_row(key_prefix="lib", is_active=is_ood_active)


def open_library_panel(available_cases: list[dict[str, Any]]) -> None:
    """Open the sample case library modal or inline fallback."""
    opened = invoke_in_dialog(
        "Thư viện ca mẫu",
        lambda: render_library_body(available_cases, in_dialog=True),
        width="large",
    )
    if not opened:
        render_library_body(available_cases, in_dialog=False)


def validate_and_decode_upload(raw_name: str, raw_bytes: bytes) -> NDArray[np.uint8]:
    """Validate upload extension, PIL format, and 24 MP ceiling before allocating RGB pixels."""
    import src.app_inference as app_inference

    suffix = Path(raw_name or "upload.png").suffix.lower()
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        raise ValueError("Chỉ hỗ trợ định dạng ảnh JPEG (.jpg, .jpeg) hoặc PNG (.png).")

    if not raw_bytes:
        raise ValueError("Tệp ảnh rỗng, không có dữ liệu.")

    with Image.open(io.BytesIO(raw_bytes)) as handle:
        img_format = str(handle.format or "").upper()
        if img_format not in ALLOWED_PIL_FORMATS:
            raise ValueError(
                f"Định dạng nội dung tệp không hợp lệ ({img_format or 'không xác định'}); cần JPEG hoặc PNG."
            )
        width, height = handle.size
        total_pixels = int(width) * int(height)
        if total_pixels > MAX_UPLOAD_PIXELS:
            mp = total_pixels / 1_000_000.0
            raise ValueError(
                f"Ảnh tải lên có độ phân giải quá lớn ({width} × {height} px, {fmt_vi_decimal(mp, 1)} MP), "
                "vượt giới hạn tối đa 24 MP. Vui lòng thu nhỏ ảnh rồi thử lại."
            )
        if width < 16 or height < 16:
            raise ValueError("Kích thước ảnh quá nhỏ để phân tích soi da.")
        return app_inference.load_rgb_image(handle)


def render_upload_workspace(bundle: LoadedScreeningBundle, *, available_cases: list[dict[str, Any]]) -> None:
    """Render local image upload, validation, preview, and explicit clinical metadata submit form."""
    import src.app_inference as app_inference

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
                target_id = str(st.session_state.get("selected_case_id") or choose_default_case_id(available_cases))
                switch_to_case(target_id)
                st.rerun()

        uploaded = st.file_uploader(
            "Chọn ảnh soi da (.jpg, .jpeg, .png)",
            type=["jpg", "jpeg", "png"],
            key=f"dermoscopy_file_uploader_{nonce}",
        )

        if uploaded is None:
            if upload_state is not None and not bool(upload_state.get("analyzed")):
                purge_upload_cache(str(upload_state.get("fingerprint", "")) or None)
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
                    purge_upload_cache(old_fp)
                try:
                    rgb = validate_and_decode_upload(str(uploaded.name), raw_bytes)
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
                    bump_input_switch_seq()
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
        short_name = format_short_filename(full_name)
        col_prev, col_form = st.columns([1.05, 1.0], gap="large")
        with col_prev:
            with st.container(key="upload_preview_stage", border=False):
                render_image(rgb_img, alt="Ảnh soi da tải lên đang chờ phân tích", width="stretch")
                h, w = int(rgb_img.shape[0]), int(rgb_img.shape[1])
                st.html(
                    f"""
                    <div
                        title="{html.escape(full_name, quote=True)}"
                        style="
                            color: {VIEWER_MUTED};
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
                switch_to_upload(clear_existing=True)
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
            sex_options = list(SEX_CLEAN_LABELS.keys())
            sex_default = reverse_lookup(SEX_CLEAN_LABELS, upload_state.get("sex"))
            sex_lbl = str(
                st.selectbox(
                    "Giới tính",
                    options=sex_options,
                    index=sex_options.index(sex_default),
                    key=f"upload_sex_{upload_state['fingerprint']}",
                )
                or sex_default
            )
            site_options = list(SITE_CLEAN_LABELS.keys())
            site_default = reverse_lookup(SITE_CLEAN_LABELS, upload_state.get("site"))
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
                upload_state["sex"] = validate_canonical_meta(
                    SEX_CLEAN_LABELS[sex_lbl],
                    app_inference.SEX_DISPLAY_TO_VALUE,
                )
                upload_state["site"] = validate_canonical_meta(
                    SITE_CLEAN_LABELS[site_lbl],
                    app_inference.SITE_DISPLAY_TO_VALUE,
                )
                upload_state["analyzed"] = True
                st.session_state["upload_state"] = upload_state
                st.rerun()


def handle_case_strip_select() -> None:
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
        switch_to_case(str(sel["case_id"]))
        st.session_state["strip_scroll_nonce"] = int(st.session_state.get("strip_scroll_nonce", 0)) + 1
    elif kind == "ood":
        switch_to_ood()
        st.session_state["strip_scroll_nonce"] = int(st.session_state.get("strip_scroll_nonce", 0)) + 1
    elif kind == "library":
        st.session_state["active_panel"] = "library"


def build_case_strip_payload(
    available_cases: list[dict[str, Any]],
    *,
    active_case_id: str | None,
    is_ood_active: bool,
) -> dict[str, Any]:
    """Assemble thumbnail payload for the bottom CCv2 case strip."""
    import src.app_inference as app_inference

    case_items: list[dict[str, Any]] = []
    for item in available_cases:
        img_path: Path = item["image_path"]
        try:
            mtime_ns = img_path.stat().st_mtime_ns
        except OSError:
            mtime_ns = 0
        thumb_src = get_cached_thumbnail_uri(str(img_path), mtime_ns)
        case_items.append(
            {
                "caseId": str(item["case_id"]),
                "label": str(item["neutral_label"]),
                "shortNum": f"{int(item['slot']):02d}",
                "thumbSrc": thumb_src,
            }
        )

    ood_path = app_inference.DEFAULT_OOD_SAMPLE_IMAGE_PATH
    ood_item: dict[str, Any] | None = None
    if ood_path.is_file():
        try:
            ood_mtime = ood_path.stat().st_mtime_ns
        except OSError:
            ood_mtime = 0
        ood_item = {
            "thumbSrc": get_cached_thumbnail_uri(str(ood_path), ood_mtime),
        }

    return {
        "cases": case_items,
        "ood": ood_item,
        "activeCaseId": active_case_id,
        "isOodActive": is_ood_active,
        "scrollNonce": int(st.session_state.get("strip_scroll_nonce", 0)),
    }


def render_native_thumbnail_strip(
    available_cases: list[dict[str, Any]],
    *,
    active_case_id: str | None,
    is_ood_active: bool,
) -> None:
    """Compact native strip fallback when CCv2 is unavailable."""
    import src.app_inference as app_inference

    st.html(f'<hr style="border: none; border-top: 1px solid {BORDER}; margin: 18px 0 10px 0;" />')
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
                    switch_to_case(str(item["case_id"]))
                    st.rerun()
            if app_inference.DEFAULT_OOD_SAMPLE_IMAGE_PATH.is_file() and st.button(
                "Mẫu OOD",
                key="rail_open_ood",
                type="primary" if is_ood_active else "secondary",
            ):
                switch_to_ood()
                st.rerun()


def render_thumbnail_rail(available_cases: list[dict[str, Any]]) -> None:
    """Render the bottom quick-switch strip via CCv2 or native buttons."""
    import src.app_inference as app_inference

    if not available_cases and not app_inference.DEFAULT_OOD_SAMPLE_IMAGE_PATH.is_file():
        return

    active_case_id = (
        str(st.session_state["selected_case_id"])
        if st.session_state.get("input_mode") == "case" and st.session_state.get("selected_case_id")
        else None
    )
    is_ood_active = st.session_state.get("input_mode") == "ood"

    if dermoscopy_viewer.is_ccv2_available():
        payload = build_case_strip_payload(
            available_cases,
            active_case_id=active_case_id,
            is_ood_active=is_ood_active,
        )
        mounted = case_strip.mount_case_strip(
            payload,
            key="case_thumbnail_strip",
            on_select_change=handle_case_strip_select,
        )
        if mounted is not None:
            return

    render_native_thumbnail_strip(
        available_cases,
        active_case_id=active_case_id,
        is_ood_active=is_ood_active,
    )

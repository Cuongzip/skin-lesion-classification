"""Clinical metadata editor and analysis settings dialogs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

import streamlit as st

from app.state import invoke_in_dialog, resolve_case_metadata, reverse_lookup, validate_canonical_meta
from app.ui.styles import SEX_CLEAN_LABELS, SHORT_CLASS_NAMES_VI, SITE_CLEAN_LABELS
from src.config import CLASS_NAMES, CLASS_TO_IDX

if TYPE_CHECKING:
    from src.app_inference import LoadedScreeningBundle

META_MODE_USE: Final[str] = "Dùng thông tin đi kèm (nếu có)"
META_MODE_OMIT: Final[str] = "Bỏ trống (dùng trung vị tuổi và không rõ)"


def render_case_meta_editor_body(
    bundle: LoadedScreeningBundle,
    current_case_item: dict[str, Any],
    *,
    omit_all_meta: bool,
    in_dialog: bool,
) -> None:
    """Render the per-case clinical metadata editor form and reset control."""
    import src.app_inference as app_inference

    case_id = str(current_case_item["case_id"])
    slot = int(current_case_item["slot"])
    neutral_label = str(current_case_item["neutral_label"])
    eff_meta, ref_meta, is_overridden = resolve_case_metadata(case_id, current_case_item["entry"])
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
            sex_options = list(SEX_CLEAN_LABELS.keys())
            sex_default = reverse_lookup(SEX_CLEAN_LABELS, eff_meta.get("sex"))
            sex_lbl = str(
                st.selectbox(
                    "Giới tính",
                    options=sex_options,
                    index=sex_options.index(sex_default),
                    key=f"case_meta_sex_{field_suffix}",
                )
                or sex_default
            )
            site_options = list(SITE_CLEAN_LABELS.keys())
            site_default = reverse_lookup(SITE_CLEAN_LABELS, eff_meta.get("anatom_site_general"))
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
                    "sex": validate_canonical_meta(SEX_CLEAN_LABELS[sex_lbl], app_inference.SEX_DISPLAY_TO_VALUE),
                    "anatom_site_general": validate_canonical_meta(
                        SITE_CLEAN_LABELS[site_lbl],
                        app_inference.SITE_DISPLAY_TO_VALUE,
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


def open_case_meta_editor(
    bundle: LoadedScreeningBundle,
    current_case_item: dict[str, Any],
    *,
    omit_all_meta: bool,
) -> None:
    """Open the case metadata editor in a native side drawer or inline fallback."""
    neutral_label = str(current_case_item["neutral_label"])
    opened = invoke_in_dialog(
        f"Thông tin lâm sàng ({neutral_label})",
        lambda: render_case_meta_editor_body(
            bundle,
            current_case_item,
            omit_all_meta=omit_all_meta,
            in_dialog=True,
        ),
        width="small",
        side_drawer=True,
    )
    if not opened:
        render_case_meta_editor_body(bundle, current_case_item, omit_all_meta=omit_all_meta, in_dialog=False)


def render_settings_body(bundle: LoadedScreeningBundle, *, in_dialog: bool) -> None:
    """Render the inference settings form (TTA, Mini U-Net ROI, Grad-CAM target, metadata mode)."""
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

            gradcam_options = ["Lớp dự đoán Top-1"] + [f"{c} ({SHORT_CLASS_NAMES_VI[c]})" for c in CLASS_NAMES]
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

            meta_options = [META_MODE_USE, META_MODE_OMIT]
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
                    "omit_all_meta": meta_choice == META_MODE_OMIT,
                }
                st.session_state["active_panel"] = None
                st.rerun()


def open_settings_panel(bundle: LoadedScreeningBundle) -> None:
    """Open the analysis settings form in a native side drawer or inline fallback."""
    opened = invoke_in_dialog(
        "Cài đặt phân tích",
        lambda: render_settings_body(bundle, in_dialog=True),
        width="small",
        side_drawer=True,
    )
    if not opened:
        render_settings_body(bundle, in_dialog=False)

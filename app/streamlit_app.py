"""Streamlit dermoscopy screening workstation for ISIC 2019."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from numpy.typing import NDArray

# Anchor imports to repository root using relative path resolution only.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.app_inference as app_inference  # noqa: E402
from app.state import (  # noqa: E402
    _clear_active_panel,
    build_available_curated_cases,
    compute_and_cache_prediction,
    ensure_session_defaults,
    format_inline_metadata,
    get_cached_bundle,
    load_sample_cases_safe,
    lookup_cached_prediction,
    resolve_case_metadata,
)
from app.ui.inputs import (  # noqa: E402
    handle_case_library_select as _handle_case_library_select,
)
from app.ui.inputs import (  # noqa: E402
    handle_case_strip_select as _handle_case_strip_select,
)
from app.ui.inputs import (  # noqa: E402
    open_library_panel,
    render_context_row,
    render_thumbnail_rail,
    render_top_bar,
    render_upload_workspace,
)
from app.ui.results import (  # noqa: E402
    render_ood_hold_outcome,
    render_ood_mode_exit_buttons,
    render_outcome_fragment,
)
from app.ui.settings import (  # noqa: E402
    open_case_meta_editor,
    open_settings_panel,
)
from app.ui.styles import (  # noqa: E402
    build_pending_context_html,
    build_pending_workspace_html,
    inject_scoped_styles,
    render_clinical_disclaimer,
    render_workspace_footer,
)
from app.ui.styles import (  # noqa: E402
    format_short_filename as _format_short_filename,
)
from app.ui.viewer import render_viewer_column  # noqa: E402
from src.app_inference import CLINICAL_DISCLAIMER_VI  # noqa: E402
from src.evaluation.ood import OOD_WARNING_MESSAGE  # noqa: E402

__all__ = [
    "CLINICAL_DISCLAIMER_VI",
    "OOD_WARNING_MESSAGE",
    "_clear_active_panel",
    "_format_short_filename",
    "_handle_case_library_select",
    "_handle_case_strip_select",
    "main",
]


def main() -> None:
    """Render the single-workspace dermoscopy screening application."""
    st.set_page_config(
        page_title="Sàng lọc tổn thương da từ ảnh soi da (ML13)",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_scoped_styles()

    sample_cases_payload = load_sample_cases_safe()
    available_cases = build_available_curated_cases(sample_cases_payload)
    ensure_session_defaults(None, available_cases)

    with st.container(key="workstation_shell", border=False):
        # Render top bar and mandatory disclaimer first so they appear immediately in every state.
        render_top_bar(
            has_curated_cases=bool(available_cases),
            bundle_ready=True,
            input_mode=str(st.session_state["input_mode"]),
        )
        render_clinical_disclaimer()

        try:
            bundle = get_cached_bundle()
        except Exception as exc:
            st.error(
                f"Chưa nạp được bộ mô hình và cấu hình khóa trong thư mục `models/`: {exc}\n\n"
                "Kiểm tra các tệp `calibration_temp.json`, `referral_config.json`, `metadata_preprocessor.joblib`, "
                "`convnext_multimodal_best.pt`, `effb0_multimodal_best.pt`, `w3_3_effb0_weighted_sampler.pt`, "
                "`resnet50_multimodal_best.pt`, `ood_detector.npz` và `mini_unet.pt` theo hướng dẫn trong `README.md`."
            )
            if st.button("Thử nạp lại mô hình", key="retry_bundle_load_btn", type="primary"):
                get_cached_bundle.clear()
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
            open_settings_panel(bundle)
        elif active_panel == "library":
            open_library_panel(available_cases)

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
                    selected_rgb = app_inference.load_rgb_image(current_case_item["image_path"])
                except Exception:
                    # Never expose underlying sample paths or exception details that can leak the reference label.
                    st.error(
                        f"Không thể đọc tệp ảnh của {neutral_subject}. "
                        "Vui lòng kiểm tra dữ liệu ca mẫu cục bộ hoặc chuyển sang mục Tải ảnh."
                    )
                    selected_rgb = None
                effective_case_meta, reference_case_meta, has_case_meta_override = resolve_case_metadata(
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
            ood_path = app_inference.DEFAULT_OOD_SAMPLE_IMAGE_PATH
            if ood_path.is_file():
                neutral_subject = "mẫu kiểm tra OOD"
                source_fingerprint = "ood:bundled"
                try:
                    selected_rgb = app_inference.load_rgb_image(ood_path)
                except Exception:
                    st.error("Không thể đọc tệp ảnh mẫu ngoài phân phối (OOD).")
                    selected_rgb = None
            else:
                st.error("Không tìm thấy tệp ảnh mẫu ngoài phân phối (OOD).")
                selected_rgb = None

        if input_mode == "upload":
            if upload_state is None or not bool(upload_state.get("analyzed")):
                render_upload_workspace(bundle, available_cases=available_cases)
                render_thumbnail_rail(available_cases)
                render_workspace_footer(bundle)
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

        meta_summary = format_inline_metadata(
            age=age_input,
            sex=sex_input,
            site=site_input,
            omitted=omit_all_meta,
            include_empty_placeholder=False,
        )

        if selected_rgb is None:
            render_context_row(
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
                    render_ood_mode_exit_buttons(available_cases, prefer_primary_exit=True)
            if input_mode == "case" and current_case_item is not None and active_panel == "edit_meta":
                open_case_meta_editor(bundle, current_case_item, omit_all_meta=omit_all_meta)
            render_thumbnail_rail(available_cases)
            render_workspace_footer(bundle)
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
        is_cached, prediction, infer_error = lookup_cached_prediction(cache_key)

        context_slot = st.empty()
        if not is_cached:
            context_slot.html(
                build_pending_context_html(
                    available_cases=available_cases,
                    current_case_item=current_case_item,
                    input_mode=input_mode,
                    upload_state=upload_state,
                    meta_summary=meta_summary,
                )
            )

        if input_mode == "case" and current_case_item is not None and active_panel == "edit_meta":
            open_case_meta_editor(bundle, current_case_item, omit_all_meta=omit_all_meta)

        # Single replaceable placeholder so uncached transitions unmount prior viewer/verdict/reference immediately.
        workspace_slot = st.empty()
        if not is_cached:
            workspace_slot.html(
                build_pending_workspace_html(
                    selected_rgb=selected_rgb,
                    neutral_subject=neutral_subject,
                    is_ood_input=(input_mode == "ood"),
                )
            )

        render_thumbnail_rail(available_cases)
        render_workspace_footer(bundle)

        if not is_cached:
            prediction, infer_error = compute_and_cache_prediction(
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
            render_context_row(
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
                        render_ood_mode_exit_buttons(available_cases, prefer_primary_exit=False)
            return

        with workspace_slot.container(key="workspace_result", border=False):
            col_viewer, col_outcome = st.columns([568, 572], gap="large")
            with col_viewer:
                render_viewer_column(
                    prediction,
                    instance_id=instance_id,
                    source_fingerprint=source_fingerprint,
                    neutral_subject=neutral_subject,
                    key_suffix=f"main_{active_input_key}",
                    ood_hold=should_hold_ood,
                )

            with col_outcome:
                if should_hold_ood:
                    render_ood_hold_outcome(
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
                    render_outcome_fragment(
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

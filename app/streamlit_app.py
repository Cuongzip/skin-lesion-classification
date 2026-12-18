"""Streamlit dermoscopy screening demo application (ML13 - W6.1).

Run from the repository root:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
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


@st.cache_resource(show_spinner="Đang nạp mô hình ensemble, bộ hiệu chỉnh T*, OOD và Mini U-Net...")
def _get_cached_bundle() -> LoadedScreeningBundle:
    return load_screening_bundle()


@st.cache_data(show_spinner=False)
def _get_cached_sample_cases() -> dict[str, Any] | None:
    try:
        return load_sample_cases()
    except FileNotFoundError:
        return None


def _reverse_lookup(mapping: dict[str, str | None], raw_value: str | None) -> str:
    for display_label, canonical in mapping.items():
        if canonical == raw_value:
            return display_label
    return next(iter(mapping.keys()))


def _render_clinical_disclaimer() -> None:
    st.markdown(
        f"""
        <div style="
            background-color: #FEF2F2;
            border-left: 6px solid #B91C1C;
            border-radius: 6px;
            padding: 12px 16px;
            margin: 8px 0 14px 0;
            color: #7F1D1D;
            font-weight: 600;
            font-size: 0.96rem;
        ">
            Cảnh báo y tế bắt buộc: {CLINICAL_DISCLAIMER_VI}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_ood_section(prediction: ScreeningPrediction) -> None:
    ood = prediction.ood
    if ood is None:
        st.info("Bộ phát hiện ảnh ngoài phân phối (OOD) chưa được nạp trên máy này.")
        return

    ent_txt = f"{ood.normalized_entropy:.3f}" if ood.normalized_entropy is not None else "N/A"
    if ood.is_ood:
        st.warning(
            f"**{OOD_WARNING_MESSAGE}**\n\n"
            f"- Khoảng cách Cosine: `{ood.cosine_distance:.4f}` (ngưỡng train 99%: `{ood.cosine_threshold:.4f}`)\n"
            f"- Khoảng cách Mahalanobis tới tâm lớp gần nhất (`{ood.nearest_class_name}`): "
            f"`{ood.maha_distance:.2f}` (ngưỡng train 99%: `{ood.maha_threshold:.2f}`)\n"
            f"- Entropy chuẩn hóa H(p)/log(8): `{ent_txt}` "
            f"(ngưỡng cảnh báo: `{ood.entropy_threshold:.2f}`)\n\n"
            "Vui lòng không sử dụng kết quả xác suất bên dưới cho ảnh không phải ảnh soi da chuẩn."
        )
    elif ood.is_high_uncertainty:
        st.warning(
            f"**{UNCERTAINTY_WARNING_MESSAGE}**\n\n"
            f"- Entropy chuẩn hóa H(p)/log(8) = `{ent_txt}` vượt ngưỡng `{ood.entropy_threshold:.2f}`.\n"
            f"- Khoảng cách Cosine: `{ood.cosine_distance:.4f}` <= `{ood.cosine_threshold:.4f}`; "
            f"Mahalanobis (`{ood.nearest_class_name}`): `{ood.maha_distance:.2f}` <= `{ood.maha_threshold:.2f}`."
        )
    else:
        st.success(
            f"Kiểm định OOD & độ bất định: **Hợp lệ trong phân phối soi da** "
            f"(Cosine `{ood.cosine_distance:.4f}` <= `{ood.cosine_threshold:.4f}`, "
            f"Mahalanobis `{ood.maha_distance:.2f}` <= `{ood.maha_threshold:.2f}`, "
            f"Entropy `{ent_txt}` <= `{ood.entropy_threshold:.2f}`)."
        )


def _render_referral_flag(prediction: ScreeningPrediction) -> None:
    p_ref_pct = prediction.p_refer * 100.0
    tau_pct = prediction.tau_star * 100.0
    if prediction.refer_recommended:
        st.markdown(
            f"""
            <div style="
                background-color: #FFF7ED;
                border: 2px solid #D55E00;
                border-radius: 8px;
                padding: 14px 18px;
                margin-bottom: 14px;
            ">
                <div style="color: #9A3412; font-size: 1.12rem; font-weight: 700;">
                    Khuyến nghị chuyển khám chuyên khoa da liễu
                </div>
                <div style="color: #7C2D12; margin-top: 4px; font-size: 0.95rem;">
                    Tổng xác suất nhóm ác tính / tiền ung thư
                    <b>s_refer = P(MEL) + P(BCC) + P(SCC) + P(AK) = {p_ref_pct:.2f}%</b>
                    đạt hoặc vượt ngưỡng đã khóa trên tập validation <b>tau* = {tau_pct:.2f}%</b>
                    (mục tiêu độ nhạy >= 90%).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div style="
                background-color: #ECFDF5;
                border: 2px solid #009E73;
                border-radius: 8px;
                padding: 14px 18px;
                margin-bottom: 14px;
            ">
                <div style="color: #065F46; font-size: 1.12rem; font-weight: 700;">
                    Xác suất nhóm chuyển khám dưới ngưỡng sàng lọc
                </div>
                <div style="color: #064E3B; margin-top: 4px; font-size: 0.95rem;">
                    Tổng xác suất nhóm chuyển khám <b>s_refer = {p_ref_pct:.2f}%</b>
                    thấp hơn ngưỡng khóa <b>tau* = {tau_pct:.2f}%</b>.
                    Lưu ý: ngưỡng sàng lọc vẫn có thể bỏ sót tổn thương ác tính giai đoạn sớm;
                    nếu tổn thương thay đổi kích thước/màu sắc, cần khám bác sĩ chuyên khoa.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_results(
    bundle: LoadedScreeningBundle,
    prediction: ScreeningPrediction,
    *,
    selected_case: dict[str, Any] | None = None,
    is_ood_demo_sample: bool = False,
) -> None:
    # Component 4: OOD and high-uncertainty warning banner.
    _render_ood_section(prediction)

    # Component 3: Referral threshold recommendation flag vs locked tau*.
    _render_referral_flag(prediction)

    # Component 1: Top-3 probable diagnoses + calibrated 8-class probability chart.
    st.subheader("1. Top-3 chẩn đoán khả dĩ và phân bố xác suất 8 lớp đã hiệu chỉnh")
    top_cols = st.columns(3)
    referral_set = set(REFERRAL_CLASSES)
    for rank, ((cls_name, prob), col) in enumerate(zip(prediction.top3, top_cols, strict=True), start=1):
        group_tag = "Nhóm chuyển khám" if cls_name in referral_set else "Nhóm lành tính"
        with col:
            st.metric(
                label=f"Top {rank}: {cls_name} ({group_tag})",
                value=f"{prob * 100.0:.2f}%",
            )
            st.caption(CLASS_LABELS_VI[cls_name])

    fig = build_probability_bar_figure(
        prediction.calibrated_probs,
        temperature=prediction.temperature,
        tau_star=prediction.tau_star,
        p_refer=prediction.p_refer,
    )
    try:
        st.pyplot(fig, width="stretch")
    finally:
        plt.close(fig)

    # Component 2: Grad-CAM visual attention overlay (+ optional Mini U-Net ROI view).
    st.subheader("2. Bản đồ vùng chú ý Grad-CAM và cắt ROI tùy chọn (Mini U-Net)")
    if prediction.used_mini_unet and prediction.roi_result is not None and prediction.roi_mask is not None:
        c1, c2, c3 = st.columns(3)
        contour_img = draw_mask_contour_overlay(prediction.input_rgb, prediction.roi_mask)
        with c1:
            st.image(contour_img, caption="Ảnh gốc + đường viền mặt nạ Mini U-Net", width="stretch")
        with c2:
            fb_label = "Có (quay về ảnh đầy đủ)" if prediction.roi_result.used_fallback else "Không (cắt ROI +15% biên)"
            st.image(
                prediction.effective_rgb,
                caption=(
                    f"Đầu vào sau Mini U-Net (diện tích mặt nạ: {prediction.roi_result.raw_area_ratio * 100.0:.1f}%, "
                    f"fallback: {fb_label})"
                ),
                width="stretch",
            )
        with c3:
            st.image(
                prediction.gradcam.overlay_rgb,
                caption=(
                    f"Grad-CAM lớp {prediction.gradcam.target_class_name} "
                    f"(tỷ lệ chú ý vùng viền: {prediction.gradcam.border_focus_ratio * 100.0:.1f}%)"
                ),
                width="stretch",
            )
        st.caption(
            "Lưu ý kỹ thuật (W5.1): Mô hình phân loại được huấn luyện trên ảnh đầy đủ 224x224; "
            "chế độ cắt ROI Mini U-Net hỗ trợ phóng đại tổn thương trực quan và đối chứng độ nhạy vùng nền."
        )
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.image(prediction.input_rgb, caption="Ảnh soi da đầu vào", width="stretch")
        with c2:
            st.image(
                prediction.gradcam.overlay_rgb,
                caption=(
                    f"Grad-CAM lớp {prediction.gradcam.target_class_name} "
                    f"(tầng {prediction.gradcam.target_layer_name}, "
                    f"tỷ lệ chú ý vùng viền: {prediction.gradcam.border_focus_ratio * 100.0:.1f}%)"
                ),
                width="stretch",
            )

    # Transparent audit details: 8-class table, metadata imputation, and H5 ground-truth reference if sample case.
    with st.expander("Chi tiết bảng xác suất 8 lớp, siêu dữ liệu sử dụng và thông số suy luận", expanded=False):
        prob_df = pd.DataFrame(
            [
                {
                    "Lớp": cls_name,
                    "Tên lâm sàng": CLASS_LABELS_VI[cls_name],
                    "Nhóm": "Chuyển khám" if cls_name in referral_set else "Lành tính",
                    "Xác suất hiệu chỉnh (%)": round(float(prediction.calibrated_probs[idx]) * 100.0, 2),
                }
                for idx, cls_name in enumerate(CLASS_NAMES)
            ]
        ).sort_values("Xác suất hiệu chỉnh (%)", ascending=False)
        st.dataframe(prob_df, hide_index=True, width="stretch")

        st.markdown(
            f"- **Mô hình đang chạy:** `{bundle.model_id}` (`{len(bundle.classifiers)}` checkpoint, "
            f"`TTA 4x = {prediction.use_tta}`, thiết bị `{bundle.device}`, độ trễ `{prediction.infer_time_ms:.0f} ms`)\n"
            f"- **Hiệu chỉnh & ngưỡng:** `T* = {prediction.temperature:.6f}`, `tau* = {prediction.tau_star:.6f}`\n"
            f"- **Siêu dữ liệu đưa vào mô hình:** Tuổi = `{prediction.metadata_used['age_approx']}`, "
            f"Giới tính = `{prediction.metadata_used['sex']}`, "
            f"Vị trí = `{prediction.metadata_used['anatom_site_general']}`"
        )

    if selected_case is not None:
        exp = selected_case["expected_prediction"]
        with st.expander("Thông tin tham chiếu ca mẫu tập test (H5 - chỉ phục vụ minh họa/kiểm chứng)", expanded=True):
            st.markdown(
                f"- **Mã ảnh / cụm tổn thương:** `{selected_case['image']}` (cụm `{selected_case['cluster_id']}`)\n"
                f"- **Chẩn đoán thật (Ground Truth):** `{selected_case['true_label']}` - {CLASS_LABELS_VI[selected_case['true_label']]}\n"
                f"- **Tình huống minh họa:** {selected_case['title_vi']}\n"
                f"- **Ghi chú lâm sàng:** {selected_case['clinical_note_vi']}\n"
                f"- **Tham chiếu H5 (`ensemble_4models_tta4x`, ảnh đầy đủ + metadata gốc):** "
                f"Dự đoán `{exp['pred_label']}`, `s_refer = {float(exp['s_refer']) * 100.0:.2f}%`, "
                f"khuyến nghị chuyển khám = `{'Có' if exp['refer_recommended'] else 'Không'}`."
            )
    elif is_ood_demo_sample:
        st.info(
            "Đây là ảnh mẫu ngoài phân phối (không phải ảnh soi da chuẩn) đi kèm ứng dụng để kiểm chứng "
            "bộ phát hiện OOD trên đặc trưng tập train."
        )


def main() -> None:
    """Render the ML13 Dermoscopy Screening & Referral Decision Support Streamlit application."""
    st.set_page_config(
        page_title="ML13 - Sàng lọc tổn thương da từ ảnh soi da",
        layout="wide",
    )

    st.title("Hệ thống hỗ trợ sàng lọc tổn thương da từ ảnh soi da (ML13)")
    st.caption(
        "Phân loại 8 lớp tổn thương da (ISIC 2019) và hỗ trợ quyết định chuyển khám chuyên khoa "
        "với hiệu chỉnh xác suất Temperature Scaling (T*), Grad-CAM, OOD và Mini U-Net ROI."
    )

    # Component 5 (Top): Always visible fixed medical safety disclaimer.
    _render_clinical_disclaimer()

    try:
        bundle = _get_cached_bundle()
    except Exception as exc:
        st.error(
            f"Chưa nạp được bộ mô hình/cấu hình khóa trong thư mục `models/`: {exc}\n\n"
            "Vui lòng kiểm tra đã đặt đủ các tệp từ Google Drive nhóm vào `models/` "
            "(`calibration_temp.json`, `referral_config.json`, `metadata_preprocessor.joblib`, "
            "`convnext_multimodal_best.pt`, `effb0_multimodal_best.pt`, `w3_3_effb0_weighted_sampler.pt`, "
            "`resnet50_multimodal_best.pt`, `ood_detector.npz`, `mini_unet.pt`) theo hướng dẫn trong `README.md`."
        )
        return

    for warn_msg in bundle.warnings:
        st.warning(warn_msg)

    sample_cases_payload = _get_cached_sample_cases()

    with st.sidebar:
        st.header("Cấu hình đầu vào")
        source_options = ["Tải ảnh từ máy (JPG/PNG)"]
        if sample_cases_payload is not None:
            source_options.insert(0, "10 ca mẫu tập test (H5)")
        if DEFAULT_OOD_SAMPLE_IMAGE_PATH.is_file():
            source_options.append("1 ca mẫu ngoài phân phối (OOD)")

        input_mode = st.radio("Nguồn ảnh đầu vào", options=source_options, index=0)

        selected_case: dict[str, Any] | None = None
        selected_rgb = None
        is_ood_demo_sample = False

        default_age: float | None = None
        default_sex: str | None = None
        default_site: str | None = None

        if input_mode == "10 ca mẫu tập test (H5)" and sample_cases_payload is not None:
            cases: list[dict[str, Any]] = list(sample_cases_payload["cases"])
            display_names = [str(c["display_name"]) for c in cases]
            chosen_name = str(
                st.selectbox("Chọn ca mẫu kiểm chứng", options=display_names, index=0) or display_names[0]
            )
            selected_case = cases[display_names.index(chosen_name)]
            case_img_path = resolve_sample_case_image_path(selected_case)
            if case_img_path.is_file():
                selected_rgb = load_rgb_image(case_img_path)
            else:
                st.error(
                    f"Không tìm thấy tệp ảnh ca mẫu `{selected_case['image_path']}`. "
                    "Hãy chạy script tải dữ liệu trong `README.md`."
                )
            meta = selected_case.get("metadata", {})
            default_age = meta.get("age_approx")
            default_sex = meta.get("sex")
            default_site = meta.get("anatom_site_general")
        elif input_mode == "1 ca mẫu ngoài phân phối (OOD)":
            is_ood_demo_sample = True
            selected_rgb = load_rgb_image(DEFAULT_OOD_SAMPLE_IMAGE_PATH)
        else:
            uploaded = st.file_uploader("Chọn ảnh soi da (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])
            if uploaded is not None:
                try:
                    with Image.open(uploaded) as handle:
                        selected_rgb = load_rgb_image(handle)
                except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
                    st.error(f"Không thể đọc tệp ảnh đã tải lên (tệp hỏng, cắt cụt hoặc sai định dạng ảnh): {exc}")
                    selected_rgb = None

        st.divider()
        st.subheader("Siêu dữ liệu lâm sàng (tùy chọn)")
        st.caption(
            f"Có thể bỏ trống hoàn toàn; mô hình tự chuyển về `unknown` và trung vị tuổi tập train "
            f"({bundle.metadata_preprocessor.age_median_:.0f} tuổi) mà không gây lỗi."
        )

        case_key_suffix = selected_case["case_id"] if selected_case is not None else input_mode
        omit_all_meta = st.checkbox(
            "Bỏ trống toàn bộ siêu dữ liệu (kiểm thử Modality Dropout)",
            value=False,
            key=f"omit_all_{case_key_suffix}",
        )

        if omit_all_meta:
            age_input: float | None = None
            sex_input: str | None = None
            site_input: str | None = None
        else:
            include_age = st.checkbox(
                "Cung cấp tuổi bệnh nhân",
                value=default_age is not None,
                key=f"inc_age_{case_key_suffix}",
            )
            if include_age:
                init_age = int(round(float(default_age))) if default_age is not None else 55
                age_input = float(
                    st.slider(
                        "Tuổi ước lượng (age_approx)",
                        min_value=0,
                        max_value=95,
                        value=max(0, min(95, init_age)),
                        step=5,
                        key=f"age_{case_key_suffix}",
                    )
                )
            else:
                age_input = None

            sex_options = list(SEX_DISPLAY_TO_VALUE.keys())
            sex_default_lbl = _reverse_lookup(SEX_DISPLAY_TO_VALUE, default_sex)
            chosen_sex_lbl = str(
                st.selectbox(
                    "Giới tính (sex)",
                    options=sex_options,
                    index=sex_options.index(sex_default_lbl),
                    key=f"sex_{case_key_suffix}",
                )
                or sex_default_lbl
            )
            sex_input = SEX_DISPLAY_TO_VALUE[chosen_sex_lbl]

            site_options = list(SITE_DISPLAY_TO_VALUE.keys())
            site_default_lbl = _reverse_lookup(SITE_DISPLAY_TO_VALUE, default_site)
            chosen_site_lbl = str(
                st.selectbox(
                    "Vị trí giải phẫu (anatom_site_general)",
                    options=site_options,
                    index=site_options.index(site_default_lbl),
                    key=f"site_{case_key_suffix}",
                )
                or site_default_lbl
            )
            site_input = SITE_DISPLAY_TO_VALUE[chosen_site_lbl]

        st.divider()
        st.subheader("Tùy chọn suy luận & giải thích")
        use_tta = st.toggle("Bật TTA 4x đối xứng", value=bundle.default_use_tta)
        use_mini_unet_roi = st.toggle(
            "Bật cắt ROI tự động bằng Mini U-Net",
            value=False,
            disabled=bundle.mini_unet is None,
            help="Phân đoạn tổn thương tự động bằng Mini U-Net (MobileNetV2) và cắt vùng biên +15%.",
        )
        gradcam_options = ["Lớp dự đoán Top-1"] + [f"{c} - {CLASS_LABELS_VI[c]}" for c in CLASS_NAMES]
        gradcam_choice = str(
            st.selectbox("Lớp mục tiêu Grad-CAM", options=gradcam_options, index=0) or gradcam_options[0]
        )
        gradcam_target_idx = (
            None if gradcam_choice == "Lớp dự đoán Top-1" else CLASS_TO_IDX[gradcam_choice.split(" - ")[0]]
        )

        st.divider()
        st.caption(
            f"**Thông số đã khóa (tập val):**\n"
            f"- Mô hình: `{bundle.model_id}`\n"
            f"- Nhiệt độ hiệu chỉnh: `T* = {bundle.temperature:.6f}`\n"
            f"- Ngưỡng chuyển khám: `tau* = {bundle.tau_star:.6f}` (Sensitivity >= {bundle.min_sensitivity_target * 100:.0f}%)\n"
            f"- Dữ liệu: ISIC 2019 (HAM10000, BCN20000, MSK) - CC BY-NC 4.0"
        )

    if selected_rgb is None:
        st.info("Hãy chọn một ca mẫu ở thanh bên trái hoặc tải lên ảnh soi da (.jpg/.png) để bắt đầu sàng lọc.")
    else:
        with st.spinner("Đang suy luận xác suất hiệu chỉnh, Grad-CAM và kiểm định OOD..."):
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
            is_ood_demo_sample=is_ood_demo_sample,
        )

    st.divider()
    # Component 5 (Footer): Persistent clinical reminder at bottom of page.
    st.caption(f"Lưu ý y tế: {CLINICAL_DISCLAIMER_VI}")


if __name__ == "__main__":
    main()

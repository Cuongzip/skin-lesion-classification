"""Screening outcome panel, 8-class probability chart, reference comparison, and OOD hold."""

from __future__ import annotations

import html
from typing import TYPE_CHECKING, Any

import pandas as pd
import streamlit as st

from app.state import (
    choose_default_case_id,
    format_age_vi,
    format_inline_metadata,
    format_metadata_value_vi,
    switch_to_case,
    switch_to_upload,
)
from app.ui.styles import (
    BG_SUBTLE,
    BG_WHITE,
    BORDER,
    BORDER_SOFT,
    INK,
    MUTED,
    REFERRAL_RED,
    REFERRAL_RED_DARK,
    REFERRAL_SET,
    SANS_FONT,
    SEX_CLEAN_LABELS,
    SHORT_CLASS_NAMES_VI,
    SITE_CLEAN_LABELS,
    SUBTLE_INK,
    TRACK_BG,
    WARN_AMBER,
    WARN_BORDER,
    WARN_TINT,
    fmt_pp_delta,
    fmt_vi_decimal,
    fmt_vi_pct,
    mono_span,
    normalize_tau_text,
    render_kv_rows,
    render_table,
    supports_kwarg,
)
from app.ui.viewer import has_valid_roi, render_gradcam_and_roi_notes, render_viewer_column
from src.config import CLASS_NAMES

if TYPE_CHECKING:
    from src.app_inference import LoadedScreeningBundle, ScreeningPrediction


def render_verdict_and_top3(
    prediction: ScreeningPrediction,
    *,
    min_sensitivity_target: float,
) -> None:
    """Render the locked-threshold referral gauge, uncertainty notice, and Top-3 classes."""
    import src.evaluation.ood as ood_mod

    # Compare raw unrounded floats for decision and equality wording; format with Vietnamese decimal comma.
    raw_p = float(prediction.p_refer)
    raw_tau = float(prediction.tau_star)
    raw_diff_pp = (raw_p - raw_tau) * 100.0
    p_pct = max(0.0, min(100.0, raw_p * 100.0))
    tau_pct = max(0.0, min(100.0, raw_tau * 100.0))
    tau_label_left = max(14.0, min(86.0, tau_pct))
    sens_pct = int(round(min_sensitivity_target * 100.0))

    p_str = fmt_vi_pct(raw_p, 2)
    tau_str = fmt_vi_pct(raw_tau, 2)

    if raw_p >= raw_tau:
        dot_color = REFERRAL_RED
        verdict_color = REFERRAL_RED_DARK
        bar_color = REFERRAL_RED
        verdict_title = "Khuyến nghị chuyển khám chuyên khoa"
        if raw_p == raw_tau:
            explanation = (
                f"Bằng đúng ngưỡng khóa τ* = {tau_str} "
                f"(chênh lệch 0,00 điểm phần trăm, độ nhạy mục tiêu ≥ {sens_pct}%)."
            )
        else:
            explanation = (
                f"Cao hơn ngưỡng khóa {fmt_pp_delta(raw_diff_pp)} (τ* = {tau_str}, độ nhạy mục tiêu ≥ {sens_pct}%)."
            )
    else:
        dot_color = SUBTLE_INK
        verdict_color = INK
        bar_color = SUBTLE_INK
        verdict_title = "Dưới ngưỡng khuyến nghị chuyển khám"
        explanation = (
            f"Thấp hơn ngưỡng khóa {fmt_pp_delta(raw_diff_pp)} "
            f"(τ* = {tau_str}). Vẫn cần khám bác sĩ nếu tổn thương thay đổi."
        )

    ood = prediction.ood
    ood_notice_html = ""
    if ood is None:
        ood_notice_html = (
            f'<div style="font-size: 0.8125rem; color: {MUTED}; margin-top: 8px;">'
            "Chưa nạp bộ kiểm định ảnh ngoài phân phối (OOD)."
            "</div>"
        )
    elif ood.is_high_uncertainty:
        ent_txt = fmt_vi_decimal(ood.normalized_entropy, 3) if ood.normalized_entropy is not None else "N/A"
        thr_txt = fmt_vi_decimal(ood.entropy_threshold, 2)
        ood_notice_html = (
            f'<div role="status" style="'
            f"background-color: {WARN_TINT}; border: 1px solid {WARN_BORDER}; border-left: 3px solid {WARN_AMBER}; "
            f'border-radius: 6px; padding: 8px 10px; margin-top: 10px; font-size: 0.84375rem; color: {INK};">'
            f'<strong style="color: {WARN_AMBER};">{html.escape(ood_mod.UNCERTAINTY_WARNING_MESSAGE)}</strong> '
            f'<span style="font-variant-numeric: tabular-nums; color: {MUTED};">'
            f"(Entropy chuẩn hóa {ent_txt} vượt ngưỡng {thr_txt})."
            "</span></div>"
        )

    top3_rows: list[str] = []
    for rank, (cls_name, prob) in enumerate(prediction.top3, start=1):
        in_referral = cls_name in REFERRAL_SET
        group_txt = "Chuyển khám" if in_referral else "Lành tính"
        group_color = REFERRAL_RED_DARK if in_referral else SUBTLE_INK
        bar_fill = REFERRAL_RED if in_referral else "#6E7C84"
        pct_val = max(0.0, min(100.0, float(prob) * 100.0))
        pct_str = fmt_vi_pct(float(prob), 2)
        short_vi = html.escape(SHORT_CLASS_NAMES_VI[cls_name])
        border_bottom = f"1px solid {BORDER_SOFT}" if rank < 3 else "none"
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
                        color: {SUBTLE_INK};
                        font-variant-numeric: tabular-nums;
                    ">{rank}.</span>
                    <div style="min-width: 0; line-height: 1.35;">
                        <span style="font-size: 0.9375rem; font-weight: 600; color: {INK};">
                            {html.escape(cls_name)}
                        </span>
                        <span style="font-size: 0.875rem; color: {MUTED}; margin-left: 4px;">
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
                        color: {group_color if in_referral else INK};
                        font-variant-numeric: tabular-nums;
                        white-space: nowrap;
                        text-align: right;
                    ">{pct_str}</span>
                </div>
                <div style="
                    margin: 6px 0 0 28px;
                    height: 4px;
                    background: {TRACK_BG};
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
            background-color: {BG_WHITE};
            font-family: {SANS_FONT};
            max-width: 620px;
        ">
            <div role="status" style="padding: 2px 0 14px 0; border-bottom: 1px solid {BORDER};">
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
                        <span style="font-size: 0.84375rem; color: {MUTED};">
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
                            background: {TRACK_BG};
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
                                background: {INK};
                            "
                        >
                            <span style="
                                position: absolute;
                                top: -2px;
                                left: 50%;
                                width: 6px;
                                height: 6px;
                                background: {INK};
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
                                border: 2px solid {BG_WHITE};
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
                        color: {SUBTLE_INK};
                        font-variant-numeric: tabular-nums;
                    ">
                        <span style="position: absolute; left: 0;">0%</span>
                        <span style="
                            position: absolute;
                            left: {tau_label_left:.2f}%;
                            transform: translateX(-50%);
                            color: {INK};
                            font-weight: 600;
                            white-space: nowrap;
                        ">τ* = {tau_str}</span>
                        <span style="position: absolute; right: 0;">100%</span>
                    </div>
                </div>

                <div style="
                    font-size: 0.875rem;
                    color: {MUTED};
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
                    color: {INK};
                    margin-bottom: 2px;
                ">Top 3 chẩn đoán khả dĩ</div>
                <div>{"".join(top3_rows)}</div>
            </div>
        </section>
        """
    )


def render_eight_class_section(prediction: ScreeningPrediction, *, key_suffix: str) -> None:
    """Render the calibrated 8-class horizontal bar chart and breakdown table."""
    import src.app_inference as app_inference

    echarts_fn = getattr(st, "echarts_chart", None)
    top1_cls, top1_prob = prediction.top3[0]
    chart_alt = (
        f"Phân bố xác suất đã hiệu chỉnh 8 lớp tổn thương da, cao nhất là {top1_cls} ({fmt_vi_pct(float(top1_prob), 2)}), "
        f"tổng xác suất chuyển khám {fmt_vi_pct(prediction.p_refer, 2)} so với ngưỡng khóa {fmt_vi_pct(prediction.tau_star, 2)}"
    )

    if callable(echarts_fn):
        order = sorted(range(len(CLASS_NAMES)), key=lambda i: float(prediction.calibrated_probs[i]))
        y_labels = [f"{CLASS_NAMES[i]} ({SHORT_CLASS_NAMES_VI[CLASS_NAMES[i]]})" for i in order]
        bar_items: list[dict[str, Any]] = []
        for idx in order:
            cls_name = CLASS_NAMES[idx]
            prob_val = float(prediction.calibrated_probs[idx])
            pct = round(prob_val * 100.0, 2)
            in_referral = cls_name in REFERRAL_SET
            bar_items.append(
                {
                    "value": pct,
                    "name": f"{cls_name} ({'Chuyển khám' if in_referral else 'Lành tính'})",
                    "itemStyle": {
                        "color": REFERRAL_RED if in_referral else "#6E7C84",
                        "borderRadius": [0, 3, 3, 0],
                    },
                    "label": {
                        "show": True,
                        "position": "right",
                        "formatter": fmt_vi_pct(prob_val, 2),
                        "color": INK,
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
                "axisLabel": {"formatter": "{value}%", "color": SUBTLE_INK, "fontSize": 12},
                "splitLine": {"lineStyle": {"color": BORDER_SOFT}},
            },
            "yAxis": {
                "type": "category",
                "data": y_labels,
                "axisLine": {"lineStyle": {"color": BORDER}},
                "axisTick": {"show": False},
                "axisLabel": {"color": INK, "fontWeight": 500, "fontSize": 12},
            },
            "series": [
                {
                    "name": "Xác suất hiệu chỉnh",
                    "type": "bar",
                    "barWidth": 14,
                    "showBackground": True,
                    "backgroundStyle": {"color": BG_SUBTLE, "borderRadius": 3},
                    "data": bar_items,
                }
            ],
        }
        echarts_kwargs: dict[str, Any] = {"height": 260, "key": f"prob_chart_{key_suffix}"}
        if supports_kwarg(echarts_fn, "alt"):
            echarts_kwargs["alt"] = chart_alt
        echarts_fn(option, **echarts_kwargs)
    else:
        fig = app_inference.build_probability_bar_figure(
            prediction.calibrated_probs,
            temperature=prediction.temperature,
            tau_star=prediction.tau_star,
            p_refer=prediction.p_refer,
        )
        pyplot_kwargs: dict[str, Any] = {"width": "stretch"}
        if supports_kwarg(st.pyplot, "alt"):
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
                "Tên lâm sàng": app_inference.CLASS_LABELS_VI[CLASS_NAMES[idx]],
                "Nhóm": "Chuyển khám" if CLASS_NAMES[idx] in REFERRAL_SET else "Lành tính",
                "Xác suất hiệu chỉnh": fmt_vi_pct(float(prediction.calibrated_probs[idx]), 2),
            }
            for idx in order_desc
        ]
    )
    render_table(prob_df, alt="Bảng xác suất hiệu chỉnh 8 lớp tổn thương da")


def render_technical_details(bundle: LoadedScreeningBundle, prediction: ScreeningPrediction) -> None:
    """Render ensemble, calibration, Grad-CAM, OOD, metadata, and ROI technical parameters."""
    ood_html = "Chưa nạp bộ kiểm định OOD"
    if prediction.ood is not None:
        ent_txt = (
            fmt_vi_decimal(prediction.ood.normalized_entropy, 3)
            if prediction.ood.normalized_entropy is not None
            else "N/A"
        )
        ood_html = mono_span(
            f"Cosine {fmt_vi_decimal(prediction.ood.cosine_distance, 4)} / ngưỡng {fmt_vi_decimal(prediction.ood.cosine_threshold, 4)}; "
            f"Mahalanobis ({prediction.ood.nearest_class_name}) {fmt_vi_decimal(prediction.ood.maha_distance, 2)} / ngưỡng {fmt_vi_decimal(prediction.ood.maha_threshold, 2)}; "
            f"Entropy {ent_txt} / ngưỡng {fmt_vi_decimal(prediction.ood.entropy_threshold, 2)}"
        )

    age_vi = format_age_vi(
        prediction.metadata_used.get("age_approx"),
        median_age=bundle.metadata_preprocessor.age_median_,
    )
    sex_vi = format_metadata_value_vi(prediction.metadata_used.get("sex"), SEX_CLEAN_LABELS)
    site_vi = format_metadata_value_vi(prediction.metadata_used.get("anatom_site_general"), SITE_CLEAN_LABELS)

    rows: list[tuple[str, str]] = [
        (
            "Tổ hợp mô hình",
            mono_span(
                f"{bundle.model_id}, {len(bundle.classifiers)} checkpoint, "
                f"TTA 4x: {'bật' if prediction.use_tta else 'tắt'}, {bundle.device}, {prediction.infer_time_ms:.0f} ms"
            ),
        ),
        (
            "Hiệu chỉnh và ngưỡng khóa",
            mono_span(
                f"T* = {fmt_vi_decimal(prediction.temperature, 6)}, "
                f"τ* = {fmt_vi_pct(prediction.tau_star, 2)} ({fmt_vi_decimal(prediction.tau_star, 6)})"
            ),
        ),
        (
            "Grad-CAM",
            mono_span(
                f"Lớp mục tiêu: {prediction.gradcam.target_class_name}, tầng: {prediction.gradcam.target_layer_name}"
            ),
        ),
        ("Chỉ số OOD", ood_html),
        ("Siêu dữ liệu đưa vào", html.escape(f"Tuổi: {age_vi}; giới tính: {sex_vi}; vị trí: {site_vi}")),
    ]
    if has_valid_roi(prediction) and prediction.roi_result is not None:
        roi_status = (
            "Giữ ảnh gốc (ngoài ngưỡng 3%-92%)" if prediction.roi_result.used_fallback else "Đã cắt ROI (+15% biên)"
        )
        rows.append(
            (
                "Mini U-Net ROI",
                html.escape(
                    f"Diện tích mặt nạ {fmt_vi_decimal(prediction.roi_result.raw_area_ratio * 100.0, 1)}%, "
                    f"trạng thái: {roi_status}"
                ),
            )
        )
    render_kv_rows(rows)


def render_reference_comparison(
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
    import src.app_inference as app_inference

    true_label = str(selected_case["true_label"])
    true_is_referral = bool(selected_case.get("true_is_referral", true_label in REFERRAL_SET))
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
    baseline_s_refer = fmt_vi_pct(float(exp["s_refer"]), 2)
    note_vi = normalize_tau_text(str(selected_case["clinical_note_vi"]))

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
                f"{true_label} ({app_inference.CLASS_LABELS_VI[true_label]}), "
                f"nhóm tham chiếu: {'cần chuyển khám' if true_is_referral else 'lành tính'}"
            ),
        ),
        ("Mã ảnh và cụm tổn thương", mono_span(f"{selected_case['image']}, cụm {selected_case['cluster_id']}")),
        ("Tình huống minh họa", html.escape(str(selected_case["title_vi"]))),
        ("Ghi chú lâm sàng", html.escape(note_vi)),
    ]

    if omit_all_meta or has_case_meta_override:
        live_meta_txt = format_inline_metadata(
            age=effective_case_meta.get("age_approx"),
            sex=effective_case_meta.get("sex"),
            site=effective_case_meta.get("anatom_site_general"),
            omitted=omit_all_meta,
        )
        ref_meta_txt = format_inline_metadata(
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
    render_kv_rows(rows)


def render_ood_mode_exit_buttons(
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
        target_id = str(saved_id) if saved_id in valid_ids else choose_default_case_id(available_cases)
        if target_id is not None:
            switch_to_case(target_id)
            st.rerun()
    if st.button(
        "Tải ảnh soi da",
        key="ood_pick_upload_btn",
        type="primary" if (prefer_primary_exit and not available_cases) else "secondary",
    ):
        switch_to_upload(clear_existing=True)
        st.rerun()


def render_ood_hold_outcome(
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
    """Withhold clinical verdict for OOD inputs and expose technical details only behind opt-in."""
    import src.evaluation.ood as ood_mod

    detector_ood_flagged = bool(prediction.ood is not None and prediction.ood.is_ood)
    if detector_ood_flagged:
        alert_title = ood_mod.OOD_WARNING_MESSAGE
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
            background-color: {BG_WHITE};
            padding: 4px 0 12px 0;
            font-family: {SANS_FONT};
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
                        color: {INK};
                        line-height: 1.35;
                    ">
                        {html.escape(alert_title)}
                    </div>
                    <div style="
                        font-size: 0.9375rem;
                        color: {MUTED};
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
                switch_to_upload(clear_existing=True)
                st.rerun()
    elif input_mode == "ood":
        with st.container(key="ood_recovery_actions", horizontal=True, gap="small"):
            render_ood_mode_exit_buttons(available_cases, prefer_primary_exit=True)

    st.html(f'<hr style="border: none; border-top: 1px solid {BORDER}; margin: 14px 0 10px 0; max-width: 620px;" />')
    show_ood_raw = st.toggle(
        "Chi tiết kỹ thuật OOD (chỉ kiểm chứng, không dùng lâm sàng)",
        value=False,
        key=f"ood_optin_tech_{reveal_scope_key}",
    )
    if show_ood_raw:
        with st.container(border=False):
            st.caption(
                f"Chỉ phục vụ kiểm chứng kỹ thuật OOD, không dùng lâm sàng: p_refer thô = {fmt_vi_pct(prediction.p_refer, 2)} "
                f"(ngưỡng khóa τ* = {fmt_vi_pct(prediction.tau_star, 2)})."
            )
            render_technical_details(bundle, prediction)
            st.space("small")
            render_gradcam_and_roi_notes(prediction)
            st.space("small")
            render_eight_class_section(prediction, key_suffix=f"ood_raw_{instance_id}")
            st.space("small")
            render_viewer_column(
                prediction,
                instance_id=f"ood_raw_{instance_id}",
                source_fingerprint=source_fingerprint,
                neutral_subject=neutral_subject,
                key_suffix=f"ood_raw_{reveal_scope_key}",
                ood_hold=False,
            )


@st.fragment
def render_outcome_fragment(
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
        render_verdict_and_top3(prediction, min_sensitivity_target=bundle.min_sensitivity_target)

        if selected_case is not None and sample_cases_payload is not None:
            reveal_ref = st.toggle(
                "Đối chiếu nhãn tham chiếu",
                value=False,
                key=f"reveal_ref_{reveal_scope_key}",
            )
            if reveal_ref:
                with st.container(border=False):
                    render_reference_comparison(
                        prediction,
                        selected_case=selected_case,
                        sample_cases_meta=sample_cases_payload,
                        analysis_config=analysis_config,
                        effective_case_meta=effective_case_meta,
                        reference_case_meta=reference_case_meta,
                        has_case_meta_override=has_case_meta_override,
                    )

        with st.expander("Phân bố 8 lớp đã hiệu chỉnh", expanded=False):
            render_eight_class_section(prediction, key_suffix=f"main_{instance_id}")

        with st.expander("Thông số kỹ thuật", expanded=False):
            render_technical_details(bundle, prediction)

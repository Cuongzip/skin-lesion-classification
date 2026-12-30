"""AppTest regression suite for redesigned W6.1 Streamlit workstation and native fallback."""

from __future__ import annotations

import io
import re
import struct
import sys
import types
import zlib
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import streamlit as st
from PIL import Image
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
APP_PATH = PROJECT_ROOT / "app" / "streamlit_app.py"

EXPECTED_DISCLAIMER_VI = (
    "Công cụ hỗ trợ sàng lọc trên ảnh soi da, chưa kiểm định cho da châu Á, "
    "không thay thế chẩn đoán của bác sĩ chuyên khoa."
)
EXPECTED_OOD_MSG = "Chưa chắc chắn: ảnh không giống ảnh soi da chuẩn"
EXPECTED_UNCERTAINTY_MSG = "Chưa chắc chắn: độ bất định dự đoán cao"
EXPECTED_CLASS_NAMES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
EXPECTED_REFERRAL_CLASSES = ("MEL", "BCC", "SCC", "AK")
EXPECTED_CLASS_LABELS_VI = {c: c for c in EXPECTED_CLASS_NAMES}
EXPECTED_SEX_MAP: dict[str, str | None] = {"Bỏ trống / Không rõ": None, "Nam (male)": "male", "Nữ (female)": "female"}
EXPECTED_SITE_MAP: dict[str, str | None] = {
    "Bỏ trống / Không rõ": None,
    "Thân trước (anterior torso)": "anterior torso",
    "Thân sau (posterior torso)": "posterior torso",
    "Đầu / cổ (head/neck)": "head/neck",
    "Chi trên (upper extremity)": "upper extremity",
}

_OPTIONAL_ML_MODULES = frozenset(
    {
        "torch",
        "torchvision",
        "timm",
        "cv2",
        "albumentations",
        "joblib",
        "sklearn",
        "umap",
        "pytorch_grad_cam",
        "segmentation_models_pytorch",
        "lightgbm",
        "scipy",
    }
)


@dataclass(frozen=True)
class _FakeRoiResult:
    raw_area_ratio: float = 0.25
    used_fallback: bool = False


def _make_png_bytes(color: tuple[int, int, int] = (140, 110, 95), size: tuple[int, int] = (64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def _make_png_header_only_bytes(width: int, height: int) -> bytes:
    """Build a minimal valid PNG header claiming (width, height) without allocating pixel buffers."""

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IEND", b"")


def _stub_probability_bar_figure(
    calibrated_probs: Any,
    *,
    temperature: float,
    tau_star: float,
    p_refer: float,
) -> Any:
    import matplotlib.pyplot as plt

    probs = np.asarray(calibrated_probs, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.barh(EXPECTED_CLASS_NAMES, probs * 100.0)
    ax.set_title(f"T*={temperature:.3f} s_refer={p_refer:.2f} tau*={tau_star:.2f}")
    return fig


def _build_multi_case_payload(paths: dict[str, Path]) -> dict[str, Any]:
    return {
        "n_cases": 3,
        "model_id": "ensemble_4models_tta4x",
        "cases": [
            {
                "case_id": "case_01_mel_typical_tp",
                "image": "ISIC_0057286",
                "cluster_id": "BCN_0005503",
                "image_path": str(paths["case_01"]),
                "true_label": "MEL",
                "true_is_referral": True,
                "title_vi": "SECRET_TITLE_CASE_01_MEL",
                "clinical_note_vi": "SECRET_NOTE_CASE_01 với ngưỡng tau* = 0.323.",
                "metadata": {"age_approx": 55.0, "sex": "male", "anatom_site_general": "upper extremity"},
                "expected_prediction": {"pred_label": "MEL", "s_refer": 0.999, "refer_recommended": True},
            },
            {
                "case_id": "case_02_mel_borderline_rescued",
                "image": "ISIC_0032687",
                "cluster_id": "HAM_0001344",
                "image_path": str(paths["case_02"]),
                "true_label": "MEL",
                "true_is_referral": True,
                "title_vi": "SECRET_TITLE_CASE_02_RESCUED",
                "clinical_note_vi": "SECRET_NOTE_CASE_02 với ngưỡng tau* = 0.323.",
                "metadata": {"age_approx": 45.0, "sex": "male", "anatom_site_general": "posterior torso"},
                "expected_prediction": {"pred_label": "NV", "s_refer": 0.443, "refer_recommended": True},
            },
            {
                "case_id": "case_03_mel_early_missed_fn",
                "image": "ISIC_0010251",
                "cluster_id": "singleton_ISIC_0010251",
                "image_path": str(paths["case_03"]),
                "true_label": "MEL",
                "true_is_referral": True,
                "title_vi": "SECRET_TITLE_CASE_03_MISSED",
                "clinical_note_vi": "SECRET_NOTE_CASE_03 với ngưỡng tau* = 0.323.",
                "metadata": {"age_approx": 60.0, "sex": "female", "anatom_site_general": "anterior torso"},
                "expected_prediction": {"pred_label": "NV", "s_refer": 0.149, "refer_recommended": False},
            },
        ],
    }


def _build_bundle(*, default_use_tta: bool = True, with_unet: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        model_id="ui_test_bundle",
        classifiers=(object(),),
        metadata_preprocessor=SimpleNamespace(age_median_=50.0),
        temperature=0.974349,
        tau_star=0.323234,
        min_sensitivity_target=0.90,
        default_use_tta=default_use_tta,
        device="cpu",
        mini_unet=object() if with_unet else None,
        warnings=(),
    )


def _build_heatmap(kind: str) -> np.ndarray:
    hm = np.zeros((224, 224), dtype=np.float32)
    if kind == "zero":
        return hm
    if kind == "negative":
        return np.full((224, 224), -0.25, dtype=np.float32)
    if kind == "center_only":
        hm[80:144, 80:144] = 1.0
        return hm
    if kind == "border_only":
        hm[:20, :] = 1.0
        return hm
    raise ValueError(f"Unknown heatmap kind: {kind}")


def _build_prediction(
    *,
    refer_recommended: bool = True,
    p_refer: float = 0.443208,
    tau_star: float = 0.323234,
    predicted_class: str = "NV",
    heatmap_kind: str = "center_only",
    border_focus_ratio: float = 0.0,
    is_ood: bool = False,
    is_high_uncertainty: bool = False,
    ood_available: bool = True,
    used_mini_unet: bool = False,
    roi_used_fallback: bool = False,
    use_tta: bool = True,
) -> SimpleNamespace:
    if predicted_class == "MEL":
        probs = np.array([0.80, 0.05, 0.05, 0.02, 0.03, 0.02, 0.02, 0.01], dtype=np.float32)
        top3 = (("MEL", 0.80), ("NV", 0.05), ("BCC", 0.05))
    else:
        probs = np.array([0.43, 0.45, 0.01, 0.01, 0.07, 0.01, 0.01, 0.01], dtype=np.float32)
        top3 = (("NV", 0.45), ("MEL", 0.43), ("BKL", 0.07))

    rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
    ood = (
        SimpleNamespace(
            is_ood=is_ood,
            is_high_uncertainty=is_high_uncertainty,
            warning_message=(
                EXPECTED_OOD_MSG if is_ood else (EXPECTED_UNCERTAINTY_MSG if is_high_uncertainty else None)
            ),
            cosine_distance=0.85 if is_ood else 0.12,
            cosine_threshold=0.50,
            maha_distance=40.0 if is_ood else 8.0,
            maha_threshold=20.0,
            normalized_entropy=0.84 if is_high_uncertainty else 0.45,
            entropy_threshold=0.78,
            nearest_class_name=predicted_class,
        )
        if ood_available
        else None
    )
    roi_mask = np.zeros((64, 64), dtype=np.uint8)
    if used_mini_unet:
        roi_mask[16:48, 16:48] = 1

    return SimpleNamespace(
        input_rgb=rgb,
        effective_rgb=rgb,
        calibrated_probs=probs,
        top3=top3,
        predicted_class=predicted_class,
        p_refer=p_refer,
        tau_star=tau_star,
        refer_recommended=refer_recommended,
        temperature=0.974349,
        use_tta=use_tta,
        gradcam=SimpleNamespace(
            heatmap=_build_heatmap(heatmap_kind),
            overlay_rgb=rgb,
            target_class_name=predicted_class,
            target_layer_name="backbone.stages[-1].blocks[-1]",
            border_focus_ratio=border_focus_ratio,
        ),
        ood=ood,
        used_mini_unet=used_mini_unet,
        roi_result=_FakeRoiResult(used_fallback=roi_used_fallback) if used_mini_unet else None,
        roi_mask=roi_mask if used_mini_unet else None,
        metadata_used={"age_approx": 45.0, "sex": "male", "anatom_site_general": "posterior torso"},
        metadata_missing_all=False,
        infer_time_ms=12.5,
    )


def _node_text(node: Any) -> str:
    value = getattr(node, "value", None)
    if value is not None:
        return str(value)
    proto = getattr(node, "proto", None)
    if proto is not None and hasattr(proto, "body"):
        return str(proto.body)
    return ""


def _all_html_text(at: AppTest) -> str:
    return "\n".join(_node_text(el) for el in at.get("html"))


def _all_visible_text(at: AppTest) -> str:
    chunks = [_all_html_text(at)]
    for group in (at.markdown, at.caption, at.warning, at.error, at.info, at.title, at.subheader):
        chunks.extend(_node_text(el) for el in group)
    for btn in at.button:
        chunks.append(str(getattr(btn, "label", "")))
    return "\n".join(chunks)


def _assert_disclaimer_once_right_after_title_bar(at: AppTest) -> None:
    all_html = _all_html_text(at)
    assert all_html.count(EXPECTED_DISCLAIMER_VI) == 1
    assert sum(_node_text(el).count(EXPECTED_DISCLAIMER_VI) for el in at.markdown) == 0
    assert sum(_node_text(el).count(EXPECTED_DISCLAIMER_VI) for el in at.caption) == 0
    assert sum(_node_text(el).count(EXPECTED_DISCLAIMER_VI) for el in at.warning) == 0
    assert sum(_node_text(el).count(EXPECTED_DISCLAIMER_VI) for el in at.error) == 0

    root_container = at.main
    for child in at.main.children.values():
        if getattr(child, "key", None) == "workstation_shell":
            root_container = child
            break

    shell_children = list(root_container.children.values())
    top_bar_idx: int | None = None
    disclaimer_idx: int | None = None
    for idx, child in enumerate(shell_children):
        child_type = getattr(child, "type", "")
        child_key = getattr(child, "key", None)
        if child_key == "workspace_top_bar":
            top_bar_idx = idx
        elif child_type == "html" and EXPECTED_DISCLAIMER_VI in _node_text(child):
            disclaimer_idx = idx

    assert top_bar_idx is not None, "Expected workspace_top_bar container in workstation_shell."
    assert disclaimer_idx is not None, "Expected mandatory disclaimer st.html in workstation_shell."
    assert disclaimer_idx == top_bar_idx + 1, (
        f"Expected disclaimer immediately after workspace_top_bar ({top_bar_idx}), got index {disclaimer_idx}."
    )
    assert any("Sàng lọc tổn thương da từ ảnh soi da" in _node_text(t) for t in at.title)


def _set_segmented_value(at: AppTest, *, key: str, value: str) -> None:
    if hasattr(at, "segmented_control"):
        ctrl = at.segmented_control(key=key)
        ctrl.set_value(value).run()
        return
    for bg in at.get("button_group"):
        if isinstance(bg.value, str):
            bg.set_value([bg.value])
    ctrl = next(el for el in at.get("button_group") if el.key == key)
    ctrl.set_value([value]).run()


def _segmented_options(at: AppTest, *, key: str) -> list[str]:
    if hasattr(at, "segmented_control"):
        return list(at.segmented_control(key=key).options)
    ctrl = next(el for el in at.get("button_group") if el.key == key)
    return [str(getattr(opt, "content", opt)) for opt in ctrl.options]


@pytest.fixture()
def ui_stubs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    st.cache_resource.clear()
    st.cache_data.clear()

    paths = {
        "case_01": tmp_path / "case_01.png",
        "case_02": tmp_path / "case_02.png",
        "case_03": tmp_path / "case_03.png",
        "ood": tmp_path / "ood.png",
    }
    paths["case_01"].write_bytes(_make_png_bytes((150, 90, 90)))
    paths["case_02"].write_bytes(_make_png_bytes((110, 120, 100)))
    paths["case_03"].write_bytes(_make_png_bytes((95, 105, 135)))
    paths["ood"].write_bytes(_make_png_bytes((230, 230, 230)))

    call_log: list[dict[str, Any]] = []
    load_rgb_calls: list[Any] = []
    state = SimpleNamespace(
        paths=paths,
        call_log=call_log,
        load_rgb_calls=load_rgb_calls,
        ccv2_enabled=False,
        load_rgb_override=None,
        bundle_fn=lambda: _build_bundle(),
        predict_fn=lambda *args, **kwargs: _build_prediction(
            use_tta=bool(kwargs.get("use_tta", True)),
            used_mini_unet=bool(kwargs.get("use_mini_unet_roi", False)),
        ),
        cases_fn=lambda: _build_multi_case_payload(paths),
    )

    def _load_bundle() -> Any:
        return state.bundle_fn()

    def _predict(*args: Any, **kwargs: Any) -> Any:
        call_log.append(dict(kwargs))
        return state.predict_fn(*args, **kwargs)

    def _load_cases() -> Any:
        return state.cases_fn()

    def _resolve_path(case_entry: dict[str, Any]) -> Path:
        return Path(case_entry["image_path"])

    def _load_rgb(src: Any) -> np.ndarray:
        load_rgb_calls.append(src)
        if state.load_rgb_override is not None:
            return state.load_rgb_override(src)
        if isinstance(src, Image.Image):
            return np.ascontiguousarray(np.asarray(src.convert("RGB"), dtype=np.uint8))
        return np.full((64, 64, 3), 120, dtype=np.uint8)

    import app.components.dermoscopy_viewer as viewer_mod

    monkeypatch.setattr(viewer_mod, "is_ccv2_available", lambda: bool(state.ccv2_enabled))

    try:
        import src.app_inference as real_inf
    except ModuleNotFoundError as exc:
        root_pkg = (exc.name or "").split(".", maxsplit=1)[0]
        if root_pkg not in _OPTIONAL_ML_MODULES:
            raise
        src_pkg = types.ModuleType("src")
        src_cfg = types.ModuleType("src.config")
        src_cfg.CLASS_NAMES = EXPECTED_CLASS_NAMES  # type: ignore[attr-defined]
        src_cfg.CLASS_TO_IDX = {c: i for i, c in enumerate(EXPECTED_CLASS_NAMES)}  # type: ignore[attr-defined]
        src_cfg.REFERRAL_CLASSES = EXPECTED_REFERRAL_CLASSES  # type: ignore[attr-defined]

        src_eval = types.ModuleType("src.evaluation")
        src_ood = types.ModuleType("src.evaluation.ood")
        src_ood.OOD_WARNING_MESSAGE = EXPECTED_OOD_MSG  # type: ignore[attr-defined]
        src_ood.UNCERTAINTY_WARNING_MESSAGE = EXPECTED_UNCERTAINTY_MSG  # type: ignore[attr-defined]

        src_inf = types.ModuleType("src.app_inference")
        src_inf.CLASS_LABELS_VI = EXPECTED_CLASS_LABELS_VI  # type: ignore[attr-defined]
        src_inf.CLINICAL_DISCLAIMER_VI = EXPECTED_DISCLAIMER_VI  # type: ignore[attr-defined]
        src_inf.DEFAULT_OOD_SAMPLE_IMAGE_PATH = paths["ood"]  # type: ignore[attr-defined]
        src_inf.SEX_DISPLAY_TO_VALUE = EXPECTED_SEX_MAP  # type: ignore[attr-defined]
        src_inf.SITE_DISPLAY_TO_VALUE = EXPECTED_SITE_MAP  # type: ignore[attr-defined]
        src_inf.LoadedScreeningBundle = object  # type: ignore[attr-defined]
        src_inf.ScreeningPrediction = object  # type: ignore[attr-defined]
        src_inf.build_probability_bar_figure = _stub_probability_bar_figure  # type: ignore[attr-defined]
        src_inf.draw_mask_contour_overlay = lambda img, _mask: img  # type: ignore[attr-defined]
        src_inf.load_rgb_image = _load_rgb  # type: ignore[attr-defined]
        src_inf.load_sample_cases = _load_cases  # type: ignore[attr-defined]
        src_inf.load_screening_bundle = _load_bundle  # type: ignore[attr-defined]
        src_inf.predict_single_image = _predict  # type: ignore[attr-defined]
        src_inf.resolve_sample_case_image_path = _resolve_path  # type: ignore[attr-defined]

        monkeypatch.setitem(sys.modules, "src", src_pkg)
        monkeypatch.setitem(sys.modules, "src.config", src_cfg)
        monkeypatch.setitem(sys.modules, "src.evaluation", src_eval)
        monkeypatch.setitem(sys.modules, "src.evaluation.ood", src_ood)
        monkeypatch.setitem(sys.modules, "src.app_inference", src_inf)
    else:
        monkeypatch.setattr(real_inf, "load_screening_bundle", _load_bundle)
        monkeypatch.setattr(real_inf, "load_sample_cases", _load_cases)
        monkeypatch.setattr(real_inf, "load_rgb_image", _load_rgb)
        monkeypatch.setattr(real_inf, "predict_single_image", _predict)
        monkeypatch.setattr(real_inf, "resolve_sample_case_image_path", _resolve_path)
        monkeypatch.setattr(real_inf, "draw_mask_contour_overlay", lambda img, _mask: img)
        monkeypatch.setattr(real_inf, "DEFAULT_OOD_SAMPLE_IMAGE_PATH", paths["ood"])

    try:
        yield state
    finally:
        st.cache_resource.clear()
        st.cache_data.clear()


def test_ui_default_opens_case_02_hides_reference_and_keeps_disclaimer_first(ui_stubs: SimpleNamespace) -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    assert not at.error
    _assert_disclaimer_once_right_after_title_bar(at)

    assert at.session_state["selected_case_id"] == "case_02_mel_borderline_rescued"
    assert len(ui_stubs.call_log) == 1

    visible = _all_visible_text(at)
    assert "Ca 02 / 3" in visible
    assert "Khuyến nghị chuyển khám chuyên khoa" in visible
    assert "Top 3 chẩn đoán khả dĩ" in visible
    # No redundant eyebrow or duplicate p_refer numeric label in the visible result header.
    assert "Vượt ngưỡng chuyển khám" not in visible
    assert "p_refer =" not in visible
    visible_plain = re.sub(r"<[^>]+>", " ", visible)
    assert visible_plain.count("44,32%") == 1
    assert "44.32%" not in visible_plain
    assert "32,32%" in visible_plain

    # Reference action sits directly after Top 3, before the 8-class expander inside outcome_stack.
    outcome_children = list(at.container(key="outcome_stack").children.values())
    top3_pos = next(idx for idx, ch in enumerate(outcome_children) if "Top 3 chẩn đoán khả dĩ" in _node_text(ch))
    reveal_pos = next(
        idx for idx, ch in enumerate(outcome_children) if str(getattr(ch, "key", "")).startswith("reveal_ref_")
    )
    eight_cls_pos = next(
        idx for idx, ch in enumerate(outcome_children) if getattr(ch, "label", "") == "Phân bố 8 lớp đã hiệu chỉnh"
    )
    assert reveal_pos == top3_pos + 1
    assert reveal_pos < eight_cls_pos

    # Curated reference diagnosis and clinical notes must never leak before explicit reveal.
    for secret_token in (
        "SECRET_TITLE_CASE_01_MEL",
        "SECRET_TITLE_CASE_02_RESCUED",
        "SECRET_NOTE_CASE_02",
        "ISIC_0032687",
        "HAM_0001344",
        "case_02_mel_borderline_rescued",
    ):
        assert secret_token not in visible


def test_ui_default_falls_back_to_first_available_case_when_case_02_missing(ui_stubs: SimpleNamespace) -> None:
    ui_stubs.paths["case_02"].unlink()
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    assert not at.error
    _assert_disclaimer_once_right_after_title_bar(at)
    assert at.session_state["selected_case_id"] == "case_01_mel_typical_tp"
    assert "Ca 01 / 2" in _all_html_text(at)


def test_ui_default_opens_upload_when_no_curated_images_exist(ui_stubs: SimpleNamespace) -> None:
    for key in ("case_01", "case_02", "case_03"):
        ui_stubs.paths[key].unlink()
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    assert not at.error
    _assert_disclaimer_once_right_after_title_bar(at)
    assert at.session_state["input_mode"] == "upload"
    assert len(at.get("file_uploader")) == 1
    assert len(ui_stubs.call_log) == 0


def test_ui_reference_reveal_compares_separately_closes_on_switch_and_avoids_re_inference(
    ui_stubs: SimpleNamespace,
) -> None:
    # Live prediction predicts NV top-1 yet refers (matching Ca 02 borderline rescued behavior).
    ui_stubs.predict_fn = lambda *args, **kwargs: _build_prediction(
        predicted_class="NV",
        refer_recommended=True,
        p_refer=0.443208,
    )
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert len(ui_stubs.call_log) == 1

    reveal_toggle = next(t for t in at.toggle if str(t.key).startswith("reveal_ref_"))
    reveal_toggle.set_value(True).run()
    assert not at.exception
    # Revealing reference comparison must reuse session state without calling inference again.
    assert len(ui_stubs.call_log) == 1

    revealed_html = _all_html_text(at)
    assert "Đối chiếu lớp dự đoán (Top-1)" in revealed_html
    assert "Khác nhãn lớp (dự đoán trực tiếp NV, nhãn tham chiếu MEL)" in revealed_html
    assert "Đối chiếu quyết định chuyển khám" in revealed_html
    assert "Khớp quyết định chuyển khám (dương tính đúng)" in revealed_html
    assert "mốc tham chiếu tĩnh, không phải đầu ra trực tiếp" in revealed_html
    assert "SECRET_TITLE_CASE_02_RESCUED" in revealed_html

    # Switching to Ca 03 closes reveal automatically and hides reference diagnosis again.
    at.button(key="ctx_next_case").click().run()
    assert not at.exception
    assert at.session_state["selected_case_id"] == "case_03_mel_early_missed_fn"
    assert len(ui_stubs.call_log) == 2
    next_html = _all_html_text(at)
    assert "SECRET_TITLE_CASE_03_MISSED" not in next_html
    assert "SECRET_TITLE_CASE_02_RESCUED" not in next_html
    next_toggle = next(t for t in at.toggle if str(t.key).startswith("reveal_ref_"))
    assert next_toggle.value is False


def test_ui_native_fallback_presentation_and_settings_form_inference_counts(ui_stubs: SimpleNamespace) -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    assert len(ui_stubs.call_log) == 1

    # ROI option is restricted when Mini U-Net is off by default.
    view_key = next(
        str(el.key)
        for el in (at.segmented_control if hasattr(at, "segmented_control") else at.get("button_group"))
        if str(el.key).startswith("native_view_mode_main_")
    )
    assert "ROI" not in _segmented_options(at, key=view_key)

    # Switching presentation modes and opening/closing panels must trigger zero extra inference.
    _set_segmented_value(at, key=view_key, value="Ảnh gốc")
    _set_segmented_value(at, key=view_key, value="Grad-CAM")
    at.button(key="top_btn_library").click().run()
    assert not any(btn.key == "close_library_btn" for btn in at.button)
    at.session_state["active_panel"] = None
    at.run()
    assert len(ui_stubs.call_log) == 1

    # Open Settings form, enable Mini U-Net ROI, and explicitly apply.
    at.button(key="top_btn_settings").click().run()
    assert not any(btn.key == "close_settings_btn" for btn in at.button)
    assert len(ui_stubs.call_log) == 1
    at.toggle(key="form_use_roi").set_value(True)
    at.form_submit_button[0].click().run()
    assert not at.exception
    assert len(ui_stubs.call_log) == 2
    assert ui_stubs.call_log[-1]["use_mini_unet_roi"] is True

    # ROI tab now appears in native fallback viewer.
    assert "ROI" in _segmented_options(at, key=view_key)
    _set_segmented_value(at, key=view_key, value="ROI")
    assert len(ui_stubs.call_log) == 2
    assert "Viền phân đoạn Mini U-Net" in _all_html_text(at)
    assert "Ảnh cắt ROI (+15% biên)" in _all_html_text(at)


def test_ui_roi_fallback_shows_unchanged_image_notice(ui_stubs: SimpleNamespace) -> None:
    ui_stubs.predict_fn = lambda *args, **kwargs: _build_prediction(
        used_mini_unet=bool(kwargs.get("use_mini_unet_roi", False)),
        roi_used_fallback=True,
    )
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    at.button(key="top_btn_settings").click().run()
    at.toggle(key="form_use_roi").set_value(True)
    at.form_submit_button[0].click().run()

    view_key = next(
        str(el.key)
        for el in (at.segmented_control if hasattr(at, "segmented_control") else at.get("button_group"))
        if str(el.key).startswith("native_view_mode_main_")
    )
    _set_segmented_value(at, key=view_key, value="ROI")
    html_out = _all_html_text(at)
    assert "Ảnh gốc giữ nguyên (diện tích mặt nạ ngoài ngưỡng 3%-92%)" in html_out


@pytest.mark.parametrize("heatmap_kind", ["zero", "negative"])
def test_ui_empty_gradcam_reports_concise_notice_without_border_claim(
    ui_stubs: SimpleNamespace,
    heatmap_kind: str,
) -> None:
    ui_stubs.predict_fn = lambda *args, **kwargs: _build_prediction(
        refer_recommended=False,
        p_refer=0.05,
        heatmap_kind=heatmap_kind,
        border_focus_ratio=0.0,
    )
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    html_out = _all_html_text(at)
    assert "Dưới ngưỡng khuyến nghị chuyển khám" in html_out
    assert "Bản đồ Grad-CAM không có tín hiệu dương; hiển thị ảnh gốc và không tính tỷ lệ chú ý vùng viền." in html_out
    assert "Cảnh báo chú ý vùng viền" not in html_out
    assert "tập trung trong vùng tổn thương" not in html_out


def test_ui_high_border_focus_and_raw_threshold_equality_behavior(ui_stubs: SimpleNamespace) -> None:
    # Exact raw equality p_refer == tau_star -> referral recommended with 0,00 percentage points delta.
    ui_stubs.predict_fn = lambda *args, **kwargs: _build_prediction(
        refer_recommended=True,
        p_refer=0.323234,
        tau_star=0.323234,
        heatmap_kind="border_only",
        border_focus_ratio=1.0,
    )
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    html_eq = _all_html_text(at)
    assert "Khuyến nghị chuyển khám chuyên khoa" in html_eq
    assert "Bằng đúng ngưỡng khóa" in html_eq
    assert "0,00 điểm phần trăm" in html_eq
    assert "Cảnh báo chú ý vùng viền (100,0%)" in html_eq

    # Raw p_refer strictly below tau_star even when both round to 32,32%.
    ui_stubs.predict_fn = lambda *args, **kwargs: _build_prediction(
        refer_recommended=False,
        p_refer=0.32320,
        tau_star=0.32324,
        heatmap_kind="center_only",
        border_focus_ratio=0.0,
    )
    at2 = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    html_below = _all_html_text(at2)
    assert "Dưới ngưỡng khuyến nghị chuyển khám" in html_below
    assert "dưới 0,01 điểm phần trăm" in html_below
    assert "0,0%" in html_below
    assert "không thay thế phân đoạn tổn thương" in html_below


def test_ui_ood_hold_entropy_only_warning_and_unavailable_ood_semantics(ui_stubs: SimpleNamespace) -> None:
    # 1. OOD hold suppresses verdict & probabilities; raw details opt-in only.
    ui_stubs.predict_fn = lambda *args, **kwargs: _build_prediction(
        refer_recommended=True,
        p_refer=0.91,
        is_ood=True,
        heatmap_kind="zero",
    )
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    _assert_disclaimer_once_right_after_title_bar(at)
    html_ood = _all_html_text(at)
    assert EXPECTED_OOD_MSG in html_ood
    assert "Khuyến nghị chuyển khám chuyên khoa" not in html_ood
    assert "Top 3 chẩn đoán khả dĩ" not in html_ood
    assert "91,00%" not in html_ood
    assert "91.00%" not in html_ood

    optin_toggle = next(t for t in at.toggle if str(t.key).startswith("ood_optin_tech_"))
    optin_toggle.set_value(True).run()
    assert len(ui_stubs.call_log) == 1
    assert "Bản đồ Grad-CAM không có tín hiệu dương" in _all_html_text(at)

    # 2. Entropy-only high uncertainty warning keeps main outcome and surfaces exact warning constant.
    ui_stubs.predict_fn = lambda *args, **kwargs: _build_prediction(
        refer_recommended=True,
        p_refer=0.52,
        is_ood=False,
        is_high_uncertainty=True,
    )
    at_unc = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    html_unc = _all_html_text(at_unc)
    assert "Khuyến nghị chuyển khám chuyên khoa" in html_unc
    assert EXPECTED_UNCERTAINTY_MSG in html_unc

    # 3. Unavailable OOD detector distinguishes itself clearly.
    ui_stubs.predict_fn = lambda *args, **kwargs: _build_prediction(
        refer_recommended=False,
        p_refer=0.10,
        ood_available=False,
    )
    at_no_ood = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    html_no_ood = _all_html_text(at_no_ood)
    assert "Dưới ngưỡng khuyến nghị chuyển khám" in html_no_ood
    assert "Chưa nạp bộ kiểm định ảnh ngoài phân phối (OOD)." in html_no_ood


def test_ui_upload_explicit_analyze_removes_reveal_and_prevents_stale_outcome(ui_stubs: SimpleNamespace) -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert len(ui_stubs.call_log) == 1

    # Switch to upload mode -> no stale Ca 02 verdict displayed.
    at.button(key="top_btn_upload").click().run()
    assert not at.exception
    assert "Khuyến nghị chuyển khám chuyên khoa" not in _all_html_text(at)
    assert len(ui_stubs.call_log) == 1

    # Upload valid PNG -> preview shown, inference still not called until explicit button click.
    uploader = at.get("file_uploader")[0]
    uploader.upload("lesion_sample.png", _make_png_bytes((120, 80, 90))).run()
    assert not at.exception
    assert not at.error
    assert len(ui_stubs.call_log) == 1
    assert "Khuyến nghị chuyển khám chuyên khoa" not in _all_html_text(at)

    # Click explicit Phân tích ảnh -> runs once, displays result, no reference reveal control.
    at.form_submit_button[0].click().run()
    assert not at.exception
    assert len(ui_stubs.call_log) == 2
    assert "Khuyến nghị chuyển khám chuyên khoa" in _all_html_text(at)
    assert not any(str(t.key).startswith("reveal_ref_") for t in at.toggle)

    # Replace image and upload corrupted file -> recoverable error, zero stale verdict.
    at.button(key="ctx_replace_upload").click().run()
    assert len(at.session_state["upload_prediction_cache"]) == 0
    assert len(at.session_state["prediction_cache"]) == 1
    uploader2 = at.get("file_uploader")[0]
    uploader2.upload("broken.png", b"not_a_valid_png_stream").run()
    assert not at.exception
    assert len(at.error) == 1
    assert "Khuyến nghị chuyển khám chuyên khoa" not in _all_html_text(at)
    assert len(ui_stubs.call_log) == 2


def test_ui_curated_metadata_edit_scoped_per_case_omission_preserved_and_reset(ui_stubs: SimpleNamespace) -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    assert ui_stubs.call_log[-1]["age_approx"] == 45.0
    assert ui_stubs.call_log[-1]["sex"] == "male"
    assert ui_stubs.call_log[-1]["anatom_site_general"] == "posterior torso"

    # Open compact Sửa thông tin for Ca 02 and apply edited clinical metadata.
    at.button(key="ctx_edit_meta").click().run()
    assert not at.exception
    assert "SECRET_TITLE_CASE_02_RESCUED" not in _all_visible_text(at)
    at.number_input(key="case_meta_age_ca_02_0").set_value(70)
    at.selectbox(key="case_meta_sex_ca_02_0").select("Nữ")
    at.selectbox(key="case_meta_site_ca_02_0").select("Đầu và cổ")
    at.form_submit_button[0].click().run()
    assert not at.exception
    assert len(ui_stubs.call_log) == 2
    assert ui_stubs.call_log[-1]["age_approx"] == 70.0
    assert ui_stubs.call_log[-1]["sex"] == "female"
    assert ui_stubs.call_log[-1]["anatom_site_general"] == "head/neck"
    assert "70 tuổi, Nữ, Đầu và cổ" in _all_html_text(at)

    # Reference comparison notes the edited metadata against the stored baseline.
    reveal_toggle = next(t for t in at.toggle if str(t.key).startswith("reveal_ref_"))
    reveal_toggle.set_value(True).run()
    rev_html = _all_html_text(at)
    assert "đã chỉnh sửa thông tin lâm sàng của ca" in rev_html
    assert "Thông tin lâm sàng trực tiếp so với gốc ca mẫu" in rev_html
    assert "70 tuổi, Nữ, Đầu và cổ" in rev_html
    assert "45 tuổi, Nam, Thân sau" in rev_html

    # Switching to Ca 03 keeps Ca 03's own reference metadata untouched.
    at.button(key="ctx_next_case").click().run()
    assert not at.exception
    assert ui_stubs.call_log[-1]["age_approx"] == 60.0
    assert ui_stubs.call_log[-1]["sex"] == "female"
    assert ui_stubs.call_log[-1]["anatom_site_general"] == "anterior torso"

    # Returning to Ca 02 preserves its override and reuses its cached prediction.
    at.button(key="ctx_prev_case").click().run()
    assert len(ui_stubs.call_log) == 3
    assert "70 tuổi, Nữ, Đầu và cổ" in _all_html_text(at)

    # Enabling global metadata omission passes None without destroying Ca 02's saved override.
    at.button(key="top_btn_settings").click().run()
    at.radio(key="form_meta_behavior").set_value("Bỏ trống (dùng trung vị tuổi và không rõ)")
    at.form_submit_button[0].click().run()
    assert len(ui_stubs.call_log) == 4
    assert ui_stubs.call_log[-1]["age_approx"] is None
    assert ui_stubs.call_log[-1]["sex"] is None
    assert ui_stubs.call_log[-1]["anatom_site_general"] is None

    at.button(key="top_btn_settings").click().run()
    at.radio(key="form_meta_behavior").set_value("Dùng thông tin đi kèm (nếu có)")
    at.form_submit_button[0].click().run()
    assert len(ui_stubs.call_log) == 4
    assert "70 tuổi, Nữ, Đầu và cổ" in _all_html_text(at)

    # Reset restores Ca 02's original reference metadata cleanly.
    at.button(key="ctx_edit_meta").click().run()
    at.button(key="reset_case_meta_ca_02").click().run()
    assert not at.exception
    assert "45 tuổi, Nam, Thân sau" in _all_html_text(at)
    assert "case_02_mel_borderline_rescued" not in at.session_state["case_metadata_overrides"]


def test_ui_upload_oversized_header_rejected_and_clear_purges_upload_cache_only(
    ui_stubs: SimpleNamespace,
) -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert len(at.session_state["prediction_cache"]) == 1

    at.button(key="top_btn_upload").click().run()
    before_pil_decodes = sum(1 for src in ui_stubs.load_rgb_calls if isinstance(src, Image.Image))

    # 6000x5000 = 30 MP exceeds the 24 MP ceiling and must be rejected before RGB pixel decode.
    oversized_png = _make_png_header_only_bytes(6000, 5000)
    at.get("file_uploader")[0].upload("huge_scan.png", oversized_png).run()
    assert not at.exception
    assert len(at.error) == 1
    assert "24 MP" in at.error[0].value
    assert at.session_state["upload_state"] is None
    after_pil_decodes = sum(1 for src in ui_stubs.load_rgb_calls if isinstance(src, Image.Image))
    assert after_pil_decodes == before_pil_decodes

    # Upload a valid image, verify pending preview clears when uploader resets to empty.
    at.get("file_uploader")[0].upload("pending.png", _make_png_bytes((100, 120, 140))).run()
    assert at.session_state["upload_state"] is not None
    assert at.session_state["upload_state"]["analyzed"] is False

    # Simulate file_uploader clear (no uploaded file on rerun while pending preview exists).
    at.session_state["upload_nonce"] = int(at.session_state["upload_nonce"]) + 1
    at.run()
    assert at.session_state["upload_state"] is None
    assert len(at.session_state["prediction_cache"]) == 1

    # Analyze a valid upload, confirm upload cache is separate, then delete purges upload cache and returns to case.
    at.get("file_uploader")[0].upload("valid_u.png", _make_png_bytes((110, 90, 80))).run()
    at.form_submit_button[0].click().run()
    assert len(at.session_state["upload_prediction_cache"]) == 1
    assert len(at.session_state["prediction_cache"]) == 1

    at.button(key="ctx_remove_upload").click().run()
    assert at.session_state["upload_state"] is None
    assert at.session_state["input_mode"] == "case"
    assert at.session_state["selected_case_id"] == "case_02_mel_borderline_rescued"
    assert len(at.session_state["upload_prediction_cache"]) == 0
    assert len(at.session_state["upload_prediction_errors"]) == 0
    assert len(at.session_state["prediction_cache"]) == 1


def test_ui_sample_read_error_hides_path_and_bundle_retry_clears_bundle_only(
    ui_stubs: SimpleNamespace,
) -> None:
    def _fail_case02_read(src: Any) -> np.ndarray:
        if isinstance(src, Path) and src.name == "case_02.png":
            raise OSError("data/raw/images/test/MEL/ISIC_0032687.jpg permission denied")
        return np.full((64, 64, 3), 120, dtype=np.uint8)

    ui_stubs.load_rgb_override = _fail_case02_read
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    assert len(at.error) == 1
    err_txt = at.error[0].value
    assert "Ca 02" in err_txt
    assert "MEL" not in err_txt
    assert "ISIC_0032687" not in err_txt
    assert "permission denied" not in err_txt

    # Verify bundle retry clears only _get_cached_bundle, preserving unrelated cache_resource entries.
    st.cache_resource.clear()

    @st.cache_resource
    def _other_resource() -> dict[str, int]:
        return {"sentinel": 1}

    other_obj = _other_resource()
    ui_stubs.load_rgb_override = None
    attempts = {"n": 0}

    def _flaky_bundle() -> Any:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("transient_bundle_err")
        return _build_bundle()

    ui_stubs.bundle_fn = _flaky_bundle
    at_b = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert len(at_b.error) == 1
    at_b.button(key="retry_bundle_load_btn").click().run()
    assert not at_b.exception
    assert not at_b.error
    assert _other_resource() is other_obj


def test_ui_recoverable_errors_on_bundle_and_inference_failure_without_stale_outcome(
    ui_stubs: SimpleNamespace,
) -> None:
    # 1. Bundle load failure shows recoverable error and keeps disclaimer once after top bar.
    def _bundle_boom() -> Any:
        raise RuntimeError("injected_bundle_load_failure_xyz")

    ui_stubs.bundle_fn = _bundle_boom
    at_err = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at_err.exception
    assert len(at_err.error) == 1
    assert "injected_bundle_load_failure_xyz" in at_err.error[0].value
    _assert_disclaimer_once_right_after_title_bar(at_err)

    # 2. Inference failure on switching from Ca 02 to Ca 03 surfaces local error and clears stale verdict.
    ui_stubs.bundle_fn = lambda: _build_bundle()
    call_num = {"n": 0}

    def _fail_second(*args: Any, **kwargs: Any) -> Any:
        call_num["n"] += 1
        if call_num["n"] == 2:
            raise RuntimeError("injected_inference_failure_xyz")
        return _build_prediction(refer_recommended=True, p_refer=0.77)

    ui_stubs.predict_fn = _fail_second
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert "Khuyến nghị chuyển khám chuyên khoa" in _all_html_text(at)

    at.button(key="ctx_next_case").click().run()
    assert not at.exception
    assert len(at.error) == 1
    assert "injected_inference_failure_xyz" in at.error[0].value
    assert "Khuyến nghị chuyển khám chuyên khoa" not in _all_html_text(at)
    _assert_disclaimer_once_right_after_title_bar(at)


def test_ui_cosmetic_actions_preserve_viewer_instance_without_reencoding_and_purge_upload_payloads(
    ui_stubs: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.components.case_library as library_mod
    import app.components.case_strip as strip_mod
    import app.components.dermoscopy_viewer as viewer_mod

    ui_stubs.ccv2_enabled = True
    encode_calls: list[int] = []
    mounted_payloads: list[dict[str, Any]] = []

    def _spy_encode(image_rgb: Any, *, max_edge: int = 1024) -> str:
        encode_calls.append(1)
        return f"data:image/png;base64,stub_{len(encode_calls)}"

    def _spy_mount_viewer(payload: dict[str, Any], *, key: str) -> bool:
        mounted_payloads.append({"key": key, "instanceId": payload["instanceId"]})
        return True

    def _spy_mount_strip(payload: dict[str, Any], *, key: str, on_select_change: Any = None) -> dict[str, Any]:
        return {"key": key, "n_cases": len(payload["cases"])}

    def _spy_mount_library(payload: dict[str, Any], *, key: str, on_select_change: Any = None) -> dict[str, Any]:
        return {"key": key, "n_cases": len(payload["cases"])}

    monkeypatch.setattr(viewer_mod, "encode_rgb_to_data_uri", _spy_encode)
    monkeypatch.setattr(viewer_mod, "mount_dermoscopy_viewer", _spy_mount_viewer)
    monkeypatch.setattr(strip_mod, "mount_case_strip", _spy_mount_strip)
    monkeypatch.setattr(library_mod, "mount_case_library", _spy_mount_library)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    initial_encodes = len(encode_calls)
    assert initial_encodes >= 1
    assert len(mounted_payloads) == 1
    first_instance_id = mounted_payloads[0]["instanceId"]

    # Toggling reference reveal runs inside fragment and must never re-encode or change viewer instanceId.
    reveal_toggle = next(t for t in at.toggle if str(t.key).startswith("reveal_ref_"))
    reveal_toggle.set_value(True).run()
    assert not at.exception
    assert len(encode_calls) == initial_encodes
    assert len(ui_stubs.call_log) == 1

    # Opening/dismissing settings and library dialogs must reuse cached viewer payload with zero re-encoding.
    at.button(key="top_btn_settings").click().run()
    at.session_state["active_panel"] = None
    at.run()
    at.button(key="top_btn_library").click().run()
    at.session_state["active_panel"] = None
    at.run()
    assert not at.exception
    assert len(encode_calls) == initial_encodes
    assert mounted_payloads[-1]["instanceId"] == first_instance_id
    assert len(ui_stubs.call_log) == 1

    # Upload analysis isolates viewer payload cache and purges it cleanly on delete-and-return.
    at.button(key="top_btn_upload").click().run()
    at.get("file_uploader")[0].upload("priv_scan.png", _make_png_bytes((115, 95, 85))).run()
    at.form_submit_button[0].click().run()
    assert not at.exception
    assert len(at.session_state["upload_viewer_payload_cache"]) == 1
    assert len(at.session_state["viewer_payload_cache"]) == 1

    at.button(key="ctx_remove_upload").click().run()
    assert not at.exception
    assert at.session_state["input_mode"] == "case"
    assert len(at.session_state["upload_viewer_payload_cache"]) == 0
    assert len(at.session_state["viewer_payload_cache"]) == 1


def test_ui_compact_strip_ood_action_and_reversible_upload_navigation(ui_stubs: SimpleNamespace) -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    assert len(ui_stubs.call_log) == 1

    # Upload view is cleanly reversible back to the curated case without extra inference.
    at.button(key="top_btn_upload").click().run()
    assert at.session_state["input_mode"] == "upload"
    at.button(key="upload_back_to_cases").click().run()
    assert not at.exception
    assert at.session_state["input_mode"] == "case"
    assert at.session_state["selected_case_id"] == "case_02_mel_borderline_rescued"
    assert len(ui_stubs.call_log) == 1

    # Compact strip exposes a distinct discoverable OOD sample action.
    ui_stubs.predict_fn = lambda *args, **kwargs: _build_prediction(
        refer_recommended=True,
        p_refer=0.88,
        is_ood=True,
    )
    at.button(key="rail_open_ood").click().run()
    assert not at.exception
    assert at.session_state["input_mode"] == "ood"
    assert EXPECTED_OOD_MSG in _all_html_text(at)


def test_ui_uncached_transition_replaces_workspace_with_pending_photo_and_no_stale_content(
    ui_stubs: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from streamlit.delta_generator import DeltaGenerator

    pending_html_calls: list[str] = []
    event_order: list[str] = []
    orig_html = DeltaGenerator.html

    def _spy_html(self: Any, body: Any, *args: Any, **kwargs: Any) -> Any:
        body_str = str(body)
        if 'data-pending-workspace="true"' in body_str:
            pending_html_calls.append(body_str)
            event_order.append("pending_html")
        return orig_html(self, body, *args, **kwargs)

    orig_predict = ui_stubs.predict_fn

    def _ordered_predict(*args: Any, **kwargs: Any) -> Any:
        event_order.append("predict")
        return orig_predict(*args, **kwargs)

    monkeypatch.setattr(DeltaGenerator, "html", _spy_html)
    ui_stubs.predict_fn = _ordered_predict

    # First load (uncached Ca 02) renders pending preview BEFORE inference runs.
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    assert len(pending_html_calls) == 1
    assert event_order == ["pending_html", "predict"]
    assert 'data-pending-workspace="true"' in pending_html_calls[0]
    assert "data:image/jpeg;base64," in pending_html_calls[0]
    assert 'role="status"' in pending_html_calls[0]
    for forbidden in (
        "Khuyến nghị chuyển khám chuyên khoa",
        "Dưới ngưỡng khuyến nghị chuyển khám",
        "Top 3 chẩn đoán khả dĩ",
        "SECRET_TITLE_CASE_02_RESCUED",
        "SECRET_NOTE_CASE_02",
        "MEL",
    ):
        assert forbidden not in pending_html_calls[0]

    # Reveal Ca 02 reference diagnosis -> cached fragment rerun must NOT emit pending HTML.
    reveal_toggle = next(t for t in at.toggle if str(t.key).startswith("reveal_ref_"))
    reveal_toggle.set_value(True).run()
    assert len(pending_html_calls) == 1
    assert "SECRET_TITLE_CASE_02_RESCUED" in _all_html_text(at)

    # Switch to uncached Ca 03 -> emits fresh pending HTML BEFORE Ca 03 inference with zero stale Ca 02 content.
    at.button(key="ctx_next_case").click().run()
    assert not at.exception
    assert len(pending_html_calls) == 2
    assert event_order == ["pending_html", "predict", "pending_html", "predict"]
    assert "Ca 03" in pending_html_calls[1]
    assert "SECRET_TITLE_CASE_02_RESCUED" not in pending_html_calls[1]
    assert "SECRET_TITLE_CASE_03_MISSED" not in pending_html_calls[1]
    assert "Khuyến nghị chuyển khám chuyên khoa" not in pending_html_calls[1]
    # Settled Ca 03 hides reference comparison cleanly.
    assert "SECRET_TITLE_CASE_02_RESCUED" not in _all_html_text(at)
    assert "SECRET_TITLE_CASE_03_MISSED" not in _all_html_text(at)

    # Returning to cached Ca 02 must NOT flicker pending HTML or call predict again.
    at.button(key="ctx_prev_case").click().run()
    assert not at.exception
    assert len(pending_html_calls) == 2
    assert event_order == ["pending_html", "predict", "pending_html", "predict"]

    # Switching to uncached OOD emits OOD pending check BEFORE inference with no classifications.
    ui_stubs.predict_fn = lambda *args, **kwargs: (
        event_order.append("predict") or _build_prediction(refer_recommended=True, p_refer=0.90, is_ood=True)
    )
    at.button(key="rail_open_ood").click().run()
    assert not at.exception
    assert len(pending_html_calls) == 3
    assert event_order == ["pending_html", "predict", "pending_html", "predict", "pending_html", "predict"]
    assert "Đang kiểm định ảnh đầu vào" in pending_html_calls[2]
    assert "Khuyến nghị chuyển khám chuyên khoa" not in pending_html_calls[2]


def test_ui_case_strip_event_id_repeated_selection_and_scroll_nonce_scoping(
    ui_stubs: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.components.case_strip as strip_mod
    import app.components.dermoscopy_viewer as viewer_mod

    ui_stubs.ccv2_enabled = True
    strip_payloads: list[dict[str, Any]] = []
    strip_callbacks: list[Any] = []

    def _spy_mount_viewer(payload: dict[str, Any], *, key: str) -> bool:
        return True

    def _spy_mount_strip(payload: dict[str, Any], *, key: str, on_select_change: Any = None) -> dict[str, Any]:
        strip_payloads.append(dict(payload))
        strip_callbacks.append(on_select_change)
        return {"key": key}

    monkeypatch.setattr(viewer_mod, "mount_dermoscopy_viewer", _spy_mount_viewer)
    monkeypatch.setattr(strip_mod, "mount_case_strip", _spy_mount_strip)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    assert strip_payloads[-1]["scrollNonce"] == 0
    assert at.session_state["selected_case_id"] == "case_02_mel_borderline_rescued"

    # Toggle reveal_ref -> must NOT bump scrollNonce.
    reveal_toggle = next(t for t in at.toggle if str(t.key).startswith("reveal_ref_"))
    reveal_toggle.set_value(True).run()
    assert at.session_state["strip_scroll_nonce"] == 0

    # Simulate repeated thumbnail picks (02 -> 03 -> 02 -> 01 -> OOD -> 02) using unique event_ids.
    sequence = [
        (
            {"kind": "case", "case_id": "case_03_mel_early_missed_fn", "event_id": "evt-1"},
            "case",
            "case_03_mel_early_missed_fn",
            1,
        ),
        (
            {"kind": "case", "case_id": "case_02_mel_borderline_rescued", "event_id": "evt-2"},
            "case",
            "case_02_mel_borderline_rescued",
            2,
        ),
        (
            {"kind": "case", "case_id": "case_01_mel_typical_tp", "event_id": "evt-3"},
            "case",
            "case_01_mel_typical_tp",
            3,
        ),
        ({"kind": "ood", "event_id": "evt-4"}, "ood", "case_01_mel_typical_tp", 4),
        (
            {"kind": "case", "case_id": "case_02_mel_borderline_rescued", "event_id": "evt-5"},
            "case",
            "case_02_mel_borderline_rescued",
            5,
        ),
    ]
    import app.streamlit_app as app_mod

    for sel_event, expected_mode, expected_case_id, expected_nonce in sequence:
        # Exercise callback directly against session_state mirroring CCv2 trigger delivery.
        st.session_state["case_thumbnail_strip"] = SimpleNamespace(select=sel_event)
        st.session_state["last_strip_select_event_id"] = at.session_state["last_strip_select_event_id"]
        st.session_state["strip_scroll_nonce"] = at.session_state["strip_scroll_nonce"]
        st.session_state["input_mode"] = at.session_state["input_mode"]
        st.session_state["selected_case_id"] = at.session_state["selected_case_id"]
        st.session_state["active_panel"] = at.session_state["active_panel"]
        st.session_state["input_switch_seq"] = at.session_state["input_switch_seq"]

        app_mod._handle_case_strip_select()

        # Duplicate replay of the same event_id must be ignored.
        app_mod._handle_case_strip_select()

        at.session_state["last_strip_select_event_id"] = st.session_state["last_strip_select_event_id"]
        at.session_state["strip_scroll_nonce"] = st.session_state["strip_scroll_nonce"]
        at.session_state["input_mode"] = st.session_state["input_mode"]
        at.session_state["selected_case_id"] = st.session_state["selected_case_id"]
        at.session_state["active_panel"] = st.session_state["active_panel"]
        at.session_state["input_switch_seq"] = st.session_state["input_switch_seq"]
        at.run()
        assert not at.exception
        assert at.session_state["input_mode"] == expected_mode
        assert at.session_state["selected_case_id"] == expected_case_id
        assert at.session_state["strip_scroll_nonce"] == expected_nonce
        assert strip_payloads[-1]["scrollNonce"] == expected_nonce

    # Library button in strip opens library panel without incrementing scrollNonce.
    st.session_state["case_thumbnail_strip"] = SimpleNamespace(select={"kind": "library", "event_id": "evt-lib"})
    app_mod._handle_case_strip_select()
    assert st.session_state["active_panel"] == "library"
    assert st.session_state["strip_scroll_nonce"] == 5


def test_ui_library_settings_and_meta_dialogs_remove_redundant_close_and_keep_inline_fallback(
    ui_stubs: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import functools

    import app.streamlit_app as app_mod

    # 1. Verify st.dialog invocations use concise titles, on_dismiss=_clear_active_panel, and no redundant Đóng rows.
    dialog_calls: list[dict[str, Any]] = []
    real_dialog = st.dialog

    @functools.wraps(real_dialog)
    def _spy_dialog(title: str, **kwargs: Any) -> Any:
        dialog_calls.append({"title": title, "kwargs": dict(kwargs)})
        return real_dialog(title, **kwargs)

    monkeypatch.setattr(st, "dialog", _spy_dialog)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    at.button(key="top_btn_library").click().run()
    assert not at.exception
    assert dialog_calls[-1]["title"] == "Thư viện ca mẫu"
    lib_dismiss = dialog_calls[-1]["kwargs"].get("on_dismiss")
    assert callable(lib_dismiss) and getattr(lib_dismiss, "__name__", None) == "_clear_active_panel"
    visible_lib = _all_visible_text(at)
    assert "ảnh soi da)" not in visible_lib
    assert "Nhãn chẩn đoán tham chiếu được ẩn" not in visible_lib
    assert not any(btn.key == "close_library_btn" for btn in at.button)

    # Clicking Ca 01 inside native library grid selects case and closes modal.
    at.button(key="lib_ca_01").click().run()
    assert not at.exception
    assert at.session_state["selected_case_id"] == "case_01_mel_typical_tp"
    assert at.session_state["active_panel"] is None

    # Settings dialog has no redundant Đóng button and wires on_dismiss.
    at.button(key="top_btn_settings").click().run()
    assert dialog_calls[-1]["title"] == "Cài đặt phân tích"
    settings_dismiss = dialog_calls[-1]["kwargs"].get("on_dismiss")
    assert callable(settings_dismiss) and getattr(settings_dismiss, "__name__", None) == "_clear_active_panel"
    assert not any(btn.key == "close_settings_btn" for btn in at.button)
    at.session_state["active_panel"] = None
    at.run()

    # Metadata edit dialog has no redundant Đóng button, keeps save/reset, and wires on_dismiss.
    at.button(key="ctx_edit_meta").click().run()
    assert dialog_calls[-1]["title"] == "Thông tin lâm sàng (Ca 01)"
    meta_dismiss = dialog_calls[-1]["kwargs"].get("on_dismiss")
    assert callable(meta_dismiss) and getattr(meta_dismiss, "__name__", None) == "_clear_active_panel"
    assert not any(btn.key == "close_case_meta_btn" for btn in at.button)
    assert any(btn.key == "reset_case_meta_ca_01" for btn in at.button)

    # 2. Inline fallback (st.dialog unavailable) retains exactly ONE close button per panel.
    monkeypatch.setattr(st, "dialog", None)
    at_fb = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    for open_key, close_key in (
        ("top_btn_library", "close_library_btn"),
        ("top_btn_settings", "close_settings_btn"),
        ("ctx_edit_meta", "close_case_meta_btn"),
    ):
        at_fb.button(key=open_key).click().run()
        assert not at_fb.exception
        close_btns = [btn for btn in at_fb.button if btn.key == close_key]
        assert len(close_btns) == 1
        close_btns[0].click().run()
        assert at_fb.session_state["active_panel"] is None

    # 3. CCv2 case_library callback switches case/OOD, clears active_panel, and ignores duplicate event_id.
    st.session_state["case_library_grid"] = SimpleNamespace(
        select={"kind": "case", "case_id": "case_03_mel_early_missed_fn", "event_id": "lib-evt-1"}
    )
    st.session_state["last_library_select_event_id"] = ""
    st.session_state["active_panel"] = "library"
    st.session_state["input_mode"] = "case"
    st.session_state["selected_case_id"] = "case_02_mel_borderline_rescued"
    st.session_state["input_switch_seq"] = 0
    st.session_state["library_selection_pending_rerun"] = False

    app_mod._handle_case_library_select()
    assert st.session_state["selected_case_id"] == "case_03_mel_early_missed_fn"
    assert st.session_state["active_panel"] is None
    assert st.session_state["library_selection_pending_rerun"] is True
    seq_after_first = st.session_state["input_switch_seq"]

    # Duplicate replay is ignored.
    st.session_state["library_selection_pending_rerun"] = False
    app_mod._handle_case_library_select()
    assert st.session_state["input_switch_seq"] == seq_after_first
    assert st.session_state["library_selection_pending_rerun"] is False

    # OOD selection switches cleanly to bundled OOD.
    st.session_state["case_library_grid"] = SimpleNamespace(select={"kind": "ood", "event_id": "lib-evt-2"})
    app_mod._handle_case_library_select()
    assert st.session_state["input_mode"] == "ood"
    assert st.session_state["active_panel"] is None
    assert st.session_state["library_selection_pending_rerun"] is True


def test_ui_ood_single_warning_short_filename_and_non_duplicate_actions(
    ui_stubs: SimpleNamespace,
) -> None:
    import app.streamlit_app as app_mod

    # Pure filename truncation preserves extension and handles HTML-sensitive characters safely.
    long_uuid = "e8c09e3c-8992-461d-97a3-aa3503fe61b3 (1).png"
    short_uuid = app_mod._format_short_filename(long_uuid)
    assert len(short_uuid) <= 28
    assert short_uuid.endswith(".png")
    assert "…" in short_uuid
    assert app_mod._format_short_filename("short.jpg") == "short.jpg"

    # 1. Uploaded OOD image under long UUID filename -> single clean white alert, no duplicate actions.
    ui_stubs.predict_fn = lambda *args, **kwargs: _build_prediction(
        refer_recommended=True,
        p_refer=0.91,
        is_ood=True,
        heatmap_kind="zero",
    )
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    at.button(key="top_btn_upload").click().run()
    # Header hides redundant Tải ảnh while already in upload mode.
    assert not any(btn.key == "top_btn_upload" for btn in at.button)

    at.get("file_uploader")[0].upload(long_uuid, _make_png_bytes((210, 200, 190))).run()
    at.form_submit_button[0].click().run()
    assert not at.exception
    _assert_disclaimer_once_right_after_title_bar(at)

    html_ood = _all_html_text(at)
    assert html_ood.count('role="alert"') == 1
    assert html_ood.count(EXPECTED_OOD_MSG) == 1
    assert "Tạm giữ kết quả sàng lọc" not in html_ood
    assert "tạm giữ OOD" not in html_ood
    assert "#FEFBF3" not in html_ood
    assert "border-left:" not in html_ood
    assert "Chưa nhập thông tin lâm sàng" not in html_ood
    assert "Ảnh tải lên:" not in re.sub(r"<[^>]+>", " ", html_ood)
    assert short_uuid in html_ood
    assert f'title="{long_uuid}"' in html_ood
    assert "Không hiển thị kết quả cho ảnh này." in html_ood

    # Exactly one replace action on the right, one distinct delete-and-return in context row, no duplicate header upload or library buttons.
    btn_keys = {str(btn.key) for btn in at.button}
    assert "ood_pick_upload_btn" in btn_keys
    assert "ctx_remove_upload" in btn_keys
    assert "ctx_replace_upload" not in btn_keys
    assert "top_btn_upload" not in btn_keys
    assert "ood_pick_library_btn" not in btn_keys
    assert "rail_open_full_lib" not in btn_keys

    # Clicking Chọn ảnh khác purges upload cache and reopens upload picker cleanly.
    at.button(key="ood_pick_upload_btn").click().run()
    assert not at.exception
    assert at.session_state["input_mode"] == "upload"
    assert at.session_state["upload_state"] is None
    assert len(at.session_state["upload_prediction_cache"]) == 0
    assert len(at.get("file_uploader")) == 1

    # 2. Bundled OOD sample -> single clean alert, unambiguous return-to-sample and upload actions, no duplicate library/header upload buttons.
    at.button(key="rail_open_ood").click().run()
    assert not at.exception
    html_bundled = _all_html_text(at)
    assert html_bundled.count('role="alert"') == 1
    assert html_bundled.count(EXPECTED_OOD_MSG) == 1
    assert "tạm giữ OOD" not in html_bundled
    assert "Tạm giữ kết quả sàng lọc" not in html_bundled
    bundled_keys = {str(btn.key) for btn in at.button}
    assert "ood_back_to_cases_btn" in bundled_keys
    assert "ood_pick_upload_btn" in bundled_keys
    assert "top_btn_upload" not in bundled_keys
    assert "ood_pick_library_btn" not in bundled_keys
    assert "rail_open_full_lib" not in bundled_keys

    at.button(key="ood_back_to_cases_btn").click().run()
    assert not at.exception
    assert at.session_state["input_mode"] == "case"
    assert at.session_state["selected_case_id"] == "case_02_mel_borderline_rescued"

    # 3. Usable upload path when no sample cases exist.
    for key in ("case_01", "case_02", "case_03"):
        ui_stubs.paths[key].unlink()
    at_empty = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert at_empty.session_state["input_mode"] == "upload"
    at_empty.get("file_uploader")[0].upload('unsafe"name<script>_1234567890_1234567890.png', _make_png_bytes()).run()
    at_empty.form_submit_button[0].click().run()
    assert not at_empty.exception
    html_empty = _all_html_text(at_empty)
    assert "<script>" not in html_empty
    assert "&lt;script&gt;" in html_empty
    empty_keys = {str(btn.key) for btn in at_empty.button}
    assert "ood_pick_upload_btn" in empty_keys
    assert "ctx_remove_upload" not in empty_keys


def test_ui_viewer_strip_and_theme_static_contracts() -> None:
    viewer_html = (PROJECT_ROOT / "app" / "components" / "dermoscopy_viewer" / "viewer.html").read_text(
        encoding="utf-8"
    )
    viewer_css = (PROJECT_ROOT / "app" / "components" / "dermoscopy_viewer" / "viewer.css").read_text(encoding="utf-8")
    viewer_js = (PROJECT_ROOT / "app" / "components" / "dermoscopy_viewer" / "viewer.js").read_text(encoding="utf-8")
    strip_html = (PROJECT_ROOT / "app" / "components" / "case_strip" / "strip.html").read_text(encoding="utf-8")
    strip_css = (PROJECT_ROOT / "app" / "components" / "case_strip" / "strip.css").read_text(encoding="utf-8")
    strip_js = (PROJECT_ROOT / "app" / "components" / "case_strip" / "strip.js").read_text(encoding="utf-8")
    lib_html = (PROJECT_ROOT / "app" / "components" / "case_library" / "library.html").read_text(encoding="utf-8")
    lib_css = (PROJECT_ROOT / "app" / "components" / "case_library" / "library.css").read_text(encoding="utf-8")
    lib_js = (PROJECT_ROOT / "app" / "components" / "case_library" / "library.js").read_text(encoding="utf-8")
    app_py = APP_PATH.read_text(encoding="utf-8")
    styles_py = (PROJECT_ROOT / "app" / "ui" / "styles.py").read_text(encoding="utf-8")
    app_sources = "\n".join(p.read_text(encoding="utf-8") for p in sorted((PROJECT_ROOT / "app").rglob("*.py")))
    theme_toml = (PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")

    # Single keyboard-accessible drag divider without redundant second visible range slider.
    assert 'type="range"' not in viewer_html
    assert 'role="slider"' in viewer_html
    assert 'class="dv-media-frame"' in viewer_html
    # Layer labels stay outside the lesion viewport.
    assert viewer_html.index("dv-layer-bar") < viewer_html.index("dv-viewport")
    # Obsolete OOD banner and jargon removed from viewer component and all app modules.
    assert "dv-ood-banner" not in viewer_html
    assert "dv-ood-banner" not in viewer_css
    assert "oodBannerText" not in viewer_js
    assert "tạm giữ OOD" not in viewer_js
    assert "oodBannerText" not in app_sources
    assert "tạm giữ OOD" not in app_sources

    # Thumbnail strip preserves native button semantics inside a labeled group without duplicate library button.
    assert 'role="group"' in strip_html
    assert 'role="list"' not in strip_html
    assert 'role="listitem"' not in strip_html
    assert 'role", "listitem"' not in strip_js
    assert "cs-lib-btn" not in strip_html
    assert "Mở thư viện đầy đủ" not in strip_html
    assert "event_id" in strip_js
    assert "scrollNonce" in strip_js
    assert "prefers-reduced-motion: reduce" in strip_js

    # Library CCv2 grid provides whole-tile buttons, 5-column desktop + responsive mobile grid, active teal check + aria-current.
    assert 'role="group"' in lib_html
    assert "repeat(5, minmax(0, 1fr))" in lib_css
    assert "repeat(2, minmax(0, 1fr))" in lib_css
    assert "aria-current" in lib_js
    assert 'createElement("button")' in lib_js
    assert "event_id" in lib_js

    # Centered workstation shell and single replaceable st.empty() slot (no full-width st.skeleton jump).
    assert ".st-key-workstation_shell" in styles_py
    assert "max-width: 1200px" in styles_py
    assert "workspace_slot = st.empty()" in app_py
    assert "_open_loading_slot" not in app_sources

    # Motion and focus hygiene across custom component stylesheets.
    for css_text in (viewer_css, strip_css, lib_css):
        assert "transition: all" not in css_text.lower()
        assert "prefers-reduced-motion: reduce" in css_text
        assert ":focus-visible" in css_text

    # Pure white canvas, single petrol-teal accent, and zero external font CDN links.
    assert 'backgroundColor = "#FFFFFF"' in theme_toml
    assert 'primaryColor = "#0F6B66"' in theme_toml
    assert "fonts.googleapis.com" not in theme_toml
    assert "https://" not in theme_toml


@pytest.mark.parametrize(
    ("ood_available", "expected_honest_snippet"),
    [
        (False, "Chưa nạp bộ kiểm định OOD"),
        (True, "không gắn cờ tự động"),
    ],
)
def test_ui_bundled_ood_sample_always_holds_and_recovers_to_upload_without_curated_cases(
    ui_stubs: SimpleNamespace,
    ood_available: bool,
    expected_honest_snippet: str,
) -> None:
    # Remove only the three temporary curated fixture images so upload is the sole non-OOD exit.
    for key in ("case_01", "case_02", "case_03"):
        ui_stubs.paths[key].unlink()

    ui_stubs.predict_fn = lambda *args, **kwargs: _build_prediction(
        refer_recommended=True,
        p_refer=0.91,
        predicted_class="MEL",
        is_ood=False,
        ood_available=ood_available,
        heatmap_kind="center_only",
        use_tta=bool(kwargs.get("use_tta", True)),
        used_mini_unet=bool(kwargs.get("use_mini_unet_roi", False)),
    )

    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    assert at.session_state["input_mode"] == "upload"
    assert len(at.get("file_uploader")) == 1

    at.button(key="rail_open_ood").click().run()
    assert not at.exception
    assert at.session_state["input_mode"] == "ood"
    _assert_disclaimer_once_right_after_title_bar(at)

    html_ood = _all_html_text(at)
    assert html_ood.count('role="alert"') == 1
    assert expected_honest_snippet in html_ood
    assert EXPECTED_OOD_MSG not in html_ood
    assert "Khuyến nghị chuyển khám chuyên khoa" not in html_ood
    assert "Dưới ngưỡng khuyến nghị chuyển khám" not in html_ood
    assert "Top 3 chẩn đoán khả dĩ" not in html_ood
    assert "91,00%" not in html_ood
    assert "91.00%" not in html_ood
    # Main viewer stays in OOD hold mode without leaking Grad-CAM controls or notes.
    assert "Khung xem ảnh soi da (chế độ dự phòng)" not in html_ood
    assert "tỷ lệ tín hiệu dải viền 15%" not in html_ood

    # Original prediction object must remain unmodified.
    cached_preds = list(at.session_state["prediction_cache"].values())
    assert len(cached_preds) == 1
    if ood_available:
        assert cached_preds[0].ood is not None
        assert cached_preds[0].ood.is_ood is False
    else:
        assert cached_preds[0].ood is None

    # No duplicate upload trigger on success; opt-in toggle stays off until clicked.
    btn_keys = {str(btn.key) for btn in at.button}
    assert "ood_pick_upload_btn" in btn_keys
    assert "top_btn_upload" not in btn_keys
    assert "ood_back_to_cases_btn" not in btn_keys

    optin_toggle = next(t for t in at.toggle if str(t.key).startswith("ood_optin_tech_"))
    assert optin_toggle.value is False
    optin_toggle.set_value(True).run()
    assert not at.exception
    assert len(ui_stubs.call_log) == 1
    html_optin = _all_html_text(at)
    assert "Chỉ số OOD" in html_optin
    if not ood_available:
        assert "Chưa nạp bộ kiểm định OOD" in html_optin

    # Real click returns cleanly to upload workspace with file_uploader visible.
    at.button(key="ood_pick_upload_btn").click().run()
    assert not at.exception
    assert at.session_state["input_mode"] == "upload"
    assert len(at.get("file_uploader")) == 1


def test_ui_bundled_ood_error_branches_preserve_upload_recovery_and_retry_without_curated_cases(
    ui_stubs: SimpleNamespace,
) -> None:
    for key in ("case_01", "case_02", "case_03"):
        ui_stubs.paths[key].unlink()

    # 1. Inference failure on bundled OOD keeps retry and direct return to upload.
    infer_state = {"fail": True}

    def _flaky_ood_predict(*args: Any, **kwargs: Any) -> Any:
        if infer_state["fail"]:
            raise RuntimeError("injected_ood_infer_error_xyz")
        return _build_prediction(
            refer_recommended=True,
            p_refer=0.91,
            predicted_class="MEL",
            is_ood=False,
            ood_available=False,
        )

    ui_stubs.predict_fn = _flaky_ood_predict
    at_inf = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    at_inf.button(key="rail_open_ood").click().run()
    assert not at_inf.exception
    assert len(at_inf.error) == 1
    assert "injected_ood_infer_error_xyz" in at_inf.error[0].value
    assert "Khuyến nghị chuyển khám chuyên khoa" not in _all_html_text(at_inf)
    inf_btn_keys = {str(btn.key) for btn in at_inf.button}
    assert any(k.startswith("retry_infer_") for k in inf_btn_keys)
    assert "ood_pick_upload_btn" in inf_btn_keys
    assert "top_btn_upload" not in inf_btn_keys

    # Retry succeeds and enters honest OOD hold.
    infer_state["fail"] = False
    retry_btn = next(btn for btn in at_inf.button if str(btn.key).startswith("retry_infer_"))
    retry_btn.click().run()
    assert not at_inf.exception
    assert not at_inf.error
    assert "Khuyến nghị chuyển khám chuyên khoa" not in _all_html_text(at_inf)

    # Return to upload works directly from inference error state too.
    at_inf2 = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    infer_state["fail"] = True
    at_inf2.button(key="rail_open_ood").click().run()
    assert len(at_inf2.error) == 1
    at_inf2.button(key="ood_pick_upload_btn").click().run()
    assert not at_inf2.exception
    assert at_inf2.session_state["input_mode"] == "upload"
    assert len(at_inf2.get("file_uploader")) == 1

    # 2. Sample read failure on bundled OOD keeps retry and direct return to upload.
    read_state = {"fail": True}

    def _flaky_ood_read(src: Any) -> np.ndarray:
        if read_state["fail"] and isinstance(src, Path) and src.name == "ood.png":
            raise OSError("internal/ood_secret_path.png unreadable")
        return np.full((64, 64, 3), 120, dtype=np.uint8)

    infer_state["fail"] = False
    ui_stubs.load_rgb_override = _flaky_ood_read
    at_read = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    at_read.button(key="rail_open_ood").click().run()
    assert not at_read.exception
    assert len(at_read.error) == 1
    assert "Không thể đọc tệp ảnh mẫu ngoài phân phối (OOD)." in at_read.error[0].value
    assert "ood_secret_path" not in at_read.error[0].value
    read_btn_keys = {str(btn.key) for btn in at_read.button}
    assert "ood_retry_read_btn" in read_btn_keys
    assert "ood_pick_upload_btn" in read_btn_keys
    assert "top_btn_upload" not in read_btn_keys

    # Retry read recovers once the image becomes readable.
    read_state["fail"] = False
    at_read.button(key="ood_retry_read_btn").click().run()
    assert not at_read.exception
    assert not at_read.error
    assert "Khuyến nghị chuyển khám chuyên khoa" not in _all_html_text(at_read)

    # Return to upload works directly from read error state too.
    read_state["fail"] = True
    at_read2 = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    at_read2.button(key="rail_open_ood").click().run()
    assert len(at_read2.error) == 1
    at_read2.button(key="ood_pick_upload_btn").click().run()
    assert not at_read2.exception
    assert at_read2.session_state["input_mode"] == "upload"
    assert len(at_read2.get("file_uploader")) == 1


def test_ui_ood_detail_viewer_updates_on_settings_change_and_reuses_cache_on_reopen(
    ui_stubs: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.components.case_library as library_mod
    import app.components.case_strip as strip_mod
    import app.components.dermoscopy_viewer as viewer_mod

    ui_stubs.ccv2_enabled = True
    nv_overlay = np.full((64, 64, 3), (35, 95, 215), dtype=np.uint8)
    mel_overlay = np.full((64, 64, 3), (225, 45, 45), dtype=np.uint8)
    roi_effective = np.full((64, 64, 3), (175, 130, 105), dtype=np.uint8)

    def _predict_ood_configurable(*args: Any, **kwargs: Any) -> Any:
        gc_idx = kwargs.get("gradcam_target_class")
        use_roi = bool(kwargs.get("use_mini_unet_roi", False))
        target_name = EXPECTED_CLASS_NAMES[gc_idx] if isinstance(gc_idx, int) else "NV"
        pred = _build_prediction(
            refer_recommended=True,
            p_refer=0.91,
            predicted_class="NV",
            is_ood=True,
            used_mini_unet=use_roi,
            roi_used_fallback=False,
            use_tta=bool(kwargs.get("use_tta", True)),
        )
        pred.gradcam = SimpleNamespace(
            heatmap=_build_heatmap("center_only"),
            overlay_rgb=mel_overlay if target_name == "MEL" else nv_overlay,
            target_class_name=target_name,
            target_layer_name="backbone.stages[-1].blocks[-1]",
            border_focus_ratio=0.10,
        )
        if use_roi:
            pred.effective_rgb = roi_effective
        return pred

    ui_stubs.predict_fn = _predict_ood_configurable

    encode_calls: list[tuple[int, int, int]] = []
    mounted_calls: list[tuple[str, dict[str, Any]]] = []

    def _spy_encode(image_rgb: Any, *, max_edge: int = 1024) -> str:
        arr = np.asarray(image_rgb, dtype=np.uint8)
        rgb_tag = (int(arr[0, 0, 0]), int(arr[0, 0, 1]), int(arr[0, 0, 2]))
        encode_calls.append(rgb_tag)
        return f"data:image/png;base64,rgb_{rgb_tag[0]}_{rgb_tag[1]}_{rgb_tag[2]}"

    def _spy_mount_viewer(payload: dict[str, Any], *, key: str) -> bool:
        mounted_calls.append((key, dict(payload)))
        return True

    def _spy_mount_strip(payload: dict[str, Any], *, key: str, on_select_change: Any = None) -> dict[str, Any]:
        return {"key": key, "n_cases": len(payload["cases"])}

    def _spy_mount_library(payload: dict[str, Any], *, key: str, on_select_change: Any = None) -> dict[str, Any]:
        return {"key": key, "n_cases": len(payload["cases"])}

    monkeypatch.setattr(viewer_mod, "encode_rgb_to_data_uri", _spy_encode)
    monkeypatch.setattr(viewer_mod, "mount_dermoscopy_viewer", _spy_mount_viewer)
    monkeypatch.setattr(strip_mod, "mount_case_strip", _spy_mount_strip)
    monkeypatch.setattr(library_mod, "mount_case_library", _spy_mount_library)

    # Initial load with is_ood=True mounts only main viewer in OOD hold without leaking Grad-CAM/ROI.
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    assert len(ui_stubs.call_log) == 1
    assert not any(k.startswith("ccv2_viewer_ood_raw_") for k, _ in mounted_calls)
    main_initial = next(p for k, p in reversed(mounted_calls) if k.startswith("ccv2_viewer_main_"))
    assert main_initial["oodHold"] is True
    assert main_initial["gradcamSrc"] is None
    assert main_initial["hasRoi"] is False

    # Open OOD technical details on the same sample: initial NV overlay, no ROI.
    optin_toggle = next(t for t in at.toggle if str(t.key).startswith("ood_optin_tech_"))
    optin_toggle.set_value(True).run()
    assert not at.exception
    assert len(ui_stubs.call_log) == 1
    detail_nv = next(p for k, p in reversed(mounted_calls) if k.startswith("ccv2_viewer_ood_raw_"))
    assert detail_nv["oodHold"] is False
    assert detail_nv["targetClass"] == "NV"
    assert detail_nv["gradcamSrc"] == "data:image/png;base64,rgb_35_95_215"
    assert detail_nv["hasRoi"] is False
    assert detail_nv["instanceId"] != main_initial["instanceId"]

    # Switch Grad-CAM target from NV to MEL and enable Mini U-Net ROI, then apply.
    at.button(key="top_btn_settings").click().run()
    at.selectbox(key="form_gradcam_target").select("MEL (U hắc tố ác tính)")
    at.toggle(key="form_use_roi").set_value(True)
    at.form_submit_button[0].click().run()
    assert not at.exception
    assert len(ui_stubs.call_log) == 2
    assert ui_stubs.call_log[-1]["gradcam_target_class"] == 0
    assert ui_stubs.call_log[-1]["use_mini_unet_roi"] is True

    # Opt-in toggle stays enabled on the same image; main viewer still does not leak Grad-CAM/ROI.
    optin_after_apply = next(t for t in at.toggle if str(t.key).startswith("ood_optin_tech_"))
    assert optin_after_apply.value is True

    main_after = next(p for k, p in reversed(mounted_calls) if k.startswith("ccv2_viewer_main_"))
    assert main_after["oodHold"] is True
    assert main_after["gradcamSrc"] is None
    assert main_after["hasRoi"] is False

    detail_mel = next(p for k, p in reversed(mounted_calls) if k.startswith("ccv2_viewer_ood_raw_"))
    assert detail_mel["oodHold"] is False
    assert detail_mel["targetClass"] == "MEL"
    assert detail_mel["gradcamSrc"] == "data:image/png;base64,rgb_225_45_45"
    assert detail_mel["gradcamSrc"] != detail_nv["gradcamSrc"]
    assert detail_mel["hasRoi"] is True
    assert detail_mel["roiContourSrc"] is not None
    assert detail_mel["roiEffectiveSrc"] == "data:image/png;base64,rgb_175_130_105"
    assert detail_mel["instanceId"] != detail_nv["instanceId"]
    assert detail_mel["instanceId"] != main_after["instanceId"]

    # Closing and reopening OOD technical details must reuse cached prediction & viewer payload.
    encodes_before_toggle = len(encode_calls)
    optin_after_apply.set_value(False).run()
    assert not at.exception
    assert len(ui_stubs.call_log) == 2
    assert len(encode_calls) == encodes_before_toggle

    optin_reopen = next(t for t in at.toggle if str(t.key).startswith("ood_optin_tech_"))
    optin_reopen.set_value(True).run()
    assert not at.exception
    assert len(ui_stubs.call_log) == 2
    assert len(encode_calls) == encodes_before_toggle

    detail_reopened = next(p for k, p in reversed(mounted_calls) if k.startswith("ccv2_viewer_ood_raw_"))
    assert detail_reopened["targetClass"] == "MEL"
    assert detail_reopened["gradcamSrc"] == "data:image/png;base64,rgb_225_45_45"
    assert detail_reopened["hasRoi"] is True
    assert detail_reopened["instanceId"] == detail_mel["instanceId"]

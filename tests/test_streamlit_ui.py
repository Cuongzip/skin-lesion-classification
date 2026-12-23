"""AppTest regression suite for Streamlit 1.51+ compatibility, Grad-CAM wording, and disclaimer ordering."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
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


def _build_sample_cases_payload(image_path: str) -> dict[str, Any]:
    return {
        "n_cases": 1,
        "cases": [
            {
                "case_id": "case_01_mel_typical_tp",
                "image": "ISIC_0000001",
                "cluster_id": "TEST_CLUSTER_1",
                "image_path": image_path,
                "true_label": "MEL",
                "title_vi": "Ca kiểm thử MEL",
                "clinical_note_vi": "Ghi chú tham chiếu với ngưỡng tau* = 0.320.",
                "metadata": {"age_approx": 55.0, "sex": "male", "anatom_site_general": "anterior torso"},
                "expected_prediction": {"pred_label": "MEL", "s_refer": 0.90, "refer_recommended": True},
            }
        ],
    }


def _build_bundle() -> SimpleNamespace:
    return SimpleNamespace(
        model_id="ui_test_bundle",
        classifiers=(object(),),
        metadata_preprocessor=SimpleNamespace(age_median_=50.0),
        temperature=0.974349,
        tau_star=0.32,
        min_sensitivity_target=0.90,
        default_use_tta=True,
        device="cpu",
        mini_unet=object(),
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
    p_refer: float = 0.88,
    heatmap_kind: str = "center_only",
    border_focus_ratio: float = 0.0,
    is_ood: bool = False,
    used_mini_unet: bool = False,
) -> SimpleNamespace:
    if refer_recommended:
        probs = np.array([0.80, 0.05, 0.05, 0.02, 0.03, 0.02, 0.02, 0.01], dtype=np.float32)
        top3 = (("MEL", 0.80), ("NV", 0.05), ("BCC", 0.05))
        target_cls = "MEL"
    else:
        probs = np.array([0.02, 0.88, 0.01, 0.01, 0.04, 0.01, 0.02, 0.01], dtype=np.float32)
        top3 = (("NV", 0.88), ("BKL", 0.04), ("MEL", 0.02))
        target_cls = "NV"

    rgb = np.full((224, 224, 3), 120, dtype=np.uint8)
    ood = SimpleNamespace(
        is_ood=is_ood,
        is_high_uncertainty=False,
        warning_message=EXPECTED_OOD_MSG if is_ood else None,
        cosine_distance=0.85 if is_ood else 0.12,
        cosine_threshold=0.50,
        maha_distance=40.0 if is_ood else 8.0,
        maha_threshold=20.0,
        normalized_entropy=0.45,
        entropy_threshold=0.78,
        nearest_class_name=target_cls,
    )
    roi_mask = np.zeros((224, 224), dtype=np.uint8)
    if used_mini_unet:
        roi_mask[56:168, 56:168] = 1

    return SimpleNamespace(
        input_rgb=rgb,
        effective_rgb=rgb,
        calibrated_probs=probs,
        top3=top3,
        predicted_class=target_cls,
        p_refer=p_refer,
        tau_star=0.32,
        refer_recommended=refer_recommended,
        temperature=0.974349,
        use_tta=True,
        gradcam=SimpleNamespace(
            heatmap=_build_heatmap(heatmap_kind),
            overlay_rgb=rgb,
            target_class_name=target_cls,
            target_layer_name="backbone.layer4[-1]",
            border_focus_ratio=border_focus_ratio,
        ),
        ood=ood,
        used_mini_unet=used_mini_unet,
        roi_result=_FakeRoiResult() if used_mini_unet else None,
        roi_mask=roi_mask if used_mini_unet else None,
        metadata_used={"age_approx": 55.0, "sex": "male", "anatom_site_general": "anterior torso"},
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
    # Use at.get("html") because Streamlit 1.51.0 exposes st.html nodes as UnknownElement without at.html.
    return "\n".join(_node_text(el) for el in at.get("html"))


def _assert_disclaimer_once_right_after_title(at: AppTest) -> None:
    # Check count across every rendered text-bearing element so duplicates cannot hide outside st.html.
    all_html = _all_html_text(at)
    assert all_html.count(EXPECTED_DISCLAIMER_VI) == 1
    assert sum(_node_text(el).count(EXPECTED_DISCLAIMER_VI) for el in at.markdown) == 0
    assert sum(_node_text(el).count(EXPECTED_DISCLAIMER_VI) for el in at.caption) == 0
    assert sum(_node_text(el).count(EXPECTED_DISCLAIMER_VI) for el in at.warning) == 0
    assert sum(_node_text(el).count(EXPECTED_DISCLAIMER_VI) for el in at.error) == 0

    main_children = list(at.main.children.values())
    title_idx: int | None = None
    disclaimer_idx: int | None = None
    for idx, child in enumerate(main_children):
        child_type = getattr(child, "type", "")
        text = _node_text(child)
        if child_type == "title" and "Sàng lọc tổn thương da từ ảnh soi da" in text:
            title_idx = idx
        elif child_type == "html" and EXPECTED_DISCLAIMER_VI in text:
            disclaimer_idx = idx

    assert title_idx is not None, "Expected st.title in main container."
    assert disclaimer_idx is not None, "Expected clinical disclaimer st.html in main container."
    assert disclaimer_idx == title_idx + 1, (
        f"Expected disclaimer immediately after title ({title_idx}), got index {disclaimer_idx}."
    )

    for idx in range(disclaimer_idx + 1, len(main_children)):
        child_text = _node_text(main_children[idx])
        assert EXPECTED_DISCLAIMER_VI not in child_text


@pytest.fixture()
def ui_stubs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    st.cache_resource.clear()
    st.cache_data.clear()

    dummy_image = tmp_path / "dummy_case.png"
    dummy_image.write_bytes(b"stub")
    case_path = dummy_image

    state = SimpleNamespace(
        bundle_fn=lambda: _build_bundle(),
        predict_fn=lambda *args, **kwargs: _build_prediction(),
        cases_fn=lambda: _build_sample_cases_payload(str(case_path)),
    )

    def _load_bundle() -> Any:
        return state.bundle_fn()

    def _predict(*args: Any, **kwargs: Any) -> Any:
        return state.predict_fn(*args, **kwargs)

    def _load_cases() -> Any:
        return state.cases_fn()

    def _resolve_path(case_entry: dict[str, Any]) -> Path:
        return Path(case_entry["image_path"])

    try:
        import src.app_inference as real_inf
    except ModuleNotFoundError as exc:
        root_pkg = (exc.name or "").split(".", maxsplit=1)[0]
        if root_pkg not in _OPTIONAL_ML_MODULES:
            raise
        # Minimal UI-only environments (e.g. Streamlit 1.51.0) omit ML deps; stub only src.* domain modules.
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
        src_inf.DEFAULT_OOD_SAMPLE_IMAGE_PATH = dummy_image  # type: ignore[attr-defined]
        src_inf.SEX_DISPLAY_TO_VALUE = EXPECTED_SEX_MAP  # type: ignore[attr-defined]
        src_inf.SITE_DISPLAY_TO_VALUE = EXPECTED_SITE_MAP  # type: ignore[attr-defined]
        src_inf.LoadedScreeningBundle = object  # type: ignore[attr-defined]
        src_inf.ScreeningPrediction = object  # type: ignore[attr-defined]
        src_inf.build_probability_bar_figure = _stub_probability_bar_figure  # type: ignore[attr-defined]
        src_inf.draw_mask_contour_overlay = lambda img, _mask: img  # type: ignore[attr-defined]
        src_inf.load_rgb_image = lambda _src: np.full((224, 224, 3), 120, dtype=np.uint8)  # type: ignore[attr-defined]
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
        monkeypatch.setattr(real_inf, "load_rgb_image", lambda _src: np.full((224, 224, 3), 120, dtype=np.uint8))
        monkeypatch.setattr(real_inf, "predict_single_image", _predict)
        monkeypatch.setattr(real_inf, "resolve_sample_case_image_path", _resolve_path)
        monkeypatch.setattr(real_inf, "draw_mask_contour_overlay", lambda img, _mask: img)

    try:
        yield state
    finally:
        st.cache_resource.clear()
        st.cache_data.clear()


def test_ui_normal_case_positive_gradcam_zero_border_avoids_lesion_claim(ui_stubs: SimpleNamespace) -> None:
    ui_stubs.predict_fn = lambda *args, **kwargs: _build_prediction(
        refer_recommended=True,
        p_refer=0.88,
        heatmap_kind="center_only",
        border_focus_ratio=0.0,
        is_ood=False,
    )

    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    assert not at.error
    _assert_disclaimer_once_right_after_title(at)

    html_joined = _all_html_text(at)
    assert "Khuyến nghị chuyển khám chuyên khoa" in html_joined
    assert "Tỷ lệ tín hiệu Grad-CAM ở dải viền 15%:" in html_joined
    assert "0.0%" in html_joined
    assert "tập trung trong vùng tổn thương" not in html_joined
    assert "không có tín hiệu dương" not in html_joined
    assert "Cảnh báo chú ý vùng viền" not in html_joined
    assert len(at.table) == 1

    if callable(getattr(st, "echarts_chart", None)):
        assert len(at.echarts_chart) == 1
    else:
        # On Streamlit 1.51.0, st.pyplot is stored as an ImageList ("imgs") node alongside the 2 dermoscopy images.
        assert len(at.get("imgs")) == 3


@pytest.mark.parametrize("heatmap_kind", ["zero", "negative"])
def test_ui_normal_case_empty_gradcam_reports_no_signal(ui_stubs: SimpleNamespace, heatmap_kind: str) -> None:
    ui_stubs.predict_fn = lambda *args, **kwargs: _build_prediction(
        refer_recommended=False,
        p_refer=0.05,
        heatmap_kind=heatmap_kind,
        border_focus_ratio=0.0,
        is_ood=False,
    )

    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    assert not at.error
    _assert_disclaimer_once_right_after_title(at)

    html_joined = _all_html_text(at)
    assert "Dưới ngưỡng khuyến nghị chuyển khám" in html_joined
    assert "Bản đồ Grad-CAM không có tín hiệu dương; không tính tỷ lệ chú ý vùng viền." in html_joined
    assert "tập trung trong vùng tổn thương" not in html_joined
    assert "Tỷ lệ tín hiệu Grad-CAM ở dải viền 15%:" not in html_joined
    assert "Cảnh báo chú ý vùng viền" not in html_joined


def test_ui_high_border_focus_warning_and_roi_view_switch(ui_stubs: SimpleNamespace) -> None:
    ui_stubs.predict_fn = lambda *args, **kwargs: _build_prediction(
        refer_recommended=True,
        p_refer=0.88,
        heatmap_kind="border_only",
        border_focus_ratio=1.0,
        is_ood=False,
        used_mini_unet=True,
    )

    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    assert not at.error
    _assert_disclaimer_once_right_after_title(at)

    html_joined = _all_html_text(at)
    assert "Cảnh báo chú ý vùng viền" in html_joined
    assert "100.0%" in html_joined
    assert "tỷ lệ tín hiệu Grad-CAM ở dải viền 15% cao" in html_joined
    assert "tập trung trong vùng tổn thương" not in html_joined
    assert "không có tín hiệu dương" not in html_joined

    if hasattr(at, "segmented_control"):
        view_ctrl = at.segmented_control(key="optical_view_mode_main")
        option_labels = list(view_ctrl.options)
        assert "ROI" in option_labels
        view_ctrl.set_value("ROI").run()
    else:
        # Streamlit 1.51.0 AppTest ButtonGroup.indices assumes list values even for single-select segmented_control.
        for bg in at.get("button_group"):
            if isinstance(bg.value, str):
                bg.set_value([bg.value])
        view_ctrl = next(el for el in at.get("button_group") if el.key == "optical_view_mode_main")
        option_labels = [str(getattr(opt, "content", opt)) for opt in view_ctrl.options]
        assert "ROI" in option_labels
        view_ctrl.set_value(["ROI"]).run()
    assert not at.exception
    assert not at.error
    assert "Viền phân đoạn Mini U-Net" in _all_html_text(at)


def test_ui_ood_case_suppresses_verdict_and_reports_empty_gradcam(ui_stubs: SimpleNamespace) -> None:
    ui_stubs.predict_fn = lambda *args, **kwargs: _build_prediction(
        refer_recommended=True,
        p_refer=0.90,
        heatmap_kind="zero",
        border_focus_ratio=0.0,
        is_ood=True,
    )

    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    assert not at.error
    _assert_disclaimer_once_right_after_title(at)

    html_joined = _all_html_text(at)
    assert EXPECTED_OOD_MSG in html_joined
    assert "Khuyến nghị chuyển khám chuyên khoa" not in html_joined
    assert "Dưới ngưỡng khuyến nghị chuyển khám" not in html_joined
    assert "Bản đồ Grad-CAM không có tín hiệu dương; không tính tỷ lệ chú ý vùng viền." in html_joined
    assert "tập trung trong vùng tổn thương" not in html_joined
    assert "Tỷ lệ tín hiệu Grad-CAM ở dải viền 15%:" not in html_joined


def test_ui_ood_case_positive_gradcam_zero_border_describes_ratio_only(ui_stubs: SimpleNamespace) -> None:
    ui_stubs.predict_fn = lambda *args, **kwargs: _build_prediction(
        refer_recommended=True,
        p_refer=0.90,
        heatmap_kind="center_only",
        border_focus_ratio=0.0,
        is_ood=True,
    )

    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    assert not at.error
    _assert_disclaimer_once_right_after_title(at)

    html_joined = _all_html_text(at)
    assert EXPECTED_OOD_MSG in html_joined
    assert "Khuyến nghị chuyển khám chuyên khoa" not in html_joined
    assert "Tỷ lệ tín hiệu Grad-CAM ở dải viền 15%:" in html_joined
    assert "0.0%" in html_joined
    assert "tập trung trong vùng tổn thương" not in html_joined
    assert "không có tín hiệu dương" not in html_joined


def test_ui_predict_error_keeps_disclaimer_once_and_surfaces_exact_exception(ui_stubs: SimpleNamespace) -> None:
    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("injected_inference_failure_xyz")

    ui_stubs.predict_fn = _boom

    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert len(at.exception) == 1
    assert at.exception[0].proto.type == "RuntimeError"
    assert "injected_inference_failure_xyz" in at.exception[0].value
    _assert_disclaimer_once_right_after_title(at)


def test_ui_bundle_load_error_keeps_disclaimer_once_and_surfaces_exact_error(ui_stubs: SimpleNamespace) -> None:
    def _boom() -> Any:
        raise RuntimeError("injected_bundle_load_failure_xyz")

    ui_stubs.bundle_fn = _boom

    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    assert len(at.error) == 1
    assert "injected_bundle_load_failure_xyz" in at.error[0].value
    _assert_disclaimer_once_right_after_title(at)


def test_ui_empty_upload_mode_keeps_disclaimer_once(ui_stubs: SimpleNamespace) -> None:
    def _missing_cases() -> Any:
        raise FileNotFoundError("no sample cases")

    ui_stubs.cases_fn = _missing_cases

    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    assert not at.error
    assert len(at.get("file_uploader")) == 1
    _assert_disclaimer_once_right_after_title(at)

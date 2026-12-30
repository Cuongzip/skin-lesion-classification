"""Unit and behavioral regression tests for modular Streamlit app submodules."""

from __future__ import annotations

import io
import struct
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import streamlit as st
from PIL import Image

from app.state import (
    DEFAULT_CURATED_CASE_ID,
    MAX_UPLOAD_CACHE_ENTRIES,
    clear_upload_and_return_to_case,
    compute_and_cache_prediction,
    ensure_session_defaults,
    extract_case_reference_metadata,
    format_age_vi,
    format_inline_metadata,
    format_metadata_value_vi,
    lookup_cached_prediction,
    purge_upload_cache,
    resolve_case_metadata,
    switch_to_case,
    switch_to_ood,
    switch_to_upload,
    validate_canonical_meta,
)
from app.ui.inputs import validate_and_decode_upload
from app.ui.styles import (
    SEX_CLEAN_LABELS,
    SITE_CLEAN_LABELS,
    build_pending_context_html,
    build_pending_workspace_html,
    fmt_pp_delta,
    fmt_vi_decimal,
    fmt_vi_pct,
    format_short_filename,
    neutral_case_label,
    normalize_tau_text,
)
from app.ui.viewer import has_gradcam_signal, has_valid_roi


def _make_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (32, 32)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(120, 95, 85)).save(buf, format=fmt)
    return buf.getvalue()


def _make_png_header(width: int, height: int) -> bytes:
    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IEND", b"")


def _reset_session_state(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    fake_state: dict[str, Any] = {}
    monkeypatch.setattr(st, "session_state", fake_state)
    return fake_state


def test_styles_formatting_and_filename_helpers() -> None:
    assert fmt_vi_decimal(0.974349, 3) == "0,974"
    assert fmt_vi_pct(0.323234, 2) == "32,32%"
    assert fmt_pp_delta(0.0) == "0,00 điểm phần trăm"
    assert fmt_pp_delta(0.002) == "dưới 0,01 điểm phần trăm"
    assert fmt_pp_delta(-0.004) == "dưới 0,01 điểm phần trăm"
    assert fmt_pp_delta(12.34) == "12,34 điểm phần trăm"
    assert normalize_tau_text("ngưỡng tau* = 0.323") == "ngưỡng τ* = 0.323"
    assert neutral_case_label(2) == "Ca 02"

    # Strip path segments and preserve extension while shortening long names.
    assert format_short_filename("dir/sub/lesion.jpg") == "lesion.jpg"
    short = format_short_filename("e8c09e3c-8992-461d-97a3-aa3503fe61b3_extra.jpeg", max_len=24)
    assert len(short) <= 24
    assert short.endswith(".jpeg")
    assert "…" in short
    assert len(format_short_filename("a" * 40, max_len=16)) <= 16


def test_validate_and_decode_upload_guards_format_dimensions_and_pixels() -> None:
    with pytest.raises(ValueError, match="JPEG"):
        validate_and_decode_upload("lesion.gif", _make_image_bytes("PNG"))

    with pytest.raises(ValueError, match="rỗng"):
        validate_and_decode_upload("lesion.png", b"")

    # Reject a BMP payload disguised with a .png suffix.
    with pytest.raises(ValueError, match="Định dạng nội dung"):
        validate_and_decode_upload("spoofed.png", _make_image_bytes("BMP"))

    with pytest.raises(ValueError, match="24 MP"):
        validate_and_decode_upload("huge.png", _make_png_header(6000, 5000))

    with pytest.raises(ValueError, match="quá nhỏ"):
        validate_and_decode_upload("tiny.png", _make_image_bytes("PNG", size=(8, 8)))

    rgb_png = validate_and_decode_upload("valid.png", _make_image_bytes("PNG", size=(32, 24)))
    assert rgb_png.shape == (24, 32, 3) and rgb_png.dtype == np.uint8

    rgb_jpg = validate_and_decode_upload("valid.JPG", _make_image_bytes("JPEG", size=(24, 24)))
    assert rgb_jpg.shape == (24, 24, 3) and rgb_jpg.dtype == np.uint8


def test_metadata_formatting_and_case_override_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    state = _reset_session_state(monkeypatch)
    state["case_metadata_overrides"] = {}

    assert validate_canonical_meta("male", SEX_CLEAN_LABELS) == "male"
    assert validate_canonical_meta("invalid_sex", SEX_CLEAN_LABELS) is None
    assert format_metadata_value_vi("unknown", SITE_CLEAN_LABELS) == "Không rõ"
    assert format_metadata_value_vi("head/neck", SITE_CLEAN_LABELS) == "Đầu và cổ"
    assert format_age_vi(None, median_age=50.0) == "Không rõ (trung vị 50 tuổi)"
    assert format_age_vi(65.0) == "65 tuổi"
    assert format_inline_metadata(age=None, sex=None, site=None, omitted=True) == "Bỏ trống thông tin lâm sàng"
    assert format_inline_metadata(age=None, sex=None, site=None, include_empty_placeholder=False) == ""
    assert format_inline_metadata(age=45.0, sex="male", site="posterior torso") == "45 tuổi, Nam, Thân sau"

    entry = {"metadata": {"age_approx": 45.0, "sex": "male", "anatom_site_general": "posterior torso"}}
    ref = extract_case_reference_metadata(entry)
    assert ref == {"age_approx": 45.0, "sex": "male", "anatom_site_general": "posterior torso"}

    eff, ref_out, overridden = resolve_case_metadata("case_02", entry)
    assert eff == ref_out and overridden is False

    state["case_metadata_overrides"]["case_02"] = {
        "age_approx": 70.0,
        "sex": "female",
        "anatom_site_general": "head/neck",
    }
    eff2, ref_out2, overridden2 = resolve_case_metadata("case_02", entry)
    assert eff2["age_approx"] == 70.0
    assert ref_out2["age_approx"] == 45.0
    assert overridden2 is True


def test_session_state_isolation_cache_eviction_and_upload_purge(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.app_inference as app_inference

    state = _reset_session_state(monkeypatch)
    available = [
        {"slot": 1, "neutral_label": "Ca 01", "case_id": "case_01", "image_path": Path("a.png"), "entry": {}},
        {
            "slot": 2,
            "neutral_label": "Ca 02",
            "case_id": DEFAULT_CURATED_CASE_ID,
            "image_path": Path("b.png"),
            "entry": {},
        },
    ]
    ensure_session_defaults(None, available)
    assert state["input_mode"] == "case"
    assert state["selected_case_id"] == DEFAULT_CURATED_CASE_ID

    calls = {"n": 0}

    def _fake_predict(*_args: Any, **_kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("transient_error")
        return SimpleNamespace(tag=f"pred_{calls['n']}")

    monkeypatch.setattr(app_inference, "predict_single_image", _fake_predict)
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    cfg = {"use_tta": True, "use_mini_unet_roi": False, "gradcam_target_idx": None, "omit_all_meta": False}

    # Curated cache stores prediction separately from upload cache.
    cur_key = ("case:case_01", True, False, None, False, None, None, None)
    pred1, err1 = compute_and_cache_prediction(
        SimpleNamespace(),  # type: ignore[arg-type]
        cache_key=cur_key,
        image_rgb=rgb,
        age_input=None,
        sex_input=None,
        site_input=None,
        analysis_config=cfg,
    )
    assert err1 is None and pred1 is not None
    hit, cached_pred, cached_err = lookup_cached_prediction(cur_key)
    assert hit is True and cached_pred is pred1 and cached_err is None

    # Failed upload inference stores in upload_prediction_errors without touching curated cache.
    err_key = ("upload:fp_err", True, False, None, False, None, None, None)
    pred_err, err_msg = compute_and_cache_prediction(
        SimpleNamespace(),  # type: ignore[arg-type]
        cache_key=err_key,
        image_rgb=rgb,
        age_input=None,
        sex_input=None,
        site_input=None,
        analysis_config=cfg,
    )
    assert pred_err is None and err_msg == "RuntimeError: transient_error"
    assert lookup_cached_prediction(err_key) == (True, None, "RuntimeError: transient_error")

    # Upload cache enforces bounded capacity (MAX_UPLOAD_CACHE_ENTRIES).
    for idx in range(MAX_UPLOAD_CACHE_ENTRIES + 2):
        ukey = (f"upload:fp_{idx}", True, False, None, False, None, None, None)
        compute_and_cache_prediction(
            SimpleNamespace(),  # type: ignore[arg-type]
            cache_key=ukey,
            image_rgb=rgb,
            age_input=None,
            sex_input=None,
            site_input=None,
            analysis_config=cfg,
        )
    assert len(state["upload_prediction_cache"]) == MAX_UPLOAD_CACHE_ENTRIES
    assert len(state["prediction_cache"]) == 1

    # Targeted purge deletes only the specified upload fingerprint and preserves curated cache.
    state["upload_viewer_payload_cache"]["v1"] = {"_sourceFingerprint": "upload:fp_5"}
    state["viewer_payload_cache"]["c1"] = {"_sourceFingerprint": "case:case_01"}
    purge_upload_cache("fp_5")
    assert all(k[0] != "upload:fp_5" for k in state["upload_prediction_cache"])
    assert "v1" not in state["upload_viewer_payload_cache"]
    assert "c1" in state["viewer_payload_cache"]

    # Mode switches and clear_upload_and_return_to_case preserve privacy and reset active_panel.
    switch_to_ood()
    assert state["input_mode"] == "ood" and state["active_panel"] is None
    switch_to_upload(clear_existing=False)
    state["upload_state"] = {"fingerprint": "fp_4", "name": "priv.png"}
    clear_upload_and_return_to_case(available)
    assert state["input_mode"] == "case"
    assert state["selected_case_id"] == DEFAULT_CURATED_CASE_ID
    assert state["upload_state"] is None
    assert all(k[0] != "upload:fp_4" for k in state["upload_prediction_cache"])
    assert len(state["prediction_cache"]) == 1

    switch_to_case("case_01")
    assert state["selected_case_id"] == "case_01"


def test_viewer_guards_and_pending_html_escaping() -> None:
    assert has_gradcam_signal(np.zeros((16, 16), dtype=np.float32)) is False
    assert has_gradcam_signal(np.full((16, 16), -0.5, dtype=np.float32)) is False
    assert has_gradcam_signal(np.array([1.0, 2.0], dtype=np.float32)) is False
    nan_map = np.ones((8, 8), dtype=np.float32)
    nan_map[0, 0] = np.nan
    assert has_gradcam_signal(nan_map) is False
    pos_map = np.zeros((8, 8), dtype=np.float32)
    pos_map[3, 3] = 0.5
    assert has_gradcam_signal(pos_map) is True

    assert has_valid_roi(SimpleNamespace(used_mini_unet=False, roi_result=object(), roi_mask=object())) is False  # type: ignore[arg-type]
    assert has_valid_roi(SimpleNamespace(used_mini_unet=True, roi_result=None, roi_mask=object())) is False  # type: ignore[arg-type]
    assert has_valid_roi(SimpleNamespace(used_mini_unet=True, roi_result=object(), roi_mask=object())) is True  # type: ignore[arg-type]

    ctx_html = build_pending_context_html(
        available_cases=[],
        current_case_item=None,
        input_mode="upload",
        upload_state={"name": 'bad"<script>.png'},
        meta_summary="50 tuổi",
    )
    assert "<script>" not in ctx_html
    assert "&lt;script&gt;" in ctx_html

    ws_html = build_pending_workspace_html(
        selected_rgb=np.full((32, 32, 3), 100, dtype=np.uint8),
        neutral_subject="mẫu kiểm tra OOD",
        is_ood_input=True,
    )
    assert 'data-pending-workspace="true"' in ws_html
    assert "Đang kiểm định ảnh đầu vào..." in ws_html
    assert "Khuyến nghị chuyển khám chuyên khoa" not in ws_html


def test_app_ui_package_imports_cleanly_without_shadowing() -> None:
    import importlib

    import app as app_pkg
    import app.ui as app_ui_pkg
    from src.config import APP_DIR

    assert app_pkg.__file__ is not None
    assert Path(app_pkg.__file__).resolve() == (APP_DIR / "__init__.py").resolve()
    assert app_ui_pkg.__file__ is not None
    assert Path(app_ui_pkg.__file__).resolve() == (APP_DIR / "ui" / "__init__.py").resolve()

    for mod_name in (
        "app.state",
        "app.ui.styles",
        "app.ui.settings",
        "app.ui.inputs",
        "app.ui.viewer",
        "app.ui.results",
    ):
        mod = importlib.import_module(mod_name)
        assert mod.__file__ is not None
        assert APP_DIR in Path(mod.__file__).resolve().parents

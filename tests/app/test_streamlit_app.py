"""Offline unit and safety-contract tests for W6.1 Streamlit inference and UI compliance."""

from __future__ import annotations

import ast
import io
import json
import py_compile
import re
import threading
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
from torch import Tensor, nn

from src.app_inference import (
    CLINICAL_DISCLAIMER_VI,
    DEFAULT_OOD_SAMPLE_IMAGE_PATH,
    LoadedClassifierEntry,
    LoadedScreeningBundle,
    build_probability_bar_figure,
    draw_mask_contour_overlay,
    load_rgb_image,
    load_sample_cases,
    load_screening_bundle,
    predict_single_image,
)
from src.config import APP_DIR, CLASS_NAMES, NUM_CLASSES, PROJECT_ROOT, REFERRAL_CLASS_INDICES
from src.evaluation.ood import OOD_WARNING_MESSAGE, DermoscopyOODDetector
from src.features.metadata import MetadataPreprocessor


class _TinyConvClassifier(nn.Module):
    """Minimal visual or multimodal Conv2d classifier supporting Grad-CAM hooks and fast CPU tests."""

    def __init__(self, *, meta_dim: int = 0, bias_vector: list[float] | None = None) -> None:
        super().__init__()
        self.backbone_name = "efficientnet_b0"
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.is_mm = meta_dim > 0
        if self.is_mm:
            self.meta_mlp = nn.Linear(meta_dim, 8)
            self.head = nn.Linear(16, NUM_CLASSES)
        else:
            self.head = nn.Linear(8, NUM_CLASSES)
        if bias_vector is not None:
            with torch.no_grad():
                self.head.weight.zero_()
                self.head.bias.copy_(torch.tensor(bias_vector, dtype=torch.float32))

    def forward(self, x: Tensor, metadata: Tensor | None = None) -> Tensor:
        feat = torch.relu(self.conv(x))
        pooled = self.pool(feat).flatten(1)
        if self.is_mm:
            meta_out = torch.zeros_like(pooled) if metadata is None else torch.relu(self.meta_mlp(metadata))
            return self.head(torch.cat([pooled, meta_out], dim=1))
        return self.head(pooled)


class _TinyOODEncoder(nn.Module):
    """Deterministic visual encoder mapping bright vs dark inputs to separable 8D embeddings."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone_name = "convnext_tiny"
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x: Tensor) -> Tensor:
        # Mean spatial RGB statistics tiled to an 8D feature vector.
        channel_mean = x.mean(dim=(2, 3))
        channel_std = x.std(dim=(2, 3))
        extra = x.abs().mean(dim=(1, 2, 3)).unsqueeze(1)
        return torch.cat([channel_mean, channel_std, extra, extra * 0.5], dim=1) + 0.0 * self.dummy


class _TinyUNet(nn.Module):
    """Synthetic segmentation model outputting a centered square lesion mask."""

    def __init__(self) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x: Tensor) -> Tensor:
        b, _c, h, w = x.shape
        out = torch.full((b, 1, h, w), -5.0, device=x.device, dtype=x.dtype)
        out[:, :, h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] = 5.0
        return out + 0.0 * self.bias


def _build_synthetic_bundle(*, bias_vector: list[float], with_unet: bool = True) -> LoadedScreeningBundle:
    train_meta_df = pd.DataFrame(
        {
            "split": ["train"] * 6,
            "age_approx": [40.0, 50.0, 60.0, 55.0, 45.0, np.nan],
            "sex": ["male", "female", "male", "female", "male", None],
            "anatom_site_general": [
                "anterior torso",
                "posterior torso",
                "head/neck",
                "upper extremity",
                "lower extremity",
                None,
            ],
        }
    )
    prep = MetadataPreprocessor(include_interactions=True).fit(train_meta_df)
    mm_model = _TinyConvClassifier(meta_dim=prep.n_features_out_, bias_vector=bias_vector).eval()
    vis_model = _TinyConvClassifier(meta_dim=0, bias_vector=bias_vector).eval()

    rng = np.random.default_rng(42)
    train_embs = rng.normal(loc=0.0, scale=0.05, size=(64, 8)).astype(np.float32)
    train_labels = np.arange(64, dtype=np.int64) % NUM_CLASSES
    ood_det = DermoscopyOODDetector(percentile=99.0, shrinkage=0.1, entropy_threshold=0.78).fit(
        train_embs, train_labels, split_name="train"
    )
    ood_enc = _TinyOODEncoder().eval()

    mm_entry = LoadedClassifierEntry(
        name="tiny_mm",
        model=mm_model,
        backbone_name="efficientnet_b0",
        is_multimodal=True,
        weight=0.7,
    )
    vis_entry = LoadedClassifierEntry(
        name="tiny_vis",
        model=vis_model,
        backbone_name="efficientnet_b0",
        is_multimodal=False,
        weight=0.3,
    )
    return LoadedScreeningBundle(
        classifiers=(mm_entry, vis_entry),
        gradcam_entry=mm_entry,
        metadata_preprocessor=prep,
        temperature=0.974349,
        tau_star=0.323234,
        min_sensitivity_target=0.90,
        model_id="synthetic_ensemble",
        default_use_tta=True,
        device=torch.device("cpu"),
        ood_detector=ood_det,
        ood_encoder=ood_enc,
        ood_backbone_name="convnext_tiny",
        mini_unet=_TinyUNet().eval() if with_unet else None,
    )


def test_predict_single_image_covers_all_five_components_and_missing_metadata() -> None:
    # Bias strongly toward MEL (index 0) -> p_refer > tau_star.
    bundle = _build_synthetic_bundle(bias_vector=[3.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0])
    rgb = np.full((224, 224, 3), 120, dtype=np.uint8)

    pred = predict_single_image(
        bundle,
        rgb,
        age_approx=None,
        sex=None,
        anatom_site_general=None,
        use_tta=True,
        use_mini_unet_roi=True,
        use_amp=False,
    )

    assert pred.metadata_missing_all is True
    assert pred.calibrated_probs.shape == (NUM_CLASSES,)
    assert np.isfinite(pred.calibrated_probs).all()
    assert float(pred.calibrated_probs.sum()) == pytest.approx(1.0, abs=1e-5)

    # Top-3 descending and MEL is Top-1.
    assert len(pred.top3) == 3
    assert pred.top3[0][0] == "MEL"
    assert pred.top3[0][1] >= pred.top3[1][1] >= pred.top3[2][1]

    # Referral probability equals exact sum of MEL + BCC + SCC + AK.
    expected_p_refer = float(sum(pred.calibrated_probs[idx] for idx in REFERRAL_CLASS_INDICES))
    assert pred.p_refer == pytest.approx(expected_p_refer, abs=1e-6)
    assert pred.refer_recommended is True

    # Grad-CAM overlay and Mini U-Net ROI output verified.
    assert pred.gradcam.overlay_rgb.shape == (224, 224, 3)
    assert pred.gradcam.overlay_rgb.dtype == np.uint8
    assert pred.used_mini_unet is True
    assert pred.roi_result is not None
    assert 0.0 <= pred.roi_result.raw_area_ratio <= 1.0
    assert pred.roi_mask is not None
    contour_rgb = draw_mask_contour_overlay(rgb, pred.roi_mask)
    assert contour_rgb.shape == rgb.shape and contour_rgb.dtype == np.uint8

    # Bar chart builds cleanly and can be closed.
    fig = build_probability_bar_figure(
        pred.calibrated_probs,
        temperature=pred.temperature,
        tau_star=pred.tau_star,
        p_refer=pred.p_refer,
    )
    try:
        assert len(fig.axes) == 1
    finally:
        plt.close(fig)


def test_predict_single_image_triggers_ood_warning_and_benign_below_threshold() -> None:
    # Bias strongly toward NV (index 1) -> benign below tau_star.
    bundle = _build_synthetic_bundle(bias_vector=[-2.5, 4.0, -2.5, -2.5, -2.0, -2.5, -2.5, -2.5], with_unet=False)
    # Extreme bright image yields embedding far outside training distribution -> triggers OOD warning.
    ood_rgb = np.full((224, 224, 3), 255, dtype=np.uint8)

    pred = predict_single_image(
        bundle,
        ood_rgb,
        age_approx=55.0,
        sex="female",
        anatom_site_general="anterior torso",
        use_tta=False,
        use_mini_unet_roi=True,  # mini_unet is None -> safe fallback to full image
        use_amp=False,
    )

    assert pred.predicted_class == "NV"
    assert pred.refer_recommended is False
    assert pred.used_mini_unet is False
    assert pred.ood is not None
    assert pred.ood.is_ood is True
    assert pred.ood.warning_message == OOD_WARNING_MESSAGE


def test_streamlit_app_safety_contracts_paths_assets_and_isolation() -> None:
    import app as app_pkg

    app_path = APP_DIR / "streamlit_app.py"
    infer_path = PROJECT_ROOT / "src" / "app_inference.py"
    assert app_path.is_file()
    assert infer_path.is_file()
    # Guard against tests/app/ shadowing the top-level app package.
    assert app_pkg.__file__ is not None
    assert Path(app_pkg.__file__).resolve() == (APP_DIR / "__init__.py").resolve()

    # Verify expected modular layout under app/ and app/ui/.
    ui_dir = APP_DIR / "ui"
    assert (APP_DIR / "state.py").is_file()
    expected_ui_files = {"__init__.py", "inputs.py", "results.py", "settings.py", "styles.py", "viewer.py"}
    assert {p.name for p in ui_dir.glob("*.py")} == expected_ui_files

    # Syntax compilation check across all app/, app/ui/, and app/components/ Python modules.
    app_py_files = sorted(APP_DIR.rglob("*.py"))
    assert len(app_py_files) >= 12
    for py_path in app_py_files:
        py_compile.compile(str(py_path), doraise=True)

    app_src = app_path.read_text(encoding="utf-8")
    infer_src = infer_path.read_text(encoding="utf-8")

    # Mandatory clinical disclaimer text must remain verbatim.
    expected_disclaimer = (
        "Công cụ hỗ trợ sàng lọc trên ảnh soi da, chưa kiểm định cho da châu Á, "
        "không thay thế chẩn đoán của bác sĩ chuyên khoa."
    )
    assert expected_disclaimer == CLINICAL_DISCLAIMER_VI
    assert "CLINICAL_DISCLAIMER_VI" in app_src
    assert "OOD_WARNING_MESSAGE" in app_src

    def _module_name_for(path: Path) -> str:
        parts = list(path.relative_to(PROJECT_ROOT).with_suffix("").parts)
        if parts and parts[-1] == "__init__":
            parts.pop()
        return ".".join(parts)

    # Anti-leakage, relative-path, and clean DAG import checks across all app/ modules and app_inference.py.
    check_files: list[tuple[Path, str]] = [(p, p.read_text(encoding="utf-8")) for p in app_py_files]
    check_files.append((infer_path, infer_src))
    app_edges: dict[str, set[str]] = {}
    for path, src_text in check_files:
        tree = ast.parse(src_text, filename=str(path))
        is_app_file = APP_DIR in path.parents
        mod_name = _module_name_for(path) if is_app_file else None
        if mod_name is not None:
            app_edges[mod_name] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "leaky_control" not in alias.name
                    if mod_name is not None and alias.name.startswith("app."):
                        if path != app_path:
                            assert alias.name != "app.streamlit_app"
                        app_edges[mod_name].add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "leaky_control" not in node.module
                if is_app_file:
                    assert all(alias.name != "*" for alias in node.names)
                if mod_name is not None and (node.module == "app" or node.module.startswith("app.")):
                    if path != app_path:
                        assert node.module != "app.streamlit_app"
                        if node.module == "app":
                            assert all(alias.name != "streamlit_app" for alias in node.names)
                    app_edges[mod_name].add(node.module)
                    for alias in node.names:
                        candidate = f"{node.module}.{alias.name}"
                        if candidate != mod_name:
                            app_edges[mod_name].add(candidate)

        # No hardcoded local or Colab absolute paths.
        assert not re.search(r"([A-Za-z]:\\\\|C:/Users|D:/Môn|/content/drive/)", src_text)

    # Verify the internal app/ (including app/ui/ and app/components/) import graph is acyclic.
    visited: set[str] = set()
    active_stack: set[str] = set()

    def _visit(node_name: str) -> None:
        visited.add(node_name)
        active_stack.add(node_name)
        for nxt in sorted(app_edges.get(node_name, ())):
            assert nxt not in active_stack, f"Circular import detected in app/: {node_name} -> {nxt}"
            if nxt in app_edges and nxt not in visited:
                _visit(nxt)
        active_stack.remove(node_name)

    for module_key in sorted(app_edges):
        if module_key not in visited:
            _visit(module_key)

    # Bundled non-dermoscopic OOD sample image exists and loads cleanly.
    assert DEFAULT_OOD_SAMPLE_IMAGE_PATH.is_file()
    ood_img = load_rgb_image(DEFAULT_OOD_SAMPLE_IMAGE_PATH)
    assert ood_img.ndim == 3 and ood_img.shape[2] == 3 and ood_img.dtype == np.uint8

    # H5 curated 10 sample cases JSON validates cleanly when present.
    sample_cases_path = APP_DIR / "sample_cases.json"
    if sample_cases_path.is_file():
        payload = load_sample_cases(sample_cases_path)
        assert payload["n_cases"] == 10
        assert len(payload["cases"]) == 10
        assert set(payload["class_names"]) == set(CLASS_NAMES)


def _write_bundle_fixtures(
    tmp_path: Path,
    *,
    cal_temp: float = 0.974349,
    ref_temp: float = 0.974349,
    weights: list[float] | None = None,
    checkpoints: list[str] | None = None,
) -> dict[str, Path]:
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    train_meta_df = pd.DataFrame(
        {
            "split": ["train"] * 4,
            "age_approx": [40.0, 50.0, 60.0, 55.0],
            "sex": ["male", "female", "male", "female"],
            "anatom_site_general": ["anterior torso", "posterior torso", "head/neck", "upper extremity"],
        }
    )
    prep_path = models_dir / "metadata_preprocessor.joblib"
    MetadataPreprocessor(include_interactions=True).fit(train_meta_df).save(prep_path)

    cal_path = models_dir / "calibration_temp.json"
    cal_payload: dict[str, Any] = {
        "temperature": cal_temp,
        "model_id": "ensemble_2models_tta4x",
        "checkpoints": checkpoints or ["models/ckpt_a.pt", "models/ckpt_b.pt"],
        "weights": weights if weights is not None else [0.6, 0.4],
        "use_tta": True,
        "split_fitted": "val",
    }
    cal_path.write_text(json.dumps(cal_payload), encoding="utf-8")

    ref_path = models_dir / "referral_config.json"
    ref_payload: dict[str, Any] = {
        "tau_star": 0.323234,
        "min_sensitivity": 0.90,
        "split": "val",
        "temperature": ref_temp,
        "class_names": list(CLASS_NAMES),
        "referral_classes": ["MEL", "BCC", "SCC", "AK"],
    }
    ref_path.write_text(json.dumps(ref_payload), encoding="utf-8")
    return {"cal": cal_path, "ref": ref_path, "prep": prep_path, "models": models_dir}


def test_load_screening_bundle_guards_missing_ckpt_temp_mismatch_and_weights(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Temperature mismatch between calibration_temp.json and referral_config.json -> ValueError.
    fx_mismatch = _write_bundle_fixtures(tmp_path / "mismatch", cal_temp=0.974, ref_temp=1.150)
    with pytest.raises(ValueError, match="Lệch nhiệt độ"):
        load_screening_bundle(
            calibration_temp_path=fx_mismatch["cal"],
            referral_config_path=fx_mismatch["ref"],
            metadata_preprocessor_path=fx_mismatch["prep"],
            load_ood=False,
            load_unet=False,
            device="cpu",
            project_root=tmp_path / "mismatch",
        )

    # 2. Non-positive or non-finite weights -> ValueError.
    for bad_weights in ([0.6, 0.0], [0.6, -0.4], [0.6, float("nan")]):
        fx_bad_w = _write_bundle_fixtures(tmp_path / f"bad_w_{bad_weights[1]}", weights=bad_weights)
        with pytest.raises(ValueError, match="hữu hạn và dương"):
            load_screening_bundle(
                calibration_temp_path=fx_bad_w["cal"],
                referral_config_path=fx_bad_w["ref"],
                metadata_preprocessor_path=fx_bad_w["prep"],
                load_ood=False,
                load_unet=False,
                device="cpu",
                project_root=tmp_path / f"bad_w_{bad_weights[1]}",
            )

    # 3. Missing 1 of 2 checkpoints -> FileNotFoundError by default, explicit partial mode warns & renames model_id.
    fx_partial = _write_bundle_fixtures(tmp_path / "partial")
    (fx_partial["models"] / "ckpt_a.pt").write_bytes(b"stub")

    def _fake_load_ckpt(_path: Path, *, device: torch.device | str | None = None) -> tuple[nn.Module, dict[str, Any]]:
        _ = device
        return _TinyConvClassifier(meta_dim=0).eval(), {"backbone_name": "efficientnet_b0", "is_multimodal": False}

    monkeypatch.setattr("src.app_inference.load_model_from_checkpoint", _fake_load_ckpt)

    with pytest.raises(FileNotFoundError, match="Thiếu checkpoint"):
        load_screening_bundle(
            calibration_temp_path=fx_partial["cal"],
            referral_config_path=fx_partial["ref"],
            metadata_preprocessor_path=fx_partial["prep"],
            load_ood=False,
            load_unet=False,
            device="cpu",
            project_root=tmp_path / "partial",
        )

    partial_bundle = load_screening_bundle(
        calibration_temp_path=fx_partial["cal"],
        referral_config_path=fx_partial["ref"],
        metadata_preprocessor_path=fx_partial["prep"],
        load_ood=False,
        load_unet=False,
        allow_partial_ensemble=True,
        device="cpu",
        project_root=tmp_path / "partial",
    )
    assert len(partial_bundle.classifiers) == 1
    assert partial_bundle.classifiers[0].weight == pytest.approx(1.0)
    assert "partial 1/2" in partial_bundle.model_id
    assert any("không còn khớp" in w for w in partial_bundle.warnings)


def test_build_probability_bar_figure_is_thread_safe_without_pyplot_state() -> None:
    """Verify OO figure rendering works inside a worker thread without registering pyplot state."""
    probs = np.array([0.42, 0.25, 0.12, 0.08, 0.06, 0.03, 0.02, 0.02], dtype=np.float64)
    p_refer = float(sum(probs[idx] for idx in REFERRAL_CLASS_INDICES))
    before_fignums = list(plt.get_fignums())

    png_bytes: list[bytes] = []
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            fig = build_probability_bar_figure(
                probs,
                temperature=0.974349,
                tau_star=0.323234,
                p_refer=p_refer,
            )
            try:
                buf = io.BytesIO()
                fig.savefig(buf, format="png")
                png_bytes.append(buf.getvalue())
            finally:
                fig.clear()
        except BaseException as exc:  # pragma: no cover - captured for assertion
            errors.append(exc)

    thread = threading.Thread(target=_worker)
    thread.start()
    thread.join(timeout=15.0)

    assert not thread.is_alive()
    assert errors == []
    assert len(png_bytes) == 1
    assert png_bytes[0].startswith(b"\x89PNG\r\n\x1a\n")
    assert list(plt.get_fignums()) == before_fignums

"""Regression tests for modularized ML/evaluation packages, acyclic imports, CLI, and atomic I/O."""

from __future__ import annotations

import ast
import io
import json
import os
import pickle
import runpy
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.config import CLASS_NAMES, CLASS_TO_IDX, PROJECT_ROOT
from src.evaluation import (
    audits,
    calibration,
    eda_impact,
    error_analysis,
    leaky_control,
    raw_audit,
    roi_eval,
    slice_audit,
    thresholding,
)
from src.evaluation.audits import (
    leaky_control as audits_leaky_control,
)
from src.evaluation.audits import (
    palms_soles_audit as audits_palms_soles_audit,
)
from src.evaluation.audits import (
    raw_audit as audits_raw_audit,
)
from src.evaluation.audits import (
    slice_audit as audits_slice_audit,
)
from src.evaluation.eda_impact import (
    experiment as eda_impact_experiment,
)
from src.evaluation.eda_impact import (
    plots as eda_impact_plots,
)
from src.evaluation.error_analysis import (
    analysis as error_analysis_core,
)
from src.evaluation.error_analysis import (
    image_artifacts as error_image_artifacts,
)
from src.evaluation.error_analysis import (
    plots as error_plots,
)
from src.io_utils import sanitize_json_value, save_csv_atomically, save_json_atomically
from src.models import baselines, segmentation, unet_seg
from src.models.multimodal import MultimodalLesionClassifier
from src.models.segmentation import unet_core
from src.models.segmentation import unet_seg as seg_unet_seg

SRC_ROOT = PROJECT_ROOT / "src"

REFACTORED_MODULES: tuple[str, ...] = (
    "src.io_utils",
    "src.models.baselines",
    "src.models.segmentation",
    "src.models.segmentation.unet_core",
    "src.models.segmentation.unet_seg",
    "src.models.unet_seg",
    "src.evaluation.roi_eval",
    "src.evaluation.audits",
    "src.evaluation.audits.leaky_control",
    "src.evaluation.audits.raw_audit",
    "src.evaluation.audits.slice_audit",
    "src.evaluation.audits.palms_soles_audit",
    "src.evaluation.leaky_control",
    "src.evaluation.raw_audit",
    "src.evaluation.slice_audit",
    "src.evaluation.error_analysis",
    "src.evaluation.error_analysis.analysis",
    "src.evaluation.error_analysis.plots",
    "src.evaluation.error_analysis.image_artifacts",
    "src.evaluation.eda_impact",
    "src.evaluation.eda_impact.experiment",
    "src.evaluation.eda_impact.plots",
    "src.evaluation.thresholding",
    "src.evaluation.calibration",
    "src.evaluation.evaluate_test",
    "src.evaluation.sample_cases",
)


def _module_name_from_path(py_path: Path) -> str:
    rel = py_path.relative_to(PROJECT_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _module_to_path(mod: str) -> Path:
    base = PROJECT_ROOT / mod.replace(".", "/")
    init_file = base / "__init__.py"
    if init_file.is_file():
        return init_file
    return base.with_suffix(".py")


def _collect_all_src_imports(
    py_path: Path,
    *,
    all_modules: set[str],
    skip_type_checking: bool = False,
) -> tuple[set[str], list[tuple[int, str, str]], list[tuple[int, str]]]:
    """Collect src.* edges (top-level and nested), cross-module private imports, and nested src imports."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    edges: set[str] = set()
    private_imports: list[tuple[int, str, str]] = []
    nested_src_imports: list[tuple[int, str]] = []

    def _is_type_checking_if(node: ast.AST) -> bool:
        return isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING"

    def _visit(node: ast.AST, in_nested_scope: bool) -> None:
        if skip_type_checking and _is_type_checking_if(node):
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if name == "src" or name.startswith("src."):
                    edges.add(name)
                    if in_nested_scope:
                        nested_src_imports.append((node.lineno, name))
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            mod = node.module
            if mod == "src" or mod.startswith("src."):
                if mod in all_modules:
                    edges.add(mod)
                for alias in node.names:
                    candidate = f"{mod}.{alias.name}"
                    if candidate in all_modules:
                        edges.add(candidate)
                    if alias.name.startswith("_"):
                        private_imports.append((node.lineno, mod, alias.name))
                if in_nested_scope:
                    nested_src_imports.append((node.lineno, mod))

        child_nested = in_nested_scope or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        for child in ast.iter_child_nodes(node):
            _visit(child, child_nested)

    _visit(tree, False)
    return edges, private_imports, nested_src_imports


def _find_cycle(graph: dict[str, set[str]]) -> list[str] | None:
    """Return a directed cycle path if one exists in graph, otherwise None."""
    state: dict[str, int] = {}
    stack: list[str] = []

    def _dfs(node: str) -> list[str] | None:
        state[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            if nxt not in graph:
                continue
            nxt_state = state.get(nxt, 0)
            if nxt_state == 1:
                idx = stack.index(nxt)
                return [*stack[idx:], nxt]
            if nxt_state == 0:
                found = _dfs(nxt)
                if found is not None:
                    return found
        stack.pop()
        state[node] = 2
        return None

    for node in sorted(graph):
        if state.get(node, 0) == 0:
            found = _dfs(node)
            if found is not None:
                return found
    return None


def test_refactored_src_graph_has_no_module_or_package_cycles() -> None:
    """Verify runtime AST graph (including implicit __init__.py parent edges and nested imports) is acyclic."""
    all_py = sorted(p for p in SRC_ROOT.rglob("*.py") if p.name != "__main__.py")
    all_modules = {_module_name_from_path(p) for p in all_py}

    graph: dict[str, set[str]] = {}
    for py_path in all_py:
        mod = _module_name_from_path(py_path)
        edges, _, _ = _collect_all_src_imports(py_path, all_modules=all_modules, skip_type_checking=True)
        # Add cross-package implicit __init__.py execution edges (skip ancestor self-package edges).
        parent_edges: set[str] = set()
        for target in set(edges):
            parts = target.split(".")
            for depth in range(2, len(parts)):
                parent = ".".join(parts[:depth])
                if parent in all_modules and parent != mod and not mod.startswith(parent + "."):
                    parent_edges.add(parent)
        edges |= parent_edges
        edges.discard(mod)
        graph[mod] = edges

    # Exclude pre-existing W0.2 CLI-only __main__ hook in src/data/leakage_check.py -> duplicate_audit.
    scoped_graph = {
        mod: {e for e in edges if not (mod == "src.data.leakage_check" and e == "src.data.duplicate_audit")}
        for mod, edges in graph.items()
    }
    cycle = _find_cycle(scoped_graph)
    assert cycle is None, f"Detected circular import cycle in src/: {' -> '.join(cycle)}"

    # Leaf and package-init layering invariants.
    assert not any(
        e.startswith("src.evaluation") or e.startswith("src.training")
        for e in graph["src.models.segmentation.unet_core"]
    )
    assert not any(e.startswith("src.evaluation") for e in graph["src.models.segmentation"])
    assert graph["src.evaluation.audits"] == set()
    assert graph["src.evaluation.error_analysis"] == set()
    assert graph["src.io_utils"] == {"src.utils"}
    assert graph["src.evaluation.error_analysis.image_artifacts"] == {"src.config", "src.utils"}
    assert graph["src.evaluation.error_analysis.plots"] == {"src.notebook_style", "src.utils"}
    assert graph["src.evaluation.eda_impact.plots"] == {"src.config", "src.notebook_style", "src.utils"}
    assert "src.evaluation.error_analysis.analysis" not in graph["src.evaluation.audits.raw_audit"]
    assert "src.models.unet_seg" not in graph["src.evaluation.error_analysis.analysis"]
    assert "src.models.segmentation.unet_seg" not in graph["src.evaluation.error_analysis.analysis"]
    assert "src.models.unet_seg" not in graph["src.evaluation.roi_eval"]
    assert "src.models.segmentation.unet_seg" not in graph["src.evaluation.roi_eval"]


def test_refactored_modules_have_no_hidden_nested_or_cross_package_private_imports() -> None:
    """Verify refactored modules neither hide cycles inside functions nor import private symbols cross-package."""
    all_modules = {_module_name_from_path(p) for p in SRC_ROOT.rglob("*.py")}
    for mod in REFACTORED_MODULES:
        py_path = _module_to_path(mod)
        _, private_imports, nested_imports = _collect_all_src_imports(
            py_path, all_modules=all_modules, skip_type_checking=False
        )
        # Allow intra-package __init__.py re-exports of tested helpers (eda_impact.__init__ -> eda_impact.experiment).
        cross_pkg_private = [
            item for item in private_imports if not (mod == "src.evaluation.eda_impact" and item[1].startswith(mod))
        ]
        assert cross_pkg_private == [], f"{mod} has cross-module private imports: {cross_pkg_private}"
        if mod != "src.models.baselines":
            assert nested_imports == [], f"{mod} has hidden function-local src imports: {nested_imports}"


def test_fresh_subprocess_import_orders_succeed() -> None:
    """Verify direct imports succeed cleanly in fresh Python interpreters under varied import orders."""
    sequences: tuple[tuple[str, ...], ...] = (
        ("src.models.unet_seg", "src.evaluation.raw_audit", "src.evaluation.error_analysis"),
        ("src.evaluation.audits.raw_audit", "src.evaluation.error_analysis.analysis", "src.models.segmentation"),
        ("src.evaluation.error_analysis", "src.models.segmentation.unet_seg", "src.evaluation.roi_eval"),
        ("src.evaluation.roi_eval", "src.models.segmentation.unet_core", "src.evaluation.audits.palms_soles_audit"),
        ("src.evaluation.eda_impact.plots", "src.evaluation.eda_impact", "src.evaluation.audits"),
    )

    for seq in sequences:
        code = "; ".join(f"import {mod}" for mod in seq)
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Import order {seq} failed:\n{proc.stderr}"


def test_cli_entrypoints_and_scripts_help_succeed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify legacy/new module CLIs and scripts parse --help and exit 0."""
    # Real fresh-subprocess checks for key README, script, and converted-package CLIs.
    subprocess_commands: tuple[tuple[str, ...], ...] = (
        ("-m", "src.models.unet_seg", "--help"),
        ("-m", "src.evaluation.error_analysis", "--help"),
        ("-m", "src.evaluation.slice_audit", "--help"),
        ("scripts/run_eda_vs_no_eda_gpu.py", "--help"),
        ("scripts/run_sp9_leaky_efficientnet_gpu.py", "--help"),
    )
    for cli_args in subprocess_commands:
        proc = subprocess.run(
            [sys.executable, *cli_args],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"CLI {cli_args} failed:\n{proc.stderr}"
        assert "usage:" in proc.stdout.lower(), f"CLI {cli_args} did not print usage:\n{proc.stdout}"

    # Verify every legacy and canonical module __main__ entrypoint via runpy with --help.
    cli_modules: tuple[str, ...] = (
        "src.models.unet_seg",
        "src.models.segmentation.unet_seg",
        "src.evaluation.error_analysis",
        "src.evaluation.error_analysis.analysis",
        "src.evaluation.raw_audit",
        "src.evaluation.audits.raw_audit",
        "src.evaluation.slice_audit",
        "src.evaluation.audits.slice_audit",
        "src.evaluation.leaky_control",
        "src.evaluation.audits.leaky_control",
        "src.evaluation.thresholding",
        "src.evaluation.calibration",
        "src.models.baselines",
    )
    for mod_name in cli_modules:
        buf = io.StringIO()
        monkeypatch.setattr(sys, "argv", [mod_name, "--help"])
        with redirect_stdout(buf), pytest.raises(SystemExit) as exc_info:
            runpy.run_module(mod_name, run_name="__main__", alter_sys=False)
        assert exc_info.value.code == 0, f"Module CLI {mod_name} exited with {exc_info.value.code}"
        assert "usage:" in buf.getvalue().lower(), f"Module CLI {mod_name} did not print usage"


def test_facade_reexports_preserve_object_identity() -> None:
    """Verify package __init__.py and thin facades expose the exact same objects as canonical modules."""
    for name in (
        "DEFAULT_UNET_CHECKPOINT_PATH",
        "MiniUNetConfig",
        "SoftDiceLoss",
        "BCEDiceLoss",
        "LesionSegmentationDataset",
        "build_mini_unet",
        "train_mini_unet",
        "load_mini_unet",
        "predict_lesion_mask",
        "crop_roi_with_mini_unet",
        "evaluate_segmentation_split",
        "compute_bbox_iou",
    ):
        assert getattr(segmentation, name) is getattr(unet_core, name)
        assert getattr(seg_unet_seg, name) is getattr(unet_core, name)
        assert getattr(unet_seg, name) is getattr(unet_core, name)

    for name in (
        "DEFAULT_ROI_THREE_MODES_TEST_PATH",
        "RoiThreeModesResult",
        "RoiThreeModesTestResult",
        "evaluate_roi_three_modes_val",
        "evaluate_roi_three_modes_locked_test",
    ):
        assert getattr(seg_unet_seg, name) is getattr(roi_eval, name)
        assert getattr(unet_seg, name) is getattr(roi_eval, name)

    for name in (
        "ImageArtifactCues",
        "sanitize_evaluation_lesion_mask",
        "compute_image_artifact_cues",
        "compute_gradcam_lesion_overlap",
        "crop_mask_to_bbox",
        "resolve_raw_asset_path",
    ):
        assert getattr(error_analysis, name) is getattr(error_image_artifacts, name)
    assert error_analysis._resolve_raw_asset_path is error_image_artifacts.resolve_raw_asset_path

    for name in (
        "DEFAULT_PALMS_SOLES_CF_CSV_PATH",
        "DEFAULT_PALMS_SOLES_FIG_PATH",
        "PALMS_SOLES_INTERVENTIONS",
        "extract_multimodal_tta_visual_features",
        "score_multimodal_from_cached_features",
        "run_palms_soles_counterfactual_audit",
    ):
        assert getattr(error_analysis, name) is getattr(audits_palms_soles_audit, name)
        assert getattr(audits, name) is getattr(audits_palms_soles_audit, name)

    for name in (
        "TAXONOMY_ORDER",
        "select_group_a_grid_cases",
        "select_artifact_roi_grid_cases",
        "format_artifact_roi_panel_labels",
        "plot_taxonomy_summary",
        "plot_group_a_gradcam_grid",
        "plot_artifact_roi_comparison_grid",
    ):
        assert getattr(error_analysis, name) is getattr(error_plots, name)

    assert error_analysis.build_test_prediction_frame is error_analysis_core.build_test_prediction_frame
    assert (
        error_analysis.run_full_w71_error_and_shortcut_audit
        is error_analysis_core.run_full_w71_error_and_shortcut_audit
    )

    assert raw_audit.run_paired_raw_vs_preprocessed_audit is audits_raw_audit.run_paired_raw_vs_preprocessed_audit
    assert raw_audit.predict_locked_ensemble_on_rgb_list is audits_raw_audit.predict_locked_ensemble_on_rgb_list
    assert audits.run_paired_raw_vs_preprocessed_audit is audits_raw_audit.run_paired_raw_vs_preprocessed_audit
    assert leaky_control.run_leaky_image_split_control is audits_leaky_control.run_leaky_image_split_control
    assert audits.run_leaky_image_split_control is audits_leaky_control.run_leaky_image_split_control
    assert slice_audit.evaluate_locked_test_slices is audits_slice_audit.evaluate_locked_test_slices
    assert audits.evaluate_locked_test_slices is audits_slice_audit.evaluate_locked_test_slices

    assert eda_impact.Cnn2x2ChartSpec is eda_impact_plots.Cnn2x2ChartSpec
    assert eda_impact.CNN_2X2_CHART_GROUPS is eda_impact_plots.CNN_2X2_CHART_GROUPS
    assert eda_impact.CNN_2X2_BAR_SPECS is eda_impact_plots.CNN_2X2_BAR_SPECS
    assert eda_impact._compute_shared_cnn_2x2_ylim is eda_impact_plots.compute_shared_cnn_2x2_ylim
    assert eda_impact.run_full_eda_vs_no_eda_comparison is eda_impact_experiment.run_full_eda_vs_no_eda_comparison

    assert thresholding._save_csv_atomically is save_csv_atomically
    assert thresholding._save_json_atomically is save_json_atomically
    assert calibration._save_csv_atomically is save_csv_atomically
    assert baselines._save_csv_atomically is save_csv_atomically
    assert baselines._validate_split_df_targets is baselines.validate_split_df_targets
    assert baselines._align_class_probabilities is baselines.align_class_probabilities
    assert baselines._build_embedding_normalizer is baselines.build_embedding_normalizer


def test_split_dataclasses_pickle_and_unet_checkpoint_parity(tmp_path: Path) -> None:
    """Verify split dataclasses round-trip through pickle and Mini U-Net checkpoints match across entrypoints."""
    for obj in (
        unet_seg.MiniUNetConfig(epochs=2, batch_size=4, encoder_weights=None),
        unet_seg.SegmentationEpochRecord(1, 0.5, 0.4, 0.8, 0.7, 0.85, 0.78, 1e-3, 1.2),
        error_analysis.ImageArtifactCues(0.2, 0.1, 0.05, 0.01, 0.02, 0.0, 120.5, 0.0),
        eda_impact.CNN_2X2_CHART_GROUPS[0],
    ):
        restored = pickle.loads(pickle.dumps(obj))
        assert restored == obj

    rng = np.random.default_rng(123)
    rows: list[dict[str, object]] = []
    for split, n in (("train", 2), ("val", 2)):
        for i in range(n):
            cls_name = CLASS_NAMES[i]
            img_rel = f"images/{split}/{cls_name}/SYN_{split}_{i}.jpg"
            mask_rel = f"masks/{split}/{cls_name}/SYN_{split}_{i}.png"
            (tmp_path / img_rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / mask_rel).parent.mkdir(parents=True, exist_ok=True)
            rgb = rng.integers(80, 180, size=(224, 224, 3), dtype=np.uint8)
            mask = np.zeros((224, 224), dtype=np.uint8)
            mask[70:154, 70:154] = 255
            Image.fromarray(rgb, mode="RGB").save(tmp_path / img_rel, format="JPEG")
            Image.fromarray(mask, mode="L").save(tmp_path / mask_rel, format="PNG")
            rows.append(
                {
                    "image": f"SYN_{split}_{i}",
                    "label": cls_name,
                    "split": split,
                    "image_path": img_rel,
                    "mask_path": mask_rel,
                    "lesion_id": f"L_{split}_{i}",
                }
            )
    df = pd.DataFrame(rows)
    ckpt_path = tmp_path / "mini_unet.pt"
    cfg = unet_core.MiniUNetConfig(
        encoder_weights=None,
        epochs=1,
        batch_size=2,
        use_amp=False,
        checkpoint_path=ckpt_path,
        history_csv_path=tmp_path / "hist.csv",
    )
    unet_core.train_mini_unet(df, cfg, raw_dir=tmp_path, device="cpu")

    model_core, payload_core = unet_core.load_mini_unet(ckpt_path, device="cpu")
    model_facade, payload_facade = unet_seg.load_mini_unet(ckpt_path, device="cpu")
    assert payload_core["best_epoch"] == payload_facade["best_epoch"] == 1

    probe_rgb = rng.integers(60, 200, size=(224, 224, 3), dtype=np.uint8)
    roi_a, mask_a, prob_a = unet_core.crop_roi_with_mini_unet(probe_rgb, model_core, device="cpu", use_amp=False)
    roi_b, mask_b, prob_b = unet_seg.crop_roi_with_mini_unet(probe_rgb, model_facade, device="cpu", use_amp=False)
    assert np.array_equal(mask_a, mask_b)
    assert np.allclose(prob_a, prob_b, atol=0.0)
    assert roi_a.bbox == roi_b.bbox
    assert np.array_equal(roi_a.image, roi_b.image)


def test_split_module_computation_contracts_match_fixed_synthetic_inputs(tmp_path: Path) -> None:
    """Verify extracted image_artifacts, palms_soles_audit, baselines, and eda_impact contracts."""
    rgb = np.full((224, 224, 3), 175, dtype=np.uint8)
    rgb[:30, :30] = 6
    rgb[80:144, 80:144] = (65, 40, 35)
    mask = np.zeros((224, 224), dtype=np.uint8)
    mask[80:144, 80:144] = 1

    cues_direct = error_image_artifacts.compute_image_artifact_cues(rgb, mask)
    cues_facade = error_analysis.compute_image_artifact_cues(rgb, mask)
    assert cues_direct == cues_facade
    assert cues_direct.mask_area_ratio == pytest.approx((64 * 64) / (224 * 224), abs=1e-6)

    cropped = error_image_artifacts.crop_mask_to_bbox(mask, (80, 80, 144, 144))
    assert cropped.shape == (224, 224)
    assert int(cropped.min()) == 1 and int(cropped.max()) == 1

    torch.manual_seed(7)
    mm = MultimodalLesionClassifier(
        backbone_name="resnet18",
        metadata_dim=6,
        num_classes=len(CLASS_NAMES),
        pretrained=False,
        modality_dropout_p=0.0,
    ).eval()
    imgs = [rgb, np.full((224, 224, 3), 140, dtype=np.uint8)]
    meta = np.array([[0.1, 1.0, 0.0, 0.5, 0.0, 1.0], [-0.4, 0.0, 1.0, 0.0, 1.0, 0.0]], dtype=np.float32)
    feats = audits_palms_soles_audit.extract_multimodal_tta_visual_features(
        mm, imgs, backbone_name="resnet18", device=torch.device("cpu"), use_tta=False
    )
    logits_a = audits_palms_soles_audit.score_multimodal_from_cached_features(
        mm, feats, meta, device=torch.device("cpu")
    )
    logits_b = error_analysis.score_multimodal_from_cached_features(mm, feats, meta, device=torch.device("cpu"))
    assert np.array_equal(logits_a, logits_b)

    split_df = pd.DataFrame({"image": ["IMG_1", "IMG_2"], "label": ["MEL", "NV"]})
    ids, y = baselines.validate_split_df_targets(split_df)
    assert ids.tolist() == ["IMG_1", "IMG_2"]
    assert y.tolist() == [CLASS_TO_IDX["MEL"], CLASS_TO_IDX["NV"]]
    aligned = baselines.align_class_probabilities(np.array([[0.7, 0.3], [0.2, 0.8]]), np.array([0, 1]))
    assert aligned.shape == (2, len(CLASS_NAMES))
    assert aligned[0, 0] == pytest.approx(0.7) and aligned[1, 1] == pytest.approx(0.8)

    bad_df = pd.DataFrame({"experiment_id": ["only_one"], "val_balanced_accuracy": [0.5], "val_macro_f1": [0.5]})
    with pytest.raises(ValueError, match="Schema mismatch"):
        eda_impact.plot_eda_vs_no_eda_comparison(bad_df, tmp_path / "bad.png")
    with pytest.raises(ValueError, match="Schema mismatch"):
        eda_impact.plot_eda_vs_no_eda_macro_f1(bad_df, tmp_path / "bad_f1.png")


def test_shared_io_utils_preserves_precision_newlines_key_order_and_temp_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify save_csv_atomically and save_json_atomically preserve exact output contracts and clean up temps."""
    csv_path = tmp_path / "metrics.csv"
    df_initial = pd.DataFrame([{"label": "Cũ", "score": 0.123456789}])
    save_csv_atomically(df_initial, csv_path)
    df_updated = pd.DataFrame([{"label": "Mới", "score": 0.987654321}])
    save_csv_atomically(df_updated, csv_path)
    reloaded = pd.read_csv(csv_path)
    assert reloaded.loc[0, "label"] == "Mới"
    assert float(reloaded.loc[0, "score"]) == pytest.approx(0.987654321, rel=0.0, abs=1e-12)
    assert list(tmp_path.glob(".*.tmp*")) == []

    strict_json = tmp_path / "strict.json"
    raw_payload = {
        "z_nan": float("nan"),
        "a_val": np.float64(0.3141592653589793),
        "b_int": np.int64(42),
        "c_bool": np.bool_(True),
        "d_path": Path("models/referral_config.json"),
        "e_vi": "Chuyển khám",
    }
    assert sanitize_json_value(raw_payload)["z_nan"] is None
    save_json_atomically(raw_payload, strict_json)
    strict_text = strict_json.read_text(encoding="utf-8")
    assert strict_text.endswith("\n")
    assert "Chuyển khám" in strict_text
    strict_parsed = json.loads(strict_text)
    assert list(strict_parsed.keys()) == sorted(strict_parsed.keys())
    assert strict_parsed["a_val"] == pytest.approx(0.3141592653589793, rel=0.0, abs=1e-15)
    assert strict_parsed["z_nan"] is None

    cal_json = tmp_path / "cal.json"
    cal_payload = {"temperature": 0.974349, "model_id": "m1", "a_last": 1}
    save_json_atomically(
        cal_payload,
        cal_json,
        sanitize=False,
        sort_keys=False,
        ensure_ascii=False,
        allow_nan=True,
        trailing_newline=True,
    )
    cal_text = cal_json.read_text(encoding="utf-8")
    assert cal_text.endswith("\n")
    assert list(json.loads(cal_text).keys()) == ["temperature", "model_id", "a_last"]

    prov_json = tmp_path / "prov.json"
    save_json_atomically(
        {"b": "Tiếng Việt", "a": 1},
        prov_json,
        sanitize=False,
        sort_keys=True,
        ensure_ascii=True,
        allow_nan=True,
        trailing_newline=False,
        suffix=".tmp.json",
    )
    prov_text = prov_json.read_text(encoding="utf-8")
    assert not prov_text.endswith("\n")
    assert "\\u" in prov_text

    def _fail_replace(src: object, dst: object) -> None:
        _ = (src, dst)
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", _fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        save_csv_atomically(df_initial, csv_path)
    with pytest.raises(OSError, match="simulated replace failure"):
        save_json_atomically({"k": 1}, strict_json)

    assert pd.read_csv(csv_path).loc[0, "label"] == "Mới"
    assert json.loads(strict_json.read_text(encoding="utf-8"))["b_int"] == 42
    assert list(tmp_path.glob(".*.tmp*")) == []

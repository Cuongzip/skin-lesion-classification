"""Tests for evaluation presentation helpers, locked evaluation tables, and 6-notebook references."""

from __future__ import annotations

import json
import re
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest

from src.config import CLASS_NAMES, FIGURES_DIR, PROJECT_ROOT, TABLES_DIR
from src.notebook_style import (
    compute_ba_drop_attribution,
    format_ci_interval,
    format_signed_pp,
)

EXPECTED_NOTEBOOK_ORDER: tuple[str, ...] = (
    "01_eda.ipynb",
    "02_features.ipynb",
    "03_models.ipynb",
    "04_evaluation.ipynb",
    "05_error_analysis.ipynb",
    "06_bonus_unet_segmentation.ipynb",
)


def test_format_signed_pp_and_format_ci_interval() -> None:
    assert format_signed_pp(2.054) == "+2.05"
    assert format_signed_pp(-1.124) == "-1.12"
    assert format_signed_pp(-0.0001) == "+0.00"
    assert format_signed_pp(None) == "-"
    assert format_signed_pp(float("nan")) == "-"
    assert format_signed_pp(float("inf")) == "-"

    assert format_ci_interval(0.52275, 0.46534, 0.59800) == "0.5228 [0.4653, 0.5980]"
    assert format_ci_interval(0.52275, 0.46534, 0.59800, as_percent=True) == "52.28% [46.53%, 59.80%]"
    assert format_ci_interval(0.5, float("nan"), 0.7) == "-"


def test_compute_ba_drop_attribution_matches_locked_artifacts() -> None:
    eda_df = pd.read_csv(TABLES_DIR / "eda_vs_no_eda_comparison.csv")
    ens_row = eda_df.loc[eda_df["experiment_id"] == "dl_eda_full_pipeline_tuned_ensemble"].iloc[0]
    per_cls = pd.read_csv(TABLES_DIR / "test_per_class_metrics.csv")
    summary = json.loads((TABLES_DIR / "test_evaluation_summary.json").read_text(encoding="utf-8"))

    val_recalls = {cls_name: float(ens_row[f"val_{cls_name.lower()}_recall"]) for cls_name in CLASS_NAMES}
    test_recalls = {str(r.class_name): float(r.recall) for r in per_cls.itertuples(index=False)}
    support_imgs = {str(r.class_name): int(r.support_images) for r in per_cls.itertuples(index=False)}
    support_les = {str(r.class_name): int(r.support_lesions) for r in per_cls.itertuples(index=False)}

    attr = compute_ba_drop_attribution(
        val_recalls,
        test_recalls,
        class_names=CLASS_NAMES,
        support_images=support_imgs,
        support_lesions=support_les,
    )

    assert list(attr["class_name"]) == list(CLASS_NAMES)
    total_drop_pp = float(attr["ba_drop_contribution_pp"].sum())
    val_ba_from_recalls = float(np.mean(list(val_recalls.values())))
    test_ba_exact = float(summary["multiclass_summary"]["balanced_accuracy"])
    table31_delta_pp = (test_ba_exact - val_ba_from_recalls) * 100.0
    assert np.isclose(table31_delta_pp, -total_drop_pp, atol=1e-9)
    assert format_signed_pp(table31_delta_pp) == "-13.05"
    assert f"{total_drop_pp:.2f}" == "13.05"
    assert np.isclose(float(attr["ba_drop_share_pct"].sum()), 100.0, atol=1e-9)

    rare3_share = float(attr.loc[attr["class_name"].isin(["DF", "VASC", "SCC"]), "ba_drop_share_pct"].sum())
    assert 97.5 <= rare3_share <= 98.5

    with pytest.raises(KeyError, match="Missing class recalls"):
        compute_ba_drop_attribution({"MEL": 0.5}, test_recalls)


def test_locked_evaluation_tables_invariants() -> None:
    summary = json.loads((TABLES_DIR / "test_evaluation_summary.json").read_text(encoding="utf-8"))
    per_cls = pd.read_csv(TABLES_DIR / "test_per_class_metrics.csv")
    cm_counts = pd.read_csv(TABLES_DIR / "test_confusion_matrix_counts.csv")
    tradeoff_val = pd.read_csv(TABLES_DIR / "referral_tradeoff_val.csv")

    assert list(per_cls["class_name"]) == list(CLASS_NAMES)
    cm_vals = cm_counts[CLASS_NAMES].to_numpy(dtype=np.int64)
    assert int(cm_vals.sum()) == 2575
    assert np.isclose(
        float(per_cls["recall"].mean()), float(summary["multiclass_summary"]["balanced_accuracy"]), atol=1e-6
    )
    assert np.isclose(float(per_cls["f1"].mean()), float(summary["multiclass_summary"]["macro_f1"]), atol=1e-6)

    rm = summary["referral_metrics"]
    assert rm["tp"] + rm["fp"] + rm["tn"] + rm["fn"] == 2575
    assert rm["referred_count"] == 1301
    assert rm["fn"] == 102
    assert rm["mel_total_count"] - rm["mel_referred_count"] == 86

    feasible = tradeoff_val.loc[tradeoff_val["malignant_sensitivity"] >= 0.90]
    val_tau = float(feasible.loc[feasible["threshold"].idxmax(), "threshold"])
    assert np.isclose(val_tau, float(summary["tau_star"]), atol=1e-9)

    for fig_name in ("referral_tradeoff_val.png", "test_confusion_matrix.png", "test_bootstrap_ci_forest.png"):
        assert (FIGURES_DIR / fig_name).is_file()


def test_04_evaluation_one_display_per_code_cell_and_consistent_ba_delta() -> None:
    nb_path = PROJECT_ROOT / "notebooks" / "04_evaluation.ipynb"
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)

    html_blobs: list[str] = []
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        outputs = cell.get("outputs", [])
        n_html = sum(1 for o in outputs if "text/html" in o.get("data", {}))
        n_png = sum(1 for o in outputs if "image/png" in o.get("data", {}))
        assert n_html + n_png == 1, f"04_evaluation cell {idx} should render exactly 1 table or chart."
        assert idx + 1 < len(nb.cells) and nb.cells[idx + 1].cell_type == "markdown", (
            f"04_evaluation code cell {idx} must be immediately followed by a markdown cell."
        )
        for out in outputs:
            if "text/html" in out.get("data", {}):
                raw_html = out["data"]["text/html"]
                html_blobs.append("".join(raw_html) if isinstance(raw_html, list) else str(raw_html))

    combined_html = "\n".join(html_blobs)
    assert "-13.05 đpt" in combined_html
    assert "xấp xỉ 13.05 đpt" in combined_html
    assert "-13.04" not in combined_html
    assert "NaN" not in combined_html


def test_six_notebook_sequence_hygiene_and_references() -> None:
    nb_dir = PROJECT_ROOT / "notebooks"
    actual_nbs = tuple(sorted(p.name for p in nb_dir.glob("*.ipynb")))
    assert actual_nbs == EXPECTED_NOTEBOOK_ORDER

    personal_path_re = re.compile(r"C:\\\\Users|D:\\\\learnspace|C:/Users|D:/learnspace|/content/drive")
    internal_code_re = re.compile(r"\b(?:W[0-8]\.[0-9]|H[1-5]|SP ?[0-9]+)\b")

    for nb_name in EXPECTED_NOTEBOOK_ORDER:
        nb_path = nb_dir / nb_name
        nb = nbformat.read(nb_path, as_version=4)
        nbformat.validate(nb)

        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        assert [c.execution_count for c in code_cells] == list(range(1, len(code_cells) + 1))

        for cell in nb.cells:
            src = str(cell.source)
            assert not personal_path_re.search(src), f"Personal path in {nb_name}"
            if cell.cell_type == "markdown":
                assert "\u2014" not in src, f"Em dash found in {nb_name}"
                assert not internal_code_re.search(src), f"Internal code found in {nb_name}"
            else:
                for out in cell.get("outputs", []):
                    assert out.get("output_type") != "error", f"Error output in {nb_name}"
                    assert not personal_path_re.search(json.dumps(out, ensure_ascii=False)), (
                        f"Personal path in output of {nb_name}"
                    )

    readme_text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "\u2014" not in readme_text
    assert not internal_code_re.search(readme_text)
    assert "04_error_analysis.ipynb" not in readme_text
    assert "05_bonus_unet_segmentation.ipynb" not in readme_text
    assert "bánh xe" not in readme_text.lower()

    # Verify every relative Markdown file link in README.md resolves inside PROJECT_ROOT.
    for target in re.findall(r"\]\(([^)]+)\)", readme_text):
        if target.startswith(("http://", "https://", "#")):
            continue
        clean_target = target.split("#", 1)[0]
        resolved = (PROJECT_ROOT / Path(clean_target)).resolve()
        assert resolved.exists(), f"Broken README link: {target}"
    for nb_name in EXPECTED_NOTEBOOK_ORDER:
        assert f"notebooks/{nb_name}" in readme_text

    # Verify synced notebook paths in reports/assignment/task_assignment.md.
    task_assign = (PROJECT_ROOT / "reports" / "assignment" / "task_assignment.md").read_text(encoding="utf-8")
    assert "notebooks/04_error_analysis.ipynb" not in task_assign
    assert "notebooks/05_bonus_unet_segmentation.ipynb" not in task_assign
    assert "notebooks/05_error_analysis.ipynb" in task_assign
    assert "notebooks/06_bonus_unet_segmentation.ipynb" in task_assign

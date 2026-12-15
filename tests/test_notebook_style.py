"""Unit tests for shared notebook table styling and publication plot utilities."""

from __future__ import annotations

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.notebook_style import (
    OKABE_ITO_PALETTE,
    apply_publication_style,
    format_p_value,
    style_table,
)


def test_style_table_hides_range_index_and_locks_alignment() -> None:
    df = pd.DataFrame(
        {
            "model": ["ConvNeXt-Tiny + Meta H3", "EfficientNet-B0"],
            "n_samples": [2448, 2575],
            "val_bal_acc": [0.6296, 0.6015],
            "argmax_preserved": [True, False],
        }
    )
    html = style_table(df, caption="Test summary").to_html()

    assert 'id="T_' in html
    assert '<table border="1" class="dataframe">' not in html
    assert '<tr style="text-align: right;">' not in html
    assert "row_heading" not in html

    # Column 0 (model) and Column 3 (argmax_preserved -> Có/Không) must align left.
    assert re.search(r"#T_[0-9a-f]+\s+th\.col0\s*\{[^}]*text-align:\s*left", html)
    assert re.search(r"#T_[0-9a-f]+\s+td\.col0\s*\{[^}]*text-align:\s*left", html)
    assert re.search(r"#T_[0-9a-f]+\s+th\.col3\s*\{[^}]*text-align:\s*left", html)
    assert re.search(r"#T_[0-9a-f]+\s+td\.col3\s*\{[^}]*text-align:\s*left", html)
    assert ">Có<" in html
    assert ">Không<" in html

    # Column 1 (int) and Column 2 (float) must align right with tabular-nums.
    assert re.search(r"#T_[0-9a-f]+\s+th\.col1\s*\{[^}]*text-align:\s*right", html)
    assert re.search(r"#T_[0-9a-f]+\s+td\.col1\s*\{[^}]*text-align:\s*right[^}]*tabular-nums", html)
    assert re.search(r"#T_[0-9a-f]+\s+th\.col2\s*\{[^}]*text-align:\s*right", html)
    assert re.search(r"#T_[0-9a-f]+\s+td\.col2\s*\{[^}]*text-align:\s*right[^}]*tabular-nums", html)
    assert ">2,448<" in html
    assert ">0.6296<" in html


def test_style_table_flattens_crosstab_and_multiindex_without_two_tier_header() -> None:
    raw = pd.DataFrame(
        {
            "split": ["train", "train", "val", "val"],
            "source": ["HAM", "BCN", "HAM", "BCN"],
            "label": ["MEL", "NV", "MEL", "BCC"],
        }
    )
    ct = pd.crosstab([raw["split"], raw["source"]], raw["label"])
    html = style_table(ct, caption="Split x Source x Label").to_html()

    thead_match = re.search(r"<thead>(.*?)</thead>", html, flags=re.DOTALL)
    assert thead_match is not None
    assert thead_match.group(1).count("<tr") == 1
    assert "Tập dữ liệu" in thead_match.group(1)
    assert "Nguồn bệnh viện" in thead_match.group(1)


def test_style_table_preserves_long_strings_formats_lr_pvalue_nan_and_uuid() -> None:
    long_desc = "Cắt ROI tự động Mini U-Net (+15% biên, fallback khi diện tích mặt nạ dưới 3% hoặc vượt ngưỡng 92%)"
    assert len(long_desc) > 80

    df = pd.DataFrame(
        {
            "experiment": [long_desc, "Baseline"],
            "lr": [2.6866715986911242e-05, 1e-3],
            "p_value": [0.0, 0.04512],
            "roi_bbox_iou_vs_gt": [np.nan, 0.9303],
        }
    )

    with pd.option_context("display.max_colwidth", 50):
        html_a = style_table(df, caption="Precision & Formatting").to_html()
        html_b = style_table(df, caption="Precision & Formatting").to_html()

    assert html_a == html_b
    assert long_desc in html_a
    assert "..." not in html_a
    assert ">2.69e-05<" in html_a
    assert ">1.00e-03<" in html_a
    assert ">&lt; 1e-300<" in html_a
    assert ">0.0451<" in html_a
    assert ">-<" in html_a
    assert ">0.9303<" in html_a


def test_format_p_value_and_apply_publication_style() -> None:
    assert format_p_value(0.0) == "< 1e-300"
    assert format_p_value(0.0, include_prefix=True) == "p < 1e-300"
    assert format_p_value(1.23e-6) == "1.23e-06"
    assert format_p_value(0.02349) == "0.0235"
    assert format_p_value(np.nan) == "-"
    assert format_p_value(None, include_prefix=True) == "p = nan"

    apply_publication_style(figure_dpi=110, savefig_dpi=300)
    assert plt.rcParams["axes.spines.top"] is False
    assert plt.rcParams["axes.spines.right"] is False
    assert plt.rcParams["figure.dpi"] == 110
    assert plt.rcParams["savefig.dpi"] == 300
    assert "DejaVu Sans" in plt.rcParams["font.sans-serif"]
    assert OKABE_ITO_PALETTE["blue"] == "#0072B2"

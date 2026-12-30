"""Standalone 300 DPI grouped bar charts for controlled 2x2 No-EDA vs EDA comparison."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR
from src.notebook_style import OKABE_ITO_PALETTE, apply_publication_style
from src.utils import ensure_dir

DEFAULT_EDA_COMPARISON_FIG_PATH: Final[Path] = FIGURES_DIR / "eda_vs_no_eda_comparison.png"
DEFAULT_EDA_MACRO_F1_FIG_PATH: Final[Path] = FIGURES_DIR / "eda_vs_no_eda_comparison_macro_f1.png"


@dataclass(frozen=True)
class Cnn2x2ChartSpec:
    """Explicit 4-bar 2x2 column mapping for one multimodal architecture on the 3x4 comparison charts."""

    backbone_name: str
    display_label: str
    raw_default_id: str
    raw_tuned_id: str
    eda_default_id: str
    eda_tuned_id: str


CNN_2X2_CHART_GROUPS: Final[tuple[Cnn2x2ChartSpec, ...]] = (
    Cnn2x2ChartSpec(
        backbone_name="efficientnet_b0",
        display_label="EfficientNet-B0 + Meta",
        raw_default_id="dl_raw_effb0_meta_no_eda",
        raw_tuned_id="dl_raw_effb0_meta_tuned",
        eda_default_id="dl_eda_effb0_meta_balanced",
        eda_tuned_id="dl_eda_effb0_meta_tuned",
    ),
    Cnn2x2ChartSpec(
        backbone_name="resnet50",
        display_label="ResNet-50 + Meta",
        raw_default_id="dl_raw_resnet50_meta_no_eda",
        raw_tuned_id="dl_raw_resnet50_meta_tuned",
        eda_default_id="dl_eda_resnet50_meta_balanced",
        eda_tuned_id="dl_eda_resnet50_meta_tuned",
    ),
    Cnn2x2ChartSpec(
        backbone_name="convnext_tiny",
        display_label="ConvNeXt-Tiny + Meta",
        raw_default_id="dl_raw_convnext_meta_no_eda",
        raw_tuned_id="dl_raw_convnext_meta_tuned",
        eda_default_id="dl_eda_convnext_meta_balanced",
        eda_tuned_id="dl_eda_convnext_meta_tuned",
    ),
)

CNN_2X2_BAR_SPECS: Final[tuple[tuple[str, str, str, str | None], ...]] = (
    ("raw_default_id", "Không EDA, không tinh chỉnh", "#64748B", None),
    ("raw_tuned_id", "Không EDA, có tinh chỉnh", OKABE_ITO_PALETTE["orange"], "\\\\\\"),
    ("eda_default_id", "Có EDA, không tinh chỉnh", OKABE_ITO_PALETTE["blue"], None),
    ("eda_tuned_id", "Có EDA, có tinh chỉnh", OKABE_ITO_PALETTE["bluish_green"], "///"),
)


def compute_shared_cnn_2x2_ylim(df: pd.DataFrame) -> float:
    """Compute a shared upper percentage axis limit (>= 75%) across Balanced Accuracy and Macro-F1."""
    by_id = df.set_index("experiment_id")
    values_pct: list[float] = []
    for group in CNN_2X2_CHART_GROUPS:
        for attr_name, _, _, _ in CNN_2X2_BAR_SPECS:
            eid = getattr(group, attr_name)
            values_pct.append(float(by_id.loc[eid, "val_balanced_accuracy"]) * 100.0)
            values_pct.append(float(by_id.loc[eid, "val_macro_f1"]) * 100.0)
    peak = max(values_pct)
    return float(max(75.0, math.ceil((peak + 11.0) / 5.0) * 5.0))


def plot_cnn_2x2_metric_chart(
    df: pd.DataFrame,
    output_path: Path,
    *,
    metric_col: Literal["val_balanced_accuracy", "val_macro_f1"],
    y_label_vi: str,
    title_vi: str,
    dpi: int = 300,
    y_max_pct: float | None = None,
    validator: Callable[[pd.DataFrame], None] | None = None,
) -> Path:
    """Render a standalone 300 DPI 3-model x 4-bar grouped percentage chart on val."""
    if validator is not None:
        validator(df)
    apply_publication_style(figure_dpi=150, savefig_dpi=max(int(dpi), 300))
    by_id = df.set_index("experiment_id")

    target = Path(output_path)
    ensure_dir(target.parent)
    export_dpi = max(int(dpi), 300)
    upper_pct = compute_shared_cnn_2x2_ylim(df) if y_max_pct is None else float(y_max_pct)

    fig, ax = plt.subplots(figsize=(11.8, 5.9), dpi=export_dpi, layout="constrained")
    try:
        n_groups = len(CNN_2X2_CHART_GROUPS)
        x = np.arange(n_groups, dtype=np.float64) * 1.18
        bar_w = 0.215
        offsets = (-1.5 * bar_w - 0.015, -0.5 * bar_w - 0.005, 0.5 * bar_w + 0.005, 1.5 * bar_w + 0.015)

        for (attr_name, legend_label, color, hatch), offset in zip(CNN_2X2_BAR_SPECS, offsets, strict=True):
            vals_pct = [float(by_id.loc[getattr(g, attr_name), metric_col]) * 100.0 for g in CNN_2X2_CHART_GROUPS]
            bars = ax.bar(
                x + offset,
                vals_pct,
                width=bar_w,
                color=color,
                edgecolor="#0F172A",
                linewidth=0.75,
                hatch=hatch,
                label=legend_label,
                zorder=3,
            )
            txt_color = (
                "#1E293B"
                if color == "#64748B"
                else (
                    "#9A5B00"
                    if color == OKABE_ITO_PALETTE["orange"]
                    else ("#005587" if color == OKABE_ITO_PALETTE["blue"] else "#006D5B")
                )
            )
            for bar, pct_val in zip(bars, vals_pct, strict=True):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    pct_val + 1.05,
                    f"{pct_val:.2f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.6,
                    fontweight="bold",
                    color=txt_color,
                )

        ax.set_xticks(x)
        ax.set_xticklabels([g.display_label for g in CNN_2X2_CHART_GROUPS], fontsize=10.5, fontweight="bold")
        ax.set_xlim(x[0] - 0.62, x[-1] + 0.62)
        ax.set_ylim(0.0, upper_pct)
        ax.set_ylabel(y_label_vi, fontsize=10.2)
        ax.set_title(title_vi, fontsize=11.4, fontweight="bold", pad=44)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.015),
            ncol=2,
            frameon=False,
            fontsize=9.2,
            columnspacing=1.8,
            handlelength=2.1,
        )
        ax.grid(axis="y", alpha=0.28, linestyle="--", zorder=1)
        ax.set_axisbelow(True)
        fig.savefig(target, dpi=export_dpi, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)

    return target


def plot_eda_vs_no_eda_comparison(
    df: pd.DataFrame,
    output_path: Path = DEFAULT_EDA_COMPARISON_FIG_PATH,
    *,
    dpi: int = 300,
    y_max_pct: float | None = None,
    validator: Callable[[pd.DataFrame], None] | None = None,
) -> Path:
    """Plot standalone 300 DPI 3-multimodal-model x 4-bar Balanced Accuracy (%) chart on val."""
    return plot_cnn_2x2_metric_chart(
        df,
        output_path,
        metric_col="val_balanced_accuracy",
        y_label_vi="Balanced Accuracy trên tập thẩm định (%)",
        title_vi="So sánh Balanced Accuracy (%) trên tập thẩm định giữa Không EDA và Có EDA (Ảnh + Siêu dữ liệu)",
        dpi=dpi,
        y_max_pct=y_max_pct,
        validator=validator,
    )


def plot_eda_vs_no_eda_macro_f1(
    df: pd.DataFrame,
    output_path: Path = DEFAULT_EDA_MACRO_F1_FIG_PATH,
    *,
    dpi: int = 300,
    y_max_pct: float | None = None,
    validator: Callable[[pd.DataFrame], None] | None = None,
) -> Path:
    """Plot standalone 300 DPI 3-multimodal-model x 4-bar Macro-F1 (%) chart on val sharing y-axis scale."""
    return plot_cnn_2x2_metric_chart(
        df,
        output_path,
        metric_col="val_macro_f1",
        y_label_vi="Macro-F1 trên tập thẩm định (%)",
        title_vi="So sánh Macro-F1 (%) trên tập thẩm định giữa Không EDA và Có EDA (Ảnh + Siêu dữ liệu)",
        dpi=dpi,
        y_max_pct=y_max_pct,
        validator=validator,
    )


_compute_shared_cnn_2x2_ylim = compute_shared_cnn_2x2_ylim
_plot_cnn_2x2_metric_chart = plot_cnn_2x2_metric_chart

"""Shared publication-grade plotting and deterministic HTML table styling for notebooks."""

from __future__ import annotations

import hashlib
import html
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.io.formats.style import Styler

from src.config import CLASS_NAMES

OKABE_ITO_PALETTE: Final[dict[str, str]] = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "bluish_green": "#009E73",
    "dark_teal": "#006D5B",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "reddish_purple": "#CC79A7",
    "yellow": "#F0E442",
    "neutral": "#595959",
    "dark": "#0F172A",
    "target_red": "#B91C1C",
}

CLASS_PALETTE: Final[dict[str, str]] = {
    "MEL": "#D55E00",
    "NV": "#0072B2",
    "BCC": "#CC79A7",
    "AK": "#E69F00",
    "BKL": "#56B4E9",
    "DF": "#009E73",
    "VASC": "#8C564B",
    "SCC": "#7F3C8D",
}

SOURCE_DISPLAY_LABELS: Final[dict[str, str]] = {
    "HAM": "HAM",
    "BCN": "BCN",
    "MSK": "MSK",
    "Unknown_Source": "Không rõ nguồn",
}

SOURCE_PALETTE: Final[dict[str, str]] = {
    "HAM": "#0072B2",
    "BCN": "#D55E00",
    "MSK": "#009E73",
    "Unknown_Source": "#8C8C8C",
    "Không rõ nguồn": "#8C8C8C",
}

DEFAULT_COLUMN_LABELS: Final[dict[str, str]] = {
    "metric": "Chỉ tiêu",
    "value": "Giá trị",
    "field": "Trường kiểm tra",
    "column": "Cột dữ liệu",
    "missing_count": "Số dòng khuyết",
    "missing_pct": "Tỷ lệ khuyết (%)",
    "non_null_count": "Số dòng hợp lệ",
    "n_unique": "Số giá trị duy nhất",
    "label": "Lớp",
    "class": "Lớp",
    "clinical_group": "Nhóm lâm sàng",
    "split": "Tập dữ liệu",
    "source": "Nguồn bệnh viện",
    "anatom_site_general": "Vị trí giải phẫu",
    "age_band": "Nhóm tuổi",
    "sex": "Giới tính",
    "total_count": "Tổng ảnh",
    "total_pct": "Tỷ trọng (%)",
    "train_count": "Train",
    "val_count": "Val",
    "test_count": "Test",
    "unique_clusters": "Số cụm tổn thương",
    "imbalance_vs_min": "Tỷ lệ lệch (:1)",
    "n_images": "Số ảnh",
    "n_samples": "Số mẫu",
    "n_masks": "Số mặt nạ",
    "n_obs": "Số mẫu",
    "count": "Số lượng",
    "pct": "Tỷ lệ (%)",
    "val_bal_acc": "Val Bal Acc",
    "val_balanced_accuracy": "Val Bal Acc",
    "val_macro_f1": "Val Macro-F1",
    "val_mel_recall": "Val MEL Recall",
    "val_df_recall": "Val DF Recall",
    "val_vasc_recall": "Val VASC Recall",
    "val_malignant_auc": "Val Mal AUC",
    "val_malignant_roc_auc": "Val Mal AUC",
    "val_accuracy": "Val Accuracy",
    "train_time_min": "Thời gian (phút)",
    "best_epoch": "Best Epoch",
    "infer_time_sec": "Suy luận (s)",
    "infer_ms_per_image": "Độ trễ (ms/ảnh)",
    "infer_ms_per_img": "Độ trễ (ms/ảnh)",
    "epoch_time_sec": "Thời gian (s)",
    "lr": "Learning rate",
    "p_value": "p-value",
    "argmax_preserved": "Bảo toàn argmax",
    "requires_gt_mask": "Cần mặt nạ gốc",
    "fallback_rate_pct": "Tỷ lệ fallback (%)",
    "fallback_pct": "Tỷ lệ fallback (%)",
    "pred_fallback_rate_pct": "Fallback dự đoán (%)",
    "gt_fallback_rate_pct": "Fallback gốc (%)",
    "temperature": "Nhiệt độ (T)",
    "ece": "ECE",
    "mce": "MCE",
    "nll": "NLL",
    "brier": "Brier",
    "roi_bbox_iou_vs_gt": "ROI BBox IoU",
    "support_val": "Số mẫu (val)",
    "support_images": "Số ảnh",
    "support_lesions": "Số cụm tổn thương",
    "class_name": "Lớp",
}


def apply_publication_style(*, figure_dpi: int = 110, savefig_dpi: int = 300) -> None:
    """Apply consistent publication-grade Matplotlib styling and colorblind-safe defaults."""
    plt.rcParams.update(
        {
            "figure.dpi": int(figure_dpi),
            "savefig.dpi": int(savefig_dpi),
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 8.8,
            "figure.titlesize": 12.2,
            "figure.titleweight": "bold",
        }
    )


def format_p_value(
    p_value: float | None,
    *,
    include_prefix: bool = False,
    na_rep: str = "-",
) -> str:
    """Format statistical p-values safely without printing 0.0 for underflowed chi-square results."""
    if p_value is None:
        return "p = nan" if include_prefix else na_rep
    try:
        val = float(p_value)
    except (TypeError, ValueError):
        return "p = nan" if include_prefix else na_rep

    if not np.isfinite(val):
        return "p = nan" if include_prefix else na_rep
    if val <= 0.0 or val < 1e-300:
        return "p < 1e-300" if include_prefix else "< 1e-300"
    if val < 1e-3:
        return f"p = {val:.2e}" if include_prefix else f"{val:.2e}"
    return f"p = {val:.4f}" if include_prefix else f"{val:.4f}"


def format_bool_vi(value: Any, *, na_rep: str = "-") -> str:
    """Format boolean values in Vietnamese ('Có' / 'Không') while preserving missing markers."""
    if isinstance(value, (bool, np.bool_)):
        return "Có" if bool(value) else "Không"
    if value is None:
        return na_rep
    if isinstance(value, str):
        token = value.strip().lower()
        if token == "true":
            return "Có"
        if token == "false":
            return "Không"
        if token in {"", "nan", "none", "null", "na"}:
            return na_rep
        return value
    try:
        if bool(pd.isna(value)):
            return na_rep
    except (TypeError, ValueError):
        pass
    return "Có" if bool(value) else "Không"


def format_signed_pp(value: Any, *, decimals: int = 2, na_rep: str = "-") -> str:
    """Format a percentage-point delta with an explicit sign while avoiding '-0.00'."""
    if _is_missing_scalar(value):
        return na_rep
    try:
        num = float(value)
    except (TypeError, ValueError):
        return na_rep
    if not np.isfinite(num):
        return na_rep
    if abs(num) < 0.5 * (10.0 ** (-decimals)):
        num = 0.0
    return f"{num:+.{decimals}f}"


def format_ci_interval(
    point: float | None,
    ci_low: float | None,
    ci_high: float | None,
    *,
    as_percent: bool = False,
    decimals: int | None = None,
    na_rep: str = "-",
) -> str:
    """Format a point estimate alongside its confidence interval bounds."""
    vals = (point, ci_low, ci_high)
    if any(_is_missing_scalar(v) for v in vals):
        return na_rep
    try:
        p_val = float(point)  # type: ignore[arg-type]
        lo_val = float(ci_low)  # type: ignore[arg-type]
        hi_val = float(ci_high)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return na_rep
    if not (np.isfinite(p_val) and np.isfinite(lo_val) and np.isfinite(hi_val)):
        return na_rep

    scale = 100.0 if as_percent else 1.0
    suffix = "%" if as_percent else ""
    prec = (2 if as_percent else 4) if decimals is None else int(decimals)
    return f"{p_val * scale:.{prec}f}{suffix} [{lo_val * scale:.{prec}f}{suffix}, {hi_val * scale:.{prec}f}{suffix}]"


def compute_ba_drop_attribution(
    val_recalls: Mapping[str, float],
    test_recalls: Mapping[str, float],
    *,
    class_names: Sequence[str] = CLASS_NAMES,
    support_images: Mapping[str, int] | None = None,
    support_lesions: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Decompose the validation-to-test Balanced Accuracy gap into additive per-class recall terms."""
    ordered = [str(name) for name in class_names]
    if not ordered:
        raise ValueError("class_names must be non-empty.")

    missing_val = [name for name in ordered if name not in val_recalls]
    missing_test = [name for name in ordered if name not in test_recalls]
    if missing_val or missing_test:
        raise KeyError(f"Missing class recalls: val={missing_val}, test={missing_test}")

    k = float(len(ordered))
    val_vals = [float(val_recalls[name]) for name in ordered]
    test_vals = [float(test_recalls[name]) for name in ordered]
    if any(not np.isfinite(v) for v in (*val_vals, *test_vals)):
        raise ValueError("All val_recalls and test_recalls must be finite.")

    total_drop_pp = (float(np.mean(val_vals)) - float(np.mean(test_vals))) * 100.0
    rows: list[dict[str, Any]] = []
    for name, val_r, test_r in zip(ordered, val_vals, test_vals, strict=True):
        drop_contrib_pp = (val_r - test_r) / k * 100.0
        share_pct = (drop_contrib_pp / total_drop_pp * 100.0) if abs(total_drop_pp) > 1e-12 else float("nan")
        row: dict[str, Any] = {"class_name": name}
        if support_images is not None:
            row["support_images"] = int(support_images[name])
        if support_lesions is not None:
            row["support_lesions"] = int(support_lesions[name])
        row["val_recall"] = val_r
        row["test_recall"] = test_r
        row["recall_delta_pp"] = (test_r - val_r) * 100.0
        row["ba_drop_contribution_pp"] = drop_contrib_pp
        row["ba_drop_share_pct"] = share_pct
        rows.append(row)
    return pd.DataFrame(rows)


def _is_missing_scalar(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (list, tuple, dict, np.ndarray, pd.Series)):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _make_int_formatter(*, na_rep: str) -> Callable[[Any], str]:
    def _fmt(value: Any) -> str:
        if _is_missing_scalar(value):
            return na_rep
        if isinstance(value, str):
            return value
        num = float(value)
        if not np.isfinite(num):
            return na_rep
        return f"{int(round(num)):,}"

    return _fmt


def _make_float_formatter(decimals: int, *, na_rep: str) -> Callable[[Any], str]:
    def _fmt(value: Any) -> str:
        if _is_missing_scalar(value):
            return na_rep
        if isinstance(value, str):
            return value
        num = float(value)
        if not np.isfinite(num):
            return na_rep
        return f"{num:.{decimals}f}"

    return _fmt


def _make_pct_formatter(decimals: int = 2, *, na_rep: str) -> Callable[[Any], str]:
    def _fmt(value: Any) -> str:
        if _is_missing_scalar(value):
            return na_rep
        if isinstance(value, str):
            return value
        num = float(value)
        if not np.isfinite(num):
            return na_rep
        return f"{num:.{decimals}f}%"

    return _fmt


def _make_sci_formatter(decimals: int = 2, *, na_rep: str) -> Callable[[Any], str]:
    def _fmt(value: Any) -> str:
        if _is_missing_scalar(value):
            return na_rep
        if isinstance(value, str):
            return value
        num = float(value)
        if not np.isfinite(num):
            return na_rep
        return f"{num:.{decimals}e}"

    return _fmt


def _make_p_value_formatter(*, na_rep: str) -> Callable[[Any], str]:
    def _fmt(value: Any) -> str:
        if _is_missing_scalar(value):
            return na_rep
        if isinstance(value, str):
            return value
        return html.escape(format_p_value(float(value), include_prefix=False, na_rep=na_rep), quote=False)

    return _fmt


def _make_object_formatter(float_decimals: int, *, na_rep: str) -> Callable[[Any], str]:
    def _fmt(value: Any) -> str:
        if _is_missing_scalar(value):
            return na_rep
        if isinstance(value, (bool, np.bool_)):
            return "Có" if bool(value) else "Không"
        if isinstance(value, (int, np.integer)):
            return f"{int(value):,}"
        if isinstance(value, (float, np.floating)):
            num = float(value)
            return na_rep if not np.isfinite(num) else f"{num:.{float_decimals}f}"
        return str(value)

    return _fmt


def _col_matches(orig_col: str, disp_col: str, target_cols: Sequence[str] | None) -> bool:
    return bool(target_cols and (orig_col in target_cols or disp_col in target_cols))


def style_table(
    df: pd.DataFrame,
    *,
    caption: str | None = None,
    rename_cols: Mapping[str, str] | None = None,
    use_default_labels: bool = True,
    formats: Mapping[str, str | Callable[[Any], str]] | None = None,
    int_cols: Sequence[str] | None = None,
    float_cols: Sequence[str] | None = None,
    pct_cols: Sequence[str] | None = None,
    sci_cols: Sequence[str] | None = None,
    p_value_cols: Sequence[str] | None = None,
    bool_cols: Sequence[str] | None = None,
    text_cols: Sequence[str] | None = None,
    numeric_cols: Sequence[str] | None = None,
    float_decimals: int = 4,
    hide_index: bool = True,
    na_rep: str = "-",
    uuid: str | None = None,
    max_text_width: str | None = None,
) -> Styler:
    """Format a DataFrame into a deterministic, alignment-locked pandas Styler for notebooks and GitHub."""
    work = df.copy()

    if isinstance(work.columns, pd.MultiIndex):
        work.columns = [
            " / ".join(str(part).strip() for part in col if str(part).strip() != "")
            for col in work.columns.to_flat_index()
        ]

    if hide_index:
        # Flatten meaningful indexes (crosstab, MultiIndex, named index) while discarding bare RangeIndex.
        has_meaningful_index = (
            isinstance(work.index, pd.MultiIndex)
            or work.index.name is not None
            or not pd.api.types.is_integer_dtype(work.index.dtype)
        )
        work = work.reset_index() if has_meaningful_index else work.reset_index(drop=True)

    work.columns.name = None
    work.index.name = None
    work.columns = [str(col) for col in work.columns]
    orig_cols = list(work.columns)

    label_map: dict[str, str] = dict(DEFAULT_COLUMN_LABELS) if use_default_labels else {}
    if rename_cols:
        label_map.update({str(k): str(v) for k, v in rename_cols.items()})

    display_cols = [label_map.get(col, col) for col in orig_cols]
    if len(set(display_cols)) != len(display_cols):
        raise ValueError(f"Duplicate display column names after renaming: {display_cols}")

    display_formats: dict[str, str | Callable[[Any], str]] = {}
    is_numeric_col: list[bool] = []

    for orig_col, disp_col in zip(orig_cols, display_cols, strict=True):
        series = work[orig_col]
        is_bool = pd.api.types.is_bool_dtype(series.dtype) or _col_matches(orig_col, disp_col, bool_cols)
        if is_bool:
            work[orig_col] = pd.Series(
                [format_bool_vi(v, na_rep=na_rep) for v in series.tolist()],
                index=work.index,
                dtype="object",
            )
            series = work[orig_col]

        explicit_fmt: str | Callable[[Any], str] | None = None
        if formats is not None:
            if orig_col in formats:
                explicit_fmt = formats[orig_col]
            elif disp_col in formats:
                explicit_fmt = formats[disp_col]

        if explicit_fmt is not None:
            display_formats[disp_col] = explicit_fmt
            if _col_matches(orig_col, disp_col, text_cols):
                is_numeric_col.append(False)
            elif _col_matches(orig_col, disp_col, numeric_cols):
                is_numeric_col.append(True)
            else:
                is_numeric_col.append(bool(pd.api.types.is_numeric_dtype(series.dtype) and not is_bool))
            continue

        if _col_matches(orig_col, disp_col, p_value_cols) or orig_col == "p_value":
            display_formats[disp_col] = _make_p_value_formatter(na_rep=na_rep)
            is_numeric_col.append(True)
        elif _col_matches(orig_col, disp_col, sci_cols) or orig_col == "lr":
            display_formats[disp_col] = _make_sci_formatter(2, na_rep=na_rep)
            is_numeric_col.append(True)
        elif _col_matches(orig_col, disp_col, pct_cols) or (
            pd.api.types.is_numeric_dtype(series.dtype)
            and not is_bool
            and (orig_col.endswith("_pct") or orig_col.endswith("_%") or "(%)" in disp_col)
        ):
            display_formats[disp_col] = _make_pct_formatter(2, na_rep=na_rep)
            is_numeric_col.append(True)
        elif _col_matches(orig_col, disp_col, int_cols) or (
            pd.api.types.is_integer_dtype(series.dtype) and not is_bool
        ):
            display_formats[disp_col] = _make_int_formatter(na_rep=na_rep)
            is_numeric_col.append(True)
        elif _col_matches(orig_col, disp_col, float_cols) or (
            (pd.api.types.is_float_dtype(series.dtype) or pd.api.types.is_numeric_dtype(series.dtype)) and not is_bool
        ):
            display_formats[disp_col] = _make_float_formatter(float_decimals, na_rep=na_rep)
            is_numeric_col.append(True)
        else:
            display_formats[disp_col] = _make_object_formatter(float_decimals, na_rep=na_rep)
            is_numeric_col.append(_col_matches(orig_col, disp_col, numeric_cols))

        if _col_matches(orig_col, disp_col, text_cols):
            is_numeric_col[-1] = False
        elif _col_matches(orig_col, disp_col, numeric_cols):
            is_numeric_col[-1] = True

    work.columns = display_cols

    if uuid is None:
        signature = f"{caption or ''}|{display_cols}|{work.to_csv(index=False)}"
        resolved_uuid = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:8]
    else:
        resolved_uuid = str(uuid)

    styler = work.style.set_uuid(resolved_uuid)
    if hide_index:
        styler = styler.hide(axis="index")
    if caption:
        styler = styler.set_caption(html.escape(caption, quote=False))

    styler = styler.format(display_formats, na_rep=na_rep, escape="html")
    styler = styler.format_index(escape="html", axis=1)
    if not hide_index:
        styler = styler.format_index(escape="html", axis=0)

    # Lock light surface and dark ink on every selector so dark-mode notebook themes keep readable contrast.
    styles: list[dict[str, Any]] = [
        {
            "selector": "",
            "props": [
                ("border-collapse", "collapse"),
                ("font-family", "DejaVu Sans, Arial, sans-serif"),
                ("font-size", "13px"),
                ("line-height", "1.45"),
                ("margin", "0.5em 0 1.0em 0"),
                ("background-color", "#FFFFFF"),
                ("color", "#0F172A"),
            ],
        },
        {
            "selector": "caption",
            "props": [
                ("caption-side", "top"),
                ("text-align", "left"),
                ("font-weight", "600"),
                ("font-size", "13.5px"),
                ("background-color", "#FFFFFF"),
                ("color", "#0F172A"),
                ("padding", "6px 10px"),
            ],
        },
        {
            "selector": "thead th",
            "props": [
                ("background-color", "#F1F5F9"),
                ("color", "#0F172A"),
                ("font-weight", "600"),
                ("border-top", "2px solid #334155"),
                ("border-bottom", "1.5px solid #334155"),
                ("padding", "7px 10px"),
            ],
        },
        {
            "selector": "tbody tr",
            "props": [
                ("background-color", "#FFFFFF"),
                ("color", "#0F172A"),
            ],
        },
        {
            "selector": "tbody th",
            "props": [
                ("background-color", "inherit"),
                ("color", "#0F172A"),
                ("font-weight", "600"),
                ("padding", "6px 10px"),
                ("border-bottom", "1px solid #E2E8F0"),
                ("vertical-align", "top"),
            ],
        },
        {
            "selector": "tbody td",
            "props": [
                ("background-color", "inherit"),
                ("color", "#0F172A"),
                ("padding", "6px 10px"),
                ("border-bottom", "1px solid #E2E8F0"),
                ("vertical-align", "top"),
            ],
        },
        {
            "selector": "tbody tr:nth-child(even)",
            "props": [
                ("background-color", "#F8FAFC"),
                ("color", "#0F172A"),
            ],
        },
        {
            "selector": "tbody tr:last-child td",
            "props": [("border-bottom", "1.5px solid #334155")],
        },
        {
            "selector": "tbody tr:last-child th",
            "props": [("border-bottom", "1.5px solid #334155")],
        },
    ]

    for col_idx, is_num in enumerate(is_numeric_col):
        if is_num:
            styles.append(
                {
                    "selector": f"th.col{col_idx}",
                    "props": [("text-align", "right"), ("white-space", "nowrap")],
                }
            )
            styles.append(
                {
                    "selector": f"td.col{col_idx}",
                    "props": [
                        ("text-align", "right"),
                        ("font-variant-numeric", "tabular-nums"),
                        ("white-space", "nowrap"),
                    ],
                }
            )
        else:
            text_props: list[tuple[str, str]] = [
                ("text-align", "left"),
                ("white-space", "normal"),
                ("word-break", "normal"),
            ]
            if max_text_width:
                text_props.append(("max-width", max_text_width))
            styles.append({"selector": f"th.col{col_idx}", "props": text_props})
            styles.append({"selector": f"td.col{col_idx}", "props": text_props})

    return styler.set_table_styles(styles, overwrite=True)

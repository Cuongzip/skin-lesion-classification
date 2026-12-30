"""Error taxonomy summary plots and Grad-CAM / ROI panel selection and rendering."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.notebook_style import OKABE_ITO_PALETTE
from src.utils import ensure_dir

TAXONOMY_ORDER: Final[tuple[str, ...]] = (
    "small_or_border_lesion",
    "blur_glare_or_hair",
    "atypical_morphology",
    "extrinsic_artifact",
)
ARTIFACT_BUCKET_LABELS_VI: Final[dict[str, str]] = {
    "dark_border": "viền đen ống kính",
    "hair_or_ruler": "lông dày / thước đo",
    "surgical_ink": "vết mực phẫu thuật",
}
SHORT_TAXONOMY_LABELS_VI: Final[dict[str, str]] = {
    "small_or_border_lesion": "tổn thương nhỏ / viền đen",
    "blur_glare_or_hair": "mờ / lóa gel / lông dày",
    "atypical_morphology": "hình thái không điển hình",
    "extrinsic_artifact": "nhiễu ngoại lai",
}
CONTROL_SUBGROUP_LABELS_VI: Final[dict[str, str]] = {
    "Correct_border_or_dark_corner": "viền đen ống kính",
    "Correct_hair_or_ruler": "lông dày / thước đo",
    "Correct_ink_or_glare": "vết mực phẫu thuật / lóa gel",
    "Correct_artifact_extra": "nhiễu ngoại lai",
}


def plot_taxonomy_summary(
    breakdown_df: pd.DataFrame,
    taxonomy_df: pd.DataFrame,
    output_path: Path,
    *,
    dpi: int = 300,
) -> Path:
    """Plot Group A/B/C error breakdown and 4-category failure taxonomy distribution."""
    target = Path(output_path)
    ensure_dir(target.parent)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=dpi, layout="constrained")
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plot_keys = [
        ("mel_to_benign_rescued", "MEL dự đoán lành tính\n(đạt ngưỡng tau*)", OKABE_ITO_PALETTE["bluish_green"]),
        ("mel_to_benign_true_fn", "MEL dự đoán lành tính\n(chưa đạt ngưỡng)", OKABE_ITO_PALETTE["vermillion"]),
        ("non_mel_malignant_fn", "BCC/SCC/AK\n(chưa đạt ngưỡng)", OKABE_ITO_PALETTE["orange"]),
        ("benign_referral_fp", "Ảnh lành tính\nđược đề nghị chuyển khám", OKABE_ITO_PALETTE["blue"]),
        ("intra_malignant_confusion", "Nhầm nội bộ\nnhóm ác tính", OKABE_ITO_PALETTE["reddish_purple"]),
        ("intra_benign_confusion", "Nhầm nội bộ\nnhóm lành tính", OKABE_ITO_PALETTE["sky_blue"]),
    ]
    b_map = breakdown_df.set_index("category_key")["count"].to_dict()
    labels_a = [item[1] for item in plot_keys]
    counts_a = [int(b_map.get(item[0], 0)) for item in plot_keys]
    colors_a = [item[2] for item in plot_keys]

    y1 = np.arange(len(plot_keys))[::-1]
    bars = ax1.barh(y1, counts_a, height=0.64, color=colors_a, edgecolor="#0F172A", linewidth=0.6)
    for bar, cnt in zip(bars, counts_a, strict=True):
        ax1.text(
            cnt + 6,
            bar.get_y() + bar.get_height() / 2.0,
            f"{cnt}",
            va="center",
            ha="left",
            fontsize=9.0,
            fontweight="bold",
        )
    ax1.set_yticks(y1, labels=labels_a, fontsize=8.8)
    ax1.set_xlim(0.0, max(counts_a + [1]) * 1.18)
    ax1.set_xlabel("Số ảnh trên tập test (N = 2,575)")
    ax1.set_title("A. Phân rã sai số theo tác động lâm sàng", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="x", alpha=0.28, linestyle="--")

    groups = ("Group_A", "Group_B", "Group_C")
    group_colors = {
        "Group_A": OKABE_ITO_PALETTE["vermillion"],
        "Group_B": OKABE_ITO_PALETTE["blue"],
        "Group_C": OKABE_ITO_PALETTE["orange"],
    }
    group_labels = {
        "Group_A": "Nhóm A",
        "Group_B": "Nhóm B (Dương tính giả)",
        "Group_C": "Nhóm C (Nội bộ / lớp hiếm)",
    }
    short_cat_labels = {
        "small_or_border_lesion": "1. Nhỏ / sát viền đen",
        "blur_glare_or_hair": "2. Mờ / lóa gel / lông",
        "atypical_morphology": "3. Hình thái không điển hình",
        "extrinsic_artifact": "4. Thước đo / nhãn / mực",
    }

    y2 = np.arange(len(TAXONOMY_ORDER))[::-1]
    left_accum = np.zeros(len(TAXONOMY_ORDER), dtype=np.float64)
    for grp in groups:
        vals = np.array(
            [
                int(
                    (
                        (taxonomy_df["primary_taxonomy_category"] == cat)
                        & (taxonomy_df["clinical_priority_group"] == grp)
                    ).sum()
                )
                for cat in TAXONOMY_ORDER
            ],
            dtype=np.float64,
        )
        ax2.barh(
            y2,
            vals,
            left=left_accum,
            height=0.60,
            color=group_colors[grp],
            edgecolor="#0F172A",
            linewidth=0.6,
            label=group_labels[grp],
        )
        left_accum += vals

    for idx_cat, total_val in enumerate(left_accum):
        ax2.text(
            float(total_val) + 0.3,
            float(y2[idx_cat]),
            f"{int(total_val)}/{len(taxonomy_df)} ({total_val / max(len(taxonomy_df), 1):.0%})",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold",
        )

    ax2.set_yticks(y2, labels=[short_cat_labels[c] for c in TAXONOMY_ORDER], fontsize=8.8)
    ax2.set_xlim(0.0, max(float(left_accum.max()), 1.0) * 1.28)
    ax2.set_xlabel(f"Số ca kiểm định trong mẫu phân tầng (n = {len(taxonomy_df)})")
    ax2.set_title("B. Phân loại 4 nhóm nguyên nhân lỗi", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.2, frameon=True, framealpha=0.95)
    ax2.grid(axis="x", alpha=0.28, linestyle="--")

    fig.suptitle("Tổng hợp phân tích lỗi trên tập kiểm thử bị khóa (ISIC 2019)", fontsize=11.8, fontweight="bold")
    fig.savefig(target, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target


def select_group_a_grid_cases(
    audit_df: pd.DataFrame,
    *,
    max_cases: int = 8,
) -> pd.DataFrame:
    """Select stratified Group A rows balancing missed referral FNs and tau*-rescued MEL cases."""
    if max_cases < 1:
        raise ValueError(f"max_cases must be >= 1, got {max_cases}.")

    group_a = audit_df.loc[audit_df["clinical_priority_group"] == "Group_A"].copy()
    if "case_rank" in group_a.columns:
        group_a = group_a.sort_values("case_rank", ascending=True)
    if group_a.empty or len(group_a) <= max_cases:
        return group_a.reset_index(drop=True)

    rescued_mask = group_a["rescued_by_referral"].astype(bool)
    rescued_df = group_a.loc[rescued_mask]
    mel_fn_df = group_a.loc[(~rescued_mask) & (group_a["true_label"].astype(str) == "MEL")]
    other_fn_df = group_a.loc[(~rescued_mask) & (group_a["true_label"].astype(str) != "MEL")]

    n_rescued = min(len(rescued_df), max_cases // 2)
    n_fn = max_cases - n_rescued

    fn_parts: list[pd.DataFrame] = [mel_fn_df.head(n_fn)]
    fn_taken = len(fn_parts[0])
    if fn_taken < n_fn:
        fn_parts.append(other_fn_df.head(n_fn - fn_taken))

    selected = pd.concat([*fn_parts, rescued_df.head(n_rescued)], ignore_index=False)
    if len(selected) < min(max_cases, len(group_a)):
        remaining = group_a.loc[~group_a.index.isin(selected.index)]
        selected = pd.concat([selected, remaining.head(max_cases - len(selected))], ignore_index=False)
    return selected.reset_index(drop=True)


def plot_group_a_gradcam_grid(
    audit_df: pd.DataFrame,
    overlays: dict[str, tuple[NDArray[np.uint8], NDArray[np.uint8]]],
    output_path: Path,
    *,
    max_cases: int = 8,
    dpi: int = 300,
) -> Path:
    """Plot paired Original | Grad-CAM tiles for Group A missed and rescued MEL cases."""
    target = Path(output_path)
    ensure_dir(target.parent)

    group_a = select_group_a_grid_cases(audit_df, max_cases=max_cases)
    n_items = len(group_a)
    ncols_pairs = 2
    nrows = max(1, int(np.ceil(n_items / ncols_pairs)))
    ncols = ncols_pairs * 2

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.15 * nrows), dpi=dpi)
    axes_2d = np.atleast_2d(axes).reshape(nrows, ncols)

    for idx in range(nrows * ncols_pairs):
        r = idx // ncols_pairs
        c_pair = idx % ncols_pairs
        ax_orig = axes_2d[r, c_pair * 2]
        ax_cam = axes_2d[r, c_pair * 2 + 1]
        if idx >= n_items:
            ax_orig.axis("off")
            ax_cam.axis("off")
            continue

        row = group_a.iloc[idx]
        img_id = str(row["image"])
        orig_rgb, full_cam_rgb = overlays[img_id]
        ax_orig.imshow(orig_rgb)
        ax_orig.set_title(
            f"{img_id} | True: {row['true_label']} ({row['hospital_source']})", fontsize=8.4, fontweight="bold"
        )
        ax_orig.set_xticks([])
        ax_orig.set_yticks([])

        ax_cam.imshow(full_cam_rgb)
        rescued = bool(row["rescued_by_referral"])
        badge = "Đạt ngưỡng tau*" if rescued else "Chưa đạt ngưỡng"
        color = "#0D7A73" if rescued else "#B91C1C"
        ax_cam.set_title(
            f"Pred: {row['pred_label']} ({row['p_pred']:.1%}) | s_ref={row['s_refer']:.2f}",
            fontsize=8.3,
            fontweight="bold",
            color=color,
        )
        ax_cam.set_xlabel(
            f"{badge} | Phủ tổn thương: {row['gradcam_lesion_overlap']:.1%} | Viền 15%: {row['gradcam_border_focus_ratio']:.1%}",
            fontsize=7.7,
            color="#334155",
        )
        ax_cam.set_xticks([])
        ax_cam.set_yticks([])

    all_mel = bool(group_a.empty or (group_a["true_label"].astype(str) == "MEL").all())
    title_str = (
        "Phân tích Grad-CAM nhóm ưu tiên A: ảnh MEL chưa đạt ngưỡng và ảnh đạt ngưỡng chuyển khám"
        if all_mel
        else "Phân tích Grad-CAM nhóm ưu tiên A: ảnh ác tính chưa đạt ngưỡng và ảnh MEL đạt ngưỡng chuyển khám"
    )
    fig.suptitle(title_str, fontsize=11.4, fontweight="bold", y=0.995)
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(target, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target


def _pick_artifact_cohort_rows(
    cohort_df: pd.DataFrame,
    *,
    is_control: bool,
    limit: int,
    used_images: set[str],
) -> list[dict[str, Any]]:
    """Select stratified rows covering dark border, hair/ruler, and surgical ink within one cohort."""
    if limit <= 0 or cohort_df.empty:
        return []

    work = cohort_df.copy()
    if "case_rank" not in work.columns:
        work["case_rank"] = np.arange(1, len(work) + 1)
    work = work.sort_values("case_rank", ascending=True)
    work["_hr"] = work["hair_score"].astype(float) + 0.5 * work["ruler_score"].astype(float)

    if is_control:
        bucket_specs: tuple[tuple[str, pd.DataFrame, pd.DataFrame], ...] = (
            (
                "dark_border",
                work.loc[work["subgroup_detail"] == "Correct_border_or_dark_corner"].sort_values(
                    ["dark_corner_ratio", "border_touch_ratio", "case_rank"], ascending=[False, False, True]
                ),
                work.sort_values(["dark_corner_ratio", "case_rank"], ascending=[False, True]),
            ),
            (
                "hair_or_ruler",
                work.loc[work["subgroup_detail"] == "Correct_hair_or_ruler"].sort_values(
                    ["_hr", "case_rank"], ascending=[False, True]
                ),
                work.sort_values(["_hr", "case_rank"], ascending=[False, True]),
            ),
            (
                "surgical_ink",
                work.loc[work["subgroup_detail"] == "Correct_ink_or_glare"].sort_values(
                    ["ink_marker_score", "glare_score", "case_rank"], ascending=[False, False, True]
                ),
                work.sort_values(["ink_marker_score", "case_rank"], ascending=[False, True]),
            ),
        )
    else:
        bucket_specs = (
            (
                "dark_border",
                work.loc[work["dark_corner_ratio"] >= 0.12].sort_values(
                    ["dark_corner_ratio", "border_touch_ratio", "case_rank"], ascending=[False, False, True]
                ),
                work.sort_values(
                    ["dark_corner_ratio", "border_touch_ratio", "case_rank"], ascending=[False, False, True]
                ),
            ),
            (
                "hair_or_ruler",
                work.loc[(work["hair_score"] >= 0.015) | (work["ruler_score"] >= 0.02)].sort_values(
                    ["_hr", "case_rank"], ascending=[False, True]
                ),
                work.sort_values(["_hr", "case_rank"], ascending=[False, True]),
            ),
            (
                "surgical_ink",
                work.loc[work["ink_marker_score"] >= 0.008].sort_values(
                    ["ink_marker_score", "glare_score", "case_rank"], ascending=[False, False, True]
                ),
                work.sort_values(["ink_marker_score", "case_rank"], ascending=[False, True]),
            ),
        )

    chosen: list[dict[str, Any]] = []
    for bucket_name, primary_df, fallback_df in bucket_specs:
        if len(chosen) >= limit:
            break
        picked_row: dict[str, Any] | None = None
        for cand_df in (primary_df, fallback_df):
            for row in cand_df.drop(columns=["_hr"]).itertuples(index=False):
                img_id = str(row.image)
                if img_id in used_images:
                    continue
                used_images.add(img_id)
                picked_row = cast(dict[str, Any], row._asdict())
                picked_row["artifact_display_bucket"] = bucket_name
                break
            if picked_row is not None:
                break
        if picked_row is not None:
            chosen.append(picked_row)

    if len(chosen) < limit:
        for row in work.drop(columns=["_hr"]).itertuples(index=False):
            if len(chosen) >= limit:
                break
            img_id = str(row.image)
            if img_id in used_images:
                continue
            used_images.add(img_id)
            extra = cast(dict[str, Any], row._asdict())
            extra["artifact_display_bucket"] = ""
            chosen.append(extra)
    return chosen


def select_artifact_roi_grid_cases(
    audit_df: pd.DataFrame,
    *,
    max_rows: int = 6,
) -> pd.DataFrame:
    """Select stratified error and control rows spanning dark border, hair/ruler, and surgical ink."""
    if max_rows < 1:
        raise ValueError(f"max_rows must be >= 1, got {max_rows}.")

    errors_df = audit_df.loc[audit_df["clinical_priority_group"] != "Correct_artifact_control"]
    controls_df = audit_df.loc[audit_df["clinical_priority_group"] == "Correct_artifact_control"]

    n_err = max_rows // 2
    n_ctrl = max_rows - n_err
    used_images: set[str] = set()
    err_rows = _pick_artifact_cohort_rows(errors_df, is_control=False, limit=n_err, used_images=used_images)
    ctrl_rows = _pick_artifact_cohort_rows(controls_df, is_control=True, limit=n_ctrl, used_images=used_images)

    combined = [*err_rows, *ctrl_rows]
    if len(combined) < max_rows:
        rem = _pick_artifact_cohort_rows(
            audit_df, is_control=False, limit=max_rows - len(combined), used_images=used_images
        )
        combined.extend(rem)
    return pd.DataFrame(combined).head(max_rows).reset_index(drop=True)


def format_artifact_roi_panel_labels(row: Mapping[str, Any]) -> tuple[str, str, str, str]:
    """Format 4 natural Vietnamese panel footers without raw code identifiers or fallback jargon."""
    is_ctrl = str(row["clinical_priority_group"]) == "Correct_artifact_control"
    bucket = str(row.get("artifact_display_bucket", "")).strip()
    if bucket in ARTIFACT_BUCKET_LABELS_VI:
        artifact_vi = ARTIFACT_BUCKET_LABELS_VI[bucket]
    elif is_ctrl:
        artifact_vi = CONTROL_SUBGROUP_LABELS_VI.get(str(row.get("subgroup_detail", "")), "nhiễu ngoại lai")
    else:
        artifact_vi = SHORT_TAXONOMY_LABELS_VI.get(str(row.get("primary_taxonomy_category", "")), "nhiễu ngoại lai")

    status = f"{'Đúng' if is_ctrl else 'Sai'}: {artifact_vi}"
    roi_status = "Giữ toàn ảnh" if bool(row["roi_used_fallback"]) else "Cắt ROI Mini U-Net"
    return (
        f"{row['image']} | Nhãn: {row['true_label']} | {status}",
        f"Ảnh đầy đủ: {row['full_pred']} | Phủ tổn thương: {float(row['gradcam_lesion_overlap']):.1%}",
        roi_status,
        f"ROI: {row['roi_pred']} | Phủ tổn thương: {float(row['roi_gradcam_lesion_overlap']):.1%}",
    )


def plot_artifact_roi_comparison_grid(
    audit_df: pd.DataFrame,
    tiles: dict[str, tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]],
    output_path: Path,
    *,
    max_rows: int = 6,
    dpi: int = 300,
) -> Path:
    """Plot 4-column comparison: Full RGB | Full Grad-CAM | Mini U-Net ROI | ROI Grad-CAM."""
    target = Path(output_path)
    ensure_dir(target.parent)

    chosen = select_artifact_roi_grid_cases(audit_df, max_rows=max_rows)
    nrows = max(1, len(chosen))
    fig, axes = plt.subplots(nrows, 4, figsize=(13.2, 3.05 * nrows), dpi=dpi)
    axes_2d = np.atleast_2d(axes).reshape(nrows, 4)

    col_headers = [
        "Ảnh gốc (224x224)",
        "Grad-CAM ảnh đầy đủ",
        "Vùng cắt ROI Mini U-Net (+15% biên)",
        "Grad-CAM trên vùng ROI",
    ]
    for c_idx, h_title in enumerate(col_headers):
        axes_2d[0, c_idx].set_title(h_title, fontsize=9.8, fontweight="bold", pad=8)

    for r_idx in range(nrows):
        row = chosen.iloc[r_idx]
        img_id = str(row["image"])
        orig_rgb, full_cam, roi_rgb, roi_cam = tiles[img_id]
        imgs = (orig_rgb, full_cam, roi_rgb, roi_cam)

        footers = format_artifact_roi_panel_labels(row.to_dict())
        for c_idx in range(4):
            ax = axes_2d[r_idx, c_idx]
            ax.imshow(imgs[c_idx])
            ax.set_xlabel(footers[c_idx], fontsize=8.0, color="#0F172A" if c_idx in (0, 3) else "#334155")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "So sánh Grad-CAM ảnh đầy đủ và cắt ROI Mini U-Net trên ca có viền đen, lông/thước đo và vết mực",
        fontsize=11.4,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(target, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target


_plot_taxonomy_summary = plot_taxonomy_summary
_plot_group_a_gradcam_grid = plot_group_a_gradcam_grid
_plot_artifact_roi_comparison_grid = plot_artifact_roi_comparison_grid

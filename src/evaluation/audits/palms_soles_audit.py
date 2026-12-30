"""Palms/soles counterfactual metadata intervention and shortcut audit on the locked test split."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from PIL import Image
from scipy import stats
from torch import Tensor, nn

from src.config import (
    CLASS_TO_IDX,
    FIGURES_DIR,
    IMAGE_SIZE,
    MODELS_DIR,
    RAW_DATA_DIR,
    REFERRAL_CLASS_INDICES,
    TABLES_DIR,
)
from src.data.dataset import build_transforms
from src.data.eda import infer_hospital_source
from src.evaluation.calibration import (
    DEFAULT_CALIBRATION_TEMP_PATH,
    apply_symmetric_tta_views,
    apply_temperature_scaling,
    combine_model_logits,
    load_calibration_temp_json,
)
from src.evaluation.error_analysis.image_artifacts import (
    compute_gradcam_lesion_overlap,
    resolve_raw_asset_path,
    sanitize_evaluation_lesion_mask,
)
from src.evaluation.gradcam import compute_gradcam_for_rgb
from src.evaluation.metrics import compute_referral_probabilities
from src.evaluation.thresholding import DEFAULT_REFERRAL_CONFIG_PATH, load_referral_config
from src.features.metadata import DEFAULT_PREPROCESSOR_PATH, MetadataPreprocessor
from src.models.multimodal import MultimodalLesionClassifier
from src.notebook_style import OKABE_ITO_PALETTE
from src.training.trainer import load_model_from_checkpoint
from src.utils import ensure_dir, get_logger, resolve_relative_path

logger = get_logger("src.evaluation.palms_soles_audit")

DEFAULT_PALMS_SOLES_CF_CSV_PATH: Final[Path] = TABLES_DIR / "palms_soles_counterfactual.csv"
DEFAULT_PALMS_SOLES_FIG_PATH: Final[Path] = FIGURES_DIR / "error_palms_soles_counterfactual.png"
DEFAULT_IMAGE_ONLY_CONVNEXT_CKPT: Final[Path] = MODELS_DIR / "convnext_tiny_best.pt"
DEFAULT_IMAGE_ONLY_EFFB0_CKPT: Final[Path] = MODELS_DIR / "w3_3_effb0_weighted_sampler.pt"

PALMS_SOLES_INTERVENTIONS: Final[tuple[tuple[str, str], ...]] = (
    ("palms/soles", "palms/soles (Gốc)"),
    ("anterior torso", "anterior torso"),
    ("lower extremity", "lower extremity"),
    ("unknown", "unknown"),
)


@torch.inference_mode()
def extract_multimodal_tta_visual_features(
    model: nn.Module,
    images_rgb: Sequence[NDArray[np.uint8]],
    *,
    backbone_name: str,
    device: torch.device,
    use_tta: bool = True,
    batch_size: int = 16,
) -> Tensor:
    """Cache backbone features across 4x TTA views once so counterfactual metadata sweeps skip conv passes."""
    if not images_rgb:
        raise ValueError("images_rgb cannot be empty.")

    transform = build_transforms(split="val", backbone_name=backbone_name, aug_level="none", image_size=IMAGE_SIZE)
    tensors = torch.stack([cast(Tensor, transform(image=img)["image"]) for img in images_rgb], dim=0)

    was_training = model.training
    model.eval()
    chunks: list[Tensor] = []
    try:
        for start in range(0, len(tensors), batch_size):
            batch_img = tensors[start : start + batch_size].to(device)
            views = apply_symmetric_tta_views(batch_img) if use_tta else (batch_img,)
            view_feats: list[Tensor] = []
            for view in views:
                backbone = cast(nn.Module, getattr(model, "backbone", model))
                v_img = backbone(view)
                if v_img.ndim > 2:
                    v_img = torch.flatten(v_img, 1)
                view_feats.append(v_img.float().cpu())
            chunks.append(torch.stack(view_feats, dim=1))
    finally:
        if was_training:
            model.train()
    return torch.cat(chunks, dim=0)


@torch.inference_mode()
def score_multimodal_from_cached_features(
    model: MultimodalLesionClassifier,
    cached_tta_feats: Tensor,
    meta_matrix: NDArray[np.float32],
    *,
    device: torch.device,
) -> NDArray[np.float32]:
    """Compute exact 4x TTA logits from cached visual embeddings and counterfactual metadata."""
    if cached_tta_feats.ndim != 3:
        raise ValueError(f"Expected cached_tta_feats shape (N, V, D), got {tuple(cached_tta_feats.shape)}.")
    n_samples, n_views, _ = cached_tta_feats.shape
    if meta_matrix.shape[0] != n_samples:
        raise ValueError(f"meta_matrix rows ({meta_matrix.shape[0]}) != cached_tta_feats ({n_samples}).")

    was_training = model.training
    model.eval()
    try:
        meta_t = torch.as_tensor(meta_matrix, dtype=torch.float32, device=device)
        v_meta = model.meta_mlp(meta_t)
        accum: Tensor | None = None
        for view_idx in range(n_views):
            v_img = cached_tta_feats[:, view_idx, :].to(device)
            concat_raw = torch.cat([v_img, v_meta], dim=1)
            if model.gate_proj is not None:
                gate = torch.sigmoid(model.gate_proj(concat_raw))
                fused = torch.cat([v_img, gate * v_meta], dim=1)
            else:
                fused = concat_raw
            view_logits = model.classifier(fused).float()
            accum = view_logits if accum is None else (accum + view_logits)
        assert accum is not None
        mean_logits = (accum / float(n_views)).cpu().numpy().astype(np.float32)
        return np.ascontiguousarray(mean_logits, dtype=np.float32)
    finally:
        if was_training:
            model.train()


@torch.inference_mode()
def _predict_visual_only_tta_logits(
    model: nn.Module,
    images_rgb: Sequence[NDArray[np.uint8]],
    *,
    backbone_name: str,
    device: torch.device,
    use_tta: bool = True,
    batch_size: int = 16,
) -> NDArray[np.float32]:
    """Run deterministic 4x TTA inference for a visual-only checkpoint."""
    transform = build_transforms(split="val", backbone_name=backbone_name, aug_level="none", image_size=IMAGE_SIZE)
    tensors = torch.stack([cast(Tensor, transform(image=img)["image"]) for img in images_rgb], dim=0)
    was_training = model.training
    model.eval()
    chunks: list[NDArray[np.float32]] = []
    try:
        for start in range(0, len(tensors), batch_size):
            batch_img = tensors[start : start + batch_size].to(device)
            views = apply_symmetric_tta_views(batch_img) if use_tta else (batch_img,)
            accum: Tensor | None = None
            for view in views:
                logits: Tensor = model(view).float()
                accum = logits if accum is None else (accum + logits)
            assert accum is not None
            chunks.append((accum / float(len(views))).cpu().numpy().astype(np.float32))
    finally:
        if was_training:
            model.train()
    return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)


def run_palms_soles_counterfactual_audit(
    test_df: pd.DataFrame,
    test_logits: NDArray[np.floating[Any]],
    *,
    raw_dir: Path = RAW_DATA_DIR,
    calibration_temp_path: Path = DEFAULT_CALIBRATION_TEMP_PATH,
    referral_config_path: Path = DEFAULT_REFERRAL_CONFIG_PATH,
    metadata_preprocessor_path: Path = DEFAULT_PREPROCESSOR_PATH,
    image_only_convnext_path: Path = DEFAULT_IMAGE_ONLY_CONVNEXT_CKPT,
    image_only_effb0_path: Path = DEFAULT_IMAGE_ONLY_EFFB0_CKPT,
    figure_output_path: Path = DEFAULT_PALMS_SOLES_FIG_PATH,
    device: torch.device | str | None = None,
    dpi: int = 300,
) -> pd.DataFrame:
    """Measure counterfactual site shifts and source-stratified NV FPR on all test palms/soles cases."""
    run_device = (
        torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    cal_cfg = load_calibration_temp_json(calibration_temp_path)
    ref_cfg = load_referral_config(referral_config_path)
    prep_h3 = MetadataPreprocessor.load(metadata_preprocessor_path)
    temperature = float(cal_cfg["temperature"])
    tau_star = float(ref_cfg["tau_star"])
    use_tta = bool(cal_cfg.get("use_tta", True))

    site_norm = test_df["anatom_site_general"].astype(str).str.strip().str.lower()
    ps_mask = (site_norm == "palms/soles").to_numpy()
    ps_df = test_df.loc[ps_mask].reset_index(drop=True)
    if ps_df.empty:
        raise ValueError("No test rows found with anatom_site_general == 'palms/soles'.")
    ps_locked_logits = np.asarray(test_logits, dtype=np.float32)[ps_mask]
    ps_sources = infer_hospital_source(ps_df).to_numpy(dtype=str)

    images_rgb: list[NDArray[np.uint8]] = []
    gt_masks: list[NDArray[np.uint8]] = []
    for row in ps_df.itertuples(index=False):
        with Image.open(resolve_raw_asset_path(str(row.image_path), raw_dir=raw_dir)) as im_h:
            img_rgb = np.ascontiguousarray(np.asarray(im_h.convert("RGB"), dtype=np.uint8))
        with Image.open(resolve_raw_asset_path(str(row.mask_path), raw_dir=raw_dir)) as mk_h:
            raw_mk = np.ascontiguousarray((np.asarray(mk_h.convert("L"), dtype=np.uint8) > 0).astype(np.uint8))
        images_rgb.append(img_rgb)
        gt_masks.append(sanitize_evaluation_lesion_mask(img_rgb, raw_mk))

    raw_ckpts = [str(p) for p in cal_cfg["checkpoints"]]
    raw_weights = [float(w) for w in cal_cfg["weights"]]

    mm_cache: list[tuple[MultimodalLesionClassifier, Tensor, float]] = []
    vis_logits_cache: list[tuple[NDArray[np.float32], float]] = []
    gradcam_model: nn.Module | None = None
    gradcam_backbone = "convnext_tiny"

    for rel_ckpt, weight in zip(raw_ckpts, raw_weights, strict=True):
        ckpt_path = resolve_relative_path(rel_ckpt)
        model, payload = load_model_from_checkpoint(ckpt_path, device=run_device)
        bb = str(payload["backbone_name"])
        if bool(payload.get("is_multimodal", False)):
            assert isinstance(model, MultimodalLesionClassifier)
            feats = extract_multimodal_tta_visual_features(
                model, images_rgb, backbone_name=bb, device=run_device, use_tta=use_tta
            )
            mm_cache.append((model, feats, weight))
            if gradcam_model is None and "convnext" in bb:
                gradcam_model = model
                gradcam_backbone = bb
        else:
            vis_logits = _predict_visual_only_tta_logits(
                model, images_rgb, backbone_name=bb, device=run_device, use_tta=use_tta
            )
            vis_logits_cache.append((vis_logits, weight))

    # Build encoded counterfactual metadata matrices and verify canonical site categories remain distinct.
    meta_by_site: dict[str, NDArray[np.float32]] = {}
    for site_value, _label in PALMS_SOLES_INTERVENTIONS:
        cf_df = ps_df.copy()
        cf_df["anatom_site_general"] = site_value
        meta_by_site[site_value] = prep_h3.transform(cf_df)

    if np.allclose(meta_by_site["anterior torso"], meta_by_site["unknown"]):
        raise RuntimeError("Counterfactual 'anterior torso' collapsed to 'unknown' in MetadataPreprocessor.")

    probs_by_site: dict[str, NDArray[np.float64]] = {}
    logits_by_site: dict[str, NDArray[np.float32]] = {}
    for site_value, _label in PALMS_SOLES_INTERVENTIONS:
        model_logits: list[NDArray[np.float32]] = [arr for arr, _w in vis_logits_cache]
        model_weights: list[float] = [w for _arr, w in vis_logits_cache]
        meta_mat = meta_by_site[site_value]
        for mm_model, feats, w in mm_cache:
            model_logits.append(score_multimodal_from_cached_features(mm_model, feats, meta_mat, device=run_device))
            model_weights.append(w)
        blended = combine_model_logits(model_logits, weights=model_weights)
        logits_by_site[site_value] = blended
        probs_by_site[site_value] = apply_temperature_scaling(blended, temperature)

    ps_locked_probs = apply_temperature_scaling(ps_locked_logits, temperature)
    max_baseline_diff = float(np.max(np.abs(logits_by_site["palms/soles"] - ps_locked_logits)))
    max_prob_diff = float(np.max(np.abs(probs_by_site["palms/soles"] - ps_locked_probs)))
    if max_baseline_diff > 0.03 or max_prob_diff > 0.005:
        raise RuntimeError(
            "Reconstructed palms/soles ensemble diverged from locked test_logits.npz "
            f"(max_logit_diff={max_baseline_diff:.4f}, max_prob_diff={max_prob_diff:.4f})."
        )

    mel_idx = CLASS_TO_IDX["MEL"]
    nv_idx = CLASS_TO_IDX["NV"]
    y_true = ps_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    nv_mask = y_true == nv_idx
    mel_mask = y_true == mel_idx
    mal_mask = np.isin(y_true, REFERRAL_CLASS_INDICES)

    base_probs = probs_by_site["palms/soles"]
    base_p_mel = base_probs[:, mel_idx]
    base_s_refer = compute_referral_probabilities(base_probs)

    rows: list[dict[str, Any]] = []
    for site_value, display_name in PALMS_SOLES_INTERVENTIONS:
        probs_cf = probs_by_site[site_value]
        p_mel = probs_cf[:, mel_idx]
        s_refer = compute_referral_probabilities(probs_cf)
        y_pred = probs_cf.argmax(axis=1)
        referred = s_refer >= tau_star

        delta_mel = p_mel - base_p_mel
        delta_ref = s_refer - base_s_refer
        if site_value == "palms/soles":
            p_wilcoxon_mel = float("nan")
            p_wilcoxon_ref = float("nan")
        else:
            p_wilcoxon_mel = float(stats.wilcoxon(delta_mel).pvalue) if np.any(delta_mel != 0.0) else 1.0
            p_wilcoxon_ref = float(stats.wilcoxon(delta_ref).pvalue) if np.any(delta_ref != 0.0) else 1.0

        nv_bcn = nv_mask & (ps_sources == "BCN")
        nv_ham = nv_mask & (ps_sources == "HAM")

        rows.append(
            {
                "model_or_condition": "Ensemble 4 models (Multimodal)",
                "intervention_site": site_value,
                "display_label": display_name,
                "n_images": len(ps_df),
                "n_mel": int(mel_mask.sum()),
                "n_nv": int(nv_mask.sum()),
                "mean_p_mel": round(float(p_mel.mean()), 6),
                "mean_delta_p_mel": round(float(delta_mel.mean()), 6),
                "median_delta_p_mel": round(float(np.median(delta_mel)), 6),
                "mean_delta_p_mel_nv": round(float(delta_mel[nv_mask].mean()), 6),
                "mean_delta_p_mel_mel": round(float(delta_mel[mel_mask].mean()), 6),
                "wilcoxon_p_mel": p_wilcoxon_mel,
                "mean_s_refer": round(float(s_refer.mean()), 6),
                "mean_delta_s_refer": round(float(delta_ref.mean()), 6),
                "wilcoxon_p_refer": p_wilcoxon_ref,
                "mel_sensitivity": round(float(referred[mel_mask].mean()), 6),
                "malignant_sensitivity": round(float(referred[mal_mask].mean()), 6),
                "nv_referral_fpr_all": round(float(referred[nv_mask].mean()), 6),
                "nv_referral_fpr_bcn": round(float(referred[nv_bcn].mean()), 6) if nv_bcn.any() else float("nan"),
                "nv_referral_fpr_ham": round(float(referred[nv_ham].mean()), 6) if nv_ham.any() else float("nan"),
                "nv_argmax_mel_fpr_all": round(float((y_pred[nv_mask] == mel_idx).mean()), 6),
                "max_baseline_logit_diff": round(max_baseline_diff, 6),
            }
        )

    # Compare image-only checkpoints (no metadata branch) on the exact same 92 palms/soles images.
    for label_vis, vis_ckpt in (
        ("ConvNeXt-Tiny (Image-only)", image_only_convnext_path),
        ("EffNet-B0 (Image-only)", image_only_effb0_path),
    ):
        if not vis_ckpt.is_file():
            continue
        vis_model, vis_payload = load_model_from_checkpoint(vis_ckpt, device=run_device)
        vis_bb = str(vis_payload["backbone_name"])
        vis_lg = _predict_visual_only_tta_logits(
            vis_model, images_rgb, backbone_name=vis_bb, device=run_device, use_tta=use_tta
        )
        vis_probs = apply_temperature_scaling(vis_lg, temperature)
        vis_s_ref = compute_referral_probabilities(vis_probs)
        vis_pred = vis_probs.argmax(axis=1)
        vis_ref = vis_s_ref >= tau_star
        nv_bcn = nv_mask & (ps_sources == "BCN")
        nv_ham = nv_mask & (ps_sources == "HAM")
        rows.append(
            {
                "model_or_condition": label_vis,
                "intervention_site": "image_only",
                "display_label": label_vis,
                "n_images": len(ps_df),
                "n_mel": int(mel_mask.sum()),
                "n_nv": int(nv_mask.sum()),
                "mean_p_mel": round(float(vis_probs[:, mel_idx].mean()), 6),
                "mean_delta_p_mel": float("nan"),
                "median_delta_p_mel": float("nan"),
                "mean_delta_p_mel_nv": float("nan"),
                "mean_delta_p_mel_mel": float("nan"),
                "wilcoxon_p_mel": float("nan"),
                "mean_s_refer": round(float(vis_s_ref.mean()), 6),
                "mean_delta_s_refer": float("nan"),
                "wilcoxon_p_refer": float("nan"),
                "mel_sensitivity": round(float(vis_ref[mel_mask].mean()), 6),
                "malignant_sensitivity": round(float(vis_ref[mal_mask].mean()), 6),
                "nv_referral_fpr_all": round(float(vis_ref[nv_mask].mean()), 6),
                "nv_referral_fpr_bcn": round(float(vis_ref[nv_bcn].mean()), 6) if nv_bcn.any() else float("nan"),
                "nv_referral_fpr_ham": round(float(vis_ref[nv_ham].mean()), 6) if nv_ham.any() else float("nan"),
                "nv_argmax_mel_fpr_all": round(float((vis_pred[nv_mask] == mel_idx).mean()), 6),
                "max_baseline_logit_diff": round(max_baseline_diff, 6),
            }
        )

    cf_df = pd.DataFrame(rows)

    # Generate counterfactual shift + acral Grad-CAM inspection figure.
    ensure_dir(Path(figure_output_path).parent)
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.2), dpi=dpi, layout="constrained")
    ax_box, ax_fpr = axes[0, 0], axes[0, 1]
    for ax in (ax_box, ax_fpr):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    shift_labels = ["anterior torso", "lower extremity", "unknown"]
    mel_shifts = [probs_by_site[s][:, mel_idx] - base_p_mel for s in shift_labels]
    ref_shifts = [compute_referral_probabilities(probs_by_site[s]) - base_s_refer for s in shift_labels]
    positions = np.arange(len(shift_labels))
    w = 0.34
    bp1 = ax_box.boxplot(
        mel_shifts,
        positions=positions - w / 2,
        widths=0.28,
        patch_artist=True,
        boxprops={"facecolor": OKABE_ITO_PALETTE["vermillion"], "alpha": 0.78},
        medianprops={"color": "#0F172A", "linewidth": 1.6},
    )
    bp2 = ax_box.boxplot(
        ref_shifts,
        positions=positions + w / 2,
        widths=0.28,
        patch_artist=True,
        boxprops={"facecolor": OKABE_ITO_PALETTE["blue"], "alpha": 0.78},
        medianprops={"color": "#0F172A", "linewidth": 1.6},
    )
    ax_box.axhline(0.0, color="#334155", linestyle="--", linewidth=1.1)
    ax_box.set_xticks(positions, labels=[f"-> {s}" for s in shift_labels], fontsize=9.0)
    ax_box.set_ylabel("Chênh lệch xác suất sau can thiệp")
    ax_box.set_title("A. Can thiệp phản thực tế giữ nguyên pixel (N = 92)", fontsize=10.3, fontweight="bold")
    ax_box.legend(
        [bp1["boxes"][0], bp2["boxes"][0]],
        ["Delta P(MEL)", "Delta s_refer"],
        loc="lower left",
        fontsize=8.5,
    )
    ax_box.grid(axis="y", alpha=0.28, linestyle="--")

    # Panel B: true NV referral FPR by intervention vs image-only ConvNeXt-Tiny.
    bar_rows = cf_df.loc[cf_df["nv_referral_fpr_all"].notna()].copy()
    y_b = np.arange(len(bar_rows))[::-1]
    fpr_vals = bar_rows["nv_referral_fpr_all"].to_numpy(dtype=np.float64) * 100.0
    bar_colors = [
        OKABE_ITO_PALETTE["vermillion"]
        if lbl == "palms/soles (Gốc)"
        else (OKABE_ITO_PALETTE["bluish_green"] if "Image-only" in lbl else OKABE_ITO_PALETTE["blue"])
        for lbl in bar_rows["display_label"].tolist()
    ]
    bars_b = ax_fpr.barh(y_b, fpr_vals, height=0.58, color=bar_colors, edgecolor="#0F172A", linewidth=0.6)
    for bar, val in zip(bars_b, fpr_vals, strict=True):
        ax_fpr.text(
            val + 1.0,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold",
        )
    ax_fpr.set_yticks(y_b, labels=bar_rows["display_label"].tolist(), fontsize=8.8)
    ax_fpr.set_xlim(0.0, max(float(fpr_vals.max()), 1.0) * 1.24)
    ax_fpr.set_xlabel("Tỷ lệ dương tính giả trên nốt ruồi NV thật tại palms/soles (%)")
    ax_fpr.set_title("B. Dương tính giả NV thật (n=38) theo can thiệp và bản chỉ ảnh", fontsize=10.3, fontweight="bold")
    ax_fpr.grid(axis="x", alpha=0.28, linestyle="--")

    # Bottom row: Grad-CAM on 1 true MEL and 1 false-positive NV at palms/soles.
    ex_indices: list[tuple[int, str]] = []
    if mel_mask.any():
        mel_pos = int(np.where(mel_mask)[0][int(np.argmax(base_p_mel[mel_mask]))])
        ex_indices.append((mel_pos, "MEL đầu chi đúng"))
    nv_fp_cand = np.where(nv_mask & (base_s_refer >= tau_star))[0]
    if len(nv_fp_cand) > 0:
        nv_pos = int(nv_fp_cand[int(np.argmax(base_s_refer[nv_fp_cand]))])
        ex_indices.append((nv_pos, "NV lòng bàn chân dương giả"))

    for slot, (pos, tag) in enumerate(ex_indices[:2]):
        ax_img = axes[1, slot]
        if gradcam_model is not None:
            cam_res = compute_gradcam_for_rgb(
                gradcam_model,
                images_rgb[pos],
                backbone_name=gradcam_backbone,
                metadata=meta_by_site["palms/soles"][pos],
                target_class=mel_idx,
                temperature=temperature,
                device=run_device,
            )
            overlap = compute_gradcam_lesion_overlap(cam_res.heatmap, gt_masks[pos])
            logger.info(
                "Palms/soles Grad-CAM tile (%s): %s | orig P(MEL)=%.4f | torso P(MEL)=%.4f | overlap=%.4f",
                tag,
                ps_df.iloc[pos]["image"],
                base_p_mel[pos],
                probs_by_site["anterior torso"][pos, mel_idx],
                overlap,
            )
            ax_img.imshow(cam_res.overlay_rgb)
            ax_img.set_title(
                f"{ps_df.iloc[pos]['image']} | {tag} ({ps_sources[pos]})",
                fontsize=9.4,
                fontweight="bold",
            )
            ax_img.set_xlabel(
                f"P(MEL) gốc={base_p_mel[pos]:.2f} | ->torso={probs_by_site['anterior torso'][pos, mel_idx]:.2f} | Phủ tổn thương={overlap:.1%}",
                fontsize=8.4,
            )
        else:
            ax_img.imshow(images_rgb[pos])
            ax_img.set_title(f"{ps_df.iloc[pos]['image']} | {tag}", fontsize=9.4, fontweight="bold")
        ax_img.set_xticks([])
        ax_img.set_yticks([])

    fig.suptitle(
        "Kiểm chứng học đường tắt vị trí palms/soles trên tập test (92 ảnh: 45 MEL, 38 NV, 7 SCC, 2 BKL)",
        fontsize=11.6,
        fontweight="bold",
    )
    fig.savefig(figure_output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return cf_df

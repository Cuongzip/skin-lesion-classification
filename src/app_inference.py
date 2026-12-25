"""Inference, Grad-CAM, OOD screening, and optional Mini U-Net ROI helpers for the Streamlit demo (W6.1)."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import cv2
import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray
from PIL import Image, ImageOps
from torch import Tensor, nn

from src.config import (
    APP_DIR,
    CLASS_NAMES,
    DEFAULT_SEED,
    IMAGE_SIZE,
    MODELS_DIR,
    NUM_CLASSES,
    PROJECT_ROOT,
    REFERRAL_CLASSES,
)
from src.data.dataset import build_transforms
from src.evaluation.calibration import (
    DEFAULT_CALIBRATION_TEMP_PATH,
    apply_symmetric_tta_views,
    apply_temperature_scaling,
    combine_model_logits,
    load_calibration_temp_json,
)
from src.evaluation.gradcam import GradCAMResult, compute_gradcam_for_rgb
from src.evaluation.metrics import compute_referral_probabilities
from src.evaluation.ood import (
    DEFAULT_OOD_ARTIFACT_PATH,
    DEFAULT_OOD_META_JSON_PATH,
    OOD_WARNING_MESSAGE,
    UNCERTAINTY_WARNING_MESSAGE,
    DermoscopyOODDetector,
    OODAssessment,
    extract_visual_embedding_for_rgb,
    load_frozen_ood_backbone,
)
from src.evaluation.sample_cases import DEFAULT_SAMPLE_CASES_JSON_PATH, validate_sample_cases_payload
from src.evaluation.thresholding import DEFAULT_REFERRAL_CONFIG_PATH, load_referral_config
from src.features.metadata import MetadataPreprocessor
from src.features.roi_crop import RoiCropConfig, RoiCropResult
from src.models.unet_seg import DEFAULT_UNET_CHECKPOINT_PATH, crop_roi_with_mini_unet, load_mini_unet
from src.training.trainer import load_model_from_checkpoint
from src.utils import format_display_path, resolve_relative_path, seed_everything

# Mandatory clinical safety banner required verbatim across all demo views.
CLINICAL_DISCLAIMER_VI: Final[str] = (
    "Công cụ hỗ trợ sàng lọc trên ảnh soi da, chưa kiểm định cho da châu Á, "
    "không thay thế chẩn đoán của bác sĩ chuyên khoa."
)

DEFAULT_METADATA_PREPROCESSOR_PATH: Final[Path] = MODELS_DIR / "metadata_preprocessor.joblib"
DEFAULT_OOD_SAMPLE_IMAGE_PATH: Final[Path] = APP_DIR / "assets" / "ood_sample_non_dermoscopic.png"

CLASS_LABELS_VI: Final[dict[str, str]] = {
    "MEL": "U hắc tố ác tính (Melanoma)",
    "NV": "Nốt ruồi lành tính (Melanocytic nevus)",
    "BCC": "Ung thư biểu mô tế bào đáy (Basal cell carcinoma)",
    "AK": "Dày sừng quang hóa - tiền ung thư (Actinic keratosis)",
    "BKL": "Tổn thương dày sừng lành tính (Benign keratosis)",
    "DF": "U xơ da lành tính (Dermatofibroma)",
    "VASC": "Tổn thương mạch máu lành tính (Vascular lesion)",
    "SCC": "Ung thư biểu mô tế bào vảy (Squamous cell carcinoma)",
}

SEX_DISPLAY_TO_VALUE: Final[dict[str, str | None]] = {
    "Bỏ trống / Không rõ": None,
    "Nam (male)": "male",
    "Nữ (female)": "female",
}

SITE_DISPLAY_TO_VALUE: Final[dict[str, str | None]] = {
    "Bỏ trống / Không rõ": None,
    "Thân trước (anterior torso)": "anterior torso",
    "Thân sau (posterior torso)": "posterior torso",
    "Thân bên (lateral torso)": "lateral torso",
    "Đầu / cổ (head/neck)": "head/neck",
    "Chi trên (upper extremity)": "upper extremity",
    "Chi dưới (lower extremity)": "lower extremity",
    "Lòng bàn tay / bàn chân (palms/soles)": "palms/soles",
    "Vùng miệng / sinh dục (oral/genital)": "oral/genital",
}

_MISSING_STR_TOKENS: Final[frozenset[str]] = frozenset({"", "unknown", "none", "null", "na", "n/a", "nan"})


@dataclass(frozen=True)
class LoadedClassifierEntry:
    """Single loaded classification checkpoint participating in inference."""

    name: str
    model: nn.Module
    backbone_name: str
    is_multimodal: bool
    weight: float


@dataclass(frozen=True)
class LoadedScreeningBundle:
    """All locked checkpoints, preprocessors, calibration/referral configs, OOD, and Mini U-Net."""

    classifiers: tuple[LoadedClassifierEntry, ...]
    gradcam_entry: LoadedClassifierEntry
    metadata_preprocessor: MetadataPreprocessor
    temperature: float
    tau_star: float
    min_sensitivity_target: float
    model_id: str
    default_use_tta: bool
    device: torch.device
    ood_detector: DermoscopyOODDetector | None = None
    ood_encoder: nn.Module | None = None
    ood_backbone_name: str = "convnext_tiny"
    mini_unet: nn.Module | None = None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScreeningPrediction:
    """End-to-end single-image screening verdict covering all 5 mandatory demo components."""

    input_rgb: NDArray[np.uint8]
    effective_rgb: NDArray[np.uint8]
    raw_logits: NDArray[np.float32]
    calibrated_probs: NDArray[np.float32]
    top3: tuple[tuple[str, float], ...]
    predicted_class: str
    predicted_class_idx: int
    p_refer: float
    tau_star: float
    refer_recommended: bool
    temperature: float
    use_tta: bool
    gradcam: GradCAMResult
    ood: OODAssessment | None
    used_mini_unet: bool
    roi_result: RoiCropResult | None
    roi_mask: NDArray[np.uint8] | None
    metadata_used: dict[str, Any]
    metadata_missing_all: bool
    infer_time_ms: float


def load_rgb_image(source: Path | Image.Image) -> NDArray[np.uint8]:
    """Load an image path or PIL Image into a contiguous (H, W, 3) uint8 RGB array honoring EXIF orientation."""
    if isinstance(source, Image.Image):
        img = ImageOps.exif_transpose(source).convert("RGB")
        return np.ascontiguousarray(np.asarray(img, dtype=np.uint8))

    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp ảnh tại {format_display_path(path)}")
    with Image.open(path) as handle:
        img = ImageOps.exif_transpose(handle).convert("RGB")
        return np.ascontiguousarray(np.asarray(img, dtype=np.uint8))


def load_sample_cases(sample_cases_path: Path = DEFAULT_SAMPLE_CASES_JSON_PATH) -> dict[str, Any]:
    """Load and validate the curated 10-case H5 test sample file (app/sample_cases.json)."""
    source = Path(sample_cases_path)
    if not source.is_file():
        raise FileNotFoundError(f"Thiếu tệp ca mẫu H5 tại {format_display_path(source)}")
    payload = cast(dict[str, Any], json.loads(source.read_text(encoding="utf-8")))
    validate_sample_cases_payload(payload)
    return payload


def resolve_sample_case_image_path(case_entry: dict[str, Any], *, project_root: Path = PROJECT_ROOT) -> Path:
    """Resolve a sample case's relative POSIX image path safely against PROJECT_ROOT."""
    rel = str(case_entry["image_path"])
    return resolve_relative_path(rel, root=project_root)


def _clean_optional_age(value: float | int | str | None) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        token = value.strip().lower()
        if token in _MISSING_STR_TOKENS:
            return None
        parsed = float(token)
    else:
        parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0:
        return None
    return parsed


def _clean_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    token = value.strip()
    if token.lower() in _MISSING_STR_TOKENS:
        return None
    return token


def _load_ood_backbone_name(meta_json_path: Path = DEFAULT_OOD_META_JSON_PATH) -> str:
    if meta_json_path.is_file():
        try:
            meta = cast(dict[str, Any], json.loads(meta_json_path.read_text(encoding="utf-8")))
            name = str(meta.get("backbone_name", "")).strip()
            if name:
                return name
        except (OSError, ValueError, TypeError):
            pass
    return "convnext_tiny"


def load_screening_bundle(
    *,
    calibration_temp_path: Path = DEFAULT_CALIBRATION_TEMP_PATH,
    referral_config_path: Path = DEFAULT_REFERRAL_CONFIG_PATH,
    metadata_preprocessor_path: Path = DEFAULT_METADATA_PREPROCESSOR_PATH,
    ood_artifact_path: Path = DEFAULT_OOD_ARTIFACT_PATH,
    ood_meta_json_path: Path = DEFAULT_OOD_META_JSON_PATH,
    mini_unet_path: Path = DEFAULT_UNET_CHECKPOINT_PATH,
    device: torch.device | str | None = None,
    load_ood: bool = True,
    load_unet: bool = True,
    ood_pretrained: bool = True,
    allow_partial_ensemble: bool = False,
    project_root: Path = PROJECT_ROOT,
) -> LoadedScreeningBundle:
    """Load locked H4/H5 model weights, temperature T*, referral threshold tau*, OOD detector, and Mini U-Net."""
    seed_everything(DEFAULT_SEED)
    run_device = (
        torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    cal_cfg = load_calibration_temp_json(calibration_temp_path)
    ref_cfg = load_referral_config(referral_config_path)

    temperature = float(cal_cfg["temperature"])
    ref_temp = float(ref_cfg["temperature"])
    if not np.isclose(temperature, ref_temp, rtol=1e-4, atol=1e-5):
        raise ValueError(
            f"Lệch nhiệt độ giữa calibration_temp.json ({temperature:.6f}) và referral_config.json ({ref_temp:.6f})."
        )

    tau_star = float(ref_cfg["tau_star"])
    min_sens = float(ref_cfg.get("min_sensitivity", 0.90))
    model_id = str(cal_cfg.get("model_id", "ensemble_4models_tta4x"))
    default_use_tta = bool(cal_cfg.get("use_tta", True))

    prep_h3 = MetadataPreprocessor.load(metadata_preprocessor_path)

    raw_ckpts = list(cal_cfg.get("checkpoints", []))
    raw_weights = [float(w) for w in cal_cfg.get("weights", [])]
    if not raw_ckpts or len(raw_ckpts) != len(raw_weights):
        raise ValueError("calibration_temp.json phải chứa danh sách checkpoints và weights khớp độ dài.")
    if any((not math.isfinite(w)) or w <= 0.0 for w in raw_weights):
        raise ValueError("Mọi trọng số trong calibration_temp.json phải hữu hạn và dương (> 0).")

    warnings_list: list[str] = []
    missing_ckpts: list[Path] = []
    entries: list[LoadedClassifierEntry] = []
    for rel_ckpt, weight in zip(raw_ckpts, raw_weights, strict=True):
        ckpt_path = resolve_relative_path(str(rel_ckpt), root=project_root)
        if not ckpt_path.is_file():
            missing_ckpts.append(ckpt_path)
            continue
        model, payload = load_model_from_checkpoint(ckpt_path, device=run_device)
        model.eval()
        entries.append(
            LoadedClassifierEntry(
                name=ckpt_path.stem,
                model=model,
                backbone_name=str(payload["backbone_name"]),
                is_multimodal=bool(payload.get("is_multimodal", False)),
                weight=float(weight),
            )
        )

    if missing_ckpts and not allow_partial_ensemble:
        missing_str = ", ".join(format_display_path(p) for p in missing_ckpts)
        raise FileNotFoundError(
            f"Thiếu checkpoint trong tổ hợp đã khóa ({len(missing_ckpts)}/{len(raw_ckpts)}): {missing_str}. "
            "Cần tải đủ toàn bộ checkpoint để bảo toàn hiệu chỉnh T* và ngưỡng tau*."
        )

    if not entries:
        expected_list = ", ".join(str(p) for p in raw_ckpts)
        raise FileNotFoundError(
            f"Không tìm thấy trọng số mô hình nào trong models/. Cần tải các checkpoint: {expected_list}."
        )

    if missing_ckpts:
        missing_str = ", ".join(format_display_path(p) for p in missing_ckpts)
        model_id = f"{model_id} (partial {len(entries)}/{len(raw_ckpts)})"
        warnings_list.append(
            f"Đang chạy tập con {len(entries)}/{len(raw_ckpts)} mô hình do thiếu checkpoint: {missing_str}. "
            f"Lưu ý: nhiệt độ T* = {temperature:.6f}, ngưỡng tau* = {tau_star:.6f} và mục tiêu độ nhạy >= "
            f"{min_sens * 100.0:.0f}% được khóa cho tổ hợp đầy đủ nên không còn khớp chính xác trên tập con này."
        )

    total_weight = sum(entry.weight for entry in entries)
    if not math.isfinite(total_weight) or total_weight <= 0.0:
        raise ValueError(f"Tổng trọng số tổ hợp phải hữu hạn và dương, nhận được {total_weight}.")
    normalized_entries = tuple(
        LoadedClassifierEntry(
            name=entry.name,
            model=entry.model,
            backbone_name=entry.backbone_name,
            is_multimodal=entry.is_multimodal,
            weight=entry.weight / total_weight,
        )
        for entry in entries
    )

    # Prefer highest-weight multimodal checkpoint (ConvNeXt-Tiny + Meta H3) for Grad-CAM attribution.
    multimodal_entries = [entry for entry in normalized_entries if entry.is_multimodal]
    gradcam_entry = max(multimodal_entries or list(normalized_entries), key=lambda e: e.weight)

    ood_detector: DermoscopyOODDetector | None = None
    ood_encoder: nn.Module | None = None
    ood_backbone_name = _load_ood_backbone_name(ood_meta_json_path)
    if load_ood:
        if ood_artifact_path.is_file():
            ood_detector = DermoscopyOODDetector.load(ood_artifact_path)
            try:
                ood_encoder = load_frozen_ood_backbone(
                    ood_backbone_name,
                    pretrained=ood_pretrained,
                    device=run_device,
                )
            except Exception as exc:
                warnings_list.append(
                    f"Không nạp được backbone OOD đóng băng ({ood_backbone_name}): {exc}. "
                    "Tạm tắt cả cảnh báo OOD khoảng cách đặc trưng và cảnh báo entropy dự đoán."
                )
                ood_detector = None
                ood_encoder = None
        else:
            warnings_list.append(f"Thiếu tệp bộ phát hiện OOD tại {format_display_path(ood_artifact_path)}.")

    mini_unet: nn.Module | None = None
    if load_unet:
        if mini_unet_path.is_file():
            mini_unet, _ = load_mini_unet(mini_unet_path, device=run_device)
            mini_unet.eval()
        else:
            warnings_list.append(
                f"Thiếu trọng số Mini U-Net tại {format_display_path(mini_unet_path)}; công tắc ROI sẽ bị tắt."
            )

    return LoadedScreeningBundle(
        classifiers=normalized_entries,
        gradcam_entry=gradcam_entry,
        metadata_preprocessor=prep_h3,
        temperature=temperature,
        tau_star=tau_star,
        min_sensitivity_target=min_sens,
        model_id=model_id,
        default_use_tta=default_use_tta,
        device=run_device,
        ood_detector=ood_detector,
        ood_encoder=ood_encoder,
        ood_backbone_name=ood_backbone_name,
        mini_unet=mini_unet,
        warnings=tuple(warnings_list),
    )


def _predict_single_entry_logits(
    entry: LoadedClassifierEntry,
    image_rgb: NDArray[np.uint8],
    *,
    meta_vector: NDArray[np.float32] | None,
    device: torch.device,
    use_tta: bool,
    use_amp: bool,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> NDArray[np.float32]:
    val_transform = build_transforms(
        split="val",
        backbone_name=entry.backbone_name,
        aug_level="none",
        image_size=image_size,
    )
    img_tensor = cast(Tensor, val_transform(image=image_rgb)["image"]).unsqueeze(0).to(device)

    meta_tensor: Tensor | None = None
    if entry.is_multimodal and meta_vector is not None:
        meta_tensor = torch.as_tensor(meta_vector, dtype=torch.float32, device=device)
        if meta_tensor.ndim == 1:
            meta_tensor = meta_tensor.unsqueeze(0)

    amp_enabled = use_amp and device.type == "cuda"
    was_training = entry.model.training
    entry.model.eval()
    try:
        with torch.inference_mode():
            views = apply_symmetric_tta_views(img_tensor) if use_tta else (img_tensor,)
            accum: Tensor | None = None
            for view in views:
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                    view_logits: Tensor = entry.model(view, meta_tensor) if entry.is_multimodal else entry.model(view)
                view_fp32 = view_logits.float()
                accum = view_fp32 if accum is None else (accum + view_fp32)
            assert accum is not None
            mean_logits = (accum / float(len(views))).cpu().numpy().astype(np.float32)
    finally:
        if was_training:
            entry.model.train()
    return np.ascontiguousarray(mean_logits, dtype=np.float32)


def predict_single_image(
    bundle: LoadedScreeningBundle,
    image_rgb: NDArray[np.uint8],
    *,
    age_approx: float | int | str | None = None,
    sex: str | None = None,
    anatom_site_general: str | None = None,
    use_tta: bool | None = None,
    use_mini_unet_roi: bool = False,
    gradcam_target_class: int | None = None,
    roi_config: RoiCropConfig | None = None,
    use_amp: bool = True,
) -> ScreeningPrediction:
    """Run full 5-component dermoscopy screening on one RGB uint8 image with optional metadata and Mini U-Net."""
    if (
        not isinstance(image_rgb, np.ndarray)
        or image_rgb.ndim != 3
        or image_rgb.shape[2] != 3
        or image_rgb.dtype != np.uint8
    ):
        raise ValueError("image_rgb phải là mảng uint8 RGB có kích thước (H, W, 3).")

    t0 = time.perf_counter()
    resolved_tta = bundle.default_use_tta if use_tta is None else bool(use_tta)

    clean_age = _clean_optional_age(age_approx)
    clean_sex = _clean_optional_text(sex)
    clean_site = _clean_optional_text(anatom_site_general)
    metadata_missing_all = clean_age is None and clean_sex is None and clean_site is None

    # Optional metadata safety: missing fields map cleanly to train median & 'unknown'.
    meta_record: dict[str, Any] = {
        "age_approx": clean_age,
        "sex": clean_sex,
        "anatom_site_general": clean_site,
    }
    meta_matrix = bundle.metadata_preprocessor.transform(meta_record)
    meta_vec = np.ascontiguousarray(meta_matrix[0], dtype=np.float32)
    resolved_meta_display: dict[str, Any] = {
        "age_approx": clean_age
        if clean_age is not None
        else f"Khuyết -> trung vị train ({bundle.metadata_preprocessor.age_median_:.0f})",
        "sex": clean_sex if clean_sex is not None else "unknown",
        "anatom_site_general": clean_site if clean_site is not None else "unknown",
    }

    # Optional Mini U-Net automatic ROI cropping (+5 bonus extension).
    effective_rgb = image_rgb
    roi_result: RoiCropResult | None = None
    roi_mask: NDArray[np.uint8] | None = None
    used_mini_unet = False
    if use_mini_unet_roi and bundle.mini_unet is not None:
        roi_result, roi_mask, _prob_map = crop_roi_with_mini_unet(
            image_rgb,
            bundle.mini_unet,
            device=bundle.device,
            roi_config=roi_config,
            use_amp=use_amp,
        )
        effective_rgb = roi_result.image
        used_mini_unet = True

    # Classify using locked ensemble (or available subset) with optional symmetric 4x TTA.
    logits_per_model: list[NDArray[np.float32]] = []
    weights_per_model: list[float] = []
    for entry in bundle.classifiers:
        logits_2d = _predict_single_entry_logits(
            entry,
            effective_rgb,
            meta_vector=meta_vec if entry.is_multimodal else None,
            device=bundle.device,
            use_tta=resolved_tta,
            use_amp=use_amp,
        )
        logits_per_model.append(logits_2d)
        weights_per_model.append(entry.weight)

    blended_2d = combine_model_logits(logits_per_model, weights=weights_per_model)
    raw_logits_1d = np.ascontiguousarray(blended_2d[0], dtype=np.float32)
    cal_probs_1d = np.ascontiguousarray(
        apply_temperature_scaling(blended_2d, bundle.temperature)[0],
        dtype=np.float32,
    )

    order = np.argsort(-cal_probs_1d)
    top3 = tuple((CLASS_NAMES[int(idx)], float(cal_probs_1d[int(idx)])) for idx in order[:3])
    pred_idx = int(order[0])
    pred_name = CLASS_NAMES[pred_idx]

    p_refer = float(compute_referral_probabilities(cal_probs_1d[None, :])[0])
    refer_recommended = bool(p_refer >= bundle.tau_star)

    # Grad-CAM on the primary multimodal model (ConvNeXt-Tiny + Meta H3).
    gradcam_res = compute_gradcam_for_rgb(
        bundle.gradcam_entry.model,
        effective_rgb,
        backbone_name=bundle.gradcam_entry.backbone_name,
        metadata=meta_vec if bundle.gradcam_entry.is_multimodal else None,
        target_class=pred_idx if gradcam_target_class is None else int(gradcam_target_class),
        temperature=bundle.temperature,
        device=bundle.device,
    )

    # OOD + predictive uncertainty assessment strictly on original input RGB (frozen H2 encoder).
    ood_assessment: OODAssessment | None = None
    if bundle.ood_detector is not None and bundle.ood_encoder is not None:
        ood_emb = extract_visual_embedding_for_rgb(
            bundle.ood_encoder,
            image_rgb,
            backbone_name=bundle.ood_backbone_name,
            device=bundle.device,
        )
        ood_assessment = bundle.ood_detector.score_one(ood_emb, probs=cal_probs_1d)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ScreeningPrediction(
        input_rgb=image_rgb,
        effective_rgb=effective_rgb,
        raw_logits=raw_logits_1d,
        calibrated_probs=cal_probs_1d,
        top3=top3,
        predicted_class=pred_name,
        predicted_class_idx=pred_idx,
        p_refer=p_refer,
        tau_star=bundle.tau_star,
        refer_recommended=refer_recommended,
        temperature=bundle.temperature,
        use_tta=resolved_tta,
        gradcam=gradcam_res,
        ood=ood_assessment,
        used_mini_unet=used_mini_unet,
        roi_result=roi_result,
        roi_mask=roi_mask,
        metadata_used=resolved_meta_display,
        metadata_missing_all=metadata_missing_all,
        infer_time_ms=elapsed_ms,
    )


def draw_mask_contour_overlay(
    image_rgb: NDArray[np.uint8],
    binary_mask: NDArray[np.uint8],
    *,
    contour_color: tuple[int, int, int] = (0, 229, 176),
    thickness: int = 2,
) -> NDArray[np.uint8]:
    """Overlay predicted Mini U-Net lesion mask tint and boundary contour on an RGB image."""
    mask_u8 = (np.asarray(binary_mask) > 0).astype(np.uint8)
    if mask_u8.shape[:2] != image_rgb.shape[:2]:
        mask_u8 = np.asarray(
            cv2.resize(mask_u8, (image_rgb.shape[1], image_rgb.shape[0]), interpolation=cv2.INTER_NEAREST),
            dtype=np.uint8,
        )

    canvas = image_rgb.astype(np.float32).copy()
    tint = np.array(contour_color, dtype=np.float32)
    mask_bool = mask_u8 > 0
    canvas[mask_bool] = 0.78 * canvas[mask_bool] + 0.22 * tint
    out = np.clip(np.round(canvas), 0.0, 255.0).astype(np.uint8)

    contours, _ = cv2.findContours(mask_u8 * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(out, contours, -1, contour_color, thickness=max(1, int(thickness)))
    return np.ascontiguousarray(out, dtype=np.uint8)


def build_probability_bar_figure(
    calibrated_probs: Sequence[float] | NDArray[np.floating[Any]],
    *,
    temperature: float,
    tau_star: float,
    p_refer: float,
) -> Figure:
    """Create a colorblind-safe horizontal bar chart of calibrated 8-class probabilities."""
    probs = np.asarray(calibrated_probs, dtype=np.float64)
    if probs.shape != (NUM_CLASSES,):
        raise ValueError(f"Expected {NUM_CLASSES} class probabilities, got shape {probs.shape}.")

    referral_set = set(REFERRAL_CLASSES)
    order = np.argsort(probs)
    labels = [f"{CLASS_NAMES[int(i)]}{'*' if CLASS_NAMES[int(i)] in referral_set else ''}" for i in order]
    values_pct = [float(probs[int(i)]) * 100.0 for i in order]
    referral_color = "#C2410C"
    benign_color = "#1E5F74"
    colors = [referral_color if CLASS_NAMES[int(i)] in referral_set else benign_color for i in order]

    # Use the thread-safe OO Figure API so background worker threads never touch pyplot/TkAgg.
    fig = Figure(figsize=(6.8, 3.7), dpi=150, layout="constrained", facecolor="#FAFBF9")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.set_facecolor("#FAFBF9")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#475569", length=0)

    y_pos = np.arange(NUM_CLASSES)
    bars = ax.barh(y_pos, values_pct, height=0.62, color=colors, edgecolor="none")

    for bar, pct in zip(bars, values_pct, strict=True):
        ax.text(
            min(pct + 1.4, 101.0),
            bar.get_y() + bar.get_height() / 2.0,
            f"{pct:.2f}%",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold" if pct >= 15.0 else "normal",
            color="#0F172A",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.2, fontweight="bold", color="#0F172A")
    ax.set_xlim(0.0, 114.0)
    ax.set_xlabel(f"Xác suất đã hiệu chỉnh nhiệt độ T* = {temperature:.4f} (%)", color="#334155")
    ax.set_title(
        f"Phân bố xác suất 8 lớp (* nhóm chuyển khám; s_refer = {p_refer * 100.0:.2f}% vs τ* = {tau_star * 100.0:.2f}%)",
        fontsize=9.4,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )
    ax.grid(axis="x", color="#CBD5E1", alpha=0.55, linestyle="--")
    ax.set_axisbelow(True)

    # Compact color legend distinguishing referral vs benign groups.
    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(facecolor=referral_color, edgecolor="none", label="Nhóm ác tính / chuyển khám (MEL, BCC, SCC, AK)"),
            Patch(facecolor=benign_color, edgecolor="none", label="Nhóm lành tính (NV, BKL, DF, VASC)"),
        ],
        loc="lower right",
        fontsize=7.8,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#D5DDD9",
        framealpha=0.96,
    )
    return fig


__all__ = [
    "CLASS_LABELS_VI",
    "CLINICAL_DISCLAIMER_VI",
    "DEFAULT_METADATA_PREPROCESSOR_PATH",
    "DEFAULT_OOD_SAMPLE_IMAGE_PATH",
    "OOD_WARNING_MESSAGE",
    "SEX_DISPLAY_TO_VALUE",
    "SITE_DISPLAY_TO_VALUE",
    "UNCERTAINTY_WARNING_MESSAGE",
    "LoadedClassifierEntry",
    "LoadedScreeningBundle",
    "ScreeningPrediction",
    "build_probability_bar_figure",
    "draw_mask_contour_overlay",
    "load_rgb_image",
    "load_sample_cases",
    "load_screening_bundle",
    "predict_single_image",
    "resolve_sample_case_image_path",
]

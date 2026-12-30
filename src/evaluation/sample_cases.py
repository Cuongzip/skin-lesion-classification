"""Deterministic curation and validation of 10 locked test sample cases for Streamlit."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.config import (
    APP_DIR,
    BENIGN_CLASSES,
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_SEED,
    EXPECTED_SPLIT_COUNTS,
    LABELS_CSV_PATH,
    REFERRAL_CLASSES,
    TABLES_DIR,
)
from src.data.leakage_check import load_verified_labels
from src.evaluation.bootstrap import build_cluster_ids_from_df
from src.evaluation.calibration import (
    DEFAULT_CALIBRATION_TEMP_PATH,
    apply_temperature_scaling,
    load_calibration_temp_json,
    load_h4_logits_npz,
)
from src.evaluation.evaluate_test import DEFAULT_TEST_LOGITS_PATH
from src.evaluation.metrics import compute_referral_probabilities
from src.evaluation.thresholding import (
    DEFAULT_REFERRAL_CONFIG_PATH,
    load_referral_config,
)
from src.io_utils import save_json_atomically
from src.utils import format_display_path, get_logger, seed_everything

logger = get_logger("src.evaluation.sample_cases")

DEFAULT_SAMPLE_CASES_JSON_PATH: Final[Path] = APP_DIR / "sample_cases.json"
DEFAULT_MISSING_AUDIT_JSON_PATH: Final[Path] = TABLES_DIR / "missing_lesion_audit_summary.json"
SAMPLE_CASES_SCHEMA_VERSION: Final[str] = "1.0"
EXPECTED_SAMPLE_CASE_COUNT: Final[int] = 10

_FORBIDDEN_DASH_TOKENS: Final[tuple[str, ...]] = ("\u2014", "\u2013", "--")
_REQUIRED_CASE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "case_id",
        "scenario_key",
        "display_name",
        "title_vi",
        "clinical_note_vi",
        "image",
        "split",
        "image_path",
        "mask_path",
        "lesion_id",
        "cluster_id",
        "true_label",
        "true_label_idx",
        "true_is_referral",
        "metadata",
        "expected_prediction",
    }
)


@dataclass(frozen=True)
class _CaseCandidate:
    """Single locked test observation enriched with calibrated probabilities and cluster key."""

    image: str
    image_path: str
    mask_path: str
    lesion_id: str | None
    cluster_id: str
    true_label: str
    true_label_idx: int
    true_is_referral: bool
    age_approx: float | None
    sex: str | None
    anatom_site_general: str | None
    has_complete_meta: bool
    probs: tuple[float, ...]
    pred_label: str
    pred_label_idx: int
    pred_prob: float
    s_refer: float
    refer_recommended: bool

    def prob_of(self, class_name: str) -> float:
        return self.probs[CLASS_TO_IDX[class_name]]


@dataclass(frozen=True)
class _ScenarioSpec:
    """Selection priority, display title, and Vietnamese note builder for one sample slot."""

    case_id: str
    scenario_key: str
    display_name: str
    title_vi: str
    filter_fn: Callable[[_CaseCandidate], bool]
    sort_key_fn: Callable[[_CaseCandidate, float], tuple[Any, ...]]
    note_fn: Callable[[_CaseCandidate, float], str]


def _clean_optional_str(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text if text else None


def _clean_optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool) or pd.isna(value):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _format_raw_subpath(raw_rel_path: str) -> str:
    cleaned = raw_rel_path.strip().replace("\\", "/").lstrip("/")
    if not cleaned:
        raise ValueError("Empty relative dataset asset path in labels.csv.")
    rel_obj = Path(cleaned)
    if rel_obj.is_absolute() or rel_obj.drive or ".." in rel_obj.parts:
        raise ValueError(f"Unsafe dataset asset path: {raw_rel_path!r}")
    if cleaned.startswith("data/raw/"):
        return cleaned
    return f"data/raw/{cleaned}"


def _load_suspected_duplicate_ids(audit_summary_path: Path | None) -> set[str]:
    if audit_summary_path is None or not audit_summary_path.is_file():
        return set()
    payload = json.loads(audit_summary_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return set()
    suspected = payload.get("suspected_test_images", [])
    if not isinstance(suspected, list):
        return set()
    return {str(item).strip() for item in suspected if str(item).strip()}


def _build_candidates(
    test_df: pd.DataFrame,
    probs: NDArray[np.floating[Any]],
    tau_star: float,
) -> list[_CaseCandidate]:
    referral_set = set(REFERRAL_CLASSES)
    s_refer_arr = compute_referral_probabilities(probs)
    clusters = build_cluster_ids_from_df(test_df)

    candidates: list[_CaseCandidate] = []
    for row_idx in range(len(test_df)):
        row = test_df.iloc[row_idx]
        image_id = str(row["image"]).strip()
        true_label = str(row["label"]).strip()
        true_idx = CLASS_TO_IDX[true_label]
        lesion_id = _clean_optional_str(row["lesion_id"])
        age_approx = _clean_optional_float(row["age_approx"])
        sex = _clean_optional_str(row["sex"])
        anatom_site = _clean_optional_str(row["anatom_site_general"])
        has_complete_meta = (age_approx is not None) and (sex is not None) and (anatom_site is not None)

        row_probs = probs[row_idx].astype(np.float64)
        pred_idx = int(np.argmax(row_probs))
        pred_label = CLASS_NAMES[pred_idx]
        s_refer = float(s_refer_arr[row_idx])
        exact_refer = s_refer >= tau_star
        rounded_refer = round(s_refer, 6) >= tau_star
        if exact_refer != rounded_refer:
            raise RuntimeError(
                f"Rounded s_refer={round(s_refer, 6)} for {image_id} crosses tau*={tau_star}; "
                "cannot guarantee consistent serialized threshold decision."
            )

        candidates.append(
            _CaseCandidate(
                image=image_id,
                image_path=_format_raw_subpath(str(row["image_path"])),
                mask_path=_format_raw_subpath(str(row["mask_path"])),
                lesion_id=lesion_id,
                cluster_id=str(clusters[row_idx]),
                true_label=true_label,
                true_label_idx=true_idx,
                true_is_referral=true_label in referral_set,
                age_approx=age_approx,
                sex=sex,
                anatom_site_general=anatom_site,
                has_complete_meta=has_complete_meta,
                probs=tuple(float(v) for v in row_probs.tolist()),
                pred_label=pred_label,
                pred_label_idx=pred_idx,
                pred_prob=float(row_probs[pred_idx]),
                s_refer=s_refer,
                refer_recommended=exact_refer,
            )
        )
    return candidates


def _scenario_specs() -> tuple[_ScenarioSpec, ...]:
    benign_set = set(BENIGN_CLASSES)

    def _note_mel_typical(c: _CaseCandidate, tau: float) -> str:
        return (
            f"Ca MEL điển hình được phát hiện chính xác với P(MEL) = {c.prob_of('MEL'):.3f} "
            f"và s_refer = {c.s_refer:.3f} vượt xa ngưỡng chuyển khám tau* = {tau:.3f}."
        )

    def _note_mel_rescued(c: _CaseCandidate, tau: float) -> str:
        return (
            f"Ca MEL khó có nhãn đứng đầu là {c.pred_label} ({c.pred_prob:.3f}) nhưng tổng xác suất "
            f"nhóm ác tính s_refer = {c.s_refer:.3f} vẫn đạt ngưỡng tau* = {tau:.3f} nên được giữ lại chuyển khám."
        )

    def _note_mel_fn(c: _CaseCandidate, tau: float) -> str:
        return (
            f"Ca MEL không điển hình dự đoán là {c.pred_label} ({c.pred_prob:.3f}) với "
            f"s_refer = {c.s_refer:.3f} thấp hơn ngưỡng tau* = {tau:.3f}, minh họa giới hạn sàng lọc và vai trò cảnh báo y tế."
        )

    def _note_bcc_typical(c: _CaseCandidate, tau: float) -> str:
        return (
            f"Ca BCC điển hình có xác suất P(BCC) = {c.prob_of('BCC'):.3f} và "
            f"s_refer = {c.s_refer:.3f} >= tau* = {tau:.3f}, hệ thống khuyến nghị chuyển khám chuyên khoa."
        )

    def _note_scc_typical(c: _CaseCandidate, tau: float) -> str:
        return (
            f"Ca SCC điển hình trên tập kiểm thử đạt P(SCC) = {c.prob_of('SCC'):.3f} và "
            f"s_refer = {c.s_refer:.3f} >= tau* = {tau:.3f}, kích hoạt đúng khuyến nghị chuyển khám."
        )

    def _note_ak_referred(c: _CaseCandidate, tau: float) -> str:
        return (
            f"Tổn thương tiền ung thư AK có s_refer = {c.s_refer:.3f} >= tau* = {tau:.3f} "
            f"(dự đoán top-1 là {c.pred_label} {c.pred_prob:.3f}), minh họa lý do gộp AK vào nhóm chuyển khám."
        )

    def _note_nv_clear(c: _CaseCandidate, tau: float) -> str:
        return (
            f"Nốt ruồi lành tính NV rõ ràng với P(NV) = {c.prob_of('NV'):.3f} và "
            f"s_refer = {c.s_refer:.3f} << tau* = {tau:.3f}, không cần chuyển khám."
        )

    def _note_benign_borderline(c: _CaseCandidate, tau: float) -> str:
        site_txt = c.anatom_site_general or "không rõ vị trí"
        decision_txt = "vượt ngưỡng chuyển khám" if c.refer_recommended else "nằm ngay dưới ngưỡng chuyển khám"
        return (
            f"Ca lành tính {c.true_label} (vị trí {site_txt}) có dự đoán top-1 là {c.pred_label} ({c.pred_prob:.3f}) "
            f"và s_refer = {c.s_refer:.3f} {decision_txt} tau* = {tau:.3f}, minh họa đánh đổi độ nhạy và độ đặc hiệu."
        )

    def _note_df_rare(c: _CaseCandidate, tau: float) -> str:
        decision_txt = "khuyến nghị chuyển khám" if c.refer_recommended else "không chuyển khám"
        return (
            f"Ca lớp hiếm DF (chỉ 22 ảnh trong tập kiểm thử) được dự đoán là {c.pred_label} "
            f"({c.pred_prob:.3f}, s_refer = {c.s_refer:.3f} so với tau* = {tau:.3f}, {decision_txt})."
        )

    def _note_vasc_rare(c: _CaseCandidate, tau: float) -> str:
        decision_txt = "khuyến nghị chuyển khám" if c.refer_recommended else "không chuyển khám"
        return (
            f"Ca lớp hiếm VASC (chỉ 26 ảnh trong tập kiểm thử) được dự đoán là {c.pred_label} "
            f"({c.pred_prob:.3f}, s_refer = {c.s_refer:.3f} so với tau* = {tau:.3f}, {decision_txt})."
        )

    return (
        _ScenarioSpec(
            case_id="case_01_mel_typical_tp",
            scenario_key="mel_typical_tp",
            display_name="Ca 01: MEL điển hình (Khuyến nghị chuyển khám)",
            title_vi="U hắc tố ác tính (MEL) điển hình, độ tin cậy cao",
            filter_fn=lambda c: c.true_label == "MEL" and c.refer_recommended,
            sort_key_fn=lambda c, _tau: (
                c.pred_label == "MEL",
                c.has_complete_meta,
                round(c.prob_of("MEL"), 6),
                round(c.s_refer, 6),
            ),
            note_fn=_note_mel_typical,
        ),
        _ScenarioSpec(
            case_id="case_02_mel_borderline_rescued",
            scenario_key="mel_borderline_rescued",
            display_name="Ca 02: MEL vùng biên được cứu bởi ngưỡng chuyển khám",
            title_vi="Ca MEL khó được cứu nhờ tổng xác suất chuyển khám tau*",
            filter_fn=lambda c: c.true_label == "MEL" and c.refer_recommended,
            sort_key_fn=lambda c, tau: (
                c.pred_label in benign_set,
                c.pred_label != "MEL",
                c.s_refer <= 0.65,
                c.has_complete_meta,
                -abs(c.s_refer - (tau + 0.12)),
            ),
            note_fn=_note_mel_rescued,
        ),
        _ScenarioSpec(
            case_id="case_03_mel_early_missed_fn",
            scenario_key="mel_early_missed_fn",
            display_name="Ca 03: MEL giai đoạn sớm dưới ngưỡng (Âm tính giả)",
            title_vi="Ca MEL không điển hình lọt dưới ngưỡng chuyển khám (FN)",
            filter_fn=lambda c: c.true_label == "MEL" and not c.refer_recommended,
            sort_key_fn=lambda c, tau: (
                c.has_complete_meta,
                c.pred_label in {"NV", "BKL"},
                c.s_refer >= 0.05,
                -abs(c.s_refer - min(0.15, 0.6 * tau)),
            ),
            note_fn=_note_mel_fn,
        ),
        _ScenarioSpec(
            case_id="case_04_bcc_typical_tp",
            scenario_key="bcc_typical_tp",
            display_name="Ca 04: BCC điển hình (Khuyến nghị chuyển khám)",
            title_vi="Ung thư biểu mô tế bào đáy (BCC) điển hình",
            filter_fn=lambda c: c.true_label == "BCC" and c.refer_recommended,
            sort_key_fn=lambda c, _tau: (
                c.pred_label == "BCC",
                c.has_complete_meta,
                round(c.prob_of("BCC"), 6),
                round(c.s_refer, 6),
            ),
            note_fn=_note_bcc_typical,
        ),
        _ScenarioSpec(
            case_id="case_05_scc_typical_tp",
            scenario_key="scc_typical_tp",
            display_name="Ca 05: SCC điển hình (Khuyến nghị chuyển khám)",
            title_vi="Ung thư biểu mô tế bào vảy (SCC) điển hình",
            filter_fn=lambda c: c.true_label == "SCC" and c.refer_recommended,
            sort_key_fn=lambda c, _tau: (
                c.pred_label == "SCC",
                c.has_complete_meta,
                round(c.prob_of("SCC"), 6),
                round(c.s_refer, 6),
            ),
            note_fn=_note_scc_typical,
        ),
        _ScenarioSpec(
            case_id="case_06_ak_precancer_referred",
            scenario_key="ak_precancer_referred",
            display_name="Ca 06: AK tiền ung thư (Khuyến nghị chuyển khám)",
            title_vi="Dày sừng ánh sáng (AK) tiền ung thư được chuyển khám",
            filter_fn=lambda c: c.true_label == "AK" and c.refer_recommended,
            sort_key_fn=lambda c, _tau: (
                c.pred_label == "AK",
                c.has_complete_meta,
                round(c.prob_of("AK"), 6),
                round(c.s_refer, 6),
            ),
            note_fn=_note_ak_referred,
        ),
        _ScenarioSpec(
            case_id="case_07_nv_clear_benign_tn",
            scenario_key="nv_clear_benign_tn",
            display_name="Ca 07: NV lành tính rõ ràng (Theo dõi định kỳ)",
            title_vi="Nốt ruồi lành tính (NV) điển hình, nguy cơ ác tính thấp",
            filter_fn=lambda c: c.true_label == "NV" and not c.refer_recommended,
            sort_key_fn=lambda c, _tau: (
                c.pred_label == "NV",
                c.has_complete_meta,
                round(c.prob_of("NV"), 6),
                -round(c.s_refer, 6),
            ),
            note_fn=_note_nv_clear,
        ),
        _ScenarioSpec(
            case_id="case_08_benign_borderline_tradeoff",
            scenario_key="benign_borderline_tradeoff",
            display_name="Ca 08: Tổn thương lành tính sát ngưỡng chuyển khám",
            title_vi="Ca lành tính dễ nhầm sát ngưỡng chuyển khám tau*",
            filter_fn=lambda c: (
                c.true_label == "BKL" or (c.true_label == "NV" and c.anatom_site_general == "palms/soles")
            ),
            sort_key_fn=lambda c, tau: (
                c.true_label == "BKL",
                c.pred_label == "BKL",
                tau <= c.s_refer <= 0.65,
                c.s_refer >= tau,
                c.has_complete_meta,
                -abs(c.s_refer - (tau + 0.08)),
            ),
            note_fn=_note_benign_borderline,
        ),
        _ScenarioSpec(
            case_id="case_09_df_rare_class",
            scenario_key="df_rare_class",
            display_name="Ca 09: DF lớp hiếm (U xơ bì lành tính)",
            title_vi="U xơ bì lành tính (DF), đại diện lớp hiếm",
            filter_fn=lambda c: c.true_label == "DF",
            sort_key_fn=lambda c, _tau: (
                c.pred_label == "DF",
                not c.refer_recommended,
                c.has_complete_meta,
                round(c.prob_of("DF"), 6),
            ),
            note_fn=_note_df_rare,
        ),
        _ScenarioSpec(
            case_id="case_10_vasc_rare_class",
            scenario_key="vasc_rare_class",
            display_name="Ca 10: VASC lớp hiếm (Tổn thương mạch máu)",
            title_vi="Tổn thương mạch máu lành tính (VASC), đại diện lớp hiếm",
            filter_fn=lambda c: c.true_label == "VASC",
            sort_key_fn=lambda c, _tau: (
                c.pred_label == "VASC",
                not c.refer_recommended,
                c.has_complete_meta,
                round(c.prob_of("VASC"), 6),
            ),
            note_fn=_note_vasc_rare,
        ),
    )


def _sort_rank_key(spec: _ScenarioSpec, tau_star: float, candidate: _CaseCandidate) -> tuple[Any, ...]:
    raw_items = spec.sort_key_fn(candidate, tau_star)
    negated = tuple(-float(item) for item in raw_items)
    return (*negated, candidate.image)


def select_curated_test_cases(
    test_df: pd.DataFrame,
    probs: NDArray[np.floating[Any]],
    *,
    tau_star: float,
    excluded_image_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically curate 10 lesion-disjoint test cases spanning key clinical scenarios."""
    candidates = _build_candidates(test_df, probs, tau_star)
    excluded = excluded_image_ids or set()
    clean_pool = [c for c in candidates if c.image not in excluded]
    if len(clean_pool) < EXPECTED_SAMPLE_CASE_COUNT:
        clean_pool = candidates

    used_clusters: set[str] = set()
    selected_entries: list[dict[str, Any]] = []

    for spec in _scenario_specs():
        available = [c for c in clean_pool if c.cluster_id not in used_clusters and spec.filter_fn(c)]
        if not available:
            available = [c for c in candidates if c.cluster_id not in used_clusters and spec.filter_fn(c)]
        if not available:
            raise ValueError(f"No available test candidates satisfy scenario {spec.case_id!r}.")

        # Deterministic tie-break: maximize scenario score, then break exact ties by ascending image ID.
        chosen = min(available, key=partial(_sort_rank_key, spec, tau_star))
        used_clusters.add(chosen.cluster_id)

        ranked_indices = sorted(range(len(CLASS_NAMES)), key=lambda i: (-chosen.probs[i], i))
        top3 = [
            {
                "label": CLASS_NAMES[idx],
                "label_idx": int(idx),
                "prob": round(chosen.probs[idx], 6),
            }
            for idx in ranked_indices[:3]
        ]
        calibrated_probs = {cls_name: round(chosen.probs[idx], 6) for idx, cls_name in enumerate(CLASS_NAMES)}

        selected_entries.append(
            {
                "case_id": spec.case_id,
                "scenario_key": spec.scenario_key,
                "display_name": spec.display_name,
                "title_vi": spec.title_vi,
                "clinical_note_vi": spec.note_fn(chosen, tau_star),
                "image": chosen.image,
                "split": "test",
                "image_path": chosen.image_path,
                "mask_path": chosen.mask_path,
                "lesion_id": chosen.lesion_id,
                "cluster_id": chosen.cluster_id,
                "true_label": chosen.true_label,
                "true_label_idx": chosen.true_label_idx,
                "true_is_referral": chosen.true_is_referral,
                "metadata": {
                    "age_approx": chosen.age_approx,
                    "sex": chosen.sex,
                    "anatom_site_general": chosen.anatom_site_general,
                },
                "expected_prediction": {
                    "pred_label": chosen.pred_label,
                    "pred_label_idx": chosen.pred_label_idx,
                    "pred_prob": round(chosen.pred_prob, 6),
                    "top3": top3,
                    "calibrated_probs": calibrated_probs,
                    "s_refer": round(chosen.s_refer, 6),
                    "refer_recommended": chosen.refer_recommended,
                },
            }
        )

    return selected_entries


def _assert_clean_text(text: str, field_name: str) -> None:
    if not text.strip():
        raise ValueError(f"Field {field_name!r} must be a non-empty string.")
    for token in _FORBIDDEN_DASH_TOKENS:
        if token in text:
            raise ValueError(f"Forbidden dash token {token!r} found in {field_name!r}: {text!r}")


def _assert_safe_relative_path(path_text: str, field_name: str) -> None:
    if not path_text.strip():
        raise ValueError(f"Empty path in {field_name!r}.")
    if "\\" in path_text or ":" in path_text:
        raise ValueError(f"Path in {field_name!r} must be POSIX project-relative: {path_text!r}")
    p = Path(path_text)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"Unsafe or absolute path in {field_name!r}: {path_text!r}")


def validate_sample_cases_payload(payload: Mapping[str, Any]) -> None:
    """Validate structure, clinical contract, relative paths, and probability invariants."""
    required_top = {
        "schema_version",
        "split",
        "seed",
        "model_id",
        "temperature",
        "tau_star",
        "min_sensitivity_target",
        "class_names",
        "referral_classes",
        "n_cases",
        "notes_vi",
        "source_files",
        "cases",
    }
    missing_top = sorted(required_top - set(payload.keys()))
    if missing_top:
        raise ValueError(f"sample_cases.json missing top-level keys: {missing_top}")
    if payload["split"] != "test":
        raise ValueError(f"Expected split == 'test', got {payload['split']!r}.")
    if list(payload["class_names"]) != list(CLASS_NAMES):
        raise ValueError("class_names does not match canonical CLASS_NAMES.")
    if list(payload["referral_classes"]) != list(REFERRAL_CLASSES):
        raise ValueError("referral_classes does not match canonical REFERRAL_CLASSES.")
    _assert_clean_text(str(payload["notes_vi"]), "notes_vi")

    tau_star = float(payload["tau_star"])
    if not math.isfinite(tau_star) or tau_star <= 0.0 or tau_star >= 1.0:
        raise ValueError(f"tau_star must lie strictly in (0, 1), got {tau_star}.")

    cases = payload["cases"]
    if not isinstance(cases, list) or len(cases) != EXPECTED_SAMPLE_CASE_COUNT:
        raise ValueError(f"Expected exactly {EXPECTED_SAMPLE_CASE_COUNT} sample cases.")
    if int(payload["n_cases"]) != len(cases):
        raise ValueError("n_cases does not match len(cases).")

    seen_case_ids: set[str] = set()
    seen_images: set[str] = set()
    seen_clusters: set[str] = set()
    seen_labels: set[str] = set()

    for idx, case in enumerate(cases):
        if not isinstance(case, Mapping):
            raise ValueError(f"Case at index {idx} must be a mapping.")
        missing_case = sorted(_REQUIRED_CASE_KEYS - set(case.keys()))
        if missing_case:
            raise ValueError(f"Case {idx} missing keys: {missing_case}")
        if case["split"] != "test":
            raise ValueError(f"Case {case['case_id']} has non-test split {case['split']!r}.")

        for text_key in ("display_name", "title_vi", "clinical_note_vi"):
            _assert_clean_text(str(case[text_key]), f"{case['case_id']}.{text_key}")
        _assert_safe_relative_path(str(case["image_path"]), f"{case['case_id']}.image_path")
        _assert_safe_relative_path(str(case["mask_path"]), f"{case['case_id']}.mask_path")

        case_id = str(case["case_id"])
        image_id = str(case["image"])
        cluster_id = str(case["cluster_id"])
        true_label = str(case["true_label"])
        if case_id in seen_case_ids:
            raise ValueError(f"Duplicate case_id: {case_id}")
        if image_id in seen_images:
            raise ValueError(f"Duplicate image: {image_id}")
        if cluster_id in seen_clusters:
            raise ValueError(f"Duplicate cluster_id across sample cases: {cluster_id}")
        seen_case_ids.add(case_id)
        seen_images.add(image_id)
        seen_clusters.add(cluster_id)
        seen_labels.add(true_label)

        if CLASS_TO_IDX.get(true_label) != int(case["true_label_idx"]):
            raise ValueError(f"true_label_idx mismatch on {case_id}.")
        if bool(case["true_is_referral"]) != (true_label in REFERRAL_CLASSES):
            raise ValueError(f"true_is_referral mismatch on {case_id}.")

        pred = case["expected_prediction"]
        cal_probs = pred["calibrated_probs"]
        if not isinstance(cal_probs, Mapping) or set(cal_probs.keys()) != set(CLASS_NAMES):
            raise ValueError(f"calibrated_probs keys mismatch on {case_id}.")
        prob_sum = sum(float(cal_probs[c]) for c in CLASS_NAMES)
        if abs(prob_sum - 1.0) > 1e-4:
            raise ValueError(f"calibrated_probs do not sum to 1.0 on {case_id}: {prob_sum}")

        s_refer_expected = sum(float(cal_probs[c]) for c in REFERRAL_CLASSES)
        s_refer_val = float(pred["s_refer"])
        if abs(s_refer_val - s_refer_expected) > 1e-4:
            raise ValueError(f"s_refer mismatch on {case_id}: {s_refer_val} vs {s_refer_expected}")
        if bool(pred["refer_recommended"]) != (s_refer_val >= tau_star):
            raise ValueError(f"refer_recommended mismatch on {case_id} at tau*={tau_star}.")

        top3 = pred["top3"]
        if not isinstance(top3, list) or len(top3) != 3:
            raise ValueError(f"top3 must have length 3 on {case_id}.")
        expected_top3 = sorted(CLASS_NAMES, key=lambda c: (-float(cal_probs[c]), CLASS_TO_IDX[c]))[:3]
        if [item["label"] for item in top3] != expected_top3:
            raise ValueError(f"top3 ordering mismatch on {case_id}.")
        if pred["pred_label"] != expected_top3[0]:
            raise ValueError(f"pred_label does not match top3[0] on {case_id}.")
        if int(pred["pred_label_idx"]) != CLASS_TO_IDX[str(pred["pred_label"])]:
            raise ValueError(f"pred_label_idx mismatch on {case_id}.")
        if abs(float(pred["pred_prob"]) - float(top3[0]["prob"])) > 1e-6:
            raise ValueError(f"pred_prob does not match top3[0]['prob'] on {case_id}.")
        if [int(item["label_idx"]) for item in top3] != [CLASS_TO_IDX[str(item["label"])] for item in top3]:
            raise ValueError(f"top3 label_idx mismatch on {case_id}.")

    if seen_labels != set(CLASS_NAMES):
        raise ValueError(f"Sample cases do not cover all 8 classes: missing {sorted(set(CLASS_NAMES) - seen_labels)}")


def export_sample_cases(
    *,
    test_logits_path: Path = DEFAULT_TEST_LOGITS_PATH,
    calibration_temp_path: Path = DEFAULT_CALIBRATION_TEMP_PATH,
    referral_config_path: Path = DEFAULT_REFERRAL_CONFIG_PATH,
    labels_path: Path = LABELS_CSV_PATH,
    missing_audit_summary_path: Path | None = DEFAULT_MISSING_AUDIT_JSON_PATH,
    output_json_path: Path = DEFAULT_SAMPLE_CASES_JSON_PATH,
    expected_splits: Mapping[str, int] | None = EXPECTED_SPLIT_COUNTS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Curate, validate, and atomically write 10 locked test sample cases to JSON."""
    seed_everything(seed)

    referral_config = load_referral_config(referral_config_path)
    tau_star = float(referral_config["tau_star"])
    min_sensitivity = float(referral_config["min_sensitivity"])

    cal_temp = load_calibration_temp_json(calibration_temp_path)
    temperature = float(cal_temp["temperature"])
    if not np.isclose(temperature, float(referral_config["temperature"]), rtol=1e-4, atol=1e-5):
        raise ValueError(
            f"Temperature mismatch between {calibration_temp_path} ({temperature}) "
            f"and {referral_config_path} ({referral_config['temperature']})."
        )
    model_id = str(referral_config.get("model_id") or cal_temp.get("model_id") or "")

    labels_df = load_verified_labels(labels_path=labels_path, expected_splits=expected_splits)
    test_df = labels_df.loc[labels_df["split"] == "test"].reset_index(drop=True)
    if test_df.empty:
        raise ValueError(f"No rows with split == 'test' found in {labels_path}.")

    expected_test_ids = test_df["image"].astype(str).str.strip().to_numpy(dtype=str)
    expected_test_labels = test_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    test_npz = load_h4_logits_npz(
        test_logits_path,
        expected_image_ids=expected_test_ids,
        expected_labels=expected_test_labels,
    )
    if not np.isclose(float(test_npz["temperature"]), temperature, rtol=1e-4, atol=1e-5):
        raise ValueError(
            f"Temperature mismatch between {calibration_temp_path} ({temperature}) "
            f"and {test_logits_path} ({test_npz['temperature']})."
        )

    test_probs = apply_temperature_scaling(test_npz["logits"], temperature)
    excluded_ids = _load_suspected_duplicate_ids(missing_audit_summary_path)
    cases = select_curated_test_cases(
        test_df,
        test_probs,
        tau_star=tau_star,
        excluded_image_ids=excluded_ids,
    )

    payload: dict[str, Any] = {
        "schema_version": SAMPLE_CASES_SCHEMA_VERSION,
        "split": "test",
        "seed": int(seed),
        "model_id": model_id,
        "temperature": temperature,
        "tau_star": tau_star,
        "min_sensitivity_target": min_sensitivity,
        "class_names": list(CLASS_NAMES),
        "referral_classes": list(REFERRAL_CLASSES),
        "n_cases": len(cases),
        "notes_vi": (
            "10 ca mẫu độc lập theo mã tổn thương từ tập test, dự đoán tham chiếu bằng "
            "ensemble_4models_tta4x ở nhiệt độ T* và ngưỡng chuyển khám tau* đã khóa trên tập val."
        ),
        "source_files": {
            "test_logits": format_display_path(test_logits_path),
            "calibration_temp": format_display_path(calibration_temp_path),
            "referral_config": format_display_path(referral_config_path),
            "labels_csv": format_display_path(labels_path),
        },
        "cases": cases,
    }
    validate_sample_cases_payload(payload)
    save_json_atomically(payload, output_json_path)
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for deterministic sample case generation."""
    parser = argparse.ArgumentParser(description="Export 10 curated test sample cases to app/sample_cases.json.")
    parser.add_argument("--test-logits", type=Path, default=DEFAULT_TEST_LOGITS_PATH)
    parser.add_argument("--calibration-temp", type=Path, default=DEFAULT_CALIBRATION_TEMP_PATH)
    parser.add_argument("--referral-config", type=Path, default=DEFAULT_REFERRAL_CONFIG_PATH)
    parser.add_argument("--labels-csv", type=Path, default=LABELS_CSV_PATH)
    parser.add_argument("--missing-audit-summary", type=Path, default=DEFAULT_MISSING_AUDIT_JSON_PATH)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_SAMPLE_CASES_JSON_PATH)
    parser.add_argument("--allow-custom-splits", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for exporting and validating 10 locked test sample cases."""
    args = parse_args(argv)
    expected_splits = None if args.allow_custom_splits else EXPECTED_SPLIT_COUNTS
    payload = export_sample_cases(
        test_logits_path=args.test_logits,
        calibration_temp_path=args.calibration_temp,
        referral_config_path=args.referral_config,
        labels_path=args.labels_csv,
        missing_audit_summary_path=args.missing_audit_summary,
        output_json_path=args.output_json,
        expected_splits=expected_splits,
        seed=args.seed,
    )
    logger.info(
        "Exported %d curated test sample cases (%s | T*=%.6f | tau*=%.6f) -> %s",
        payload["n_cases"],
        payload["model_id"] or "model",
        payload["temperature"],
        payload["tau_star"],
        format_display_path(args.output_json),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

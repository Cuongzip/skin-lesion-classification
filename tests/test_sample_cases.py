"""Offline unit and artifact-contract tests for H5 sample_cases curation and JSON schema."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.config import APP_DIR, CLASS_NAMES, CLASS_TO_IDX, LABELS_COLUMNS, NUM_CLASSES
from src.evaluation.calibration import (
    apply_temperature_scaling,
    fit_temperature_scaling,
    save_calibration_temp_json,
    save_h4_logits_npz,
)
from src.evaluation.sample_cases import export_sample_cases, validate_sample_cases_payload
from src.evaluation.sample_cases import main as sample_cases_main
from src.evaluation.thresholding import save_referral_config, select_referral_threshold


def _logits_from_probs(probs: np.ndarray) -> np.ndarray:
    return np.log(np.clip(probs, 1e-7, 1.0)).astype(np.float32)


def _build_synthetic_sample_fixture(tmp_path: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for split_name, prefix in (("train", "TRN"), ("val", "VAL")):
        for idx, cls_name in enumerate(CLASS_NAMES):
            img_id = f"ISIC_{prefix}_{idx:04d}"
            rows.append(
                {
                    "image": img_id,
                    "label": cls_name,
                    "split": split_name,
                    "image_path": f"images/{split_name}/{cls_name}/{img_id}.jpg",
                    "mask_path": f"masks/{split_name}/{cls_name}/{img_id}.png",
                    "lesion_id": f"HAM_{prefix}_{idx:03d}",
                    "age_approx": 55.0,
                    "sex": "male",
                    "anatom_site_general": "anterior torso",
                }
            )

    # Craft 11 test rows spanning all 10 scenarios plus a suspected duplicate MEL candidate.
    test_specs: list[tuple[str, str, str | float, Any, Any, Any, dict[str, float]]] = [
        (
            "ISIC_TST_SUSPECT_MEL",
            "MEL",
            float("nan"),
            65.0,
            "male",
            "anterior torso",
            {
                "MEL": 0.99,
                "NV": 0.004,
                "BCC": 0.001,
                "AK": 0.001,
                "BKL": 0.001,
                "DF": 0.001,
                "VASC": 0.001,
                "SCC": 0.001,
            },
        ),
        (
            "ISIC_TST_0001",
            "MEL",
            "BCN_T01",
            55.0,
            "male",
            "upper extremity",
            {"MEL": 0.94, "NV": 0.02, "BCC": 0.01, "AK": 0.01, "BKL": 0.01, "DF": 0.004, "VASC": 0.003, "SCC": 0.003},
        ),
        (
            "ISIC_TST_0002",
            "MEL",
            "HAM_T02",
            45.0,
            "male",
            "posterior torso",
            {"MEL": 0.41, "NV": 0.46, "BCC": 0.01, "AK": 0.01, "BKL": 0.09, "DF": 0.005, "VASC": 0.005, "SCC": 0.01},
        ),
        (
            "ISIC_TST_0003",
            "MEL",
            float("nan"),
            60.0,
            "female",
            "anterior torso",
            {"MEL": 0.14, "NV": 0.80, "BCC": 0.01, "AK": 0.01, "BKL": 0.02, "DF": 0.005, "VASC": 0.005, "SCC": 0.01},
        ),
        (
            "ISIC_TST_0004",
            "BCC",
            "BCN_T04",
            75.0,
            "male",
            "anterior torso",
            {"MEL": 0.01, "NV": 0.01, "BCC": 0.94, "AK": 0.01, "BKL": 0.01, "DF": 0.005, "VASC": 0.005, "SCC": 0.01},
        ),
        (
            "ISIC_TST_0005",
            "SCC",
            "BCN_T05",
            65.0,
            "male",
            "upper extremity",
            {"MEL": 0.01, "NV": 0.01, "BCC": 0.02, "AK": 0.04, "BKL": 0.01, "DF": 0.005, "VASC": 0.005, "SCC": 0.90},
        ),
        (
            "ISIC_TST_0006",
            "AK",
            "BCN_T06",
            50.0,
            "male",
            "head/neck",
            {"MEL": 0.02, "NV": 0.01, "BCC": 0.02, "AK": 0.90, "BKL": 0.02, "DF": 0.005, "VASC": 0.005, "SCC": 0.02},
        ),
        (
            "ISIC_TST_0007",
            "NV",
            "HAM_T07",
            50.0,
            "female",
            "lower extremity",
            {
                "MEL": 0.01,
                "NV": 0.95,
                "BCC": 0.005,
                "AK": 0.005,
                "BKL": 0.015,
                "DF": 0.005,
                "VASC": 0.005,
                "SCC": 0.005,
            },
        ),
        (
            "ISIC_TST_0008",
            "BKL",
            "BCN_T08",
            70.0,
            "male",
            "anterior torso",
            {"MEL": 0.35, "NV": 0.14, "BCC": 0.01, "AK": 0.03, "BKL": 0.44, "DF": 0.01, "VASC": 0.01, "SCC": 0.01},
        ),
        (
            "ISIC_TST_0009",
            "DF",
            "BCN_T09",
            40.0,
            "female",
            "lower extremity",
            {"MEL": 0.01, "NV": 0.02, "BCC": 0.01, "AK": 0.005, "BKL": 0.01, "DF": 0.935, "VASC": 0.005, "SCC": 0.005},
        ),
        (
            "ISIC_TST_0010",
            "VASC",
            "HAM_T10",
            30.0,
            "male",
            "posterior torso",
            {"MEL": 0.01, "NV": 0.02, "BCC": 0.01, "AK": 0.005, "BKL": 0.01, "DF": 0.005, "VASC": 0.935, "SCC": 0.005},
        ),
    ]

    test_prob_rows: list[list[float]] = []
    for img_id, label, lesion_id, age, sex, site, prob_map in test_specs:
        rows.append(
            {
                "image": img_id,
                "label": label,
                "split": "test",
                "image_path": f"images/test/{label}/{img_id}.jpg",
                "mask_path": f"masks/test/{label}/{img_id}.png",
                "lesion_id": lesion_id,
                "age_approx": age,
                "sex": sex,
                "anatom_site_general": site,
            }
        )
        test_prob_rows.append([prob_map[c] for c in CLASS_NAMES])

    full_df = pd.DataFrame(rows, columns=list(LABELS_COLUMNS))
    labels_csv = tmp_path / "data" / "raw" / "labels.csv"
    labels_csv.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(labels_csv, index=False)

    val_df = full_df.loc[full_df["split"] == "val"].reset_index(drop=True)
    test_df = full_df.loc[full_df["split"] == "test"].reset_index(drop=True)
    y_val = val_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_test = test_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)

    rng = np.random.default_rng(42)
    val_logits = rng.normal(0.0, 0.4, size=(len(val_df), NUM_CLASSES)).astype(np.float32)
    val_logits[np.arange(len(val_df)), y_val] += 1.5

    # Fit T* and force temperature=1.0 in saved test logits so crafted probabilities remain exact.
    cal_res = fit_temperature_scaling(val_logits, y_val, split="val")
    fixed_temp = 1.0
    cal_probs_val = apply_temperature_scaling(val_logits, fixed_temp)
    sel_val = select_referral_threshold(y_val, cal_probs_val, min_sensitivity=0.75, split="val")
    # Pin tau_star at 0.32 by constructing two synthetic validation scores around 0.32.
    val_probs_pin = np.zeros((4, NUM_CLASSES), dtype=np.float64)
    val_probs_pin[0, CLASS_TO_IDX["MEL"]] = 0.32
    val_probs_pin[0, CLASS_TO_IDX["NV"]] = 0.68
    val_probs_pin[1, CLASS_TO_IDX["MEL"]] = 0.85
    val_probs_pin[1, CLASS_TO_IDX["NV"]] = 0.15
    val_probs_pin[2:, CLASS_TO_IDX["NV"]] = 0.95
    val_probs_pin[2:, CLASS_TO_IDX["MEL"]] = 0.05
    y_pin = np.array([CLASS_TO_IDX["MEL"], CLASS_TO_IDX["MEL"], CLASS_TO_IDX["NV"], CLASS_TO_IDX["NV"]], dtype=np.int64)
    sel_pin = select_referral_threshold(y_pin, val_probs_pin, min_sensitivity=0.90, split="val")
    assert sel_pin.tau_star == pytest.approx(0.32)
    _ = sel_val

    models_dir = tmp_path / "models"
    val_npz = save_h4_logits_npz(
        models_dir / "val_logits.npz",
        logits=val_logits,
        image_ids=val_df["image"].to_numpy(dtype=str),
        labels=y_val,
        temperature=fixed_temp,
    )
    test_logits = _logits_from_probs(np.asarray(test_prob_rows, dtype=np.float64))
    test_npz = save_h4_logits_npz(
        models_dir / "test_logits.npz",
        logits=test_logits,
        image_ids=test_df["image"].to_numpy(dtype=str),
        labels=y_test,
        temperature=fixed_temp,
    )

    from dataclasses import replace

    cal_res_unit = replace(cal_res, temperature=fixed_temp)
    cal_json = save_calibration_temp_json(
        cal_res_unit,
        models_dir / "calibration_temp.json",
        model_id="synthetic_ensemble",
        checkpoints=[models_dir / "ckpt.pt"],
        weights=[1.0],
        use_tta=True,
    )
    ref_cfg = save_referral_config(
        sel_pin,
        models_dir / "referral_config.json",
        temperature=fixed_temp,
        model_id="synthetic_ensemble",
        calibration_temp_path=cal_json,
        val_logits_path=val_npz,
    )

    audit_summary = tmp_path / "missing_lesion_audit_summary.json"
    audit_summary.write_text(
        json.dumps({"suspected_test_images": ["ISIC_TST_SUSPECT_MEL"]}),
        encoding="utf-8",
    )
    return {
        "labels_csv": labels_csv,
        "test_logits": test_npz,
        "calibration_temp": cal_json,
        "referral_config": ref_cfg,
        "audit_summary": audit_summary,
        "split_counts": {"train": len(CLASS_NAMES), "val": len(CLASS_NAMES), "test": len(test_df)},
    }


def test_export_sample_cases_e2e_excludes_suspected_and_is_deterministic(tmp_path: Path) -> None:
    fx = _build_synthetic_sample_fixture(tmp_path)
    out_a = tmp_path / "app" / "sample_cases_a.json"
    out_b = tmp_path / "app" / "sample_cases_b.json"

    rc = sample_cases_main(
        [
            "--test-logits",
            str(fx["test_logits"]),
            "--calibration-temp",
            str(fx["calibration_temp"]),
            "--referral-config",
            str(fx["referral_config"]),
            "--labels-csv",
            str(fx["labels_csv"]),
            "--missing-audit-summary",
            str(fx["audit_summary"]),
            "--output-json",
            str(out_a),
            "--allow-custom-splits",
        ]
    )
    assert rc == 0
    assert out_a.is_file()

    export_sample_cases(
        test_logits_path=fx["test_logits"],
        calibration_temp_path=fx["calibration_temp"],
        referral_config_path=fx["referral_config"],
        labels_path=fx["labels_csv"],
        missing_audit_summary_path=fx["audit_summary"],
        output_json_path=out_b,
        expected_splits=fx["split_counts"],
    )
    assert out_a.read_text(encoding="utf-8") == out_b.read_text(encoding="utf-8")

    payload = json.loads(out_a.read_text(encoding="utf-8"))
    validate_sample_cases_payload(payload)

    selected_images = [c["image"] for c in payload["cases"]]
    assert "ISIC_TST_SUSPECT_MEL" not in selected_images
    assert selected_images[0] == "ISIC_TST_0001"
    assert selected_images[1] == "ISIC_TST_0002"
    assert payload["cases"][1]["expected_prediction"]["pred_label"] == "NV"
    assert payload["cases"][1]["expected_prediction"]["refer_recommended"] is True
    assert payload["cases"][2]["true_label"] == "MEL"
    assert payload["cases"][2]["expected_prediction"]["refer_recommended"] is False


def test_validate_sample_cases_payload_rejects_bad_paths_and_em_dash(tmp_path: Path) -> None:
    fx = _build_synthetic_sample_fixture(tmp_path)
    out_json = tmp_path / "sample_cases.json"
    payload = export_sample_cases(
        test_logits_path=fx["test_logits"],
        calibration_temp_path=fx["calibration_temp"],
        referral_config_path=fx["referral_config"],
        labels_path=fx["labels_csv"],
        missing_audit_summary_path=fx["audit_summary"],
        output_json_path=out_json,
        expected_splits=fx["split_counts"],
    )

    bad_dash = json.loads(json.dumps(payload))
    bad_dash["cases"][0]["clinical_note_vi"] = "Ca MEL \u2014 loi"
    with pytest.raises(ValueError, match="Forbidden dash"):
        validate_sample_cases_payload(bad_dash)

    bad_path = json.loads(json.dumps(payload))
    bad_path["cases"][0]["image_path"] = "C:/abs/path/img.jpg"
    with pytest.raises(ValueError, match="POSIX project-relative"):
        validate_sample_cases_payload(bad_path)

    bad_dup_cluster = json.loads(json.dumps(payload))
    bad_dup_cluster["cases"][1]["cluster_id"] = bad_dup_cluster["cases"][0]["cluster_id"]
    with pytest.raises(ValueError, match="Duplicate cluster_id"):
        validate_sample_cases_payload(bad_dup_cluster)


def test_committed_sample_cases_artifact_contract() -> None:
    artifact_path = APP_DIR / "sample_cases.json"
    assert artifact_path.is_file(), "Expected committed app/sample_cases.json artifact."
    raw_text = artifact_path.read_text(encoding="utf-8")

    for forbidden_host in ("C:/", "C:\\", "D:/", "D:\\", "Users/", "Users\\"):
        assert forbidden_host not in raw_text, f"Found host path token {forbidden_host!r} in app/sample_cases.json"
    for forbidden_dash in ("\u2014", "\u2013", "--"):
        assert forbidden_dash not in raw_text, f"Found forbidden dash {forbidden_dash!r} in app/sample_cases.json"

    payload = json.loads(raw_text)
    validate_sample_cases_payload(payload)
    assert payload["model_id"] == "ensemble_4models_tta4x"
    assert payload["temperature"] == pytest.approx(0.974349)
    assert payload["tau_star"] == pytest.approx(0.32323393031987346)

    cases_by_key = {case["scenario_key"]: case for case in payload["cases"]}
    rescued = cases_by_key["mel_borderline_rescued"]
    assert rescued["true_label"] == "MEL"
    assert rescued["expected_prediction"]["pred_label"] != "MEL"
    assert rescued["expected_prediction"]["refer_recommended"] is True

    missed = cases_by_key["mel_early_missed_fn"]
    assert missed["true_label"] == "MEL"
    assert missed["expected_prediction"]["refer_recommended"] is False

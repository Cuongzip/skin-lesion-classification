"""Offline unit and integration tests for W4.2 stratified test-set slice auditing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import src.evaluation as evaluation_pkg
from src.config import CLASS_NAMES, CLASS_TO_IDX, LABELS_COLUMNS, NUM_CLASSES
from src.data.leakage_check import LeakageAuditError
from src.evaluation.calibration import apply_temperature_scaling, save_calibration_temp_json, save_h4_logits_npz
from src.evaluation.slice_audit import (
    AGE_GROUP_ORDER,
    ANATOMICAL_SITE_ORDER,
    SEX_GROUP_ORDER,
    SLICE_METRICS_COLUMNS,
    compute_palms_soles_nv_audit,
    evaluate_locked_test_slices,
    map_age_group,
    map_anatomical_site_group,
    map_sex_group,
    run_slice_audit,
)
from src.evaluation.slice_audit import main as slice_audit_main
from src.evaluation.thresholding import save_referral_config, select_referral_threshold


def _prob_row(pred_cls: str, *, mel_p: float = 0.02, bcc_p: float = 0.02) -> np.ndarray:
    row = np.full(NUM_CLASSES, 0.01, dtype=np.float64)
    row[CLASS_TO_IDX["MEL"]] = mel_p
    row[CLASS_TO_IDX["BCC"]] = bcc_p
    pred_idx = CLASS_TO_IDX[pred_cls]
    remainder = 1.0 - float(row.sum() - row[pred_idx])
    row[pred_idx] = remainder
    return row


def _make_full_slice_labels_df() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    # Keep train and val simple and strictly lesion-disjoint from test.
    for split_name, prefix, offset in (("train", "TRN", 0), ("val", "VAL", 100)):
        for idx, cls_name in enumerate(CLASS_NAMES):
            img_id = f"ISIC_{prefix}_{offset + idx:04d}"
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

    test_specs: list[tuple[str, str, Any, Any, Any]] = [
        ("MEL", "BCN_T01", 70.0, "male", "palms/soles"),
        ("NV", "BCN_T02", 25.0, "female", "palms/soles"),
        ("NV", "BCN_T02", 25.0, "female", "palms/soles"),
        ("SCC", "BCN_T03", 80.0, "male", "head/neck"),
        ("NV", "HAM_T04", 35.0, "female", "palms/soles"),
        ("BKL", "HAM_T05", 50.0, "male", "posterior torso"),
        ("BCC", "HAM_T06", 65.0, "female", "lower extremity"),
        ("MEL", "MSK_T07", 40.0, "male", "upper extremity"),
        ("NV", "MSK_T08", np.nan, np.nan, "oral/genital"),
        ("NV", np.nan, 60.0, "female", "lateral torso"),
        ("MEL", np.nan, np.nan, "", np.nan),
        ("DF", "BCN_T09", 45.0, "male", "anterior torso"),
    ]
    for idx, (label, lesion_id, age, sex, site) in enumerate(test_specs):
        img_id = f"ISIC_TST_{idx:04d}"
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
    return pd.DataFrame(rows, columns=list(LABELS_COLUMNS))


def test_slice_mapping_helpers_cover_all_isic_categories_and_missing() -> None:
    sites = pd.Series(
        [
            "palms/soles",
            "anterior torso",
            "posterior torso",
            "lateral torso",
            "head/neck",
            "lower extremity",
            "upper extremity",
            "oral/genital",
            None,
            np.nan,
            "",
            "unknown",
        ]
    )
    assert list(map_anatomical_site_group(sites)) == [
        "palms/soles",
        "torso",
        "torso",
        "torso",
        "head/neck",
        "extremities",
        "extremities",
        "other_or_unknown",
        "other_or_unknown",
        "other_or_unknown",
        "other_or_unknown",
        "other_or_unknown",
    ]

    ages = pd.Series([0.0, 35.0, "39.9", 40.0, 50.0, 65.0, 65.1, 85.0, -5.0, True, None, np.nan, "", "bad"])
    assert list(map_age_group(ages)) == [
        "< 40",
        "< 40",
        "< 40",
        "40-65",
        "40-65",
        "40-65",
        "> 65",
        "> 65",
        "unknown",
        "unknown",
        "unknown",
        "unknown",
        "unknown",
        "unknown",
    ]

    sexes = pd.Series(["male", "MALE ", "female", "Female", None, np.nan, "", "other"])
    assert list(map_sex_group(sexes)) == [
        "male",
        "male",
        "female",
        "female",
        "unknown",
        "unknown",
        "unknown",
        "unknown",
    ]


def test_run_slice_audit_covers_four_dimensions_and_preserves_test_totals() -> None:
    full_df = _make_full_slice_labels_df()
    test_df = full_df.loc[full_df["split"] == "test"].reset_index(drop=True)
    y_test = test_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)

    rng = np.random.default_rng(42)
    logits = rng.normal(0.0, 0.8, size=(len(test_df), NUM_CLASSES))
    logits[np.arange(len(test_df)), y_test] += 1.4
    probs = apply_temperature_scaling(logits, 1.0)

    slice_df, palms_nv_df = run_slice_audit(test_df, y_test, probs, tau_star=0.35)
    assert tuple(slice_df.columns) == SLICE_METRICS_COLUMNS

    expected_dims = {
        "overall": ("all_test",),
        "hospital_source": ("HAM", "BCN", "MSK", "Unknown_Source"),
        "anatomical_site": ANATOMICAL_SITE_ORDER,
        "age_group": AGE_GROUP_ORDER,
        "sex": SEX_GROUP_ORDER,
        "palms_soles_nv_by_source": ("ALL", "HAM", "BCN", "MSK", "Unknown_Source"),
    }
    for dim_name, expected_levels in expected_dims.items():
        sub = slice_df.loc[slice_df["slice_dimension"] == dim_name]
        assert tuple(sub["slice_value"].tolist()) == expected_levels
        if dim_name != "palms_soles_nv_by_source":
            assert int(sub["n_images"].sum()) == len(test_df)

    assert len(palms_nv_df) == 5
    overall_row = slice_df.loc[slice_df["slice_dimension"] == "overall"].iloc[0]
    assert int(overall_row["n_images"]) == 12
    # Two BCN_T02 images share one lesion_id, while the two missing lesion_ids remain singletons.
    assert int(overall_row["n_lesions"]) == 11


def test_palms_soles_nv_audit_by_hospital_source_exact_metrics() -> None:
    test_df = pd.DataFrame(
        {
            "image": [f"ISIC_{i:04d}" for i in range(8)],
            "label": ["NV", "NV", "NV", "NV", "NV", "NV", "MEL", "NV"],
            "lesion_id": ["BCN_01", "BCN_02", "BCN_03", "BCN_04", "HAM_01", "HAM_02", "BCN_05", "BCN_06"],
            "age_approx": [50.0] * 8,
            "sex": ["female"] * 8,
            "anatom_site_general": ["palms/soles"] * 7 + ["anterior torso"],
        }
    )
    y_test = test_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)

    # Set tau_star = 0.40:
    # BCN palms/soles NV (4):
    #   0 -> predicted MEL (mel_p=0.70, p_refer>=0.40) -> multiclass MEL FP + referral FP
    #   1 -> predicted BCC (bcc_p=0.65, p_refer>=0.40) -> multiclass malignant FP + referral FP
    #   2 -> predicted NV  (mel_p=0.35, bcc_p=0.10 -> p_refer=0.47 >= 0.40) -> multiclass benign, referral FP
    #   3 -> predicted NV  (p_refer=0.06 < 0.40) -> multiclass benign, referral TN
    # HAM palms/soles NV (2):
    #   4, 5 -> predicted NV (p_refer=0.06 < 0.40) -> both TN
    probs = np.vstack(
        [
            _prob_row("MEL", mel_p=0.70, bcc_p=0.02),
            _prob_row("BCC", mel_p=0.02, bcc_p=0.65),
            _prob_row("NV", mel_p=0.35, bcc_p=0.10),
            _prob_row("NV", mel_p=0.02, bcc_p=0.02),
            _prob_row("NV", mel_p=0.02, bcc_p=0.02),
            _prob_row("NV", mel_p=0.02, bcc_p=0.02),
            _prob_row("MEL", mel_p=0.80, bcc_p=0.05),
            _prob_row("MEL", mel_p=0.80, bcc_p=0.05),
        ]
    )

    audit_df = compute_palms_soles_nv_audit(test_df, y_test, probs, tau_star=0.40)
    by_src = audit_df.set_index("slice_value")

    assert int(by_src.loc["BCN", "n_images"]) == 4
    assert np.isclose(by_src.loc["BCN", "multiclass_nv_pred_mel_fpr"], 0.25)
    assert np.isclose(by_src.loc["BCN", "multiclass_nv_pred_malignant_fpr"], 0.50)
    assert np.isclose(by_src.loc["BCN", "multiclass_nv_specificity"], 0.50)
    assert np.isclose(by_src.loc["BCN", "referral_nv_fpr"], 0.75)
    assert np.isclose(by_src.loc["BCN", "referral_nv_specificity"], 0.25)

    assert int(by_src.loc["HAM", "n_images"]) == 2
    assert np.isclose(by_src.loc["HAM", "multiclass_nv_specificity"], 1.0)
    assert np.isclose(by_src.loc["HAM", "referral_nv_specificity"], 1.0)
    assert np.isclose(by_src.loc["HAM", "referral_nv_fpr"], 0.0)

    assert int(by_src.loc["ALL", "n_images"]) == 6
    assert np.isclose(by_src.loc["ALL", "multiclass_nv_specificity"], 4.0 / 6.0, atol=1e-5)
    assert np.isclose(by_src.loc["ALL", "referral_nv_specificity"], 3.0 / 6.0, atol=1e-5)
    assert int(by_src.loc["MSK", "n_images"]) == 0
    assert pd.isna(by_src.loc["MSK", "referral_nv_specificity"])
    assert int(by_src.loc["Unknown_Source", "n_images"]) == 0
    assert pd.isna(by_src.loc["Unknown_Source", "multiclass_nv_specificity"])


def test_missing_rare_classes_and_single_polarity_slices_return_nan_safely() -> None:
    # MSK has only benign NV (no malignant); Unknown_Source has only malignant MEL (no NV or benign).
    test_df = pd.DataFrame(
        {
            "image": ["ISIC_0", "ISIC_1", "ISIC_2", "ISIC_3"],
            "label": ["NV", "NV", "MEL", "MEL"],
            "lesion_id": ["MSK_1", "MSK_2", np.nan, np.nan],
            "age_approx": [45.0, 50.0, 70.0, 75.0],
            "sex": ["male", "female", "male", "female"],
            "anatom_site_general": ["anterior torso", "anterior torso", "head/neck", "head/neck"],
        }
    )
    y_test = test_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    probs = np.vstack(
        [
            _prob_row("NV"),
            _prob_row("MEL", mel_p=0.75),
            _prob_row("MEL", mel_p=0.80),
            _prob_row("NV"),
        ]
    )

    slice_df, _ = run_slice_audit(test_df, y_test, probs, tau_star=0.30)
    src_df = slice_df.loc[slice_df["slice_dimension"] == "hospital_source"].set_index("slice_value")

    assert int(src_df.loc["MSK", "n_present_classes"]) == 1
    assert pd.isna(src_df.loc["MSK", "malignant_sensitivity"])
    assert np.isclose(src_df.loc["MSK", "specificity"], 0.5)

    assert int(src_df.loc["Unknown_Source", "n_present_classes"]) == 1
    assert np.isclose(src_df.loc["Unknown_Source", "malignant_sensitivity"], 0.5)
    assert pd.isna(src_df.loc["Unknown_Source", "specificity"])
    assert pd.isna(src_df.loc["Unknown_Source", "multiclass_nv_specificity"])


def _build_h4_fixture(tmp_path: Path, full_df: pd.DataFrame) -> dict[str, Path]:
    labels_path = tmp_path / "labels.csv"
    full_df.to_csv(labels_path, index=False)

    val_df = full_df.loc[full_df["split"] == "val"].reset_index(drop=True)
    test_df = full_df.loc[full_df["split"] == "test"].reset_index(drop=True)
    y_val = val_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_test = test_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)

    rng = np.random.default_rng(42)
    val_logits = rng.normal(0.0, 0.8, size=(len(val_df), NUM_CLASSES)).astype(np.float32)
    val_logits[np.arange(len(val_df)), y_val] += 1.5
    test_logits = rng.normal(0.0, 0.8, size=(len(test_df), NUM_CLASSES)).astype(np.float32)
    test_logits[np.arange(len(test_df)), y_test] += 1.5

    from src.evaluation.calibration import fit_temperature_scaling

    val_logits_path = tmp_path / "val_logits.npz"
    test_logits_path = tmp_path / "test_logits.npz"
    cal_temp_path = tmp_path / "calibration_temp.json"
    ref_cfg_path = tmp_path / "referral_config.json"

    cal_res = fit_temperature_scaling(val_logits, y_val, split="val")
    fitted_t = float(cal_res.temperature)
    val_probs = apply_temperature_scaling(val_logits, fitted_t)
    selection = select_referral_threshold(y_val, val_probs, min_sensitivity=0.75, split="val")

    save_h4_logits_npz(
        val_logits_path,
        logits=val_logits,
        image_ids=val_df["image"].to_numpy(dtype=str),
        labels=y_val,
        temperature=fitted_t,
    )
    save_h4_logits_npz(
        test_logits_path,
        logits=test_logits,
        image_ids=test_df["image"].to_numpy(dtype=str),
        labels=y_test,
        temperature=fitted_t,
    )
    save_calibration_temp_json(
        cal_res,
        cal_temp_path,
        model_id="stub_model",
        checkpoints=[tmp_path / "stub.pt"],
        weights=[1.0],
        use_tta=True,
    )
    save_referral_config(
        selection,
        ref_cfg_path,
        temperature=fitted_t,
        model_id="stub_model",
        calibration_temp_path=cal_temp_path,
        val_logits_path=val_logits_path,
    )
    return {
        "labels_csv": labels_path,
        "test_logits": test_logits_path,
        "calibration_temp": cal_temp_path,
        "referral_config": ref_cfg_path,
    }


def test_evaluate_locked_test_slices_enforces_h4_gates(tmp_path: Path) -> None:
    full_df = _make_full_slice_labels_df()
    paths = _build_h4_fixture(tmp_path, full_df)

    # Gate 1: Refuse execution when referral_config.json is missing.
    with pytest.raises(FileNotFoundError, match="referral_config.json"):
        evaluate_locked_test_slices(
            test_logits_path=paths["test_logits"],
            calibration_temp_path=paths["calibration_temp"],
            referral_config_path=tmp_path / "missing_referral_config.json",
            labels_path=paths["labels_csv"],
            output_csv_path=None,
            expected_splits=None,
        )

    # Gate 1b: Reject referral_config.json not locked on split == 'val'.
    ref_payload = json.loads(paths["referral_config"].read_text(encoding="utf-8"))
    bad_split_ref_path = tmp_path / "bad_split_ref.json"
    bad_split_payload = dict(ref_payload, split="test")
    bad_split_ref_path.write_text(json.dumps(bad_split_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="split == 'val'"):
        evaluate_locked_test_slices(
            test_logits_path=paths["test_logits"],
            calibration_temp_path=paths["calibration_temp"],
            referral_config_path=bad_split_ref_path,
            labels_path=paths["labels_csv"],
            output_csv_path=None,
            expected_splits=None,
        )

    # Gate 2: Reject temperature mismatch between calibration_temp.json and referral_config.json.
    bad_ref_path = tmp_path / "bad_ref.json"
    bad_temp_payload = dict(ref_payload, temperature=9.99)
    bad_ref_path.write_text(json.dumps(bad_temp_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Temperature mismatch"):
        evaluate_locked_test_slices(
            test_logits_path=paths["test_logits"],
            calibration_temp_path=paths["calibration_temp"],
            referral_config_path=bad_ref_path,
            labels_path=paths["labels_csv"],
            output_csv_path=None,
            expected_splits=None,
        )

    # Gate 3: Reject cross-split lesion_id leakage in labels.csv.
    leaky_df = full_df.copy()
    test_mask = leaky_df["split"] == "test"
    leaky_df.loc[test_mask.idxmax(), "lesion_id"] = leaky_df.loc[0, "lesion_id"]
    leaky_labels_path = tmp_path / "leaky_labels.csv"
    leaky_df.to_csv(leaky_labels_path, index=False)
    with pytest.raises(LeakageAuditError, match="leakage"):
        evaluate_locked_test_slices(
            test_logits_path=paths["test_logits"],
            calibration_temp_path=paths["calibration_temp"],
            referral_config_path=paths["referral_config"],
            labels_path=leaky_labels_path,
            output_csv_path=None,
            expected_splits=None,
        )

    # Gate 4: Reject mismatched image_ids order in test_logits.npz.
    with np.load(paths["test_logits"], allow_pickle=False) as archive:
        reversed_ids = archive["image_ids"][::-1]
        save_h4_logits_npz(
            tmp_path / "reordered_test_logits.npz",
            logits=archive["logits"],
            image_ids=reversed_ids,
            labels=archive["labels"],
            temperature=float(archive["temperature"][0]),
        )
    with pytest.raises(ValueError, match="image_ids"):
        evaluate_locked_test_slices(
            test_logits_path=tmp_path / "reordered_test_logits.npz",
            calibration_temp_path=paths["calibration_temp"],
            referral_config_path=paths["referral_config"],
            labels_path=paths["labels_csv"],
            output_csv_path=None,
            expected_splits=None,
        )


def test_slice_audit_cli_end_to_end_writes_csv(tmp_path: Path) -> None:
    full_df = _make_full_slice_labels_df()
    paths = _build_h4_fixture(tmp_path, full_df)
    out_csv = tmp_path / "reports" / "tables" / "slice_metrics.csv"

    rc = slice_audit_main(
        [
            "--test-logits",
            str(paths["test_logits"]),
            "--calibration-temp",
            str(paths["calibration_temp"]),
            "--referral-config",
            str(paths["referral_config"]),
            "--labels-csv",
            str(paths["labels_csv"]),
            "--output-csv",
            str(out_csv),
            "--allow-custom-splits",
        ]
    )
    assert rc == 0
    assert out_csv.is_file()

    result_df = pd.read_csv(out_csv)
    assert tuple(result_df.columns) == SLICE_METRICS_COLUMNS
    assert set(result_df["slice_dimension"].unique()) == {
        "overall",
        "hospital_source",
        "anatomical_site",
        "age_group",
        "sex",
        "palms_soles_nv_by_source",
    }


def test_evaluation_package_reexports_w42_symbols() -> None:
    expected_symbols = (
        "BootstrapCIResult",
        "TemperatureScalingResult",
        "TestEvaluationReport",
        "ThresholdSelectionResult",
        "SliceAuditReport",
        "run_slice_audit",
        "evaluate_locked_test_slices",
        "compute_palms_soles_nv_audit",
    )
    for sym in expected_symbols:
        assert hasattr(evaluation_pkg, sym)
        assert sym in evaluation_pkg.__all__

    isolated_symbols = (
        "LeakyControlResult",
        "LeakyEfficientNetConfig",
        "run_leaky_image_split_control",
    )
    for sym in isolated_symbols:
        assert not hasattr(evaluation_pkg, sym)
        assert sym not in evaluation_pkg.__all__

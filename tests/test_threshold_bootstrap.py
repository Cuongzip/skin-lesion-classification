"""Offline unit and integration tests for W4.1 metrics, thresholding, Cluster Bootstrap, and test evaluation."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score

import src.evaluation as evaluation_pkg
import src.evaluation.evaluate_test as evaluate_test_mod
from src.config import CLASS_NAMES, CLASS_TO_IDX, LABELS_COLUMNS, NUM_CLASSES, REFERRAL_CLASSES
from src.data.leakage_check import LeakageAuditError
from src.evaluation.bootstrap import build_cluster_ids_from_df, cluster_bootstrap_metrics
from src.evaluation.calibration import (
    apply_temperature_scaling,
    fit_temperature_scaling,
    save_calibration_temp_json,
    save_h4_logits_npz,
)
from src.evaluation.evaluate_test import (
    DEFAULT_TEST_SENSITIVITY_CSV_NAME,
    compute_duplicate_sensitivity_comparison,
    evaluate_locked_test,
)
from src.evaluation.evaluate_test import main as evaluate_test_main
from src.evaluation.metrics import (
    compute_confusion_matrices,
    compute_multiclass_summary,
    compute_per_class_metrics,
    compute_referral_metrics,
    compute_referral_probabilities,
    plot_confusion_matrices,
)
from src.evaluation.thresholding import (
    compute_referral_tradeoff_curve,
    evaluate_referral_policy,
    load_referral_config,
    plot_referral_tradeoff_curve,
    save_referral_config,
    select_referral_threshold,
)
from src.evaluation.thresholding import main as thresholding_main


def _make_synthetic_probs(
    n_samples: int,
    *,
    seed: int = 42,
    present_classes: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    classes = present_classes if present_classes is not None else list(range(NUM_CLASSES))
    y_true = rng.choice(classes, size=n_samples, replace=True).astype(np.int64)
    logits = rng.normal(0.0, 0.9, size=(n_samples, NUM_CLASSES)).astype(np.float64)
    logits[np.arange(n_samples), y_true] += 1.6
    probs = apply_temperature_scaling(logits, 1.0)
    return y_true, probs, logits


def _make_clustered_labels_df(
    split_counts: dict[str, int],
    *,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    global_idx = 0
    class_probs = [0.18, 0.44, 0.14, 0.05, 0.11, 0.02, 0.02, 0.04]
    for split_name, count in split_counts.items():
        # Allocate cluster sizes first so all 8 classes appear without overwriting guaranteed classes.
        cluster_sizes: list[int] = []
        remaining = count
        c_idx = 0
        while remaining > 0:
            size = 1 if (c_idx % 4 == 0 or remaining == 1) else 2
            cluster_sizes.append(size)
            remaining -= size
            c_idx += 1

        if len(cluster_sizes) >= NUM_CLASSES:
            extra_cls = rng.choice(NUM_CLASSES, size=len(cluster_sizes) - NUM_CLASSES, p=class_probs)
            cluster_classes = np.concatenate([np.arange(NUM_CLASSES, dtype=np.int64), extra_cls])
            rng.shuffle(cluster_classes)
        else:
            cluster_classes = rng.integers(0, NUM_CLASSES, size=len(cluster_sizes), dtype=np.int64)

        for cid_num, (size, cls_idx) in enumerate(zip(cluster_sizes, cluster_classes, strict=True)):
            cls_name = CLASS_NAMES[int(cls_idx)]
            lesion: object = np.nan if size == 1 else f"LES_{split_name}_{cid_num:04d}"
            for _ in range(size):
                image_id = f"ISIC_{split_name}_{global_idx:05d}"
                rows.append(
                    {
                        "image": image_id,
                        "label": cls_name,
                        "split": split_name,
                        "image_path": f"images/{split_name}/{cls_name}/{image_id}.jpg",
                        "mask_path": f"masks/{split_name}/{cls_name}/{image_id}.png",
                        "lesion_id": lesion,
                        "age_approx": 60.0 if size > 1 else 55.0,
                        "sex": "female" if size > 1 else "male",
                        "anatom_site_general": "lower extremity" if size > 1 else "anterior torso",
                    }
                )
                global_idx += 1
    return pd.DataFrame(rows, columns=list(LABELS_COLUMNS))


def test_referral_probability_sum_and_h1_contract_guards() -> None:
    probs = np.array(
        [
            [0.30, 0.15, 0.20, 0.10, 0.05, 0.05, 0.05, 0.10],
            [0.05, 0.60, 0.05, 0.02, 0.20, 0.03, 0.03, 0.02],
        ],
        dtype=np.float64,
    )
    p_refer = compute_referral_probabilities(probs)
    expected = np.array([0.30 + 0.20 + 0.10 + 0.10, 0.05 + 0.05 + 0.02 + 0.02], dtype=np.float64)
    np.testing.assert_allclose(p_refer, expected, atol=1e-12)

    with pytest.raises(ValueError, match="canonical H1 order"):
        compute_referral_probabilities(probs, class_names=list(reversed(CLASS_NAMES)))

    with pytest.raises(ValueError, match="referral_classes"):
        compute_referral_probabilities(probs, referral_classes=("MEL", "BCC", "SCC"))

    bad_neg = probs.copy()
    bad_neg[0, 0] = -0.1
    bad_neg[0, 1] = 0.55
    with pytest.raises(ValueError, match="negative"):
        compute_referral_probabilities(bad_neg)

    bad_sum = probs.copy()
    bad_sum[0, 0] += 0.2
    with pytest.raises(ValueError, match="sum to 1.0"):
        compute_referral_probabilities(bad_sum)

    bad_nan = probs.copy()
    bad_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        compute_referral_probabilities(bad_nan)


def test_select_referral_threshold_picks_exact_maximum_and_blocks_test_split() -> None:
    # Build 10 malignant samples (MEL) and 10 benign samples (NV) with known referral scores.
    mal_scores = np.array([0.05, 0.12, 0.28, 0.42, 0.42, 0.55, 0.68, 0.77, 0.85, 0.94], dtype=np.float64)
    ben_scores = np.array([0.03, 0.08, 0.15, 0.20, 0.30, 0.35, 0.40, 0.45, 0.60, 0.70], dtype=np.float64)
    y_val = np.array([CLASS_TO_IDX["MEL"]] * 10 + [CLASS_TO_IDX["NV"]] * 10, dtype=np.int64)
    all_scores = np.concatenate([mal_scores, ben_scores])

    probs = np.zeros((20, NUM_CLASSES), dtype=np.float64)
    probs[:, CLASS_TO_IDX["MEL"]] = all_scores
    probs[:, CLASS_TO_IDX["NV"]] = 1.0 - all_scores

    sel_90 = select_referral_threshold(y_val, probs, min_sensitivity=0.90, split="val")
    assert sel_90.tau_star == pytest.approx(0.12)
    assert sel_90.val_metrics.malignant_sensitivity == pytest.approx(0.90)
    # Any strictly larger threshold must fail to meet min_sensitivity = 0.90.
    dropped = compute_referral_metrics(y_val, probs, sel_90.tau_star + 1e-6)
    assert dropped.malignant_sensitivity < 0.90

    sel_70 = select_referral_threshold(y_val, probs, min_sensitivity=0.70, split="val")
    assert sel_70.tau_star == pytest.approx(0.42)
    assert sel_70.val_metrics.malignant_sensitivity >= 0.70

    # Saturated scores at 1.0 must remain strictly inside (0, 1).
    probs_sat = np.zeros((4, NUM_CLASSES), dtype=np.float64)
    probs_sat[:2, CLASS_TO_IDX["MEL"]] = 1.0
    probs_sat[2:, CLASS_TO_IDX["NV"]] = 1.0
    y_sat = np.array([CLASS_TO_IDX["MEL"], CLASS_TO_IDX["MEL"], CLASS_TO_IDX["NV"], CLASS_TO_IDX["NV"]])
    sel_sat = select_referral_threshold(y_sat, probs_sat, min_sensitivity=0.90, split="val")
    assert 0.0 < sel_sat.tau_star < 1.0
    assert sel_sat.val_metrics.malignant_sensitivity == 1.0

    with pytest.raises(ValueError, match="test split is locked"):
        select_referral_threshold(y_val, probs, min_sensitivity=0.90, split="test")

    # Zero-score malignant sample makes min_sensitivity = 0.95 unattainable in (0, 1).
    probs_zero = probs.copy()
    probs_zero[0, CLASS_TO_IDX["MEL"]] = 0.0
    probs_zero[0, CLASS_TO_IDX["NV"]] = 1.0
    with pytest.raises(ValueError, match="cannot be achieved"):
        select_referral_threshold(y_val, probs_zero, min_sensitivity=0.95, split="val")


def test_select_referral_threshold_monotonicity_across_085_090_095() -> None:
    y_val, probs, _ = _make_synthetic_probs(320, seed=7)
    res_85 = select_referral_threshold(y_val, probs, min_sensitivity=0.85, split="val")
    res_90 = select_referral_threshold(y_val, probs, min_sensitivity=0.90, split="val")
    res_95 = select_referral_threshold(y_val, probs, min_sensitivity=0.95, split="val")

    assert 0.0 < res_95.tau_star <= res_90.tau_star <= res_85.tau_star < 1.0
    assert res_85.val_metrics.referral_rate <= res_90.val_metrics.referral_rate <= res_95.val_metrics.referral_rate
    assert res_85.val_metrics.specificity >= res_90.val_metrics.specificity >= res_95.val_metrics.specificity
    assert res_85.val_metrics.malignant_sensitivity >= 0.85
    assert res_90.val_metrics.malignant_sensitivity >= 0.90
    assert res_95.val_metrics.malignant_sensitivity >= 0.95


def test_referral_config_json_roundtrip_and_validation(tmp_path: Path) -> None:
    y_val, probs, _ = _make_synthetic_probs(240, seed=11)
    sel = select_referral_threshold(y_val, probs, min_sensitivity=0.90, split="val")

    cfg_path = tmp_path / "models" / "referral_config.json"
    saved = save_referral_config(
        sel,
        cfg_path,
        temperature=1.23456,
        model_id="ensemble_test",
    )
    loaded = load_referral_config(saved)
    assert loaded["tau_star"] == pytest.approx(sel.tau_star, rel=0.0, abs=1e-12)
    assert loaded["split"] == "val"
    assert loaded["class_names"] == list(CLASS_NAMES)
    assert loaded["referral_classes"] == list(REFERRAL_CLASSES)
    assert loaded["temperature"] == pytest.approx(1.23456)
    assert loaded["val_stats"]["malignant_sensitivity"] >= 0.90

    # Reloaded tau_star must still satisfy min_sensitivity without precision-loss drift.
    reloaded_metrics = compute_referral_metrics(y_val, probs, float(loaded["tau_star"]))
    assert reloaded_metrics.malignant_sensitivity >= 0.90

    with pytest.raises(FileNotFoundError, match="H4 Step 1"):
        load_referral_config(tmp_path / "missing_referral_config.json")

    bad_split = tmp_path / "bad_split.json"
    bad_payload = dict(loaded)
    bad_payload["split"] = "test"
    bad_split.write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="split == 'val'"):
        load_referral_config(bad_split)

    bad_tau = tmp_path / "bad_tau.json"
    bad_tau_payload = dict(loaded)
    bad_tau_payload["tau_star"] = 1.0
    bad_tau.write_text(json.dumps(bad_tau_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="strictly in"):
        load_referral_config(bad_tau)


def test_multiclass_metrics_per_class_table_absent_classes_and_confusion_plot(tmp_path: Path) -> None:
    y_true, probs, _ = _make_synthetic_probs(200, seed=19)
    clusters = np.array([f"CL_{i // 2}" for i in range(len(y_true))], dtype=str)
    y_pred = probs.argmax(axis=1).astype(np.int64)

    summary = compute_multiclass_summary(y_true, probs, cluster_ids=clusters)
    assert summary.balanced_accuracy == pytest.approx(balanced_accuracy_score(y_true, y_pred), abs=1e-12)
    assert summary.macro_f1 == pytest.approx(
        f1_score(y_true, y_pred, labels=list(range(NUM_CLASSES)), average="macro", zero_division=0),
        abs=1e-12,
    )
    assert summary.n_images == 200
    assert summary.n_lesions == 100
    assert summary.n_present_classes == NUM_CLASSES

    per_class = compute_per_class_metrics(y_true, probs, cluster_ids=clusters)
    assert list(per_class.columns) == [
        "class_name",
        "support_images",
        "support_lesions",
        "recall",
        "precision",
        "f1",
        "specificity",
        "roc_auc",
        "pr_auc",
    ]
    assert int(per_class["support_images"].sum()) == 200
    assert (per_class["specificity"] >= 0.0).all() and (per_class["specificity"] <= 1.0).all()
    assert (per_class["roc_auc"] >= 0.0).all() and (per_class["pr_auc"] >= 0.0).all()

    # Absent rare classes (DF=5, VASC=6) must yield NaN safely without crashes.
    present_only = [0, 1, 2, 3, 4, 7]
    y_absent, probs_absent, _ = _make_synthetic_probs(90, seed=23, present_classes=present_only)
    per_absent = compute_per_class_metrics(y_absent, probs_absent)
    df_row = per_absent.loc[per_absent["class_name"] == "DF"].iloc[0]
    vasc_row = per_absent.loc[per_absent["class_name"] == "VASC"].iloc[0]
    assert int(df_row["support_images"]) == 0
    assert pd.isna(df_row["recall"]) and pd.isna(df_row["roc_auc"]) and pd.isna(df_row["pr_auc"])
    assert pd.isna(vasc_row["recall"]) and pd.isna(vasc_row["roc_auc"]) and pd.isna(vasc_row["pr_auc"])

    cm = compute_confusion_matrices(y_absent, probs_absent.argmax(axis=1))
    assert cm.counts.shape == (NUM_CLASSES, NUM_CLASSES)
    assert np.all(cm.row_normalized[[5, 6], :] == 0.0)
    row_sums = cm.row_normalized[[0, 1, 2, 3, 4, 7], :].sum(axis=1)
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-12)

    fig_path = plot_confusion_matrices(cm, tmp_path / "cm_test.png", dpi=300)
    assert fig_path.is_file() and fig_path.stat().st_size > 10_000
    with Image.open(fig_path) as img:
        dpi_x, dpi_y = img.info.get("dpi", (0.0, 0.0))
        assert round(dpi_x) >= 300 and round(dpi_y) >= 300

    # Verify referral K / N formatting with comma grouping for large cohorts.
    y_large, probs_large, _ = _make_synthetic_probs(2575, seed=31)
    ref_large = compute_referral_metrics(y_large, probs_large, threshold=0.35)
    assert ref_large.total_count == 2575
    assert ref_large.referral_fraction == f"{ref_large.referred_count:,} / 2,575"
    assert ref_large.referral_rate_pct == pytest.approx(ref_large.referral_rate * 100.0)


def _naive_cluster_bootstrap_reference(
    y_true: np.ndarray,
    probs: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    threshold: float,
    n_bootstrap: int,
    seed: int,
) -> dict[str, np.ndarray]:
    unique_clusters = np.unique(cluster_ids)
    members = [np.where(cluster_ids == cid)[0] for cid in unique_clusters]
    n_clusters = len(unique_clusters)
    rng = np.random.default_rng(seed)

    out_bal = np.empty(n_bootstrap, dtype=np.float64)
    out_f1 = np.empty(n_bootstrap, dtype=np.float64)
    out_mal = np.empty(n_bootstrap, dtype=np.float64)
    out_spec = np.empty(n_bootstrap, dtype=np.float64)
    out_ref = np.empty(n_bootstrap, dtype=np.float64)

    for b in range(n_bootstrap):
        drawn = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([members[c] for c in drawn])
        yb = y_true[idx]
        pb = probs[idx]
        pred_b = pb.argmax(axis=1)
        present = sorted(np.unique(yb).tolist())
        out_bal[b] = float(np.mean(recall_score(yb, pred_b, labels=present, average=None, zero_division=0)))
        out_f1[b] = float(np.mean(f1_score(yb, pred_b, labels=present, average=None, zero_division=0)))
        rm = compute_referral_metrics(yb, pb, threshold)
        out_mal[b] = rm.malignant_sensitivity
        out_spec[b] = rm.specificity
        out_ref[b] = rm.referral_rate

    return {
        "balanced_accuracy": out_bal,
        "macro_f1": out_f1,
        "malignant_sensitivity": out_mal,
        "specificity": out_spec,
        "referral_rate": out_ref,
    }


def test_cluster_bootstrap_reproducibility_exact_equivalence_and_cluster_guards() -> None:
    y_true, probs, _ = _make_synthetic_probs(120, seed=41)
    clusters = np.array([f"CL_{i // 3:02d}" for i in range(120)], dtype=str)
    tau = 0.40

    ref = _naive_cluster_bootstrap_reference(
        y_true,
        probs,
        clusters,
        threshold=tau,
        n_bootstrap=60,
        seed=42,
    )
    res_a = cluster_bootstrap_metrics(y_true, probs, clusters, threshold=tau, n_bootstrap=60, seed=42)
    res_b = cluster_bootstrap_metrics(y_true, probs, clusters, threshold=tau, n_bootstrap=60, seed=42)
    res_c = cluster_bootstrap_metrics(y_true, probs, clusters, threshold=tau, n_bootstrap=60, seed=99)

    assert res_a.n_clusters == 40
    for key, arr in ref.items():
        lo, hi = np.percentile(arr, [2.5, 97.5])
        assert res_a.metrics[key].ci_low == pytest.approx(float(lo), abs=1e-12)
        assert res_a.metrics[key].ci_high == pytest.approx(float(hi), abs=1e-12)
        assert res_a.metrics[key].ci_low == pytest.approx(res_b.metrics[key].ci_low, abs=1e-12)
    assert res_a.metrics["balanced_accuracy"].ci_width != pytest.approx(res_c.metrics["balanced_accuracy"].ci_width)

    # Verify singleton mapping and rejection of placeholder lesion_id values.
    df_meta = _make_clustered_labels_df({"train": 4, "val": 4, "test": 6}, seed=5)
    test_meta = df_meta.loc[df_meta["split"] == "test"].reset_index(drop=True)
    built_clusters = build_cluster_ids_from_df(test_meta)
    missing_mask = test_meta["lesion_id"].isna().to_numpy()
    assert missing_mask.any()
    for img_id, cid in zip(test_meta.loc[missing_mask, "image"], built_clusters[missing_mask], strict=True):
        assert cid == f"singleton_{img_id}"

    bad_df = test_meta.copy()
    bad_df.loc[0, "lesion_id"] = "unknown"
    with pytest.raises(LeakageAuditError, match="placeholder"):
        build_cluster_ids_from_df(bad_df)

    bad_clusters = clusters.astype(object)
    bad_clusters[0] = "unknown"
    with pytest.raises(ValueError, match="placeholder"):
        cluster_bootstrap_metrics(y_true, probs, bad_clusters, threshold=tau, n_bootstrap=20)

    # Correlated multi-image clusters must produce wider CIs than naive row-level bootstrap.
    n_corr_clusters = 80
    cluster_size = 10
    rng = np.random.default_rng(123)
    y_corr: list[int] = []
    probs_corr: list[np.ndarray] = []
    cid_corr: list[str] = []
    for c_idx in range(n_corr_clusters):
        is_mel = c_idx % 2 == 0
        true_cls = CLASS_TO_IDX["MEL"] if is_mel else CLASS_TO_IDX["NV"]
        # Entire lesion cluster succeeds or fails together, creating strong intra-cluster correlation.
        cluster_hit = bool(rng.random() < 0.75)
        p_vec = np.full(NUM_CLASSES, 0.01, dtype=np.float64)
        pred_cls = true_cls if cluster_hit else (CLASS_TO_IDX["NV"] if is_mel else CLASS_TO_IDX["MEL"])
        p_vec[pred_cls] = 0.93
        for _ in range(cluster_size):
            y_corr.append(true_cls)
            probs_corr.append(p_vec)
            cid_corr.append(f"CORR_{c_idx:03d}")

    y_corr_arr = np.asarray(y_corr, dtype=np.int64)
    probs_corr_arr = np.asarray(probs_corr, dtype=np.float64)
    cid_corr_arr = np.asarray(cid_corr, dtype=str)
    naive_row_ids = np.array([f"singleton_img_{i}" for i in range(len(y_corr_arr))], dtype=str)

    ci_clustered = cluster_bootstrap_metrics(
        y_corr_arr, probs_corr_arr, cid_corr_arr, threshold=0.5, n_bootstrap=400, seed=42
    )
    ci_rowwise = cluster_bootstrap_metrics(
        y_corr_arr, probs_corr_arr, naive_row_ids, threshold=0.5, n_bootstrap=400, seed=42
    )
    assert ci_clustered.metrics["malignant_sensitivity"].ci_width > 1.8 * (
        ci_rowwise.metrics["malignant_sensitivity"].ci_width
    )

    # Rare class DF/VASC disappearance in some bootstrap draws must produce wide finite CIs without crashing.
    y_sparse, probs_sparse, _ = _make_synthetic_probs(120, seed=55, present_classes=[0, 1, 2, 4])
    y_sparse[:2] = CLASS_TO_IDX["DF"]
    probs_sparse[0] = np.full(NUM_CLASSES, 0.02, dtype=np.float64)
    probs_sparse[0, CLASS_TO_IDX["DF"]] = 0.86
    probs_sparse[1] = np.full(NUM_CLASSES, 0.02, dtype=np.float64)
    probs_sparse[1, CLASS_TO_IDX["NV"]] = 0.86
    y_sparse[2:4] = CLASS_TO_IDX["VASC"]
    probs_sparse[2] = np.full(NUM_CLASSES, 0.02, dtype=np.float64)
    probs_sparse[2, CLASS_TO_IDX["VASC"]] = 0.86
    probs_sparse[3] = np.full(NUM_CLASSES, 0.02, dtype=np.float64)
    probs_sparse[3, CLASS_TO_IDX["NV"]] = 0.86
    sparse_clusters = np.array([f"SP_{i}" for i in range(120)], dtype=str)
    ci_sparse = cluster_bootstrap_metrics(
        y_sparse, probs_sparse, sparse_clusters, threshold=0.35, n_bootstrap=250, seed=42
    )
    assert 0 < ci_sparse.metrics["recall_DF"].n_valid_replicates < 250
    assert ci_sparse.metrics["recall_DF"].ci_width > ci_sparse.metrics["malignant_sensitivity"].ci_width


def test_cluster_bootstrap_performance_on_2575_samples() -> None:
    y_test, probs_test, _ = _make_synthetic_probs(2575, seed=77)
    # Emulate ISIC 2019 multi-image + singleton lesion cluster structure.
    clusters = np.array([f"CL_{i // 2}" if i % 5 != 0 else f"singleton_IMG_{i}" for i in range(2575)], dtype=str)

    t0 = time.perf_counter()
    res = cluster_bootstrap_metrics(y_test, probs_test, clusters, threshold=0.35, n_bootstrap=2000, seed=42)
    elapsed = time.perf_counter() - t0

    assert elapsed < 3.0
    assert res.n_images == 2575
    assert res.n_bootstrap == 2000
    assert len(res.metrics) == 2 + NUM_CLASSES + 6


def test_evaluate_test_requires_locked_config_and_runs_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    split_counts = {"train": 16, "val": 120, "test": 160}
    labels_df = _make_clustered_labels_df(split_counts, seed=88)
    labels_csv = tmp_path / "data" / "raw" / "labels.csv"
    labels_csv.parent.mkdir(parents=True, exist_ok=True)
    labels_df.to_csv(labels_csv, index=False)

    val_df = labels_df.loc[labels_df["split"] == "val"].reset_index(drop=True)
    test_df = labels_df.loc[labels_df["split"] == "test"].reset_index(drop=True)

    rng = np.random.default_rng(88)
    y_val = val_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    val_logits = rng.normal(0.0, 1.0, size=(len(val_df), NUM_CLASSES)).astype(np.float32)
    val_logits[np.arange(len(val_df)), y_val] += 1.8
    val_logits *= 2.5
    val_ids = val_df["image"].to_numpy(dtype=str)

    cal_res = fit_temperature_scaling(val_logits, y_val, split="val")
    models_dir = tmp_path / "models"
    val_npz_path = save_h4_logits_npz(
        models_dir / "val_logits.npz",
        logits=val_logits,
        image_ids=val_ids,
        labels=y_val,
        temperature=cal_res.temperature,
    )
    cal_json_path = save_calibration_temp_json(
        cal_res,
        models_dir / "calibration_temp.json",
        model_id="e2e_unit_model",
        checkpoints=[models_dir / "ckpt.pt"],
        weights=[1.0],
        use_tta=True,
    )

    y_test = test_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    test_logits = rng.normal(0.0, 1.0, size=(len(test_df), NUM_CLASSES)).astype(np.float32)
    test_logits[np.arange(len(test_df)), y_test] += 1.8
    test_logits *= 2.5
    test_ids = test_df["image"].to_numpy(dtype=str)
    test_npz_path = save_h4_logits_npz(
        models_dir / "test_logits.npz",
        logits=test_logits,
        image_ids=test_ids,
        labels=y_test,
        temperature=cal_res.temperature,
    )

    referral_cfg_path = models_dir / "referral_config.json"
    tables_dir = tmp_path / "reports" / "tables"
    figures_dir = tmp_path / "reports" / "figures"

    # H4 Step 2 must refuse to run before H4 Step 1 locks models/referral_config.json.
    with pytest.raises(FileNotFoundError, match="referral_config.json"):
        evaluate_locked_test(
            test_logits_path=test_npz_path,
            calibration_temp_path=cal_json_path,
            referral_config_path=referral_cfg_path,
            labels_path=labels_csv,
            output_tables_dir=tables_dir,
            output_figures_dir=figures_dir,
            expected_splits=split_counts,
            n_bootstrap=100,
        )

    # H4 Step 1 CLI locks tau* strictly on val.
    rc_step1 = thresholding_main(
        [
            "--val-logits",
            str(val_npz_path),
            "--calibration-temp",
            str(cal_json_path),
            "--min-sensitivity",
            "0.90",
            "--output-config",
            str(referral_cfg_path),
            "--output-figure",
            str(figures_dir / "referral_tradeoff_val.png"),
            "--output-curve-csv",
            str(tables_dir / "referral_tradeoff_val.csv"),
        ]
    )
    assert rc_step1 == 0
    assert referral_cfg_path.is_file()
    assert (figures_dir / "referral_tradeoff_val.png").is_file()
    assert (tables_dir / "referral_tradeoff_val.csv").is_file()

    locked_cfg = load_referral_config(referral_cfg_path)

    # H4 Step 2 CLI evaluates locked test split once with EXPECTED_SPLIT_COUNTS patched to fixture size.
    monkeypatch.setattr(evaluate_test_mod, "EXPECTED_SPLIT_COUNTS", split_counts)
    rc_step2 = evaluate_test_main(
        [
            "--test-logits",
            str(test_npz_path),
            "--calibration-temp",
            str(cal_json_path),
            "--referral-config",
            str(referral_cfg_path),
            "--labels-csv",
            str(labels_csv),
            "--output-tables-dir",
            str(tables_dir),
            "--output-figures-dir",
            str(figures_dir),
            "--n-bootstrap",
            "200",
        ]
    )
    assert rc_step2 == 0

    expected_artifacts = [
        tables_dir / "test_evaluation_summary.json",
        tables_dir / "test_per_class_metrics.csv",
        tables_dir / "test_bootstrap_ci.csv",
        tables_dir / "test_confusion_matrix_counts.csv",
        tables_dir / "test_confusion_matrix_normalized.csv",
        figures_dir / "test_confusion_matrix.png",
        figures_dir / "test_bootstrap_ci_forest.png",
    ]
    for artifact in expected_artifacts:
        assert artifact.is_file(), f"Missing artifact: {artifact}"

    summary_text = (tables_dir / "test_evaluation_summary.json").read_text(encoding="utf-8")
    assert str(tmp_path) not in summary_text
    summary_json = json.loads(summary_text)
    assert summary_json["split_evaluated"] == "test"
    assert summary_json["tau_star"] == pytest.approx(locked_cfg["tau_star"], abs=1e-12)
    assert summary_json["referral_metrics"]["total_count"] == split_counts["test"]

    for fig_name in ("referral_tradeoff_val.png", "test_confusion_matrix.png", "test_bootstrap_ci_forest.png"):
        with Image.open(figures_dir / fig_name) as img:
            dpi_x, dpi_y = img.info.get("dpi", (0.0, 0.0))
            assert round(dpi_x) >= 300 and round(dpi_y) >= 300

    # Tampered image_ids order must fail loudly.
    swapped_ids = test_ids.copy()
    swapped_ids[0], swapped_ids[1] = swapped_ids[1], swapped_ids[0]
    bad_ids_npz = save_h4_logits_npz(
        models_dir / "bad_ids_test_logits.npz",
        logits=test_logits,
        image_ids=swapped_ids,
        labels=y_test,
        temperature=cal_res.temperature,
    )
    with pytest.raises(ValueError, match="image_ids"):
        evaluate_locked_test(
            test_logits_path=bad_ids_npz,
            calibration_temp_path=cal_json_path,
            referral_config_path=referral_cfg_path,
            labels_path=labels_csv,
            output_tables_dir=tables_dir,
            output_figures_dir=figures_dir,
            expected_splits=split_counts,
            n_bootstrap=50,
        )

    # Temperature mismatch between calibration_temp.json and test_logits.npz must fail loudly.
    bad_temp_npz = save_h4_logits_npz(
        models_dir / "bad_temp_test_logits.npz",
        logits=test_logits,
        image_ids=test_ids,
        labels=y_test,
        temperature=cal_res.temperature + 0.5,
    )
    with pytest.raises(ValueError, match="Temperature mismatch"):
        evaluate_locked_test(
            test_logits_path=bad_temp_npz,
            calibration_temp_path=cal_json_path,
            referral_config_path=referral_cfg_path,
            labels_path=labels_csv,
            output_tables_dir=tables_dir,
            output_figures_dir=figures_dir,
            expected_splits=split_counts,
            n_bootstrap=50,
        )

    # Cross-split lesion_id leakage in labels.csv must abort evaluation.
    leaky_df = labels_df.copy()
    train_idx = leaky_df.index[leaky_df["split"] == "train"][0]
    test_idx = leaky_df.index[leaky_df["split"] == "test"][0]
    leaky_df.loc[train_idx, "lesion_id"] = "LEAK_LESION_001"
    leaky_df.loc[test_idx, "lesion_id"] = "LEAK_LESION_001"
    leaky_csv = tmp_path / "data" / "raw" / "leaky_labels.csv"
    leaky_df.to_csv(leaky_csv, index=False)
    with pytest.raises(LeakageAuditError, match="LEAK_LESION_001"):
        evaluate_locked_test(
            test_logits_path=test_npz_path,
            calibration_temp_path=cal_json_path,
            referral_config_path=referral_cfg_path,
            labels_path=leaky_csv,
            output_tables_dir=tables_dir,
            output_figures_dir=figures_dir,
            expected_splits=split_counts,
            n_bootstrap=50,
        )


def test_evaluate_referral_policy_fast_sensitivity_switch(tmp_path: Path) -> None:
    split_counts = {"train": 16, "val": 400, "test": 2575}
    labels_df = _make_clustered_labels_df(split_counts, seed=101)
    labels_csv = tmp_path / "labels.csv"
    labels_df.to_csv(labels_csv, index=False)

    val_df = labels_df.loc[labels_df["split"] == "val"].reset_index(drop=True)
    test_df = labels_df.loc[labels_df["split"] == "test"].reset_index(drop=True)
    y_val = val_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_test = test_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)

    rng = np.random.default_rng(101)
    val_logits = rng.normal(0.0, 1.0, size=(len(val_df), NUM_CLASSES)).astype(np.float32)
    val_logits[np.arange(len(val_df)), y_val] += 1.9
    test_logits = rng.normal(0.0, 1.0, size=(len(test_df), NUM_CLASSES)).astype(np.float32)
    test_logits[np.arange(len(test_df)), y_test] += 1.9

    cal_res = fit_temperature_scaling(val_logits, y_val, split="val")
    models_dir = tmp_path / "models"
    val_npz = save_h4_logits_npz(
        models_dir / "val_logits.npz",
        logits=val_logits,
        image_ids=val_df["image"].to_numpy(dtype=str),
        labels=y_val,
        temperature=cal_res.temperature,
    )
    test_npz = save_h4_logits_npz(
        models_dir / "test_logits.npz",
        logits=test_logits,
        image_ids=test_df["image"].to_numpy(dtype=str),
        labels=y_test,
        temperature=cal_res.temperature,
    )
    cal_json = save_calibration_temp_json(
        cal_res,
        models_dir / "calibration_temp.json",
        model_id="policy_switch_test",
        checkpoints=[models_dir / "ckpt.pt"],
        weights=[1.0],
        use_tta=True,
    )

    locked_cfg_path = models_dir / "referral_config.json"
    locked_cfg_path.write_text('{"sentinel": "untouched"}', encoding="utf-8")

    eval_90 = evaluate_referral_policy(
        0.90,
        val_logits_path=val_npz,
        calibration_temp_path=cal_json,
        test_logits_path=test_npz,
        labels_path=labels_csv,
        expected_splits=split_counts,
        run_bootstrap=True,
        n_bootstrap=2000,
    )
    eval_95 = evaluate_referral_policy(
        0.95,
        val_logits_path=val_npz,
        calibration_temp_path=cal_json,
        test_logits_path=test_npz,
        labels_path=labels_csv,
        expected_splits=split_counts,
        run_bootstrap=True,
        n_bootstrap=2000,
    )
    eval_85 = evaluate_referral_policy(
        0.85,
        val_logits_path=val_npz,
        calibration_temp_path=cal_json,
        test_logits_path=test_npz,
        labels_path=labels_csv,
        expected_splits=split_counts,
        run_bootstrap=True,
        n_bootstrap=2000,
    )

    assert eval_95.runtime_sec < 3.0
    assert eval_95.val_selection.tau_star <= eval_90.val_selection.tau_star <= eval_85.val_selection.tau_star
    assert eval_95.test_referral_metrics is not None and eval_95.test_bootstrap_ci is not None
    assert eval_90.test_referral_metrics is not None
    assert eval_95.test_referral_metrics.referral_rate >= eval_90.test_referral_metrics.referral_rate
    assert locked_cfg_path.read_text(encoding="utf-8") == '{"sentinel": "untouched"}'

    # Plot tradeoff curve with all three operating markers directly.
    curve = compute_referral_tradeoff_curve(y_val, apply_temperature_scaling(val_logits, cal_res.temperature))
    fig_path = plot_referral_tradeoff_curve(
        curve,
        eval_90.operating_points,
        tmp_path / "tradeoff.png",
        selected_min_sensitivity=0.90,
    )
    assert fig_path.is_file() and fig_path.stat().st_size > 10_000


def test_evaluation_package_exports_w32_and_w41() -> None:
    expected_symbols = (
        "fit_temperature_scaling",
        "load_h4_logits_npz",
        "load_calibration_temp_json",
        "compute_multiclass_summary",
        "compute_per_class_metrics",
        "compute_confusion_matrices",
        "compute_referral_probabilities",
        "compute_referral_metrics",
        "plot_confusion_matrices",
        "select_referral_threshold",
        "save_referral_config",
        "load_referral_config",
        "evaluate_referral_policy",
        "plot_referral_tradeoff_curve",
        "cluster_bootstrap_metrics",
        "build_cluster_ids_from_df",
        "evaluate_locked_test",
        "plot_bootstrap_ci_forest",
        "compute_duplicate_sensitivity_comparison",
        "DEFAULT_MISSING_AUDIT_SUMMARY_PATH",
        "DEFAULT_TEST_SENSITIVITY_CSV_NAME",
    )
    for symbol in expected_symbols:
        assert hasattr(evaluation_pkg, symbol), f"Missing package export: {symbol}"


def test_duplicate_sensitivity_comparison_and_locked_test_export(tmp_path: Path) -> None:
    split_counts = {"train": 40, "val": 32, "test": 36}
    df = _make_clustered_labels_df(split_counts, seed=101)
    labels_csv = tmp_path / "labels.csv"
    df.to_csv(labels_csv, index=False)

    val_df = df.loc[df["split"] == "val"].reset_index(drop=True)
    test_df = df.loc[df["split"] == "test"].reset_index(drop=True)
    y_val = val_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_test = test_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)

    rng = np.random.default_rng(101)
    val_logits = rng.normal(0.0, 0.7, size=(len(val_df), NUM_CLASSES)).astype(np.float32)
    val_logits[np.arange(len(val_df)), y_val] += 1.8
    test_logits = rng.normal(0.0, 0.7, size=(len(test_df), NUM_CLASSES)).astype(np.float32)
    test_logits[np.arange(len(test_df)), y_test] += 1.8

    cal_res = fit_temperature_scaling(val_logits, y_val, split="val")
    val_probs = apply_temperature_scaling(val_logits, cal_res.temperature)
    sel = select_referral_threshold(y_val, val_probs, min_sensitivity=0.90, split="val")

    models_dir = tmp_path / "models"
    cal_json = save_calibration_temp_json(
        cal_res,
        models_dir / "calibration_temp.json",
        model_id="dup_sens_test",
        checkpoints=[models_dir / "ckpt.pt"],
        weights=[1.0],
        use_tta=True,
    )
    ref_json = save_referral_config(
        sel,
        models_dir / "referral_config.json",
        temperature=cal_res.temperature,
        model_id="dup_sens_test",
    )
    test_npz = save_h4_logits_npz(
        models_dir / "test_logits.npz",
        logits=test_logits,
        image_ids=test_df["image"].to_numpy(dtype=str),
        labels=y_test,
        temperature=cal_res.temperature,
    )

    suspected = test_df["image"].astype(str).iloc[:3].tolist()
    audit_json = tmp_path / "missing_lesion_audit_summary.json"
    audit_json.write_text(json.dumps({"suspected_test_images": suspected}), encoding="utf-8")

    # Direct helper check.
    test_probs = apply_temperature_scaling(test_logits, cal_res.temperature)
    direct_df = compute_duplicate_sensitivity_comparison(
        y_test,
        test_probs,
        test_df["image"].to_numpy(dtype=str),
        build_cluster_ids_from_df(test_df),
        suspected,
        tau_star=sel.tau_star,
    )
    assert list(direct_df["subset"]) == ["all_test", "excluding_suspected_duplicates"]
    assert list(direct_df["n_images"]) == [len(test_df), len(test_df) - 3]
    assert list(direct_df["n_excluded"]) == [0, 3]
    assert float(direct_df.loc[0, "delta_vs_all_balanced_accuracy"]) == 0.0
    assert float(direct_df.loc[1, "delta_vs_all_balanced_accuracy"]) == pytest.approx(
        float(direct_df.loc[1, "balanced_accuracy"]) - float(direct_df.loc[0, "balanced_accuracy"]),
        abs=1e-6,
    )

    # End-to-end locked test evaluation exports CSV and JSON section.
    report = evaluate_locked_test(
        test_logits_path=test_npz,
        calibration_temp_path=cal_json,
        referral_config_path=ref_json,
        labels_path=labels_csv,
        missing_audit_summary_path=audit_json,
        output_tables_dir=tmp_path / "tables",
        output_figures_dir=tmp_path / "figures",
        expected_splits=split_counts,
        n_bootstrap=200,
    )
    assert report.duplicate_sensitivity is not None
    sens_csv = tmp_path / "tables" / DEFAULT_TEST_SENSITIVITY_CSV_NAME
    assert sens_csv.is_file()
    summary_payload = json.loads((tmp_path / "tables" / "test_evaluation_summary.json").read_text(encoding="utf-8"))
    assert summary_payload["duplicate_sensitivity"]["n_suspected_in_test"] == 3
    assert "duplicate_sensitivity_csv" in summary_payload["artifacts"]

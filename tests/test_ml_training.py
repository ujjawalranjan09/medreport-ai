"""Training-harness tests: split integrity, metric correctness, determinism.

These are the properties the plan's protocol depends on. A split that leaks
participants or a bootstrap CI computed per row would make every number in a model
card wrong without failing any other test, so they are checked directly here.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from app.ml.training import common as C

HAS_ANEMIA = os.path.exists(os.path.join(C.PROCESSED_DIR, "anemia.parquet"))
needs_anemia = pytest.mark.skipif(not HAS_ANEMIA, reason="run app.ml.data_pipeline.build_datasets first")


# ─── metrics, on hand-computed inputs ─────────────────────────────────────────

def test_brier_and_ece_on_a_tiny_known_case():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.6, 0.4, 0.1])
    assert C.brier_score(y, p) == pytest.approx(((0.1 ** 2 + 0.4 ** 2 + 0.4 ** 2 + 0.1 ** 2) / 4))
    # Two populated bins: [0.0,0.5) holds 0.4/0.1 (mean p 0.25, observed 0), [0.5,1.0]
    # holds 0.9/0.6 (mean p 0.75, observed 1). Each bin is half the mass, so
    # ECE = 0.5*0.25 + 0.5*0.25.
    assert C.expected_calibration_error(y, p, bins=2) == pytest.approx(0.25)


def test_operating_point_prefers_target_sensitivity_when_asked():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.6, 0.9])
    youden = C.operating_point(y, p)
    assert youden["method"] == "youden_j"
    assert youden["threshold"] == pytest.approx(0.6)  # J = 1.0 only at 0.5 < t <= 0.6
    sens90 = C.operating_point(y, p, target_sensitivity=0.90)
    assert sens90["method"] == "target_sensitivity_0.9"
    # Both positives must be flagged at the chosen threshold.
    assert int((p[y == 1] >= sens90["threshold"]).sum()) == 2


def test_predictive_values_rise_with_prevalence_and_match_bayes():
    rows = C.predictive_values(sens=0.9, spec=0.8)
    assert [r["prevalence"] for r in rows] == [0.01, 0.03, 0.05, 0.10, 0.20, 0.30, 0.50]
    assert [r["ppv"] for r in rows] == sorted(r["ppv"] for r in rows)
    # PPV at 10 % prevalence, worked out by hand: 0.9*0.1 / (0.9*0.1 + 0.2*0.9).
    assert rows[3]["ppv"] == pytest.approx(0.09 / (0.09 + 0.18), abs=1e-4)
    assert rows[3]["npv"] == pytest.approx(0.8 * 0.9 / (0.8 * 0.9 + 0.1 * 0.1), abs=1e-4)


def test_binary_metrics_reproduce_sklearn_and_report_the_threshold():
    from sklearn.metrics import confusion_matrix, roc_auc_score

    rng = np.random.default_rng(7)
    y = (rng.random(400) < 0.25).astype(int)
    p = np.clip(y * 0.35 + rng.random(400) * 0.5, 0, 1)
    got = C.binary_metrics(y, p, threshold=0.5)
    tn, fp, fn, tp = confusion_matrix(y, (p >= 0.5).astype(int), labels=[0, 1]).ravel()
    assert got["confusion"] == {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    assert got["roc_auc"] == pytest.approx(float(roc_auc_score(y, p)), abs=1e-4)
    assert got["sensitivity"] == pytest.approx(tp / (tp + fn), abs=1e-4)
    assert got["n"] == 400 and got["threshold"] == 0.5


def test_decision_curve_net_benefit_matches_the_definition():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    row = [r for r in C.decision_curve(y, p, thresholds=[0.5])][0]
    # tp=2, fp=1 at t=0.5, so NB = (2 - 1*(0.5/0.5)) / 10 = 0.1.
    assert row["net_benefit_model"] == pytest.approx(0.1)
    assert row["net_benefit_treat_none"] == 0.0
    assert row["flagged"] == 3


def test_bootstrap_ci_resamples_participants_not_rows():
    # Two participants with three rows each: a row-level resample could produce a
    # degenerate single-outcome sample, a participant-level one always keeps both.
    y = np.array([1, 1, 1, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
    groups = np.array([10, 10, 10, 20, 20, 20])
    ci = C.bootstrap_auc(y, p, groups, n_boot=25, seed=1)
    assert ci["roc_auc"] == 1.0 and ci["resample_unit"] == "participant"
    assert ci["ci_low"] == 1.0 and ci["ci_high"] == 1.0


def test_subgroup_metrics_flag_small_cells():
    frame = pd.DataFrame({
        "Age": [25, 30, 45, 70, 71, 72],
        "Sex": ["male", "female", "male", "female", "female", "female"],
        "Race Ethnicity": ["a", "a", "b", "b", "b", "b"],
    })
    y = np.array([1, 0, 1, 0, 1, 0])
    p = np.array([0.8, 0.2, 0.7, 0.3, 0.6, 0.4])
    subs = C.subgroup_metrics(frame, y, p, threshold=0.5)
    assert subs["age_band"]["18-39"]["n"] == 2
    assert "low_n_warning" in subs["age_band"]["18-39"]
    assert subs["sex"]["female"]["n"] == 4


# ─── data access and splits ───────────────────────────────────────────────────

@needs_anemia
def test_load_dataset_uses_the_audited_feature_list():
    ds = C.load_dataset("anemia", positive="anemia")
    quality = C.load_quality("anemia")
    assert ds.features == [c for c in quality["feature_columns"] if c in ds.frame.columns]
    # The non-circularity contract must still hold at the point of use.
    from app.ml import labels as L

    assert set(ds.features) & L.LABEL_INPUTS["anemia"] == set()
    assert ds.frame["SEQN"].nunique() == len(ds.frame)
    assert set(ds.frame["label"]) == {"anemia", "none"}


@needs_anemia
def test_participant_split_is_disjoint_deterministic_and_stratified():
    ds = C.load_dataset("anemia", positive="anemia")
    a = C.participant_split(ds)
    b = C.participant_split(ds)
    assert a.test_seqn_sha256 == b.test_seqn_sha256, "split must not depend on process state"
    assert sum(a.counts.values()) == len(ds.frame)
    sa, sb, sc = set(a.train.SEQN), set(a.val.SEQN), set(a.test.SEQN)
    assert not (sa & sc) and not (sb & sc) and not (sa & sb)
    # Every class must appear in the test set, or the test AUC is undefined.
    assert set(a.test.label) == {"anemia", "none"}
    # Roughly the requested proportions, within rounding of a 6,004-row frame.
    assert abs(len(a.test) / len(ds.frame) - 0.15) < 0.01
    assert abs(len(a.train) / len(ds.frame) - 0.70) < 0.01


@needs_anemia
def test_a_different_seed_gives_a_different_split():
    ds = C.load_dataset("anemia", positive="anemia")
    assert C.participant_split(ds, seed=1).test_seqn_sha256 != C.participant_split(ds, seed=2).test_seqn_sha256


@needs_anemia
def test_bad_fractions_are_rejected():
    ds = C.load_dataset("anemia", positive="anemia")
    with pytest.raises(ValueError):
        C.participant_split(ds, fractions=(0.5, 0.5, 0.5))


@pytest.mark.parametrize("task", ["diabetes", "ckd_stage", "anemia", "nafld", "ascvd", "thyroid_nhanes"])
def test_quality_report_matches_the_parquet_it_describes(task):
    path = os.path.join(C.PROCESSED_DIR, f"{task}.parquet")
    if not os.path.exists(path):
        pytest.skip(f"{task}.parquet not built")
    quality = C.load_quality(task)
    frame = pd.read_parquet(path)
    assert quality["rows"] == len(frame)
    assert quality["unique_seqn"] == int(frame["SEQN"].nunique())
    assert C.sha256_file(path) == quality["parquet_sha256"], (
        f"{task}.parquet changed without rebuilding: re-run build_datasets --task all")
    balance = frame["label"].value_counts().to_dict()
    assert {str(k): int(v) for k, v in balance.items()} == quality["class_balance"]


def test_dataset_requires_a_positive_for_multiclass_targets():
    if not os.path.exists(os.path.join(C.PROCESSED_DIR, "thyroid_nhanes.parquet")):
        pytest.skip("thyroid_nhanes.parquet not built")
    with pytest.raises(ValueError, match="pass positive="):
        C.load_dataset("thyroid_nhanes")

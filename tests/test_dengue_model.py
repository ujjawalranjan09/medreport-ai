import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from app.ml import data_loader as dl
from app.ml import dengue_model as dm
from app.ml.dengue_model import MODEL_VERSION, DENGUE_SEVERITY_LABELS, dengue_classifier

REAL_COHORTS = {dl.COHORT_DS1, dl.COHORT_DS2, dl.COHORT_DS3, dl.COHORT_DS4}
FABRICATION_CANDIDATES = ["NS1 Antigen", "Dengue IgM", "SGPT", "SGOT",
                          "Blood Urea Nitrogen", "Serum Bilirubin"]
MEASURED_COLUMNS = ["Platelet Count", "Hematocrit", "WBC Count", "Hemoglobin",
                    "Neutrophil Pct", "Lymphocyte Pct", "MPV", "PDW"]


def test_dataset1_contributes_only_measured_analytes():
    """The cohort that used to fabricate six columns from the label now carries defaults.

    A constant column cannot leak the answer, and it cannot help either: that is the
    honest state for analytes this cohort never measured.
    """
    frame = dl._load_dataset1()

    for column in FABRICATION_CANDIDATES:
        assert set(np.unique(frame[column])) == {float(dl.FEATURE_DEFAULTS[column])}, column
    for column in MEASURED_COLUMNS:
        assert frame[column].nunique() > 5, column


def test_reported_training_set_is_the_four_real_cohorts():
    X, y, participants, cohorts = dl.load_combined_dataset(return_groups=True)

    assert set(np.unique(cohorts)) == REAL_COHORTS
    assert dl.COHORT_SYNTH not in set(np.unique(cohorts))
    assert X.shape[0] == len(y) == len(participants) == len(cohorts)
    # Grouped CV is only meaningful if the key is finer than one row per cohort.
    assert len(set(participants)) <= len(participants)
    assert len(set(participants)) > 3_000


def test_synthetic_stress_rows_are_still_available_but_explicit():
    _, _, _, cohorts = dl.load_combined_dataset(include_synthetic=True, synthetic_n=50,
                                                return_groups=True)
    assert (np.asarray(cohorts) == dl.COHORT_SYNTH).sum() == 50


@pytest.fixture(scope="module")
def trained():
    dengue_classifier.ensure_ready()
    return dengue_classifier


def test_class_probabilities_are_the_calibrated_binary_split(trained):
    lab = {"Platelet Count": 38000, "Hematocrit": 51.0, "WBC Count": 3100,
           "Hemoglobin": 13.5, "Neutrophil Pct": 45.0, "Lymphocyte Pct": 40.0,
           "MPV": 12.5, "PDW": 18.0}
    result = trained.predict(lab, explain=False)
    probs = result["class_probabilities"]

    assert set(probs) == set(DENGUE_SEVERITY_LABELS.values())
    assert abs(sum(probs.values()) - 100.0) < 0.35
    # Exactly two non-zero masses: the calibrated negative, plus the stage the panel reads at.
    positives = [k for k, v in probs.items() if v > 0]
    assert len(positives) == 2
    assert DENGUE_SEVERITY_LABELS[0] in positives
    assert result["class_probabilities_note"]
    grade = int(result["predicted_grade"])
    if grade:
        assert probs[DENGUE_SEVERITY_LABELS[grade]] > 0


@pytest.mark.slow
def test_validation_metrics_are_measured_not_declared(trained):
    info = trained.model_info
    assert info["version"] == MODEL_VERSION
    assert info["synthetic_rows_in_training"] == 0

    cv = info["cv_full"]
    assert cv["scheme"].startswith("StratifiedGroupKFold")
    assert cv["n_folds_scored"] >= 3
    assert 0.5 < cv["auc_roc_mean"] < 1.0
    # The value this phase replaced; a cache that still reports it was never retrained.
    assert cv["auc_roc_mean"] != 0.9941
    assert cv["auc_roc_std"] > 0
    assert 0.2 < cv["calibration_slope"] < 3.0

    loco = info["leave_cohort_out"]["cohorts"]
    assert len(loco) >= 3
    assert all(0.4 < c["auc_roc"] < 1.0 for c in loco.values())
    # Cross-cohort transfer is the number a paper should quote; it is never better than the
    # within-dataset mean by much, and if it is, something leaked.
    assert max(c["auc_roc"] for c in loco.values()) <= cv["auc_roc_mean"] + 0.15

    cbc_cv = info["cv_cbc"]
    assert cbc_cv["n_folds_scored"] >= 3
    assert 0.5 < cbc_cv["auc_roc_mean"] < 1.0
    assert info["n_features_cbc"] == len(dm.CBC_FEATURES) < info["n_features_full"]
    # The rapid-triage expert never sees serology, so its score is the CBC-only ceiling.
    assert set(dm.SEROLOGY_FEATURES).isdisjoint(dm.CBC_FEATURES)

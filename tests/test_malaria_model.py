import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from app.ml import malaria_data_loader as mdl
from app.ml.malaria_model import MALARIA_SEVERITY_LABELS, malaria_classifier


def test_malaria_datasets_load_with_expected_cohorts():
    sources = mdl.available_sources()
    assert {"bangladesh", "ghana", "burkina_faso", "hong_kong", "ghana_ashanti", "mumbai"} <= set(sources)

    X, y, counts = mdl.load_detection_dataset()
    assert X.shape[0] >= 4_000
    assert X.shape[1] == len(mdl.DETECTION_FEATURES)
    assert set(np.unique(y)) == {0, 1}
    # External cohorts must not leak into the training matrix.
    assert set(counts) == {"bangladesh", "ghana"}

    X_sev, y_sev, sev_counts = mdl.load_severity_dataset()
    assert len(X_sev) >= 1_200
    assert set(np.unique(y_sev)) == {1, 3}
    assert set(sev_counts) == {"ghana"}


def test_external_cohorts_are_held_out():
    external = mdl.load_external_validation()
    assert {"burkina_faso", "hong_kong", "ghana_ashanti", "mumbai"} <= set(external)

    mumbai_X, mumbai_y = external["mumbai"]
    assert len(mumbai_X) >= 1_200
    assert (mumbai_y == 1).sum() >= 200
    assert (mumbai_y == 0).sum() >= 900

    ashanti_X, ashanti_y = external["ghana_ashanti"]
    assert len(ashanti_X) >= 500
    assert (ashanti_y == 1).sum() >= 80


@pytest.mark.slow
def test_malaria_model_metrics_and_external_auc():
    # MalariaNet is lazy since the registry refactor: metrics only exist once the
    # artifact is loaded or trained, so a reader of training state must opt in.
    malaria_classifier.ensure_ready()
    metrics = malaria_classifier.metrics
    assert metrics["detection"]["roc_auc"] > 0.80
    assert metrics["severity"]["roc_auc"] > 0.85

    mumbai = metrics["external_validation"]["mumbai"]
    assert mumbai["roc_auc"] > 0.80
    assert mumbai["sensitivity"] > 0.80
    # v2.2 deliberately favours sensitivity for a screening tool; the 0.45
    # equivocal band recovers additional suspect cases for RDT confirmation.
    assert mumbai["specificity"] > 0.65
    assert mumbai["equivocal_or_positive_sensitivity"] >= mumbai["sensitivity"]

    external_severity = metrics["external_severity"]
    assert external_severity["n"] >= 60
    assert external_severity["severe"] >= 5
    assert external_severity["roc_auc"] > 0.75


def test_equivocal_screening_band_is_configured():
    info = malaria_classifier.get_model_info()
    # Locked operating points: changing these silently changes the screening
    # contract, so a retrain must update this test deliberately.
    assert info["screening_threshold"] == 0.45
    assert info["detection_threshold"] == 0.50
    assert info["screening_threshold"] < info["detection_threshold"]


def test_screening_state_maps_probabilities_to_three_way_decision():
    state = malaria_classifier.screening_state
    assert state(0.20) == "negative"
    assert state(0.44) == "negative"
    assert state(0.45) == "equivocal"
    assert state(0.49) == "equivocal"
    assert state(0.50) == "positive"
    # Explicit RDT/microscopy results outrank the model probability.
    assert state(0.10, explicit_positive=True) == "positive"
    assert state(0.90, explicit_negative=True) == "negative"


def test_prediction_reports_input_completeness():
    result = malaria_classifier.predict(
        {
            "Hemoglobin": 12.0,
            "WBC Count": 8_000,
            "Platelet Count": 180_000,
            "Neutrophil Pct": 60,
            "Lymphocyte Pct": 30,
            "Hematocrit": 40,
        },
        explain=False,
    )
    completeness = result["input_completeness"]
    assert completeness["n_measured"] == 6
    assert completeness["missing"] == []
    assert result["reduced_cbc"] is False
    assert result["screening_state"] in {"positive", "equivocal", "negative"}

    partial = malaria_classifier.predict(
        {"WBC Count": 8_000, "Platelet Count": 180_000}, explain=False
    )
    assert partial["reduced_cbc"] is True
    assert len(partial["input_completeness"]["missing"]) == 4
    assert any("Partial CBC" in flag for flag in partial["clinical_flags"])


def test_external_metrics_report_calibration_and_predictive_values():
    mumbai = malaria_classifier.metrics["external_validation"]["mumbai"]
    calibration = mumbai["calibration"]
    assert 0.0 <= calibration["brier"] <= 1.0
    assert 0.0 <= calibration["ece"] <= 1.0
    assert calibration["calibration_slope"] is not None
    assert calibration["reliability_bins"]

    ppv_rows = mumbai["predictive_values_at_0.50"]["by_prevalence"]
    assert [row["prevalence"] for row in ppv_rows] == [0.01, 0.03, 0.05, 0.10, 0.20, 0.30, 0.50]
    # PPV must rise with prevalence for a fixed operating point.
    ppvs = [row["ppv"] for row in ppv_rows]
    assert ppvs == sorted(ppvs)

    platt = mumbai["platt_recalibrated"]
    assert 0.0 <= platt["sensitivity"] <= 1.0
    assert 0.0 <= platt["specificity"] <= 1.0

    summary = malaria_classifier.get_model_info()["external_validation_summary"]
    assert "mumbai" in summary
    assert summary["mumbai"]["roc_auc"] == mumbai["roc_auc"]


def test_negative_patient_is_not_malaria():
    result = malaria_classifier.predict(
        {
            "Malaria Parasite": 0,
            "Parasite Index": 0,
            "Hemoglobin": 15.0,
            "WBC Count": 7_000,
            "Platelet Count": 280_000,
            "Neutrophil Pct": 55,
            "Lymphocyte Pct": 35,
            "Hematocrit": 44,
        }
    )
    assert result["predicted_grade"] == 0
    assert result["is_positive"] is False
    assert result["severity_label"] == MALARIA_SEVERITY_LABELS[0]


def test_severe_malaria_case_triggers_grade_3():
    result = malaria_classifier.predict(
        {
            "Malaria Parasite": 1,
            "Parasite Index": 8.0,
            "Hemoglobin": 5.2,
            "WBC Count": 11_000,
            "Platelet Count": 18_000,
            "Neutrophil Pct": 75,
            "Lymphocyte Pct": 18,
            "Hematocrit": 18,
            "Serum Bilirubin": 6.0,
            "Serum Creatinine": 4.2,
            "Blood Urea Nitrogen": 70,
            "Fasting Blood Sugar": 45,
            "SGPT": 120,
        }
    )
    assert result["predicted_grade"] == 3
    assert result["needs_urgent_care"] is True
    assert len(result["who_severe_criteria_met"]) >= 4
    assert result["severity_label"] == MALARIA_SEVERITY_LABELS[3]


def test_platelet_warning_promotes_positive_case():
    result = malaria_classifier.predict(
        {
            "Malaria Parasite": 1,
            "Parasite Index": 1.0,
            "Hemoglobin": 11.5,
            "WBC Count": 8_000,
            "Platelet Count": 80_000,
            "Neutrophil Pct": 60,
            "Lymphocyte Pct": 30,
            "Hematocrit": 35,
        }
    )
    assert result["predicted_grade"] >= 2
    assert result["is_positive"] is True

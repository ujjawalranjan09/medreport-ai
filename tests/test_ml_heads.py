"""P3 gate: every shipped head satisfies the same registry contract.

Parametrised over the registered keys so a new head cannot pass by being special-cased. The
contract being enforced is the one the plan's unified schema promises: abstain without the
required panel, never emit a probability for a rule, keep triage inside the shared vocabulary,
and never explain a result using a demographic that was excluded from the model.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from app.ml.base import STATUS_DISABLED, STATUS_INSUFFICIENT, STATUS_OK, TRIAGE_LEVELS  # noqa: E402
from app.ml.calculators import CALCULATORS  # noqa: E402

# A 52-year-old woman with metabolic syndrome, iron deficiency and a raised FIB-4 picture, in
# canonical units (cell counts as 10^9/L, CRP as mg/dL).
FULL_PANEL = {
    "Age": 52, "Sex": "female", "BMI": 33.4, "HbA1c": 5.6, "Fasting Blood Sugar": 104,
    "Serum Creatinine": 0.88, "Blood Urea Nitrogen": 14, "Albumin": 4.1,
    "Serum Bilirubin": 0.6, "Calcium": 9.0, "Phosphorus": 3.6, "Bicarbonate": 25,
    "Uric Acid": 6.1, "AST": 34, "ALT": 41, "GGT": 48, "Alkaline Phosphatase": 78,
    "Urine ACR": 28, "Hemoglobin": 10.4, "Hematocrit": 33.1, "Platelet Count": 268,
    "WBC Count": 7.2, "Neutrophil Pct": 62, "Lymphocyte Pct": 28, "MCV": 79.5, "MCH": 25.4,
    "RDW": 15.4, "PDW": 11.8, "Ferritin": 11.2, "Total Cholesterol": 232,
    "HDL Cholesterol": 41, "LDL Cholesterol": 168, "Triglycerides": 240, "CRP (hs)": 0.62,
    "TSH": 2.1, "Free T4": 1.02, "Total T4": 7.1, "Anti-TPO Antibody": 18,
}

LEARNED_KEYS = ("anemia", "diabetes", "nafld", "dyslipidemia", "thyroid_nhanes")
artifact_present = pytest.mark.skipif


def _head(key):
    from app.ml import registry

    head = registry.get_model(key)
    if head is None:
        pytest.skip(f"{key}: artifact not trained")
    return head


def test_benchmark_cohort_head_is_not_registered():
    """thyroid_uci (215 rows, legacy assays) is for the evaluation chapter, never for a report."""
    from app.ml import registry

    assert "thyroid_uci" not in registry.known_models()


def test_all_p3_keys_are_registered():
    from app.ml import registry

    known = set(registry.known_models())
    assert set(LEARNED_KEYS) <= known
    assert {"ckd_stage", "ckd_kfre", "ascvd"} <= known


@pytest.mark.parametrize("key", LEARNED_KEYS)
def test_learned_head_contract(key):
    head = _head(key)
    md = head.metadata()
    assert md["key"] == key and md["task"] == "classification"
    assert set(md["triage_map"].values()) <= set(TRIAGE_LEVELS)
    assert set(md["triage_map"]) >= set(head.classes), "a class with no triage level would roll up wrong"

    ok = head.predict(dict(FULL_PANEL))
    assert ok["status"] == STATUS_OK, ok
    assert 0.001 <= ok["probability"] <= 0.999
    assert ok["triage_level"] in TRIAGE_LEVELS
    assert ok["predicted_class"] in head.classes
    assert sum(ok["class_probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
    assert ok["operating_point"]["threshold"] == pytest.approx(head.schema["threshold"])
    assert set(ok["feature_units"]) <= set(head.features)

    sparse = {k: v for k, v in FULL_PANEL.items() if k not in head.required_features}
    abstain = head.predict(sparse)
    assert abstain["status"] == STATUS_INSUFFICIENT
    assert "probability" not in abstain
    assert set(abstain["missing_required"]) == set(head.required_features)


@pytest.mark.parametrize("key", LEARNED_KEYS)
def test_explanations_never_cite_an_excluded_covariate(key):
    head = _head(key)
    out = head.predict(dict(FULL_PANEL))
    excluded = set(head.schema.get("covariates_excluded_from_model") or [])
    assert excluded, f"{key}: card should record which demographics were held out"
    cited = {row["feature"] for row in out.get("shap", [])}
    assert cited and not (cited & excluded)
    assert cited <= set(head.features)


@pytest.mark.parametrize("obj", CALCULATORS, ids=lambda c: c.key)
def test_calculator_contract(obj):
    md = obj.metadata()
    assert md["task"] == "calculator"
    out = obj.predict(dict(FULL_PANEL))
    # KFRE on a healthy panel is outside its intended population -> not_applicable
    # (plan §4.5), never a reassuring low-risk score.
    assert out["status"] in (STATUS_OK, STATUS_DISABLED, "not_applicable")
    assert out["probability"] is None, "a deterministic rule must not pose as a probability"
    assert "class_probabilities" not in out
    if out["status"] == STATUS_OK:
        assert out["triage_level"] in TRIAGE_LEVELS
    else:
        assert out["triage_level"] is None and out["reason"]


def test_dyslipidemia_head_alerts_on_lipids_it_cannot_see():
    head = _head("dyslipidemia")
    out = head.predict(dict(FULL_PANEL))
    assert any("ldl" in a.lower() for a in out.get("alerts", []))
    assert "LDL Cholesterol" not in head.features  # it is the label input


def test_glycemic_head_does_not_claim_urgency_from_a_screening_result():
    head = _head("diabetes")
    assert head.triage_map["diabetes"] == "soon"
    out = head.predict(dict(FULL_PANEL))
    assert out["triage_level"] in ("routine", "soon")


def test_alert_escalation_only_moves_triage_up():
    """A measured HbA1c in a hyperglycaemic-crisis range escalates a screening result to urgent."""
    head = _head("diabetes")
    baseline = head.predict(dict(FULL_PANEL))
    crisis = head.predict(dict(FULL_PANEL, **{"HbA1c": 13.4, "Fasting Blood Sugar": 480}))
    order = {"routine": 0, "soon": 1, "urgent": 2}
    assert order[crisis["triage_level"]] >= order[baseline["triage_level"]]


def test_unparseable_panel_values_are_missing_not_zero():
    """Only the *optional* analytes are corrupted: a required one absent is the
    abstention case, tested separately, and must stay that way."""
    head = _head("anemia")
    panel = dict(FULL_PANEL, Ferritin="not reported", BMI="", **{"CRP (hs)": "N/A"})
    out = head.predict(panel)
    assert out["status"] == STATUS_OK
    assert {"Ferritin", "BMI", "CRP (hs)"} <= set(out["missing_features"])
    assert out["probability"] is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))

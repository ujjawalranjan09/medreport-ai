"""Task 0: characterization fixtures pin rule behavior (exact floors, no defaults)."""
import copy
import json
import os

from app.ml import critical_values as cv
from app.ml.rule_triage import evaluate

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "risk_panels.json")
PANELS = json.load(open(FIX, encoding="utf-8"))["panels"]


def _approved():
    t = copy.deepcopy(cv.load_table()); t["status"] = "approved"
    t["approved_by"] = "lab-director"; t["approved_at"] = "2026-01-01"
    return t


def test_characterization_panels_match():
    table = _approved()
    for panel in PANELS:
        r = evaluate(panel["entities"], table)
        exp_status = panel["expect_status"]
        # draft-suppression aside, expected status/score must match exactly
        got_status = r["status"]
        assert got_status == exp_status, (panel["id"], got_status, r)
        assert r["triage_index"] == panel["expect_score"], (panel["id"], r["triage_index"])


def test_exact_old_floors_preserved():
    table = _approved()
    cases = {
        ("Serum Potassium", 6.8, "mEq/L"): 95.0,
        ("Serum Potassium", 2.5, "mEq/L"): 90.0,
        ("Fasting Blood Sugar", 45, "mg/dL"): 92.0,
        ("Fasting Blood Sugar", 310, "mg/dL"): 88.0,
        ("Fasting Blood Sugar", 140, "mg/dL"): 60.0,
        ("Serum Creatinine", 4.6, "mg/dL"): 90.0,
        ("Serum Creatinine", 2.2, "mg/dL"): 65.0,
        ("Hemoglobin", 6.5, "g/dL"): 85.0,
        ("Platelet Count", 40, "10^9/L"): 88.0,
    }
    for (name, val, unit), score in cases.items():
        r = evaluate([{"entity_type": "LAB_PARAMETER", "parameter_name": name,
                       "numeric_value": val, "unit": unit}], table)
        assert r["triage_index"] == score, (name, val, r)


def test_missing_inputs_get_no_defaults():
    table = _approved()
    r = evaluate([{"entity_type": "LAB_PARAMETER", "parameter_name": "Hemoglobin",
                   "numeric_value": 14.0, "unit": "g/dL"}], table)
    assert r["status"] == "partial"
    assert set(r["coverage"]["missing"]) >= {"Serum Potassium", "Platelet Count"}
    assert r["risk_tier"] == "Unknown"

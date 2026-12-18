"""Characterization + rule-engine tests (plan Tasks 0-2)."""
import copy
import json
import os

import pytest

from app.ml import critical_values as cv
from app.ml import rule_triage


@pytest.fixture(scope="module")
def table():
    return cv.load_table()


@pytest.fixture()
def approved(table):
    t = copy.deepcopy(table)
    t.update(status="approved", approved_by="lab-director", approved_at="2026-01-01")
    return t


def ent(name, value, unit):
    return {"entity_type": "LAB_PARAMETER", "parameter_name": name,
            "numeric_value": value, "unit": unit}


CORE_OK = [ent("Serum Potassium", 4.2, "mEq/L"), ent("Fasting Blood Sugar", 90, "mg/dL"),
           ent("Serum Creatinine", 0.9, "mg/dL"), ent("Hemoglobin", 14.0, "g/dL"),
           ent("Platelet Count", 250, "10^9/L")]


def test_table_loads_and_validates(table):
    assert table["table_version"] == "local-critical-v1"
    assert len(table["entries"]) >= 17
    for name, e in table["entries"].items():
        assert e["canonical_name"] == name and e["source"]


def test_inclusive_boundaries(approved):
    # exactly at threshold IS critical (inclusive)
    r = rule_triage.evaluate([ent("Serum Potassium", 6.2, "mEq/L")] + CORE_OK[1:], approved)
    assert r["status"] == "critical" and r["rule_score"] == 95.0
    r2 = rule_triage.evaluate([ent("Serum Potassium", 6.19, "mEq/L")] + CORE_OK[1:], approved)
    assert r2["status"] == "no_critical_detected" and r2["rule_score"] == 10.0


def test_old_floors_preserved(approved):
    cases = [
        (ent("Serum Potassium", 2.5, "mEq/L"), 90.0),
        (ent("Fasting Blood Sugar", 45, "mg/dL"), 92.0),
        (ent("Fasting Blood Sugar", 320, "mg/dL"), 88.0),
        (ent("Fasting Blood Sugar", 130, "mg/dL"), 60.0),
        (ent("Serum Creatinine", 4.5, "mg/dL"), 90.0),
        (ent("Serum Creatinine", 2.2, "mg/dL"), 65.0),
        (ent("Hemoglobin", 6.5, "g/dL"), 85.0),
        (ent("Platelet Count", 40, "10^9/L"), 88.0),
    ]
    for e, floor in cases:
        r = rule_triage.evaluate([e], approved)
        assert r["rule_score"] == floor, (e, r)


def test_unit_conversion_before_compare(approved):
    # 362 µmol/L creatinine = 4.09 mg/dL -> critical high
    r = rule_triage.evaluate([ent("Serum Creatinine", 362, "µmol/L")], approved)
    assert any(f["parameter"] == "Serum Creatinine" for f in r["flags"])
    assert r["rule_score"] == 90.0
    # glucose mmol/L: 17 mmol/L = 306 mg/dL -> critical high
    r2 = rule_triage.evaluate([ent("Fasting Blood Sugar", 17, "mmol/L")], approved)
    assert r2["rule_score"] == 88.0


def test_unknown_unit_not_evaluated(approved):
    r = rule_triage.evaluate([ent("Serum Potassium", 6.8, "furlongs")], approved)
    assert r["flags"] == [] and r["status"] == "partial"
    assert "Serum Potassium" in r["coverage"]["unknown_unit"]
    assert r["rule_score"] is None  # no fill, no reassurance


def test_no_fill_no_data(approved):
    r = rule_triage.evaluate([], approved)
    assert r["status"] == "no_data" and r["rule_score"] is None and r["abstained"]
    assert r["risk_tier"] == "Unknown"


def test_partial_panel_not_low(approved):
    r = rule_triage.evaluate(CORE_OK[:2], approved)
    assert r["status"] == "partial" and r["risk_tier"] == "Unknown"


def test_unapproved_suppresses_alerts(table):
    r = rule_triage.evaluate([ent("Serum Potassium", 6.8, "mEq/L")], table)  # draft table
    assert r["status"] == "table_unapproved"
    assert r["critical_alerts"] == []
    assert any(f["flag"] == "CRITICAL_HIGH" for f in r["flags"])  # flag still visible


def test_complete_panel_no_critical(approved):
    r = rule_triage.evaluate(CORE_OK, approved)
    assert r["status"] == "no_critical_detected" and r["risk_tier"] == "Low" and r["rule_score"] == 10.0


def test_qualitative_never_panic(approved):
    r = rule_triage.evaluate([ent("NS1 Antigen", 1, "Positive")], approved)
    assert r["flags"] == [] and r["status"] == "no_data"


def test_critical_never_diluted(approved):
    panel = [ent("Serum Potassium", 6.8, "mEq/L")] + CORE_OK[1:]
    r = rule_triage.evaluate(panel, approved)
    assert r["status"] == "critical" and r["triage_index"] == 95.0
    assert [a["parameter"] for a in r["critical_alerts"]] == ["Serum Potassium"]


def test_structured_fixture_panels(approved):
    fx = os.path.join(os.path.dirname(__file__), "fixtures", "risk_panels.json")
    data = json.load(open(fx, encoding="utf-8"))
    for case in data["panels"]:
        r = rule_triage.evaluate(case["entities"], approved)
        assert r["status"] == case["expect_status"], case["id"]
        if case.get("expect_score") is not None:
            assert r["rule_score"] == case["expect_score"], case["id"]

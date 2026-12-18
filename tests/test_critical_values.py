"""Task 1: critical-value table schema, boundaries, draft handling."""
import copy

import pytest

from app.ml import critical_values as cv
from app.ml.rule_triage import evaluate


def _approved():
    t = copy.deepcopy(cv.load_table()); t["status"] = "approved"
    t["approved_by"] = "lab-director"; t["approved_at"] = "2026-01-01"
    return t


def test_table_loads_and_validates():
    t = cv.load_table()
    cv.validate_table(t)
    assert t["table_version"] == "local-critical-v1"
    assert "Serum Potassium" in t["entries"]


def test_draft_loads_but_not_approved():
    t = cv.load_table()
    assert t["status"] == "draft" and not cv.approved_table(t)


def test_missing_metadata_rejected():
    t = _approved(); t["approved_by"] = None
    with pytest.raises(ValueError):
        cv.validate_table(t)


def test_every_entry_has_source_and_canonical_unit():
    t = cv.load_table()
    for name, e in t["entries"].items():
        assert e.get("source"), name
        assert e.get("unit"), name
        assert e["critical_low"] < e["critical_high"], name


def test_inclusive_boundary():
    e = cv.load_table()["entries"]["Serum Potassium"]
    assert cv.flag_at(e, 6.2) == "high"
    assert cv.flag_at(e, 2.8) == "low"
    assert cv.flag_at(e, 6.19) is None


def test_unknown_unit_not_evaluated():
    r = evaluate([{"entity_type": "LAB_PARAMETER", "parameter_name": "Serum Potassium",
                   "numeric_value": 6.8, "unit": "furlongs"}], _approved())
    assert "Serum Potassium" in r["coverage"]["unknown_unit"]
    assert r["triage_index"] is None

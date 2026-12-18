"""Task 8: §4.4 truth table + advisory/cap/KFRE guards (split from validation gate)."""
import pytest

from app.ml.rollup import compose_overall


def _rule(status, score=95.0):
    return {"status": status, "triage_index": score, "rule_score": score,
            "critical_alerts": [{"rule_id": "Serum Potassium_high"}] if status == "critical" else [],
            "coverage": {}}


@pytest.mark.parametrize("rstatus,level,expect", [
    ("critical", "routine", "critical"), ("critical", "urgent", "critical"),
    ("no_critical_detected", "urgent", "urgent"), ("no_critical_detected", "soon", "soon"),
    ("no_critical_detected", "routine", "routine"), ("no_critical_detected", None, "partial"),
    ("partial", "urgent", "urgent"), ("partial", "soon", "soon"),
    ("partial", "routine", "partial"), ("partial", None, "partial"),
    ("no_data", "urgent", "urgent"), ("no_data", "soon", "soon"),
    ("no_data", "routine", "abstained"), ("no_data", None, "abstained"),
    ("table_unapproved", "urgent", "urgent"), ("table_unapproved", "soon", "soon"),
    ("table_unapproved", "routine", "abstained"), ("table_unapproved", None, "abstained"),
    ("error", "soon", "soon"), ("error", "routine", "abstained"),
])
def test_truth_table(rstatus, level, expect):
    models = {"anemia": {"status": "ok", "triage_level": level}} if level else {}
    out = compose_overall(_rule(rstatus), {"triage_level": level, "drivers": []}, models, {})
    assert out["overall_status"] == expect
    assert out["triage_index"] == 95.0


def test_critical_outranks_urgent_and_partial_never_low():
    out = compose_overall(_rule("critical"), {"triage_level": "urgent", "drivers": []},
                          {"anemia": {"status": "ok", "triage_level": "urgent"}}, {})
    assert out["risk_tier"] == "Critical"
    out2 = compose_overall(_rule("partial", 10.0), {"triage_level": "routine", "drivers": []},
                           {"anemia": {"status": "ok", "triage_level": "routine"}}, {})
    assert out2["risk_tier"] == "Unknown"


def test_advisory_never_drives_and_thyroid_cannot_urgent():
    out = compose_overall(_rule("no_critical_detected", 10.0),
                          {"triage_level": "urgent", "drivers": ["thyroid_nhanes"]},
                          {"thyroid_nhanes": {"status": "ok", "triage_level": "urgent"}},
                          {"thyroid_nhanes": {"advisory_only": True}})
    assert out["overall_status"] == "partial"
    assert out["effective_model_level"] is None


def test_unknown_level_never_leaks():
    out = compose_overall(_rule("no_data", None), {"triage_level": "banana", "drivers": []},
                          {"anemia": {"status": "ok", "triage_level": "banana"}}, {})
    assert out["overall_status"] == "abstained"

"""Roll-up semantics (plan §2.2): no cross-scale max, abstention is not reassurance."""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from app.ml.rollup import level_rank, rollup  # noqa: E402


def block(status="ok", level=None, **extra):
    return {"status": status, "triage_level": level, **extra}


def test_highest_shared_level_wins_and_names_every_driver():
    out = rollup({
        "anemia": block(level="soon"),
        "ckd_stage": block(level="urgent"),
        "diabetes": block(level="soon"),
        "dengue": block(level="urgent"),
    })
    assert out["triage_level"] == "urgent"
    assert out["drivers"] == ["ckd_stage", "dengue"]
    assert out["not_scored"] == []
    assert "routine < soon < urgent" in out["method"]


def test_abstention_is_reported_not_treated_as_routine():
    out = rollup({
        "ascvd": block(status="disabled"),
        "ckd_kfre": block(status="insufficient_data"),
        "thyroid_nhanes": block(level="routine"),
    })
    assert out["triage_level"] == "routine"          # the only head that actually scored
    assert out["not_scored"] == ["ascvd", "ckd_kfre"]
    assert out["scored"] == ["thyroid_nhanes"]
    # The disabled head is a subset of not_scored: switched off by the operator is a
    # different reason from out-scored by a thin panel, and the UI counts them apart.
    assert out["disabled"] == ["ascvd"]


def test_all_abstain_yields_no_level():
    out = rollup({"a": block(status="insufficient_data"), "b": block(status="error")})
    assert out["triage_level"] is None
    assert out["drivers"] == []
    assert "not a normal result" in out["method"]
    assert "missing information" in out["note"]


def test_a_missing_or_bogus_level_does_not_leak_into_the_rollup():
    out = rollup({"x": block(level=None), "y": block(level="soon"), "z": block(level="critical")})
    assert out["triage_level"] == "soon"
    assert out["levels"] == {"y": "soon"}
    assert sorted(out["not_scored"]) == []


def test_escalation_from_a_measured_value_is_surfaced():
    out = rollup({"diabetes": block(level="urgent", triage_escalation="HbA1c 13.4% - severe"),
                  "anemia": block(level="soon")})
    assert out["triage_level"] == "urgent"
    assert out["escalated_by_measured_value"] == ["diabetes"]


def test_level_rank_orders_the_vocabulary_and_rejects_unknowns():
    assert level_rank("routine") < level_rank("soon") < level_rank("urgent")
    assert level_rank(None) == -1
    assert level_rank("grade-3") == -1


def test_rollup_carries_the_disclaimer_and_schema_version():
    out = rollup({"anemia": block(level="routine")})
    assert out["schema_version"] == "2.0"
    assert "Not a diagnosis" in out["disclaimer"]


def test_empty_models_dict_is_safe():
    out = rollup({})
    assert out["triage_level"] is None and out["not_scored"] == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))

"""Validation gate, composition truth table, cohort guard, NER consistency (plan Tasks 3,5,7,8,10)."""
import pytest

from app.ml import critical_values as cv
from app.ml.rollup import compose_overall
from app.ml.validation import validate_head


def _card(**over):
    base = {
        "schema_version": "1.0", "task": "diabetes", "version": "v1.0", "display_name": "GlycemicStatus v1",
        "intended_use": "screening", "limitations": ["x"], "activation_policy": {"mode": "shadow"},
        "training": {"data_source": "NHANES", "manifest_sha256": "abc", "synthetic_rows_in_training": 0,
                     "synthetic_rows_in_validation": 0, "synthetic_rows_in_test": 0,
                     "participant_key": "SEQN", "cycles": "2021-2023"},
        "validation": {"n": 865, "positives": 100, "negatives": 765, "roc_auc": 0.88, "pr_auc": 0.6,
                       "sensitivity": 0.84, "specificity": 0.72, "ppv": 0.3, "npv": 0.97, "brier": 0.1,
                       "ece": 0.02, "calibration": {"method": "isotonic"}, "threshold": 0.17,
                       "bootstrap_ci_95": [0.85, 0.91], "evaluated_at": "2026-01-01"},
        "acceptance": {"reviewer": "dr-x"},
        "triage_map": {}, "feature_schema_sha256": "deadbeef",
        "artifacts": {},
    }
    base.update(over)
    return base


def test_complete_card_passes():
    assert validate_head("diabetes", _card())["status"] == "ok"


def test_missing_card_disables():
    assert validate_head("diabetes", None)["reason"] == "model_card_missing"


@pytest.mark.parametrize("field", ["intended_use", "limitations", "activation_policy", "feature_schema_sha256"])
def test_missing_card_field_disables(field):
    c = _card(); c.pop(field)
    assert validate_head("diabetes", c)["status"] == "disabled"


def test_synthetic_rows_disable():
    c = _card()
    c["training"]["synthetic_rows_in_training"] = 1500
    assert validate_head("diabetes", c)["reason"].startswith("synthetic_rows_present")


def test_missing_validation_field_disables():
    c = _card(); c["validation"].pop("ece")
    assert validate_head("diabetes", c)["reason"] == "validation_field_missing:ece"


def test_acceptance_required():
    c = _card(); c["acceptance"] = {}
    assert validate_head("diabetes", c)["reason"] == "acceptance_missing"


def test_calculator_and_ascvd():
    assert validate_head("ckd_stage", {}, is_calculator=True)["status"] == "ok"
    assert validate_head("ascvd", None, is_calculator=True)["reason"] == "pce_unverified"


# ── composition truth table (§4.4) ────────────────────────────────────────────
def _rule(status, score=95.0):
    return {"status": status, "triage_index": score, "rule_score": score,
            "critical_alerts": [{"rule_id": "Serum Potassium_high"}] if status == "critical" else [],
            "coverage": {}}


def _models(level):
    return {"anemia": {"status": "ok", "triage_level": level}} if level else {}


@pytest.mark.parametrize("rstatus,level,expect", [
    ("critical", "routine", "critical"),
    ("critical", "urgent", "critical"),
    ("no_critical_detected", "urgent", "urgent"),
    ("no_critical_detected", "soon", "soon"),
    ("no_critical_detected", "routine", "routine"),
    ("no_critical_detected", None, "partial"),
    ("partial", "urgent", "urgent"),
    ("partial", "soon", "soon"),
    ("partial", "routine", "partial"),
    ("partial", None, "partial"),
    ("no_data", "urgent", "urgent"),
    ("no_data", "soon", "soon"),
    ("no_data", "routine", "abstained"),
    ("no_data", None, "abstained"),
    ("table_unapproved", "urgent", "urgent"),
    ("table_unapproved", None, "abstained"),
    ("error", "soon", "soon"),
])
def test_composition_truth_table(rstatus, level, expect):
    out = compose_overall(_rule(rstatus), {"triage_level": level, "drivers": []}, _models(level), {})
    assert out["overall_status"] == expect
    assert out["triage_index"] == 95.0  # rule-only, never blended


def test_advisory_head_never_drives():
    out = compose_overall(_rule("no_critical_detected", 10.0),
                          {"triage_level": "urgent", "drivers": ["thyroid_nhanes"]},
                          {"thyroid_nhanes": {"status": "ok", "triage_level": "urgent"}},
                          {"thyroid_nhanes": {"advisory_only": True}})
    assert out["overall_status"] == "partial"
    assert "thyroid_nhanes" in out["advisory_models"]


def test_max_level_cap():
    out = compose_overall(_rule("no_critical_detected", 10.0), {"triage_level": "urgent", "drivers": []},
                          {"diabetes": {"status": "ok", "triage_level": "urgent"}},
                          {"diabetes": {"mode": "shadow", "max_level": "soon"}})
    assert out["overall_status"] == "soon"


# ── recalibrate cohort guard (§4.7) ───────────────────────────────────────────
def test_cohort_manifest_required():
    from app.ml.training.recalibrate import validate_cohort_manifest, check_minimums
    with pytest.raises(SystemExit):
        validate_cohort_manifest({"cohort_id": "x"})
    with pytest.raises(SystemExit):
        validate_cohort_manifest({"cohort_id": "x", "source": "y", "label_definition": "ada",
                                  "synthetic_rows": 12, "consent/ethics": "iec",
                                  "collected_at": "2026", "feature_schema_sha256": "aa"})
    validate_cohort_manifest({"cohort_id": "x", "source": "y", "label_definition": "ada",
                              "synthetic_rows": 0, "consent/ethics": "iec",
                              "collected_at": "2026", "feature_schema_sha256": "aa"})
    with pytest.raises(SystemExit):
        check_minimums([1] * 60 + [0] * 60)


# ── NER/table consistency (Task 3) ────────────────────────────────────────────
def test_ner_has_no_second_threshold_source():
    import app.services.ner_service as ner
    for name, meta in ner.ONTOLOGY_CATALOG.items():
        assert "critical_low" not in meta and "critical_high" not in meta, name


def test_ner_flags_agree_with_table_at_boundaries():
    from app.services.ner_service import ClinicalNERService
    n = ClinicalNERService()
    table = cv.load_table()
    for param, entry in table["entries"].items():
        if param in ("WBC Count", "Platelet Count"):
            continue  # cell-count scale conversions covered elsewhere
        for val, expect in ((entry["critical_low"], "CRITICAL_LOW"),
                            (entry["critical_high"], "CRITICAL_HIGH")):
            if val is None:
                continue
            ents = n.extract_entities(f"{param} {val} {entry['unit']}")
            lab = [e for e in ents if e["entity_type"] == "LAB_PARAMETER" and e["parameter_name"] == param]
            if lab:
                assert lab[0]["flag"] == expect, (param, val, lab[0]["flag"])

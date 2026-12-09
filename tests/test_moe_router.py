"""The MoE stage: what the gate routes, what confirms, and what the aggregate publishes.

Stub heads registered under the real keys, with the real heads' declared inputs, so the panel
arithmetic is testable without loading an artifact. The real-artifact path — a thin panel abstaining,
a trained head scoring — is covered by `test_thin_panel_abstains_on_every_head` in
`test_disease_ml_service.py` and by the live smoke checklist in `docs/14-deployment.md` §13.
"""

import pytest

from app.ml.base import STATUS_OK, BaseDiseaseModel
from app.ml.moe_router import MoERouter, RoutingPlan

# The legacy dict the dengue/malaria adapters read: per-cumm counts, and no SI-only analytes.
CBC_LEGACY = {"Platelet Count": 95.0, "Hematocrit": 44.0, "WBC Count": 3.1, "Hemoglobin": 8.1,
              "MCV": 71.0, "MCH": 22.0, "RDW": 18.2}
CBC_CANONICAL = {"Hemoglobin": 8.1, "MCV": 71.0, "RDW": 18.2, "Ferritin": 9.0,
                 "Platelet Count": 95.0, "WBC Count": 3.1, "Hematocrit": 44.0, "MCH": 22.0}
METABOLIC_CANONICAL = {"HbA1c": 7.4, "Fasting Blood Sugar": 148.0, "LDL Cholesterol": 171.0,
                       "Total Cholesterol": 250.0, "HDL Cholesterol": 34.0,
                       "Triglycerides": 300.0, "ALT": 62.0, "AST": 55.0, "BMI": 33.1,
                       "Serum Creatinine": 1.4, "Urine ACR": 90.0, "Age": 58, "Sex": "female",
                       "Albumin": 3.6, "Platelet Count": 210.0, "Hematocrit": 41.0}


def _head(fake_model, key, *, required, block, optional=(), display=None, canonical=True):
    """A stub head with the declared inputs the real head of that name carries."""
    head = fake_model(block)
    head.key = key
    head.required_features = tuple(required)
    head.optional_features = tuple(optional)
    head.display_name = display or key.title()
    head.canonical_inputs = canonical
    return head


def _register(ml_registry, heads):
    for key, head in heads.items():
        ml_registry.register(key, lambda head=head: head)


def _router(monkeypatch, ml_registry, heads, enabled):
    from app.core.config import settings

    _register(ml_registry, heads)
    monkeypatch.setattr(settings, "ML_ENABLED_MODELS", ",".join(enabled), raising=False)
    return MoERouter()


LEARNED_ANEMIA = {"status": STATUS_OK, "triage_level": "soon", "probability": 0.71,
                  "predicted_class": "anemia", "predicted_class_label": "Moderate anaemia",
                  "operating_point": {"threshold": 0.42}}
DENGUE_URGENT = {"status": STATUS_OK, "triage_level": "urgent", "probability": 0.89,
                 "grade": 2, "predicted_class": "2", "predicted_class_label": "Severe Dengue / DSS"}
MALARIA_URGENT = {"status": STATUS_OK, "triage_level": "urgent", "probability": 0.94,
                  "grade": 3, "predicted_class": "3", "predicted_class_label": "Severe malaria"}


def test_cbc_only_panel_runs_the_haematology_experts_and_skips_the_rest(monkeypatch, ml_registry,
                                                                        fake_model):
    """Plan Phase 2, stage 1: the panel decides eligibility, not a learned gate."""
    heads = {
        "dengue": _head(fake_model, "dengue", required=("Platelet Count", "Hematocrit", "WBC Count"),
                        block=DENGUE_URGENT, canonical=False),
        "anemia": _head(fake_model, "anemia", required=("Hemoglobin", "MCV", "RDW"),
                        block=LEARNED_ANEMIA, optional=("Ferritin",)),
        "diabetes": _head(fake_model, "diabetes", required=("HbA1c", "BMI"), block=LEARNED_ANEMIA),
        "thyroid_nhanes": _head(fake_model, "thyroid", required=("TSH", "Free T4"),
                                block=LEARNED_ANEMIA),
        "ckd_stage": _head(fake_model, "ckd", required=("Serum Creatinine", "Age", "Sex"),
                           block=LEARNED_ANEMIA),
        "dyslipidemia": _head(fake_model, "lipids",
                              required=("LDL Cholesterol", "Triglycerides"), block=LEARNED_ANEMIA),
    }
    router = _router(monkeypatch, ml_registry, heads, heads.keys())
    plan = router.route((CBC_LEGACY, CBC_CANONICAL))

    assert sorted(plan.active) == ["anemia", "dengue"]
    assert set(plan.skipped) == {"diabetes", "thyroid_nhanes", "ckd_stage", "dyslipidemia"}
    assert plan.skipped["diabetes"]["status"] == "insufficient_data"
    assert "HbA1c" in plan.skipped["diabetes"]["missing_required"]
    # The real registry's other keys are enabled elsewhere in this suite's .env, so only the
    # stubbed keys are asserted on; nothing stubbed may land in `disabled`.
    assert not set(plan.disabled) & set(heads)
    # The markers that are actually on the report, not merely declared as inputs.
    # In SIGNATURE_MARKERS order, and only the ones this panel actually carries.
    assert plan.routing["anemia"]["activated_by"] == ["Hemoglobin", "MCV", "RDW", "Ferritin"]
    assert "HbA1c" not in plan.routing["diabetes"]["activated_by"]
    assert plan.routing["diabetes"]["priority"] is None, "an expert that did not run is not ranked"
    assert plan.routing["dengue"]["priority"] in (1, 2)


def test_co_infection_confirms_both_experts_and_names_both_in_the_summary(monkeypatch, ml_registry,
                                                                         fake_model):
    """The defect this stage exists to fix: two detections, one roll-up level, no co-detection."""
    heads = {
        "dengue": _head(fake_model, "dengue", required=("Platelet Count", "Hematocrit"),
                        block=DENGUE_URGENT, canonical=False, display="DengueNet"),
        "malaria": _head(fake_model, "malaria", required=("Platelet Count", "Hemoglobin"),
                         block=MALARIA_URGENT, canonical=False, display="MalariaNet"),
    }
    router = _router(monkeypatch, ml_registry, heads, heads.keys())
    plan = router.route((CBC_LEGACY, CBC_CANONICAL))
    models, confirmations = router.confirm((CBC_LEGACY, CBC_CANONICAL), plan)
    moe = router.aggregate(models, confirmations, plan, {"triage_level": "urgent"})

    # Same triage level, so the more confident expert leads.
    assert [c["key"] for c in moe["confirmed_conditions"]] == ["malaria", "dengue"]
    assert moe["co_detections"] == 2
    assert moe["overall_triage"] == "urgent"
    assert moe["overall_risk_summary"].startswith("Co-detection:")
    assert "DengueNet" in moe["overall_risk_summary"] and "MalariaNet" in moe["overall_risk_summary"]
    # WHO grade is the basis for these heads; a threshold would be a lie about their maths.
    assert confirmations["dengue"]["basis"] == "who-grade:2"


def test_metabolic_panel_activates_the_metabolic_and_renal_experts(monkeypatch, ml_registry,
                                                                   fake_model):
    heads = {
        "diabetes": _head(fake_model, "diabetes", required=("HbA1c", "Fasting Blood Sugar"),
                          block=dict(LEARNED_ANEMIA, triage_level="soon"), display="GlycemicStatus"),
        "dyslipidemia": _head(fake_model, "lipids",
                              required=("LDL Cholesterol", "Triglycerides", "HDL Cholesterol"),
                              block=dict(LEARNED_ANEMIA, triage_level="soon")),
        "nafld": _head(fake_model, "nafld", required=("ALT", "AST", "Platelet Count", "BMI"),
                       block=dict(LEARNED_ANEMIA, triage_level="soon")),
        "ckd_stage": _head(fake_model, "ckd", required=("Serum Creatinine", "Age", "Sex", "Urine ACR"),
                           block={"status": STATUS_OK, "triage_level": "urgent",
                                  "probability": None, "predicted_class": "high"}),
        "anemia": _head(fake_model, "anemia", required=("Hemoglobin", "MCV", "RDW"),
                        block=dict(LEARNED_ANEMIA, triage_level="routine")),
    }
    router = _router(monkeypatch, ml_registry, heads, heads.keys())
    plan = router.route(({}, METABOLIC_CANONICAL))

    assert sorted(plan.active) == ["ckd_stage", "diabetes", "dyslipidemia", "nafld"]
    assert list(plan.skipped) == ["anemia"], "no hemoglobin on this panel"


def test_the_advisory_gate_never_suppresses_an_eligible_expert(monkeypatch, ml_registry,
                                                                fake_model):
    """A head with no signature entry at all must still run and still be able to confirm.

    `SIGNATURE_MARKERS` is display metadata. If it ever became a filter, an expert added to the
    registry without a table entry would silently never score a report.
    """
    head = _head(fake_model, "unlisted_key", required=("Hemoglobin", "MCV", "RDW"),
                 block=LEARNED_ANEMIA, display="UnlistedNet")
    router = _router(monkeypatch, ml_registry, {"unlisted_key": head}, ["unlisted_key"])
    plan = router.route(({}, CBC_CANONICAL))
    models, confirmations = router.confirm(({}, CBC_CANONICAL), plan)
    moe = router.aggregate(models, confirmations, plan, {"triage_level": "soon"})

    assert plan.active == ["unlisted_key"], "no markers matched, but the panel was complete"
    assert plan.routing["unlisted_key"]["activated_by"] == []
    assert plan.routing["unlisted_key"]["priority"] == 1
    assert confirmations["unlisted_key"]["confirmed"] is True
    assert [c["key"] for c in moe["confirmed_conditions"]] == ["unlisted_key"]


def test_an_equation_head_confirms_on_its_category_and_carries_no_probability(
        monkeypatch, ml_registry, fake_model):
    """CKD stage is a guideline equation: `confidence` stays None rather than becoming 1.0."""
    block = {"status": STATUS_OK, "triage_level": "urgent", "probability": None,
             "predicted_class": "high", "predicted_class_label": "KDIGO high risk"}
    heads = {"ckd_stage": _head(fake_model, "ckd", required=("Serum Creatinine", "Age"),
                                block=block, display="CKDStage")}
    router = _router(monkeypatch, ml_registry, heads, ["ckd_stage"])
    lab = {"Serum Creatinine": 1.4, "Age": 58}
    plan = router.route(({}, lab))
    models, confirmations = router.confirm(({}, lab), plan)
    moe = router.aggregate(models, confirmations, plan, {"triage_level": "urgent"})

    assert confirmations["ckd_stage"] == {
        "confirmed": True, "confidence": None, "basis": "guideline-category:high",
        "triage_level": "urgent", "predicted_class_label": "KDIGO high risk",
        "escalated_by_measured_value": False}
    assert moe["confirmed_conditions"][0]["confidence"] is None
    assert moe["overall_risk_summary"] == "CKDStage (KDIGO high risk)"


def test_a_disabled_expert_is_visible_but_can_never_confirm(monkeypatch, ml_registry, fake_model):
    heads = {
        "anemia": _head(fake_model, "anemia", required=("Hemoglobin", "MCV", "RDW"),
                        block=LEARNED_ANEMIA),
        "thyroid_nhanes": _head(fake_model, "thyroid", required=("TSH",), block=MALARIA_URGENT),
    }
    router = _router(monkeypatch, ml_registry, heads, ["anemia"])
    plan = router.route((CBC_LEGACY, CBC_CANONICAL))
    models, confirmations = router.confirm((CBC_LEGACY, CBC_CANONICAL), plan)
    for key in plan.disabled:
        models.setdefault(key, {"status": "disabled", "model_version": key})
    moe = router.aggregate(models, confirmations, plan, {"triage_level": "soon"})

    assert "thyroid_nhanes" in plan.disabled
    assert "thyroid_nhanes" in moe["disabled_experts"]
    assert "anemia" not in plan.disabled
    assert moe["routing"]["thyroid_nhanes"]["gate"] == (
        "not enabled: absent from ML_ENABLED_MODELS")
    assert [c["key"] for c in moe["confirmed_conditions"]] == ["anemia"]


def test_a_head_escalated_by_a_measured_value_confirms_at_the_escalated_level(
        monkeypatch, ml_registry, fake_model):
    """Confirmation reads the final triage_level, so a measured HbA1c still counts."""
    block = dict(LEARNED_ANEMIA, triage_level="urgent",
                 triage_escalation="HbA1c 11.2 % - severe hyperglycaemia")
    heads = {"diabetes": _head(fake_model, "diabetes", required=("HbA1c",), block=block)}
    router = _router(monkeypatch, ml_registry, heads, ["diabetes"])
    lab = {"HbA1c": 11.2}
    plan = router.route(({}, lab))
    models, confirmations = router.confirm(({}, lab), plan)

    assert confirmations["diabetes"]["confirmed"] is True
    assert confirmations["diabetes"]["escalated_by_measured_value"] is True


def test_nothing_confirmed_says_so_instead_of_implying_reassurance(monkeypatch, ml_registry,
                                                                   fake_model):
    heads = {
        "anemia": _head(fake_model, "anemia", required=("Hemoglobin",),
                        block=dict(LEARNED_ANEMIA, triage_level="routine",
                                   predicted_class="none", predicted_class_label=None)),
        "diabetes": _head(fake_model, "diabetes", required=("TSH",), block=LEARNED_ANEMIA),
    }
    router = _router(monkeypatch, ml_registry, heads, heads.keys())
    plan = router.route(({}, {"Hemoglobin": 14.2}))
    models, confirmations = router.confirm(({}, {"Hemoglobin": 14.2}), plan)
    rollup_note = "Every head either abstained (insufficient_data), was disabled, or failed."
    moe = router.aggregate(models, confirmations, plan,
                           {"triage_level": "routine", "note": rollup_note})

    assert moe["confirmed_conditions"] == []
    assert moe["co_detections"] == 0
    assert moe["overall_risk_summary"] == "No condition confirmed"
    assert moe["overall_triage"] == "routine"
    # The abstained head is still listed as skipped, not quietly dropped.
    assert "diabetes" in moe["skipped_experts"]


def test_a_routed_head_that_abstains_keeps_its_own_missing_required_block():
    """Regression guard for the envelope: abstention is not the same as "not enabled"."""
    from app.ml.base import STATUS_INSUFFICIENT

    class _Thin(BaseDiseaseModel):
        key = "thin"
        display_name = "ThinNet"
        required_features = ("HbA1c", "Fasting Blood Sugar")
        triage_map = {"diabetes": "soon"}

        def load(self):
            return None

        def predict(self, lab, explain=True):
            return {"status": STATUS_OK, "triage_level": "soon"}

    plan = RoutingPlan()
    check = _Thin().check_inputs({"HbA1c": None})
    assert check.ok is False
    block = _Thin().unavailable(check)
    assert block["status"] == STATUS_INSUFFICIENT
    assert "HbA1c" in block["missing_required"]


def test_an_erroring_head_is_contained_and_listed_as_errored(monkeypatch, ml_registry, fake_model):
    heads = {
        "anemia": _head(fake_model, "anemia", required=("Hemoglobin",), block=LEARNED_ANEMIA),
        "broken": _head(fake_model, "broken", required=("Hemoglobin",),
                        block=LEARNED_ANEMIA),
    }
    heads["broken"].raises = RuntimeError("artifact unreadable")
    router = _router(monkeypatch, ml_registry, heads, ["anemia", "broken"])
    lab = {"Hemoglobin": 8.1}
    plan = router.route(({}, lab))
    models, confirmations = router.confirm(({}, lab), plan)
    moe = router.aggregate(models, confirmations, plan, {"triage_level": "soon"})

    assert models["broken"]["status"] == "error"
    assert "artifact unreadable" in models["broken"]["reason"]
    assert "broken" not in confirmations, "a head that never answered cannot confirm"
    assert moe["errored_experts"] == ["broken"]
    assert [c["key"] for c in moe["confirmed_conditions"]] == ["anemia"]


def test_confirmed_conditions_are_ordered_urgent_first_then_by_confidence(
        monkeypatch, ml_registry, fake_model):
    heads = {
        "routine_one": _head(fake_model, "r1", required=("Hemoglobin",),
                             block=dict(LEARNED_ANEMIA, triage_level="routine")),
        "soon_low": _head(fake_model, "s1", required=("Hemoglobin",),
                          block=dict(LEARNED_ANEMIA, triage_level="soon", probability=0.45)),
        "soon_high": _head(fake_model, "s2", required=("Hemoglobin",),
                           block=dict(LEARNED_ANEMIA, triage_level="soon", probability=0.88)),
        "urgent_no_p": _head(fake_model, "u1", required=("Hemoglobin",),
                             block={"status": STATUS_OK, "triage_level": "urgent",
                                    "probability": None, "predicted_class": "high"}),
    }
    router = _router(monkeypatch, ml_registry, heads, list(heads))
    lab = {"Hemoglobin": 8.1}
    plan = router.route(({}, lab))
    models, confirmations = router.confirm(({}, lab), plan)
    moe = router.aggregate(models, confirmations, plan, {"triage_level": "urgent"})

    assert [c["key"] for c in moe["confirmed_conditions"]] == ["urgent_no_p", "soon_high", "soon_low"]


def test_the_router_is_importable_without_any_artifact_and_declares_no_new_status():
    """The gate speaks the registry's existing vocabulary; no fourth bucket appears."""
    from app.ml.base import STATUS_INSUFFICIENT, TRIAGE_LEVELS
    from app.ml.moe_router import SIGNATURE_MARKERS

    assert set(SIGNATURE_MARKERS) <= {"dengue", "malaria", "anemia", "diabetes", "dyslipidemia",
                                      "nafld", "thyroid_nhanes", "ckd_stage", "ckd_kfre", "ascvd"}
    assert TRIAGE_LEVELS == ("routine", "soon", "urgent")
    assert STATUS_INSUFFICIENT == "insufficient_data"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))

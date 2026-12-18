"""Orchestration of the v2 envelope: what run_all puts together and what run_inference keeps.

Stubbed heads throughout - the point is the envelope, the roll-up and the legacy shim, not the
accuracy of any model. The dengue/malaria payload shapes are pinned separately by
tests/test_ml_golden.py.
"""

import pytest

from app.ml.base import STATUS_OK
from app.ml.disease_ml_service import SCHEMA_VERSION, demographics_from_patient
from app.schemas.disease_ml import DiseaseMLResults

PLT = {"entity_type": "LAB_PARAMETER", "parameter_name": "Platelet Count",
       "numeric_value": 95000.0, "unit": "/uL"}
CREAT = {"entity_type": "LAB_PARAMETER", "parameter_name": "Serum Creatinine",
         "numeric_value": 2.3, "unit": "mg/dL"}


def _register(ml_registry, fake_model, monkeypatch, **blocks):
    """Register one stub per key and make it the only thing the service will run.

    ML_ENABLED_MODELS has to be narrowed as well: run_all iterates the enabled list, so stubs
    added under invented keys would otherwise sit beside the ten real heads (and a test that
    asserted on `models` would be reading real artifacts).
    """
    from app.core.config import settings

    heads = {}
    for key, block in blocks.items():
        head = fake_model(block)
        head.key = key
        ml_registry.register(key, lambda head=head: head)
        heads[key] = head
    monkeypatch.setattr(settings, "ML_ENABLED_MODELS", ",".join(blocks), raising=False)
    return heads


def test_envelope_shape(ml_registry, fake_model, monkeypatch):
    from app.ml.disease_ml_service import disease_ml_service

    _register(ml_registry, fake_model, monkeypatch,
              alpha={"status": STATUS_OK, "triage_level": "soon", "probability": 0.31,
                     "predicted_class": "yes"},
              beta={"status": "insufficient_data", "triage_level": None,
                    "missing_required": ["MCV"]})
    out = disease_ml_service.run_all([PLT], "", demographics={"Age": 44})
    assert out["schema_version"] == SCHEMA_VERSION
    assert {"alpha", "beta"} <= set(out["models"])
    assert out["rollup"]["triage_level"] == "soon"
    assert out["rollup"]["drivers"] == ["alpha"]
    # `beta` abstained on this panel; the registered heads the operator left out of
    # ML_ENABLED_MODELS are listed as disabled, not silently missing.
    assert "beta" in out["rollup"]["not_scored"]
    assert "beta" not in out["rollup"]["disabled"]
    assert out["demographics"] == {"Age": 44}
    # The MoE pass sits beside the roll-up rather than replacing it: the roll-up says how fast to
    # look, `moe` says which experts ran and which of them placed a finding above routine.
    moe = out["moe"]
    assert moe["schema_version"] == "1.0"
    assert moe["overall_triage"] == "soon"
    assert [c["key"] for c in moe["confirmed_conditions"]] == ["alpha"]
    assert moe["active_experts"] == ["alpha", "beta"]
    assert moe["errored_experts"] == []
    # `beta` abstained from inside its own predict(), so the panel was complete for it: a skip is
    # the gate's verdict ("the report lacked the analyte"), not any head's non-ok status.
    assert moe["skipped_experts"] == {}
    assert out["models"]["alpha"]["confirmation"]["confirmed"] is True
    assert out["models"]["beta"]["confirmation"] == {
        "confirmed": False, "confidence": None, "basis": "not-scored:insufficient_data",
        "triage_level": None, "predicted_class_label": None,
        "escalated_by_measured_value": False}


def test_rollup_never_compares_raw_grades(ml_registry, fake_model, monkeypatch):
    """The pre-registry code did max(dengue_grade, malaria_grade). With the shared vocabulary
    the highest urgency wins and every head at that level is named as a driver."""
    from app.ml.disease_ml_service import disease_ml_service

    # Plan §4.5: dengue/anemia launch in shadow and must not drive the rollup;
    # promote explicitly to test rollup mechanics.
    import app.ml.validation as _V
    import app.ml.registry as _R
    _orig = _V.activation_policy
    monkeypatch.setattr(_V, "activation_policy",
                        lambda k, c=None: {**_orig(k, c), "mode": "active", "advisory_only": False})
    monkeypatch.setattr(_R, "gate_status",
                        lambda k: {"status": "ok", "reason": None, "remediation": None,
                                   "policy": {**_orig(k), "mode": "active", "advisory_only": False}})
    _register(ml_registry, fake_model, monkeypatch,
              dengue={"status": STATUS_OK, "triage_level": "urgent", "predicted_grade": 3},
              ckd={"status": STATUS_OK, "triage_level": "urgent", "grade": "G3b"},
              anemia={"status": STATUS_OK, "triage_level": "routine"})
    roll = disease_ml_service.run_all([PLT])["rollup"]
    assert roll["triage_level"] == "urgent"
    assert roll["drivers"] == ["ckd", "dengue"]
    assert "no comparison of raw grades" in roll["method"]


def test_all_abstaining_is_not_reassuring(ml_registry, fake_model, monkeypatch):
    from app.ml.disease_ml_service import disease_ml_service

    _register(ml_registry, fake_model, monkeypatch,
              alpha={"status": "insufficient_data", "triage_level": None},
              beta={"status": "disabled"})
    roll = disease_ml_service.run_all([PLT])["rollup"]
    assert roll["triage_level"] is None
    assert roll["drivers"] == []
    assert "not a normal result" in roll["method"]
    assert "note" in roll


def test_a_raising_head_becomes_an_error_block_not_a_crash(ml_registry, fake_model, monkeypatch):
    from app.ml.disease_ml_service import disease_ml_service

    head = fake_model(None, raises=ValueError("bad matrix"))
    head.key = "alpha"
    ml_registry.register("alpha", lambda: head)
    monkeypatch.setattr("app.core.config.settings.ML_ENABLED_MODELS", "alpha", raising=False)
    out = disease_ml_service.run_all([PLT])
    assert out["models"]["alpha"]["status"] == "error"
    assert "bad matrix" in out["models"]["alpha"]["reason"]
    assert out["rollup"]["triage_level"] is None


def test_unregistered_enabled_key_reports_disabled(ml_registry, monkeypatch):
    from app.core.config import settings
    from app.ml.disease_ml_service import disease_ml_service

    monkeypatch.setattr(settings, "ML_ENABLED_MODELS", "phantom_head", raising=False)
    out = disease_ml_service.run_all([PLT])
    assert out["models"]["phantom_head"]["status"] == "disabled"


def test_models_left_out_of_the_enabled_list_still_appear(ml_registry, fake_model, monkeypatch):
    """Plan Verification 6: switching a head off is a visible state, not a vanished card.

    The envelope used to contain only the enabled keys, so the frontend had nothing to order
    and a clinician could not tell "not offered by this deployment" from "no result".
    """
    from app.core.config import settings
    from app.ml.disease_ml_service import disease_ml_service

    head = fake_model({"status": STATUS_OK, "triage_level": "urgent", "probability": 0.4})
    head.key = "alpha"
    ml_registry.register("alpha", lambda: head)
    ml_registry.register("beta", lambda: head)
    monkeypatch.setattr(settings, "ML_ENABLED_MODELS", "alpha", raising=False)

    out = disease_ml_service.run_all([PLT])
    assert out["models"]["alpha"]["status"] == STATUS_OK
    assert out["models"]["beta"]["status"] == "disabled"
    assert "ML_ENABLED_MODELS" in out["models"]["beta"]["note"]
    assert "probability" not in out["models"]["beta"], "a disabled head must not imply a score"
    # Every other registered head is off too, which is the point: the envelope describes the
    # whole panel of screens, not only the ones this deployment chose to run.
    assert out["rollup"]["disabled"] == sorted(set(ml_registry.known_models()) - {"alpha"})
    assert out["rollup"]["scored"] == ["alpha"]
    assert "beta" in out["rollup"]["not_scored"], "still counted as not scored"
    # The router reports the same thing in its own vocabulary: an expert switched off never
    # reaches `skipped_experts`, which would blame the panel for an operator's choice.
    assert set(out["moe"]["disabled_experts"]) == set(ml_registry.known_models()) - {"alpha"}
    assert "beta" not in out["moe"]["skipped_experts"]
    assert out["moe"]["active_experts"] == ["alpha"]

    flat = disease_ml_service.run_inference([PLT])
    assert flat["screened_models"] == ["alpha"], "a head that never saw the panel was not screened"


def test_legacy_adapter_path_gets_unconverted_counts(ml_registry, fake_model, monkeypatch):
    """canonical_inputs=False means the head is scored on the per-cumm vector its cohorts used;
    the learned heads get 95.0 x10^9/L from the same report line."""
    from app.ml.disease_ml_service import disease_ml_service

    heads = _register(ml_registry, fake_model, monkeypatch,
                      dengue={"status": STATUS_OK, "triage_level": "routine"},
                      anemia={"status": STATUS_OK, "triage_level": "routine"})
    heads["dengue"].canonical_inputs = False
    heads["anemia"].canonical_inputs = True
    disease_ml_service.run_all([PLT])
    assert heads["dengue"].seen["Platelet Count"] == 95000.0
    assert heads["anemia"].seen["Platelet Count"] == 95.0


def test_caller_demographics_beat_the_header_block(ml_registry, fake_model, monkeypatch):
    from app.ml.disease_ml_service import disease_ml_service

    heads = _register(ml_registry, fake_model, monkeypatch, nafld={"status": STATUS_OK, "triage_level": "soon"})
    disease_ml_service.run_all([PLT], "Age: 30 Years Sex: Female", demographics={"Age": 58})
    assert heads["nafld"].seen["Age"] == 58, "a known patient profile must outrank OCR text"
    assert heads["nafld"].seen["Sex"] == "female"


def test_run_inference_keeps_the_legacy_flat_keys(ml_registry, fake_model, monkeypatch):
    from app.ml.disease_ml_service import disease_ml_service

    # Plan §4.5: dengue/anemia launch in shadow and must not drive the rollup;
    # promote explicitly to test rollup mechanics.
    import app.ml.validation as _V
    import app.ml.registry as _R
    _orig = _V.activation_policy
    monkeypatch.setattr(_V, "activation_policy",
                        lambda k, c=None: {**_orig(k, c), "mode": "active", "advisory_only": False})
    monkeypatch.setattr(_R, "gate_status",
                        lambda k: {"status": "ok", "reason": None, "remediation": None,
                                   "policy": {**_orig(k), "mode": "active", "advisory_only": False}})
    heads = _register(ml_registry, fake_model, monkeypatch,
                      dengue={"status": STATUS_OK, "triage_level": "soon",
                              "legacy": {"predicted_grade": 1, "severity_label": "Dengue warning"}},
                      malaria={"status": STATUS_OK, "triage_level": "routine",
                               "legacy": {"malaria_grade": 0}})
    heads["dengue"].canonical_inputs = False
    heads["malaria"].canonical_inputs = False
    out = disease_ml_service.run_inference([PLT, CREAT])
    assert out["schema_version"] == SCHEMA_VERSION
    assert out["dengue"]["predicted_grade"] == 1, "the cached blob and old frontend read this"
    assert out["models"]["dengue"]["legacy"]["predicted_grade"] == 1
    assert out["screened_models"] == ["dengue", "malaria"]
    # combined_grade is the deprecated alias: it rolls up only the two WHO-grade heads.
    assert out["combined_grade"] == 1
    assert "not on that scale" in out["combined_grade_note"].lower()
    assert "rollup.triage_level" in out["combined_grade_note"]
    # The MoE keys are additive; `overall_risk` keeps its original meaning (the dengue-only
    # sentence the cached blobs and tests/golden pin) so nothing written before the router
    # silently changes text. New readers take `overall_risk_summary`.
    assert "overall_risk" in out and out["moe"]["overall_risk_summary"] is not None
    assert out["confirmed_conditions"] == out["moe"]["confirmed_conditions"]
    assert out["overall_risk_summary"] == out["moe"]["overall_risk_summary"]
    # dengue is `soon`, malaria is `routine`: one confirmed screen, and the routine one is absent
    # from the list rather than appearing as a negative result.
    assert [c["key"] for c in out["confirmed_conditions"]] == ["dengue"]


def test_platelet_trend_uses_prior_reports(ml_registry, fake_model, monkeypatch):
    from app.ml.disease_ml_service import disease_ml_service

    head = fake_model({"status": STATUS_OK, "triage_level": "routine", "legacy": {}})
    head.key = "dengue"
    head.canonical_inputs = False
    ml_registry.register("dengue", lambda: head)
    ml_registry.register("malaria", lambda: head)
    monkeypatch.setattr("app.core.config.settings.ML_ENABLED_MODELS", "dengue,malaria", raising=False)
    prior = [{"Platelet Count": 220000.0}, {"Platelet Count": 180000.0}]
    out = disease_ml_service.run_inference([PLT], previous_reports=prior)
    assert out["platelet_trend"] == "RAPID_DECLINE"


def test_envelope_survives_a_pydantic_round_trip(ml_registry, fake_model, monkeypatch):
    """The API types the block with DiseaseMLResults; a field the schema forgets would otherwise
    disappear between the service and the browser without any test failing."""
    from app.ml.disease_ml_service import disease_ml_service

    # Plan §4.5: dengue/anemia launch in shadow and must not drive the rollup;
    # promote explicitly to test rollup mechanics.
    import app.ml.validation as _V
    import app.ml.registry as _R
    _orig = _V.activation_policy
    monkeypatch.setattr(_V, "activation_policy",
                        lambda k, c=None: {**_orig(k, c), "mode": "active", "advisory_only": False})
    monkeypatch.setattr(_R, "gate_status",
                        lambda k: {"status": "ok", "reason": None, "remediation": None,
                                   "policy": {**_orig(k), "mode": "active", "advisory_only": False}})
    _register(ml_registry, fake_model, monkeypatch, anemia={"status": STATUS_OK, "triage_level": "soon",
                                               "probability": 0.4, "alerts": ["Hct low"],
                                               "feature_units": {"Platelet Count": "10^9/l"},
                                               "missing_features": ["Ferritin"],
                                               "triage_escalation": "Hb 6.9 g/dL"})
    out = disease_ml_service.run_all([PLT])
    env = DiseaseMLResults.from_any(out)
    assert env.models["anemia"].key == "anemia"
    assert env.models["anemia"].triage_escalation == "Hb 6.9 g/dL"
    assert env.models["anemia"].missing_features == ["Ferritin"]
    assert env.rollup.escalated_by_measured_value == ["anemia"]
    assert set(out["models"]["anemia"]) <= set(env.models["anemia"].model_dump())
    # MoE survives the round trip in both places it is published: the summary block and the
    # per-head routing/confirmation the card renders.
    assert env.moe is not None
    assert [c.key for c in env.moe.confirmed_conditions] == ["anemia"]
    assert env.moe.confirmed_conditions[0].basis == "calibrated-probability"
    assert env.moe.overall_risk_summary == out["moe"]["overall_risk_summary"]
    assert env.models["anemia"].confirmation["escalated_by_measured_value"] is True
    assert env.models["anemia"].routing["gate"] == "panel-complete"
    assert set(out["moe"]) <= set(env.model_dump()["moe"])


def test_v1_cached_payload_still_parses():
    env = DiseaseMLResults.from_any({"dengue": {"predicted_grade": 2}, "overall_risk": "High"})
    assert env.is_v2 is False
    assert env.legacy["dengue"]["predicted_grade"] == 2
    assert env.rollup.triage_level is None, "a v1 cache must not look like a scored v2 panel"


def test_demographics_from_patient_is_approximate_and_bounded():
    class _P:
        sex = "F"
        dob_year = 1970

    class _R:
        year = 2026

    assert demographics_from_patient(_P(), _R()) == {"Sex": "female", "Age": 56}
    assert demographics_from_patient(None) == {}

    class _NoDob:
        sex = "Male"
        dob_year = None

    assert demographics_from_patient(_NoDob(), _R()) == {"Sex": "male"}

    class _Impossible:
        sex = "declined"
        dob_year = 1850

    assert demographics_from_patient(_Impossible(), _R()) == {}


def test_thin_panel_abstains_on_every_head():
    """Real integration over the trained heads: a lone creatinine cannot screen for anything."""
    from app.ml.disease_ml_service import disease_ml_service

    out = disease_ml_service.run_inference([CREAT])
    scored = [k for k, b in out["models"].items() if b.get("status") == STATUS_OK]
    assert set(scored) <= {"ckd_stage", "ckd_kfre"}, scored
    for key, block in out["models"].items():
        if key in {"dengue", "malaria"}:
            continue  # they impute their own gaps, which is what their cohorts trained on
        assert "missing_required" in block or key in scored, key

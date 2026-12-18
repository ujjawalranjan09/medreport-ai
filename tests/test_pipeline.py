import pytest
import os
import sys

# Add backend to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from app.services.deid_service import DeIdentificationService
from app.services.ner_service import ClinicalNERService
from app.services.risk_service import RiskScoringService
from app.services.audit_service import AuditLogService
from app.services.fhir_service import FHIRExportService
from app.core.database import SessionLocal
from app.models.entities import AuditLog
from app.core.security import verify_password, get_password_hash, create_access_token, decode_access_token
from app.core.encryption import encrypt_file_data, decrypt_file_data

def test_phi_deidentification_dpdp():
    deid = DeIdentificationService()
    sample_text = (
        "Patient Name: Ramesh Kumar Sharma, DOB: 14/05/1968, "
        "Aadhaar: 2345 6789 0123, Phone: +919876543210. Fasting Blood Sugar: 180 mg/dL."
    )
    sanitized, vault = deid.deidentify(sample_text)
    assert "2345 6789 0123" not in sanitized
    assert "+919****3210" not in sanitized
    assert "14/05/1968" not in sanitized
    assert "Ramesh Kumar Sharma" not in sanitized
    assert "180 mg/dL" in sanitized
    assert len(vault) >= 2

def test_aes256_storage_encryption():
    raw_payload = b"Sample Medical Lab PDF Binary Content"
    encrypted = encrypt_file_data(raw_payload)
    assert encrypted != raw_payload
    decrypted = decrypt_file_data(encrypted)
    assert decrypted == raw_payload

def test_clinical_ner_and_terminology():
    ner = ClinicalNERService()
    clinical_note = "Hemoglobin 8.2 g/dL, Serum Creatinine 4.6 mg/dL, Fasting Blood Sugar 188 mg/dL. Suspected CKD and Diabetes."
    entities = ner.extract_entities(clinical_note)
    
    param_names = [e["parameter_name"] for e in entities]
    assert "Hemoglobin" in param_names
    assert "Serum Creatinine" in param_names
    assert "Fasting Blood Sugar" in param_names
    
    # Check flags and ontology normalization
    for e in entities:
        if e["parameter_name"] == "Serum Creatinine":
            assert e["numeric_value"] == 4.6
            assert e["flag"] == "CRITICAL_HIGH"
            assert e["icd10_code"] == "N18.9"

def test_deterministic_risk_and_critical_alerts():
    """Renamed per plan Task 4: no hybrid blend, no SHAP. Units are required —
    a unitless value is not_evaluated, never magnitude-guessed."""
    import copy
    from app.ml import critical_values as cv
    risk = RiskScoringService()
    table = copy.deepcopy(cv.load_table())
    table.update(status="approved", approved_by="lab-director", approved_at="2026-01-01")
    risk = RiskScoringService(table=table)
    mock_entities = [
        {"entity_type": "LAB_PARAMETER", "parameter_name": "Serum Potassium", "numeric_value": 6.8, "unit": "mEq/L"},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "Serum Creatinine", "numeric_value": 4.6, "unit": "mg/dL"},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "Fasting Blood Sugar", "numeric_value": 188.0, "unit": "mg/dL"}
    ]
    res = risk.calculate_hybrid_risk(mock_entities)
    assert res["risk_tier"] == "Critical"
    assert res["composite_score"] >= 76.0
    assert res["xgb_score"] is None
    assert res["shap_explanations"] == []
    assert len(res["critical_alerts"]) >= 1
    # unitless values are not_evaluated (plan §4.2), never guessed
    unitless = risk.calculate_hybrid_risk(
        [{"entity_type": "LAB_PARAMETER", "parameter_name": "Serum Potassium", "numeric_value": 6.8}])
    assert unitless["flags"] == [] and unitless["critical_alerts"] == []


def test_fhir_r4_export():
    bundle = FHIRExportService.generate_diagnostic_report_bundle(
        report_id="test-rep-001",
        patient_id="pat-001",
        patient_name="Ramesh Kumar",
        patient_gender="male",
        dob_year=1968,
        entities=[
            {"entity_type": "LAB_PARAMETER", "parameter_name": "Hemoglobin", "numeric_value": 8.2, "unit": "g/dL", "reference_low": 12.0, "reference_high": 17.5, "flag": "LOW", "snomed_rxnorm": "718-7"}
        ],
        risk_summary={"composite_score": 85.0, "risk_tier": "Critical", "rule_score": 90.0, "xgb_score": 80.0}
    )
    assert bundle["resourceType"] == "Bundle"
    assert len(bundle["entry"]) >= 3
    assert bundle["entry"][0]["resource"]["resourceType"] == "Patient"
    assert bundle["entry"][1]["resource"]["resourceType"] == "Observation"
    assert bundle["entry"][2]["resource"]["resourceType"] == "DiagnosticReport"


def test_fhir_observation_code_is_loinc_not_snomed():
    """The serializer used to write the SNOMED/RxNorm column into a coding whose system claimed
    http://loinc.org. Codes now come from the shared feature schema, and an analyte with no
    declared LOINC gets a text-only coding rather than somebody else's number."""
    bundle = FHIRExportService.generate_diagnostic_report_bundle(
        report_id="r2", patient_id="p2", patient_name="A", patient_gender="female", dob_year=1980,
        entities=[
            {"entity_type": "LAB_PARAMETER", "parameter_name": "Platelets", "numeric_value": 95000,
             "unit": "/uL", "reference_low": 150000, "reference_high": 400000, "flag": "LOW",
             "snomed_rxnorm": "429709005"},
            {"entity_type": "LAB_PARAMETER", "parameter_name": "Some Novel Assay",
             "numeric_value": 3.0, "unit": "x", "reference_low": None, "reference_high": None,
             "flag": "NORMAL", "snomed_rxnorm": None},
        ],
        risk_summary={"composite_score": 10, "risk_tier": "Low", "rule_score": 5, "xgb_score": 5},
    )
    obs = [e["resource"] for e in bundle["entry"] if e["resource"]["resourceType"] == "Observation"]
    hematology = next(o for o in obs if o["code"]["text"] == "Platelets")
    assert hematology["code"]["coding"][0]["code"] == "777-3"
    assert hematology["code"]["coding"][0]["code"] != "429709005"
    novel = next(o for o in obs if o["code"]["text"] == "Some Novel Assay")
    assert novel["code"]["coding"][0]["system"] != "http://loinc.org"


def test_fhir_emits_one_risk_assessment_per_scored_model():
    """A single blended score would repeat the max(dengue_grade, malaria_grade) error inside the
    export. Abstentions are absent, not low-risk."""
    bundle = FHIRExportService.generate_diagnostic_report_bundle(
        report_id="r3", patient_id="p3", patient_name="A", patient_gender="male", dob_year=1970,
        entities=[{"entity_type": "LAB_PARAMETER", "parameter_name": "Serum Creatinine",
                   "numeric_value": 2.3, "unit": "mg/dL", "reference_low": 0.7,
                   "reference_high": 1.3, "flag": "HIGH", "snomed_rxnorm": None}],
        risk_summary={
            "composite_score": 70, "risk_tier": "High", "rule_score": 60, "xgb_score": 65,
            "disease_ml": {
                "schema_version": "2.0",
                "models": {
                    "ckd_stage": {"status": "ok", "triage_level": "urgent", "probability": None,
                                  "predicted_class": "high", "model_version": "CKD-EPI 2021",
                                  "label": "CKD stage (KDIGO)", "feature_units": {"Serum Creatinine": "mg/dl"},
                                  "model_card_url": "/ml/cards/ckd_stage"},
                    "anemia": {"status": "insufficient_data", "triage_level": None,
                               "missing_required": ["MCV"]},
                },
                "rollup": {"triage_level": "urgent", "drivers": ["ckd_stage"], "schema_version": "2.0",
                           "method": "max over the shared urgency vocabulary"},
            },
        },
    )
    assessments = {e["resource"]["id"]: e["resource"] for e in bundle["entry"]
                   if e["resource"]["resourceType"] == "RiskAssessment"}
    assert set(assessments) == {"ra-ckd_stage", "ra-overall"}
    ckd = assessments["ra-ckd_stage"]
    assert ckd["prediction"][0]["qualitativeRisk"]["coding"][0]["code"] == "urgent"
    assert "probabilityDecimal" not in ckd["prediction"][0], "an equation has no probability to export"
    assert ckd["method"]["text"] == "CKD-EPI 2021"
    assert len(ckd["basis"]) == 1, "the assessment should cite the creatinine Observation"
    report = next(e["resource"] for e in bundle["entry"]
                  if e["resource"]["resourceType"] == "DiagnosticReport")
    assert report["hasMember"] == [{"reference": "urn:uuid:ra-overall"}]


def test_fhir_bundle_without_disease_ml_has_no_risk_assessment():
    """A report scored before the registry exports the measurements it has, and nothing invented."""
    bundle = FHIRExportService.generate_diagnostic_report_bundle(
        report_id="r4", patient_id="p4", patient_name="A", patient_gender="male", dob_year=1970,
        entities=[], risk_summary={"composite_score": 1, "risk_tier": "Low", "rule_score": 1,
                                   "xgb_score": 0})
    assert [e for e in bundle["entry"]
            if e["resource"]["resourceType"] == "RiskAssessment"] == []

def test_cryptographic_audit_hash_chain():
    """Seals two entries of its own and verifies the chain.

    It used to assert `total_records >= 1` against whatever rows earlier tests happened to write,
    which passed only in whole-suite order and failed the moment this file ran alone.
    """
    db = SessionLocal()
    try:
        before = AuditLogService.verify_integrity(db)["total_records"]
        for seq in (1, 2):
            AuditLogService.log_event(db, action_type="TEST_CHAIN", resource_ref=f"test:chain:{seq}",
                                      actor_id="pytest", details={"seq": seq})
        verify = AuditLogService.verify_integrity(db)
        assert verify["is_valid"] is True
        assert verify["total_records"] >= before + 2
        # Each new record's prev_hash must be the previous record's record_hash.
        rows = db.query(AuditLog).order_by(AuditLog.timestamp.asc(), AuditLog.log_id.asc()).all()
        sealed = [r for r in rows if r.resource_ref.startswith("test:chain:")]
        assert len(sealed) == 2
        assert sealed[1].prev_hash == sealed[0].record_hash
        assert sealed[0].record_hash != sealed[1].record_hash
    finally:
        db.close()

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
    assert "+919876543210" not in sanitized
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

def test_hybrid_risk_scoring_and_shap():
    risk = RiskScoringService()
    mock_entities = [
        {"entity_type": "LAB_PARAMETER", "parameter_name": "Serum Potassium", "numeric_value": 6.8},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "Serum Creatinine", "numeric_value": 4.6},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "Fasting Blood Sugar", "numeric_value": 188.0}
    ]
    res = risk.calculate_hybrid_risk(mock_entities)
    assert res["risk_tier"] == "Critical"
    assert res["composite_score"] >= 76.0
    assert len(res["shap_explanations"]) > 0
    assert len(res["critical_alerts"]) >= 1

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

def test_cryptographic_audit_hash_chain():
    db = SessionLocal()
    try:
        verify = AuditLogService.verify_integrity(db)
        assert verify["is_valid"] is True
        assert verify["total_records"] >= 1
    finally:
        db.close()

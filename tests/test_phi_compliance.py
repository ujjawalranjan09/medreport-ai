import os
import uuid
import pytest

from app.services.deid_service import DeIdentificationService


@pytest.fixture
def deid():
    return DeIdentificationService()


def test_redacts_direct_identifiers_but_preserves_lab_values(deid):
    text = (
        "Patient Name: Ramesh Kumar Sharma\n"
        "DOB: 14/05/1968\n"
        "Phone: +91 98765 43210\n"
        "Email: ramesh@example.com\n"
        "MRN: HSP/2026/00123\n"
        "Address: 12 MG Road\nPIN: 560001\n"
        "Platelet Count: 250000 /uL\n"
        "Hemoglobin: 13.5 g/dL"
    )
    clean, vault = deid.deidentify(text)

    for leaked in (
        "Ramesh Kumar Sharma", "14/05/1968", "98765 43210",
        "ramesh@example.com", "HSP/2026/00123", "12 MG Road",
        "560001",
    ):
        assert leaked not in clean
    assert "250000 /uL" in clean
    assert "13.5 g/dL" in clean
    assert len(vault) >= 6
    assert all(token.startswith("[PHI_") for token in vault)


def test_name_at_end_of_line_is_redacted(deid):
    clean, _ = deid.deidentify("Name: Sita Devi\nHemoglobin 12.1 g/dL")
    assert "Sita Devi" not in clean
    assert "Hemoglobin 12.1 g/dL" in clean


def test_bare_six_digit_lab_value_is_not_a_pincode(deid):
    clean, vault = deid.deidentify("Platelet Count 250000 /uL")
    assert "250000" in clean
    assert vault == {}


def test_labelled_pincode_is_redacted(deid):
    clean, _ = deid.deidentify("Address: 12 MG Road\nPIN: 560001")
    assert "560001" not in clean
    assert "12 MG Road" not in clean


def test_residual_categories_detects_unredacted_phi(deid):
    assert deid.residual_categories("Patient Name: Ramesh Kumar") == ["PATIENT_NAME"]
    assert deid.residual_categories("Hemoglobin 13.5 g/dL") == []


def test_reidentify_uses_vault_tokens(deid):
    clean, vault = deid.deidentify("Patient Name: Ramesh Kumar")
    assert deid.reidentify(clean, vault) == "Patient Name: Ramesh Kumar"


def test_external_llm_disabled_by_default(monkeypatch):
    from app.core.config import settings
    from app.services.phi_gateway import ExternalLLMBlocked, require_external_text_allowed

    monkeypatch.setattr(settings, "EXTERNAL_LLM_MODE", "disabled")
    with pytest.raises(ExternalLLMBlocked):
        require_external_text_allowed("Hemoglobin 13.5 g/dL")


def test_redacted_mode_allows_clean_text_and_blocks_residual_phi(monkeypatch):
    from app.core.config import settings
    from app.services.phi_gateway import ExternalLLMBlocked, require_external_text_allowed

    monkeypatch.setattr(settings, "EXTERNAL_LLM_MODE", "redacted_text")
    assert require_external_text_allowed("Hemoglobin 13.5 g/dL") == "Hemoglobin 13.5 g/dL"
    with pytest.raises(ExternalLLMBlocked) as exc:
        require_external_text_allowed("Patient Name: Ramesh Kumar")
    assert "Ramesh" not in str(exc.value)
    assert "PATIENT_NAME" in str(exc.value)


def test_unknown_external_mode_fails_closed(monkeypatch):
    from app.core.config import settings
    from app.services.phi_gateway import ExternalLLMBlocked, require_external_text_allowed

    monkeypatch.setattr(settings, "EXTERNAL_LLM_MODE", "send_everything")
    with pytest.raises(ExternalLLMBlocked):
        require_external_text_allowed("Hemoglobin 13.5")


def test_gemini_source_has_no_raw_multimodal_transport():
    from pathlib import Path

    source = Path("backend/app/services/gemini_service.py").read_text(encoding="utf-8")
    assert "Part.from_bytes" not in source
    assert "Part.from_uri" not in source
    assert "files.upload" not in source
    assert "_attach_multimodal" not in source


def test_gemini_rejects_raw_file_path(tmp_path):
    from app.services.gemini_service import GeminiService

    path = tmp_path / "report.pdf"
    path.write_bytes(b"%PDF-1.7 secret")
    with pytest.raises(ValueError, match="Raw document"):
        GeminiService().extract_lab_parameters_from_document(
            file_path=str(path), ocr_text="Hemoglobin 13.5"
        )


def test_disabled_mode_never_calls_gemini(monkeypatch):
    from app.core.config import settings
    from app.services.gemini_service import GeminiService

    monkeypatch.setattr(settings, "EXTERNAL_LLM_MODE", "disabled")
    service = GeminiService()

    class ExplodingClient:
        class models:
            @staticmethod
            def generate_content(**kwargs):
                raise AssertionError("external call attempted")

    service._client = ExplodingClient()
    assert service.extract_lab_parameters_from_document(ocr_text="Hemoglobin 13.5") == []
    result = service.generate_clinical_insights(
        extracted_text="Hemoglobin 13.5", entities=[], risk_summary={}
    )
    assert result["model"] == "Clinical Rules Fallback Engine"


def test_clinical_insights_do_not_send_deidentified_free_text(monkeypatch):
    from app.core.config import settings
    from app.services.gemini_service import GeminiService

    monkeypatch.setattr(settings, "EXTERNAL_LLM_MODE", "redacted_text")
    service = GeminiService()

    class FakeResponse:
        text = '{"clinical_summary":"ok","key_abnormalities":[],"disease_probabilities":[],"potential_conditions":[],"patient_friendly_explanation":"ok","recommended_next_steps":[],"urgency_level":"Routine"}'

    class FakeModels:
        def __init__(self):
            self.calls = []

        def generate_content(self, **kwargs):
            self.calls.append(kwargs)
            return FakeResponse()

    class FakeClient:
        def __init__(self):
            self.models = FakeModels()

    fake = FakeClient()
    service._client = fake
    service.generate_clinical_insights(
        extracted_text="Patient Name: Ramesh Kumar",
        entities=[{"parameter_name": "Hemoglobin", "numeric_value": 13.5, "unit": "g/dL", "flag": "NORMAL"}],
        risk_summary={"composite_score": 10, "risk_tier": "Low"},
    )
    prompt = fake.models.calls[0]["contents"][0]
    assert "Ramesh" not in prompt

def _seed_pipeline_report(db, tmp_path):
    from app.core.encryption import encrypt_file_data
    from app.models.entities import AnalysisJob, LabReport, Patient, User

    suffix = uuid.uuid4().hex[:10]
    report_id = f"phi-{suffix}"
    user = User(
        full_name="Pipeline Tester",
        email=f"pipeline-{suffix}@example.test",
        password_hash="x",
        role="doctor",
    )
    db.add(user)
    db.flush()
    patient = Patient(user_id=user.user_id, hospital_mrn=f"MRN-PIPE-{suffix}", sex="F")
    db.add(patient)
    db.flush()
    enc_path = tmp_path / f"{report_id}.enc"
    enc_path.write_bytes(
        encrypt_file_data(b"Patient Name: Ramesh Kumar\nHemoglobin 13.5 g/dL")
    )
    report = LabReport(
        report_id=report_id,
        patient_id=patient.patient_id,
        uploaded_by=user.user_id,
        file_uri=str(enc_path),
        original_filename="report.txt",
        ocr_lang="eng",
        status="QUEUED",
    )
    db.add(report)
    db.add(AnalysisJob(report_id=report_id))
    db.commit()
    return report_id, str(enc_path)


def _patch_pipeline_for_phi_test(monkeypatch, worker):
    monkeypatch.setattr(worker.ocr_service, "extract_text_from_file", lambda *a, **k: {
        "text": "Patient Name: Ramesh Kumar\nHemoglobin 13.5 g/dL",
        "confidence": 96.0,
        "page_count": 1,
        "page_confidences": [96.0],
        "extractor_mode": "plain_text",
        "is_flagged": False,
        "qc_reason": None,
    })
    monkeypatch.setattr(worker.ner_service, "extract_entities", lambda text: [{
        "entity_type": "LAB_PARAMETER",
        "parameter_name": "Hemoglobin",
        "raw_value": "13.5",
        "numeric_value": 13.5,
        "unit": "g/dL",
        "reference_low": 12.0,
        "reference_high": 17.5,
        "flag": "NORMAL",
        "confidence": 0.96,
        "char_offset_start": 0,
        "char_offset_end": 10,
        "icd10_code": None,
        "snomed_rxnorm": "718-7",
    }])
    monkeypatch.setattr(worker.risk_service, "calculate_hybrid_risk", lambda entities: {
        "rule_score": 5.0,
        "xgb_score": 5.0,
        "composite_score": 5.0,
        "risk_tier": "Low",
        "rule_triggers": [],
        "shap_explanations": [],
        "critical_alerts": [],
    })
    monkeypatch.setattr(worker.disease_ml_service, "run_inference", lambda **kwargs: {
        "schema_version": "2.0",
        "models": {},
        "rollup": {"triage_level": "routine", "drivers": []},
        "dengue": None,
        "malaria": None,
    })
    monkeypatch.setattr(
        worker.gemini_service,
        "generate_clinical_insights",
        lambda **kwargs: {"success": False},
    )


def test_pipeline_persists_vault_before_text_only_gemini(monkeypatch, tmp_path):
    import app.services.pipeline_worker as worker
    from app.core.database import SessionLocal
    from app.models.entities import PHITokenVault

    db = SessionLocal()
    try:
        report_id, enc_path = _seed_pipeline_report(db, tmp_path)
    finally:
        db.close()

    events = []
    real_store = worker.phi_vault_service.store

    def recording_store(*args, **kwargs):
        events.append("vault")
        return real_store(*args, **kwargs)

    monkeypatch.setattr(worker.phi_vault_service, "store", recording_store)
    _patch_pipeline_for_phi_test(monkeypatch, worker)

    def fake_extract(**kwargs):
        events.append("gemini")
        assert "file_path" not in kwargs or kwargs["file_path"] is None
        assert "Ramesh Kumar" not in kwargs["ocr_text"]
        assert "[PHI_PATIENT_NAME_" in kwargs["ocr_text"]
        return []

    monkeypatch.setattr(
        worker.gemini_service, "extract_lab_parameters_from_document", fake_extract
    )

    result = worker.process_report_pipeline(report_id)
    assert result["success"] is True, result
    assert events[:2] == ["vault", "gemini"]

    db = SessionLocal()
    try:
        row = db.query(PHITokenVault).filter_by(report_id=report_id).one()
        assert row.token_count >= 1
        assert b"Ramesh Kumar" not in bytes(row.ciphertext)
    finally:
        db.close()
    assert not os.path.exists(f"{enc_path}.txt")


def test_pipeline_vault_failure_blocks_external_llm(monkeypatch, tmp_path):
    import app.services.pipeline_worker as worker
    from app.core.database import SessionLocal

    db = SessionLocal()
    try:
        report_id, enc_path = _seed_pipeline_report(db, tmp_path)
    finally:
        db.close()

    _patch_pipeline_for_phi_test(monkeypatch, worker)

    def fail_store(*args, **kwargs):
        raise RuntimeError("vault down")

    monkeypatch.setattr(worker.phi_vault_service, "store", fail_store)
    called = []
    monkeypatch.setattr(
        worker.gemini_service,
        "extract_lab_parameters_from_document",
        lambda **kwargs: called.append(kwargs),
    )

    result = worker.process_report_pipeline(report_id)
    assert result["success"] is False
    assert "vault down" in result["error"]
    assert called == []
    assert not os.path.exists(f"{enc_path}.txt")

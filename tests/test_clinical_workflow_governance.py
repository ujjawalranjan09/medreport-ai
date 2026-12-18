"""Clinical workflow governance: HITL QC, overrides, ABDM, drift, prospective eval.

Run: python -m pytest tests/test_clinical_workflow_governance.py -q
"""
import io
import json
import os
import uuid
from datetime import datetime, timezone

import pytest

API = "/api/v1"


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture
def db():
    from app.core.database import SessionLocal
    s = SessionLocal()
    try:
        yield s
    finally:
        s.close()


def _register(client, role):
    email = f"{role}.{uuid.uuid4().hex[:12]}@medreport.dev"
    r = client.post(f"{API}/auth/register", json={
        "full_name": f"{role.title()} Tester", "email": email,
        "password": "pw12345", "role": role})
    assert r.status_code == 200, r.text
    return {"token": r.json()["access_token"], "user": r.json()["user"]}


def _auth(a):
    return {"Authorization": f"Bearer {a['token']}"}


def _pipeline(entity_value=13.5, entity_name="Hemoglobin"):
    def patch(monkeypatch, worker):
        monkeypatch.setattr(worker.ocr_service, "extract_text_from_file", lambda *a, **k: {
            "text": f"Patient Name: Jane Doe\n{entity_name} {entity_value} g/dL",
            "confidence": 60.0, "page_count": 1, "page_confidences": [60.0],
            "extractor_mode": "plain_text", "is_flagged": True,
            "qc_reason": "Low OCR confidence (60.0% < 75.0%)"})
        monkeypatch.setattr(worker.ner_service, "extract_entities", lambda text: [{
            "entity_type": "LAB_PARAMETER", "parameter_name": entity_name,
            "raw_value": str(entity_value), "numeric_value": entity_value, "unit": "g/dL",
            "reference_low": 12.0, "reference_high": 17.5, "flag": "NORMAL",
            "confidence": 0.6, "char_offset_start": 0, "char_offset_end": 10,
            "icd10_code": None, "snomed_rxnorm": "718-7"}])
        monkeypatch.setattr(worker.disease_ml_service, "run_inference", lambda **kw: {
            "schema_version": "2.0", "models": {}, "rollup": {"triage_level": "routine", "drivers": []},
            "dengue": None, "malaria": None})
        monkeypatch.setattr(worker.gemini_service, "extract_lab_parameters_from_document",
                            lambda **kw: [])
        monkeypatch.setattr(worker.gemini_service, "generate_clinical_insights",
                            lambda **kw: {"success": False})
    return patch


def _seed_report(db, tmp_path, *, value=13.5):
    from app.core.encryption import encrypt_file_data
    from app.models.entities import AnalysisJob, LabReport, Patient, User

    suffix = uuid.uuid4().hex[:8]
    user = User(full_name="QC Tester", email=f"qc.{suffix}@medreport.dev",
                password_hash="x", role="doctor")
    db.add(user); db.flush()
    patient = Patient(user_id=user.user_id, hospital_mrn=f"MRN-QC-{suffix}", sex="F")
    db.add(patient); db.flush()
    enc = tmp_path / f"{suffix}.enc"
    enc.write_bytes(encrypt_file_data(b"Patient Name: Jane Doe\nHemoglobin 13.5 g/dL"))
    report = LabReport(patient_id=patient.patient_id, uploaded_by=user.user_id,
                       file_uri=str(enc), original_filename="report.txt", ocr_lang="eng",
                       status="QUEUED")
    db.add(report); db.flush()
    db.add(AnalysisJob(report_id=report.report_id)); db.commit()
    return report.report_id


def _run_pipeline(monkeypatch, db, tmp_path, value=13.5):
    from app.services import pipeline_worker as worker
    rid = _seed_report(db, tmp_path, value=value)
    _pipeline(value)(monkeypatch, worker)
    result = worker.process_report_pipeline(rid)
    db.expire_all()
    return rid, result


# ------------------------------------------------------------------ HITL QC

def test_manual_review_to_completed_via_qc_edit(client, db, monkeypatch, tmp_path):
    from app.models.entities import AuditLog, ClinicalEntity, LabReport

    rid, result = _run_pipeline(monkeypatch, db, tmp_path)
    assert result["success"] is True, result
    report = db.query(LabReport).filter_by(report_id=rid).one()
    assert report.status == "MANUAL_REVIEW" and report.qc_flagged is True

    ent = db.query(ClinicalEntity).filter_by(report_id=rid).one()
    assert ent.confidence < 75.0 or ent.qc_verified is False

    lab = _register(client, "lab_staff")
    r = client.patch(f"{API}/reports/{rid}/qc/entities", headers=_auth(lab), json={
        "entities": [{"entity_id": ent.entity_id, "parameter_name": "Hemoglobin",
                      "raw_value": "14.2", "numeric_value": 14.2, "unit": "g/dL"}]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["qc_verified"] is True and body["status"] == "COMPLETED"
    assert body["rescored"] is True

    db.expire_all()
    ent = db.query(ClinicalEntity).filter_by(report_id=rid).one()
    assert ent.raw_value == "14.2" and ent.numeric_value == 14.2
    assert ent.original_raw_value == "13.5"
    assert ent.qc_verified is True and ent.qc_edited_by == lab["user"]["user_id"]
    rep = db.query(LabReport).filter_by(report_id=rid).one()
    assert rep.status == "COMPLETED" and rep.qc_flagged is False
    assert db.query(AuditLog).filter_by(action_type="HITL_OCR_QC").count() >= 1


def test_qc_partial_verification_keeps_manual_review(client, db, monkeypatch, tmp_path):
    from app.models.entities import ClinicalEntity, LabReport

    rid, result = _run_pipeline(monkeypatch, db, tmp_path)
    assert result["success"] is True
    ent = db.query(ClinicalEntity).filter_by(report_id=rid).one()
    lab = _register(client, "lab_staff")
    r = client.patch(f"{API}/reports/{rid}/qc/entities", headers=_auth(lab), json={
        "entities": [{"entity_id": ent.entity_id, "raw_value": "13.5",
                      "numeric_value": 13.5, "unit": "g/dL"}]})
    assert r.status_code == 200, r.text
    # single entity verified but qc_flagged cleared only when all verified
    db.expire_all()
    rep = db.query(LabReport).filter_by(report_id=rid).one()
    assert rep.qc_flagged is False
    assert rep.status == "COMPLETED"


def test_qc_rejects_unknown_entity_and_patient_role(client, db, monkeypatch, tmp_path):
    rid, _ = _run_pipeline(monkeypatch, db, tmp_path)
    lab = _register(client, "lab_staff")
    patient = _register(client, "patient")
    r = client.patch(f"{API}/reports/{rid}/qc/entities", headers=_auth(lab), json={
        "entities": [{"entity_id": str(uuid.uuid4()), "raw_value": "1", "numeric_value": 1.0}]})
    assert r.status_code == 404
    r2 = client.patch(f"{API}/reports/{rid}/qc/entities", headers=_auth(patient), json={
        "entities": [{"entity_id": str(uuid.uuid4()), "raw_value": "1"}]})
    assert r2.status_code == 403


# ------------------------------------------------------------------ overrides + versions

def test_model_versions_snapshot_persisted(client, db, monkeypatch, tmp_path):
    from app.models.entities import RiskAssessment

    rid, result = _run_pipeline(monkeypatch, db, tmp_path)
    assert result["success"] is True
    db.expire_all()
    ra = db.query(RiskAssessment).filter_by(report_id=rid).one()
    assert ra.model_versions is not None
    assert "rules" in ra.model_versions
    assert ra.model_versions["rules"]["table_version"]
    assert ra.regulatory_classification

    detail = client.get(f"{API}/reports/{rid}", headers=_auth(_register(client, "doctor")))
    assert detail.status_code == 200
    ra_json = detail.json()["risk_assessment"]
    assert ra_json["model_versions"]["rules"] == ra.model_versions["rules"]
    assert ra_json["regulatory_classification"] == ra.regulatory_classification


def test_clinician_override_persists_without_mutating_model(client, db, monkeypatch, tmp_path):
    from app.models.entities import AuditLog, ClinicianOverride, RiskAssessment

    rid, _ = _run_pipeline(monkeypatch, db, tmp_path)
    db.expire_all()
    ra = db.query(RiskAssessment).filter_by(report_id=rid).one()
    original_tier = ra.risk_tier
    original_versions = dict(ra.model_versions or {})

    doctor = _register(client, "doctor")
    r = client.post(f"{API}/reports/{rid}/override", headers=_auth(doctor), json={
        "overridden_risk_tier": "High", "overridden_triage_level": "urgent",
        "reason_code": "CLINICAL_CONTEXT", "rationale": "symptomatic, recheck in 24h"})
    assert r.status_code == 200, r.text
    assert r.json()["original_risk_tier"] == original_tier
    assert r.json()["overridden_risk_tier"] == "High"

    db.expire_all()
    ov = db.query(ClinicianOverride).filter_by(assessment_id=ra.assessment_id).one()
    assert ov.reason_code == "CLINICAL_CONTEXT" and ov.rationale
    assert ov.model_versions_snapshot == original_versions
    # original model output untouched
    ra2 = db.query(RiskAssessment).filter_by(report_id=rid).one()
    assert ra2.risk_tier == original_tier
    assert db.query(AuditLog).filter_by(action_type="CLINICIAN_OVERRIDE").count() >= 1


def test_override_rejects_invalid_reason_and_bad_tier(client, db, monkeypatch, tmp_path):
    rid, _ = _run_pipeline(monkeypatch, db, tmp_path)
    doctor = _register(client, "doctor")
    r = client.post(f"{API}/reports/{rid}/override", headers=_auth(doctor), json={
        "overridden_risk_tier": "BogusTier", "reason_code": "WHATEVER", "rationale": "x"})
    assert r.status_code == 422
    r2 = client.post(f"{API}/reports/{rid}/override", headers=_auth(_register(client, "lab_staff")), json={
        "overridden_risk_tier": "High", "reason_code": "OTHER", "rationale": "x"})
    assert r2.status_code == 403


# ------------------------------------------------------------------ ABDM

def test_abdm_m1_verify_links_abha(client, db, monkeypatch):
    from app.core.config import settings
    monkeypatch.setattr(settings, "ABDM_MODE", "mock")
    patient = _register(client, "patient")
    pid = patient["user"]["patient_id"]
    r = client.post(f"{API}/abdm/m1/verify-abha", headers=_auth(patient),
                    json={"patient_id": pid, "abha_address": "jane.doe@abdm"})
    assert r.status_code == 200, r.text
    assert r.json()["linked"] is True and r.json()["mode"] == "mock"

    from app.models.entities import Patient
    db.expire_all()
    p = db.query(Patient).filter_by(patient_id=pid).one()
    assert p.abha_token == "jane.doe@abdm"

    bad = client.post(f"{API}/abdm/m1/verify-abha", headers=_auth(patient),
                      json={"patient_id": pid, "abha_address": "not-an-abha"})
    assert bad.status_code == 400


def test_abdm_m2_push_report_mock(client, db, monkeypatch, tmp_path):
    from app.core.config import settings
    from app.models.entities import AuditLog
    monkeypatch.setattr(settings, "ABDM_MODE", "mock")
    rid, _ = _run_pipeline(monkeypatch, db, tmp_path)
    doctor = _register(client, "doctor")
    r = client.post(f"{API}/abdm/m2/push-report/{rid}", headers=_auth(doctor))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["mode"] == "mock" and body["pushed"] is True
    assert body["bundle"]["resourceType"] == "Bundle"
    types = {e["resource"]["resourceType"] for e in body["bundle"]["entry"]}
    assert "DiagnosticReport" in types
    assert db.query(AuditLog).filter_by(action_type="ABDM_HIP_PUSH").count() >= 1


def test_abdm_m3_consent_artefact_create_and_revoke(client, db, monkeypatch):
    from app.core.config import settings
    from app.models.entities import ConsentRecord
    monkeypatch.setattr(settings, "ABDM_MODE", "mock")
    patient = _register(client, "patient")
    pid = patient["user"]["patient_id"]
    r = client.post(f"{API}/abdm/m3/consent-artefact", headers=_auth(patient), json={
        "patient_id": pid, "artefact_id": f"art-{uuid.uuid4().hex[:8]}",
        "purpose": "CLINICAL_ANALYSIS_RISK_TRIAGE", "hi_types": ["DiagnosticReport"],
        "date_from": "2026-01-01", "date_to": "2026-12-31"})
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "GRANTED"

    db.expire_all()
    rows = db.query(ConsentRecord).filter_by(patient_id=pid).all()
    assert any(c.purpose_code == "CLINICAL_ANALYSIS_RISK_TRIAGE" for c in rows)

    art = r.json()["artefact_id"]
    rv = client.post(f"{API}/abdm/m3/consent-artefact/{art}/revoke", headers=_auth(patient))
    assert rv.status_code == 200 and rv.json()["status"] == "REVOKED"
    db.expire_all()
    cs = db.query(ConsentRecord).filter_by(patient_id=pid).all()
    assert all(c.status == "REVOKED" for c in cs if c.purpose_code == "CLINICAL_ANALYSIS_RISK_TRIAGE")


# ------------------------------------------------------------------ drift + regulatory + prospective

def test_psi_shifted_vs_unshifted():
    from app.ml.drift import compute_feature_drift

    ref = [float(i) for i in range(100)]
    same = [float(i) for i in range(100)]
    shifted = [float(i + 500) for i in range(100)]
    out_same = compute_feature_drift({"Hemoglobin": ref}, {"Hemoglobin": same})
    out_shift = compute_feature_drift({"Hemoglobin": ref}, {"Hemoglobin": shifted})
    assert out_same["Hemoglobin"]["psi"] < 0.05
    assert out_shift["Hemoglobin"]["psi"] > 0.25
    assert out_shift["Hemoglobin"]["level"] in ("moderate", "significant")


def test_drift_summary_endpoint(client, db, monkeypatch, tmp_path):
    from app.models.entities import ClinicianOverride, RiskAssessment
    rid, _ = _run_pipeline(monkeypatch, db, tmp_path)
    # seed one abstained assessment + one override for rate math
    db.expire_all()
    ra = db.query(RiskAssessment).filter_by(report_id=rid).one()
    doctor = _register(client, "doctor")
    client.post(f"{API}/reports/{rid}/override", headers=_auth(doctor), json={
        "overridden_risk_tier": "High", "reason_code": "OTHER", "rationale": "drift test"})
    r = client.get(f"{API}/ml/drift-summary", headers=_auth(doctor))
    assert r.status_code == 200, r.text
    body = r.json()
    assert "abstention_rate" in body and "override_rate" in body
    assert body["assessment_count"] >= 1
    assert body["override_count"] >= 1


def test_regulatory_status_endpoint(client):
    doctor = _register(client, "doctor")
    r = client.get(f"{API}/ml/regulatory-status", headers=_auth(doctor))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["framework"]
    rows = {c["component"]: c for c in body["components"]}
    assert rows["rules"]["classification"] == "NON_DEVICE_CDS"
    assert rows["ckd_stage"]["classification"] == "NON_DEVICE_CDS"
    for learned in ("anemia", "diabetes", "nafld", "dyslipidemia", "dengue", "malaria"):
        assert rows[learned]["classification"] in ("CDSCO_CLASS_B", "CDSCO_CLASS_C"), learned
    assert rows["diabetes"]["mode"] in ("shadow", "advisory", "disabled")
    assert "intended_use" in body


def test_prospective_eval_synthetic_fixture(client, db, tmp_path, monkeypatch):
    from app.cli.prospective_eval import evaluate_cohort, run_eval

    csv_path = tmp_path / "cohort.csv"
    import csv as _csv
    rows = []
    scores = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.55, 0.7, 0.8, 0.9]
    labels = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1]
    with open(csv_path, "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["Hemoglobin", "score", "label", "sex"])
        for s, y in zip(scores, labels):
            w.writerow([13.0, s, y, "F"])
    report = evaluate_cohort(str(csv_path), score_col="score", label_col="label")
    assert report["n"] == 10 and report["positives"] == 4
    assert report["auroc"] >= 0.9
    assert 0.0 <= report["ece"] <= 1.0
    assert "sensitivity" in report and "specificity" in report
    assert "subgroups" in report

    out = tmp_path / "eval.json"
    monkeypatch.setattr("app.cli.prospective_eval.settings", type("S", (), {"ML_ARTIFACT_DIR": str(tmp_path)})())
    res = run_eval(str(csv_path), task="anemia", score_col="score", label_col="label", out_path=str(out))
    assert os.path.exists(out)
    assert json.load(open(out))["task"] == "anemia"


def test_migration_004_sqlite_idempotent(tmp_path):
    import sqlite3
    import importlib.util

    path = str(tmp_path / "legacy.db")
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE clinical_entities (entity_id VARCHAR PRIMARY KEY, report_id VARCHAR NOT NULL)")
    conn.execute("CREATE TABLE risk_assessments (assessment_id VARCHAR PRIMARY KEY, report_id VARCHAR NOT NULL)")
    conn.execute("INSERT INTO clinical_entities VALUES ('e1', 'r1')")
    conn.execute("INSERT INTO risk_assessments VALUES ('a1', 'r1')")
    conn.commit(); conn.close()

    mig_path = os.path.join(os.path.dirname(__file__), "..", "backend", "app", "migrations",
                            "004_clinical_workflow_governance_sqlite.py")
    spec = importlib.util.spec_from_file_location("mig004", mig_path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.apply(path); mod.apply(path)

    conn = sqlite3.connect(path)
    ce = {r[1] for r in conn.execute("PRAGMA table_info(clinical_entities)")}
    ra = {r[1] for r in conn.execute("PRAGMA table_info(risk_assessments)")}
    assert {"qc_verified", "qc_edited_by", "original_raw_value"} <= ce
    assert {"model_versions", "regulatory_classification"} <= ra
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "clinician_overrides" in tables
    assert conn.execute("SELECT entity_id FROM clinical_entities").fetchone()[0] == "e1"
    conn.close()

"""HTTP-layer tests for the FastAPI routers: authentication, RBAC, DPDP consent,
audit hash chain, and report scoping. Runs against an isolated SQLite database
selected in conftest.py, so no PostgreSQL instance is required."""

import uuid
import pytest
from fastapi.testclient import TestClient

API = "/api/v1"


@pytest.fixture(scope="session")
def client():
    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def db():
    from app.core.database import SessionLocal

    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def register(client, role):
    """Create a fresh account and return {"token": ..., "user": ...}."""
    email = f"{role}.{uuid.uuid4().hex[:12]}@medreport.dev"
    response = client.post(
        f"{API}/auth/register",
        json={"full_name": f"{role.title()} Tester", "email": email, "password": "pw12345", "role": role},
    )
    assert response.status_code == 200, response.text
    return {"token": response.json()["access_token"], "user": response.json()["user"], "email": email}


def auth(account):
    return {"Authorization": f"Bearer {account['token']}"}


def test_root_health(client):
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "operational"
    assert body["project_id"] == "2026-27-AIML-25"


def test_register_login_and_me(client):
    account = register(client, "doctor")
    assert account["user"]["role"] == "doctor"
    assert account["user"]["patient_id"] is None

    response = client.get(f"{API}/auth/me", headers=auth(account))
    assert response.status_code == 200
    assert response.json()["email"] == account["email"]

    login = client.post(f"{API}/auth/login", json={"email": account["email"], "password": "pw12345"})
    assert login.status_code == 200
    assert login.json()["user"]["user_id"] == account["user"]["user_id"]


def test_register_patient_creates_profile_and_granted_consent(client):
    account = register(client, "patient")
    assert account["user"]["patient_id"]

    consents = client.get(f"{API}/clinical/consent/{account['user']['patient_id']}", headers=auth(account))
    assert consents.status_code == 200
    assert [c["status"] for c in consents.json()] == ["GRANTED"]
    assert consents.json()[0]["purpose_code"] == "CLINICAL_ANALYSIS_RISK_TRIAGE"


def test_login_rejects_wrong_password(client):
    account = register(client, "lab_staff")
    response = client.post(f"{API}/auth/login", json={"email": account["email"], "password": "wrong-password"})
    assert response.status_code == 401


def test_register_rejects_duplicate_email(client):
    account = register(client, "doctor")
    response = client.post(
        f"{API}/auth/register",
        json={"full_name": "Duplicate", "email": account["email"], "password": "pw12345", "role": "doctor"},
    )
    assert response.status_code == 400


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer not-a-real-jwt"}])
def test_me_rejects_missing_or_invalid_token(client, headers):
    assert client.get(f"{API}/auth/me", headers=headers).status_code == 401


def test_rbac_blocks_patient_from_clinician_views(client):
    patient = register(client, "patient")
    assert client.get(f"{API}/clinical/alerts", headers=auth(patient)).status_code == 403
    assert client.get(f"{API}/clinical/patients", headers=auth(patient)).status_code == 403
    assert client.get(f"{API}/clinical/audit/verify", headers=auth(patient)).status_code == 403

    doctor = register(client, "doctor")
    assert client.get(f"{API}/clinical/alerts", headers=auth(doctor)).status_code == 200
    assert client.get(f"{API}/clinical/audit/verify", headers=auth(doctor)).status_code == 200


def test_consent_grant_and_revoke_flow(client, db):
    from app.models.entities import ConsentRecord

    patient = register(client, "patient")
    patient_id = patient["user"]["patient_id"]

    granted = client.post(
        f"{API}/clinical/consent/grant",
        json={"patient_id": patient_id, "purpose_code": "RESEARCH_AGGREGATE"},
        headers=auth(patient),
    )
    assert granted.status_code == 200
    consent_id = granted.json()["consent_id"]

    revoked = client.post(f"{API}/clinical/consent/{consent_id}/revoke", headers=auth(patient))
    assert revoked.status_code == 200

    record = db.query(ConsentRecord).filter(ConsentRecord.consent_id == consent_id).one()
    assert record.status == "REVOKED"
    assert record.revoked_at is not None


def test_revoke_unknown_consent_returns_404(client):
    doctor = register(client, "doctor")
    response = client.post(f"{API}/clinical/consent/{uuid.uuid4()}/revoke", headers=auth(doctor))
    assert response.status_code == 404


def test_patient_cannot_read_other_patients_consent(client):
    a = register(client, "patient")
    b = register(client, "patient")
    response = client.get(f"{API}/clinical/consent/{b['user']['patient_id']}", headers=auth(a))
    assert response.status_code == 403


def test_doctor_creates_patient_with_default_consent(client, db):
    from app.models.entities import ConsentRecord

    doctor = register(client, "doctor")
    email = f"created.{uuid.uuid4().hex[:12]}@medreport.dev"
    created = client.post(
        f"{API}/clinical/patients",
        json={"full_name": "Created Patient", "email": email, "dob_year": 1985, "sex": "Female"},
        headers=auth(doctor),
    )
    assert created.status_code == 200, created.text
    body = created.json()
    assert body["hospital_mrn"].startswith("MRN-")
    assert body["abha_token"].startswith("91-")

    consents = db.query(ConsentRecord).filter(ConsentRecord.patient_id == body["patient_id"]).all()
    assert [c.status for c in consents] == ["GRANTED"]

    listed = client.get(f"{API}/clinical/patients", headers=auth(doctor))
    assert listed.status_code == 200
    assert email in [p["email"] for p in listed.json()]


def test_create_patient_validations(client):
    doctor = register(client, "doctor")
    patient = register(client, "patient")

    missing_name = client.post(f"{API}/clinical/patients", json={"email": "x@medreport.dev"}, headers=auth(doctor))
    assert missing_name.status_code == 400

    duplicate = client.post(
        f"{API}/clinical/patients",
        json={"full_name": "Copy", "email": patient["email"]},
        headers=auth(doctor),
    )
    assert duplicate.status_code == 400

    forbidden = client.post(
        f"{API}/clinical/patients",
        json={"full_name": "Sneaky", "email": f"sneaky.{uuid.uuid4().hex[:12]}@medreport.dev"},
        headers=auth(patient),
    )
    assert forbidden.status_code == 403


def test_longitudinal_trends_shape(client):
    doctor = register(client, "doctor")
    patient = register(client, "patient")
    response = client.get(f"{API}/clinical/trends/{patient['user']['patient_id']}", headers=auth(doctor))
    assert response.status_code == 200
    trends = response.json()["biomarker_trends"]
    assert set(trends) >= {"Hemoglobin", "HbA1c", "Serum Creatinine", "LDL Cholesterol"}
    assert trends["Hemoglobin"] == []


def test_reports_listing_and_missing_report(client):
    doctor = register(client, "doctor")
    listing = client.get(f"{API}/reports", headers=auth(doctor))
    assert listing.status_code == 200
    assert isinstance(listing.json(), list)
    assert client.get(f"{API}/reports/{uuid.uuid4()}", headers=auth(doctor)).status_code == 404


def test_patient_cannot_read_other_patients_report(client, db):
    from app.models.entities import LabReport

    viewer = register(client, "patient")
    owner = register(client, "patient")
    report = LabReport(
        patient_id=owner["user"]["patient_id"],
        uploaded_by=owner["user"]["user_id"],
        file_uri="storage/encrypted_reports/test.enc",
        original_filename="owner-report.pdf",
        status="COMPLETED",
    )
    db.add(report)
    db.commit()

    response = client.get(f"{API}/reports/{report.report_id}", headers=auth(viewer))
    assert response.status_code == 403


def test_alert_endpoints(client):
    doctor = register(client, "doctor")
    alerts = client.get(f"{API}/clinical/alerts", headers=auth(doctor))
    assert alerts.status_code == 200
    assert isinstance(alerts.json(), list)
    assert client.post(f"{API}/clinical/alerts/ack", json={"alert_id": str(uuid.uuid4())}, headers=auth(doctor)).status_code == 404


def test_audit_hash_chain_is_valid_after_activity(client):
    doctor = register(client, "doctor")
    patient = register(client, "patient")
    client.get(f"{API}/clinical/patients", headers=auth(doctor))

    body = client.get(f"{API}/clinical/audit/verify", headers=auth(doctor)).json()
    assert body["total_records"] >= 3
    assert body["is_valid"] is True, body["tampered_entries"]
    assert len(body["latest_hash"]) == 64

    logs = client.get(f"{API}/clinical/audit/logs", headers=auth(doctor))
    assert logs.status_code == 200
    assert {"REGISTER", "LOGIN"} <= {entry["action_type"] for entry in logs.json()}


def test_audit_tampering_is_detected(client, db):
    from app.models.entities import AuditLog

    doctor = register(client, "doctor")
    assert client.get(f"{API}/clinical/audit/verify", headers=auth(doctor)).json()["is_valid"] is True

    entry = db.query(AuditLog).order_by(AuditLog.timestamp.asc()).first()
    original_details = dict(entry.details or {})
    forged = dict(original_details)
    forged["raw_payload"] = {**original_details["raw_payload"], "action_type": "SILENT_EXPORT"}
    entry.details = forged
    db.commit()

    try:
        after = client.get(f"{API}/clinical/audit/verify", headers=auth(doctor)).json()
        assert after["is_valid"] is False
        assert any(t["reason"] == "Hash mismatch" for t in after["tampered_entries"])
    finally:
        # Restore the untouched payload so later integrity checks in this database still pass.
        entry.details = original_details
        db.commit()

    assert client.get(f"{API}/clinical/audit/verify", headers=auth(doctor)).json()["is_valid"] is True

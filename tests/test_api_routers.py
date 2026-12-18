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


def seed_report(db, patient_account, *, created_at, entities, composite, tier, insights=None, signed_off=False):
    """Insert a COMPLETED LabReport with clinical entities and a risk assessment."""
    from app.models.entities import LabReport, RiskAssessment, ClinicalEntity

    report = LabReport(
        patient_id=patient_account["user"]["patient_id"],
        uploaded_by=patient_account["user"]["user_id"],
        file_uri="storage/encrypted_reports/test.enc",
        original_filename="cbc-panel.pdf",
        status="COMPLETED",
        created_at=created_at,
    )
    db.add(report)
    db.flush()
    for e in entities:
        db.add(ClinicalEntity(report_id=report.report_id, entity_type="LAB_PARAMETER", **e))
    db.add(RiskAssessment(
        report_id=report.report_id,
        rule_score=composite,
        xgb_score=composite,
        composite_0_100=composite,
        risk_tier=tier,
        rule_triggers=[],
        gemini_insights=insights or {},
        clinician_signed_off=signed_off,
    ))
    db.commit()
    db.refresh(report)
    return report


def test_risk_trends_end_to_end(client, db):
    from datetime import datetime, timezone

    patient = register(client, "patient")
    other = register(client, "patient")
    seed_report(db, patient, created_at=datetime(2026, 10, 1, tzinfo=timezone.utc), entities=[], composite=62.0, tier="High")
    seed_report(db, patient, created_at=datetime(2026, 11, 1, tzinfo=timezone.utc), entities=[], composite=21.0, tier="Low")

    own = client.get(f"{API}/clinical/risk-trends/{patient['user']['patient_id']}", headers=auth(patient))
    assert own.status_code == 200
    points = own.json()["risk_trends"]
    assert [(p["composite_score"], p["risk_tier"], p["date"]) for p in points] == [
        (62.0, "High", "2026-10-01"),
        (21.0, "Low", "2026-11-01"),
    ]

    forbidden = client.get(f"{API}/clinical/risk-trends/{other['user']['patient_id']}", headers=auth(patient))
    assert forbidden.status_code == 403


def test_report_comparison(client, db):
    from datetime import datetime, timezone

    patient = register(client, "patient")
    other = register(client, "patient")
    doctor = register(client, "doctor")

    baseline = seed_report(
        db, patient,
        created_at=datetime(2026, 10, 1, tzinfo=timezone.utc),
        entities=[
            {"parameter_name": "Hemoglobin", "numeric_value": 10.0, "unit": "g/dL", "reference_low": 12, "reference_high": 16, "flag": "LOW"},
            {"parameter_name": "HbA1c", "numeric_value": 9.0, "unit": "%", "reference_low": 4, "reference_high": 5.7, "flag": "HIGH"},
            {"parameter_name": "Serum Creatinine", "numeric_value": 1.1, "unit": "mg/dL", "reference_low": 0.7, "reference_high": 1.3, "flag": "NORMAL"},
        ],
        composite=68.0, tier="High",
    )
    current = seed_report(
        db, patient,
        created_at=datetime(2026, 11, 1, tzinfo=timezone.utc),
        entities=[
            {"parameter_name": "Hemoglobin", "numeric_value": 13.0, "unit": "g/dL", "reference_low": 12, "reference_high": 16, "flag": "NORMAL"},
            {"parameter_name": "HbA1c", "numeric_value": 8.0, "unit": "%", "reference_low": 4, "reference_high": 5.7, "flag": "HIGH"},
            {"parameter_name": "LDL Cholesterol", "numeric_value": 100.0, "unit": "mg/dL", "reference_low": 0, "reference_high": 100, "flag": "NORMAL"},
        ],
        composite=30.0, tier="Moderate",
    )

    response = client.get(
        f"{API}/reports/compare?report_a={current.report_id}&report_b={baseline.report_id}",
        headers=auth(doctor),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["baseline"]["report_id"] == baseline.report_id
    assert body["current"]["report_id"] == current.report_id
    assert body["risk_direction"] == "IMPROVED"
    assert body["risk_delta"] == -38.0

    rows = {r["parameter_name"]: r for r in body["rows"]}
    assert rows["Hemoglobin"]["status"] == "IMPROVED"
    assert rows["Hemoglobin"]["delta"] == 3.0
    assert rows["HbA1c"]["status"] == "STABLE"
    assert rows["HbA1c"]["delta"] == -1.0
    assert rows["Serum Creatinine"]["status"] == "REMOVED"
    assert rows["LDL Cholesterol"]["status"] == "NEW"

    cross = seed_report(db, other, created_at=datetime(2026, 11, 2, tzinfo=timezone.utc), entities=[], composite=5, tier="Low")
    mismatch = client.get(f"{API}/reports/compare?report_a={baseline.report_id}&report_b={cross.report_id}", headers=auth(doctor))
    assert mismatch.status_code == 400

    denied = client.get(f"{API}/reports/compare?report_a={baseline.report_id}&report_b={current.report_id}", headers=auth(patient))
    assert denied.status_code == 403


def test_report_detail_keeps_the_deprecated_ml_aliases(client, db):
    """Verification item 6: the pre-registry keys must survive the v2 envelope for one release.

    Two shapes are served on purpose. `disease_ml` goes through `DiseaseMLResults`, which is
    `extra="allow"` and injects each block's registry key, so the legacy top-level heads survive
    alongside the defaults. `dengue_prediction` is a plain dict field: the raw v1 blob, unchanged,
    which is what the frontend fallback chain at DiseaseModelCard.tsx reads.
    """
    from datetime import datetime, timezone

    from app.ml.disease_ml_service import SCHEMA_VERSION

    legacy_malaria = {"disease": "malaria", "grade": "severe", "detection_probability": 0.62}
    envelope = {
        "schema_version": SCHEMA_VERSION,
        "models": {
            "dengue": {"status": "ok", "triage_level": "urgent", "probability": 0.71},
            "malaria": {"status": "ok", "triage_level": "urgent", "probability": 0.58},
        },
        "rollup": {"triage_level": "urgent", "drivers": ["dengue"], "scored": ["dengue", "malaria"]},
        "dengue": {"disease": "dengue", "final_grade": "indeterminate"},
        "malaria": legacy_malaria,
    }

    patient = register(client, "patient")
    report = seed_report(
        db, patient,
        created_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        entities=[], composite=55.0, tier="Moderate",
        insights={"disease_ml_results": envelope},
    )

    body = client.get(f"{API}/reports/{report.report_id}", headers=auth(patient)).json()
    risk = body["risk_assessment"]

    assert body["disease_ml"] == risk["disease_ml"]
    assert body["disease_ml"]["models"]["malaria"]["key"] == "malaria"
    assert body["disease_ml"]["malaria"] == legacy_malaria, "extra=allow must not drop the legacy heads"
    # A report cached before the router existed carries no MoE block, and the response says so
    # rather than substituting an empty summary the frontend would render as "nothing confirmed".
    assert body["disease_ml"].get("moe") is None

    # The aliases carry the untouched blob / untouched head dict, at both response levels.
    assert body["dengue_prediction"] == envelope
    assert risk["dengue_prediction"] == envelope
    assert body["malaria_prediction"] == legacy_malaria
    assert risk["malaria_prediction"] == legacy_malaria
    assert body["malaria_prediction"] != body["disease_ml"]["models"]["malaria"]


def test_patient_summary_pdf_export(client, db):
    from datetime import datetime, timezone

    patient = register(client, "patient")
    other = register(client, "patient")
    report = seed_report(
        db, patient,
        created_at=datetime.now(timezone.utc),
        entities=[{"parameter_name": "HbA1c", "numeric_value": 9.2, "unit": "%", "reference_low": 4, "reference_high": 5.7, "flag": "HIGH"}],
        composite=80.0, tier="Critical",
        insights={
            "patient_friendly_explanation": "Your sugar levels are high.",
            "recommended_next_steps": ["See your doctor"],
            "key_abnormalities": ["High HbA1c"],
            "urgency_level": "High",
        },
    )

    response = client.get(f"{API}/reports/{report.report_id}/summary-pdf", headers=auth(patient))
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content.startswith(b"%PDF")
    assert "attachment" in response.headers["content-disposition"]

    forbidden = client.get(f"{API}/reports/{report.report_id}/summary-pdf", headers=auth(other))
    assert forbidden.status_code == 403


def test_clinician_signoff_records_notes(client, db):
    from datetime import datetime, timezone

    patient = register(client, "patient")
    doctor = register(client, "doctor")
    report = seed_report(
        db, patient,
        created_at=datetime.now(timezone.utc),
        entities=[], composite=10.0, tier="Low",
    )

    response = client.post(
        f"{API}/reports/{report.report_id}/signoff",
        json={"clinician_notes": "Reviewed, no action needed."},
        headers=auth(doctor),
    )
    assert response.status_code == 200, response.text

    detail = client.get(f"{API}/reports/{report.report_id}", headers=auth(doctor)).json()
    assert detail["risk_assessment"]["clinician_signed_off"] is True
    assert detail["risk_assessment"]["clinician_notes"] == "Reviewed, no action needed."


def test_ml_metadata_describes_every_registered_key(client):
    """`DiseaseModelGrid` fetches this once per session, so its row shape is a contract."""
    from app.ml import registry
    from app.ml.disease_ml_service import SCHEMA_VERSION

    assert client.get(f"{API}/ml/metadata").status_code == 401, "discovery is auth-guarded"

    account = register(client, "doctor")
    body = client.get(f"{API}/ml/metadata", headers=auth(account)).json()
    assert body["schema_version"] == SCHEMA_VERSION

    rows = {row["key"]: row for row in body["models"]}
    assert set(rows) == set(registry.known_models())
    enabled = set(registry.enabled_models())
    assert {k for k, row in rows.items() if row["enabled"]} == enabled
    for key, row in rows.items():
        assert isinstance(row["card_available"], bool)
        assert "recalibration" in row, "an auditor reads whether a deployment runs mapped priors"
        assert row["loaded"] is (key in enabled), "only enabled keys are resolved into instances"
        if key in enabled:
            assert row["metadata"], f"{key}: enabled models must declare their inputs"


def test_ml_card_route_distinguishes_missing_card_from_unknown_key(client):
    """A dead link and a 404 are different answers; the card renderer shows the first as nothing."""
    account = register(client, "doctor")
    headers = auth(account)

    assert client.get(f"{API}/ml/cards/not_a_model", headers=headers).status_code == 404

    body = client.get(f"{API}/ml/cards/anemia", headers=headers).json()
    if not body["available"]:
        pytest.skip("anemia artifact not trained in this checkout")
    assert "Participant key" in body["markdown"], "the clustered split belongs in the card"
    assert body["card"]["metrics"]["roc_auc"] > 0.9
    import os

    assert os.path.basename(body["artifact_dir"]) == "v1.0"
    assert os.path.basename(os.path.dirname(body["artifact_dir"])) == "anemia"


def test_analyze_gemini_gives_the_heads_the_lab_entities(client, db, monkeypatch, ml_registry, fake_model):
    """`analyze-gemini` rebuilds entity dicts from the ORM rows by hand.

    That copy left `entity_type` out, and `disease_ml_service._build_lab_dict` filters on it,
    so the on-demand re-run abstained on every head — and blanked a `disease_ml_results`
    cache the pipeline had scored correctly. The upload path was fine, which is why unit
    tests over `run_inference` never saw it.
    """
    from datetime import datetime, timezone

    head = fake_model()
    head.canonical_inputs = False   # only the legacy path filters entities on entity_type
    # Plan §4.5: dengue launches shadow; promote so this test exercises the
    # entity-copy path, not the activation policy.
    import app.ml.validation as _V
    import app.ml.registry as _R
    _orig = _V.activation_policy
    monkeypatch.setattr(_R, "gate_status",
                        lambda k: {"status": "ok", "reason": None, "remediation": None,
                                   "policy": {**_orig(k), "mode": "active", "advisory_only": False}})
    ml_registry.register("dengue", lambda: head)
    monkeypatch.setattr("app.services.gemini_service.gemini_service.generate_clinical_insights",
                        lambda **kw: {"success": True, "model": "stub", "analysis": {"summary": "stub"}})

    patient = register(client, "patient")
    report = seed_report(
        db, patient,
        created_at=datetime(2026, 12, 2, tzinfo=timezone.utc),
        entities=[{"parameter_name": "Platelet Count", "numeric_value": 28.0, "unit": "10^9/L",
                   "reference_low": 150, "reference_high": 450, "flag": "LOW"}],
        composite=88.0, tier="Critical",
    )

    r = client.post(f"{API}/reports/{report.report_id}/analyze-gemini", headers=auth(patient))
    assert r.status_code == 200, r.text
    env = r.json()["analysis"]["disease_ml_results"]
    assert env["schema_version"] == "2.0"
    assert env["models"]["dengue"]["status"] == "ok"
    assert head.seen.get("Platelet Count") == 28.0, "the head received an empty lab dictionary"
    # The on-demand path runs the router too, so a re-analysis is not a pre-MoE payload: the
    # banner in the frontend reads `moe` and a cached blob from here has to carry it.
    assert env["moe"]["schema_version"] == "1.0"
    assert "dengue" in env["moe"]["active_experts"]

    cached = client.get(f"{API}/reports/{report.report_id}", headers=auth(patient)).json()
    assert cached["disease_ml"]["models"]["dengue"]["status"] == "ok"
    assert cached["disease_ml"]["moe"]["routing"]["dengue"]["eligible"] is True, (
        "DiseaseMLResults must not drop the routing block between the service and the browser")

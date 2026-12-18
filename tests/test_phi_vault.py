import json
import uuid

import pytest
from sqlalchemy import inspect

from app.core.database import SessionLocal
from app.core.key_management import LocalVaultKeyProvider
from app.models.entities import AuditLog, LabReport, Patient, PHITokenVault, User
from app.services.phi_vault_service import PHIVaultService


@pytest.fixture
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def make_report(db):
    suffix = uuid.uuid4().hex[:10]
    user = User(
        full_name="Vault Tester",
        email=f"vault-{suffix}@example.test",
        password_hash="x",
        role="doctor",
    )
    db.add(user)
    db.flush()
    patient = Patient(user_id=user.user_id, hospital_mrn=f"MRN-{suffix}", sex="F")
    db.add(patient)
    db.flush()
    report = LabReport(
        patient_id=patient.patient_id,
        uploaded_by=user.user_id,
        file_uri=f"/tmp/{suffix}.enc",
        original_filename="report.txt",
        status="QUEUED",
    )
    db.add(report)
    db.commit()
    return report, user


def test_vault_table_has_no_plaintext_columns():
    columns = set(inspect(PHITokenVault).columns.keys())
    assert {"ciphertext", "wrapped_dek", "kek_id", "key_provider"} <= columns
    assert "plaintext" not in columns
    assert "token_map" not in columns
    assert "deidentified_text" not in columns


def test_roundtrip_ciphertext_and_reidentification_are_safe(db):
    report, user = make_report(db)
    provider = LocalVaultKeyProvider({"test-v1": "11" * 32}, "test-v1")
    service = PHIVaultService(provider=provider)
    token_map = {"[PHI_PATIENT_NAME_ABCDEF0123456789ABCDEF0123456789]": "Ramesh Kumar"}
    clean = "Patient Name: [PHI_PATIENT_NAME_ABCDEF0123456789ABCDEF0123456789]"

    service.store(db, report.report_id, clean, token_map)
    db.commit()

    row = db.query(PHITokenVault).filter_by(report_id=report.report_id).one()
    assert row.token_count == 1
    assert row.key_provider == "local"
    assert row.kek_id == "test-v1"
    assert b"Ramesh Kumar" not in row.ciphertext
    assert b"Patient Name" not in row.ciphertext

    restored = service.reidentify_report(
        db, report.report_id, actor_id=user.user_id, purpose="treatment-review"
    )
    assert restored == "Patient Name: Ramesh Kumar"

    audit = db.query(AuditLog).filter_by(action_type="PHI_REIDENTIFY").order_by(
        AuditLog.timestamp.desc()
    ).first()
    assert audit is not None
    serialized = json.dumps(audit.details)
    assert "Ramesh" not in serialized
    assert "treatment-review" in serialized


def test_reidentify_arbitrary_text_uses_persisted_tokens(db):
    report, user = make_report(db)
    service = PHIVaultService(LocalVaultKeyProvider({"test-v1": "11" * 32}, "test-v1"))
    token = "[PHI_PHONE_ABCDEF0123456789ABCDEF0123456789]"
    service.store(db, report.report_id, f"Phone: {token}", {token: "9876543210"})
    db.commit()
    result = service.reidentify_text(
        db, report.report_id, f"Call {token}", actor_id=user.user_id, purpose="callback"
    )
    assert result == "Call 9876543210"


def test_reidentify_rejects_free_text_purpose(db):
    report, user = make_report(db)
    service = PHIVaultService(LocalVaultKeyProvider({"test-v1": "11" * 32}, "test-v1"))
    service.store(db, report.report_id, "Hemoglobin 13.5", {})
    db.commit()
    with pytest.raises(ValueError, match="short audit code"):
        service.reidentify_report(
            db, report.report_id, actor_id=user.user_id, purpose="Ramesh Kumar"
        )


def test_rotation_changes_only_wrapped_dek(db):
    from app.services.phi_key_rotation import rotate_phi_vault_keys

    # Rotation is global; purge sibling tests' vault rows from the shared DB.
    db.query(PHITokenVault).delete()
    db.commit()
    report, user = make_report(db)
    keys = {"test-v1": "11" * 32, "test-v2": "22" * 32}
    service_v1 = PHIVaultService(LocalVaultKeyProvider(keys, "test-v1"))
    token = "[PHI_PATIENT_NAME_ABCDEF0123456789ABCDEF0123456789]"
    service_v1.store(db, report.report_id, f"Name: {token}", {token: "Sita Devi"})
    db.commit()

    row = db.query(PHITokenVault).filter_by(report_id=report.report_id).one()
    original_ciphertext = bytes(row.ciphertext)
    assert row.kek_id == "test-v1"

    rotated = rotate_phi_vault_keys(db, LocalVaultKeyProvider(keys, "test-v2"))
    assert rotated == 1
    db.refresh(row)
    assert row.kek_id == "test-v2"
    assert row.rotated_at is not None
    assert bytes(row.ciphertext) == original_ciphertext

    service_v2 = PHIVaultService(LocalVaultKeyProvider(keys, "test-v2"))
    assert service_v2.reidentify_report(
        db, report.report_id, actor_id=user.user_id, purpose="rotation-verification"
    ) == "Name: Sita Devi"


def test_missing_key_fails_closed(db):
    report, _ = make_report(db)
    service = PHIVaultService(LocalVaultKeyProvider({"test-v1": "11" * 32}, "test-v1"))
    service.store(db, report.report_id, "Hemoglobin 13.5", {})
    db.commit()
    row = db.query(PHITokenVault).filter_by(report_id=report.report_id).one()
    row.kek_id = "removed-key"
    db.commit()
    with pytest.raises(KeyError):
        service.reidentify_report(db, report.report_id, actor_id="test", purpose="test")


def test_rotation_ignores_rows_already_on_active_key(db):
    from app.services.phi_key_rotation import rotate_phi_vault_keys
    db.query(PHITokenVault).delete()
    db.commit()
    report, _ = make_report(db)
    provider = LocalVaultKeyProvider({"test-v1": "11" * 32}, "test-v1")
    PHIVaultService(provider).store(db, report.report_id, "Hemoglobin 13.5", {})
    db.commit()
    assert rotate_phi_vault_keys(db, provider) == 0

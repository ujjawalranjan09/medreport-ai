"""Async & reliability plan: pluggable storage, durable queue, retries/DLQ, idempotency.

Run: python -m pytest tests/test_async_reliability.py -q
"""
import hashlib
import io
import json
import os
import uuid
from datetime import datetime, timezone

import pytest

API = "/api/v1"


# ------------------------------------------------------------------ storage

def test_local_storage_roundtrip(tmp_path):
    from app.services.storage_service import LocalStorageBackend

    backend = LocalStorageBackend(base_dir=str(tmp_path))
    uri = backend.put_bytes("reports/x.enc", b"ciphertext")
    assert backend.exists(uri)
    assert backend.get_bytes(uri) == b"ciphertext"
    backend.delete(uri)
    assert not backend.exists(uri)
    with pytest.raises(FileNotFoundError):
        backend.get_bytes(uri)


def test_local_storage_rejects_traversal(tmp_path):
    from app.services.storage_service import LocalStorageBackend

    backend = LocalStorageBackend(base_dir=str(tmp_path))
    with pytest.raises(ValueError):
        backend.put_bytes("../evil.enc", b"x")


def test_s3_storage_stubber_roundtrip():
    import boto3
    from botocore.stub import Stubber
    from app.services.storage_service import S3StorageBackend

    client = boto3.client("s3", region_name="us-east-1",
                          aws_access_key_id="test", aws_secret_access_key="test")
    backend = S3StorageBackend(client=client, bucket="medreport-encrypted", prefix="reports")
    with Stubber(client) as stub:
        stub.add_client_error("head_bucket", http_status_code=404, service_error_code="404")
        stub.add_response("create_bucket", {})
        stub.add_response("put_object", {}, expected_params={
            "Bucket": "medreport-encrypted", "Key": "reports/x.enc",
            "Body": b"ciphertext", "ContentType": "application/octet-stream",
            "Metadata": {"content-encryption": "aes-256-gcm"}})
        uri = backend.put_bytes("x.enc", b"ciphertext")
        assert uri == "s3://medreport-encrypted/reports/x.enc"

        stub.add_response("get_object", {"Body": io.BytesIO(b"ciphertext")})
        assert backend.get_bytes(uri) == b"ciphertext"

        stub.add_response("head_object", {})
        assert backend.exists(uri) is True

        stub.add_client_error("get_object", http_status_code=404, service_error_code="NoSuchKey")
        with pytest.raises(FileNotFoundError):
            backend.get_bytes(uri)

        stub.add_response("delete_object", {})
        backend.delete(uri)


def test_storage_dispatch_legacy_local_path(tmp_path):
    from app.services import storage_service

    p = tmp_path / "legacy.enc"
    p.write_bytes(b"old-bytes")
    assert storage_service.get_bytes(str(p)) == b"old-bytes"


def test_config_defaults():
    from app.core.config import settings

    assert settings.STORAGE_BACKEND in ("local", "s3")
    assert settings.TASK_QUEUE_MODE in ("inline", "celery")
    assert settings.JOB_MAX_RETRIES >= 1
    assert settings.JOB_RETRY_BACKOFF_BASE >= 0
    assert (settings.CELERY_BROKER_URL or settings.REDIS_URL)


def test_celery_app_config():
    from app.worker.celery_app import celery_app

    assert celery_app.conf.task_acks_late is True
    assert celery_app.conf.task_reject_on_worker_lost is True
    assert celery_app.conf.worker_prefetch_multiplier == 1
    assert {q.name for q in celery_app.conf.task_queues} == {"reports", "reports.dlq"}


# ------------------------------------------------------------------ helpers

def _seed_report(db, *, suffix=None, queue_state="PENDING", attempt_count=0,
                 max_attempts=3, file_bytes=b"Patient Name: Jane Doe\nHemoglobin 13.5 g/dL"):
    from app.core.encryption import encrypt_file_data
    from app.models.entities import AnalysisJob, LabReport, Patient, User
    from app.services.storage_service import LocalStorageBackend
    import tempfile

    suffix = suffix or uuid.uuid4().hex[:8]
    user = User(full_name="Async Tester", email=f"async.{suffix}@medreport.dev",
                password_hash="x", role="doctor")
    db.add(user); db.flush()
    patient = Patient(user_id=user.user_id, hospital_mrn=f"MRN-ASYNC-{suffix}", sex="F")
    db.add(patient); db.flush()
    tmpdir = tempfile.mkdtemp(prefix="medreport_async_")
    backend = LocalStorageBackend(base_dir=tmpdir)
    uri = backend.put_bytes(f"{suffix}.enc", encrypt_file_data(file_bytes))
    report = LabReport(patient_id=patient.patient_id, uploaded_by=user.user_id,
                       file_uri=uri, original_filename="report.txt", ocr_lang="eng",
                       status="QUEUED")
    db.add(report); db.flush()
    job = AnalysisJob(report_id=report.report_id, queue_state=queue_state,
                      attempt_count=attempt_count, max_attempts=max_attempts)
    db.add(job); db.commit()
    return report.report_id, job


def _get_job(db, report_id):
    from app.models.entities import AnalysisJob
    return db.query(AnalysisJob).filter_by(report_id=report_id).one()


@pytest.fixture
def db():
    from app.core.database import SessionLocal
    s = SessionLocal()
    try:
        yield s
    finally:
        s.close()


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as c:
        yield c


def _register(client, role):
    email = f"{role}.{uuid.uuid4().hex[:12]}@medreport.dev"
    r = client.post(f"{API}/auth/register", json={
        "full_name": f"{role.title()} Tester", "email": email,
        "password": "pw12345", "role": role})
    assert r.status_code == 200, r.text
    return {"token": r.json()["access_token"], "user": r.json()["user"]}


def _auth(a):
    return {"Authorization": f"Bearer {a['token']}"}


# ------------------------------------------------------------------ upload

def test_upload_idempotency_key(client, db, monkeypatch):
    from app.models.entities import AnalysisJob, LabReport
    from app.core.config import settings

    monkeypatch.setattr("app.worker.tasks.execute_report_job",
                        lambda rid: {"success": True})

    doctor = _register(client, "doctor")
    patient = _register(client, "patient")
    pid = patient["user"]["patient_id"]
    raw = b"Patient Name: Jane Doe\nHemoglobin 13.5 g/dL"
    headers = {**_auth(doctor), "Idempotency-Key": f"key-{uuid.uuid4().hex}"}

    def upload():
        return client.post(f"{API}/reports/upload", headers=headers,
                           data={"patient_id": pid, "ocr_lang": "eng"},
                           files={"file": ("report.txt", io.BytesIO(raw), "text/plain")})

    r1 = upload(); assert r1.status_code == 200, r1.text
    r2 = upload(); assert r2.status_code == 200, r2.text
    assert r1.json()["report_id"] == r2.json()["report_id"]
    assert r1.json()["job_id"] == r2.json()["job_id"]

    report = db.query(LabReport).filter_by(report_id=r1.json()["report_id"]).one()
    assert report.file_sha256 == hashlib.sha256(raw).hexdigest()
    assert report.idempotency_key == headers["Idempotency-Key"]
    jobs = db.query(AnalysisJob).filter_by(report_id=report.report_id).all()
    assert len(jobs) == 1
    assert jobs[0].max_attempts == settings.JOB_MAX_RETRIES
    assert jobs[0].queue_state == "PENDING"  # fake execute leaves state untouched


# ------------------------------------------------------------------ retries / DLQ

def _patch_pipeline(monkeypatch, worker_mod, fn):
    monkeypatch.setattr(worker_mod, "process_report_pipeline", fn)


def test_transient_retry_then_success(db, monkeypatch):
    from app.core.config import settings
    from app.services import pipeline_worker as worker
    import app.worker.tasks as tasks

    monkeypatch.setattr(settings, "JOB_RETRY_BACKOFF_BASE", 0)
    rid, _ = _seed_report(db)
    seen_states = []
    calls = {"n": 0}

    def stub(report_id, **_kw):
        calls["n"] += 1
        s = db.session_factory() if hasattr(db, "session_factory") else None
        from app.core.database import SessionLocal
        s2 = SessionLocal()
        try:
            job = _get_job(s2, report_id)
            seen_states.append((job.queue_state, job.next_retry_at))
            # wrapper already incremented attempt_count; do not double-count
            if calls["n"] == 1:
                s2.commit()
                raise tasks.TransientPipelineError("s3 timeout")
            job.queue_state = "SUCCESS"; job.next_retry_at = None
            s2.commit()
        finally:
            s2.close()
        return {"success": True}

    _patch_pipeline(monkeypatch, worker, stub)
    result = tasks.execute_report_job(rid)
    db.expire_all()
    job = _get_job(db, rid)
    assert result["success"] is True
    assert calls["n"] == 2
    assert seen_states[0][0] == "IN_PROGRESS"
    assert job.queue_state == "SUCCESS"
    assert job.queue_state == "SUCCESS"
    assert job.attempt_count == 2


def test_transient_exhaustion_dead_letters(db, monkeypatch):
    from app.core.config import settings
    from app.services import pipeline_worker as worker
    import app.worker.tasks as tasks
    from app.models.entities import AuditLog

    monkeypatch.setattr(settings, "JOB_RETRY_BACKOFF_BASE", 0)
    rid, _ = _seed_report(db, max_attempts=2)
    published = []
    monkeypatch.setattr(tasks, "_publish_dlq", lambda report_id, payload: published.append((report_id, payload)))

    def stub(report_id, **_kw):
        from app.core.database import SessionLocal
        s2 = SessionLocal()
        try:
            job = _get_job(s2, report_id)
            job.attempt_count = (job.attempt_count or 0) + 1
            s2.commit()
        finally:
            s2.close()
        raise tasks.TransientPipelineError("gemini 503")

    _patch_pipeline(monkeypatch, worker, stub)
    result = tasks.execute_report_job(rid)
    db.expire_all()
    job = _get_job(db, rid)
    assert result["success"] is False
    assert job.queue_state == "DEAD_LETTER"
    assert job.dead_lettered_at is not None
    assert "503" in (job.error_message or "")
    assert len(published) == 1 and published[0][0] == rid
    audits = db.query(AuditLog).filter_by(action_type="JOB_DEAD_LETTERED").all()
    assert any(str(rid) in (a.resource_ref or "") for a in audits)


def test_permanent_error_dead_letters_immediately(db, monkeypatch):
    from app.services import pipeline_worker as worker
    import app.worker.tasks as tasks

    rid, _ = _seed_report(db)
    monkeypatch.setattr(tasks, "_publish_dlq", lambda *a, **k: None)
    calls = {"n": 0}

    def stub(report_id, **_kw):
        calls["n"] += 1
        raise tasks.PermanentPipelineError("decryption auth tag failure")

    _patch_pipeline(monkeypatch, worker, stub)
    result = tasks.execute_report_job(rid)
    db.expire_all()
    job = _get_job(db, rid)
    assert result["success"] is False
    assert calls["n"] == 1
    assert job.queue_state == "DEAD_LETTER"


def test_backoff_monotonic_with_jitter_bounds(monkeypatch):
    from app.core.config import settings
    from app.worker.tasks import backoff_seconds

    monkeypatch.setattr(settings, "JOB_RETRY_BACKOFF_BASE", 10)
    assert 10 <= backoff_seconds(1) <= 20
    assert 20 <= backoff_seconds(2) <= 40
    assert backoff_seconds(3) >= 40


# ------------------------------------------------------------------ idempotent pipeline

def _patch_real_pipeline(monkeypatch, worker):
    calls = {"ocr": 0}
    def fake_ocr(*a, **k):
        calls["ocr"] += 1
        return {"text": "Patient Name: Jane Doe\nHemoglobin 13.5 g/dL", "confidence": 96.0,
                "page_count": 1, "page_confidences": [96.0], "extractor_mode": "plain_text",
                "is_flagged": False, "qc_reason": None}
    monkeypatch.setattr(worker.ocr_service, "extract_text_from_file", fake_ocr)
    monkeypatch.setattr(worker.ner_service, "extract_entities", lambda text: [{
        "entity_type": "LAB_PARAMETER", "parameter_name": "Hemoglobin", "raw_value": "13.5",
        "numeric_value": 13.5, "unit": "g/dL", "reference_low": 12.0, "reference_high": 17.5,
        "flag": "NORMAL", "confidence": 0.96, "char_offset_start": 0, "char_offset_end": 10,
        "icd10_code": None, "snomed_rxnorm": "718-7"}])
    monkeypatch.setattr(worker.disease_ml_service, "run_inference", lambda **kw: {
        "schema_version": "2.0", "models": {}, "rollup": {"triage_level": "routine", "drivers": []},
        "dengue": None, "malaria": None})
    monkeypatch.setattr(worker.gemini_service, "extract_lab_parameters_from_document", lambda **kw: [])
    monkeypatch.setattr(worker.gemini_service, "generate_clinical_insights",
                        lambda **kw: {"success": False})
    return calls


def test_pipeline_success_is_noop_on_redelivery(db, monkeypatch):
    from app.services import pipeline_worker as worker
    from app.models.entities import ClinicalEntity, RiskAssessment

    rid, _ = _seed_report(db)
    calls = _patch_real_pipeline(monkeypatch, worker)

    r1 = worker.process_report_pipeline(rid)
    assert r1["success"] is True, r1
    r2 = worker.process_report_pipeline(rid)
    assert r2["success"] is True and r2.get("already_completed") is True
    assert calls["ocr"] == 1
    assert db.query(ClinicalEntity).filter_by(report_id=rid).count() == 1
    assert db.query(RiskAssessment).filter_by(report_id=rid).count() == 1


def test_pipeline_rerun_after_partial_failure_no_duplicates(db, monkeypatch):
    from app.services import pipeline_worker as worker
    from app.models.entities import ClinicalEntity, RiskAssessment

    rid, _ = _seed_report(db)
    _patch_real_pipeline(monkeypatch, worker)
    r1 = worker.process_report_pipeline(rid)
    assert r1["success"] is True, r1

    # Simulate a partial/failed attempt state after rows were written.
    job = _get_job(db, rid)
    job.queue_state = "FAILED"; db.commit()

    r2 = worker.process_report_pipeline(rid)
    assert r2["success"] is True, r2
    db.expire_all()
    assert db.query(ClinicalEntity).filter_by(report_id=rid).count() == 1
    assert db.query(RiskAssessment).filter_by(report_id=rid).count() == 1


# ------------------------------------------------------------------ DLQ endpoints

def test_dlq_list_and_replay(client, db, monkeypatch):
    import app.worker.tasks as tasks
    from app.models.entities import AuditLog, LabReport

    doctor = _register(client, "doctor")
    patient = _register(client, "patient")
    rid, _job0 = _seed_report(db)
    job = _get_job(db, rid)
    job.queue_state = "DEAD_LETTER"; job.attempt_count = 3; job.max_attempts = 3
    job.error_message = "boom"; job.dead_lettered_at = datetime.now(timezone.utc)
    db.commit(); db.expunge(job)
    job = _get_job(db, rid)

    listed = client.get(f"{API}/reports/jobs/dlq", headers=_auth(doctor))
    assert listed.status_code == 200, listed.text
    mine = [j for j in listed.json() if j["report_id"] == rid]
    assert len(mine) == 1 and mine[0]["attempt_count"] == 3 and mine[0]["error_message"] == "boom"

    assert client.get(f"{API}/reports/jobs/dlq", headers=_auth(patient)).status_code == 403
    db.expire_all()

    seen = {}
    def fake_execute(report_id):
        seen["rid"] = report_id
        from app.core.database import SessionLocal
        s2 = SessionLocal()
        try:
            j = _get_job(s2, report_id); j.queue_state = "SUCCESS"; j.attempt_count = 1
            s2.commit()
        finally:
            s2.close()
        return {"success": True}
    monkeypatch.setattr(tasks, "execute_report_job", fake_execute)

    replay = client.post(f"{API}/reports/{rid}/retry", headers=_auth(doctor))
    assert replay.status_code == 200, replay.text
    assert replay.json()["report_id"] == rid
    assert seen["rid"] == rid
    db.expire_all()
    job = _get_job(db, rid)
    assert job.queue_state == "SUCCESS" and job.dead_lettered_at is None
    assert db.query(AuditLog).filter_by(action_type="JOB_REPLAY").count() >= 1


def test_retry_rejected_when_not_dead_letter(client, db):
    doctor = _register(client, "doctor")
    rid, job = _seed_report(db, queue_state="SUCCESS")
    r = client.post(f"{API}/reports/{rid}/retry", headers=_auth(doctor))
    assert r.status_code == 409


# ------------------------------------------------------------------ migration

def test_sqlite_migration_003_idempotent_preserves_rows(tmp_path):
    import sqlite3
    import importlib.util

    path = str(tmp_path / "legacy.db")
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE lab_reports (report_id VARCHAR PRIMARY KEY, file_uri VARCHAR NOT NULL)")
    conn.execute("CREATE TABLE analysis_jobs (job_id VARCHAR PRIMARY KEY, report_id VARCHAR NOT NULL, queue_state VARCHAR DEFAULT 'PENDING')")
    conn.execute("INSERT INTO lab_reports VALUES ('r1', '/tmp/x.enc')")
    conn.execute("INSERT INTO analysis_jobs VALUES ('j1', 'r1', 'SUCCESS')")
    conn.commit(); conn.close()

    mig_path = os.path.join(os.path.dirname(__file__), "..", "backend", "app", "migrations",
                            "003_async_job_reliability_sqlite.py")
    spec = importlib.util.spec_from_file_location("mig003", mig_path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.apply(path); mod.apply(path)

    conn = sqlite3.connect(path)
    lr = {r[1] for r in conn.execute("PRAGMA table_info(lab_reports)")}
    aj = {r[1] for r in conn.execute("PRAGMA table_info(analysis_jobs)")}
    assert {"file_sha256", "idempotency_key"} <= lr
    assert {"attempt_count", "max_attempts", "worker_task_id", "next_retry_at", "dead_lettered_at"} <= aj
    assert conn.execute("SELECT file_uri FROM lab_reports WHERE report_id='r1'").fetchone()[0] == "/tmp/x.enc"
    assert conn.execute("SELECT queue_state, attempt_count, max_attempts FROM analysis_jobs WHERE job_id='j1'").fetchone() == ("SUCCESS", 0, 3)
    conn.close()

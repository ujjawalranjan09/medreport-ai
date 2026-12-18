"""Durable report processing: retries with backoff, DLQ, idempotent states.

The Celery task and the inline fallback share ``execute_report_job``, which
owns the AnalysisJob state machine:

    PENDING -> IN_PROGRESS -> SUCCESS
    IN_PROGRESS -> RETRYING -> IN_PROGRESS -> ... -> DEAD_LETTER
    DEAD_LETTER -> (admin replay) -> PENDING

Transient errors (storage outage, DB OperationalError, Gemini 429/503,
connection resets) retry up to ``max_attempts`` with exponential backoff +
jitter; permanent errors (missing object, undecryptable blob, corrupt file,
vault failure) dead-letter immediately. ``process_report_pipeline` keeps its
legacy no-raise contract for existing callers/tests; the queue path opts into
``raise_on_error=True`` so errors surface here for classification.
"""
from __future__ import annotations

import logging
import random
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

from app.core.config import settings
from app.core.database import SessionLocal
from app.models.entities import AnalysisJob, LabReport

logger = logging.getLogger(__name__)


class TransientPipelineError(RuntimeError):
    """Retryable: S3/DB/Gemini 429/503/network exhaustion."""


class PermanentPipelineError(RuntimeError):
    """Not retryable: corrupt file, missing object, decrypt failure."""


_TRANSIENT_HINTS = ("429", "503", "timeout", "timed out", "connection", "temporarily",
                    "rate limit", "overloaded", "unavailable", "econnreset", "reset by peer")


def classify_error(exc: BaseException) -> str:
    """Return 'transient' or 'permanent' for a pipeline failure."""
    if isinstance(exc, TransientPipelineError):
        return "transient"
    if isinstance(exc, PermanentPipelineError):
        return "permanent"
    if isinstance(exc, FileNotFoundError):
        return "permanent"
    name = type(exc).__name__.lower()
    if "operationalerror" in name or "interfaceerror" in name:
        return "transient"
    msg = str(exc).lower()
    if any(h in msg for h in _TRANSIENT_HINTS):
        return "transient"
    if any(h in msg for h in ("decrypt", "auth tag", "corrupt", "does not match",
                              "unsupported file", "vault")):
        return "permanent"
    return "permanent"


def backoff_seconds(attempt: int) -> float:
    """Exponential backoff with full jitter: base * 2^(attempt-1), +[0, base*2^(a-1)].

    attempt=1 -> [base, 2*base]; attempt relative to JOB_RETRY_BACKOFF_BASE.
    """
    base = max(0, settings.JOB_RETRY_BACKOFF_BASE)
    if base == 0:
        return 0.0
    cap = base * (2 ** max(0, attempt - 1))
    return cap + random.uniform(0, cap)


def _publish_dlq(report_id: str, payload: dict) -> None:
    """Best-effort publish to the reports.dlq queue (Celery mode only).

    The DB row (queue_state=DEAD_LETTER) is the durable record; a broker
    outage must never fail dead-lettering itself.
    """
    if settings.TASK_QUEUE_MODE != "celery":
        return
    try:
        from app.worker.celery_app import celery_app

        celery_app.send_task("app.worker.tasks.dead_letter_report",
                             args=[report_id, payload], queue="reports.dlq")
    except Exception:
        logger.exception("DLQ publish failed for report %s (DB row is durable)", report_id)


def _load_job(db, report_id: str):
    return db.query(AnalysisJob).filter_by(report_id=report_id).first()


def _dead_letter(db, report: LabReport, job: AnalysisJob, error: str, actor: str | None = None) -> None:
    from app.services.audit_service import AuditLogService

    job.queue_state = "DEAD_LETTER"
    job.dead_lettered_at = datetime.now(timezone.utc)
    job.error_message = error[:2000]
    job.finished_at = datetime.now(timezone.utc)
    if report is not None:
        report.status = "FAILED"
    db.flush()
    AuditLogService.log_event(
        db, action_type="JOB_DEAD_LETTERED", resource_ref=f"report:{report.report_id}" if report else "report:unknown",
        actor_id=actor, details={"error": error[:500], "attempt_count": job.attempt_count,
                                 "max_attempts": job.max_attempts})
    payload = {"report_id": report.report_id if report else None,
               "job_id": job.job_id, "error": error[:500],
               "attempt_count": job.attempt_count, "max_attempts": job.max_attempts,
               "dead_lettered_at": job.dead_lettered_at.isoformat() if job.dead_lettered_at else None}
    db.commit()
    _publish_dlq(report.report_id if report else "", payload)


def execute_report_job(report_id: str) -> dict:
    """Run the pipeline once, classifying failures into retry/DLQ.

    Returns {"success": bool, ...}; never raises for pipeline errors.
    Transient failures schedule a Celery retry (celery mode) or an inline
    sleep-and-retry (inline mode) until max_attempts is exhausted.
    """
    from app.services import pipeline_worker as _pipeline_mod
    process_report_pipeline = _pipeline_mod.process_report_pipeline

    last_exc: BaseException | None = None
    for attempt in range(1, (settings.JOB_MAX_RETRIES or 3) + 1):
        db = SessionLocal()
        try:
            job = _load_job(db, report_id)
            report = db.query(LabReport).filter_by(report_id=report_id).first()
            if report is None:
                logger.warning("execute_report_job: unknown report %s", report_id)
                return {"success": False, "error": f"report {report_id} not found"}
            if job is None:
                job = AnalysisJob(report_id=report_id, max_attempts=settings.JOB_MAX_RETRIES)
                db.add(job); db.flush()
            if job.queue_state == "SUCCESS":
                return {"success": True, "already_completed": True, "report_id": report_id}
            if job.queue_state == "IN_PROGRESS" and attempt > 1:
                pass  # redelivery after worker loss: pipeline deletes partials first

            job.attempt_count = (job.attempt_count or 0) + 1
            job.queue_state = "IN_PROGRESS"
            job.next_retry_at = None
            job.started_at = datetime.now(timezone.utc)
            db.commit()
            current_attempt = job.attempt_count
            max_attempts = job.max_attempts or settings.JOB_MAX_RETRIES
        finally:
            db.close()

        try:
            result = process_report_pipeline(report_id, raise_on_error=True)
        except BaseException as exc:  # classification boundary
            last_exc = exc
            kind = classify_error(exc)
            db = SessionLocal()
            try:
                job = _load_job(db, report_id)
                report = db.query(LabReport).filter_by(report_id=report_id).first()
                if job is not None and kind == "transient" and current_attempt < max_attempts:
                    delay = backoff_seconds(current_attempt)
                    job.queue_state = "RETRYING"
                    job.error_message = str(exc)[:2000]
                    job.next_retry_at = datetime.now(timezone.utc) + timedelta(seconds=delay)
                    db.commit()
                    if settings.TASK_QUEUE_MODE == "celery":
                        _celery_retry(report_id, delay, exc)
                    elif delay:
                        time.sleep(min(delay, 60))
                    continue
                if job is not None:
                    _dead_letter(db, report, job,
                                 f"{kind}: {exc}", actor=report.uploaded_by if report else None)
                return {"success": False, "error": str(exc), "dead_lettered": True}
            finally:
                db.close()
        if isinstance(result, dict) and result.get("success"):
            return result
        # Legacy no-raise path returned a failure dict without raising.
        err = (result or {}).get("error", "pipeline failed")
        last_exc = RuntimeError(str(err))
        db = SessionLocal()
        try:
            job = _load_job(db, report_id)
            report = db.query(LabReport).filter_by(report_id=report_id).first()
            if job is not None and classify_error(last_exc) == "transient" and current_attempt < max_attempts:
                delay = backoff_seconds(current_attempt)
                job.queue_state = "RETRYING"; job.error_message = str(err)[:2000]
                job.next_retry_at = datetime.now(timezone.utc) + timedelta(seconds=delay)
                db.commit()
                if settings.TASK_QUEUE_MODE == "celery":
                    _celery_retry(report_id, delay, last_exc)
                elif delay:
                    time.sleep(min(delay, 60))
                continue
            if job is not None:
                _dead_letter(db, report, job, str(err), actor=report.uploaded_by if report else None)
            return {"success": False, "error": str(err), "dead_lettered": True}
        finally:
            db.close()
    return {"success": False, "error": str(last_exc) if last_exc else "exhausted"}


def _celery_retry(report_id: str, delay: float, exc: BaseException) -> None:
    try:
        from app.worker.celery_app import celery_app

        process_report_task.apply_async(args=[report_id], countdown=delay, queue="reports")
    except Exception:
        logger.exception("celery retry dispatch failed for %s", report_id)


def enqueue_report_job(report_id: str) -> Optional[str]:
    """Dispatch to Celery in celery mode; run inline otherwise. Returns task id if any."""
    if settings.TASK_QUEUE_MODE == "celery":
        try:
            from app.worker.celery_app import celery_app

            res = celery_app.send_task("app.worker.tasks.process_report_task",
                                       args=[report_id], queue="reports")
            task_id = getattr(res, "id", None)
            if task_id:
                db = SessionLocal()
                try:
                    job = _load_job(db, report_id)
                    if job is not None:
                        job.worker_task_id = task_id; db.commit()
                finally:
                    db.close()
            return task_id
        except Exception:
            logger.exception("celery dispatch failed for %s; falling back to inline", report_id)
    execute_report_job(report_id)
    return None


def replay_dead_letter(report_id: str, actor_id: str | None = None) -> dict:
    """Reset a DEAD_LETTER/FAILED job to PENDING and re-enqueue (audited)."""
    from app.services.audit_service import AuditLogService

    db = SessionLocal()
    try:
        job = _load_job(db, report_id)
        report = db.query(LabReport).filter_by(report_id=report_id).first()
        if report is None:
            return {"success": False, "error": "report not found", "status_code": 404}
        if job is None:
            return {"success": False, "error": "no analysis job for report", "status_code": 404}
        if job.queue_state not in ("DEAD_LETTER", "FAILED"):
            return {"success": False, "error": f"job is {job.queue_state}, not replayable",
                    "status_code": 409}
        job.queue_state = "PENDING"; job.attempt_count = 0; job.error_message = None
        job.next_retry_at = None; job.dead_lettered_at = None; job.finished_at = None
        if job.max_attempts is None:
            job.max_attempts = settings.JOB_MAX_RETRIES
        report.status = "QUEUED"
        db.flush()
        AuditLogService.log_event(db, action_type="JOB_REPLAY", resource_ref=f"report:{report_id}",
                                  actor_id=actor_id, details={"job_id": job.job_id})
        db.commit()
        job_id = job.job_id
    finally:
        db.close()
    enqueue_report_job(report_id)
    return {"success": True, "report_id": report_id, "job_id": job_id, "status": "PENDING"}


# ---------------------------------------------------------------- celery binding

try:
    from app.worker.celery_app import celery_app

    @celery_app.task(name="app.worker.tasks.process_report_task", bind=True,
                     acks_late=True, reject_on_worker_lost=True)
    def process_report_task(self, report_id: str):
        db = SessionLocal()
        try:
            job = _load_job(db, report_id)
            if job is not None:
                job.worker_task_id = self.request.id; db.commit()
        finally:
            db.close()
        return execute_report_job(report_id)

    @celery_app.task(name="app.worker.tasks.dead_letter_report")
    def dead_letter_report(report_id: str, payload: dict):
        logger.warning("DLQ message for report %s: %s", report_id, payload)
        return payload
except Exception:  # celery unavailable (tests/native) — inline path still works
    celery_app = None  # type: ignore
    process_report_task = None  # type: ignore
    dead_letter_report = None  # type: ignore

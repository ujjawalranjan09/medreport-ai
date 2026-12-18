import hashlib
import os
import uuid
from datetime import datetime, timezone
from typing import List, Optional
from fastapi import APIRouter, Depends, UploadFile, File, Form, Header, HTTPException, status
from fastapi.responses import Response
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from app.core.database import get_db
from app.core.config import settings
from app.core.encryption import encrypt_file_data
from app.core.deps import get_current_user, require_role
from app.models.entities import User, Patient, LabReport, AnalysisJob, ConsentRecord, RiskAssessment, CriticalAlert, FHIRExport, ClinicalEntity, ClinicianOverride
from pydantic import BaseModel, Field
from typing import Optional as _Opt
from app.services.audit_service import AuditLogService
from app.services.storage_service import get_storage_backend
from app.services.fhir_service import FHIRExportService
from app.schemas.schemas import ClinicalSignOff, ReportDetailResponse

# NOTE: pipeline import stays lazy (app.worker.tasks imports pipeline lazily)
# so this router never pulls OCR/ML at import. enqueue_report_job is the seam.

router = APIRouter(prefix="/reports", tags=["Reports & AI Pipeline"])

SUPPORTED_REPORT_EXTENSIONS = {
    ".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp",
    ".docx", ".xlsx", ".csv", ".tsv", ".txt", ".json", ".md",
}

_OFFICE_ZIP = b"PK\x03\x04"
_MAGIC_BY_EXT = {
    ".pdf": (b"%PDF-",),
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".webp": (b"RIFF",),  # plus WEBP marker at bytes 8:12, checked separately
    ".tif": (b"II*\x00", b"MM\x00*"),
    ".tiff": (b"II*\x00", b"MM\x00*"),
    ".bmp": (b"BM",),
    ".docx": (_OFFICE_ZIP,),
    ".xlsx": (_OFFICE_ZIP,),
}


def _validate_report_upload(filename: str, raw_bytes: bytes) -> str:
    """Extension + magic-byte gate at upload; returns normalized extension.

    Legacy .xls is rejected with a clear 400 (openpyxl cannot read it).
    Text formats (.csv/.tsv/.txt/.json/.md) share no magic bytes, so an
    embedded NUL in the first chunk is the only corruption signal checked.
    """
    ext = os.path.splitext(filename or "")[1].lower()
    if ext == ".xls":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Legacy .xls format not supported; please upload .xlsx or .csv instead.",
        )
    if ext not in SUPPORTED_REPORT_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported file type '{ext or '(none)'}'. Supported formats: "
                + ", ".join(sorted(SUPPORTED_REPORT_EXTENSIONS))
                + "."
            ),
        )
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    magics = _MAGIC_BY_EXT.get(ext)
    if magics:
        if ext == ".webp":
            ok = raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP"
        else:
            ok = raw_bytes.startswith(magics)
        if not ok:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"File content does not match its '{ext}' extension (corrupt or mislabeled upload).",
            )
    elif b"\x00" in raw_bytes[:8192]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File content does not match its '{ext}' extension (binary data in a text upload).",
        )
    return ext

@router.get("/jobs/dlq")
def list_dead_letter_jobs(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["lab_staff", "doctor", "compliance"])),
):
    """Dead-letter queue inspection: retry-exhausted / permanently failed jobs."""
    jobs = (db.query(AnalysisJob)
            .filter(AnalysisJob.queue_state == "DEAD_LETTER")
            .order_by(AnalysisJob.dead_lettered_at.desc()).all())
    return [{
        "job_id": j.job_id, "report_id": j.report_id, "queue_state": j.queue_state,
        "attempt_count": j.attempt_count, "max_attempts": j.max_attempts,
        "error_message": j.error_message,
        "dead_lettered_at": j.dead_lettered_at.isoformat() if j.dead_lettered_at else None,
        "worker_task_id": j.worker_task_id,
    } for j in jobs]


@router.post("/{report_id}/retry")
def retry_report(
    report_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["lab_staff", "doctor", "compliance"])),
):
    """Replay a DEAD_LETTER/FAILED job: reset to PENDING, audit, re-enqueue."""
    import app.worker.tasks as _tasks

    result = _tasks.replay_dead_letter(report_id, actor_id=current_user.user_id)
    if not result.get("success"):
        raise HTTPException(status_code=result.get("status_code", 400), detail=result.get("error"))
    return {"report_id": report_id, "job_id": result["job_id"], "status": "PENDING",
            "message": "Job reset to PENDING and re-enqueued."}


@router.post("/upload")
async def upload_report(
    file: UploadFile = File(...),
    patient_id: str = Form(...),
    ocr_lang: str = Form("eng+hin"),
    idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key"),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["lab_staff", "doctor", "patient"]))
):
    """
    FR-5, FR-6: Validates MIME type, enforces DPDP consent check, stores encrypted file (AES-256),
    and enqueues pipeline job returning job_id.

    Idempotency-Key (optional): a replay with the same key returns the existing
    report/job without storing or enqueueing again. Without a key, every upload
    is a new report (no automatic content dedupe).
    """
    # 0. Idempotency replay (header-only policy)
    if idempotency_key:
        existing = db.query(LabReport).filter(LabReport.idempotency_key == idempotency_key).first()
        if existing is not None:
            job0 = db.query(AnalysisJob).filter(AnalysisJob.report_id == existing.report_id).first()
            return {"message": "Idempotent replay; existing report returned.",
                    "report_id": existing.report_id,
                    "job_id": job0.job_id if job0 else None,
                    "status": existing.status}

    # 1. DPDP Consent Check (FR-11)
    consent = db.query(ConsentRecord).filter(
        ConsentRecord.patient_id == patient_id,
        ConsentRecord.status == "GRANTED"
    ).first()
    if not consent:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="DPDP Act 2023 Consent not granted or revoked for this patient."
        )

    # 2. File validation: extension + magic bytes, up to 50MB
    raw_bytes = await file.read()
    if len(raw_bytes) > 50 * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File size exceeds maximum permitted limit of 50 MB."
        )
    _validate_report_upload(file.filename or "", raw_bytes)

    # 3. Encrypt at rest using AES-256 (FR-6), store via pluggable backend
    encrypted_bytes = encrypt_file_data(raw_bytes)
    report_id = str(uuid.uuid4())
    stored_uri = get_storage_backend().put_bytes(f"{report_id}.enc", encrypted_bytes)

    # 4. Save DB records
    report = LabReport(
        report_id=report_id,
        patient_id=patient_id,
        uploaded_by=current_user.user_id,
        file_uri=stored_uri,
        file_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        idempotency_key=idempotency_key,
        original_filename=file.filename or "medical_report.pdf",
        ocr_lang=ocr_lang,
        status="QUEUED"
    )
    db.add(report)

    job = AnalysisJob(
        report_id=report_id,
        queue_state="PENDING",
        max_attempts=settings.JOB_MAX_RETRIES,
    )
    db.add(job)
    try:
        db.commit()
    except IntegrityError:
        # Concurrent duplicate Idempotency-Key won the race; return its report.
        db.rollback()
        if idempotency_key:
            existing = db.query(LabReport).filter(LabReport.idempotency_key == idempotency_key).first()
            if existing is not None:
                job0 = db.query(AnalysisJob).filter(AnalysisJob.report_id == existing.report_id).first()
                return {"message": "Idempotent replay; existing report returned.",
                        "report_id": existing.report_id,
                        "job_id": job0.job_id if job0 else None,
                        "status": existing.status}
        raise
    db.refresh(report)
    db.refresh(job)

    # 5. Append Hash-Chained Audit Log (FR-28, FR-29)
    AuditLogService.log_event(
        db,
        action_type="UPLOAD",
        resource_ref=f"report:{report_id}",
        actor_id=current_user.user_id,
        details={"filename": file.filename, "file_size": len(raw_bytes),
                 "file_sha256": report.file_sha256, "storage_backend": settings.STORAGE_BACKEND}
    )

    # 6. Enqueue analysis job (durable queue in celery mode, inline otherwise)
    import app.worker.tasks as _tasks
    task_id = _tasks.enqueue_report_job(report_id)
    if task_id:
        job.worker_task_id = task_id
        db.commit()

    return {
        "message": "Report uploaded successfully. Async analysis started.",
        "report_id": report_id,
        "job_id": job.job_id,
        "status": "QUEUED"
    }

@router.get("")
def list_reports(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Role-specific report listing (PostgreSQL RLS enforcement - FR-2, FR-3).
    Patients see only their reports; Doctors and Lab Staff see patient reports.
    """
    query = db.query(LabReport)
    if current_user.role == "patient":
        if not current_user.patient_profile:
            return []
        query = query.filter(LabReport.patient_id == current_user.patient_profile.patient_id)
        
    reports = query.order_by(LabReport.created_at.desc()).all()
    results = []
    for r in reports:
        patient_user = r.patient.user if r.patient else None
        risk = r.risk_assessment
        results.append({
            "report_id": r.report_id,
            "patient_id": r.patient_id,
            "patient_name": patient_user.full_name if patient_user else "Unknown Patient",
            "original_filename": r.original_filename,
            "ocr_lang": r.ocr_lang,
            "status": r.status,
            "qc_flagged": r.qc_flagged,
            "qc_reason": r.qc_reason,
            "created_at": r.created_at,
            "composite_score": risk.composite_0_100 if risk else None,
            "triage_index": getattr(risk, "triage_index", None) if risk else None,
            "triage_level": getattr(risk, "triage_level", None) if risk else None,
            "risk_tier": risk.risk_tier if risk else None,
            "clinician_signed_off": risk.clinician_signed_off if risk else False
        })
    return results

FLAG_SEVERITY = {
    "NORMAL": 0,
    "LOW": 1,
    "HIGH": 1,
    "CRITICAL_LOW": 2,
    "CRITICAL_HIGH": 2,
}

TIER_SEVERITY = {"Low": 0, "Moderate": 1, "High": 2, "Critical": 3, "Unknown": -1}


def _legacy_provenance(risk) -> dict:
    """Mark pre-migration rows honestly (plan Task 9): old blended scores are
    labelled `legacy/synthetic-xgboost-retired`, never silently republished."""
    prov = dict(getattr(risk, "provenance", None) or {})
    if prov.get("method"):
        return prov
    if getattr(risk, "xgb_score", None) is not None or getattr(risk, "composite_0_100", None) is not None:
        prov = {**prov, "legacy_score_label": "legacy/synthetic-xgboost-retired",
                "note": "Historical blended score from the retired synthetic XGBoost service; shown for audit only, not a current triage score."}
    return prov

@router.get("/compare")
def compare_reports(
    report_a: str,
    report_b: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["doctor"]))
):
    """
    Side-by-side comparison of two reports for the same patient, with per-biomarker
    deltas and improvement/worsening status flags. Baseline = older report.
    """
    ra = db.query(LabReport).filter(LabReport.report_id == report_a).first()
    rb = db.query(LabReport).filter(LabReport.report_id == report_b).first()
    if not ra or not rb:
        raise HTTPException(status_code=404, detail="One or both reports not found")
    if ra.patient_id != rb.patient_id:
        raise HTTPException(status_code=400, detail="Reports belong to different patients")
    if not ra.created_at or not rb.created_at:
        raise HTTPException(status_code=400, detail="Reports have no timestamps")

    baseline, current = (ra, rb) if ra.created_at <= rb.created_at else (rb, ra)

    def entity_map(report):
        return {e.parameter_name: e for e in report.entities if e.parameter_name}

    base_map = entity_map(baseline)
    curr_map = entity_map(current)

    rows = []
    for name in sorted(set(base_map) | set(curr_map)):
        be = base_map.get(name)
        ce = curr_map.get(name)
        if be is None:
            status_flag = "NEW"
        elif ce is None:
            status_flag = "REMOVED"
        else:
            b_sev = FLAG_SEVERITY.get(be.flag or "NORMAL", 1)
            c_sev = FLAG_SEVERITY.get(ce.flag or "NORMAL", 1)
            if c_sev < b_sev:
                status_flag = "IMPROVED"
            elif c_sev > b_sev:
                status_flag = "WORSENED"
            else:
                status_flag = "STABLE"

        delta = delta_pct = None
        if be is not None and ce is not None and be.numeric_value is not None and ce.numeric_value is not None:
            delta = round(ce.numeric_value - be.numeric_value, 3)
            if be.numeric_value != 0:
                delta_pct = round((ce.numeric_value - be.numeric_value) / abs(be.numeric_value) * 100, 1)

        rows.append({
            "parameter_name": name,
            "unit": (ce.unit if ce and ce.unit else (be.unit if be else None)),
            "baseline_value": be.numeric_value if be else None,
            "baseline_flag": be.flag if be else None,
            "baseline_reference_low": be.reference_low if be else None,
            "baseline_reference_high": be.reference_high if be else None,
            "current_value": ce.numeric_value if ce else None,
            "current_flag": ce.flag if ce else None,
            "delta": delta,
            "delta_pct": delta_pct,
            "status": status_flag
        })

    def risk_side(report):
        risk = report.risk_assessment
        return {
            "report_id": report.report_id,
            "date": report.created_at.isoformat(),
            "filename": report.original_filename,
            "composite_score": risk.composite_0_100 if risk else None,
            "triage_index": getattr(risk, "triage_index", None) if risk else None,
            "triage_level": getattr(risk, "triage_level", None) if risk else None,
            "risk_tier": risk.risk_tier if risk else None
        }

    base_risk = risk_side(baseline)
    curr_risk = risk_side(current)
    risk_delta = risk_direction = None
    if base_risk["composite_score"] is not None and curr_risk["composite_score"] is not None:
        risk_delta = round(curr_risk["composite_score"] - base_risk["composite_score"], 2)
    if base_risk["risk_tier"] and curr_risk["risk_tier"]:
        b_sev = TIER_SEVERITY.get(base_risk["risk_tier"], 0)
        c_sev = TIER_SEVERITY.get(curr_risk["risk_tier"], 0)
        risk_direction = "IMPROVED" if c_sev < b_sev else "WORSENED" if c_sev > b_sev else "STABLE"

    AuditLogService.log_event(
        db,
        action_type="REPORT_COMPARE",
        resource_ref=f"report:{baseline.report_id}",
        actor_id=current_user.user_id,
        details={"compared_with": current.report_id}
    )

    return {
        "patient_id": baseline.patient_id,
        "baseline": base_risk,
        "current": curr_risk,
        "risk_delta": risk_delta,
        "risk_direction": risk_direction,
        "rows": rows
    }

@router.get("/{report_id}", response_model=ReportDetailResponse)
def get_report_details(
    report_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    report = db.query(LabReport).filter(LabReport.report_id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")
        
    if current_user.role == "patient" and (not current_user.patient_profile or current_user.patient_profile.patient_id != report.patient_id):
        raise HTTPException(status_code=403, detail="Forbidden: You can only access your own reports.")

    # Audit view
    AuditLogService.log_event(
        db,
        action_type="VIEW",
        resource_ref=f"report:{report_id}",
        actor_id=current_user.user_id,
        details={"viewed_role": current_user.role}
    )

    entities = [
        {
            "entity_id": e.entity_id,
            "entity_type": e.entity_type,
            "parameter_name": e.parameter_name,
            "raw_value": e.raw_value,
            "numeric_value": e.numeric_value,
            "unit": e.unit,
            "reference_low": e.reference_low,
            "reference_high": e.reference_high,
            "flag": e.flag,
            "icd10_code": e.icd10_code,
                    "snomed_rxnorm": e.snomed_rxnorm,
                    "confidence": e.confidence,
                    "qc_verified": bool(getattr(e, "qc_verified", False)),
                    "qc_edited_by": getattr(e, "qc_edited_by", None),
                    "original_raw_value": getattr(e, "original_raw_value", None),
                }
                for e in report.entities
            ]

    risk = report.risk_assessment
    risk_data = None
    dengue_pred = None
    malaria_pred = None
    disease_ml = None
    if risk:
        shap_list = [
            {
                "feature_name": s.feature_name,
                "feature_value": s.feature_value,
                "shap_value": s.shap_value,
                "rank_order": s.rank_order
            }
            for s in sorted(risk.shap_explanations, key=lambda x: x.rank_order)
        ]
        alerts = [
            {
                "alert_id": a.alert_id,
                "parameter_name": a.parameter_name,
                "severity": a.severity,
                "message": a.message,
                "ack_at": a.ack_at,
                "details": getattr(a, "details", None)
            }
            for a in risk.critical_alerts
        ]
        from app.ml.disease_ml_service import SCHEMA_VERSION, disease_ml_service

        dengue_pred = (risk.gemini_insights or {}).get("disease_ml_results") if risk else None
        # A cached v1 blob has no schema_version. Re-infer rather than render an
        # envelope the current cards cannot read.
        if not (isinstance(dengue_pred, dict)
                and dengue_pred.get("schema_version") == SCHEMA_VERSION) and entities:
            try:
                dengue_pred = disease_ml_service.run_inference(
                    entities=entities, demographics=_known_demographics(report))
                if risk:
                    if not risk.gemini_insights or not isinstance(risk.gemini_insights, dict):
                        risk.gemini_insights = {}
                    # Update cache
                    insights_copy = dict(risk.gemini_insights)
                    insights_copy["disease_ml_results"] = dengue_pred
                    risk.gemini_insights = insights_copy
                    db.commit()
            except Exception:
                pass

        disease_ml = dengue_pred if isinstance(dengue_pred, dict) else None
        # `run_inference` returns the v2 envelope *plus* the untouched pre-registry
        # `dengue`/`malaria` dicts, so this top-level read is the legacy alias by design, not a
        # v1 leftover. The v2 block for the same head lives at disease_ml["models"]["malaria"].
        malaria_pred = disease_ml.get("malaria") if disease_ml else None

        risk_data = {
            "assessment_id": risk.assessment_id,
            "rule_score": risk.rule_score,
            "xgb_score": risk.xgb_score,
            "composite_score": risk.composite_0_100,
            "triage_index": getattr(risk, "triage_index", None),
            "triage_level": getattr(risk, "triage_level", None),
            "rule_status": getattr(risk, "rule_status", None),
            "table_version": getattr(risk, "table_version", None),
            "rule_coverage": getattr(risk, "rule_coverage", None),
            "rule_flags": getattr(risk, "rule_flags", None),
            "abstained": bool(getattr(risk, "abstained", False)),
            "provenance": _legacy_provenance(risk),
            "risk_tier": risk.risk_tier,
            "rule_triggers": risk.rule_triggers or [],
            "gemini_insights": risk.gemini_insights,
            "disease_ml": disease_ml,
            # Deprecated aliases: `dengue_prediction` has carried the whole blob since
            # v1 and the frontend's fallback chain still reads it. One release only.
            "dengue_prediction": dengue_pred,
            "malaria_prediction": malaria_pred,
            "shap_explanations": shap_list,
            "critical_alerts": alerts,
            "clinician_signed_off": risk.clinician_signed_off,
            "clinician_notes": risk.clinician_notes,
            "model_versions": getattr(risk, "model_versions", None),
            "regulatory_classification": getattr(risk, "regulatory_classification", None),
        }

    return {
        "report_id": report.report_id,
        "patient_id": report.patient_id,
        "patient_name": report.patient.user.full_name if report.patient and report.patient.user else "Patient",
        "hospital_mrn": report.patient.hospital_mrn if report.patient else None,
        "original_filename": report.original_filename,
        "status": report.status,
        "ocr_confidence": report.analysis_job.ocr_confidence if report.analysis_job else None,
        "latency_ms": report.analysis_job.latency_ms if report.analysis_job else None,
        "qc_flagged": report.qc_flagged,
        "qc_reason": report.qc_reason,
        "entities": entities,
        "risk_assessment": risk_data,
        "disease_ml": disease_ml,
        "dengue_prediction": dengue_pred,
        "malaria_prediction": malaria_pred,
        "created_at": report.created_at
    }

def _known_demographics(report: LabReport) -> dict:
    """Age and sex from the patient profile; see `demographics_from_patient`."""
    from app.ml.disease_ml_service import demographics_from_patient
    return demographics_from_patient(report.patient, report.created_at)


@router.get("/{report_id}/summary-pdf")
def export_patient_summary_pdf(
    report_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Downloadable patient-friendly summary PDF (plain-language narrative,
    risk tier, abnormal markers, next steps).
    """
    report = db.query(LabReport).filter(LabReport.report_id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")

    if current_user.role == "patient" and (not current_user.patient_profile or current_user.patient_profile.patient_id != report.patient_id):
        raise HTTPException(status_code=403, detail="Forbidden: You can only access your own reports.")

    from app.services.pdf_service import build_patient_summary_pdf

    risk = report.risk_assessment
    entities = [
        {
            "parameter_name": e.parameter_name,
            "numeric_value": e.numeric_value,
            "unit": e.unit,
            "reference_low": e.reference_low,
            "reference_high": e.reference_high,
            "flag": e.flag
        }
        for e in report.entities
    ]

    data = {
        "patient_name": report.patient.user.full_name if report.patient and report.patient.user else "Patient",
        "hospital_mrn": report.patient.hospital_mrn if report.patient else None,
        "report_date": report.created_at.strftime("%Y-%m-%d") if report.created_at else None,
        "original_filename": report.original_filename,
        "risk_tier": risk.risk_tier if risk else None,
        "composite_score": risk.composite_0_100 if risk else None,
            "triage_index": getattr(risk, "triage_index", None) if risk else None,
            "triage_level": getattr(risk, "triage_level", None) if risk else None,
        "insights": (risk.gemini_insights or {}) if risk else {},
        "entities": entities,
        "signed_off": bool(risk.clinician_signed_off) if risk else False
    }

    pdf_bytes = build_patient_summary_pdf(data)

    AuditLogService.log_event(
        db,
        action_type="SUMMARY_EXPORT",
        resource_ref=f"report:{report_id}",
        actor_id=current_user.user_id,
        details={"format": "pdf"}
    )

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="summary-{report_id[:8]}.pdf"'}
    )

@router.post("/{report_id}/signoff")
def sign_off_report(
    report_id: str,
    signoff: ClinicalSignOff,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["doctor"]))
):
    """
    Clinician sign-off notes and verification (FR-23).
    """
    report = db.query(LabReport).filter(LabReport.report_id == report_id).first()
    if not report or not report.risk_assessment:
        raise HTTPException(status_code=404, detail="Report or assessment not found")
        
    assessment = report.risk_assessment
    assessment.clinician_signed_off = True
    assessment.clinician_notes = signoff.clinician_notes
    assessment.signed_off_by = current_user.user_id
    assessment.signed_off_at = datetime.now(timezone.utc)
    db.commit()

    AuditLogService.log_event(
        db,
        action_type="SIGN_OFF",
        resource_ref=f"assessment:{assessment.assessment_id}",
        actor_id=current_user.user_id,
        details={"notes": signoff.clinician_notes}
    )

    return {"message": "Clinician sign-off recorded successfully."}

@router.get("/{report_id}/fhir")
def export_fhir_r4(
    report_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["doctor", "lab_staff", "compliance"]))
):
    """
    HL7 FHIR R4 DiagnosticReport & Observation Bundle Export (FR-27).
    """
    report = db.query(LabReport).filter(LabReport.report_id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")
        
    patient = report.patient
    entities = [
        {
            "entity_type": e.entity_type,
            "parameter_name": e.parameter_name,
            "numeric_value": e.numeric_value,
            "unit": e.unit,
            "reference_low": e.reference_low,
            "reference_high": e.reference_high,
            "flag": e.flag,
            "snomed_rxnorm": e.snomed_rxnorm
        }
        for e in report.entities
    ]

    risk_summary = {
        "composite_score": report.risk_assessment.composite_0_100 if report.risk_assessment else None,
        "triage_index": (getattr(report.risk_assessment, "triage_index", None) if report.risk_assessment else None),
        "triage_level": (getattr(report.risk_assessment, "triage_level", None) if report.risk_assessment else None),
        "rule_status": (getattr(report.risk_assessment, "rule_status", None) if report.risk_assessment else None),
        "abstained": bool(getattr(report.risk_assessment, "abstained", False)) if report.risk_assessment else True,
        "rule_flags": (getattr(report.risk_assessment, "rule_flags", None) if report.risk_assessment else None),
        "risk_tier": report.risk_assessment.risk_tier if report.risk_assessment else None,
        "rule_score": report.risk_assessment.rule_score if report.risk_assessment else None,
        "xgb_score": report.risk_assessment.xgb_score if report.risk_assessment else None,
        # The cached v2 envelope, so the bundle carries one RiskAssessment per head instead of a
        # single blended number. Absent (empty dict) for reports scored before the registry, and
        # the serializer emits no RiskAssessment rather than inventing one.
        "disease_ml": ((report.risk_assessment.gemini_insights or {}).get("disease_ml_results")
                       if report.risk_assessment else None) or {},
    }

    bundle = FHIRExportService.generate_diagnostic_report_bundle(
        report_id=report.report_id,
        patient_id=patient.patient_id,
        patient_name=patient.user.full_name if patient.user else "Patient",
        patient_gender=patient.sex or "unknown",
        dob_year=patient.dob_year or 1990,
        entities=entities,
        risk_summary=risk_summary
    )

    # Persist FHIR Export record
    fhir_rec = FHIRExport(
        report_id=report_id,
        bundle_type="DiagnosticReportLab",
        exported_by=current_user.user_id,
        bundle_json=bundle
    )
    db.add(fhir_rec)
    db.commit()

    AuditLogService.log_event(
        db,
        action_type="FHIR_EXPORT",
        resource_ref=f"report:{report_id}",
        actor_id=current_user.user_id,
        details={"bundle_id": bundle["id"]}
    )

    return bundle

@router.post("/{report_id}/analyze-gemini")
def reanalyze_with_gemini(
    report_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    On-demand re-analysis or initial analysis with Gemini API.
    """
    report = db.query(LabReport).filter(LabReport.report_id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")

    if current_user.role == "patient" and (not current_user.patient_profile or current_user.patient_profile.patient_id != report.patient_id):
        raise HTTPException(status_code=403, detail="Forbidden: You can only access your own reports.")

    from app.services.gemini_service import gemini_service
    entities = [
        {
            # `entity_type` is what `run_inference` filters on for the legacy heads; without
            # it the re-analysis abstains on a panel the pipeline had scored.
            "entity_type": e.entity_type,
            "parameter_name": e.parameter_name,
            "raw_value": e.raw_value,
            "numeric_value": e.numeric_value,
            "unit": e.unit,
            "reference_low": e.reference_low,
            "reference_high": e.reference_high,
            "flag": e.flag
        }
        for e in report.entities
    ]

    risk = report.risk_assessment
    risk_summary = {
        "composite_score": risk.composite_0_100 if risk else None,
            "triage_index": getattr(risk, "triage_index", None) if risk else None,
            "triage_level": getattr(risk, "triage_level", None) if risk else None,
        "risk_tier": risk.risk_tier if risk else None,
        "rule_triggers": risk.rule_triggers if risk else []
    }

    # Extract snippet from entities or raw file
    snippet = ", ".join([f"{e['parameter_name']}: {e['numeric_value']} {e['unit']}" for e in entities if e['numeric_value'] is not None])

    gemini_res = gemini_service.generate_clinical_insights(
        extracted_text=snippet,
        entities=entities,
        risk_summary=risk_summary
    )

    if not gemini_res.get("success"):
        raise HTTPException(status_code=500, detail=gemini_res.get("error", "Gemini analysis failed"))

    from app.ml.disease_ml_service import disease_ml_service
    disease_ml_result = disease_ml_service.run_inference(entities=entities, extracted_text=snippet)

    if risk:
        analysis_data = gemini_res.get("analysis", {})
        if not isinstance(analysis_data, dict):
            analysis_data = {}
        analysis_data["disease_ml_results"] = disease_ml_result
        risk.gemini_insights = analysis_data
        db.commit()

    return gemini_res


# ---------------------------------------------------------------- HITL QC + overrides

class _QCEntityEdit(BaseModel):
    entity_id: str
    parameter_name: _Opt[str] = None
    raw_value: _Opt[str] = None
    numeric_value: _Opt[float] = None
    unit: _Opt[str] = None


class _QCEditRequest(BaseModel):
    entities: List[_QCEntityEdit] = Field(..., min_length=1)


class _OverrideRequest(BaseModel):
    overridden_risk_tier: str
    overridden_triage_level: _Opt[str] = None
    reason_code: str
    rationale: str


_VALID_TIERS = {"Low", "Moderate", "High", "Critical", "Unknown"}
_VALID_LEVELS = {"routine", "soon", "urgent", "critical", "unknown", None}
_VALID_REASONS = {"CLINICAL_CONTEXT", "OCR_ARTIFACT", "LAB_ERROR", "GUIDELINE_EXCEPTION", "OTHER"}


def _qc_flag(parameter_name, value, unit):
    from app.services.ner_service import ClinicalNERService
    return ClinicalNERService._flag_for(parameter_name, {}, value, unit)


@router.patch("/{report_id}/qc/entities")
def patch_qc_entities(
    report_id: str,
    body: _QCEditRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["lab_staff", "doctor"])),
):
    """HITL cell correction: verify edited cells, auto re-score, audit HITL_OCR_QC."""
    from app.services.qc_service import _rescore

    report = db.query(LabReport).filter(LabReport.report_id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")

    edited = []
    for item in body.entities:
        ent = (db.query(ClinicalEntity)
               .filter(ClinicalEntity.entity_id == item.entity_id,
                       ClinicalEntity.report_id == report_id).first())
        if ent is None:
            raise HTTPException(status_code=404, detail=f"entity {item.entity_id} not found for report")
        if ent.original_raw_value is None:
            ent.original_raw_value = ent.raw_value
        if item.parameter_name:
            ent.parameter_name = item.parameter_name
        if item.raw_value is not None:
            ent.raw_value = item.raw_value
        if item.numeric_value is not None:
            ent.numeric_value = item.numeric_value
        if item.unit is not None:
            ent.unit = item.unit
        try:
            ent.flag = _qc_flag(ent.parameter_name, ent.numeric_value, ent.unit)
        except Exception:
            pass
        ent.qc_verified = True
        ent.qc_edited_by = current_user.user_id
        edited.append(ent.entity_id)

    all_verified = bool(report.entities) and all(
        bool(e.qc_verified) for e in report.entities)
    rescored = report.risk_assessment is not None
    if rescored:
        _rescore(db, report)

    if all_verified:
        report.qc_flagged = False
        report.qc_reason = None
        if report.status == "MANUAL_REVIEW":
            report.status = "COMPLETED"
    db.flush()
    AuditLogService.log_event(db, action_type="HITL_OCR_QC", resource_ref=f"report:{report_id}",
                              actor_id=current_user.user_id,
                              details={"entity_ids": edited, "all_verified": all_verified,
                                       "rescored": rescored})
    db.commit()
    return {"report_id": report_id, "status": report.status, "qc_verified": all_verified,
            "qc_flagged": bool(report.qc_flagged), "rescored": rescored,
            "edited_entity_ids": edited}


@router.post("/{report_id}/override")
def create_clinician_override(
    report_id: str,
    body: _OverrideRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["doctor"])),
):
    """Structured override: original model output is never mutated."""
    report = db.query(LabReport).filter(LabReport.report_id == report_id).first()
    if not report or not report.risk_assessment:
        raise HTTPException(status_code=404, detail="Report or assessment not found")
    if body.overridden_risk_tier not in _VALID_TIERS:
        raise HTTPException(status_code=422, detail=f"overridden_risk_tier must be one of {sorted(_VALID_TIERS)}")
    if body.overridden_triage_level not in _VALID_LEVELS:
        raise HTTPException(status_code=422, detail=f"overridden_triage_level must be one of {sorted(x for x in _VALID_LEVELS if x)}")
    if body.reason_code not in _VALID_REASONS:
        raise HTTPException(status_code=422, detail=f"reason_code must be one of {sorted(_VALID_REASONS)}")
    if not (body.rationale or "").strip():
        raise HTTPException(status_code=422, detail="rationale is required")

    ra = report.risk_assessment
    override = ClinicianOverride(
        assessment_id=ra.assessment_id, clinician_id=current_user.user_id,
        original_risk_tier=ra.risk_tier, overridden_risk_tier=body.overridden_risk_tier,
        original_triage_level=getattr(ra, "triage_level", None),
        overridden_triage_level=body.overridden_triage_level,
        reason_code=body.reason_code, rationale=body.rationale,
        model_versions_snapshot=getattr(ra, "model_versions", None),
    )
    db.add(override); db.flush()
    AuditLogService.log_event(db, action_type="CLINICIAN_OVERRIDE",
                              resource_ref=f"assessment:{ra.assessment_id}",
                              actor_id=current_user.user_id,
                              details={"override_id": override.override_id,
                                       "original_risk_tier": ra.risk_tier,
                                       "overridden_risk_tier": body.overridden_risk_tier,
                                       "reason_code": body.reason_code})
    db.commit()
    return {"override_id": override.override_id, "report_id": report_id,
            "assessment_id": ra.assessment_id,
            "original_risk_tier": override.original_risk_tier,
            "overridden_risk_tier": override.overridden_risk_tier,
            "original_triage_level": override.original_triage_level,
            "overridden_triage_level": override.overridden_triage_level,
            "reason_code": body.reason_code, "rationale": body.rationale}

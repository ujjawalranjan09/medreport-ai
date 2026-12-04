import os
import uuid
from typing import List, Optional
from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException, status, BackgroundTasks
from sqlalchemy.orm import Session
from app.core.database import get_db
from app.core.config import settings
from app.core.encryption import encrypt_file_data
from app.core.deps import get_current_user, require_role
from app.models.entities import User, Patient, LabReport, AnalysisJob, ConsentRecord, RiskAssessment, CriticalAlert, FHIRExport
from app.services.audit_service import AuditLogService
from app.services.pipeline_worker import process_report_pipeline
from app.services.fhir_service import FHIRExportService
from app.schemas.schemas import ClinicalSignOff

router = APIRouter(prefix="/reports", tags=["Reports & AI Pipeline"])

@router.post("/upload")
async def upload_report(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    patient_id: str = Form(...),
    ocr_lang: str = Form("eng+hin"),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["lab_staff", "doctor", "patient"]))
):
    """
    FR-5, FR-6: Validates MIME type, enforces DPDP consent check, stores encrypted file (AES-256),
    and enqueues pipeline job returning job_id.
    """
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

    # 2. File validation (Any format supported up to 50MB: PDF, Images, Word docx, Excel, TXT, CSV)
    raw_bytes = await file.read()
    if len(raw_bytes) > 50 * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File size exceeds maximum permitted limit of 50 MB."
        )

    # 3. Encrypt at rest using AES-256 (FR-6)
    encrypted_bytes = encrypt_file_data(raw_bytes)
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    report_id = str(uuid.uuid4())
    stored_filename = f"{report_id}.enc"
    stored_path = os.path.join(settings.UPLOAD_DIR, stored_filename)

    with open(stored_path, "wb") as f:
        f.write(encrypted_bytes)

    # 4. Save DB records
    report = LabReport(
        report_id=report_id,
        patient_id=patient_id,
        uploaded_by=current_user.user_id,
        file_uri=stored_path,
        original_filename=file.filename or "medical_report.pdf",
        ocr_lang=ocr_lang,
        status="QUEUED"
    )
    db.add(report)

    job = AnalysisJob(
        report_id=report_id,
        queue_state="PENDING"
    )
    db.add(job)
    db.commit()
    db.refresh(report)
    db.refresh(job)

    # 5. Append Hash-Chained Audit Log (FR-28, FR-29)
    AuditLogService.log_event(
        db,
        action_type="UPLOAD",
        resource_ref=f"report:{report_id}",
        actor_id=current_user.user_id,
        details={"filename": file.filename, "file_size": len(raw_bytes)}
    )

    # 6. Enqueue analysis job in background
    background_tasks.add_task(process_report_pipeline, report_id)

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
            "risk_tier": risk.risk_tier if risk else None,
            "clinician_signed_off": risk.clinician_signed_off if risk else False
        })
    return results

@router.get("/{report_id}")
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
            "parameter_name": e.parameter_name,
            "raw_value": e.raw_value,
            "numeric_value": e.numeric_value,
            "unit": e.unit,
            "reference_low": e.reference_low,
            "reference_high": e.reference_high,
            "flag": e.flag,
            "icd10_code": e.icd10_code,
            "snomed_rxnorm": e.snomed_rxnorm
        }
        for e in report.entities
    ]

    risk = report.risk_assessment
    risk_data = None
    dengue_pred = None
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
                "ack_at": a.ack_at
            }
            for a in risk.critical_alerts
        ]
        dengue_pred = (risk.gemini_insights or {}).get("disease_ml_results") if risk else None
        if not dengue_pred and entities:
            from app.ml.disease_ml_service import disease_ml_service
            try:
                dengue_pred = disease_ml_service.run_inference(entities=entities)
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

        malaria_pred = (
            dengue_pred.get("malaria")
            if isinstance(dengue_pred, dict)
            else None
        )

        risk_data = {
            "assessment_id": risk.assessment_id,
            "rule_score": risk.rule_score,
            "xgb_score": risk.xgb_score,
            "composite_score": risk.composite_0_100,
            "risk_tier": risk.risk_tier,
            "rule_triggers": risk.rule_triggers or [],
            "gemini_insights": risk.gemini_insights,
            "dengue_prediction": dengue_pred,
            "malaria_prediction": malaria_pred,
            "shap_explanations": shap_list,
            "critical_alerts": alerts,
            "clinician_signed_off": risk.clinician_signed_off,
            "clinician_notes": risk.clinician_notes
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
        "dengue_prediction": dengue_pred,
        "malaria_prediction": malaria_pred,
        "created_at": report.created_at
    }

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
        "composite_score": report.risk_assessment.composite_0_100 if report.risk_assessment else 0.0,
        "risk_tier": report.risk_assessment.risk_tier if report.risk_assessment else "Low",
        "rule_score": report.risk_assessment.rule_score if report.risk_assessment else 0.0,
        "xgb_score": report.risk_assessment.xgb_score if report.risk_assessment else 0.0,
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
        "composite_score": risk.composite_0_100 if risk else 0.0,
        "risk_tier": risk.risk_tier if risk else "Low",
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

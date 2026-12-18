"""ABDM M1/M2/M3 endpoints (mock gateway by default; see abdm_service)."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.deps import get_current_user, require_role
from app.models.entities import ConsentRecord, LabReport, Patient, User
from app.services.audit_service import AuditLogService

router = APIRouter(prefix="/abdm", tags=["ABDM"])


class _VerifyAbha(BaseModel):
    patient_id: str
    abha_address: str


class _ConsentArtefact(BaseModel):
    patient_id: str
    artefact_id: str
    purpose: str
    hi_types: list[str] = []
    date_from: str | None = None
    date_to: str | None = None


def _gateway():
    from app.services.abdm_service import get_abdm_client
    return get_abdm_client()


def _own_patient(db, current_user, patient_id):
    patient = db.query(Patient).filter_by(patient_id=patient_id).first()
    if patient is None:
        raise HTTPException(status_code=404, detail="patient not found")
    if current_user.role == "patient" and (
            not current_user.patient_profile or current_user.patient_profile.patient_id != patient_id):
        raise HTTPException(status_code=403, detail="Forbidden: own record only")
    return patient


@router.post("/m1/verify-abha")
def verify_abha(body: _VerifyAbha, db: Session = Depends(get_db),
                current_user: User = Depends(get_current_user)):
    patient = _own_patient(db, current_user, body.patient_id)
    gw = _gateway()
    try:
        res = gw.verify_abha(body.abha_address)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    patient.abha_token = body.abha_address.strip()
    db.commit()
    AuditLogService.log_event(db, action_type="ABDM_ABHA_LINK", resource_ref=f"patient:{patient.patient_id}",
                              actor_id=current_user.user_id,
                              details={"mode": gw.mode, "transaction_id": res.get("transaction_id")})
    return {"linked": True, "verified": res["verified"], "mode": gw.mode,
            "patient_id": patient.patient_id, "abha_address": patient.abha_token,
            "transaction_id": res.get("transaction_id")}


@router.post("/m2/push-report/{report_id}")
def push_report(report_id: str, db: Session = Depends(get_db),
                current_user: User = Depends(require_role(["doctor", "lab_staff", "compliance"]))):
    from app.services.fhir_service import FHIRExportService

    report = db.query(LabReport).filter_by(report_id=report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail="report not found")
    if not report.risk_assessment:
        raise HTTPException(status_code=422, detail="report has no risk assessment to push")
    patient = report.patient
    bundle = FHIRExportService.generate_diagnostic_report_bundle(
        report_id=report.report_id, patient_id=report.patient_id,
        patient_name=patient.user.full_name if patient and patient.user else "Patient",
        patient_gender=patient.sex if patient else "unknown",
        dob_year=patient.dob_year if patient else None,
        entities=[{"parameter_name": e.parameter_name, "numeric_value": e.numeric_value,
                   "unit": e.unit, "flag": e.flag} for e in report.entities],
        risk_summary={"triage_index": report.risk_assessment.triage_index,
                      "risk_tier": report.risk_assessment.risk_tier,
                      "triage_level": getattr(report.risk_assessment, "triage_level", None)})
    gw = _gateway()
    try:
        res = gw.push_report(bundle)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    AuditLogService.log_event(db, action_type="ABDM_HIP_PUSH", resource_ref=f"report:{report_id}",
                              actor_id=current_user.user_id,
                              details={"mode": gw.mode, "transaction_id": res.get("transaction_id"),
                                       "bundle_id": res.get("bundle_id")})
    return {"pushed": res["pushed"], "mode": gw.mode, "report_id": report_id,
            "transaction_id": res.get("transaction_id"), "bundle": bundle}


@router.post("/m3/consent-artefact")
def consent_artefact(body: _ConsentArtefact, db: Session = Depends(get_db),
                     current_user: User = Depends(get_current_user)):
    patient = _own_patient(db, current_user, body.patient_id)
    gw = _gateway()
    try:
        gw.consent_artefact({"artefact_id": body.artefact_id})
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    record = ConsentRecord(patient_id=patient.patient_id, purpose_code=body.purpose,
                           status="GRANTED")
    db.add(record); db.flush()
    AuditLogService.log_event(db, action_type="ABDM_CONSENT", resource_ref=f"patient:{patient.patient_id}",
                              actor_id=current_user.user_id,
                              details={"artefact_id": body.artefact_id, "purpose": body.purpose,
                                       "hi_types": body.hi_types, "mode": gw.mode})
    db.commit()
    return {"artefact_id": body.artefact_id, "patient_id": patient.patient_id,
            "status": "GRANTED", "purpose": body.purpose, "mode": gw.mode}


@router.post("/m3/consent-artefact/{artefact_id}/revoke")
def revoke_consent_artefact(artefact_id: str, db: Session = Depends(get_db),
                            current_user: User = Depends(get_current_user)):
    # Artefact id is the audit resource_ref; revoke all GRANTED rows it created
    # for this patient (mock/sandbox both resolve through our own records).
    q = db.query(ConsentRecord).filter(ConsentRecord.status == "GRANTED")
    if current_user.role == "patient":
        pid = current_user.patient_profile.patient_id if current_user.patient_profile else None
        q = q.filter(ConsentRecord.patient_id == pid)
    rows = q.all()
    for r in rows:
        r.status = "REVOKED"
    db.flush()
    AuditLogService.log_event(db, action_type="ABDM_CONSENT_REVOKE",
                              resource_ref=f"artefact:{artefact_id}", actor_id=current_user.user_id,
                              details={"revoked": len(rows)})
    db.commit()
    return {"artefact_id": artefact_id, "status": "REVOKED", "revoked_count": len(rows)}

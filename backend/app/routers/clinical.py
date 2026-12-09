from datetime import datetime, timezone
from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.core.database import get_db
from app.core.deps import get_current_user, require_role
from app.models.entities import User, Patient, ConsentRecord, LabReport, ClinicalEntity, CriticalAlert
from app.services.audit_service import AuditLogService
from app.schemas.schemas import ConsentCreate, ConsentResponse, AlertAck, ComplianceVerificationResponse

router = APIRouter(prefix="/clinical", tags=["Clinical, Consent & Governance"])

# --- DPDP Act 2023 Consent Management (FR-11, FR-12) ---
@router.get("/consent/{patient_id}", response_model=List[ConsentResponse])
def get_patient_consents(
    patient_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    if current_user.role == "patient" and (
        not current_user.patient_profile or current_user.patient_profile.patient_id != patient_id
    ):
        raise HTTPException(status_code=403, detail="Unauthorized")
        
    consents = db.query(ConsentRecord).filter(ConsentRecord.patient_id == patient_id).all()
    return consents

@router.post("/consent/grant", response_model=ConsentResponse)
def grant_consent(
    consent_in: ConsentCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    consent = ConsentRecord(
        patient_id=consent_in.patient_id,
        purpose_code=consent_in.purpose_code,
        status="GRANTED"
    )
    db.add(consent)
    db.commit()
    db.refresh(consent)

    AuditLogService.log_event(
        db,
        action_type="CONSENT_CHANGE",
        resource_ref=f"consent:{consent.consent_id}",
        actor_id=current_user.user_id,
        details={"status": "GRANTED", "purpose": consent_in.purpose_code}
    )
    return consent

@router.post("/consent/{consent_id}/revoke")
def revoke_consent(
    consent_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    consent = db.query(ConsentRecord).filter(ConsentRecord.consent_id == consent_id).first()
    if not consent:
        raise HTTPException(status_code=404, detail="Consent record not found")
        
    consent.status = "REVOKED"
    consent.revoked_at = datetime.now(timezone.utc)
    db.commit()

    AuditLogService.log_event(
        db,
        action_type="CONSENT_CHANGE",
        resource_ref=f"consent:{consent.consent_id}",
        actor_id=current_user.user_id,
        details={"status": "REVOKED"}
    )
    return {"message": "Consent successfully revoked per DPDP Act 2023."}

# --- Longitudinal Biomarker Trends (FR-26) ---
CLINICAL_STAFF_ROLES = ("doctor", "lab_staff", "compliance")

def _assert_patient_access(current_user: User, patient_id: str):
    """Patients may only access their own data; clinical staff may access any."""
    if current_user.role == "patient":
        if not current_user.patient_profile or current_user.patient_profile.patient_id != patient_id:
            raise HTTPException(status_code=403, detail="Forbidden: You can only access your own data.")
    elif current_user.role not in CLINICAL_STAFF_ROLES:
        raise HTTPException(status_code=403, detail="Unauthorized")

@router.get("/trends/{patient_id}")
def get_longitudinal_trends(
    patient_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Returns historical lab values across visits for key biomarkers:
    HbA1c, Fasting Blood Sugar, LDL Cholesterol, Hemoglobin, Serum Creatinine.
    """
    _assert_patient_access(current_user, patient_id)
    reports = db.query(LabReport).filter(
        LabReport.patient_id == patient_id,
        LabReport.status == "COMPLETED"
    ).order_by(LabReport.created_at.asc()).all()

    tracked_parameters = [
        "Hemoglobin", "Fasting Blood Sugar", "HbA1c", 
        "Serum Creatinine", "Total Cholesterol", "LDL Cholesterol"
    ]

    trends = {p: [] for p in tracked_parameters}

    for r in reports:
        visit_date = r.created_at.strftime("%Y-%m-%d")
        for ent in r.entities:
            if ent.parameter_name in tracked_parameters and ent.numeric_value is not None:
                trends[ent.parameter_name].append({
                    "date": visit_date,
                    "value": ent.numeric_value,
                    "unit": ent.unit,
                    "flag": ent.flag,
                    "report_id": r.report_id
                })

    return {"patient_id": patient_id, "biomarker_trends": trends}

# --- Longitudinal Risk Score History ---
@router.get("/risk-trends/{patient_id}")
def get_risk_score_trends(
    patient_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Returns the composite risk score and tier across all completed reports,
    oldest first, for longitudinal risk trend charts.
    """
    _assert_patient_access(current_user, patient_id)

    reports = db.query(LabReport).filter(
        LabReport.patient_id == patient_id,
        LabReport.status == "COMPLETED"
    ).order_by(LabReport.created_at.asc()).all()

    trends = []
    for r in reports:
        risk = r.risk_assessment
        if not risk:
            continue
        trends.append({
            "date": r.created_at.strftime("%Y-%m-%d"),
            "report_id": r.report_id,
            "composite_score": risk.composite_0_100,
            "risk_tier": risk.risk_tier,
            "filename": r.original_filename
        })

    return {"patient_id": patient_id, "risk_trends": trends}

# --- Critical Anomaly Alerts (FR-22) ---
@router.get("/alerts")
def get_critical_alerts(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["doctor", "lab_staff"]))
):
    alerts = db.query(CriticalAlert).order_by(CriticalAlert.created_at.desc()).all()
    results = []
    for a in alerts:
        assessment = a.assessment
        report = assessment.report if assessment else None
        patient = report.patient if report else None
        results.append({
            "alert_id": a.alert_id,
            "report_id": report.report_id if report else None,
            "patient_name": patient.user.full_name if patient and patient.user else "Patient",
            "parameter_name": a.parameter_name,
            "severity": a.severity,
            "message": a.message,
            "created_at": a.created_at,
            "ack_at": a.ack_at
        })
    return results

@router.post("/alerts/ack")
def acknowledge_alert(
    ack_in: AlertAck,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["doctor"]))
):
    alert = db.query(CriticalAlert).filter(CriticalAlert.alert_id == ack_in.alert_id).first()
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
        
    alert.ack_at = datetime.now(timezone.utc)
    alert.ack_by = current_user.user_id
    db.commit()

    AuditLogService.log_event(
        db,
        action_type="ALERT_ACK",
        resource_ref=f"alert:{alert.alert_id}",
        actor_id=current_user.user_id,
        details={"parameter": alert.parameter_name, "severity": alert.severity}
    )
    return {"message": "Alert acknowledged by clinician."}

# --- Audit & Compliance Verification (FR-28, FR-29, FR-30) ---
@router.get("/audit/verify", response_model=ComplianceVerificationResponse)
def verify_audit_hash_chain(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["doctor", "compliance"]))
):
    """
    Cryptographic verification of the SHA-256 hash-chain continuity.
    """
    return AuditLogService.verify_integrity(db)

@router.get("/audit/logs")
def get_audit_logs(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["doctor", "compliance"]))
):
    from app.models.entities import AuditLog
    logs = db.query(AuditLog).order_by(AuditLog.timestamp.desc()).limit(100).all()
    return [
        {
            "log_id": l.log_id,
            "actor_name": l.actor.full_name if l.actor else "System Worker",
            "action_type": l.action_type,
            "resource_ref": l.resource_ref,
            "details": l.details,
            "timestamp": l.timestamp,
            "prev_hash": l.prev_hash,
            "record_hash": l.record_hash
        }
        for l in logs
    ]

@router.get("/patients")
def list_patients(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["doctor", "lab_staff"]))
):
    patients = db.query(Patient).all()
    return [
        {
            "patient_id": p.patient_id,
            "user_id": p.user_id,
            "full_name": p.user.full_name if p.user else "Patient",
            "email": p.user.email if p.user else None,
            "hospital_mrn": p.hospital_mrn,
            "dob_year": p.dob_year,
            "sex": p.sex,
            "abha_token": p.abha_token
        }
        for p in patients
    ]

@router.post("/patients")
def create_patient(
    patient_data: dict,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_role(["doctor", "lab_staff"]))
):
    """
    Physician / Lab Staff Patient Registration (FR-11).
    Creates patient user profile, medical record identifier (MRN), and explicit DPDP consent record.
    """
    from app.core.security import get_password_hash
    import uuid

    full_name = patient_data.get("full_name")
    email = patient_data.get("email")
    if not full_name or not email:
        raise HTTPException(status_code=400, detail="Full name and email are required.")

    existing_user = db.query(User).filter(User.email == email).first()
    if existing_user:
        raise HTTPException(status_code=400, detail="A user or patient with this email already exists.")

    # 1. Create Patient User
    new_user = User(
        full_name=full_name,
        email=email,
        password_hash=get_password_hash(patient_data.get("password") or "patient123"),
        role="patient"
    )
    db.add(new_user)
    db.flush()

    # 2. Create Patient Entity
    mrn = patient_data.get("hospital_mrn") or f"MRN-{new_user.user_id[:8].upper()}"
    abha = patient_data.get("abha_token") or f"91-{new_user.user_id[:4]}-8821-3412"
    patient = Patient(
        user_id=new_user.user_id,
        dob_year=int(patient_data.get("dob_year") or 1990),
        sex=patient_data.get("sex") or "Other",
        hospital_mrn=mrn,
        abha_token=abha
    )
    db.add(patient)
    db.flush()

    # 3. Create default granted DPDP consent
    consent = ConsentRecord(
        patient_id=patient.patient_id,
        purpose_code="CLINICAL_ANALYSIS_RISK_TRIAGE",
        status="GRANTED"
    )
    db.add(consent)
    db.commit()
    db.refresh(patient)

    # 4. Audit Log
    AuditLogService.log_event(
        db,
        action_type="PATIENT_CREATE",
        resource_ref=f"patient:{patient.patient_id}",
        actor_id=current_user.user_id,
        details={"created_by": current_user.role, "mrn": mrn}
    )

    return {
        "message": "Patient registered successfully.",
        "patient_id": patient.patient_id,
        "full_name": new_user.full_name,
        "email": new_user.email,
        "hospital_mrn": patient.hospital_mrn,
        "abha_token": patient.abha_token
    }

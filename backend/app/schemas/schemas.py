from pydantic import BaseModel, EmailStr
from typing import Optional, List, Dict, Any
from datetime import datetime

class UserRegister(BaseModel):
    full_name: str
    email: EmailStr
    password: str
    role: str  # "doctor", "lab_staff", "patient", "compliance"
    # Optional patient details
    dob_year: Optional[int] = None
    sex: Optional[str] = None
    hospital_mrn: Optional[str] = None
    abha_token: Optional[str] = None

class UserLogin(BaseModel):
    email: EmailStr
    password: str

class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: Dict[str, Any]

class ConsentCreate(BaseModel):
    patient_id: str
    purpose_code: str = "CLINICAL_ANALYSIS_RISK_TRIAGE"

class ConsentResponse(BaseModel):
    consent_id: str
    patient_id: str
    purpose_code: str
    status: str
    granted_at: datetime
    revoked_at: Optional[datetime] = None

class ClinicalSignOff(BaseModel):
    clinician_notes: str

class AlertAck(BaseModel):
    alert_id: str

class ComplianceVerificationResponse(BaseModel):
    total_records: int
    is_valid: bool
    tampered_entries: List[Dict[str, Any]]
    latest_hash: str

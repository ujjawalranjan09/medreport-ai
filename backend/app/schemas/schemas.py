from pydantic import BaseModel, ConfigDict, EmailStr, Field
from typing import Optional, List, Dict, Any
from datetime import datetime

from app.schemas.disease_ml import (
    ConfirmationBlock,
    DiseaseMLResults,
    DiseaseModelResult,
    DiseaseRollup,
    MoESummary,
    RoutingBlock,
)

__all__ = [
    "UserRegister", "UserLogin", "TokenResponse", "ConsentCreate", "ConsentResponse",
    "ClinicalSignOff", "AlertAck", "ComplianceVerificationResponse",
    "ReportEntityRow", "ShapExplanationRow", "CriticalAlertRow", "RiskAssessmentDetail",
    "ReportDetailResponse", "DiseaseMLResults", "DiseaseModelResult", "DiseaseRollup",
    "MoESummary", "ConfirmationBlock", "RoutingBlock",
]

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


# ─── Report detail ───────────────────────────────────────────────────────────
# Every model here keeps undeclared keys (`extra="allow"`). The endpoints return a superset of
# what is typed today, and a response model that silently truncated the clinical payload would be
# worse than no response model at all - typing is for the OpenAPI document and for tests that
# assert a field exists, not for filtering findings out of a doctor's screen.

class ReportEntityRow(BaseModel):
    model_config = ConfigDict(extra="allow")

    entity_id: Optional[str] = None
    entity_type: Optional[str] = None
    parameter_name: Optional[str] = None
    raw_value: Optional[str] = None
    numeric_value: Optional[float] = None
    unit: Optional[str] = None
    reference_low: Optional[float] = None
    reference_high: Optional[float] = None
    flag: Optional[str] = None
    icd10_code: Optional[str] = None
    snomed_rxnorm: Optional[str] = None


class ShapExplanationRow(BaseModel):
    model_config = ConfigDict(extra="allow")

    feature_name: str
    feature_value: Optional[float] = None
    shap_value: float
    rank_order: int


class CriticalAlertRow(BaseModel):
    model_config = ConfigDict(extra="allow")

    alert_id: Optional[str] = None
    parameter_name: Optional[str] = None
    severity: Optional[str] = None
    message: Optional[str] = None
    ack_at: Optional[datetime] = None


class RiskAssessmentDetail(BaseModel):
    model_config = ConfigDict(extra="allow")

    assessment_id: Optional[str] = None
    rule_score: Optional[float] = None
    xgb_score: Optional[float] = None  # retired synthetic blend; null for new rows
    composite_score: Optional[float] = None  # deprecated alias of triage_index (one release)
    triage_index: Optional[float] = None
    risk_tier: Optional[str] = None
    triage_level: Optional[str] = None
    rule_status: Optional[str] = None
    table_version: Optional[str] = None
    rule_coverage: Optional[Dict[str, Any]] = None
    rule_flags: Optional[List[Any]] = None
    abstained: Optional[bool] = None
    provenance: Optional[Dict[str, Any]] = None
    rule_triggers: List[Any] = Field(default_factory=list)
    gemini_insights: Optional[Dict[str, Any]] = None
    disease_ml: Optional[DiseaseMLResults] = None
    # Deprecated aliases, kept for one release: `dengue_prediction` carried the whole v1 blob.
    dengue_prediction: Optional[Dict[str, Any]] = None
    malaria_prediction: Optional[Dict[str, Any]] = None
    shap_explanations: List[ShapExplanationRow] = Field(default_factory=list)
    critical_alerts: List[CriticalAlertRow] = Field(default_factory=list)
    clinician_signed_off: Optional[bool] = None
    clinician_notes: Optional[str] = None


class ReportDetailResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    report_id: str
    patient_id: Optional[str] = None
    patient_name: Optional[str] = None
    hospital_mrn: Optional[str] = None
    original_filename: Optional[str] = None
    status: Optional[str] = None
    ocr_confidence: Optional[float] = None
    latency_ms: Optional[int] = None
    qc_flagged: Optional[bool] = None
    qc_reason: Optional[str] = None
    entities: List[ReportEntityRow] = Field(default_factory=list)
    risk_assessment: Optional[RiskAssessmentDetail] = None
    disease_ml: Optional[DiseaseMLResults] = None
    dengue_prediction: Optional[Dict[str, Any]] = None
    created_at: Optional[datetime] = None

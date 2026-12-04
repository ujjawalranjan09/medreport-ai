import uuid
from datetime import datetime, timezone
from sqlalchemy import Column, String, Integer, Float, DateTime, ForeignKey, Text, JSON, Boolean
from sqlalchemy.orm import relationship
from app.core.database import Base

def gen_uuid():
    return str(uuid.uuid4())

def utc_now():
    return datetime.now(timezone.utc)

class User(Base):
    __tablename__ = "users"
    
    user_id = Column(String(36), primary_key=True, default=gen_uuid)
    full_name = Column(String(255), nullable=False)
    email = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(50), nullable=False)  # "doctor", "lab_staff", "patient", "compliance"
    created_at = Column(DateTime(timezone=True), default=utc_now)
    
    patient_profile = relationship("Patient", back_populates="user", uselist=False)
    uploaded_reports = relationship("LabReport", back_populates="uploader", foreign_keys="LabReport.uploaded_by")
    audit_logs = relationship("AuditLog", back_populates="actor")

class Patient(Base):
    __tablename__ = "patients"
    
    patient_id = Column(String(36), primary_key=True, default=gen_uuid)
    user_id = Column(String(36), ForeignKey("users.user_id"), nullable=False, unique=True)
    abha_token = Column(String(100), unique=True, nullable=True)  # ABDM ABHA ID token
    dob_year = Column(Integer, nullable=True)
    sex = Column(String(20), nullable=True)  # Male, Female, Other
    hospital_mrn = Column(String(100), unique=True, nullable=True)  # Medical Record Number
    created_at = Column(DateTime(timezone=True), default=utc_now)
    
    user = relationship("User", back_populates="patient_profile")
    consents = relationship("ConsentRecord", back_populates="patient")
    reports = relationship("LabReport", back_populates="patient")

class ConsentRecord(Base):
    """
    DPDP Act 2023 Consent Record (FR-11, FR-12)
    Purpose-scoped, timestamped, revokable.
    """
    __tablename__ = "consent_records"
    
    consent_id = Column(String(36), primary_key=True, default=gen_uuid)
    patient_id = Column(String(36), ForeignKey("patients.patient_id"), nullable=False)
    purpose_code = Column(String(100), nullable=False, default="CLINICAL_ANALYSIS_RISK_TRIAGE")
    status = Column(String(50), nullable=False, default="GRANTED")  # GRANTED, REVOKED, EXPIRED
    granted_at = Column(DateTime(timezone=True), default=utc_now)
    revoked_at = Column(DateTime(timezone=True), nullable=True)
    
    patient = relationship("Patient", back_populates="consents")

class LabReport(Base):
    __tablename__ = "lab_reports"
    
    report_id = Column(String(36), primary_key=True, default=gen_uuid)
    patient_id = Column(String(36), ForeignKey("patients.patient_id"), nullable=False)
    uploaded_by = Column(String(36), ForeignKey("users.user_id"), nullable=False)
    file_uri = Column(String(500), nullable=False)  # Path to encrypted stored file
    original_filename = Column(String(255), nullable=False)
    ocr_lang = Column(String(50), default="eng+hin")
    status = Column(String(50), default="QUEUED")  # QUEUED, PROCESSING, COMPLETED, MANUAL_REVIEW, FAILED
    qc_flagged = Column(Boolean, default=False)
    qc_reason = Column(String(255), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now)
    
    patient = relationship("Patient", back_populates="reports")
    uploader = relationship("User", foreign_keys=[uploaded_by], back_populates="uploaded_reports")
    analysis_job = relationship("AnalysisJob", back_populates="report", uselist=False)
    entities = relationship("ClinicalEntity", back_populates="report")
    risk_assessment = relationship("RiskAssessment", back_populates="report", uselist=False)
    fhir_exports = relationship("FHIRExport", back_populates="report")

class AnalysisJob(Base):
    __tablename__ = "analysis_jobs"
    
    job_id = Column(String(36), primary_key=True, default=gen_uuid)
    report_id = Column(String(36), ForeignKey("lab_reports.report_id"), nullable=False, unique=True)
    queue_state = Column(String(50), default="PENDING")  # PENDING, IN_PROGRESS, SUCCESS, FAILED
    started_at = Column(DateTime(timezone=True), nullable=True)
    finished_at = Column(DateTime(timezone=True), nullable=True)
    latency_ms = Column(Integer, nullable=True)
    ocr_confidence = Column(Float, nullable=True)
    error_message = Column(Text, nullable=True)
    
    report = relationship("LabReport", back_populates="analysis_job")

class ClinicalEntity(Base):
    """
    Extracted Clinical Entities with Terminology Normalization (FR-14 to FR-17)
    Normalized against ICD-10, SNOMED CT, RxNorm.
    """
    __tablename__ = "clinical_entities"
    
    entity_id = Column(String(36), primary_key=True, default=gen_uuid)
    report_id = Column(String(36), ForeignKey("lab_reports.report_id"), nullable=False)
    entity_type = Column(String(50), nullable=False)  # LAB_PARAMETER, DIAGNOSIS, MEDICATION, ANATOMICAL_SITE
    parameter_name = Column(String(100), nullable=False)  # e.g., Hemoglobin, Fasting Blood Sugar, Creatinine
    raw_value = Column(String(100), nullable=True)  # "14.2"
    numeric_value = Column(Float, nullable=True)  # 14.2
    unit = Column(String(50), nullable=True)  # g/dL, mg/dL
    reference_low = Column(Float, nullable=True)
    reference_high = Column(Float, nullable=True)
    flag = Column(String(50), default="NORMAL")  # NORMAL, LOW, HIGH, CRITICAL_LOW, CRITICAL_HIGH
    confidence = Column(Float, default=0.95)
    char_offset_start = Column(Integer, nullable=True)
    char_offset_end = Column(Integer, nullable=True)
    icd10_code = Column(String(50), nullable=True)
    snomed_rxnorm = Column(String(100), nullable=True)
    
    report = relationship("LabReport", back_populates="entities")

class RiskAssessment(Base):
    """
    Hybrid Risk Scoring & SHAP Explanations (FR-18 to FR-21, Section 5)
    S = min(100, max(Rrule, alpha * Rrule + (1-alpha) * (100 * Pxgb)))
    """
    __tablename__ = "risk_assessments"
    
    assessment_id = Column(String(36), primary_key=True, default=gen_uuid)
    report_id = Column(String(36), ForeignKey("lab_reports.report_id"), nullable=False, unique=True)
    rule_score = Column(Float, nullable=False)  # 0 to 100
    xgb_score = Column(Float, nullable=False)   # 0 to 100
    composite_0_100 = Column(Float, nullable=False)  # Calibrated combined score
    risk_tier = Column(String(50), nullable=False)  # Low (0-25), Moderate (26-50), High (51-75), Critical (76-100)
    rule_triggers = Column(JSON, default=list)  # Deterministic triggers
    gemini_insights = Column(JSON, nullable=True)  # Gemini LLM Clinical & Patient narrative insights
    clinician_notes = Column(Text, nullable=True)
    clinician_signed_off = Column(Boolean, default=False)
    signed_off_by = Column(String(36), ForeignKey("users.user_id"), nullable=True)
    signed_off_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now)
    
    report = relationship("LabReport", back_populates="risk_assessment")
    shap_explanations = relationship("SHAPExplanation", back_populates="assessment")
    critical_alerts = relationship("CriticalAlert", back_populates="assessment")

class SHAPExplanation(Base):
    __tablename__ = "shap_explanations"
    
    shap_id = Column(String(36), primary_key=True, default=gen_uuid)
    assessment_id = Column(String(36), ForeignKey("risk_assessments.assessment_id"), nullable=False)
    feature_name = Column(String(100), nullable=False)
    feature_value = Column(Float, nullable=False)
    shap_value = Column(Float, nullable=False)  # Marginal contribution
    rank_order = Column(Integer, nullable=False)
    
    assessment = relationship("RiskAssessment", back_populates="shap_explanations")

class CriticalAlert(Base):
    """
    Real-time Anomaly Alerting (FR-22)
    """
    __tablename__ = "critical_alerts"
    
    alert_id = Column(String(36), primary_key=True, default=gen_uuid)
    assessment_id = Column(String(36), ForeignKey("risk_assessments.assessment_id"), nullable=False)
    doctor_id = Column(String(36), ForeignKey("users.user_id"), nullable=True)
    parameter_name = Column(String(100), nullable=False)
    severity = Column(String(50), nullable=False)  # CRITICAL, HIGH
    message = Column(String(500), nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now)
    ack_at = Column(DateTime(timezone=True), nullable=True)
    ack_by = Column(String(36), ForeignKey("users.user_id"), nullable=True)
    
    assessment = relationship("RiskAssessment", back_populates="critical_alerts")

class FHIRExport(Base):
    """
    HL7 FHIR R4 Bundle Export (FR-27)
    """
    __tablename__ = "fhir_exports"
    
    export_id = Column(String(36), primary_key=True, default=gen_uuid)
    report_id = Column(String(36), ForeignKey("lab_reports.report_id"), nullable=False)
    bundle_type = Column(String(50), default="DiagnosticReportLab")
    exported_by = Column(String(36), ForeignKey("users.user_id"), nullable=False)
    bundle_json = Column(JSON, nullable=False)
    exported_at = Column(DateTime(timezone=True), default=utc_now)
    
    report = relationship("LabReport", back_populates="fhir_exports")

class AuditLog(Base):
    """
    Append-Only SHA-256 Hash Chained Audit Log (FR-28, FR-29, FR-30)
    record_hash = SHA256(prev_hash || payload)
    """
    __tablename__ = "audit_logs"
    
    log_id = Column(String(36), primary_key=True, default=gen_uuid)
    actor_id = Column(String(36), ForeignKey("users.user_id"), nullable=True)
    action_type = Column(String(100), nullable=False)  # UPLOAD, VIEW, DE_ID, INFERENCE, ALERT_ACK, CONSENT_CHANGE, FHIR_EXPORT
    resource_ref = Column(String(255), nullable=False)
    details = Column(JSON, default=dict)
    timestamp = Column(DateTime(timezone=True), default=utc_now)
    prev_hash = Column(String(64), nullable=False)
    record_hash = Column(String(64), nullable=False)
    
    actor = relationship("User", back_populates="audit_logs")

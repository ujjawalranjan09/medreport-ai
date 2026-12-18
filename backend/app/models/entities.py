import uuid
from datetime import datetime, timezone
from sqlalchemy import Column, String, Integer, Float, DateTime, ForeignKey, Text, JSON, Boolean, LargeBinary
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
    file_uri = Column(String(500), nullable=False)  # local path or s3:// URI (encrypted blob)
    file_sha256 = Column(String(64), nullable=True, index=True)
    idempotency_key = Column(String(128), nullable=True, unique=True)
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
    phi_vault = relationship(
        "PHITokenVault",
        back_populates="report",
        uselist=False,
        cascade="all, delete-orphan",
    )

class AnalysisJob(Base):
    __tablename__ = "analysis_jobs"
    
    job_id = Column(String(36), primary_key=True, default=gen_uuid)
    report_id = Column(String(36), ForeignKey("lab_reports.report_id"), nullable=False, unique=True)
    queue_state = Column(String(50), default="PENDING")  # PENDING, IN_PROGRESS, RETRYING, SUCCESS, DEAD_LETTER, FAILED
    attempt_count = Column(Integer, default=0, nullable=False)
    max_attempts = Column(Integer, default=3, nullable=False)
    worker_task_id = Column(String(128), nullable=True)
    next_retry_at = Column(DateTime(timezone=True), nullable=True)
    dead_lettered_at = Column(DateTime(timezone=True), nullable=True)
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
    # HITL QC (clinical workflow plan, Component 2)
    qc_verified = Column(Boolean, default=False)
    qc_edited_by = Column(String(36), nullable=True)
    original_raw_value = Column(String(100), nullable=True)
    
    report = relationship("LabReport", back_populates="entities")

class RiskAssessment(Base):
    """
    Hybrid Risk Scoring & SHAP Explanations (FR-18 to FR-21, Section 5)
    S = min(100, max(Rrule, alpha * Rrule + (1-alpha) * (100 * Pxgb)))
    """
    __tablename__ = "risk_assessments"
    
    assessment_id = Column(String(36), primary_key=True, default=gen_uuid)
    report_id = Column(String(36), ForeignKey("lab_reports.report_id"), nullable=False, unique=True)
    rule_score = Column(Float, nullable=True)  # 0 to 100; null when abstained
    xgb_score = Column(Float, nullable=True)   # retired synthetic score; always null for new rows
    composite_0_100 = Column(Float, nullable=True)  # mirrors triage_index for one release (rule-only)
    triage_index = Column(Float, nullable=True)  # rule-only index (plan §4.5)
    risk_tier = Column(String(50), nullable=False)  # Low/Moderate/High/Critical from composed status
    triage_level = Column(String(50), nullable=True)  # composed overall level
    rule_status = Column(String(50), nullable=True)
    table_version = Column(String(100), nullable=True)
    rule_coverage = Column(JSON, nullable=True)
    rule_flags = Column(JSON, nullable=True)
    abstained = Column(Boolean, default=False)
    provenance = Column(JSON, nullable=True)  # legacy/synthetic markers for pre-migration rows
    rule_triggers = Column(JSON, default=list)  # Deterministic triggers
    gemini_insights = Column(JSON, nullable=True)  # Gemini LLM Clinical & Patient narrative insights
    clinician_notes = Column(Text, nullable=True)
    clinician_signed_off = Column(Boolean, default=False)
    signed_off_by = Column(String(36), ForeignKey("users.user_id"), nullable=True)
    signed_off_at = Column(DateTime(timezone=True), nullable=True)
    # Immutable version snapshot (clinical workflow plan, Component 2)
    model_versions = Column(JSON, nullable=True)  # {head: {version, artifact_sha256, mode, regulatory_class}}
    regulatory_classification = Column(String(64), default="NON_DEVICE_CDS_AND_SHADOW_SAMD")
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
    details = Column(JSON, nullable=True)  # rule payload: rule_id/value/unit/table_version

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

class ClinicianOverride(Base):
    """Structured clinician override (clinical workflow plan, Component 2).

    The original model output stays intact; the override is a separate,
    auditable row carrying its own copy of the model-version snapshot.
    """
    __tablename__ = "clinician_overrides"

    override_id = Column(String(36), primary_key=True, default=gen_uuid)
    assessment_id = Column(String(36), ForeignKey("risk_assessments.assessment_id"), nullable=False, index=True)
    clinician_id = Column(String(36), ForeignKey("users.user_id"), nullable=False)
    original_risk_tier = Column(String(50), nullable=False)
    overridden_risk_tier = Column(String(50), nullable=False)
    original_triage_level = Column(String(50), nullable=True)
    overridden_triage_level = Column(String(50), nullable=True)
    reason_code = Column(String(50), nullable=False)  # CLINICAL_CONTEXT|OCR_ARTIFACT|LAB_ERROR|GUIDELINE_EXCEPTION|OTHER
    rationale = Column(Text, nullable=False)
    model_versions_snapshot = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now)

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


class PHITokenVault(Base):
    """Encrypted per-report de-identified text and reversible token map.

    ciphertext = nonce(12) || AES-256-GCM(DEK, JSON payload, aad=report_id).
    The DEK is wrapped by the configured local KEK or AWS KMS key. No plaintext
    PHI, token map, or de-identified document is stored in a queryable column.
    """

    __tablename__ = "phi_token_vault"

    vault_id = Column(String(36), primary_key=True, default=gen_uuid)
    report_id = Column(
        String(36),
        ForeignKey("lab_reports.report_id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    ciphertext = Column(LargeBinary, nullable=False)
    wrapped_dek = Column(LargeBinary, nullable=False)
    key_provider = Column(String(32), nullable=False)
    kek_id = Column(String(255), nullable=False, index=True)
    token_count = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime(timezone=True), default=utc_now)
    rotated_at = Column(DateTime(timezone=True), nullable=True)

    report = relationship("LabReport", back_populates="phi_vault", uselist=False)

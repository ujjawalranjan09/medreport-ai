-- 004_clinical_workflow_governance.sql
-- Additive only: HITL QC columns, version snapshot, clinician overrides.

ALTER TABLE clinical_entities ADD COLUMN IF NOT EXISTS qc_verified BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE clinical_entities ADD COLUMN IF NOT EXISTS qc_edited_by VARCHAR(36);
ALTER TABLE clinical_entities ADD COLUMN IF NOT EXISTS original_raw_value VARCHAR(100);

ALTER TABLE risk_assessments ADD COLUMN IF NOT EXISTS model_versions JSONB;
ALTER TABLE risk_assessments ADD COLUMN IF NOT EXISTS regulatory_classification VARCHAR(64) DEFAULT 'NON_DEVICE_CDS_AND_SHADOW_SAMD';

CREATE TABLE IF NOT EXISTS clinician_overrides (
    override_id VARCHAR(36) PRIMARY KEY,
    assessment_id VARCHAR(36) NOT NULL REFERENCES risk_assessments(assessment_id),
    clinician_id VARCHAR(36) NOT NULL REFERENCES users(user_id),
    original_risk_tier VARCHAR(50) NOT NULL,
    overridden_risk_tier VARCHAR(50) NOT NULL,
    original_triage_level VARCHAR(50),
    overridden_triage_level VARCHAR(50),
    reason_code VARCHAR(50) NOT NULL,
    rationale TEXT NOT NULL,
    model_versions_snapshot JSONB,
    created_at TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_clinician_overrides_assessment_id ON clinician_overrides (assessment_id);

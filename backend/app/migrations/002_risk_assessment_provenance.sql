-- 002: RiskAssessment provenance (plan §4.5/Task 9). Additive only.
-- New nullable columns; score columns become nullable so abstained rows can persist.
-- Legacy rows are labelled, not rewritten: composite_0_100/xgb_score keep their
-- historical blended values and provenance.legacy_score_label marks them
-- `legacy/synthetic-xgboost-retired` at read time (routers/reports.py).
ALTER TABLE risk_assessments ADD COLUMN IF NOT EXISTS triage_index DOUBLE PRECISION;
ALTER TABLE risk_assessments ADD COLUMN IF NOT EXISTS triage_level VARCHAR(50);
ALTER TABLE risk_assessments ADD COLUMN IF NOT EXISTS rule_status VARCHAR(50);
ALTER TABLE risk_assessments ADD COLUMN IF NOT EXISTS table_version VARCHAR(100);
ALTER TABLE risk_assessments ADD COLUMN IF NOT EXISTS rule_coverage JSONB;
ALTER TABLE risk_assessments ADD COLUMN IF NOT EXISTS rule_flags JSONB;
ALTER TABLE risk_assessments ADD COLUMN IF NOT EXISTS abstained BOOLEAN DEFAULT FALSE;
ALTER TABLE risk_assessments ADD COLUMN IF NOT EXISTS provenance JSONB;

ALTER TABLE risk_assessments ALTER COLUMN rule_score DROP NOT NULL;
ALTER TABLE risk_assessments ALTER COLUMN xgb_score DROP NOT NULL;
ALTER TABLE risk_assessments ALTER COLUMN composite_0_100 DROP NOT NULL;

CREATE INDEX IF NOT EXISTS ix_risk_rule_status ON risk_assessments (rule_status);

ALTER TABLE critical_alerts ADD COLUMN IF NOT EXISTS details JSONB;

-- 003_async_job_reliability.sql
-- Additive only: idempotency keys + retry/DLQ bookkeeping. Legacy rows keep
-- NULL file_sha256/idempotency_key; analysis_jobs rows default attempt 0/3.

ALTER TABLE lab_reports ADD COLUMN IF NOT EXISTS file_sha256 VARCHAR(64);
CREATE INDEX IF NOT EXISTS ix_lab_reports_file_sha256 ON lab_reports (file_sha256);
ALTER TABLE lab_reports ADD COLUMN IF NOT EXISTS idempotency_key VARCHAR(128);
-- Unique only where present (partial index; SQLite variant mirrors it):
CREATE UNIQUE INDEX IF NOT EXISTS uq_lab_reports_idempotency_key
    ON lab_reports (idempotency_key) WHERE idempotency_key IS NOT NULL;

ALTER TABLE analysis_jobs ADD COLUMN IF NOT EXISTS attempt_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE analysis_jobs ADD COLUMN IF NOT EXISTS max_attempts INTEGER NOT NULL DEFAULT 3;
ALTER TABLE analysis_jobs ADD COLUMN IF NOT EXISTS worker_task_id VARCHAR(128);
ALTER TABLE analysis_jobs ADD COLUMN IF NOT EXISTS next_retry_at TIMESTAMPTZ;
ALTER TABLE analysis_jobs ADD COLUMN IF NOT EXISTS dead_lettered_at TIMESTAMPTZ;
CREATE INDEX IF NOT EXISTS ix_analysis_jobs_queue_state ON analysis_jobs (queue_state);

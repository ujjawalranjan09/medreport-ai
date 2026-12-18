CREATE TABLE IF NOT EXISTS phi_token_vault (
    vault_id VARCHAR(36) PRIMARY KEY,
    report_id VARCHAR(36) NOT NULL UNIQUE REFERENCES lab_reports(report_id) ON DELETE CASCADE,
    ciphertext BYTEA NOT NULL,
    wrapped_dek BYTEA NOT NULL,
    key_provider VARCHAR(32) NOT NULL,
    kek_id VARCHAR(255) NOT NULL,
    token_count INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    rotated_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS ix_phi_token_vault_report_id ON phi_token_vault(report_id);
CREATE INDEX IF NOT EXISTS ix_phi_token_vault_kek_id ON phi_token_vault(kek_id);

"""SQLite variant of migration 004 (clinical workflow governance).

Idempotent: PRAGMA-inspects and adds only missing columns/tables, preserving
legacy rows verbatim. Run before `Base.metadata.create_all` on SQLite test
databases, or standalone:

    python -m app.migrations.004_clinical_workflow_governance_sqlite --db path.db
"""
import sqlite3
import sys

_NEW_COLS = {
    "clinical_entities": {
        "qc_verified": "BOOLEAN NOT NULL DEFAULT 0",
        "qc_edited_by": "VARCHAR(36)",
        "original_raw_value": "VARCHAR(100)",
    },
    "risk_assessments": {
        "model_versions": "JSON",
        "regulatory_classification": "VARCHAR(64) DEFAULT 'NON_DEVICE_CDS_AND_SHADOW_SAMD'",
    },
}


def _cols(conn, table):
    return {r[1]: r for r in conn.execute(f"PRAGMA table_info({table})")}


def apply(db_path: str) -> list[str]:
    conn = sqlite3.connect(db_path)
    done = []
    try:
        for table, cols_new in _NEW_COLS.items():
            cols = _cols(conn, table)
            if not cols:
                done.append(f"{table} absent; skipped")
                continue
            for name, decl in cols_new.items():
                if name not in cols:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
                    done.append(f"added {table}.{name}")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS clinician_overrides ("
            "override_id VARCHAR PRIMARY KEY, assessment_id VARCHAR NOT NULL, "
            "clinician_id VARCHAR NOT NULL, original_risk_tier VARCHAR(50) NOT NULL, "
            "overridden_risk_tier VARCHAR(50) NOT NULL, original_triage_level VARCHAR(50), "
            "overridden_triage_level VARCHAR(50), reason_code VARCHAR(50) NOT NULL, "
            "rationale TEXT NOT NULL, model_versions_snapshot JSON, created_at DATETIME)")
        conn.execute("CREATE INDEX IF NOT EXISTS ix_clinician_overrides_assessment_id "
                     "ON clinician_overrides(assessment_id)")
        if not done:
            done.append("already migrated")
        conn.commit()
    finally:
        conn.close()
    return done


if __name__ == "__main__":
    target = sys.argv[sys.argv.index("--db") + 1] if "--db" in sys.argv else "app.db"
    print("\n".join(apply(target)))

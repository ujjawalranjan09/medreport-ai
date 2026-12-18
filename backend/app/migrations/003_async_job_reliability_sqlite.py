"""SQLite variant of migration 003 (async/job reliability).

Idempotent: PRAGMA-inspects and adds only missing columns, backfills NULL
attempt counters to the model defaults (0/3). Run before
`Base.metadata.create_all` on SQLite test databases, or standalone:

    python -m app.migrations.003_async_job_reliability_sqlite --db path.db
"""
import sqlite3
import sys

_NEW_COLS = {
    "lab_reports": {
        "file_sha256": "VARCHAR(64)", "idempotency_key": "VARCHAR(128)",
    },
    "analysis_jobs": {
        "attempt_count": "INTEGER NOT NULL DEFAULT 0",
        "max_attempts": "INTEGER NOT NULL DEFAULT 3",
        "worker_task_id": "VARCHAR(128)",
        "next_retry_at": "DATETIME", "dead_lettered_at": "DATETIME",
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
        # Index + partial-unique for idempotency (idempotent DDL).
        conn.execute("CREATE INDEX IF NOT EXISTS ix_lab_reports_file_sha256 ON lab_reports(file_sha256)")
        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS uq_lab_reports_idempotency_key "
                     "ON lab_reports(idempotency_key) WHERE idempotency_key IS NOT NULL")
        conn.execute("CREATE INDEX IF NOT EXISTS ix_analysis_jobs_queue_state ON analysis_jobs(queue_state)")
        conn.execute("UPDATE analysis_jobs SET attempt_count=0 WHERE attempt_count IS NULL")
        conn.execute("UPDATE analysis_jobs SET max_attempts=3 WHERE max_attempts IS NULL")
        conn.commit()
    finally:
        conn.close()
    return done or ["already migrated"]


if __name__ == "__main__":
    target = sys.argv[sys.argv.index("--db") + 1] if "--db" in sys.argv else "app.db"
    print("\n".join(apply(target)))

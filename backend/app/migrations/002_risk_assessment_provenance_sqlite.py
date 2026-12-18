"""SQLite variant of migration 002 (plan Task 9a).

SQLite cannot ADD COLUMN IF NOT EXISTS portability-wise across versions nor
DROP NOT NULL without a table rebuild. This helper is idempotent: it inspects
PRAGMA table_info, adds missing columns, and rebuilds risk_assessments only
when a NOT NULL needs relaxing, preserving legacy rows verbatim. Run before
`Base.metadata.create_all` on SQLite test databases, or standalone:

    python -m app.migrations.002_risk_assessment_provenance_sqlite --db path.db
"""
import sqlite3
import sys

_NEW_COLS = {
    "triage_index": "REAL", "triage_level": "VARCHAR(50)", "rule_status": "VARCHAR(50)",
    "table_version": "VARCHAR(100)", "rule_coverage": "JSON", "rule_flags": "JSON",
    "abstained": "BOOLEAN DEFAULT 0", "provenance": "JSON",
}
_RELAX = ("rule_score", "xgb_score", "composite_0_100")


def _cols(conn, table):
    return {r[1]: r for r in conn.execute(f"PRAGMA table_info({table})")}


def apply(db_path: str) -> list[str]:
    conn = sqlite3.connect(db_path)
    done = []
    try:
        cols = _cols(conn, "risk_assessments")
        if not cols:
            return ["risk_assessments absent; nothing to migrate"]
        for name, decl in _NEW_COLS.items():
            if name not in cols:
                conn.execute(f"ALTER TABLE risk_assessments ADD COLUMN {name} {decl}")
                done.append(f"added risk_assessments.{name}")
        # Relax NOT NULL via rebuild when needed (SQLite has no ALTER ... DROP NOT NULL).
        info = _cols(conn, "risk_assessments")
        if any(info[c][3] for c in _RELAX if c in info):
            fks = [r[0] for r in conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='risk_assessments'")]
            create_sql = fks[0].replace('CREATE TABLE risk_assessments', 'CREATE TABLE risk_assessments_new')
            for c in _RELAX:
                create_sql = create_sql.replace(f'"{c}" FLOAT NOT NULL', f'"{c}" FLOAT')
                create_sql = create_sql.replace(f"{c} FLOAT NOT NULL", f"{c} FLOAT")
            conn.execute("PRAGMA foreign_keys=OFF")
            conn.execute(create_sql)
            keep = [c for c in info]
            conn.execute(f"INSERT INTO risk_assessments_new ({','.join(keep)}) "
                         f"SELECT {','.join(keep)} FROM risk_assessments")
            conn.execute("DROP TABLE risk_assessments")
            conn.execute("ALTER TABLE risk_assessments_new RENAME TO risk_assessments")
            done.append("rebuilt risk_assessments (nullable scores)")
        ac = _cols(conn, "critical_alerts")
        if ac and "details" not in ac:
            conn.execute("ALTER TABLE critical_alerts ADD COLUMN details JSON")
            done.append("added critical_alerts.details")
        conn.commit()
    finally:
        conn.close()
    return done or ["already migrated"]


if __name__ == "__main__":
    target = sys.argv[sys.argv.index("--db") + 1] if "--db" in sys.argv else "app.db"
    print("\n".join(apply(target)))

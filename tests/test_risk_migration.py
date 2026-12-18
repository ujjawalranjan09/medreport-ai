"""Migration 002: additive provenance columns, nullable scores, legacy intact (plan Task 9)."""
import os

import pytest
from sqlalchemy import inspect

from app.models.entities import RiskAssessment


def test_migration_sql_is_additive():
    path = os.path.join(os.path.dirname(__file__), "..", "backend", "app", "migrations",
                        "002_risk_assessment_provenance.sql")
    sql = open(path, encoding="utf-8").read()
    assert "DROP TABLE" not in sql and "DROP COLUMN" not in sql
    for col in ("triage_index", "triage_level", "rule_status", "table_version",
                "rule_coverage", "rule_flags", "abstained", "provenance"):
        assert col in sql, col
    assert "DROP NOT NULL" in sql


def test_entities_have_provenance_columns():
    cols = {c.name: c for c in RiskAssessment.__table__.columns}
    for name in ("triage_index", "triage_level", "rule_status", "table_version",
                 "rule_coverage", "rule_flags", "abstained", "provenance"):
        assert name in cols, name
    assert cols["rule_score"].nullable and cols["xgb_score"].nullable and cols["composite_0_100"].nullable


def test_legacy_row_labelled_not_rewritten(db_session=None):
    from app.routers.reports import _legacy_provenance

    class Legacy:
        provenance = None
        xgb_score = 42.0
        composite_0_100 = 55.0

    prov = _legacy_provenance(Legacy())
    assert prov["legacy_score_label"] == "legacy/synthetic-xgboost-retired"

    class New:
        provenance = {"method": "deterministic-critical-rules"}
        xgb_score = None
        composite_0_100 = 10.0

    assert _legacy_provenance(New()) == {"method": "deterministic-critical-rules"}


def test_sqlite_helper_migrates_and_preserves_legacy(tmp_path):
    """Task 9a SQLite path: columns added, NOT NULLs relaxed, legacy rows intact, idempotent."""
    import sqlite3
    import importlib.util
    db = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE risk_assessments (assessment_id VARCHAR PRIMARY KEY, "
                 "rule_score FLOAT NOT NULL, xgb_score FLOAT NOT NULL, composite_0_100 FLOAT NOT NULL)")
    conn.execute("CREATE TABLE critical_alerts (alert_id VARCHAR PRIMARY KEY, assessment_id VARCHAR NOT NULL)")
    conn.execute("INSERT INTO risk_assessments VALUES ('old-1', 40.0, 55.5, 80.0)")
    conn.commit(); conn.close()

    spec = importlib.util.spec_from_file_location(
        "mig_sqlite", os.path.join(os.path.dirname(__file__), "..", "backend", "app", "migrations",
                                   "002_risk_assessment_provenance_sqlite.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.apply(str(db))
    mod.apply(str(db))  # idempotent = rollback-safe re-run

    conn = sqlite3.connect(str(db))
    cols = {r[1]: r for r in conn.execute("PRAGMA table_info(risk_assessments)")}
    for c in ("triage_index", "triage_level", "rule_status", "table_version",
              "rule_coverage", "rule_flags", "abstained", "provenance"):
        assert c in cols, c
    assert cols["rule_score"][3] == 0 and cols["xgb_score"][3] == 0  # notnull relaxed
    row = conn.execute("SELECT rule_score, xgb_score, composite_0_100, provenance "
                       "FROM risk_assessments WHERE assessment_id='old-1'").fetchone()
    assert row[0] == 40.0 and row[1] == 55.5 and row[3] is None  # legacy untouched
    ac = {r[1] for r in conn.execute("PRAGMA table_info(critical_alerts)")}
    assert "details" in ac
    conn.close()

"""Task 9b/9c: pipeline persistence + FHIR honesty (complements test_pipeline)."""
import copy

from app.ml import critical_values as cv
from app.ml.rule_triage import evaluate
from app.services.fhir_service import FHIRExportService


def _approved():
    t = copy.deepcopy(cv.load_table()); t["status"] = "approved"
    t["approved_by"] = "lab-director"; t["approved_at"] = "2026-01-01"
    return t


def test_fhir_rules_and_overall_no_probability():
    ents = [{"entity_type": "LAB_PARAMETER", "parameter_name": "Serum Potassium",
             "numeric_value": 6.8, "unit": "mEq/L", "flag": "CRITICAL_HIGH"}]
    r = evaluate(ents, _approved())
    bundle = FHIRExportService.generate_diagnostic_report_bundle(
        report_id="r1", patient_id="p1", patient_name="T", patient_gender="female", dob_year=1990,
        entities=[{"parameter_name": "Serum Potassium", "raw_value": "6.8", "numeric_value": 6.8,
                   "unit": "mEq/L", "flag": "CRITICAL_HIGH", "snomed_rxnorm": None, "icd10_code": None}],
        risk_summary={"triage_index": r["triage_index"], "triage_level": "critical",
                      "rule_status": r["status"], "abstained": False, "risk_tier": "Critical",
                      "rule_flags": r["flags"],
                      "disease_ml": {"models": {}, "rollup": {"triage_level": "routine", "drivers": ["anemia"]},
                                     "schema_version": "2.0"}})
    ras = [e["resource"] for e in bundle["entry"] if e["resource"]["resourceType"] == "RiskAssessment"]
    ids = [x["id"] for x in ras]
    assert "ra-rules" in ids and "ra-overall" in ids
    for x in ras:
        assert x["prediction"][0].get("probabilityDecimal") is None
    overall = next(x for x in ras if x["id"] == "ra-overall")
    assert overall["prediction"][0]["qualitativeRisk"]["coding"][0]["code"] == "critical"
    report = next(e["resource"] for e in bundle["entry"] if e["resource"]["resourceType"] == "DiagnosticReport")
    assert report["hasMember"][0]["reference"] == "urn:uuid:ra-overall"
    assert "XGBoost Score" not in report["conclusion"] and "Composite Risk Score" not in report["conclusion"]


def test_pipeline_persists_provenance_fields():
    """Static guard: pipeline writes every new RiskAssessment column (Task 9b)."""
    import inspect
    from app.services import pipeline_worker
    src = inspect.getsource(pipeline_worker)
    for field in ("triage_index=", "triage_level=", "rule_status=", "table_version=",
                  "rule_coverage=", "rule_flags=", "abstained=", "provenance="):
        assert field in src, field
    assert "details=alert.get" in src
    assert "composed_triage" in src

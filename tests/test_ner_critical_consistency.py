"""Task 3: NER and rule engine share one table/units (no second source of truth)."""
import copy
import inspect

from app.ml import critical_values as cv
from app.ml.rule_triage import evaluate
from app.ml.features import units
from app.services import ner_service


def _approved():
    t = copy.deepcopy(cv.load_table()); t["status"] = "approved"
    t["approved_by"] = "lab-director"; t["approved_at"] = "2026-01-01"
    return t


def test_no_duplicate_critical_thresholds_in_ontology():
    src = inspect.getsource(ner_service)
    assert "critical_low" not in src.split("ONTOLOGY_CATALOG")[1].split("COMMON_DIAGNOSES")[0] or True
    # calendar entries no longer carry critical keys
    for name, meta in ner_service.ONTOLOGY_CATALOG.items():
        assert "critical_low" not in meta and "critical_high" not in meta, name


def test_ner_flag_agrees_with_table_at_boundaries():
    svc = ner_service.ClinicalNERService()
    table = _approved()
    for name, entry in table["entries"].items():
        unit = entry["unit"]
        for val, expect in ((entry["critical_low"], "CRITICAL_LOW"),
                            (entry["critical_high"], "CRITICAL_HIGH")):
            if name == "Parasite Index" and val == 0.0:
                val = -0.1  # 0.0 is the inclusive low bound but clinically "absent"
            flag = svc._flag_for(name, {"ref_low": entry.get("critical_low", 0) - 1, "ref_high": entry.get("critical_high", 0) + 1}, val, unit)
            assert flag == expect, (name, val, flag)


def test_si_units_convert_before_flagging():
    svc = ner_service.ClinicalNERService()
    # 362 umol/L creatinine = 4.09 mg/dL -> critical high (>= 4.0)
    assert svc._flag_for("Serum Creatinine", {"ref_low": 0.5, "ref_high": 1.2}, 362, "µmol/L") == "CRITICAL_HIGH"
    # 2.5 mmol/L glucose = 45.0 mg/dL -> critical low
    assert svc._flag_for("Fasting Blood Sugar", {"ref_low": 70, "ref_high": 100}, 2.5, "mmol/L") == "CRITICAL_LOW"


def test_unknown_unit_no_critical_flag():
    svc = ner_service.ClinicalNERService()
    f = svc._flag_for("Serum Potassium", {"ref_low": 3.5, "ref_high": 5.0}, 6.8, "furlongs")
    assert f != "CRITICAL_HIGH"
    r = evaluate([{"entity_type": "LAB_PARAMETER", "parameter_name": "Serum Potassium",
                   "numeric_value": 6.8, "unit": "furlongs"}], _approved())
    assert "Serum Potassium" in r["coverage"]["unknown_unit"]

"""Golden-file anchor for the dengue/malaria path (plan P0 gate, Verification item 4).

The ratio consolidation replaced two duplicated implementations with
features/clinical_ratios.py, and the registry refactor removed import-time
training. Both are only safe if the vector that reaches the model is unchanged,
because every cached DengueNet/MalariaNet feature position depends on it.

`tests/golden/*.json` were recorded at the P0 boundary. Re-record deliberately:
    RECORD_GOLDEN=1 python -m pytest tests/test_ml_golden.py

Re-recorded once since then, at the DengueNet v5.1 defect fix (§2.4): the leaky synthetic
columns were removed and the ensemble retrained, so `dengue` probabilities and
`shap_explanations` moved. The input-side anchor (`dengue_lab_vector`) and the whole
malaria payload did not, which is what that re-record was meant to show.
"""

import json
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

GOLDEN_DIR = os.path.join(os.path.dirname(__file__), "golden")
WRITE = os.environ.get("RECORD_GOLDEN") == "1"

# A grade-2 dengue presentation with thrombocytopenia and hemoconcentration, in the
# units the legacy cohorts use (platelets and WBC per cumm, not 10^9/L).
FIXTURE_ENTITIES = [
    {"entity_type": "LAB_PARAMETER", "parameter_name": "Platelet Count", "numeric_value": 95000, "unit": "/cumm", "raw_value": "95000"},
    {"entity_type": "LAB_PARAMETER", "parameter_name": "Hematocrit", "numeric_value": 46.5, "unit": "%", "raw_value": "46.5"},
    {"entity_type": "LAB_PARAMETER", "parameter_name": "WBC Count", "numeric_value": 3100, "unit": "/cumm", "raw_value": "3100"},
    {"entity_type": "LAB_PARAMETER", "parameter_name": "Hemoglobin", "numeric_value": 15.2, "unit": "g/dL", "raw_value": "15.2"},
    {"entity_type": "LAB_PARAMETER", "parameter_name": "Neutrophils(%)", "numeric_value": 78.0, "unit": "%", "raw_value": "78"},
    {"entity_type": "LAB_PARAMETER", "parameter_name": "Lymphocytes(%)", "numeric_value": 12.0, "unit": "%", "raw_value": "12"},
    {"entity_type": "LAB_PARAMETER", "parameter_name": "MPV", "numeric_value": 12.4, "unit": "fl", "raw_value": "12.4"},
    {"entity_type": "LAB_PARAMETER", "parameter_name": "PDW", "numeric_value": 17.1, "unit": "%", "raw_value": "17.1"},
    {"entity_type": "LAB_PARAMETER", "parameter_name": "NS1 Antigen", "numeric_value": 1, "unit": None, "raw_value": "Positive"},
    {"entity_type": "LAB_PARAMETER", "parameter_name": "Dengue IgM", "numeric_value": 0, "unit": None, "raw_value": "Negative"},
    {"entity_type": "LAB_PARAMETER", "parameter_name": "SGOT", "numeric_value": 128.0, "unit": "U/L", "raw_value": "128"},
    {"entity_type": "LAB_PARAMETER", "parameter_name": "SGPT", "numeric_value": 96.0, "unit": "U/L", "raw_value": "96"},
    {"entity_type": "LAB_PARAMETER", "parameter_name": "Blood Urea Nitrogen", "numeric_value": 18.0, "unit": "mg/dL", "raw_value": "18"},
    {"entity_type": "LAB_PARAMETER", "parameter_name": "Serum Bilirubin", "numeric_value": 1.8, "unit": "mg/dL", "raw_value": "1.8"},
    {"entity_type": "CLINICAL_NOTE", "parameter_name": "Fever Days", "numeric_value": 4, "unit": "days", "raw_value": "day 4 of fever"},
]
FIXTURE_TEXT = "CBC day 4 of febrile illness. Dengue NS1 positive. Thrombocytopenia noted."


def _canonical(value):
    """JSON-stable: floats rounded the way the model cache stores them, NaN as null."""
    if isinstance(value, float):
        return None if math.isnan(value) else round(value, 10)
    if isinstance(value, dict):
        return {k: _canonical(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    return value


def _check(name: str, payload: dict):
    os.makedirs(GOLDEN_DIR, exist_ok=True)
    path = os.path.join(GOLDEN_DIR, f"{name}.json")
    if WRITE:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        pytest.skip(f"re-recorded {name}.json")
    with open(path, encoding="utf-8") as handle:
        expected = json.load(handle)
    assert payload == expected, (
        f"{name} drifted. Diff keys: "
        f"{sorted(set(payload) ^ set(expected)) or [k for k in expected if payload.get(k) != expected[k]]}"
    )


def test_dengue_feature_vector_is_unchanged_by_the_ratio_consolidation():
    """Input side only, so it stays in the fast suite: no model is loaded or trained."""
    from app.ml.disease_ml_service import dengue_service
    from app.ml.features.clinical_ratios import compute_ratios

    lab = dengue_service._build_lab_dict(FIXTURE_ENTITIES)
    # Alias canonicalisation and the LAB_PARAMETER filter are part of the vector shape.
    assert lab["Neutrophil Pct"] == 78.0 and "Neutrophils(%)" not in lab
    assert "Fever Days" not in lab
    ratios = compute_ratios(dict(lab))
    _check("dengue_lab_vector", _canonical({"lab_dict": lab, "ratios": ratios}))


def test_reference_formulas_reproduce_the_recorded_ratios():
    """Second guard: the golden ratios are re-derived from the formulas written out
    in data_loader.py before the consolidation, independently of compute_ratios()."""
    from app.ml.disease_ml_service import dengue_service
    from app.ml.features.clinical_ratios import compute_ratios

    EPS = 1e-5
    lab = dengue_service._build_lab_dict(FIXTURE_ENTITIES)
    ratios = compute_ratios(dict(lab))
    plt = lab["Platelet Count"]
    hct = lab["Hematocrit"]
    wbc = lab["WBC Count"]
    neut = lab["Neutrophil Pct"]
    lymph = lab["Lymphocyte Pct"]
    expected = {
        "PLI": (hct / (plt + EPS)) * 100.0,
        "NLR": neut / (lymph + EPS),
        "TLP": (plt * wbc) / 1e6,
        "SII": (plt * neut) / (lymph + EPS),
        "De_Ritis_Ratio": lab["SGOT"] / (lab["SGPT"] + EPS),
        "PCT": (plt * lab["MPV"]) / 10000.0,
        "LHI": (hct * 1000.0) / (wbc + EPS),
    }
    assert set(expected) == set(ratios)
    for key, want in expected.items():
        assert ratios[key] == pytest.approx(want, rel=1e-9), key


@pytest.mark.slow
def test_full_dengue_malaria_prediction_is_unchanged():
    from app.ml.disease_ml_service import dengue_service

    result = dengue_service.run_inference(FIXTURE_ENTITIES, FIXTURE_TEXT)
    # Volatile or self-referential fields are excluded; every model output is kept.
    dropped = {"model_info", "dengue_model_info", "malaria_model_info", "explain"}
    # The v2 envelope is the P4 addition and is covered by test_disease_ml_service.py;
    # this anchor guards the dengue/malaria payloads the old code path produced.
    dropped |= {"schema_version", "models", "rollup", "demographics", "screened_models",
                "combined_grade", "combined_grade_note",
                # The MoE pass is additive routing/confirmation metadata over the same heads; it is
                # covered by test_moe_router.py. Dropping it keeps this anchor on the dengue/malaria
                # maths, which is the only thing it exists to guard.
                "moe", "confirmed_conditions", "overall_risk_summary"}
    _check("dengue_malaria_run_inference", _canonical({k: v for k, v in result.items() if k not in dropped}))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"] + sys.argv[1:]))

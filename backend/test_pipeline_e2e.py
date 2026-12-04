"""
End-to-End Clinical Pipeline Verification for DengueNet v5
=========================================================
Tests the complete workflow:
  1. Lab parameter extraction (Gemini / NER format)
  2. DengueNet v5 Dual-Expert routing (Expert A vs Expert B)
  3. Prediction of WHO Grade, Severity, Platt-Calibrated Confidence,
     7 Clinical Ratios, SHAP Drivers, and Panic Alerts
  4. Integration with pipeline payload and API data structure
"""

import os
import sys

# Ensure backend directory is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__))))

from app.ml.disease_ml_service import disease_ml_service
from app.ml.dengue_model import dengue_classifier

def test_full_panel_expert_a():
    print("\n" + "="*70)
    print("TEST 1: Full-Panel Workup with Serology -> Expert A Routing")
    print("="*70)

    # Simulated report parameters (e.g. from Gemini multimodal extraction of JPG/PDF)
    entities = [
        {"entity_type": "LAB_PARAMETER", "parameter_name": "Platelet Count", "numeric_value": 34000.0, "unit": "/uL"},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "Hematocrit", "numeric_value": 48.5, "unit": "%"},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "WBC Count", "numeric_value": 2900.0, "unit": "/uL"},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "Hemoglobin", "numeric_value": 15.2, "unit": "g/dL"},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "Neutrophil Pct", "numeric_value": 68.0, "unit": "%"},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "Lymphocyte Pct", "numeric_value": 24.0, "unit": "%"},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "NS1 Antigen", "numeric_value": 1.0, "unit": "index"},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "SGOT", "numeric_value": 142.0, "unit": "U/L"},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "SGPT", "numeric_value": 98.0, "unit": "U/L"},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "MPV", "numeric_value": 11.2, "unit": "fL"},
    ]

    res = disease_ml_service.run_inference(entities=entities, extracted_text="Patient positive for Dengue NS1 antigen.")
    
    print(f"Model Version:     {res['model_version']}")
    print(f"Active Router:     {res['active_expert']}")
    print(f"Predicted Grade:   WHO Grade {res['predicted_grade']} ({res['severity_label']})")
    print(f"Confidence:        {res['confidence']}%")
    print(f"Overall Risk:      {res['overall_risk']}")
    print(f"Panic Alerts:      {res['panic_alerts']}")
    print(f"Clinical Ratios:   {res['clinical_ratios']}")
    print(f"Top SHAP Drivers:  {len(res['shap_explanations'])} features explained")
    for s in res['shap_explanations'][:3]:
        print(f"   - {s['feature']} = {s['value']} (SHAP: {s['shap_value']}, {s['direction']})")

    assert res['model_version'].startswith("DengueNet v5"), "Wrong model version"
    assert "Expert A" in res['active_expert'], "Should route to Expert A when serology is present"
    assert res['predicted_grade'] >= 2, "Thrombocytopenia 34k + HCT 48.5% should be Grade >= 2"
    assert "PLI" in res['clinical_ratios'] and "NLR" in res['clinical_ratios'], "Clinical ratios missing"
    print(">>> TEST 1 PASSED SUCCESSFULLY!")
    return res

def test_rapid_cbc_expert_b():
    print("\n" + "="*70)
    print("TEST 2: Rapid Emergency CBC-Only Triage (No Serology) -> Expert B Routing")
    print("="*70)

    # Emergency triage CBC without NS1/IgM
    entities = [
        {"entity_type": "LAB_PARAMETER", "parameter_name": "Platelet Count", "numeric_value": 18000.0, "unit": "/uL"},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "Hematocrit", "numeric_value": 55.2, "unit": "%"},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "WBC Count", "numeric_value": 2100.0, "unit": "/uL"},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "Hemoglobin", "numeric_value": 16.8, "unit": "g/dL"},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "Neutrophil Pct", "numeric_value": 75.0, "unit": "%"},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "Lymphocyte Pct", "numeric_value": 18.0, "unit": "%"},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "MPV", "numeric_value": 12.4, "unit": "fL"},
    ]

    res = disease_ml_service.run_inference(entities=entities, extracted_text="Emergency room acute febrile illness triage.")
    
    print(f"Model Version:     {res['model_version']}")
    print(f"Active Router:     {res['active_expert']}")
    print(f"Predicted Grade:   WHO Grade {res['predicted_grade']} ({res['severity_label']})")
    print(f"Confidence:        {res['confidence']}%")
    print(f"Panic Alerts:      {res['panic_alerts']}")
    print(f"Clinical Ratios:   {res['clinical_ratios']}")

    assert "Expert B" in res['active_expert'], "Should route to Expert B when serology is absent"
    assert res['predicted_grade'] == 3, "Platelet 18k and HCT 55.2% MUST trigger WHO Grade 3 (Severe Dengue)"
    assert len(res['panic_alerts']) >= 1, "Panic alerts must trigger for Platelet < 20k"
    print(">>> TEST 2 PASSED SUCCESSFULLY!")
    return res

def test_negative_control():
    print("\n" + "="*70)
    print("TEST 3: Healthy Baseline / Negative Control")
    print("="*70)

    entities = [
        {"entity_type": "LAB_PARAMETER", "parameter_name": "Platelet Count", "numeric_value": 285000.0, "unit": "/uL"},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "Hematocrit", "numeric_value": 41.0, "unit": "%"},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "WBC Count", "numeric_value": 6800.0, "unit": "/uL"},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "Hemoglobin", "numeric_value": 14.1, "unit": "g/dL"},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "Neutrophil Pct", "numeric_value": 56.0, "unit": "%"},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "Lymphocyte Pct", "numeric_value": 34.0, "unit": "%"},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "NS1 Antigen", "numeric_value": 0.0, "unit": "index"},
        {"entity_type": "LAB_PARAMETER", "parameter_name": "Dengue IgM", "numeric_value": 0.0, "unit": "index"},
    ]

    res = disease_ml_service.run_inference(entities=entities, extracted_text="Routine annual health checkup.")
    print(f"Predicted Grade:   WHO Grade {res['predicted_grade']} ({res['severity_label']})")
    print(f"Confidence:        {res['confidence']}%")
    print(f"Panic Alerts:      {res['panic_alerts']}")

    assert res['predicted_grade'] == 0, "Normal CBC + negative serology must be Grade 0 (Negative)"
    print(">>> TEST 3 PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    test_full_panel_expert_a()
    test_rapid_cbc_expert_b()
    test_negative_control()
    print("\n" + "="*70)
    print("ALL E2E DENGUENET V5 INFERENCE TESTS PASSED!")
    print("="*70)

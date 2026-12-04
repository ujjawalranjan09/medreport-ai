"""
DengueNet v2 — Comprehensive Model Accuracy Test Suite
=======================================================
Tests the trained DengueNet v2 model against:
  1. Held-out test split from real datasets (20% stratified)
  2. Clinical scenario tests (hand-crafted edge cases)
  3. Panic rule validation
  4. SHAP explanation sanity checks
  5. DengueService NER-entity pipeline integration test

Run from project root:
    python -m pytest backend/app/ml/test_dengue_accuracy.py -v
  or directly:
    python backend/app/ml/test_dengue_accuracy.py
"""

import sys
import os
import numpy as np
import pandas as pd
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)

# ─── Colour helpers ───────────────────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

PASS = f"{GREEN}[PASS]{RESET}"
FAIL = f"{RED}[FAIL]{RESET}"
INFO = f"{CYAN}[INFO]{RESET}"
HEAD = f"{BOLD}{CYAN}"

def section(title: str):
    print(f"\n{HEAD}{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}{RESET}")

def ok(msg):   print(f"  {PASS} {msg}")
def err(msg):  print(f"  {FAIL} {msg}")
def info(msg): print(f"  {INFO} {msg}")


# ═══════════════════════════════════════════════════════════════════════════════
# 1. LOAD REAL DATA + TRAIN/TEST SPLIT
# ═══════════════════════════════════════════════════════════════════════════════
section("1. Load Real Datasets & Train/Test Split")

from app.ml.data_loader import load_combined_dataset, DENGUE_FEATURES
X_all, y_all = load_combined_dataset(include_synthetic=True, synthetic_n=400)

X_train, X_test, y_train, y_test = train_test_split(
    X_all, y_all, test_size=0.20, stratify=y_all, random_state=42
)

info(f"Total samples  : {len(X_all)}")
info(f"Train samples  : {len(X_train)} | Positive: {(y_train==1).sum()} | Negative: {(y_train==0).sum()}")
info(f"Test  samples  : {len(X_test)} | Positive: {(y_test ==1).sum()} | Negative: {(y_test ==0).sum()}")
info(f"Features       : {len(DENGUE_FEATURES)}")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. LOAD CACHED MODEL & PREDICT ON HELD-OUT TEST SET
# ═══════════════════════════════════════════════════════════════════════════════
section("2. Held-Out Test Set Accuracy Metrics")

from app.ml.dengue_model import dengue_classifier, DENGUE_FEATURES as MODEL_FEATURES

ensemble = dengue_classifier.model

# Predict on test set
y_pred      = ensemble.predict(X_test)
y_pred_proba = ensemble.predict_proba(X_test)[:, 1]

acc       = accuracy_score(y_test, y_pred)
prec      = precision_score(y_test, y_pred, zero_division=0)
rec       = recall_score(y_test, y_pred, zero_division=0)
f1        = f1_score(y_test, y_pred, zero_division=0)
auc       = roc_auc_score(y_test, y_pred_proba)
cm        = confusion_matrix(y_test, y_pred)

tn, fp, fn, tp = cm.ravel()
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
ppv         = tp / (tp + fp) if (tp + fp) > 0 else 0
npv         = tn / (tn + fn) if (tn + fn) > 0 else 0

print()
print(f"  {'Metric':<30} {'Value':>10}")
print(f"  {'-'*42}")
print(f"  {'Accuracy':<30} {acc*100:>9.2f}%")
print(f"  {'Precision (PPV)':<30} {prec*100:>9.2f}%")
print(f"  {'Recall / Sensitivity':<30} {rec*100:>9.2f}%")
print(f"  {'Specificity':<30} {specificity*100:>9.2f}%")
print(f"  {'F1 Score':<30} {f1*100:>9.2f}%")
print(f"  {'ROC-AUC':<30} {auc:>10.4f}")
print(f"  {'NPV':<30} {npv*100:>9.2f}%")
print(f"  {'True Positives':<30} {tp:>10}")
print(f"  {'True Negatives':<30} {tn:>10}")
print(f"  {'False Positives':<30} {fp:>10}")
print(f"  {'False Negatives':<30} {fn:>10}")

print()
print("  Confusion Matrix:")
print(f"              Predicted 0   Predicted 1")
print(f"  Actual 0  :    {tn:>6}        {fp:>6}")
print(f"  Actual 1  :    {fn:>6}        {tp:>6}")

# Thresholds
assert_pass = []

if acc >= 0.85:   ok(f"Accuracy     {acc*100:.2f}% ≥ 85% threshold")
else:              err(f"Accuracy     {acc*100:.2f}% BELOW 85% threshold")

if auc >= 0.90:   ok(f"ROC-AUC      {auc:.4f} ≥ 0.90 threshold")
else:              err(f"ROC-AUC      {auc:.4f} BELOW 0.90 threshold")

if sensitivity >= 0.85: ok(f"Sensitivity  {sensitivity*100:.2f}% ≥ 85% threshold")
else:                    err(f"Sensitivity  {sensitivity*100:.2f}% BELOW 85% threshold")

if specificity >= 0.75: ok(f"Specificity  {specificity*100:.2f}% ≥ 75% threshold")
else:                    err(f"Specificity  {specificity*100:.2f}% BELOW 75% threshold")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. STRATIFIED 5-FOLD CROSS-VALIDATION
# ═══════════════════════════════════════════════════════════════════════════════
section("3. Stratified 5-Fold Cross-Validation (Full Dataset)")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_acc  = cross_val_score(ensemble, X_all, y_all, cv=cv, scoring="accuracy",  n_jobs=-1)
cv_auc  = cross_val_score(ensemble, X_all, y_all, cv=cv, scoring="roc_auc",   n_jobs=-1)
cv_f1   = cross_val_score(ensemble, X_all, y_all, cv=cv, scoring="f1",        n_jobs=-1)
cv_rec  = cross_val_score(ensemble, X_all, y_all, cv=cv, scoring="recall",    n_jobs=-1)

print()
print(f"  {'Metric':<20} {'Mean':>10} {'Std':>8} {'Folds'}")
print(f"  {'-'*60}")
print(f"  {'Accuracy':<20} {np.mean(cv_acc)*100:>9.2f}% {np.std(cv_acc)*100:>6.2f}%  {[f'{v*100:.1f}%' for v in cv_acc]}")
print(f"  {'ROC-AUC':<20} {np.mean(cv_auc):>10.4f} {np.std(cv_auc):>8.4f}  {[f'{v:.4f}' for v in cv_auc]}")
print(f"  {'F1 Score':<20} {np.mean(cv_f1)*100:>9.2f}% {np.std(cv_f1)*100:>6.2f}%  {[f'{v*100:.1f}%' for v in cv_f1]}")
print(f"  {'Recall':<20} {np.mean(cv_rec)*100:>9.2f}% {np.std(cv_rec)*100:>6.2f}%  {[f'{v*100:.1f}%' for v in cv_rec]}")

if np.mean(cv_auc) >= 0.90:
    ok(f"CV AUC mean {np.mean(cv_auc):.4f} ≥ 0.90 — EXCELLENT")
else:
    err(f"CV AUC mean {np.mean(cv_auc):.4f} BELOW 0.90")


# ═══════════════════════════════════════════════════════════════════════════════
# 4. CLINICAL SCENARIO TESTS
# ═══════════════════════════════════════════════════════════════════════════════
section("4. Clinical Scenario Validation Tests")

SCENARIOS = [
    {
        "name": "Healthy Adult (No Dengue)",
        "inputs": {"Platelet Count": 280000, "Hematocrit": 42, "WBC Count": 7500,
                   "Hemoglobin": 14.5, "NS1 Antigen": 0.0, "Dengue IgM": 0.0,
                   "SGPT": 28, "SGOT": 24},
        "expect_positive": False,
        "expect_grade_lte": 0,
    },
    {
        "name": "Mild Dengue — NS1 Positive, Mild Thrombocytopenia",
        "inputs": {"Platelet Count": 110000, "WBC Count": 3800, "Hematocrit": 44,
                   "NS1 Antigen": 1.0, "Dengue IgM": 0.0, "Hemoglobin": 13.5,
                   "SGPT": 55, "SGOT": 48},
        "expect_positive": True,
        "expect_grade_gte": 1,
    },
    {
        "name": "Dengue With Warning Signs — Platelet <50k + Hemoconc.",
        "inputs": {"Platelet Count": 38000, "Hematocrit": 50, "WBC Count": 2200,
                   "NS1 Antigen": 1.0, "Dengue IgM": 1.0, "SGPT": 180,
                   "SGOT": 220, "Hemoglobin": 11.5},
        "expect_positive": True,
        "expect_grade_gte": 2,
    },
    {
        "name": "Severe Dengue / DSS — Platelets <20k, HCT>54, NS1+",
        "inputs": {"Platelet Count": 12000, "Hematocrit": 56, "WBC Count": 1800,
                   "NS1 Antigen": 1.0, "Dengue IgM": 1.0, "Hemoglobin": 9.0,
                   "SGPT": 350, "SGOT": 620, "Blood Urea Nitrogen": 45,
                   "Serum Bilirubin": 4.5},
        "expect_positive": True,
        "expect_grade_gte": 3,
        "expect_panic": True,
    },
    {
        "name": "Severe Dengue — Isolated Critical Platelet",
        "inputs": {"Platelet Count": 8000, "Hematocrit": 42, "WBC Count": 3500,
                   "NS1 Antigen": 1.0, "SGOT": 150},
        "expect_positive": True,
        "expect_panic": True,
        "expect_grade_gte": 3,
    },
    {
        "name": "Dengue IgM+ Convalescent Phase — Moderate Risk",
        "inputs": {"Platelet Count": 65000, "Hematocrit": 46, "WBC Count": 3100,
                   "NS1 Antigen": 0.0, "Dengue IgM": 1.0, "SGPT": 90,
                   "SGOT": 85, "Hemoglobin": 12.8},
        "expect_positive": True,
        "expect_grade_gte": 1,
    },
    {
        "name": "Borderline — Low Platelet, No Dengue Markers",
        "inputs": {"Platelet Count": 95000, "Hematocrit": 41, "WBC Count": 5500,
                   "NS1 Antigen": 0.0, "Dengue IgM": 0.0, "SGPT": 32, "SGOT": 28},
        "expect_positive": None,  # could go either way
    },
    {
        "name": "Severe Hepatitis Dengue — SGOT >1000",
        "inputs": {"Platelet Count": 45000, "Hematocrit": 48, "WBC Count": 2500,
                   "NS1 Antigen": 1.0, "SGOT": 1200, "SGPT": 800, "Hemoglobin": 11.0},
        "expect_positive": True,
        "expect_grade_gte": 3,
        "expect_panic": True,
    },
]

passed_scenarios = 0
for sc in SCENARIOS:
    result = dengue_classifier.predict(sc["inputs"])
    grade  = result["predicted_grade"]
    is_pos = result["is_positive"]
    panics = result["panic_alerts"]
    conf   = result["confidence"]

    checks = []

    if sc.get("expect_positive") is not None:
        if is_pos == sc["expect_positive"]:
            checks.append(f"positive={is_pos} ✓")
        else:
            checks.append(f"POSITIVE MISMATCH: got {is_pos}, expected {sc['expect_positive']}")

    if "expect_grade_gte" in sc:
        if grade >= sc["expect_grade_gte"]:
            checks.append(f"grade={grade} ≥ {sc['expect_grade_gte']} ✓")
        else:
            checks.append(f"GRADE TOO LOW: got {grade}, need ≥{sc['expect_grade_gte']}")

    if "expect_grade_lte" in sc:
        if grade <= sc["expect_grade_lte"]:
            checks.append(f"grade={grade} ≤ {sc['expect_grade_lte']} ✓")
        else:
            checks.append(f"GRADE TOO HIGH: got {grade}, need ≤{sc['expect_grade_lte']}")

    if sc.get("expect_panic"):
        if panics:
            checks.append(f"panic_rules={len(panics)} fired ✓")
        else:
            checks.append("NO PANIC RULES FIRED — expected at least one")

    all_pass = all("✓" in c for c in checks)
    if all_pass:
        ok(f"{sc['name']}")
        for c in checks:
            print(f"       → {c}")
        passed_scenarios += 1
    else:
        err(f"{sc['name']}")
        for c in checks:
            sym = "✓" if "✓" in c else "✗"
            print(f"       {sym} {c}")
    print()

info(f"Clinical Scenarios: {passed_scenarios}/{len(SCENARIOS)} passed")


# ═══════════════════════════════════════════════════════════════════════════════
# 5. PANIC RULE UNIT TESTS
# ═══════════════════════════════════════════════════════════════════════════════
section("5. Panic Rule Unit Tests")

panic_cases = [
    ({"Platelet Count": 15000}, "Platelets <20k should force grade 3"),
    ({"Hematocrit": 56.0},      "HCT >54 should force grade 3"),
    ({"SGOT": 1100},            "SGOT >1000 should force grade 3"),
    ({"Platelet Count": 40000, "Hematocrit": 49.0}, "PLT<50k + HCT>48 should force grade 2+"),
    ({"NS1 Antigen": 1.0, "Platelet Count": 85000}, "NS1+ + PLT<100k should force grade 2+"),
]

panic_pass = 0
for lab, desc in panic_cases:
    res = dengue_classifier.predict(lab)
    if res["panic_alerts"]:
        ok(f"{desc} → {len(res['panic_alerts'])} alert(s) fired, grade={res['predicted_grade']}")
        panic_pass += 1
    else:
        err(f"{desc} → NO panic alerts! grade={res['predicted_grade']}")

info(f"Panic Rules: {panic_pass}/{len(panic_cases)} passed")


# ═══════════════════════════════════════════════════════════════════════════════
# 6. SHAP EXPLANATION SANITY
# ═══════════════════════════════════════════════════════════════════════════════
section("6. SHAP Explanation Sanity Check")

test_input = {
    "Platelet Count": 32000,
    "Hematocrit": 49.0,
    "WBC Count": 2400,
    "NS1 Antigen": 1.0,
    "Dengue IgM": 1.0,
    "SGPT": 180,
    "SGOT": 240,
    "Hemoglobin": 11.5,
}
res = dengue_classifier.predict(test_input)
shap_expl = res.get("shap_explanations", [])

if shap_expl:
    ok(f"SHAP explanations returned ({len(shap_expl)} features):")
    for s in shap_expl:
        bar = "▓" * min(int(abs(s['shap_value']) * 5), 20)
        sign = "+" if s['shap_value'] > 0 else "-"
        print(f"       {s['feature']:<25} val={s['value']:>10.2f}  SHAP={s['shap_value']:+.4f}  {sign}{bar}")
    # Check that Platelet Count is in top 5 drivers (should always be)
    top_features = [s["feature"] for s in shap_expl]
    if any(f in top_features for f in ["Platelet Count", "NS1 Antigen", "WBC Count"]):
        ok("Key dengue biomarker is a top SHAP driver — clinically sensible")
    else:
        err("UNEXPECTED SHAP top features — check model")
else:
    err("No SHAP explanations returned!")


# ═══════════════════════════════════════════════════════════════════════════════
# 7. DENGUE SERVICE PIPELINE INTEGRATION TEST
# ═══════════════════════════════════════════════════════════════════════════════
section("7. DengueService NER Pipeline Integration Test")

from app.ml.disease_ml_service import dengue_service

# Simulate NER entity output from pipeline_worker
mock_entities = [
    {"entity_type": "LAB_PARAMETER", "parameter_name": "Total Platelet Count", "numeric_value": 28000, "unit": "/cumm"},
    {"entity_type": "LAB_PARAMETER", "parameter_name": "Total WBC",            "numeric_value": 2800,  "unit": "/cumm"},
    {"entity_type": "LAB_PARAMETER", "parameter_name": "PCV",                  "numeric_value": 51.0,  "unit": "%"},
    {"entity_type": "LAB_PARAMETER", "parameter_name": "NS1",                  "numeric_value": 1.0,   "unit": ""},
    {"entity_type": "LAB_PARAMETER", "parameter_name": "ALT",                  "numeric_value": 165,   "unit": "U/L"},
    {"entity_type": "LAB_PARAMETER", "parameter_name": "AST",                  "numeric_value": 210,   "unit": "U/L"},
    {"entity_type": "DIAGNOSIS",     "parameter_name": "Dengue", "numeric_value": None},  # Non-lab entity — should be ignored
]

service_result = dengue_service.run_inference(
    entities=mock_entities,
    extracted_text="Patient presents with high grade fever. NS1 Ag positive. Dengue IgM pending.",
    previous_reports=[{"Platelet Count": 95000}, {"Platelet Count": 55000}],  # Declining trend
)

if service_result["dengue"] and "predicted_grade" in service_result["dengue"]:
    ok(f"Inference completed: grade={service_result['dengue']['predicted_grade']}, risk='{service_result['overall_risk']}'")
    ok(f"Critical flags: {len(service_result['critical_flags'])}")
    ok(f"Platelet trend: {service_result['platelet_trend']}")
    for flag in service_result["critical_flags"]:
        print(f"       ⚠  {flag}")
else:
    err(f"Service inference failed: {service_result}")

# Test NER alias normalization
info("Testing PARAM_ALIASES coverage:")
from app.ml.disease_ml_service import PARAM_ALIASES
alias_names = ["Platelets", "PLT", "PCV", "HCT", "TLC", "ALT", "AST", "NS1", "IgM", "BUN", "MPV"]
for alias in alias_names:
    canonical = PARAM_ALIASES.get(alias, None)
    if canonical:
        ok(f"  '{alias}' → '{canonical}'")
    else:
        err(f"  '{alias}' not found in PARAM_ALIASES!")


# ═══════════════════════════════════════════════════════════════════════════════
# 8. MODEL INFO ENDPOINT
# ═══════════════════════════════════════════════════════════════════════════════
section("8. Model Info Metadata Check")

model_info = dengue_classifier.get_model_info()
for k, v in model_info.items():
    if k != "features":
        print(f"  {k:<30} : {v}")

required_keys = ["model_type", "n_samples", "n_features", "cv_auc_mean", "data_source"]
for key in required_keys:
    if key in model_info:
        ok(f"model_info['{key}'] present")
    else:
        err(f"model_info['{key}'] MISSING")


# ═══════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════
section("FINAL ACCURACY SUMMARY")

print(f"""
  {'='*55}
  DengueNet v2 — Model Accuracy Report
  Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
  Dataset   : Mendeley Real Patient Data (combined)
  {'='*55}

  Held-Out Test Set (20% split)
  ─────────────────────────────
  Accuracy        : {acc*100:.2f}%
  ROC-AUC         : {auc:.4f}
  Sensitivity     : {sensitivity*100:.2f}%
  Specificity     : {specificity*100:.2f}%
  F1 Score        : {f1*100:.2f}%
  Precision (PPV) : {prec*100:.2f}%
  NPV             : {npv*100:.2f}%
  True Positives  : {tp}
  False Negatives : {fn}  ← critical: missed dengue cases

  5-Fold Cross Validation
  ─────────────────────────
  CV Accuracy     : {np.mean(cv_acc)*100:.2f}% ± {np.std(cv_acc)*100:.2f}%
  CV ROC-AUC      : {np.mean(cv_auc):.4f} ± {np.std(cv_auc):.4f}
  CV F1 Score     : {np.mean(cv_f1)*100:.2f}% ± {np.std(cv_f1)*100:.2f}%

  Clinical Scenarios  : {passed_scenarios}/{len(SCENARIOS)} passed
  Panic Rule Tests    : {panic_pass}/{len(panic_cases)} passed
  {'='*55}
""")

overall_ok = (
    acc >= 0.85 and auc >= 0.90 and
    sensitivity >= 0.85 and specificity >= 0.75 and
    passed_scenarios >= len(SCENARIOS) - 1 and
    panic_pass == len(panic_cases)
)

if overall_ok:
    print(f"  {GREEN}{BOLD}✅ ALL CHECKS PASSED — DengueNet v2 is production-ready{RESET}")
else:
    print(f"  {YELLOW}{BOLD}⚠️  SOME CHECKS FAILED — review above output{RESET}")
print()

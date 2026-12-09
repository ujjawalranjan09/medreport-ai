"""
Multi-Scenario Hospital Validation: DengueNet v3.5 (1,329 Patients)
====================================================================
1. Trains DengueNet v3.5 with 18 WHO Biomarkers & Clinical Ratios (PLI, NLR, TLP, SII).
2. Performs Blind Validation on the 1,329 Hospital Patients in Two Clinical Workflows:
   - Scenario 1: Full Dengue Workup (CBC + NS1 Antigen Serology)
   - Scenario 2: Screening Triage (CBC Only, Serology Not Yet Available)
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)

def evaluate_scenario(name, clf, X, y, threshold=None):
    print("\n" + "-" * 75)
    print(f"  {name}")
    print("-" * 75)

    y_pred, y_prob = clf.predict_batch(X, threshold=threshold)

    acc  = accuracy_score(y, y_pred)
    prec = precision_score(y, y_pred, zero_division=0)
    rec  = recall_score(y, y_pred, zero_division=0)
    f1   = f1_score(y, y_pred, zero_division=0)
    cm   = confusion_matrix(y, y_pred)
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0
    npv  = tn / (tn + fn) if (tn + fn) > 0 else 0

    try:
        auc = roc_auc_score(y, y_prob)
    except Exception:
        auc = 0.0

    print(f"  {'Metric':<32} {'Value':>12}")
    print(f"  {'-' * 46}")
    print(f"  {'Total Test Patients':<32} {len(y):>12}")
    print(f"  {'Accuracy':<32} {acc * 100:>11.2f}%")
    print(f"  {'Sensitivity / Recall':<32} {rec * 100:>11.2f}%")
    print(f"  {'Specificity':<32} {spec * 100:>11.2f}%")
    print(f"  {'Precision (PPV)':<32} {prec * 100:>11.2f}%")
    print(f"  {'Negative Predictive Value (NPV)':<32} {npv * 100:>11.2f}%")
    print(f"  {'F1 Score':<32} {f1 * 100:>11.2f}%")
    print(f"  {'ROC-AUC Score':<32} {auc:>12.4f}")
    print(f"  {'True Positives (TP)':<32} {tp:>12}")
    print(f"  {'True Negatives (TN)':<32} {tn:>12}")
    print(f"  {'False Positives (FP)':<32} {fp:>12}")
    print(f"  {'False Negatives (FN)':<32} {fn:>12}")

    print("\n  Confusion Matrix:")
    print(f"                  Predicted No-Dengue   Predicted Dengue")
    print(f"  Actual Negative :      {tn:>6}               {fp:>6}")
    print(f"  Actual Positive :      {fn:>6}               {tp:>6}")

    return {"acc": acc, "rec": rec, "spec": spec, "prec": prec, "f1": f1, "auc": auc}


def main():
    print("=" * 75)
    print("  STEP 1: MULTI-COHORT RETRAINING OF DENGUENET V3.5")
    print("  (With 18 Clinical Ratios: PLI, NLR, TLP, SII)")
    print("=" * 75)

    from app.ml.dengue_model import DengueClassifier, MODEL_CACHE_PATH, DENGUE_FEATURES
    from app.ml.data_loader import load_held_out_hospital_test

    if os.path.exists(MODEL_CACHE_PATH):
        os.remove(MODEL_CACHE_PATH)

    print("\nTraining Quad-Ensemble on the four real dengue cohorts (no synthetic rows)...")
    clf = DengueClassifier(force_retrain=True)
    info = clf.get_model_info()

    print("\nTraining Profile:")
    print(f"  Model Version       : {info.get('version')}")
    print(f"  Feature Count       : {info.get('n_features')} biomarkers (including clinical ratios)")
    print(f"  Training Cohorts    : {info.get('n_samples')} rows / {len(info.get('cohorts') or {})} cohorts")
    # Every number here is read back from the training run; nothing is asserted in code.
    cv = info.get("cv_full") or {}
    print(f"  Grouped 5-fold AUC  : {cv.get('auc_roc_mean'):.4f} +/- {cv.get('auc_roc_std'):.4f} "
          f"({cv.get('n_folds_scored')}/{cv.get('n_splits')} folds, {cv.get('scheme')})"
          if cv.get("auc_roc_mean") is not None else "  Grouped 5-fold AUC  : not computed")
    if cv.get("calibration_slope") is not None:
        print(f"  Calibration slope   : {cv['calibration_slope']:.3f}")
    for cohort, score in (info.get("leave_cohort_out") or {}).get("cohorts", {}).items():
        print(f"  Leave-cohort-out    : {cohort:<26} AUC {score.get('auc_roc', 0):.4f}")

    print("\n" + "=" * 75)
    print("  STEP 2: BLIND TESTING ON 1,329 HOSPITAL PATIENTS")
    print("=" * 75)

    # 1. Full Dengue Lab Workup (CBC + NS1 Serology)
    _, X_full, y_test = load_held_out_hospital_test(include_serology=True)
    res_full = evaluate_scenario(
        "SCENARIO 1: FULL DENGUE LAB WORKUP (CBC + NS1 AG SEROLOGY)",
        clf, X_full, y_test, threshold=0.40
    )

    # 2. Pure CBC Triage (Serology Not Yet Available / Rapid Screening)
    _, X_cbc, _ = load_held_out_hospital_test(include_serology=False)
    res_cbc = evaluate_scenario(
        "SCENARIO 2: RAPID HEMATOLOGY TRIAGE (CBC ONLY, NO SEROLOGY)",
        clf, X_cbc, y_test, threshold=0.25
    )

    print("\n" + "=" * 75)
    print("  FINAL ACCURACY & PERFORMANCE COMPARISON")
    print("=" * 75)
    print(f"  Full Dengue Lab Workup (CBC + NS1)   : Accuracy = {res_full['acc']*100:.2f}% | Sensitivity = {res_full['rec']*100:.2f}% | AUC = {res_full['auc']:.4f}")
    print(f"  Rapid Hematology Triage (CBC Only)   : Accuracy = {res_cbc['acc']*100:.2f}% | Sensitivity = {res_cbc['rec']*100:.2f}% | AUC = {res_cbc['auc']:.4f}")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    main()

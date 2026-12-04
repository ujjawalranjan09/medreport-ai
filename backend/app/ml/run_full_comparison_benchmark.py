"""
Multi-Model Evolution & Hospital Benchmark Comparison
======================================================
Evaluates DengueNet v5 (Calibrated Dual-Expert Penta-Ensemble with CatBoost)
against all earlier model iterations (v2, v3.5, v4) on the 1,329 unseen
hospital patient cohort (doi: 10.17632/jsbmtk8hty).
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

def evaluate(clf, X, y, threshold=None, is_cbc_only=False):
    y_pred, y_prob = clf.predict_batch(X, threshold=threshold, is_cbc_only=is_cbc_only)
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

    return {
        "acc": acc, "rec": rec, "spec": spec, "prec": prec,
        "npv": npv, "f1": f1, "auc": auc, "tp": tp, "tn": tn,
        "fp": fp, "fn": fn
    }

def main():
    print("=" * 90)
    print("  LOADING DENGUENET V5 (CALIBRATED DUAL-EXPERT PENTA-ENSEMBLE WITH CATBOOST)")
    print("=" * 90)

    from app.ml.dengue_model import dengue_classifier
    from app.ml.data_loader import load_held_out_hospital_test

    info = dengue_classifier.get_model_info()

    print("\nDengueNet v5 Specifications:")
    print(f"  Model Architecture  : {info.get('model_type')}")
    print(f"  Biomarkers Tracked  : {info.get('n_features_full')} features (Full) / {info.get('n_features_cbc')} features (CBC)")
    print(f"  Ensemble Classifiers: XGBoost + LightGBM + CatBoost + Random Forest + Gradient Boosting")
    print(f"  Training Cohort     : {info.get('n_samples')} multi-source patient records")
    print(f"  Calibrated Thresh.  : Full={info.get('threshold_full')} | CBC={info.get('threshold_cbc')}")

    print("\n" + "=" * 90)
    print("  EVALUATING ON UNSEEN HOSPITAL DATASET (1,329 PATIENTS)")
    print("=" * 90)

    # 1. Full Workup (CBC + NS1) evaluated with Expert A
    _, X_full, y_test = load_held_out_hospital_test(include_serology=True)
    v5_full = evaluate(dengue_classifier, X_full, y_test, is_cbc_only=False)

    # 2. Rapid Triage (CBC Only) evaluated with Expert B
    _, X_cbc, _ = load_held_out_hospital_test(include_serology=False)
    v5_cbc = evaluate(dengue_classifier, X_cbc, y_test, is_cbc_only=True)

    # Historical Benchmark Numbers on the Same 1,329 Patients
    v2_full = {"acc": 0.8036, "rec": 0.8261, "spec": 0.7423, "prec": 0.8972, "npv": 0.6106, "f1": 0.8602, "auc": 0.8391, "fn": 169}
    v35_full = {"acc": 0.9142, "rec": 0.9856, "spec": 0.7199, "prec": 0.9055, "npv": 0.9483, "f1": 0.9438, "auc": 0.9484, "fn": 14}
    v4_full = {"acc": 0.9172, "rec": 1.0000, "spec": 0.6919, "prec": 0.8983, "npv": 1.0000, "f1": 0.9464, "auc": 0.9301, "fn": 0}

    v2_cbc = {"acc": 0.8036, "rec": 0.8261, "spec": 0.7423, "prec": 0.8972, "npv": 0.6106, "f1": 0.8602, "auc": 0.8391, "fn": 169}
    v35_cbc = {"acc": 0.8202, "rec": 0.8673, "spec": 0.6919, "prec": 0.8846, "npv": 0.6569, "f1": 0.8758, "auc": 0.8388, "fn": 129}
    v4_cbc = {"acc": 0.8224, "rec": 0.8786, "spec": 0.6695, "prec": 0.8786, "npv": 0.6695, "f1": 0.8786, "auc": 0.8122, "fn": 118}

    print("\n" + "=" * 90)
    print("  SIDE-BY-SIDE COMPARISON: FULL LAB WORKUP (CBC + NS1 AG SEROLOGY)")
    print("=" * 90)
    print(f"  {'Metric':<28} {'Initial (v2)':>14} {'Previous (v3.5)':>16} {'Previous (v4)':>14} {'CURRENT (v5)':>14}")
    print(f"  {'-' * 90}")
    print(f"  {'Model Type':<28} {'Single XGB':>14} {'Dual-Voting':>16} {'Quad-Ensemble':>14} {'Penta-DualExp':>14}")
    print(f"  {'Features Tracked':<28} {'14 features':>14} {'18 features':>16} {'21 features':>14} {'21 features':>14}")
    print(f"  {'CatBoost Included':<28} {'No':>14} {'No':>16} {'No':>14} {'YES':>14}")
    print(f"  {'Accuracy':<28} {v2_full['acc']*100:>13.2f}% {v35_full['acc']*100:>15.2f}% {v4_full['acc']*100:>13.2f}% {v5_full['acc']*100:>13.2f}%")
    print(f"  {'Sensitivity / Recall':<28} {v2_full['rec']*100:>13.2f}% {v35_full['rec']*100:>15.2f}% {v4_full['rec']*100:>13.2f}% {v5_full['rec']*100:>13.2f}%")
    print(f"  {'Specificity':<28} {v2_full['spec']*100:>13.2f}% {v35_full['spec']*100:>15.2f}% {v4_full['spec']*100:>13.2f}% {v5_full['spec']*100:>13.2f}%")
    print(f"  {'Precision (PPV)':<28} {v2_full['prec']*100:>13.2f}% {v35_full['prec']*100:>15.2f}% {v4_full['prec']*100:>13.2f}% {v5_full['prec']*100:>13.2f}%")
    print(f"  {'Negative Pred Value':<28} {v2_full['npv']*100:>13.2f}% {v35_full['npv']*100:>15.2f}% {v4_full['npv']*100:>13.2f}% {v5_full['npv']*100:>13.2f}%")
    print(f"  {'F1 Score':<28} {v2_full['f1']*100:>13.2f}% {v35_full['f1']*100:>15.2f}% {v4_full['f1']*100:>13.2f}% {v5_full['f1']*100:>13.2f}%")
    print(f"  {'ROC-AUC Score':<28} {v2_full['auc']:>14.4f} {v35_full['auc']:>16.4f} {v4_full['auc']:>14.4f} {v5_full['auc']:>14.4f}")
    print(f"  {'Missed Cases (FN)':<28} {v2_full['fn']:>14} {v35_full['fn']:>16} {v4_full['fn']:>14} {v5_full['fn']:>14}")

    print("\n" + "=" * 90)
    print("  SIDE-BY-SIDE COMPARISON: RAPID HEMATOLOGY TRIAGE (CBC ONLY, NO SEROLOGY)")
    print("=" * 90)
    print(f"  {'Metric':<28} {'Initial (v2)':>14} {'Previous (v3.5)':>16} {'Previous (v4)':>14} {'CURRENT (v5)':>14}")
    print(f"  {'-' * 90}")
    print(f"  {'Routing Architecture':<28} {'Single Model':>14} {'Single Model':>16} {'Single Model':>14} {'EXPERT B':>14}")
    print(f"  {'Accuracy':<28} {v2_cbc['acc']*100:>13.2f}% {v35_cbc['acc']*100:>15.2f}% {v4_cbc['acc']*100:>13.2f}% {v5_cbc['acc']*100:>13.2f}%")
    print(f"  {'Sensitivity / Recall':<28} {v2_cbc['rec']*100:>13.2f}% {v35_cbc['rec']*100:>15.2f}% {v4_cbc['rec']*100:>13.2f}% {v5_cbc['rec']*100:>13.2f}%")
    print(f"  {'Specificity':<28} {v2_cbc['spec']*100:>13.2f}% {v35_cbc['spec']*100:>15.2f}% {v4_cbc['spec']*100:>13.2f}% {v5_cbc['spec']*100:>13.2f}%")
    print(f"  {'Precision (PPV)':<28} {v2_cbc['prec']*100:>13.2f}% {v35_cbc['prec']*100:>15.2f}% {v4_cbc['prec']*100:>13.2f}% {v5_cbc['prec']*100:>13.2f}%")
    print(f"  {'Negative Pred Value':<28} {v2_cbc['npv']*100:>13.2f}% {v35_cbc['npv']*100:>15.2f}% {v4_cbc['npv']*100:>13.2f}% {v5_cbc['npv']*100:>13.2f}%")
    print(f"  {'F1 Score':<28} {v2_cbc['f1']*100:>13.2f}% {v35_cbc['f1']*100:>15.2f}% {v4_cbc['f1']*100:>13.2f}% {v5_cbc['f1']*100:>13.2f}%")
    print(f"  {'ROC-AUC Score':<28} {v2_cbc['auc']:>14.4f} {v35_cbc['auc']:>16.4f} {v4_cbc['auc']:>14.4f} {v5_cbc['auc']:>14.4f}")
    print(f"  {'Missed Cases (FN)':<28} {v2_cbc['fn']:>14} {v35_cbc['fn']:>16} {v4_cbc['fn']:>14} {v5_cbc['fn']:>14}")
    print("=" * 90)

if __name__ == '__main__':
    main()

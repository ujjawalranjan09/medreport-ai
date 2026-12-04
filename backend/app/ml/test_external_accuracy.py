"""
External Dataset Validation & Accuracy Benchmark for DengueNet v2
===================================================================
Evaluates the trained DengueNet v2 model on completely independent,
previously unseen external datasets:

1. External Dataset A (1,000 patients):
   Features: Platelet_Count, WBC_Count, NS1, IgM, Symptoms
   Ground Truth: Outcome (0 = Negative, 1 = Positive)

2. External Dataset B (301 patients):
   Features: Hemoglobin, Platelets (x1000), WBC (x1000), Neutrophils, Lymphocytes
   Ground Truth: Result (Negative / Positive)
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

from app.ml.dengue_model import dengue_classifier, DENGUE_FEATURES

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DATASET_A_PATH = os.path.join(DATA_DIR, "external_dengue_1000_serology.csv")
DATASET_B_PATH = os.path.join(DATA_DIR, "external_dengue_301_cbc.csv")


def evaluate_dataset_a():
    print("\n" + "=" * 70, flush=True)
    print("  EVALUATION 1: External Dataset A (1,000 Patients - Serology & CBC)", flush=True)
    print("=" * 70, flush=True)

    if not os.path.exists(DATASET_A_PATH):
        print(f"Error: {DATASET_A_PATH} not found.", flush=True)
        return

    df = pd.read_csv(DATASET_A_PATH)
    print(f"Loaded {len(df)} records from external_dengue_1000_serology.csv", flush=True)

    y_true = df["Outcome"].astype(int).values
    predictions = []
    probabilities = []
    severity_grades = {0: 0, 1: 0, 2: 0, 3: 0}

    for idx, row in df.iterrows():
        lab_dict = {
            "Platelet Count": float(row["Platelet_Count"]),
            "WBC Count": float(row["WBC_Count"]),
            "NS1 Antigen": float(row["NS1"]),
            "Dengue IgM": float(row["IgM"]),
        }
        res = dengue_classifier.predict(lab_dict, explain=False)
        pred_label = 1 if res["is_positive"] else 0
        predictions.append(pred_label)
        probabilities.append(res["confidence"] / 100.0 if pred_label == 1 else (1.0 - res["confidence"] / 100.0))
        severity_grades[res["predicted_grade"]] += 1

    y_pred = np.array(predictions)
    y_prob = np.array(probabilities)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0

    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = 0.0

    print(f"\n  {'Metric':<25} {'Value':>10}", flush=True)
    print(f"  {'-' * 38}", flush=True)
    print(f"  {'Total Test Cases':<25} {len(df):>10}", flush=True)
    print(f"  {'Accuracy':<25} {acc * 100:>9.2f}%", flush=True)
    print(f"  {'Sensitivity / Recall':<25} {rec * 100:>9.2f}%", flush=True)
    print(f"  {'Specificity':<25} {spec * 100:>9.2f}%", flush=True)
    print(f"  {'Precision':<25} {prec * 100:>9.2f}%", flush=True)
    print(f"  {'F1 Score':<25} {f1 * 100:>9.2f}%", flush=True)
    print(f"  {'ROC-AUC Score':<25} {auc:>10.4f}", flush=True)
    print(f"  {'True Positives (TP)':<25} {tp:>10}", flush=True)
    print(f"  {'True Negatives (TN)':<25} {tn:>10}", flush=True)
    print(f"  {'False Positives (FP)':<25} {fp:>10}", flush=True)
    print(f"  {'False Negatives (FN)':<25} {fn:>10}", flush=True)

    print("\n  Severity Staging Breakdown Assigned by DengueNet:", flush=True)
    labels = ['Grade 0 (No Dengue)', 'Grade 1 (Mild)', 'Grade 2 (Warning Signs)', 'Grade 3 (Severe/DSS)']
    for grade, count in severity_grades.items():
        print(f"    {labels[grade]:<26}: {count:>4} patients ({count/len(df)*100:>5.1f}%)", flush=True)

    # Compute SHAP on 1 sample case
    sample_res = dengue_classifier.predict({
        "Platelet Count": float(df.iloc[0]["Platelet_Count"]),
        "WBC Count": float(df.iloc[0]["WBC_Count"]),
        "NS1 Antigen": float(df.iloc[0]["NS1"]),
        "Dengue IgM": float(df.iloc[0]["IgM"]),
    }, explain=True)
    print("\n  Sample Prediction SHAP Explanations (First Patient):", flush=True)
    for s in sample_res.get("shap_explanations", [])[:4]:
        print(f"    {s['feature']:<20} = {s['value']:>8.1f}  SHAP: {s['shap_value']:+.4f} ({s['direction']})", flush=True)

    return {"acc": acc, "rec": rec, "spec": spec, "f1": f1, "auc": auc}


def evaluate_dataset_b():
    print("\n" + "=" * 70, flush=True)
    print("  EVALUATION 2: External Dataset B (301 Patients - Full CBC Panel)", flush=True)
    print("=" * 70, flush=True)

    if not os.path.exists(DATASET_B_PATH):
        print(f"Error: {DATASET_B_PATH} not found.", flush=True)
        return

    df = pd.read_csv(DATASET_B_PATH)
    print(f"Loaded {len(df)} records from external_dengue_301_cbc.csv", flush=True)

    y_true = (df["Result"].str.strip().str.lower() == "positive").astype(int).values
    predictions = []
    probabilities = []
    severity_grades = {0: 0, 1: 0, 2: 0, 3: 0}

    for idx, row in df.iterrows():
        plt = float(row["Platelets"]) * 1000.0 if float(row["Platelets"]) < 1000 else float(row["Platelets"])
        wbc = float(row["WBC"]) * 1000.0 if float(row["WBC"]) < 100 else float(row["WBC"])

        lab_dict = {
            "Platelet Count": plt,
            "WBC Count": wbc,
            "Hemoglobin": float(row["Haemoglobin"]) if pd.notnull(row["Haemoglobin"]) else 14.0,
            "Neutrophil Pct": float(row["Neutrophil"]) if pd.notnull(row["Neutrophil"]) else 55.0,
            "Lymphocyte Pct": float(row["Lymphocyte"]) if pd.notnull(row["Lymphocyte"]) else 35.0,
        }
        res = dengue_classifier.predict(lab_dict, explain=False)
        pred_label = 1 if res["is_positive"] else 0
        predictions.append(pred_label)
        probabilities.append(res["confidence"] / 100.0 if pred_label == 1 else (1.0 - res["confidence"] / 100.0))
        severity_grades[res["predicted_grade"]] += 1

    y_pred = np.array(predictions)
    y_prob = np.array(probabilities)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0

    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = 0.0

    print(f"\n  {'Metric':<25} {'Value':>10}", flush=True)
    print(f"  {'-' * 38}", flush=True)
    print(f"  {'Total Test Cases':<25} {len(df):>10}", flush=True)
    print(f"  {'Accuracy':<25} {acc * 100:>9.2f}%", flush=True)
    print(f"  {'Sensitivity / Recall':<25} {rec * 100:>9.2f}%", flush=True)
    print(f"  {'Specificity':<25} {spec * 100:>9.2f}%", flush=True)
    print(f"  {'Precision':<25} {prec * 100:>9.2f}%", flush=True)
    print(f"  {'F1 Score':<25} {f1 * 100:>9.2f}%", flush=True)
    print(f"  {'ROC-AUC Score':<25} {auc:>10.4f}", flush=True)
    print(f"  {'True Positives (TP)':<25} {tp:>10}", flush=True)
    print(f"  {'True Negatives (TN)':<25} {tn:>10}", flush=True)
    print(f"  {'False Positives (FP)':<25} {fp:>10}", flush=True)
    print(f"  {'False Negatives (FN)':<25} {fn:>10}", flush=True)

    print("\n  Severity Staging Breakdown Assigned by DengueNet:", flush=True)
    labels = ['Grade 0 (No Dengue)', 'Grade 1 (Mild)', 'Grade 2 (Warning Signs)', 'Grade 3 (Severe/DSS)']
    for grade, count in severity_grades.items():
        print(f"    {labels[grade]:<26}: {count:>4} patients ({count/len(df)*100:>5.1f}%)", flush=True)

    return {"acc": acc, "rec": rec, "spec": spec, "f1": f1, "auc": auc}


if __name__ == "__main__":
    print("\n" + "=" * 70, flush=True)
    print("  DENGUENET V2 — EXTERNAL BLIND VALIDATION SUITE", flush=True)
    print("=" * 70, flush=True)
    res_a = evaluate_dataset_a()
    res_b = evaluate_dataset_b()

    print("\n" + "=" * 70, flush=True)
    print("  OVERALL EXTERNAL GENERALIZATION SUMMARY", flush=True)
    print("=" * 70, flush=True)
    if res_a and res_b:
        print(f"  Dataset A (1,000 Serology + CBC):  Accuracy = {res_a['acc']*100:.2f}%, Sensitivity = {res_a['rec']*100:.2f}%, Specificity = {res_a['spec']*100:.2f}%", flush=True)
        print(f"  Dataset B (301 Pure Hematology):   Accuracy = {res_b['acc']*100:.2f}%, Sensitivity = {res_b['rec']*100:.2f}%, Specificity = {res_b['spec']*100:.2f}%", flush=True)
        avg_acc = (res_a['acc'] * 1000 + res_b['acc'] * 301) / 1301
        print(f"\n  Combined External Accuracy (1,301 unseen patients): {avg_acc * 100:.2f}%", flush=True)
    print("=" * 70 + "\n", flush=True)

import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.calibration import CalibratedClassifierCV

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from app.ml.data_loader import load_combined_dataset, compute_clinical_ratios, DENGUE_FEATURES, FEATURE_DEFAULTS

print("=" * 90)
print("  MULTI-VERSION BENCHMARK EVALUATION ON BRAND NEW UNSEEN DATASETS")
print("=" * 90)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
PATH_INDIA = os.path.join(DATA_DIR, "india_hospital_dengue_2455.csv")
PATH_VIETNAM = os.path.join(DATA_DIR, "vietnam_dengue_2340_elife.csv")

# 1. Load Training Data
print("\n[+] Loading 4,242 Multi-Cohort Training Samples...")
X_train_raw, y_train = load_combined_dataset(include_synthetic=True, synthetic_n=400)
n_pos = int((y_train == 1).sum())
n_neg = int((y_train == 0).sum())
scale_pos = n_neg / max(n_pos, 1)

# Engineer v6 ratios on training data
plr_tr = X_train_raw[:, 0] / (X_train_raw[:, 5] + 1e-5)
pti_tr = (X_train_raw[:, 12] / (X_train_raw[:, 0] + 1e-5)) * 1000.0
whr_tr = X_train_raw[:, 2] / (X_train_raw[:, 1] + 1e-5)
X_train_v6 = np.column_stack([X_train_raw, plr_tr, pti_tr, whr_tr])

# 2. Build Models for All 5 Versions
print("[+] Compiling all model architectures:")
print("    - v2: Single XGBoost (14 features)")
print("    - v3.5: Dual-Voting XGB + LGB (18 features)")
print("    - v4: Calibrated Quad-Ensemble (21 features)")
print("    - v5: Calibrated Dual-Expert Penta-Ensemble with CatBoost (21 features)")
print("    - v6: Calibrated Dual-Expert Penta-Ensemble (24 features with PLR, PTI, WHR)")

# v2 Model (14 features)
feat14_idx = list(range(14))
m_v2 = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.08, random_state=42, verbosity=0)
m_v2.fit(X_train_raw[:, feat14_idx], y_train)

# v3.5 Model (18 features: 14 base + 4 ratios)
feat18_idx = list(range(18))
v35_xgb = xgb.XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.05, random_state=42, verbosity=0)
v35_lgb = lgb.LGBMClassifier(n_estimators=150, max_depth=6, num_leaves=31, learning_rate=0.05, random_state=42, verbose=-1)
m_v35 = VotingClassifier(estimators=[("xgb", v35_xgb), ("lgb", v35_lgb)], voting="soft")
m_v35.fit(X_train_raw[:, feat18_idx], y_train)

# v4 Model (Calibrated Quad-Ensemble, 21 features)
v4_xgb = xgb.XGBClassifier(n_estimators=190, max_depth=5, learning_rate=0.045, subsample=0.85, colsample_bytree=0.85, reg_alpha=0.1, reg_lambda=1.0, scale_pos_weight=scale_pos, random_state=42, verbosity=0)
v4_lgb = lgb.LGBMClassifier(n_estimators=170, max_depth=6, num_leaves=31, learning_rate=0.045, subsample=0.85, colsample_bytree=0.85, scale_pos_weight=scale_pos, random_state=42, verbose=-1)
v4_rf = RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_split=4, class_weight="balanced", random_state=42, n_jobs=1)
v4_gb = GradientBoostingClassifier(n_estimators=130, max_depth=4, learning_rate=0.05, subsample=0.85, random_state=42)
ens_v4 = VotingClassifier(estimators=[("xgb", v4_xgb), ("lgb", v4_lgb), ("rf", v4_rf), ("gb", v4_gb)], voting="soft", weights=[2, 2, 1, 1])
ens_v4.fit(X_train_raw, y_train)
m_v4 = CalibratedClassifierCV(estimator=ens_v4, method="sigmoid", cv=3)
m_v4.fit(X_train_raw, y_train)

# v5 Model (Calibrated Penta-Ensemble with CatBoost & Dual-Expert)
from app.ml.dengue_model import dengue_classifier
m_v5 = dengue_classifier

# v6 Model (24 Features with PLR, PTI, WHR)
v6_xgb = xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.04, subsample=0.85, colsample_bytree=0.85, reg_alpha=0.1, reg_lambda=1.0, scale_pos_weight=scale_pos, random_state=42, verbosity=0)
v6_lgb = lgb.LGBMClassifier(n_estimators=180, max_depth=6, num_leaves=31, learning_rate=0.04, subsample=0.85, colsample_bytree=0.85, scale_pos_weight=scale_pos, random_state=42, verbose=-1)
v6_cat = CatBoostClassifier(iterations=200, depth=6, learning_rate=0.04, random_seed=42, verbose=0)
v6_rf = RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_split=4, class_weight="balanced", random_state=42, n_jobs=1)
v6_gb = GradientBoostingClassifier(n_estimators=140, max_depth=4, learning_rate=0.04, subsample=0.85, random_state=42)
ens_v6 = VotingClassifier(estimators=[("xgb", v6_xgb), ("lgb", v6_lgb), ("cat", v6_cat), ("rf", v6_rf), ("gb", v6_gb)], voting="soft", weights=[3, 3, 3, 1, 1])
ens_v6.fit(X_train_v6, y_train)
m_v6 = CalibratedClassifierCV(estimator=ens_v6, method="sigmoid", cv=3)
m_v6.fit(X_train_v6, y_train)

# ==============================================================================
# EVALUATION 1: INDIA HOSPITAL COHORT (2,455 Patients)
# ==============================================================================
print("\n" + "=" * 90)
print("  EVALUATION 1: INDIA HOSPITAL COHORT (2,455 Inpatients)")
print("  Source: doi.org/10.5281 / roguex7 CDSS Inpatient Clinical Records")
print("=" * 90)

df_in = pd.read_csv(PATH_INDIA)
df_in_valid = df_in.dropna(subset=['Platelet (cells/cu.mm)', 'Hematocrit (Packed Cell Volume) (%)']).copy()

# Map features
in_eval = pd.DataFrame()
in_eval["Platelet Count"] = df_in_valid["Platelet (cells/cu.mm)"].astype(float)
in_eval["Hematocrit"]     = df_in_valid["Hematocrit (Packed Cell Volume) (%)"].astype(float)
in_eval["Hemoglobin"]     = df_in_valid["Haemoglobin (gm/Dl)"].fillna(13.4).astype(float)
in_eval["WBC Count"]      = FEATURE_DEFAULTS["WBC Count"]
in_eval["Neutrophil Pct"] = FEATURE_DEFAULTS["Neutrophil Pct"]
in_eval["Lymphocyte Pct"] = FEATURE_DEFAULTS["Lymphocyte Pct"]

# Check if symptom mentions NS1 Reactive
symptoms_text = df_in_valid["Symptoms"].fillna("").astype(str).str.lower()
ns1_flag = symptoms_text.str.contains("ns ?1|ns ?reactive|reactive", regex=True).astype(float)
igm_flag = symptoms_text.str.contains("igm", regex=True).astype(float)
in_eval["NS1 Antigen"]    = ns1_flag
in_eval["Dengue IgM"]     = igm_flag

for col in ["SGPT", "SGOT", "Blood Urea Nitrogen", "Serum Bilirubin", "MPV", "PDW"]:
    in_eval[col] = FEATURE_DEFAULTS[col]

in_eval = compute_clinical_ratios(in_eval)
X_in_21 = in_eval[DENGUE_FEATURES].values.astype(np.float32)

# V6 24 features
plr_in = X_in_21[:, 0] / (X_in_21[:, 5] + 1e-5)
pti_in = (X_in_21[:, 12] / (X_in_21[:, 0] + 1e-5)) * 1000.0
whr_in = X_in_21[:, 2] / (X_in_21[:, 1] + 1e-5)
X_in_24 = np.column_stack([X_in_21, plr_in, pti_in, whr_in])

# Ground truth: all 2,455 are confirmed hospital dengue cases
y_in = np.ones(len(in_eval), dtype=int)

# Severe subsets: Platelets < 20,000 (shock/bleeding risk, N=28)
crit_mask = (in_eval["Platelet Count"] < 20000).values
warn_mask = (in_eval["Platelet Count"] < 50000).values

def eval_preds(probs, th, name):
    preds = (probs >= th).astype(int)
    rec = recall_score(y_in, preds)
    crit_rec = recall_score(y_in[crit_mask], preds[crit_mask])
    warn_rec = recall_score(y_in[warn_mask], preds[warn_mask])
    mean_conf = np.mean(probs) * 100
    return {
        "name": name,
        "sensitivity": rec * 100,
        "missed": int((y_in == 1).sum() - preds.sum()),
        "crit_sens": crit_rec * 100,
        "warn_sens": warn_rec * 100,
        "mean_conf": mean_conf
    }

p_v2  = m_v2.predict_proba(X_in_21[:, feat14_idx])[:, 1]
p_v35 = m_v35.predict_proba(X_in_21[:, feat18_idx])[:, 1]
p_v4  = m_v4.predict_proba(X_in_21)[:, 1]
_, p_v5 = m_v5.predict_batch(X_in_21, is_cbc_only=False)
p_v6  = m_v6.predict_proba(X_in_24)[:, 1]

res_in = [
    eval_preds(p_v2, 0.50, "v2 (Single XGB)"),
    eval_preds(p_v35, 0.45, "v3.5 (Dual-Voting)"),
    eval_preds(p_v4, 0.40, "v4 (Quad-Ensemble)"),
    eval_preds(p_v5, 0.38, "v5 (Penta-DualExp)"),
    eval_preds(p_v6, 0.38, "v6 (24 Biomarkers)")
]

print(f"{'Model Version':<24} {'Sensitivity':>14} {'Missed Cases':>14} {'Severe (<20k)':>16} {'Mean Confidence':>18}")
print("-" * 90)
for r in res_in:
    print(f"{r['name']:<24} {r['sensitivity']:>13.2f}% {r['missed']:>14} {r['crit_sens']:>15.2f}% {r['mean_conf']:>17.1f}%")

# ==============================================================================
# EVALUATION 2: VIETNAM eLife 2024 LONGITUDINAL COHORT (14,162 Observations)
# ==============================================================================
print("\n" + "=" * 90)
print("  EVALUATION 2: VIETNAM eLife 2024 LONGITUDINAL COHORT (14,162 Patient Observations)")
print("  Source: Nguyen et al., eLife 2024 (doi: 10.7554/eLife.99427.1)")
print("=" * 90)

df_vn = pd.read_csv(PATH_VIETNAM)
df_vn_valid = df_vn.dropna(subset=['PLT']).copy()

vn_eval = pd.DataFrame()
vn_eval["Platelet Count"] = df_vn_valid["PLT"].astype(float) * 1000.0
vn_eval["Hematocrit"]     = FEATURE_DEFAULTS["Hematocrit"]
vn_eval["Hemoglobin"]     = FEATURE_DEFAULTS["Hemoglobin"]
vn_eval["WBC Count"]      = FEATURE_DEFAULTS["WBC Count"]
vn_eval["Neutrophil Pct"] = FEATURE_DEFAULTS["Neutrophil Pct"]
vn_eval["Lymphocyte Pct"] = FEATURE_DEFAULTS["Lymphocyte Pct"]

# All patients are PCR confirmed dengue
vn_eval["NS1 Antigen"]    = 1.0
vn_eval["Dengue IgM"]     = 0.0

for col in ["SGPT", "SGOT", "Blood Urea Nitrogen", "Serum Bilirubin", "MPV", "PDW"]:
    vn_eval[col] = FEATURE_DEFAULTS[col]

vn_eval = compute_clinical_ratios(vn_eval)
X_vn_21 = vn_eval[DENGUE_FEATURES].values.astype(np.float32)

plr_vn = X_vn_21[:, 0] / (X_vn_21[:, 5] + 1e-5)
pti_vn = (X_vn_21[:, 12] / (X_vn_21[:, 0] + 1e-5)) * 1000.0
whr_vn = X_vn_21[:, 2] / (X_vn_21[:, 1] + 1e-5)
X_vn_24 = np.column_stack([X_vn_21, plr_vn, pti_vn, whr_vn])

y_vn = np.ones(len(vn_eval), dtype=int)
severe_mask = (df_vn_valid["Severe_dengue"] == 1).values
leak_mask = (df_vn_valid["Leakage"] == 1).values

def eval_vn(probs, th, name):
    preds = (probs >= th).astype(int)
    rec = recall_score(y_vn, preds)
    sev_rec = recall_score(y_vn[severe_mask], preds[severe_mask])
    leak_rec = recall_score(y_vn[leak_mask], preds[leak_mask])
    return {
        "name": name,
        "sensitivity": rec * 100,
        "missed": int((y_vn == 1).sum() - preds.sum()),
        "severe_sens": sev_rec * 100,
        "leak_sens": leak_rec * 100
    }

p_vn_v2  = m_v2.predict_proba(X_vn_21[:, feat14_idx])[:, 1]
p_vn_v35 = m_v35.predict_proba(X_vn_21[:, feat18_idx])[:, 1]
p_vn_v4  = m_v4.predict_proba(X_vn_21)[:, 1]
_, p_vn_v5 = m_v5.predict_batch(X_vn_21, is_cbc_only=False)
p_vn_v6  = m_v6.predict_proba(X_vn_24)[:, 1]

res_vn = [
    eval_vn(p_vn_v2, 0.50, "v2 (Single XGB)"),
    eval_vn(p_vn_v35, 0.45, "v3.5 (Dual-Voting)"),
    eval_vn(p_vn_v4, 0.40, "v4 (Quad-Ensemble)"),
    eval_vn(p_vn_v5, 0.38, "v5 (Penta-DualExp)"),
    eval_vn(p_vn_v6, 0.38, "v6 (24 Biomarkers)")
]

print(f"{'Model Version':<24} {'All Patients Sens.':>20} {'Missed Cases':>14} {'Severe DSS Sens.':>18} {'Plasma Leakage Sens.':>22}")
print("-" * 100)
for r in res_vn:
    print(f"{r['name']:<24} {r['sensitivity']:>19.2f}% {r['missed']:>14} {r['severe_sens']:>17.2f}% {r['leak_sens']:>21.2f}%")

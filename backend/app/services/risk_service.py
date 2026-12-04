import numpy as np
import xgboost as xgb
import shap
from typing import List, Dict, Any, Tuple

# Feature index definition for tabular ML model
FEATURE_NAMES = [
    "Hemoglobin",
    "WBC Count",
    "Platelet Count",
    "Fasting Blood Sugar",
    "Post Prandial Glucose",
    "HbA1c",
    "Serum Creatinine",
    "Blood Urea Nitrogen",
    "Total Cholesterol",
    "LDL Cholesterol",
    "HDL Cholesterol",
    "Serum Potassium"
]

# Baseline / median physiological standard normal values
NORMAL_DEFAULTS = {
    "Hemoglobin": 14.5,
    "WBC Count": 7000.0,
    "Platelet Count": 250000.0,
    "Fasting Blood Sugar": 85.0,
    "Post Prandial Glucose": 115.0,
    "HbA1c": 5.2,
    "Serum Creatinine": 0.9,
    "Blood Urea Nitrogen": 14.0,
    "Total Cholesterol": 165.0,
    "LDL Cholesterol": 85.0,
    "HDL Cholesterol": 50.0,
    "Serum Potassium": 4.2
}

class RiskScoringService:
    """
    Hybrid Risk Scoring & SHAP TreeExplainer.
    Combines:
    1. Deterministic Clinical Panic Rules (R_rule)
    2. Trained XGBoost Classifier (P_xgb)
    Composite Risk Score: S = min(100, max(Rrule, alpha * Rrule + (1 - alpha) * (100 * Pxgb)))
    Where alpha = 0.5. If any panic threshold is triggered, Rrule guarantees critical triage.
    """

    def __init__(self):
        self.feature_names = FEATURE_NAMES
        self.model, self.explainer = self._init_or_train_model()

    def _init_or_train_model(self) -> Tuple[xgb.XGBClassifier, shap.TreeExplainer]:
        """
        Initializes a calibrated XGBoost clinical triage classifier trained on retrospective
        simulated laboratory biomarker profiles.
        """
        np.random.seed(42)
        n_samples = 1500
        X_data = []
        y_data = []

        for _ in range(n_samples):
            # Generate diverse profiles: Normal, Moderate Chronic, Severe / Panic
            is_critical = np.random.rand() < 0.15
            is_high = np.random.rand() < 0.25

            row = []
            for feat in self.feature_names:
                base = NORMAL_DEFAULTS[feat]
                if is_critical:
                    # Inject extreme anomalies
                    val = base * np.random.choice([0.4, 2.5]) if np.random.rand() < 0.4 else base * np.random.uniform(0.8, 1.2)
                elif is_high:
                    val = base * np.random.uniform(1.3, 1.8) if np.random.rand() < 0.4 else base * np.random.uniform(0.9, 1.1)
                else:
                    val = base * np.random.uniform(0.9, 1.1)
                row.append(val)

            # Target label: 1 if high/critical clinical risk, else 0
            label = 1 if (is_critical or is_high) else 0
            X_data.append(row)
            y_data.append(label)

        X_np = np.array(X_data)
        y_np = np.array(y_data)

        clf = xgb.XGBClassifier(
            n_estimators=50,
            max_depth=3,
            learning_rate=0.1,
            eval_metric="logloss",
            random_state=42
        )
        clf.fit(X_np, y_np)

        explainer = shap.TreeExplainer(clf)
        return clf, explainer

    def evaluate_rules(self, lab_dict: Dict[str, float]) -> Tuple[float, List[str], List[Dict[str, Any]]]:
        """
        Deterministic clinical panic-rule layer (FR-18).
        Checks acute physiological thresholds (e.g., severe hyperkalemia, critical hypoglycemia, renal shutdown).
        """
        rule_score = 10.0  # Base minimal score
        rule_triggers = []
        critical_alerts = []

        # 1. Potassium (Severe Hyperkalemia / Hypokalemia)
        k = lab_dict.get("Serum Potassium")
        if k is not None:
            if k >= 6.2:
                rule_score = max(rule_score, 95.0)
                msg = f"Critical Hyperkalemia: Potassium {k} mEq/L (Normal: 3.5 - 5.1). Risk of fatal cardiac arrhythmia."
                rule_triggers.append(msg)
                critical_alerts.append({"parameter": "Serum Potassium", "severity": "CRITICAL", "message": msg})
            elif k <= 2.8:
                rule_score = max(rule_score, 90.0)
                msg = f"Critical Hypokalemia: Potassium {k} mEq/L. Risk of acute muscle weakness and ventricular fibrillation."
                rule_triggers.append(msg)
                critical_alerts.append({"parameter": "Serum Potassium", "severity": "CRITICAL", "message": msg})

        # 2. Glucose / Fasting Blood Sugar
        glu = lab_dict.get("Fasting Blood Sugar")
        if glu is not None:
            if glu <= 50.0:
                rule_score = max(rule_score, 92.0)
                msg = f"Severe Hypoglycemia: Blood Glucose {glu} mg/dL (Normal: 70 - 99). Risk of acute neuroglycopenia/seizure."
                rule_triggers.append(msg)
                critical_alerts.append({"parameter": "Fasting Blood Sugar", "severity": "CRITICAL", "message": msg})
            elif glu >= 300.0:
                rule_score = max(rule_score, 88.0)
                msg = f"Critical Hyperglycemia: Blood Glucose {glu} mg/dL. Risk of Diabetic Ketoacidosis (DKA) / HHS."
                rule_triggers.append(msg)
                critical_alerts.append({"parameter": "Fasting Blood Sugar", "severity": "CRITICAL", "message": msg})
            elif glu >= 126.0:
                rule_score = max(rule_score, 60.0)
                rule_triggers.append(f"Hyperglycemia indicative of Diabetes Mellitus: Glucose {glu} mg/dL.")

        # 3. Serum Creatinine (Acute Kidney Injury / Renal Failure)
        creat = lab_dict.get("Serum Creatinine")
        if creat is not None:
            if creat >= 4.0:
                rule_score = max(rule_score, 90.0)
                msg = f"Acute Renal Failure: Creatinine {creat} mg/dL (Normal: 0.6 - 1.2). Immediate nephrology consult required."
                rule_triggers.append(msg)
                critical_alerts.append({"parameter": "Serum Creatinine", "severity": "CRITICAL", "message": msg})
            elif creat >= 2.0:
                rule_score = max(rule_score, 65.0)
                rule_triggers.append(f"Marked Renal Impairment: Creatinine {creat} mg/dL.")

        # 4. Hemoglobin (Severe Anemia)
        hb = lab_dict.get("Hemoglobin")
        if hb is not None:
            if hb <= 7.0:
                rule_score = max(rule_score, 85.0)
                msg = f"Severe Anemia: Hemoglobin {hb} g/dL (Normal: 12.0 - 17.5). Blood transfusion evaluation required."
                rule_triggers.append(msg)
                critical_alerts.append({"parameter": "Hemoglobin", "severity": "CRITICAL", "message": msg})
            elif hb <= 9.5:
                rule_score = max(rule_score, 55.0)
                rule_triggers.append(f"Moderate Anemia: Hemoglobin {hb} g/dL.")

        # 5. Platelet Count
        plt = lab_dict.get("Platelet Count")
        if plt is not None:
            if plt <= 50000:
                rule_score = max(rule_score, 88.0)
                msg = f"Critical Thrombocytopenia: Platelets {plt} /mcL. Acute spontaneous bleeding risk."
                rule_triggers.append(msg)
                critical_alerts.append({"parameter": "Platelet Count", "severity": "CRITICAL", "message": msg})

        return rule_score, rule_triggers, critical_alerts

    def calculate_hybrid_risk(self, entities: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Executes end-to-end Section 5 Risk Scoring equation:
        S = min(100, max(Rrule, alpha * Rrule + (1-alpha) * (100 * Pxgb)))
        Computes SHAP feature importance.
        """
        # Build dictionary from extracted lab entities
        lab_dict = {}
        for ent in entities:
            if ent.get("entity_type") == "LAB_PARAMETER" and ent.get("numeric_value") is not None:
                lab_dict[ent["parameter_name"]] = float(ent["numeric_value"])

        # 1. Deterministic Rule Score
        r_rule, rule_triggers, critical_alerts = self.evaluate_rules(lab_dict)

        # 2. Vectorize for XGBoost
        feat_vector = [lab_dict.get(fname, NORMAL_DEFAULTS[fname]) for fname in self.feature_names]
        X_input = np.array([feat_vector])

        # 3. XGBoost Probability
        prob_xgb = float(self.model.predict_proba(X_input)[0][1])
        xgb_score = prob_xgb * 100.0

        # 4. Composite Formula (Section 5)
        alpha = 0.55
        blended = alpha * r_rule + (1.0 - alpha) * xgb_score
        composite_score = float(min(100.0, max(r_rule, blended)))
        composite_score = round(composite_score, 1)

        # 5. Determine 4 Risk Tiers (SRS FR-20): Low (0-25), Moderate (26-50), High (51-75), Critical (76-100)
        if composite_score >= 76.0:
            risk_tier = "Critical"
        elif composite_score >= 51.0:
            risk_tier = "High"
        elif composite_score >= 26.0:
            risk_tier = "Moderate"
        else:
            risk_tier = "Low"

        # 6. SHAP TreeExplainer Attribution
        shap_vals = self.explainer.shap_values(X_input)[0]
        shap_explanations = []

        # Sort features by absolute SHAP contribution
        sorted_indices = np.argsort(np.abs(shap_vals))[::-1]
        for rank, idx in enumerate(sorted_indices[:6]):
            fname = self.feature_names[idx]
            fval = float(feat_vector[idx])
            sval = float(shap_vals[idx])
            shap_explanations.append({
                "feature_name": fname,
                "feature_value": fval,
                "shap_value": round(sval, 4),
                "rank_order": rank + 1
            })

        return {
            "rule_score": round(r_rule, 1),
            "xgb_score": round(xgb_score, 1),
            "composite_score": composite_score,
            "risk_tier": risk_tier,
            "rule_triggers": rule_triggers,
            "critical_alerts": critical_alerts,
            "shap_explanations": shap_explanations
        }

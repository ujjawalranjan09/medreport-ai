"""
Dengue Fever ML Classifier — DengueNet v5 (Calibrated Dual-Expert Penta-Ensemble)
================================================================================
State-of-the-Art Dual-Expert Routing Penta-Ensemble with 21 WHO Biomarkers:
  - Expert A (Full Workup): 21 Features (CBC + Serology + Liver Enzymes + Ratios)
  - Expert B (Rapid CBC Triage): 19 Features (Pure Hematology + Ratios without Serology)

Penta-Ensemble Core Classifiers:
  1. XGBoost (Extreme Gradient Boosted Trees)
  2. LightGBM (Histogram-based Gradient Boosting)
  3. CatBoost (Ordered Boosting with Oblivious Decision Trees)
  4. Random Forest (Bagged Ensembles with Balanced Class Weighting)
  5. Gradient Boosting Classifier (Stochastic Residual Shrinkage)
Calibrated via 3-Fold Stratified Sigmoid / Platt Scaling.
"""

import os
import logging
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    VotingClassifier,
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_score
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import shap

logger = logging.getLogger(__name__)

from app.ml.features.clinical_ratios import compute_ratios  # noqa: E402

MODEL_CACHE_PATH = os.path.join(os.path.dirname(__file__), "dengue_model_cache.pkl")
# Bump on any change to the training data or its preprocessing: the cache check compares this
# string, so v5 caches - trained with label-derived synthetic analytes - are rebuilt, not reused.
MODEL_VERSION = "DengueNet v5.1"

# 21 Biomarkers
DENGUE_FEATURES = [
    "Platelet Count",
    "Hematocrit",
    "WBC Count",
    "Hemoglobin",
    "Neutrophil Pct",
    "Lymphocyte Pct",
    "NS1 Antigen",
    "Dengue IgM",
    "SGPT",
    "SGOT",
    "Blood Urea Nitrogen",
    "Serum Bilirubin",
    "MPV",
    "PDW",
    "PLI",
    "NLR",
    "TLP",
    "SII",
    "De_Ritis_Ratio",
    "PCT",
    "LHI",
]

SEROLOGY_FEATURES = ["NS1 Antigen", "Dengue IgM"]
CBC_FEATURES = [f for f in DENGUE_FEATURES if f not in SEROLOGY_FEATURES]
CBC_INDICES = [i for i, f in enumerate(DENGUE_FEATURES) if f not in SEROLOGY_FEATURES]

DENGUE_DEFAULTS = {
    "Platelet Count":       250000.0,
    "Hematocrit":           42.0,
    "WBC Count":            7000.0,
    "Hemoglobin":           14.0,
    "Neutrophil Pct":       55.0,
    "Lymphocyte Pct":       35.0,
    "NS1 Antigen":          0.0,
    "Dengue IgM":           0.0,
    "SGPT":                 30.0,
    "SGOT":                 25.0,
    "Blood Urea Nitrogen":  14.0,
    "Serum Bilirubin":      0.7,
    "MPV":                  10.0,
    "PDW":                  15.0,
    "PLI":                  0.0168,
    "NLR":                  1.5714,
    "TLP":                  1.7500,
    "SII":                  392.857,
    "De_Ritis_Ratio":       0.8333,
    "PCT":                  0.2500,
    "LHI":                  6.0000,
}

DENGUE_SEVERITY_LABELS = {
    0: "No Dengue",
    1: "Dengue Without Warning Signs",
    2: "Dengue With Warning Signs",
    3: "Severe Dengue / DSS",
}

DENGUE_SEVERITY_COLORS = {
    0: "green",
    1: "yellow",
    2: "orange",
    3: "red",
}

DENGUE_PANIC_RULES = [
    {
        "condition": lambda d: d.get("Platelet Count", 999999) < 20000,
        "message": "🚨 CRITICAL: Platelets <20,000/cumm — Severe Dengue / DSS risk. Immediate admission required.",
        "forced_grade": 3,
    },
    {
        "condition": lambda d: d.get("Hematocrit", 0) > 54,
        "message": "🚨 CRITICAL: Hematocrit >54% — Severe plasma leakage / hemoconcentration detected.",
        "forced_grade": 3,
    },
    {
        "condition": lambda d: d.get("SGOT", 0) > 1000,
        "message": "⚠️ SEVERE: SGOT >1000 U/L — Dengue hepatitis / acute liver failure.",
        "forced_grade": 3,
    },
    {
        "condition": lambda d: (d.get("Platelet Count", 999999) < 50000 and d.get("Hematocrit", 0) > 48),
        "message": "⚠️ WARNING: Platelets <50,000 AND Hematocrit >48% — Dengue With Warning Signs confirmed.",
        "forced_grade": 2,
    },
    {
        "condition": lambda d: (d.get("NS1 Antigen", 0) == 1 and d.get("Platelet Count", 999999) < 100000),
        "message": "⚠️ WARNING: NS1 Positive + Platelets <100,000 — Active dengue viraemia with thrombocytopenia.",
        "forced_grade": 2,
    },
]


def _build_penta_ensemble(scale_pos: float) -> VotingClassifier:
    xgb_clf = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        verbosity=0,
        scale_pos_weight=scale_pos,
    )
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=180,
        max_depth=6,
        num_leaves=31,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        verbose=-1,
        scale_pos_weight=scale_pos,
    )
    cat_clf = CatBoostClassifier(
        iterations=200,
        depth=6,
        learning_rate=0.04,
        random_seed=42,
        verbose=0,
    )
    rf_clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        min_samples_split=4,
        random_state=42,
        n_jobs=1,
        class_weight="balanced",
    )
    gb_clf = GradientBoostingClassifier(
        n_estimators=140,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.85,
        random_state=42,
    )
    return VotingClassifier(
        estimators=[
            ("xgb", xgb_clf),
            ("lgb", lgb_clf),
            ("cat", cat_clf),
            ("rf", rf_clf),
            ("gb", gb_clf),
        ],
        voting="soft",
        weights=[3, 3, 3, 1, 1],
    )


def _fold_scores(y_true, proba, threshold: float) -> Dict[str, float]:
    """Discrimination and operating point for one validation fold."""
    from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

    pred = (np.asarray(proba) >= threshold).astype(int)
    out: Dict[str, float] = {}
    if len(np.unique(y_true)) > 1:
        out["auc_roc"] = round(float(roc_auc_score(y_true, proba)), 4)
        out["auc_pr"] = round(float(average_precision_score(y_true, proba)), 4)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    out["sensitivity"] = round(tp / (tp + fn), 4) if (tp + fn) else None
    out["specificity"] = round(tn / (tn + fp), 4) if (tn + fp) else None
    return {k: v for k, v in out.items() if v is not None}


def _calibration_slope(y_true, proba) -> Optional[float]:
    """Slope of the logit calibration line; 1.0 means the probabilities are honest.

    A slope well under 1 says the ensemble is overconfident, which is the number a reader
    needs before trusting a displayed percentage.
    """
    from sklearn.linear_model import LogisticRegression

    p = np.clip(np.asarray(proba, dtype=float), 1e-6, 1 - 1e-6)
    logits = np.log(p / (1 - p)).reshape(-1, 1)
    if len(np.unique(y_true)) < 2:
        return None
    try:
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        lr.fit(logits, np.asarray(y_true))
        return round(float(lr.coef_[0][0]), 3)
    except Exception:
        return None


def _grouped_cv(X, y, groups, threshold: float, n_splits: int = 5) -> Dict[str, Any]:
    """Participant-level CV over the shipped ensemble, reported instead of hard-coded.

    These cohorts repeat patients and the previous split ignored that, so the stored
    AUC was measured on rows the model had already seen in another fold.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    folds = []
    oof = np.full(len(y), np.nan)
    for tr, te in StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42).split(X, y, groups):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        scale_pos = float((y[tr] == 0).sum()) / max(int((y[tr] == 1).sum()), 1)
        model = _build_penta_ensemble(scale_pos)
        model.fit(X[tr], y[tr])
        proba = model.predict_proba(X[te])[:, 1]
        oof[te] = proba
        score = _fold_scores(y[te], proba, threshold)
        score["n_valid"] = int(len(te))
        folds.append(score)

    scored = [f for f in folds if "auc_roc" in f]
    have = lambda key: [f[key] for f in scored if key in f]  # noqa: E731
    covered = ~np.isnan(oof)
    result: Dict[str, Any] = {
        "scheme": "StratifiedGroupKFold on participant key",
        "n_splits": n_splits,
        "n_folds_scored": len(scored),
        "folds": folds,
        "threshold": round(float(threshold), 3),
    }
    for key, name in (("auc_roc", "auc_roc_mean"), ("auc_pr", "auc_pr_mean"),
                      ("sensitivity", "sensitivity_mean"), ("specificity", "specificity_mean")):
        vals = have(key)
        if vals:
            result[name] = round(float(np.mean(vals)), 4)
            result[name.replace("_mean", "_std")] = round(float(np.std(vals)), 4)
    if covered.sum() == len(y) and len(np.unique(y)) > 1:
        result["oof"] = _fold_scores(y, oof, threshold)
        slope = _calibration_slope(y, oof)
        if slope is not None:
            result["calibration_slope"] = slope
    return result


def _leave_cohort_out(X, y, cohorts, threshold: float) -> Dict[str, Any]:
    """Train on three cohorts, score the fourth: what the model does on a new hospital."""
    out: Dict[str, Any] = {}
    for held in sorted(set(cohorts)):
        te = cohorts == held
        tr = ~te
        if te.sum() < 20 or len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        scale_pos = float((y[tr] == 0).sum()) / max(int((y[tr] == 1).sum()), 1)
        model = _build_penta_ensemble(scale_pos)
        model.fit(X[tr], y[tr])
        out[str(held)] = _fold_scores(y[te], model.predict_proba(X[te])[:, 1], threshold)
    return {"scheme": "leave-one-cohort-out", "cohorts": out}


def _runtime_training_allowed() -> bool:
    try:
        from app.core.config import settings
        return bool(getattr(settings, "ML_ALLOW_RUNTIME_TRAINING", False))
    except Exception:
        return False


class DengueClassifier:
    """
    DengueNet v5.1: Calibrated Dual-Expert Penta-Ensemble Classifier

    v5.1 removes the label-derived columns the first cohort used to invent, drops the
    synthetic severe rows from the reported training set, and replaces the constants in
    `model_info` with participant-grouped cross-validation and leave-cohort-out scores.
    """

    def __init__(self, force_retrain: bool = False):
        self.feature_names = DENGUE_FEATURES
        self.cbc_features = CBC_FEATURES
        self.cbc_indices = CBC_INDICES
        self.defaults = DENGUE_DEFAULTS

        self.model_full: Optional[CalibratedClassifierCV] = None
        self.model_cbc: Optional[CalibratedClassifierCV] = None
        self.explainer: Optional[shap.TreeExplainer] = None

        self.threshold_full: float = 0.38
        self.threshold_cbc: float = 0.27
        self.model_info: Dict[str, Any] = {}

        if force_retrain and os.path.exists(MODEL_CACHE_PATH):
            os.remove(MODEL_CACHE_PATH)
        # Training is deferred to first use unless the deployment asks for eager
        # warm-up. Importing this module used to fit the penta-ensemble, which made
        # every API import pay the training cost and every test suite retrain.
        self._ready = False
        try:
            from app.core.config import settings

            eager = settings.ML_EAGER_TRAIN
        except Exception:  # pragma: no cover - config import must never block ML
            eager = False
        if eager:
            self.ensure_ready()

    def ensure_ready(self) -> None:
        if not self._ready:
            self._load_or_train()
            self._ready = True

    def _load_or_train(self):
        if os.path.exists(MODEL_CACHE_PATH):
            try:
                cached = joblib.load(MODEL_CACHE_PATH)
                if cached.get("version") == MODEL_VERSION:
                    self.model_full = cached["model_full"]
                    self.model_cbc = cached["model_cbc"]
                    self.explainer = cached["explainer"]
                    self.model_info = cached.get("model_info", {})
                    self.threshold_full = cached.get("threshold_full", 0.38)
                    self.threshold_cbc = cached.get("threshold_cbc", 0.27)
                    logger.info(f"DengueNet v5: Loaded cached Dual-Expert Penta-Ensemble ({self.model_info.get('n_samples', '?')} samples)")
                    return
                else:
                    logger.info("Outdated model cache detected, retraining DengueNet v5...")
            except Exception as e:
                logger.warning(f"DengueNet cache invalid ({e}), retraining...")

        if not _runtime_training_allowed():
            raise RuntimeError(
                "dengue artifact cache miss and ML_ALLOW_RUNTIME_TRAINING=false; "
                "head disabled (train offline via app/ml/training/)")
        self.train()

    def train(self):
        logger.info("DengueNet v5: Training Calibrated Dual-Expert Penta-Ensemble (XGBoost + LightGBM + CatBoost + RF + GB)...")
        from app.ml.data_loader import load_combined_dataset

        X_full, y, participants, cohorts = load_combined_dataset(return_groups=True)
        X_cbc = X_full[:, self.cbc_indices]

        n_samples = len(X_full)
        n_positive = int((y == 1).sum())
        n_negative = int((y == 0).sum())
        scale_pos = n_negative / max(n_positive, 1)
        cohort_counts = pd.Series(cohorts).value_counts().to_dict()

        # 1. Train Full Workup Expert A
        logger.info("Training Expert A (Full Workup: 21 Biomarkers)...")
        ens_full = _build_penta_ensemble(scale_pos)
        ens_full.fit(X_full, y)
        self.model_full = CalibratedClassifierCV(estimator=ens_full, method="sigmoid", cv=3)
        self.model_full.fit(X_full, y)

        # 2. Train Pure CBC Emergency Triage Expert B
        logger.info("Training Expert B (Pure CBC Triage: 19 Biomarkers)...")
        ens_cbc = _build_penta_ensemble(scale_pos)
        ens_cbc.fit(X_cbc, y)
        self.model_cbc = CalibratedClassifierCV(estimator=ens_cbc, method="sigmoid", cv=3)
        self.model_cbc.fit(X_cbc, y)

        # SHAP Explainer
        try:
            xgb_fitted = ens_full.named_estimators_["xgb"]
            self.explainer = shap.TreeExplainer(xgb_fitted)
        except Exception as e:
            logger.warning(f"DengueNet v5 SHAP init warning: {e}")

        # 3. Measure, do not assert. These replace the constants that used to be written
        # into every cache file, so the numbers a reader sees came from this data.
        logger.info("DengueNet v5: participant-level cross-validation...")
        cv_full = _grouped_cv(X_full, y, participants, self.threshold_full)
        cv_cbc = _grouped_cv(X_cbc, y, participants, self.threshold_cbc)
        logger.info("DengueNet v5: leave-one-cohort-out generalisation...")
        loco = _leave_cohort_out(X_full, y, cohorts, self.threshold_full)

        self.model_info = {
            "version": MODEL_VERSION,
            "model_type": "Dual-Expert Calibrated Penta-Ensemble (XGBoost + LightGBM + CatBoost + RF + GB)",
            "n_features": len(DENGUE_FEATURES),
            "n_features_full": len(DENGUE_FEATURES),
            "n_features_cbc": len(CBC_FEATURES),
            "n_samples": n_samples,
            "n_positive": n_positive,
            "n_negative": n_negative,
            "cv_auc_mean": cv_full.get("auc_roc_mean"),
            "cv_auc_std": cv_full.get("auc_roc_std"),
            "cv_full": cv_full,
            "cv_cbc": cv_cbc,
            "leave_cohort_out": loco,
            "threshold_full": self.threshold_full,
            "threshold_cbc": self.threshold_cbc,
            "data_source": "Multi-Cohort Real Patient Datasets (%s rows, %d cohorts, no synthetic rows)"
                           % (n_samples, len(cohort_counts)),
            "cohorts": cohort_counts,
            "synthetic_rows_in_training": 0,
            "features": DENGUE_FEATURES,
        }

        try:
            joblib.dump(
                {
                    "version": MODEL_VERSION,
                    "model_full": self.model_full,
                    "model_cbc": self.model_cbc,
                    "explainer": self.explainer,
                    "model_info": self.model_info,
                    "threshold_full": self.threshold_full,
                    "threshold_cbc": self.threshold_cbc,
                },
                MODEL_CACHE_PATH,
            )
            logger.info(f"DengueNet v5 cached successfully at {MODEL_CACHE_PATH}")
        except Exception as e:
            logger.warning(f"DengueNet v5 cache save warning: {e}")

    def _enrich_lab_dict(self, lab_dict: Dict[str, float]) -> Dict[str, float]:
        """Adds PLI, NLR, TLP, SII, De_Ritis, PCT, LHI from the shared ratio layer.

        A ratio already present in the input is kept, so a caller that measured it
        is never overwritten by the derived value.
        """
        d = dict(lab_dict)
        for key, value in compute_ratios(d, defaults=self.defaults).items():
            d.setdefault(key, value)
        return d

    def _check_panic_rules(self, lab_dict: Dict[str, float]) -> Tuple[Optional[int], List[str]]:
        messages = []
        forced_grade = None
        for rule in DENGUE_PANIC_RULES:
            try:
                if rule["condition"](lab_dict):
                    messages.append(rule["message"])
                    grade = rule.get("forced_grade", 2)
                    if forced_grade is None or grade > forced_grade:
                        forced_grade = grade
            except Exception:
                pass
        return forced_grade, messages

    def _grade_from_biomarkers(self, lab_dict: Dict[str, float]) -> int:
        plt = lab_dict.get("Platelet Count", 150000)
        hct = lab_dict.get("Hematocrit", 42)
        sgot = lab_dict.get("SGOT", 25)

        if plt < 20000 or hct > 54 or sgot > 500:
            return 3
        if plt < 50000 or hct > 48:
            return 2
        return 1

    def predict(self, lab_dict: Dict[str, float], explain: bool = True) -> Dict[str, Any]:
        self.ensure_ready()
        enriched = self._enrich_lab_dict(lab_dict)

        # Check if Serology is actively tested
        has_serology = ("NS1 Antigen" in lab_dict or "Dengue IgM" in lab_dict)

        if has_serology:
            feat_vector = [enriched.get(f, self.defaults[f]) for f in self.feature_names]
            X_input = np.array([feat_vector], dtype=np.float32)
            active_model = self.model_full
            threshold = self.threshold_full
            active_expert = "Expert A (Full-Panel Workup)"
        else:
            feat_vector = [enriched.get(f, self.defaults[f]) for f in self.cbc_features]
            X_input = np.array([feat_vector], dtype=np.float32)
            active_model = self.model_cbc
            threshold = self.threshold_cbc
            active_expert = "Expert B (Rapid CBC Triage)"

        forced_grade, panic_messages = self._check_panic_rules(lab_dict)

        try:
            proba_raw = active_model.predict_proba(X_input)[0]
        except Exception as e:
            logger.error(f"DengueNet predict error: {e}")
            proba_raw = np.array([1.0, 0.0])

        prob_pos = float(proba_raw[1]) if len(proba_raw) > 1 else 0.0
        ml_positive = 1 if prob_pos >= threshold else 0
        ml_confidence = float(np.max(proba_raw))

        if ml_positive == 0 and forced_grade is None:
            predicted_grade = 0
            confidence = ml_confidence
        else:
            predicted_grade = forced_grade if forced_grade is not None else self._grade_from_biomarkers(lab_dict)
            confidence = ml_confidence if forced_grade is None else 1.0

        shap_explanations = []
        if explain and self.explainer is not None and has_serology:
            try:
                shap_vals = self.explainer.shap_values(X_input)
                sv = shap_vals[0] if shap_vals.ndim > 1 else shap_vals
                if isinstance(sv, list):
                    sv = sv[1][0]
                elif sv.ndim == 2:
                    sv = sv[0]

                sorted_shap = sorted(enumerate(sv), key=lambda x: abs(x[1]), reverse=True)
                shap_explanations = [
                    {
                        "feature": self.feature_names[idx],
                        "value": round(feat_vector[idx], 4),
                        "shap_value": round(float(sv_val), 4),
                        "direction": "increases_risk" if sv_val > 0 else "decreases_risk",
                    }
                    for idx, sv_val in sorted_shap[:6]
                ]
            except Exception as e:
                logger.warning(f"DengueNet SHAP error: {e}")

        # The detector is binary. P(dengue) is the calibrated output; the WHO 1/2/3 split comes
        # from the measured panel, so the positive mass is placed on the stage the panel would be
        # read at rather than divided by an invented factor. Below the decision threshold the mass
        # is still positive probability - a negative call is a cut, not an observed absence.
        prob_neg = float(proba_raw[0]) if len(proba_raw) > 1 else 1.0
        positive_grade = forced_grade if forced_grade is not None else self._grade_from_biomarkers(lab_dict)
        class_probs = {DENGUE_SEVERITY_LABELS[g]: 0.0 for g in range(4)}
        class_probs[DENGUE_SEVERITY_LABELS[0]] = round(prob_neg * 100, 1)
        class_probs[DENGUE_SEVERITY_LABELS[min(int(positive_grade), 3)]] = round(
            100.0 - class_probs[DENGUE_SEVERITY_LABELS[0]], 1)
        class_probabilities_note = (
            "Two-part output: the positive/negative split is the calibrated model probability; "
            "the WHO sub-grade is assigned from the measured panel (platelet count, haematocrit, "
            "AST), so sub-grade probabilities are not learned quantities."
        )

        clinical_ratios = {
            "PLI": round(float(enriched.get("PLI", 0.0)), 3),
            "NLR": round(float(enriched.get("NLR", 0.0)), 3),
            "TLP": round(float(enriched.get("TLP", 0.0)), 4),
            "SII": round(float(enriched.get("SII", 0.0)), 2),
            "De_Ritis_Ratio": round(float(enriched.get("De_Ritis_Ratio", 0.0)), 3),
            "PCT": round(float(enriched.get("PCT", 0.0)), 4),
            "LHI": round(float(enriched.get("LHI", 0.0)), 3),
        }

        extracted_biomarkers = {
            k: round(float(enriched[k]), 2)
            for k in self.feature_names
            if k in lab_dict
        }

        return {
            "disease": "Dengue Fever",
            "predicted_grade": predicted_grade,
            "severity_label": DENGUE_SEVERITY_LABELS[predicted_grade],
            "severity_color": DENGUE_SEVERITY_COLORS[predicted_grade],
            "confidence": round(confidence * 100, 1),
            "class_probabilities": class_probs,
            "class_probabilities_note": class_probabilities_note,
            "shap_explanations": shap_explanations,
            "is_positive": predicted_grade > 0,
            "needs_urgent_care": predicted_grade >= 2,
            "panic_alerts": panic_messages,
            "active_expert": active_expert,
            "clinical_ratios": clinical_ratios,
            "extracted_biomarkers": extracted_biomarkers,
            "model_info": self.model_info,
        }

    @property
    def model(self):
        return self.model_full

    def predict_batch(
        self,
        X: np.ndarray,
        threshold: Optional[float] = None,
        is_cbc_only: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if is_cbc_only:
            th = threshold if threshold is not None else self.threshold_cbc
            # If input has 21 columns, slice to 19 CBC columns
            if X.shape[1] == len(self.feature_names):
                X_mat = X[:, self.cbc_indices]
            else:
                X_mat = X
            proba = self.model_cbc.predict_proba(X_mat)
        else:
            th = threshold if threshold is not None else self.threshold_full
            proba = self.model_full.predict_proba(X)

        prob_pos = proba[:, 1]
        pred_labels = (prob_pos >= th).astype(int)
        return pred_labels, prob_pos

    def get_model_info(self) -> Dict[str, Any]:
        self.ensure_ready()
        return self.model_info


dengue_classifier = DengueClassifier()

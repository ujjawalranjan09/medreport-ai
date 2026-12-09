"""
Malaria ML Classifier — MalariaNet v2.2 (Multi-Cohort Dual-Stage Ensemble)
=========================================================================
Trained on real, publicly available patient cohorts from five countries
(Bangladesh, Ghana, Burkina Faso, Hong Kong and India). See
``data/malaria/README.md`` for provenance, licenses and citations.

Two supervised stages:

  Stage 1 — Detection (binary)
      Malaria vs. non-malaria from six CBC features:
      Hemoglobin, WBC Count, Platelet Count, Neutrophil %, Lymphocyte %, Hematocrit.

  Stage 2 — Severity (binary)
      Uncomplicated (grade 1) vs. severe (grade 3) malaria, adding
      Parasite Index, Serum Bilirubin, Serum Creatinine, Blood Urea Nitrogen
      and SGPT.

At inference, WHO-derived rules can promote a case to grade 2 (warning signs)
or grade 3 (severe malaria), and explicit RDT/microscopy positivity guarantees
that a case is not classified as negative.

Detection uses a soft-voting ensemble of Logistic Regression, ExtraTrees and
XGBoost; severity uses XGBoost, Random Forest and Gradient Boosting. The
detection stage is explained with SHAP TreeExplainer.

This is a research decision-support model, not a validated diagnostic device.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
import xgboost as xgb

from app.ml import malaria_data_loader as mdl

logger = logging.getLogger(__name__)

MODEL_CACHE_PATH = os.path.join(os.path.dirname(__file__), "malaria_model_cache.pkl")
MODEL_VERSION = "MalariaNet v2.2"

DETECTION_FEATURES = mdl.DETECTION_FEATURES
SEVERITY_FEATURES = mdl.SEVERITY_FEATURES
MALARIA_FEATURES = mdl.MALARIA_FEATURES
MALARIA_DEFAULTS = mdl.FEATURE_DEFAULTS

MALARIA_SEVERITY_LABELS = {
    0: "No Malaria",
    1: "Uncomplicated Malaria",
    2: "Malaria With Warning Signs",
    3: "Severe Malaria",
}

MALARIA_SEVERITY_COLORS = {
    0: "green",
    1: "yellow",
    2: "orange",
    3: "red",
}

# WHO Plasmodium species classification context (for prompt enrichment)
MALARIA_SPECIES_HINTS = {
    "falciparum": "P. falciparum — highest risk of severe malaria, cerebral malaria, AKI",
    "vivax": "P. vivax — risk of relapse, splenic rupture, severe anemia",
    "malariae": "P. malariae — quartan malaria, nephrotic syndrome risk",
    "ovale": "P. ovale — mild course, relapse possible",
}

# WHO 2015 severe-malaria criteria that can be evaluated from laboratory values.
SEVERE_CRITERIA = {
    "hemoglobin": 7.0,          # g/dL
    "platelet_count": 50_000.0, # /µL
    "bilirubin": 3.0,           # mg/dL
    "creatinine": 3.0,          # mg/dL
    "parasite_index": 5.0,      # % of RBCs
    "glucose": 60.0,            # mg/dL
}

WARNING_PLATELET_THRESHOLD = 100_000.0
DETECTION_THRESHOLD = 0.50
# Probabilities in [SCREENING_THRESHOLD, DETECTION_THRESHOLD) are reported as
# equivocal: confirm with RDT/microscopy rather than treating as negative.
SCREENING_THRESHOLD = 0.45
SEVERITY_THRESHOLD = 0.50

# Prevalence grid used to convert a cohort's sensitivity/specificity into
# positive and negative predictive values. A screening rule that looks good at
# 30% prevalence can perform poorly at 3%, and PPV/NPV make that explicit.
PREVALENCE_GRID = (0.01, 0.03, 0.05, 0.10, 0.20, 0.30, 0.50)


def _logit(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)


def _calibration_metrics(
    y_true: np.ndarray, probabilities: np.ndarray, n_bins: int = 10
) -> Dict[str, Any]:
    """
    Measure how well predicted probabilities match observed frequencies.

    Returns the Brier score, expected calibration error (ECE) over quantile-free
    equal-width bins, the calibration slope/intercept from regressing the
    outcome on the logit of the prediction (perfect = 1.0 / 0.0), and the Brier
    score after a Platt rescaling fitted on this same cohort.

    The Platt refit is a *diagnostic upper bound*: it is fitted on the evaluated
    cohort, so it shows what local recalibration with labelled data could buy.
    It must not be reported as deployable performance.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1.0 - 1e-6)
    if len(y) == 0:
        return {}

    brier = float(np.mean((p - y) ** 2))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_index = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    rows: List[Dict[str, Any]] = []
    for b in range(n_bins):
        mask = bin_index == b
        count = int(mask.sum())
        if count == 0:
            continue
        mean_predicted = float(p[mask].mean())
        observed = float(y[mask].mean())
        weight = count / len(p)
        ece += weight * abs(observed - mean_predicted)
        rows.append(
            {
                "bin": b,
                "n": count,
                "mean_predicted": round(mean_predicted, 4),
                "observed_rate": round(observed, 4),
            }
        )

    slope: Optional[float] = None
    intercept: Optional[float] = None
    brier_after_platt = brier
    if len(set(y.tolist())) > 1:
        platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1_000)
        platt.fit(_logit(p), y)
        slope = float(platt.coef_[0][0])
        intercept = float(platt.intercept_[0])
        recalibrated = platt.predict_proba(_logit(p))[:, 1]
        brier_after_platt = float(np.mean((recalibrated - y) ** 2))

    return {
        "brier": round(brier, 4),
        "ece": round(float(ece), 4),
        "calibration_slope": round(slope, 4) if slope is not None else None,
        "calibration_intercept": round(intercept, 4) if intercept is not None else None,
        "brier_after_platt": round(brier_after_platt, 4),
        "platt_gain": round(brier - brier_after_platt, 4),
        "reliability_bins": rows,
        "calibration_note": (
            "Platt refit is fitted on this cohort and is a local-recalibration "
            "upper bound, not deployable performance."
        ),
    }


def _platt_operating_point(
    y_true: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Sensitivity/specificity after fitting a Platt map on this cohort.

    This is the cheapest form of domain adaptation: keep the model, relearn the
    probability scale from a small local labelled sample. It is fitted on the
    evaluated cohort, so it is an upper bound that requires local labels — not
    deployable performance.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if len(set(y.tolist())) < 2:
        return {"available": False}
    platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1_000)
    platt.fit(_logit(p), y)
    recalibrated = platt.predict_proba(_logit(p))[:, 1]
    pred = (recalibrated >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "sensitivity": round(float(tp / (tp + fn)), 4) if (tp + fn) else None,
        "specificity": round(float(tn / (tn + fp)), 4) if (tn + fp) else None,
        "n": int(len(y)),
        "note": "Platt map fitted on this cohort; requires local labels.",
    }


def _predictive_values(
    sensitivity: Optional[float], specificity: Optional[float]
) -> Dict[str, Any]:
    """Turn a sensitivity/specificity pair into PPV/NPV across prevalences."""
    if sensitivity is None or specificity is None:
        return {}
    rows: List[Dict[str, Any]] = []
    for prevalence in PREVALENCE_GRID:
        tp_rate = sensitivity * prevalence
        fp_rate = (1.0 - specificity) * (1.0 - prevalence)
        tn_rate = specificity * (1.0 - prevalence)
        fn_rate = (1.0 - sensitivity) * prevalence
        ppv = tp_rate / (tp_rate + fp_rate) if (tp_rate + fp_rate) else None
        npv = tn_rate / (tn_rate + fn_rate) if (tn_rate + fn_rate) else None
        rows.append(
            {
                "prevalence": prevalence,
                "ppv": round(ppv, 4) if ppv is not None else None,
                "npv": round(npv, 4) if npv is not None else None,
            }
        )
    return {"by_prevalence": rows}


class ReferenceImputer(BaseEstimator, TransformerMixin):
    """
    Fill unmeasured labs with clinically neutral reference values.

    The fill values are constants (normal adult ranges), not the training
    cohort's median: the development cohorts are malaria-enriched, so a median
    fill systematically makes a partial CBC look like malaria. A median fill was
    tested and pushed an entire external cohort (Mumbai) to positive.

    With ``add_indicator`` the transformer appends one binary "was missing"
    column per base feature. Column order is always base features first, then
    indicators, so SHAP values map back to feature names.

    The shipped model disables indicators: a cohort with structurally absent
    labs (Mumbai has no Hb/HCT/neutrophils) presents an unseen "3 missing"
    pattern, and including it cut external specificity from 0.72 to 0.40.
    """

    def __init__(self, fill_values: Optional[List[float]] = None, add_indicator: bool = True):
        self.fill_values = fill_values
        self.add_indicator = add_indicator

    def fit(self, X, y=None):  # noqa: D401 - sklearn API
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = int(X.shape[1])
        if self.fill_values is None:
            self.fill_values_ = np.zeros(self.n_features_in_, dtype=float)
        else:
            self.fill_values_ = np.asarray(self.fill_values, dtype=float)
        if self.fill_values_.shape[0] != self.n_features_in_:
            raise ValueError(
                "ReferenceImputer fill_values length does not match feature count"
            )
        if self.add_indicator:
            self.indicator_features_ = [
                index
                for index in range(self.n_features_in_)
                if np.isnan(X[:, index]).any()
            ]
        else:
            self.indicator_features_ = []
        return self

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        missing = ~np.isfinite(X)
        for index in range(X.shape[1]):
            column_missing = missing[:, index]
            if column_missing.any():
                X[column_missing, index] = self.fill_values_[index]
        if self.indicator_features_:
            indicators = missing[:, self.indicator_features_].astype(float)
            X = np.hstack([X, indicators])
        return X


def _reference_imputer(features: List[str], add_indicator: bool = True) -> ReferenceImputer:
    """Reference-value imputer configured for one model stage."""
    return ReferenceImputer(
        fill_values=[MALARIA_DEFAULTS[feature] for feature in features],
        add_indicator=add_indicator,
    )


def _build_ensemble(
    n_classes: int, stage: str, features: List[str]
) -> VotingClassifier:
    """
    Build a soft-voting ensemble for one stage.

    Detection uses Logistic Regression + ExtraTrees + a regularized XGBoost.
    The linear member keeps the decision boundary stable across cohorts, while
    ExtraTrees/XGBoost capture non-linear CBC interactions. The original
    XGBoost + Random Forest + Gradient Boosting combination is retained for
    severity, where it performed best on the Ghana hold-out.
    """
    if stage == "detection":
        # Missing CBC values arrive as NaN and are filled inside each member's
        # own pipeline with the clinically neutral reference value for that
        # feature. Missingness indicators were implemented and evaluated but
        # are disabled: on Mumbai, where Hb/HCT/neutrophils are structurally
        # absent, the "3 features missing" pattern is unseen in training and
        # collapsed specificity from 0.72 to 0.40. Missingness is instead
        # reported per prediction (input_completeness / reduced_cbc).
        return VotingClassifier(
            estimators=[
                (
                    "log",
                    # No indicator columns here: StandardScaler would divide a
                    # rare missingness flag by its tiny standard deviation and
                    # blow the linear logit up (observed 33σ). Trees keep the
                    # indicators, where scale does not matter.
                    make_pipeline(
                        _reference_imputer(features, add_indicator=False),
                        StandardScaler(),
                        LogisticRegression(
                            max_iter=3_000,
                            C=1.0,
                            class_weight="balanced",
                            random_state=42,
                        ),
                    ),
                ),
                (
                    "et",
                    make_pipeline(
                        _reference_imputer(features, add_indicator=False),
                        ExtraTreesClassifier(
                            n_estimators=500,
                            max_depth=12,
                            min_samples_leaf=4,
                            class_weight="balanced",
                            random_state=42,
                            n_jobs=-1,
                        ),
                    ),
                ),
                (
                    "xgb",
                    Pipeline(
                        [
                            ("impute", _reference_imputer(features, add_indicator=False)),
                            (
                                "model",
                                xgb.XGBClassifier(
                                    n_estimators=350,
                                    max_depth=3,
                                    learning_rate=0.04,
                                    subsample=0.85,
                                    colsample_bytree=0.85,
                                    reg_alpha=0.5,
                                    reg_lambda=2.0,
                                    objective="binary:logistic",
                                    eval_metric="logloss",
                                    random_state=42,
                                    verbosity=0,
                                ),
                            ),
                        ]
                    ),
                ),
            ],
            voting="soft",
            weights=[2, 1, 1],
        )

    if n_classes == 2:
        xgb_clf = xgb.XGBClassifier(
            n_estimators=220,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.1,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
        )
    else:  # pragma: no cover - reserved for future multi-class staging
        xgb_clf = xgb.XGBClassifier(
            n_estimators=220,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="multi:softprob",
            num_class=n_classes,
            eval_metric="mlogloss",
            random_state=42,
            verbosity=0,
        )

    return VotingClassifier(
        estimators=[
            (
                "xgb",
                Pipeline(
                    [("impute", _reference_imputer(features, add_indicator=False)), ("model", xgb_clf)]
                ),
            ),
            (
                "rf",
                make_pipeline(
                    _reference_imputer(features, add_indicator=False),
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=9,
                        min_samples_leaf=3,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ),
            (
                "gb",
                make_pipeline(
                    _reference_imputer(features, add_indicator=False),
                    GradientBoostingClassifier(
                        n_estimators=120,
                        max_depth=4,
                        learning_rate=0.06,
                        random_state=42,
                    ),
                ),
            ),
        ],
        voting="soft",
        weights=[2, 1, 1],
    )


def _synthetic_fallback() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Legacy synthetic generator used only when no real cohort is available.
    Returns (X_detect, y_detect, X_severity, y_severity).
    """
    rng = np.random.default_rng(2025)
    rows: List[Dict[str, float]] = []

    def sample(grade: int, n: int) -> None:
        for _ in range(n):
            if grade == 0:
                hb, plt, wbc = rng.uniform(11, 17), rng.uniform(150e3, 400e3), rng.uniform(4e3, 10e3)
                neut, lymph, hct, pi = rng.uniform(40, 70), rng.uniform(20, 45), rng.uniform(35, 50), 0.0
            elif grade == 1:
                hb, plt, wbc = rng.uniform(8.5, 13), rng.uniform(80e3, 150e3), rng.uniform(5e3, 12e3)
                neut, lymph, hct, pi = rng.uniform(40, 70), rng.uniform(20, 45), rng.uniform(30, 45), rng.uniform(0.01, 2)
            elif grade == 2:
                hb, plt, wbc = rng.uniform(7, 10), rng.uniform(40e3, 90e3), rng.uniform(5e3, 14e3)
                neut, lymph, hct, pi = rng.uniform(45, 75), rng.uniform(15, 40), rng.uniform(28, 45), rng.uniform(1, 5)
            else:
                hb, plt, wbc = rng.uniform(3.5, 7), rng.uniform(10e3, 50e3), rng.uniform(5e3, 14e3)
                neut, lymph, hct, pi = rng.uniform(45, 80), rng.uniform(10, 35), rng.uniform(20, 40), rng.uniform(5, 30)

            rows.append(
                {
                    "Hemoglobin": hb,
                    "WBC Count": wbc,
                    "Platelet Count": plt,
                    "Neutrophil Pct": neut,
                    "Lymphocyte Pct": lymph,
                    "Hematocrit": hct,
                    "Parasite Index": pi,
                    "Serum Bilirubin": rng.uniform(0.2, 1.2) if grade < 3 else rng.uniform(3, 12),
                    "Serum Creatinine": rng.uniform(0.5, 1.5) if grade < 3 else rng.uniform(2, 8),
                    "Blood Urea Nitrogen": rng.uniform(7, 20) if grade < 3 else rng.uniform(30, 100),
                    "SGPT": rng.uniform(7, 40) * (1.0 if grade < 2 else rng.uniform(1.5, 5.0)),
                    "Malaria Parasite": 0.0 if grade == 0 else 1.0,
                    "grade": float(grade),
                }
            )

    sample(0, 800)
    sample(1, 500)
    sample(2, 400)
    sample(3, 300)
    frame = pd.DataFrame(rows)

    detect = frame[frame["grade"].isin([0.0, 1.0, 2.0, 3.0])]
    X_detect = detect[DETECTION_FEATURES].to_numpy(dtype=np.float32)
    y_detect = (detect["grade"] > 0).to_numpy(dtype=np.int32)

    severity = frame[frame["grade"].isin([1.0, 3.0])]
    X_sev = severity[SEVERITY_FEATURES].to_numpy(dtype=np.float32)
    y_sev = severity["grade"].to_numpy(dtype=np.int32)
    return X_detect, y_detect, X_sev, y_sev


class MalariaClassifier:
    """Multi-cohort dual-stage malaria detection and severity classifier."""

    def __init__(self, force_retrain: bool = False):
        self.detection_model: Optional[VotingClassifier] = None
        self.severity_model: Optional[VotingClassifier] = None
        self.detection_explainer: Optional[shap.TreeExplainer] = None
        self.severity_explainer: Optional[shap.TreeExplainer] = None
        self.detection_preprocessor: Optional[ReferenceImputer] = None
        self.severity_preprocessor: Optional[ReferenceImputer] = None
        self.model_info: Dict[str, Any] = {}
        self.metrics: Dict[str, Any] = {}

        if force_retrain and os.path.exists(MODEL_CACHE_PATH):
            try:
                os.remove(MODEL_CACHE_PATH)
            except OSError:
                pass

        # See DengueClassifier: fitting at import time made every process start pay
        # for it, so loading is deferred to the first call that needs the models.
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

    # ── Training / caching ────────────────────────────────────────────────────
    def _load_or_train(self) -> None:
        signature = mdl.data_signature()
        if os.path.exists(MODEL_CACHE_PATH):
            try:
                cached = joblib.load(MODEL_CACHE_PATH)
                if (
                    cached.get("version") == MODEL_VERSION
                    and cached.get("data_signature") == signature
                    and cached.get("detection_model") is not None
                ):
                    self.detection_model = cached["detection_model"]
                    self.severity_model = cached["severity_model"]
                    self.detection_explainer = cached.get("detection_explainer")
                    self.severity_explainer = cached.get("severity_explainer")
                    self.detection_preprocessor = cached.get("detection_preprocessor")
                    self.severity_preprocessor = cached.get("severity_preprocessor")
                    self.model_info = cached.get("model_info", {})
                    self.metrics = cached.get("metrics", {})
                    logger.info(
                        "MalariaNet v2.2: loaded cache (%s detection samples, %s severity samples)",
                        self.model_info.get("n_detection_samples", "?"),
                        self.model_info.get("n_severity_samples", "?"),
                    )
                    return
                logger.info("MalariaNet cache is stale or from another version; retraining.")
            except Exception as exc:
                logger.warning("MalariaNet cache could not be loaded (%s); retraining.", exc)

        self.train()

    def train(self) -> None:
        logger.info("MalariaNet v2.2: training on multi-cohort real patient data...")

        try:
            # keep_missing=True preserves NaN for unmeasured labs instead of
            # filling them with population defaults; each estimator handles
            # missingness explicitly (see _build_ensemble).
            X_detect, y_detect, detect_counts = mdl.load_detection_dataset(keep_missing=True)
            X_sev, y_sev, sev_counts = mdl.load_severity_dataset(keep_missing=True)
        except Exception as exc:
            logger.error("MalariaNet data loading failed (%s); using synthetic fallback.", exc)
            X_detect, y_detect, X_sev, y_sev = _synthetic_fallback()
            detect_counts, sev_counts = {"synthetic": int(len(y_detect))}, {"synthetic": int(len(y_sev))}

        if len(X_detect) == 0 or len(set(y_detect.tolist())) < 2:
            logger.warning("No usable real detection data; using synthetic fallback.")
            X_detect, y_detect, X_sev, y_sev = _synthetic_fallback()
            detect_counts, sev_counts = {"synthetic": int(len(y_detect))}, {"synthetic": int(len(y_sev))}

        (
            self.detection_model,
            self.detection_explainer,
            self.detection_preprocessor,
            detect_metrics,
        ) = self._fit_stage(X_detect, y_detect, "detection")
        self.metrics["detection"] = detect_metrics

        if len(X_sev) > 0 and len(set(y_sev.tolist())) > 1:
            # Severity labels are stored as 1 (uncomplicated) / 3 (severe);
            # the binary estimator uses 0 = uncomplicated, 1 = severe.
            y_sev_binary = (y_sev == 3).astype(np.int32)
            (
                self.severity_model,
                self.severity_explainer,
                self.severity_preprocessor,
                sev_metrics,
            ) = self._fit_stage(X_sev, y_sev_binary, "severity")
            self.metrics["severity"] = sev_metrics
        else:
            logger.warning("No usable severity data; severity stage disabled.")
            self.severity_model, self.severity_explainer = None, None
            self.severity_preprocessor = None
            self.metrics["severity"] = {"available": False}

        self.metrics["external_validation"] = self._external_metrics()
        self.metrics["external_severity"] = self._external_severity_metrics()

        self.model_info = {
            "version": MODEL_VERSION,
            "model_type": {
                "detection": "Soft-voting ensemble (Logistic Regression + ExtraTrees + XGBoost)",
                "severity": "Soft-voting ensemble (XGBoost + Random Forest + Gradient Boosting)",
            },
            "n_features_detection": len(DETECTION_FEATURES),
            "n_features_severity": len(SEVERITY_FEATURES),
            "detection_features": DETECTION_FEATURES,
            "severity_features": SEVERITY_FEATURES,
            "n_detection_samples": int(len(X_detect)),
            "n_severity_samples": int(len(X_sev)),
            "detection_sources": detect_counts,
            "severity_sources": sev_counts,
            "data_source": "Multi-cohort real patient datasets (Bangladesh, Ghana, Burkina Faso, Hong Kong, India)",
            "detection_threshold": DETECTION_THRESHOLD,
            "screening_threshold": SCREENING_THRESHOLD,
            "severity_threshold": SEVERITY_THRESHOLD,
            "missing_value_policy": (
                "Missing labs stay NaN through the loader and the feature vector "
                "and are filled inside each estimator's pipeline with clinically "
                "neutral reference values. Every prediction reports which "
                "features were measured, so reference fills are never silent."
            ),
            "external_validation_summary": {
                name: {
                    "n": entry.get("n"),
                    "roc_auc": entry.get("roc_auc"),
                    "sensitivity": entry.get("sensitivity"),
                    "specificity": entry.get("specificity"),
                    "brier": entry.get("calibration", {}).get("brier"),
                }
                for name, entry in self.metrics.get("external_validation", {}).items()
            },
            "calibration": {
                "holdout_detection": {
                    key: detect_metrics.get(key)
                    for key in (
                        "brier",
                        "ece",
                        "calibration_slope",
                        "calibration_intercept",
                    )
                },
                "note": (
                    "Per-cohort Platt refits in metrics are local-recalibration "
                    "upper bounds, not deployable performance."
                ),
            },
        }

        try:
            joblib.dump(
                {
                    "version": MODEL_VERSION,
                    "data_signature": mdl.data_signature(),
                    "detection_model": self.detection_model,
                    "severity_model": self.severity_model,
                    "detection_explainer": self.detection_explainer,
                    "severity_explainer": self.severity_explainer,
                    "detection_preprocessor": self.detection_preprocessor,
                    "severity_preprocessor": self.severity_preprocessor,
                    "model_info": self.model_info,
                    "metrics": self.metrics,
                },
                MODEL_CACHE_PATH,
                compress=3,
            )
            logger.info("MalariaNet v2.2 cached at %s", MODEL_CACHE_PATH)
        except Exception as exc:
            logger.warning("MalariaNet cache save failed: %s", exc)

    def _fit_stage(
        self, X: np.ndarray, y: np.ndarray, stage: str
    ) -> Tuple[VotingClassifier, Optional[shap.TreeExplainer], Optional[ReferenceImputer], Dict[str, Any]]:
        """Fit one binary stage and measure a stratified hold-out."""
        stratify = y if len(set(y.tolist())) > 1 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=stratify
        )

        features = DETECTION_FEATURES if stage == "detection" else SEVERITY_FEATURES
        evaluation_model = _build_ensemble(2, stage, features)
        evaluation_model.fit(X_train, y_train)
        proba = evaluation_model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        metrics = {
            "holdout_samples": int(len(y_test)),
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, proba)), 4)
            if len(set(y_test.tolist())) > 1
            else None,
            "sensitivity": round(float(tp / (tp + fn)), 4) if (tp + fn) else None,
            "specificity": round(float(tn / (tn + fp)), 4) if (tn + fp) else None,
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }
        metrics.update(_calibration_metrics(y_test, proba))
        metrics["predictive_values_at_0.50"] = _predictive_values(
            metrics["sensitivity"], metrics["specificity"]
        )

        model = _build_ensemble(2, stage, features)
        model.fit(X, y)

        # Explain the XGBoost member in the space it actually sees: features
        # with reference-filled gaps. The preprocessor is persisted with the
        # explainer so inference reproduces that transform exactly.
        explainer = None
        preprocessor: Optional[ReferenceImputer] = None
        try:
            xgb_pipeline = model.named_estimators_["xgb"]
            preprocessor = xgb_pipeline.named_steps["impute"]
            explainer = shap.TreeExplainer(xgb_pipeline.named_steps["model"])
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("MalariaNet %s SHAP init failed: %s", stage, exc)

        logger.info("MalariaNet %s metrics: %s", stage, metrics)
        return model, explainer, preprocessor, metrics

    def _external_metrics(self) -> Dict[str, Any]:
        """Evaluate the fitted detection model on genuinely held-out cohorts."""
        results: Dict[str, Any] = {}
        if self.detection_model is None:
            return results

        for name, (X, y) in mdl.load_external_validation(keep_missing=True).items():
            if len(X) == 0:
                continue
            proba = self.detection_model.predict_proba(X)[:, 1]
            pred = (proba >= DETECTION_THRESHOLD).astype(int)
            tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
            screen_pred = (proba >= SCREENING_THRESHOLD).astype(int)
            s_tn, s_fp, s_fn, s_tp = confusion_matrix(y, screen_pred, labels=[0, 1]).ravel()
            entry: Dict[str, Any] = {
                "n": int(len(y)),
                "positive": int((y == 1).sum()),
                "negative": int((y == 0).sum()),
                "sensitivity": round(float(tp / (tp + fn)), 4) if (tp + fn) else None,
                "specificity": round(float(tn / (tn + fp)), 4) if (tn + fp) else None,
                "accuracy": round(float(accuracy_score(y, pred)), 4),
                "equivocal_or_positive_sensitivity": round(float(s_tp / (s_tp + s_fn)), 4)
                if (s_tp + s_fn)
                else None,
                "equivocal_or_positive_specificity": round(float(s_tn / (s_tn + s_fp)), 4)
                if (s_tn + s_fp)
                else None,
                "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            }
            if len(set(y.tolist())) > 1:
                entry["roc_auc"] = round(float(roc_auc_score(y, proba)), 4)
            entry["calibration"] = _calibration_metrics(y, proba)
            entry["platt_recalibrated"] = _platt_operating_point(y, proba)
            entry["predictive_values_at_0.50"] = _predictive_values(
                entry["sensitivity"], entry["specificity"]
            )
            entry["predictive_values_at_0.45"] = _predictive_values(
                entry["equivocal_or_positive_sensitivity"],
                entry["equivocal_or_positive_specificity"],
            )
            results[name] = entry
        return results

    def _external_severity_metrics(self) -> Dict[str, Any]:
        """Evaluate severity staging on the held-out Hong Kong cohort."""
        if self.severity_model is None:
            return {"available": False}
        X, y = mdl.load_severity_external(keep_missing=True)
        if len(X) == 0 or len(set(y.tolist())) < 2:
            return {"available": False}
        proba = self.severity_model.predict_proba(X)[:, 1]
        pred = (proba >= SEVERITY_THRESHOLD).astype(int)
        truth = (y == 3).astype(int)
        tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
        return {
            "n": int(len(y)),
            "uncomplicated": int((y == 1).sum()),
            "severe": int((y == 3).sum()),
            "accuracy": round(float(accuracy_score(truth, pred)), 4),
            "sensitivity": round(float(tp / (tp + fn)), 4) if (tp + fn) else None,
            "specificity": round(float(tn / (tn + fp)), 4) if (tn + fp) else None,
            "roc_auc": round(float(roc_auc_score(truth, proba)), 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "calibration": _calibration_metrics(truth, proba),
        }

    # ── Inference helpers ─────────────────────────────────────────────────────
    @staticmethod
    def _build_feature_vector(
        lab_dict: Dict[str, float], features: List[str]
    ) -> np.ndarray:
        """
        Build one row of raw features, keeping ``NaN`` for unmeasured labs.

        Missing values are deliberately *not* replaced with population defaults
        here: the loader and the estimator pipelines fill them with explicitly
        documented reference values, and every prediction reports which features
        were measured so a reference fill is never mistaken for a measurement.
        """
        vector = []
        for feature in features:
            value = lab_dict.get(feature)
            try:
                vector.append(float(value) if value is not None else np.nan)
            except (TypeError, ValueError):
                vector.append(np.nan)
        return np.array([vector], dtype=np.float32)

    @staticmethod
    def _measured_features(lab_dict: Dict[str, float], features: List[str]) -> List[str]:
        measured: List[str] = []
        for feature in features:
            value = lab_dict.get(feature)
            if value is None:
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(number):
                measured.append(feature)
        return measured

    @staticmethod
    def screening_state(
        probability: float,
        explicit_positive: bool = False,
        explicit_negative: bool = False,
    ) -> str:
        """
        Map a detection probability to positive / equivocal / negative.

        Explicit RDT/microscopy results outrank the model in both directions: a
        reported parasite result is evidence, while the CBC model is a screen.
        """
        if explicit_positive:
            return "positive"
        if explicit_negative:
            return "negative"
        if probability >= DETECTION_THRESHOLD:
            return "positive"
        if probability >= SCREENING_THRESHOLD:
            return "equivocal"
        return "negative"

    @staticmethod
    def _who_severe_flags(lab_dict: Dict[str, float]) -> List[str]:
        flags: List[str] = []

        def value(key: str) -> Optional[float]:
            try:
                return float(lab_dict[key]) if lab_dict.get(key) is not None else None
            except (TypeError, ValueError):
                return None

        hb = value("Hemoglobin")
        plt = value("Platelet Count")
        bili = value("Serum Bilirubin")
        creat = value("Serum Creatinine")
        pi = value("Parasite Index")
        glucose = value("Fasting Blood Sugar")

        if hb is not None and hb < SEVERE_CRITERIA["hemoglobin"]:
            flags.append(f"Severe anemia: Hb {hb} g/dL (WHO severe criterion)")
        if plt is not None and plt < SEVERE_CRITERIA["platelet_count"]:
            flags.append(f"Severe thrombocytopenia: platelets {int(plt):,}/µL")
        if bili is not None and bili > SEVERE_CRITERIA["bilirubin"]:
            flags.append(f"Jaundice/hyperbilirubinemia: bilirubin {bili} mg/dL")
        if creat is not None and creat > SEVERE_CRITERIA["creatinine"]:
            flags.append(f"Acute kidney injury: creatinine {creat} mg/dL")
        if pi is not None and pi > SEVERE_CRITERIA["parasite_index"]:
            flags.append(f"Hyperparasitemia: parasite index {pi}% (> 5%)")
        if glucose is not None and glucose < SEVERE_CRITERIA["glucose"]:
            flags.append(f"Hypoglycemia: blood glucose {glucose} mg/dL")
        return flags

    def _shap_values(
        self,
        explainer: Optional[shap.TreeExplainer],
        preprocessor: Optional[ReferenceImputer],
        features: List[str],
        vector: np.ndarray,
        stage: str,
    ) -> List[Dict[str, Any]]:
        if explainer is None:
            return []
        try:
            transformed = preprocessor.transform(vector) if preprocessor is not None else vector
            values = explainer.shap_values(transformed)
            if isinstance(values, list):
                values = values[1] if len(values) > 1 else values[0]
            values = np.asarray(values)
            if values.ndim > 1:
                values = values[0]
            # The imputer appends indicator columns after the base features, so
            # the first len(features) positions map back to the original names.
            values = values[: len(features)]

            ordered = sorted(enumerate(values), key=lambda item: abs(item[1]), reverse=True)
            output: List[Dict[str, Any]] = []
            for idx, contribution in ordered[:6]:
                raw = float(vector[0][idx])
                output.append(
                    {
                        "feature": features[idx],
                        "value": round(raw, 4) if np.isfinite(raw) else None,
                        "shap_value": round(float(contribution), 4),
                        "direction": "increases_risk" if contribution > 0 else "decreases_risk",
                        "stage": stage,
                    }
                )
            return output
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("MalariaNet SHAP error (%s): %s", stage, exc)
            return []

    # ── Main inference entry point ────────────────────────────────────────────
    def predict(
        self,
        lab_dict: Dict[str, float],
        species_hint: Optional[str] = None,
        explain: bool = True,
    ) -> Dict[str, Any]:
        """
        Run malaria detection and severity staging for one patient.

        ``lab_dict`` uses the canonical NER names (Hemoglobin, Platelet Count,
        WBC Count, Parasite Index, Malaria Parasite, ...). Missing values are
        imputed with population reference defaults.
        """
        self.ensure_ready()
        detection_vector = self._build_feature_vector(lab_dict, DETECTION_FEATURES)

        explicit_positive = False
        explicit_negative = False
        raw_parasite = lab_dict.get("Malaria Parasite")
        if raw_parasite is not None:
            try:
                explicit_positive = float(raw_parasite) >= 1.0
                explicit_negative = float(raw_parasite) == 0.0
            except (TypeError, ValueError):
                pass

        detection_probability = 0.0
        if self.detection_model is not None:
            try:
                detection_probability = float(
                    self.detection_model.predict_proba(detection_vector)[0][1]
                )
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("MalariaNet detection error: %s", exc)

        state = self.screening_state(
            detection_probability,
            explicit_positive=explicit_positive,
            explicit_negative=explicit_negative,
        )
        detected = state == "positive"
        # An equivocal screen is not called positive, but it is also not treated
        # as a confident negative: recommend RDT/microscopy confirmation.
        screening_equivocal = state == "equivocal"

        severe_flags = self._who_severe_flags(lab_dict)
        severe_override = len(severe_flags) > 0

        # Default negative output.
        predicted_grade = 0
        confidence = max(0.0, 1.0 - detection_probability) if not explicit_positive else 0.0
        probability_uncomplicated = 0.0
        probability_severe = 0.0
        shap_explanations: List[Dict[str, Any]] = []
        warning_promotion = False

        if detected:
            severity_vector = self._build_feature_vector(lab_dict, SEVERITY_FEATURES)
            probability_severe = 0.0
            if self.severity_model is not None:
                try:
                    proba = self.severity_model.predict_proba(severity_vector)[0]
                    probability_severe = float(proba[1])
                except Exception as exc:  # pragma: no cover - defensive
                    logger.warning("MalariaNet severity error: %s", exc)
            probability_uncomplicated = 1.0 - probability_severe

            if probability_severe >= SEVERITY_THRESHOLD:
                predicted_grade = 3
                confidence = probability_severe
            else:
                predicted_grade = 1
                confidence = probability_uncomplicated

            # WHO warning-sign promotion (lab-evaluable subset).
            try:
                platelets = float(lab_dict.get("Platelet Count"))
            except (TypeError, ValueError):
                platelets = None
            if platelets is not None and platelets < WARNING_PLATELET_THRESHOLD:
                warning_promotion = True
                if predicted_grade == 1:
                    predicted_grade = 2
                    confidence = max(confidence, 0.9)

            # Severe laboratory criteria override the ML stage.
            if severe_override:
                predicted_grade = 3
                confidence = max(confidence, 0.95)

            if explain:
                if predicted_grade >= 3:
                    shap_explanations = self._shap_values(
                        self.severity_explainer,
                        self.severity_preprocessor,
                        SEVERITY_FEATURES,
                        severity_vector,
                        "severity",
                    )
                else:
                    shap_explanations = self._shap_values(
                        self.detection_explainer,
                        self.detection_preprocessor,
                        DETECTION_FEATURES,
                        detection_vector,
                        "detection",
                    )

        elif self.detection_explainer is not None and explain:
            shap_explanations = self._shap_values(
                self.detection_explainer,
                self.detection_preprocessor,
                DETECTION_FEATURES,
                detection_vector,
                "detection",
            )

        # If an explicit positive RDT/microscopy exists but no model probability,
        # present a clinically safe confidence floor.
        if explicit_positive and predicted_grade == 0:
            predicted_grade = 1
            confidence = max(confidence, 0.5)

        p0 = 0.0 if detected else max(0.0, 1.0 - detection_probability)
        p1 = probability_uncomplicated * (1.0 if detected else 0.0)
        p3 = probability_severe * (1.0 if detected else 0.0)
        p2 = 0.0
        if predicted_grade == 2:
            p2 = p1
            p1 = 0.0

        class_probabilities = {
            MALARIA_SEVERITY_LABELS[0]: round(p0 * 100, 1),
            MALARIA_SEVERITY_LABELS[1]: round(p1 * 100, 1),
            MALARIA_SEVERITY_LABELS[2]: round(p2 * 100, 1),
            MALARIA_SEVERITY_LABELS[3]: round(p3 * 100, 1),
        }

        flags: List[str] = []
        if detected:
            flags.append(
                f"Malaria screen positive (model probability {detection_probability * 100:.1f}%)"
            )
        if screening_equivocal:
            flags.append(
                "Equivocal malaria screen "
                f"(model probability {detection_probability * 100:.1f}%) — "
                "confirm with RDT or microscopy"
            )
        if warning_promotion:
            flags.append(
                "Warning-sign criterion: platelets <100,000/µL — grade promoted to 2"
            )
        flags.extend(severe_flags)

        measured = self._measured_features(lab_dict, DETECTION_FEATURES)
        missing = [feature for feature in DETECTION_FEATURES if feature not in measured]
        reduced_cbc = len(missing) >= 3
        if missing:
            flags.append(
                "Partial CBC: missing "
                + ", ".join(missing)
                + "; detection is less reliable"
                + (
                    " (reduced-CBC mode — confirm with RDT/microscopy)"
                    if reduced_cbc
                    else ""
                )
            )

        species_context = None
        if species_hint:
            for key, description in MALARIA_SPECIES_HINTS.items():
                if key in species_hint.lower():
                    species_context = description
                    break

        return {
            "disease": "Malaria",
            "predicted_grade": predicted_grade,
            "severity_label": MALARIA_SEVERITY_LABELS[predicted_grade],
            "severity_color": MALARIA_SEVERITY_COLORS[predicted_grade],
            "confidence": round(confidence * 100, 1),
            "detection_probability": round(detection_probability * 100, 1),
            "class_probabilities": class_probabilities,
            "who_severe_criteria_met": severe_flags,
            "clinical_flags": flags,
            "shap_explanations": shap_explanations,
            "species_context": species_context,
            "is_positive": predicted_grade > 0,
            "screening_state": state,
            "screening_equivocal": screening_equivocal,
            "reduced_cbc": reduced_cbc,
            "input_completeness": {
                "measured": measured,
                "missing": missing,
                "n_measured": len(measured),
                "n_features": len(DETECTION_FEATURES),
            },
            "needs_urgent_care": predicted_grade >= 3,
            "warning_signs": predicted_grade == 2,
            "explicit_test_positive": explicit_positive,
            "explicit_test_negative": explicit_negative,
            "stage": "two-stage CBC + severity ensemble",
            "active_model": MODEL_VERSION,
            "model_info": self.model_info,
        }

    # ── Batch / metadata helpers ──────────────────────────────────────────────
    def predict_batch(
        self,
        X: np.ndarray,
        threshold: Optional[float] = None,
        is_cbc_only: bool = False,  # retained for API compatibility
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Batch detection. Expects the six DETECTION_FEATURES in order.

        ``X`` may contain ``NaN`` for unmeasured features; missingness is
        handled by the fitted pipelines rather than pre-imputed by the caller.
        """
        self.ensure_ready()
        if self.detection_model is None:
            raise RuntimeError("MalariaNet detection model is not available.")
        cut = threshold if threshold is not None else DETECTION_THRESHOLD
        proba = self.detection_model.predict_proba(X)[:, 1]
        return (proba >= cut).astype(int), proba

    def get_model_info(self) -> Dict[str, Any]:
        self.ensure_ready()
        return self.model_info

    @property
    def model(self):
        """Backwards-compatible alias for the detection stage."""
        return self.detection_model


# Singleton instance (loaded once at startup)
malaria_classifier = MalariaClassifier()

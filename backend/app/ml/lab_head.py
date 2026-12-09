"""Generic inference head over a trained artifact, shared by every lab-panel model.

One class rather than a copy per disease: loading the joblib bundle, building the vector,
abstaining, calibrating the displayed probability and explaining the result are identical for
diabetes, NAFLD, dyslipidemia and thyroid. What differs per head - registry key, the minimum
panel it will score at all, and the phrasing of its alerts - is declared by the subclass.

Contract with the training harness (`app.ml.training.train`):
  artifacts/<key>/<version>/model.joblib       bundle with model/features/positive/classes/threshold
  artifacts/<key>/<version>/feature_schema.json threshold + covariates deliberately excluded
  artifacts/<key>/<version>/model_card.json    display_name, triage_map, metrics, bootstrap CI
  artifacts/<key>/<version>/recalibration.json optional local-cohort prior, see recalibration.py

Values are expected in the canonical units declared in features/units.py (cell counts as
10^9/L, not per-cumm); each result echoes those units in `feature_units` so a caller can prove
it converted before it called.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Callable, Dict, List, Mapping, Optional

import numpy as np

from app.ml.base import STATUS_ERROR, STATUS_OK, BaseDiseaseModel
from app.ml import recalibration
from app.ml.features import units

logger = logging.getLogger(__name__)

ARTIFACT_ROOT = os.path.join(os.path.dirname(__file__), "artifacts")
DEFAULT_VERSION = os.environ.get("ML_MODEL_VERSION", "v1.0")
# Missing values are not imputed: XGBoost keeps a learned default direction for each
# feature, which is what the plan's abstention policy allows (no median fill).
PROBABILITY_FLOOR = 0.001
TRIAGE_ORDER = {"routine": 0, "soon": 1, "urgent": 2}


class LabHead(BaseDiseaseModel):
    """A trained, registry-registered classifier for one task key."""

    key: str = ""
    version: str = DEFAULT_VERSION
    display_name: str = ""
    task: str = "classification"
    label: str = ""
    required_features: tuple = ()
    optional_features: tuple = ()
    triage_map: dict = {}
    # head-specific override of the artifact version, if a head is pinned elsewhere
    version_env: str = ""
    # Receives (model vector, the full incoming panel, scoring context). The last two arguments
    # are deliberate: the analytes a head must NOT use as inputs are often the ones worth
    # alerting about (the HbA1c the glycemic head never sees), and the alert wording depends on
    # what the head just decided.
    alert_fn: Optional[Callable[..., List[str]]] = None

    def __init__(self, version: Optional[str] = None, artifact_root: str = ARTIFACT_ROOT):
        env_key = self.version_env or f"ML_{self.key.upper()}_VERSION"
        self.version = version or os.environ.get(env_key, DEFAULT_VERSION)
        self.artifact_root = artifact_root
        self.bundle: Optional[dict] = None
        self.card: dict = {}
        self.schema: dict = {}
        self.recal: Optional[dict] = None
        self._recal_mtime: Optional[float] = None
        self.features: List[str] = []
        self.model_version = self.display_name or self.key
        self._explainers = None
        self._explainer_failed = False

    # ─── loading ─────────────────────────────────────────────────────────────
    def artifact_dir(self) -> str:
        return os.path.join(self.artifact_root, self.key, self.version)

    def load(self) -> None:
        if self.bundle is not None:
            return
        import joblib

        d = self.artifact_dir()
        if not os.path.exists(os.path.join(d, "model.joblib")):
            raise FileNotFoundError(f"{self.key}: no artifact at {d} - run "
                                    f"`python -m app.ml.training.train --task {self.key}`")
        with open(os.path.join(d, "feature_schema.json"), encoding="utf-8") as handle:
            self.schema = json.load(handle)
        card_path = os.path.join(d, "model_card.json")
        if os.path.exists(card_path):
            with open(card_path, encoding="utf-8") as handle:
                self.card = json.load(handle)
        self.bundle = joblib.load(os.path.join(d, "model.joblib"))
        # Absent for every shipped head, which is identity: the numbers in the card stay true.
        self.recal = recalibration.load(d)
        try:
            self._recal_mtime = os.path.getmtime(recalibration.path_for(d)) if self.recal else None
        except OSError:
            self._recal_mtime = None
        if self.bundle.get("version") not in (None, self.version):
            raise RuntimeError(f"{self.key}: artifact version {self.bundle.get('version')} "
                               f"!= requested {self.version}")
        self.features = list(self.bundle["features"])
        missing_declared = [f for f in self.required_features if f not in self.features]
        if missing_declared:
            # Data pipeline renamed or excluded an analyte this head says it needs. Failing
            # loudly here is better than silently scoring a different panel than the card.
            raise RuntimeError(f"{self.key}: required features absent from artifact: {missing_declared}")
        self.positive = self.bundle.get("positive") or next(iter(self.triage_map), "")
        self.classes = list(self.bundle.get("classes") or [])
        if not self.triage_map:
            self.triage_map = dict(self.card.get("triage_map") or {})
        self.optional_features = tuple(f for f in self.features if f not in self.required_features)
        self.model_version = self.card.get("display_name") or f"{self.display_name or self.key} {self.version}"

    # ─── vector + explanation ────────────────────────────────────────────────
    def canonical_unit(self, feature: str) -> Optional[str]:
        table = units.CONVERSIONS.get(feature)
        return next(iter(table), None) if table else None

    def vector(self, lab: Mapping[str, object]) -> Dict[str, Optional[float]]:
        """Coerce to float. A value that cannot be read is missing, never zero."""
        out: Dict[str, Optional[float]] = {}
        for f in self.features:
            raw = lab.get(f)
            if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                out[f] = None
                continue
            try:
                out[f] = float(raw)
            except (TypeError, ValueError):
                out[f] = None
        return out

    def _shap(self, row: Dict[str, Optional[float]]) -> List[dict]:
        """Mean per-fold log-odds contributions.

        TreeExplainer cannot walk a CalibratedClassifierCV, so each calibration fold is
        explained on its own XGBoost margin and averaged. Isotonic and Platt are both monotone,
        so the ranking of "what drove this number" survives that decomposition; the magnitudes
        are log-odds, not probability points.
        """
        from app.core.config import settings

        if not getattr(settings, "ML_SHAP_ENABLED", True) or self._explainer_failed:
            return []
        try:
            import pandas as pd
            import shap

            X = pd.DataFrame([[row[f] if row[f] is not None else np.nan for f in self.features]],
                             columns=self.features)
            if self._explainers is None:
                self._explainers = [
                    shap.TreeExplainer(cc.estimator)
                    for cc in self.bundle["model"].calibrated_classifiers_
                ]
            total = np.zeros(len(self.features))
            for explainer in self._explainers:
                values = np.asarray(explainer.shap_values(X, check_additivity=False), dtype=float)
                if values.ndim == 3:  # (rows, features, class) for multi-output objectives
                    values = values[:, :, -1]
                total += values.reshape(len(values), -1)[0]
            total /= len(self._explainers)
            ranked = sorted(range(len(total)), key=lambda i: abs(total[i]), reverse=True)
            return [
                {"feature": self.features[i], "value": row[self.features[i]], "shap": round(float(total[i]), 4)}
                for i in ranked[:6] if abs(total[i]) > 1e-4
            ]
        except Exception:  # explanations are advisory; never fail a prediction over them
            self._explainer_failed = True
            logger.warning("%s SHAP failed", self.key, exc_info=True)
            return []

    def _refresh_recalibration(self) -> None:
        """Re-read the local prior when the file appears or changes.

        `load()` runs once per cached instance and the registry shares instances across reports, so
        without this an operator dropping a `recalibration.json` into an artifact directory would
        need a backend restart for a change that is meant to be reversible in minutes. One
        `stat()` per inference, and the JSON is only parsed when the mtime moves.
        """
        path = recalibration.path_for(self.artifact_dir())
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            mtime = None
        if mtime == self._recal_mtime:
            return
        self._recal_mtime = mtime
        self.recal = recalibration.load(self.artifact_dir()) if mtime else None

    # ─── inference ───────────────────────────────────────────────────────────
    def predict(self, lab: Mapping[str, object], explain: bool = True) -> dict:
        if self.bundle is None:
            self.load()
        self._refresh_recalibration()
        check = self.check_inputs(lab)
        if not check.ok:
            return self.unavailable(check)

        row = self.vector(lab)
        X = np.array([[row[f] if row[f] is not None else np.nan for f in self.features]], dtype=float)
        try:
            p_raw = float(self.bundle["model"].predict_proba(X)[0][1])
        except Exception:
            logger.exception("%s inference failed", self.key)
            return {"status": STATUS_ERROR, "reason": "model inference failed", "triage_level": None}

        threshold = float(self.schema.get("threshold") or 0.5)
        # A local cohort re-maps the US prior before the decision, so the displayed probability
        # and the class come from the same adjusted number rather than one adjusted and one not.
        p_decision, recal_applied = recalibration.apply(self.recal, p_raw)
        if self.recal and self.recal.get("threshold") is not None:
            threshold = float(self.recal["threshold"])
        if len(self.classes) == 2:
            negative = next((c for c in self.classes if c != self.positive), "none")
        else:
            # A binary head over a multi-class label ("is this overt hypothyroid?") cannot call
            # everything else by one of the other classes' names.
            negative = f"not_{self.positive}"
        predicted = self.positive if p_decision >= threshold else negative
        # Isotonic saturates at 0/1 outside the training range; a displayed certainty of
        # exactly 1.000 is a claim the model has not earned.
        p_pos = min(max(p_decision, PROBABILITY_FLOOR), 1 - PROBABILITY_FLOOR)
        metrics = self.card.get("metrics") or {}
        present = [f for f in self.features if row[f] is not None]
        result: dict = {
            "status": STATUS_OK,
            "missing_required": [],
            "coverage": round(len(present) / len(self.features), 2),
            "task": self.task,
            "label": self.label,
            "probability": round(p_pos, 4),
            "predicted_class": predicted,
            "class_probabilities": {self.positive: round(p_pos, 4), negative: round(1 - p_pos, 4)},
            "operating_point": {
                "threshold": threshold,
                "sens": metrics.get("sensitivity"),
                "spec": metrics.get("specificity"),
                "source": ("local recalibration file" if self.recal and self.recal.get("threshold") is not None
                           else "validation-set operating point recorded in the artifact"),
            },
            "triage_level": self.triage_for(predicted),
            "model_version": self.model_version,
            "model_card_url": f"/ml/cards/{self.key}",
            "metrics": {k: metrics[k] for k in ("roc_auc", "pr_auc", "brier", "ece", "ppv", "npv")
                        if metrics.get(k) is not None},
            "bootstrap_ci_95": self.card.get("bootstrap_ci_95"),
            "missing_features": sorted(f for f in self.features if row[f] is None),
            "feature_units": {f: self.canonical_unit(f) for f in self.features if self.canonical_unit(f)},
            "held_out_covariates": self.schema.get("covariates_excluded_from_model", []),
            "disclaimer": self.disclaimer,
        }
        if p_decision != p_pos:
            result["calibrated_probability"] = round(p_raw, 4)
            result["probability_note"] = ("Calibrator output saturated; displayed probability "
                                          "floored at 0.001/0.999.")
        if recal_applied or (self.recal and self.recal.get("threshold") is not None):
            result["recalibration"] = recalibration.describe(
                self.recal, threshold, float(self.schema.get("threshold") or 0.5))
            if self.recal and self.recal.get("threshold") is not None:
                result["operating_point"]["sens_spec_note"] = (
                    "sens/spec are the held-out NHANES values at the artifact threshold; the "
                    "applied threshold is local, so neither figure describes this decision rule.")
        if explain:
            result["shap"] = self._shap(row)
            if result["shap"]:
                result["shap_space"] = ("log-odds, averaged over calibration folds, before any "
                                        "local recalibration" if recal_applied
                                        else "log-odds, averaged over calibration folds")
        # An alert may be a plain string or (text, triage_level). The second form lets a head
        # escalate on evidence the model was not allowed to see, e.g. a measured HbA1c of 13 %
        # on a glycemic head whose features exclude HbA1c. The roll-up only ever moves up.
        alerts: List = []
        if self.alert_fn:
            for item in self.alert_fn(row, lab, {"predicted": predicted, "positive": self.positive,
                                                 "negative": negative,
                                                 "probability": p_pos, "threshold": threshold}) or []:
                if isinstance(item, tuple):
                    alerts.append(item[0])
                    if TRIAGE_ORDER[item[1]] > TRIAGE_ORDER[result["triage_level"]]:
                        result["triage_level"] = item[1]
                        result["triage_escalation"] = item[0]
                else:
                    alerts.append(item)
        if alerts:
            result["alerts"] = alerts
        return result

"""Registry adapters for the two models that predate `base.py`.

DengueNet v5 and MalariaNet v2.2 keep their own ensembles, WHO 0-3 grades and
prompt-facing output dictionaries; rewriting them would change numbers the paper
already quotes. These wrappers give the registry the `BaseDiseaseModel` contract -
key, declared inputs, `load()`, a `triage_map` - and carry the untouched legacy
payload under `legacy`, so the existing top-level result keys can be rebuilt from
one code path instead of two.

Two deliberate deviations from the lab-panel heads:

* `canonical_inputs = False`. Both cohorts are per-cumm for the cell counts, and
  the models impute missing features themselves, so they must receive the raw
  NER dictionary. Running them through `features.canonicalize` would rescale
  platelets/WBC by 1000 and rename AST/ALT to their dengue spellings.
* They never abstain on a partial CBC by design (that is what "Expert B, Rapid
  CBC Triage" is for), so `check_inputs` only abstains when the report carries no
  haematology at all. `input_completeness` from the model says how thin the panel
  was; `coverage` here says whether scoring was legitimate in the first place.
"""

from __future__ import annotations

from typing import Mapping, Optional

from app.ml.base import STATUS_ERROR, STATUS_OK, BaseDiseaseModel, InputCheck

# Anything in this list makes the haematology panel scoreable for the legacy models.
CBC_ANY_OF = ("Platelet Count", "Hemoglobin", "Hematocrit", "WBC Count",
              "NS1 Antigen", "Dengue IgM", "Malaria Parasite", "Parasite Index")

DENGUE_TRIAGE_MAP = {"0": "routine", "1": "soon", "2": "urgent", "3": "urgent"}
# MalariaNet's own `needs_urgent_care` fires at grade 3; grade 2 is its warning-signs
# bucket, which is admitted but not automatically same-day-dangerous the way
# severe dengue is.
MALARIA_TRIAGE_MAP = {"0": "routine", "1": "soon", "2": "soon", "3": "urgent"}


def _percent(value) -> Optional[float]:
    """Legacy models publish probabilities as 0-100; the v2 schema uses 0-1."""
    try:
        p = float(value) / 100.0
    except (TypeError, ValueError):
        return None
    if p <= 0.0:
        return 0.0
    return min(max(p, 0.001), 0.999)


def _float_map(lab: Mapping[str, object]) -> dict:
    """Numeric analytes only, plus the service's private context keys (leading
    underscore), which are not lab values and must survive into predict()."""
    out = {}
    for k, v in lab.items():
        if isinstance(v, (int, float)):
            out[k] = float(v)
        elif str(k).startswith("_") and v is not None:
            out[k] = v
    return out


class _LegacyAdapter(BaseDiseaseModel):
    clf_attr = ""

    def __init__(self):
        self._clf = None

    @property
    def clf(self):
        if self._clf is None:
            import importlib

            module = importlib.import_module(self.module_path)
            self._clf = getattr(module, self.clf_attr)
        return self._clf

    canonical_inputs = False
    task = "screening"

    def load(self) -> None:
        ensure = getattr(self.clf, "ensure_ready", None)
        if ensure is not None:
            ensure()

    def check_inputs(self, lab: Mapping[str, object]) -> InputCheck:
        present = [f for f in CBC_ANY_OF if lab.get(f) is not None]
        declared = [f for f in self.required_features if lab.get(f) is not None]
        if not present:
            return InputCheck(ok=False, missing_required=list(self.required_features),
                              present=[], coverage=0.0,
                              reason="no haematology or serology in this report")
        return InputCheck(ok=True, missing_required=[], present=present,
                          coverage=len(declared) / (len(self.required_features) or 1))

    def core(self, lab: Mapping[str, object], explain: bool) -> dict:
        raise NotImplementedError

    def feature_units(self, lab: Mapping[str, object]) -> dict:
        """The declared inputs this report actually supplied, keyed by canonical name.

        The legacy heads are scored on the raw NER dictionary (`canonical_inputs = False`),
        so they would otherwise publish no `feature_units` at all: the card's "Inputs scored"
        disclosure stays empty and the FHIR `RiskAssessment.basis` cannot point at the
        `Observation`s the score came from. Names are canonicalised the same way
        `fhir_service` keys its observations, values are the registry's declared units.
        """
        from app.ml.features import schema

        out = {}
        for f in (*self.required_features, *self.optional_features):
            if lab.get(f) is None:
                continue
            spec = schema.CANONICAL_FEATURES.get(schema.canonical_name(f))
            if spec is not None:
                out[spec.name] = spec.unit
        return out

    def block(self, lab: Mapping[str, object], explain: bool) -> dict:
        raise NotImplementedError

    def predict(self, lab: Mapping[str, object], explain: bool = True) -> dict:
        check = self.check_inputs(lab)
        if not check.ok:
            return self.unavailable(check)
        try:
            return self.block(_float_map(lab), explain)
        except Exception as exc:  # a legacy inference error must not blank the other heads
            return {"status": STATUS_ERROR, "model_version": self.name, "triage_level": None,
                    "reason": f"{type(exc).__name__}: {exc}",
                    "note": "Model loaded but inference failed; no urgency level assigned."}


class DengueNetAdapter(_LegacyAdapter):
    key = "dengue"
    module_path = "app.ml.dengue_model"
    clf_attr = "dengue_classifier"
    version = "v5.1"
    display_name = "DengueNet"
    label = "Dengue severity (WHO classification)"
    required_features = ("Platelet Count", "Hematocrit", "WBC Count", "Neutrophil Pct", "Lymphocyte Pct")
    optional_features = ("NS1 Antigen", "Dengue IgM", "SGOT", "SGPT", "Serum Bilirubin",
                         "Blood Urea Nitrogen", "MPV", "PDW", "Albumin", "Sodium", "Creatinine")
    triage_map = DENGUE_TRIAGE_MAP

    def block(self, lab: dict, explain: bool) -> dict:
        legacy = self.clf.predict(lab, explain=explain)
        grade = int(legacy.get("predicted_grade", 0) or 0)
        # class_probabilities are the calibrated estimator's, in percent, and are
        # spread over the four WHO grades; the positive share is what the v2
        # probability field means.
        p_pos = _percent(sum(v for k, v in (legacy.get("class_probabilities") or {}).items()
                             if not k.startswith("No Dengue")))
        return {
            "status": STATUS_OK,
            "missing_required": [],
            "coverage": round(len([f for f in self.required_features if lab.get(f) is not None])
                              / len(self.required_features), 2),
            "task": self.task,
            "label": self.label,
            "probability": p_pos,
            # `predicted_class` stays the WHO grade because that is the `triage_map` key
            # reported in the model card; the WHO name rides beside it for display.
            "predicted_class": str(grade),
            "predicted_class_label": legacy.get("severity_label"),
            "class_probabilities": legacy.get("class_probabilities", {}),
            "operating_point": {"threshold": getattr(self.clf, "threshold_cbc", None),
                                "source": "declared in DengueNet training"},
            "shap": legacy.get("shap_explanations", []),
            "ratios": legacy.get("clinical_ratios", {}),
            "feature_units": self.feature_units(lab),
            "alerts": list(legacy.get("panic_alerts", [])),
            "triage_level": self.triage_for(str(grade)),
            "model_version": self.name,
            "model_card_url": f"/ml/cards/{self.key}",
            "extracted_biomarkers": legacy.get("extracted_biomarkers", {}),
            "active_expert": legacy.get("active_expert"),
            "needs_urgent_care": bool(legacy.get("needs_urgent_care")),
            "severity_label": legacy.get("severity_label"),
            "grade": grade,
            "legacy": legacy,
            "disclaimer": self.disclaimer,
        }


class MalariaNetAdapter(_LegacyAdapter):
    key = "malaria"
    module_path = "app.ml.malaria_model"
    clf_attr = "malaria_classifier"
    version = "v2.2"
    display_name = "MalariaNet"
    label = "Malaria detection and severity (WHO)"
    required_features = ("Platelet Count", "Hemoglobin", "WBC Count", "Parasite Index")
    optional_features = ("Malaria Parasite", "Serum Bilirubin", "Blood Urea Nitrogen",
                         "Creatinine", "Fasting Blood Sugar", "Hematocrit")
    triage_map = MALARIA_TRIAGE_MAP

    def block(self, lab: dict, explain: bool) -> dict:
        legacy = self.clf.predict(lab, species_hint=species_hint(lab), explain=explain)
        grade = int(legacy.get("predicted_grade", 0) or 0)
        return {
            "status": STATUS_OK,
            "missing_required": [],
            "coverage": round(len([f for f in self.required_features if lab.get(f) is not None])
                              / len(self.required_features), 2),
            "task": self.task,
            "label": self.label,
            "probability": _percent(legacy.get("detection_probability")),
            "predicted_class": str(grade),
            "predicted_class_label": legacy.get("severity_label"),
            "class_probabilities": legacy.get("class_probabilities", {}),
            "operating_point": {"threshold": getattr(self.clf, "threshold", None),
                                "source": "declared in MalariaNet training"},
            "shap": legacy.get("shap_explanations", []),
            "feature_units": self.feature_units(lab),
            "alerts": list(legacy.get("who_severe_criteria_met", [])) + list(legacy.get("clinical_flags", [])),
            "triage_level": self.triage_for(str(grade)),
            "model_version": self.name,
            "model_card_url": f"/ml/cards/{self.key}",
            "screening_state": legacy.get("screening_state"),
            "screening_equivocal": legacy.get("screening_equivocal", False),
            "input_completeness": legacy.get("input_completeness", {}),
            "needs_urgent_care": bool(legacy.get("needs_urgent_care")),
            "severity_label": legacy.get("severity_label"),
            "grade": grade,
            "legacy": legacy,
            "disclaimer": self.disclaimer,
        }


def species_hint(lab: Mapping[str, object]) -> Optional[str]:
    """Species is carried in the lab dict when the smear names it; otherwise the
    service passes the hint it found in the report text."""
    hint = lab.get("_species_hint")
    return str(hint) if hint else None


dengue_head = DengueNetAdapter()
malaria_head = MalariaNetAdapter()

"""
Disease ML orchestration
=======================
Runs every model the registry enables on one NER lab extraction and returns the
v2 result schema (`models` + `rollup`), plus the pre-registry top-level keys that
the router, the cached insights blob and the current frontend still read.

Plugs into pipeline_worker.py after NER extraction.

Usage:
    from app.ml.disease_ml_service import disease_ml_service
    result = disease_ml_service.run_inference(entities, extracted_text)

Nothing here imports a model module at import time; `app.ml.registry` resolves
each key on first use, so collecting the test suite does not train DengueNet.
"""

import re
import logging
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "2.0"


# ─── NER Parameter Name → ML Feature Name aliases ─────────────────────────────
# Maps all common lab report OCR variations to canonical feature names
PARAM_ALIASES = {
    # Platelet variants
    "Platelet Count":               "Platelet Count",
    "Platelets":                    "Platelet Count",
    "PLT":                          "Platelet Count",
    "Platelet":                     "Platelet Count",
    "Thrombocytes":                 "Platelet Count",
    "Total Platelet Count":         "Platelet Count",

    # Hematocrit / PCV
    "Hematocrit":                   "Hematocrit",
    "HCT":                          "Hematocrit",
    "PCV":                          "Hematocrit",
    "Packed Cell Volume":           "Hematocrit",

    # WBC
    "WBC Count":                    "WBC Count",
    "WBC":                          "WBC Count",
    "Total WBC":                    "WBC Count",
    "Total WBC Count":              "WBC Count",
    "Total Leukocyte Count":        "WBC Count",
    "TLC":                          "WBC Count",
    "Leukocytes":                   "WBC Count",

    # Hemoglobin
    "Hemoglobin":                   "Hemoglobin",
    "Hb":                           "Hemoglobin",
    "HGB":                          "Hemoglobin",

    # Differentials
    "Neutrophil Pct":               "Neutrophil Pct",
    "Neutrophils":                  "Neutrophil Pct",
    "Neutrophils(%)":               "Neutrophil Pct",
    "Neutrophil %":                 "Neutrophil Pct",
    "NEUT %":                       "Neutrophil Pct",

    "Lymphocyte Pct":               "Lymphocyte Pct",
    "Lymphocytes":                  "Lymphocyte Pct",
    "Lymphocytes(%)":               "Lymphocyte Pct",
    "Lymphocyte %":                 "Lymphocyte Pct",
    "LYMPH %":                      "Lymphocyte Pct",

    # Dengue serology
    "NS1 Antigen":                  "NS1 Antigen",
    "NS1":                          "NS1 Antigen",
    "Dengue NS1":                   "NS1 Antigen",
    "NS1 Ag":                       "NS1 Antigen",

    "Dengue IgM":                   "Dengue IgM",
    "IgM":                          "Dengue IgM",
    "Dengue IgM Antibody":          "Dengue IgM",
    "Anti-Dengue IgM":              "Dengue IgM",

    # Liver enzymes
    "SGPT":                         "SGPT",
    "ALT":                          "SGPT",
    "Alanine Transaminase":         "SGPT",
    "SGOT":                         "SGOT",
    "AST":                          "SGOT",
    "Aspartate Transaminase":       "SGOT",

    # Renal
    "Blood Urea Nitrogen":          "Blood Urea Nitrogen",
    "BUN":                          "Blood Urea Nitrogen",
    "Urea":                         "Blood Urea Nitrogen",

    # Bilirubin
    "Serum Bilirubin":              "Serum Bilirubin",
    "Total Bilirubin":              "Serum Bilirubin",
    "Bilirubin":                    "Serum Bilirubin",

    # Platelet indices
    "MPV":                          "MPV",
    "Mean Platelet Volume":         "MPV",
    "PDW":                          "PDW",
    "Platelet Distribution Width":  "PDW",

    # Malaria diagnosis
    "Malaria Parasite":             "Malaria Parasite",
    "Malaria Parasite Test":        "Malaria Parasite",
    "Malaria Antigen":              "Malaria Parasite",
    "Malaria RDT":                  "Malaria Parasite",
    "Malaria Screen":               "Malaria Parasite",
    "MP":                           "Malaria Parasite",
    "Plasmodium":                   "Malaria Parasite",
    "Parasite Index":               "Parasite Index",
    "Parasite Density":             "Parasite Index",
    "Parasitaemia":                 "Parasite Index",
    "Parasitemia":                  "Parasite Index",

    # Glucose (malaria severity)
    "Fasting Blood Sugar":          "Fasting Blood Sugar",
    "FBS":                          "Fasting Blood Sugar",
    "Fasting Glucose":              "Fasting Blood Sugar",
    "Blood Glucose":                "Fasting Blood Sugar",

    # Renal (malaria severity)
    "Creatinine":                   "Serum Creatinine",
    "Serum Creatinine":             "Serum Creatinine",
}

# ─── Dengue keyword patterns for text-based screening ─────────────────────────
DENGUE_TEXT_PATTERNS = re.compile(
    r"dengue|ns1|igm dengue|aedes|dhf|dengue haemorrhagic|dengue hemorrhagic|dss",
    re.IGNORECASE,
)


# ─── Demographic header fields ────────────────────────────────────────────────
# Age and sex are inputs to every guideline equation (CKD-EPI, KFRE, WHO anaemia in
# pregnancy) but they are not LAB_PARAMETER entities, so the NER pass never hands them
# over. Indian panels print them in the header block; reading them here is what keeps
# the age-dependent heads from abstaining on every report in the system.
AGE_PATTERN = re.compile(r"\bage\b[^0-9\n]{0,8}(\d{1,3})(?:\s*(?:yrs?|years?|y/?o|साल))?", re.IGNORECASE)
SEX_PATTERN = re.compile(r"\b(?:sex|gender|लिंग)\b[^a-zà-ÿ\n]{0,8}(male|female|m|f)\b", re.IGNORECASE)
AGE_UNDER_UNIT = re.compile(r"^\s*(?:day|month|week|hr|hour)", re.IGNORECASE)


def extract_demographics(text: str) -> Dict[str, Any]:
    """{'Age': 34, 'Sex': 'female'} for whatever the header block states."""
    out: Dict[str, Any] = {}
    body = text or ""
    match = AGE_PATTERN.search(body)
    if match:
        age = int(match.group(1))
        # 1-17 is a plausible paediatric age; a number followed by days/months is not.
        if 1 <= age <= 110 and not AGE_UNDER_UNIT.match(body[match.end():match.end() + 12]):
            out["Age"] = age
    match = SEX_PATTERN.search(body)
    if match:
        token = match.group(1).lower()
        out["Sex"] = "female" if token.startswith("f") else "male"
    return out


def demographics_from_patient(patient: Any, as_of: Any = None) -> Dict[str, Any]:
    """Age and sex from the patient profile rather than from the document.

    The NER layer emits lab parameters, diagnoses and medications only; "Age: 34 Years" in a
    header never reaches it as an entity. So the age-dependent heads (KFRE, ASCVD, thyroid)
    can obtain demographics from the OCR text or from here, and nowhere else. dob_year is a
    year, so the derived age is approximate.
    """
    out: Dict[str, Any] = {}
    if patient is None:
        return out
    sex = getattr(patient, "sex", None)
    if sex and str(sex).lower() in ("male", "female", "m", "f"):
        out["Sex"] = "female" if str(sex).lower().startswith("f") else "male"
    dob_year = getattr(patient, "dob_year", None)
    if dob_year:
        year = getattr(as_of, "year", None) or datetime.now(timezone.utc).year
        age = year - int(dob_year)
        if 1 <= age <= 110:
            out["Age"] = age
    return out


class DengueService:
    """
    Dengue + Malaria ML inference service.
    Extracts lab values from NER entities, normalizes parameter names, runs
    DengueNet v5 and MalariaNet v2.2, and returns structured results.
    """

    def __init__(self):
        # Resolved on first use through the properties below, never at import time.
        self._clf = None
        self._malaria_clf = None

    @property
    def clf(self):
        if self._clf is None:
            from app.ml.dengue_model import dengue_classifier

            self._clf = dengue_classifier
        return self._clf

    @property
    def malaria_clf(self):
        if self._malaria_clf is None:
            from app.ml.malaria_model import malaria_classifier

            self._malaria_clf = malaria_classifier
        return self._malaria_clf

    # ── NER Entity → Lab Dict ─────────────────────────────────────────────────
    def _build_lab_dict(self, entities: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        Converts NER entity list → {canonical_feature_name: float_value}.
        Only LAB_PARAMETER entities with a numeric value are included.
        """
        lab_dict: Dict[str, float] = {}
        for ent in entities:
            if ent.get("entity_type") == "LAB_PARAMETER" and ent.get("numeric_value") is not None:
                raw_name = ent.get("parameter_name", "")
                canonical = PARAM_ALIASES.get(raw_name, raw_name)
                try:
                    lab_dict[canonical] = float(ent["numeric_value"])
                except (ValueError, TypeError):
                    pass
        return lab_dict

    # ── Dengue screening trigger logic ────────────────────────────────────────
    def _should_run_dengue(self, lab_dict: Dict[str, float], text: str) -> bool:
        """
        Always returns True for dengue-only service.
        Logs the trigger reason for audit / traceability.
        """
        dengue_markers = ["NS1 Antigen", "Dengue IgM", "Hematocrit"]
        if any(m in lab_dict for m in dengue_markers):
            logger.debug("Dengue triggered: dengue-specific marker present")
            return True
        if lab_dict.get("Platelet Count", 999999) < 100_000:
            logger.debug("Dengue triggered: low platelet count (<100,000)")
            return True
        if DENGUE_TEXT_PATTERNS.search(text):
            logger.debug("Dengue triggered: keyword match in report text")
            return True
        # Always screen — this is a dengue-only service
        return True

    # ── Platelet trend assessment ─────────────────────────────────────────────
    def _assess_platelet_trend(
        self,
        current_plt: Optional[float],
        previous_reports: Optional[List[Dict]] = None,
    ) -> Optional[str]:
        """
        Assess platelet trend from previous reports if available.
        Returns: RAPID_DECLINE | DECLINING | STABLE | RECOVERING | None
        """
        if current_plt is None or not previous_reports:
            return None

        plt_history = [
            r.get("Platelet Count")
            for r in previous_reports
            if r.get("Platelet Count") is not None
        ]
        if not plt_history:
            return None

        last = plt_history[-1]
        if last == 0:
            return None
        drop_pct = (last - current_plt) / last * 100

        if drop_pct > 40:
            return "RAPID_DECLINE"
        if drop_pct > 20:
            return "DECLINING"
        if drop_pct < -10:
            return "RECOVERING"
        return "STABLE"

    # ── Malaria species hint from report text ─────────────────────────────────
    @staticmethod
    def _malaria_species_hint(text: str) -> Optional[str]:
        lowered = (text or "").lower()
        for species in ("falciparum", "vivax", "malariae", "ovale"):
            if species in lowered:
                return species
        return None

    # ── Canonical (SI-normalised) lab dict ────────────────────────────────────
    def _build_canonical_lab(self, entities: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Alias -> unit conversion -> plausibility bounds, the same path the offline
        build uses, so a head is scored on the same scale it was trained on.

        Deliberately separate from `_build_lab_dict`: DengueNet and MalariaNet are
        trained on per-cumm counts and impute their own gaps, so rescaling them here
        would move every cached feature position by three orders of magnitude.
        """
        from app.ml import features as F

        lab: Dict[str, Any] = dict(F.canonicalize(entities))
        numeric = {k: v for k, v in lab.items() if isinstance(v, (int, float))}
        kept = F.filter_lab(numeric).kept
        for name, value in lab.items():
            if isinstance(value, (int, float)) and name not in kept:
                lab[name] = None
                logger.info("canonicalize: %s=%s dropped (outside hard bounds)", name, value)
        return lab

    def _labs(self, entities: List[Dict[str, Any]], extracted_text: str = "",
              demographics: Optional[Dict[str, Any]] = None) -> tuple:
        """(legacy dict for the pre-registry models, canonical dict for the heads,
        demographics read from the header block).

        Demographics go into the canonical dict only: the dengue/malaria feature
        vectors are positional and cached, and the golden test pins what
        `_build_lab_dict` returns.
        """
        legacy = self._build_lab_dict(entities)
        hint = self._malaria_species_hint(extracted_text)
        if hint:
            legacy["_species_hint"] = hint
        canonical = self._build_canonical_lab(entities)
        merged = extract_demographics(extracted_text)
        # A caller that knows the patient (the report detail endpoint) outranks whatever
        # the header block said, and the text wins over nothing.
        merged.update({k: v for k, v in (demographics or {}).items() if v is not None})
        for name, value in merged.items():
            canonical.setdefault(name, value)
        return legacy, canonical, merged

    # ── Registry-driven inference ─────────────────────────────────────────────
    def run_all(
        self,
        entities: List[Dict[str, Any]],
        extracted_text: str = "",
        previous_reports: Optional[List[Dict]] = None,
        labs: Optional[tuple] = None,
        demographics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """The v2 envelope: one scored block per enabled model plus the roll-up.

        Every registered key appears. A head that is enabled but whose artifact is missing,
        and a head the operator left out of `ML_ENABLED_MODELS`, both report `disabled` —
        absent from the response is not the same as visibly off, and the card grid orders a
        disabled card last rather than having nothing to order. A panel too thin for a head's
        declared inputs reports `insufficient_data` and emits no probability.

        The `MoERouter` owns the pass: it decides which experts the panel can feed (`moe.routing`,
        `moe.skipped_experts`), scores every eligible one, and collects what confirmed into
        `moe.confirmed_conditions` so a co-detection survives alongside the single-level roll-up.
        Each model block carries its own `routing` and `confirmation` sub-blocks.
        """
        from app.ml import registry
        from app.ml.moe_router import MoERouter
        from app.ml.rollup import rollup as build_rollup

        legacy_lab, canonical_lab, demographics = (
            labs if labs is not None else self._labs(entities, extracted_text, demographics))
        enabled = registry.enabled_models()

        router = MoERouter()
        plan = router.route((legacy_lab, canonical_lab), extracted_text)
        logger.info("run_all: %d legacy / %d canonical features, demographics=%s; models=%s "
                    "(active=%s, skipped=%d, disabled=%d)",
                    len(legacy_lab), len(canonical_lab), demographics or "none", ",".join(enabled),
                    ",".join(plan.active), len(plan.skipped), len(plan.disabled))

        models, confirmations = router.confirm((legacy_lab, canonical_lab), plan)
        for key in plan.errored:
            logger.warning("model '%s' raised during predict: %s", key,
                           models[key].get("reason"))
        # A head the panel was too thin for keeps its own abstention block (`insufficient_data`
        # with the analytes it wanted), which is a different fact from a head that never ran.
        for key, block in plan.blocks.items():
            models.setdefault(key, block)
        for key in set(registry.known_models()) | set(plan.disabled):
            models.setdefault(key, registry.disabled_block(key))
        for key, block in models.items():
            if key in plan.routing:
                block.setdefault("routing", plan.routing[key])
            if key in confirmations:
                block.setdefault("confirmation", confirmations[key])
        # Validation gate + activation policy (plan §4.5/§4.6): gate-failed heads
        # report visibly disabled; shadow/advisory heads still score (logged for
        # evaluation) but are excluded from the clinical roll-up drivers.
        from app.ml.validation import activation_policy as _policy
        _clinical = dict(models)
        for key, block in list(models.items()):
            gate = registry.gate_status(key)
            pol = gate.get("policy") or _policy(key)
            block["activation_policy"] = pol
            block["gate_status"] = gate.get("status")
            if gate.get("reason"):
                block["gate_reason"] = gate["reason"]
            if gate.get("status") == "disabled" and block.get("status") == "ok":
                block["status"] = "disabled"
                block["reason"] = gate.get("reason")
            if pol.get("mode") in ("shadow", "advisory", "disabled") or pol.get("advisory_only"):
                _clinical[key] = {**block, "status": "disabled"}
        rollup_block = build_rollup(_clinical)
        return {
            "schema_version": SCHEMA_VERSION,
            "models": models,
            "rollup": rollup_block,
            "moe": router.aggregate(models, confirmations, plan, rollup_block),
            "demographics": demographics,
        }

    # ── Main inference entry point ────────────────────────────────────────────
    def run_inference(
        self,
        entities: List[Dict[str, Any]],
        extracted_text: str = "",
        previous_reports: Optional[List[Dict]] = None,
        demographics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        v2 envelope plus every pre-registry top-level key, from one inference pass.

        `dengue` and `malaria` are the untouched legacy result dictionaries, because
        the cached insights blob, the model-info routers and the current frontend all
        read them. `combined_grade` survives as a deprecated alias over those two
        WHO-grade heads only; `rollup.triage_level` is the field new code should read.

        Parameters
        ----------
        entities : list
            NER entity list from pipeline_worker (entity_type, parameter_name, numeric_value).
        extracted_text : str
            Raw OCR text — keyword screening trigger and malaria species hint.
        previous_reports : list, optional
            Previous lab_dict snapshots, for the platelet trend annotation.
        demographics : dict, optional
            Known patient age/sex, for the guideline heads that need them.
        """
        labs = self._labs(entities, extracted_text, demographics)
        legacy_lab = labs[0]
        v2 = self.run_all(entities, extracted_text, previous_reports, labs=labs)
        models = v2["models"]
        rollup = v2["rollup"]
        moe = v2["moe"]
        dengue_block = models.get("dengue") or {}
        malaria_block = models.get("malaria") or {}
        dengue_result = dengue_block.get("legacy")
        malaria_result = malaria_block.get("legacy")

        result: Dict[str, Any] = {
            "schema_version": v2["schema_version"],
            "models": models,
            "rollup": rollup,
            # The MoE pass, mirrored at the top level so a reader that only walks the flat legacy
            # keys still sees every condition this panel confirmed. `overall_risk` below stays the
            # dengue-only string it has always been; `overall_risk_summary` is the co-detection
            # sentence, and it is the field new code should read.
            "moe": moe,
            "confirmed_conditions": moe["confirmed_conditions"],
            "overall_risk_summary": moe["overall_risk_summary"],
            "demographics": v2["demographics"],
            "disease_screened": "Dengue Fever + Malaria",
            # A head the operator disabled is registered and visible in `models`, but it never
            # looked at this panel, so it does not belong in the list of things screened.
            "screened_models": sorted(k for k, b in models.items() if b.get("status") != "disabled"),
            "dengue": dengue_result,
            "malaria": malaria_result,
            "overall_risk": "None Detected",
            "critical_flags": [],
            "platelet_trend": None,
            "model_version": "DengueNet v5 (Calibrated Dual-Expert Penta-Ensemble)",
            "active_expert": None,
            "clinical_ratios": {},
            "extracted_biomarkers": {},
            "predicted_grade": 0,
            "severity_label": "No Dengue Detected",
            "severity_color": "#10B981",
            "confidence": 0.0,
            "shap_explanations": [],
            "panic_alerts": [],
            "malaria_grade": 0,
            "malaria_severity_label": "No Malaria",
            "malaria_confidence": 0.0,
            "malaria_detection_probability": 0.0,
            "malaria_screening_state": "negative",
            "malaria_screening_equivocal": False,
            "malaria_reduced_cbc": False,
            "malaria_input_completeness": {},
            "malaria_shap_explanations": [],
            "malaria_flags": [],
        }

        # ── Dengue legacy keys, unchanged from the pre-registry service ─────────
        if dengue_block.get("status") == "error":
            result["dengue"] = {"error": dengue_block.get("reason")}
            result["overall_risk"] = "Error — inference failed"
        elif dengue_result:
            result["active_expert"] = dengue_result.get("active_expert")
            result["clinical_ratios"] = dengue_result.get("clinical_ratios", {})
            result["extracted_biomarkers"] = dengue_result.get("extracted_biomarkers", {})
            result["predicted_grade"] = dengue_result.get("predicted_grade", 0)
            result["severity_label"] = dengue_result.get("severity_label", "No Dengue Detected")
            result["severity_color"] = dengue_result.get("severity_color", "#10B981")
            result["confidence"] = dengue_result.get("confidence", 0.0)
            result["shap_explanations"] = dengue_result.get("shap_explanations", [])
            result["panic_alerts"] = dengue_result.get("panic_alerts", [])

            grade = dengue_result["predicted_grade"]
            risk_map = {
                0: "No Dengue Detected",
                1: "Low Risk — Dengue Without Warning Signs",
                2: "Moderate Risk — Dengue With Warning Signs",
                3: "HIGH RISK — Severe Dengue / DSS",
            }
            result["overall_risk"] = risk_map.get(grade, "Unknown")
            if grade >= 2:
                result["critical_flags"].append(
                    f"🦟 {dengue_result['severity_label']} detected "
                    f"(confidence: {dengue_result['confidence']}%)"
                )
            result["critical_flags"].extend(dengue_result.get("panic_alerts", []))

        result["platelet_trend"] = self._assess_platelet_trend(
            legacy_lab.get("Platelet Count"), previous_reports
        )

        # ── Malaria legacy keys ────────────────────────────────────────────────
        if malaria_block.get("status") == "error":
            result["malaria"] = {"error": malaria_block.get("reason")}
        elif malaria_result:
            result["malaria_grade"] = malaria_result.get("predicted_grade", 0)
            result["malaria_severity_label"] = malaria_result.get("severity_label", "No Malaria")
            result["malaria_confidence"] = malaria_result.get("confidence", 0.0)
            result["malaria_detection_probability"] = malaria_result.get("detection_probability", 0.0)
            result["malaria_screening_state"] = malaria_result.get("screening_state", "negative")
            result["malaria_screening_equivocal"] = malaria_result.get("screening_equivocal", False)
            result["malaria_reduced_cbc"] = malaria_result.get("reduced_cbc", False)
            result["malaria_input_completeness"] = malaria_result.get("input_completeness", {})
            result["malaria_shap_explanations"] = malaria_result.get("shap_explanations", [])
            result["malaria_flags"] = malaria_result.get("clinical_flags", [])

            malaria_grade = malaria_result.get("predicted_grade", 0)
            if malaria_grade >= 2:
                result["critical_flags"].append(
                    f"🦟 {malaria_result.get('severity_label')} detected "
                    f"(confidence: {malaria_result.get('confidence')}%)"
                )
            result["critical_flags"].extend(malaria_result.get("who_severe_criteria_met", []))

            dengue_grade = result.get("predicted_grade", 0) or 0
            combined_grade = max(dengue_grade, malaria_grade)
            combined_map = {
                0: "No Dengue or Malaria Detected",
                1: "Low Risk — Dengue or Uncomplicated Malaria",
                2: "Moderate Risk — Warning Signs Present",
                3: "HIGH RISK — Severe Dengue or Severe Malaria",
            }
            if combined_grade > 0:
                result["overall_risk"] = combined_map[combined_grade]

        result["combined_grade"] = max(result.get("predicted_grade", 0) or 0,
                                       result.get("malaria_grade", 0) or 0)
        result["combined_grade_note"] = (
            "Deprecated: max() over the two WHO 0-3 grades. The lab-panel heads are not on "
            "that scale; read rollup.triage_level instead."
        )
        return result

    # ── Model info endpoint helper ─────────────────────────────────────────────
    def get_model_info(self) -> Dict[str, Any]:
        """Return model metadata for the /api/dengue/model-info endpoint."""
        return self.clf.get_model_info()

    def get_malaria_model_info(self) -> Dict[str, Any]:
        """Return MalariaNet metadata for the malaria model-info endpoint."""
        return self.malaria_clf.get_model_info()


# ── Singleton instance (loaded once at startup) ────────────────────────────────
dengue_service = DengueService()

# ── Backward compatibility alias (old imports still work) ─────────────────────
disease_ml_service = dengue_service

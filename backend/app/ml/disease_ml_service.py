"""
Dengue + Malaria ML Inference Service
=====================================
Runs DengueNet v5 and MalariaNet v2.2 on the same NER lab extraction.

Plugs into the existing pipeline_worker.py after NER extraction.

Usage:
    from app.ml.disease_ml_service import disease_ml_service
    result = disease_ml_service.run_inference(entities, extracted_text)

The top-level result keeps the original dengue fields for backwards
compatibility and adds a ``malaria`` sub-object with its own grade,
probability, WHO criteria and SHAP explanations.
"""

import re
import logging
from typing import Dict, Any, List, Optional

from app.ml.dengue_model import dengue_classifier, DENGUE_FEATURES
from app.ml.malaria_model import malaria_classifier

logger = logging.getLogger(__name__)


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


class DengueService:
    """
    Dengue + Malaria ML inference service.
    Extracts lab values from NER entities, normalizes parameter names, runs
    DengueNet v5 and MalariaNet v2.2, and returns structured results.
    """

    def __init__(self):
        self.clf = dengue_classifier
        self.malaria_clf = malaria_classifier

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

    # ── Main inference entry point ────────────────────────────────────────────
    def run_inference(
        self,
        entities: List[Dict[str, Any]],
        extracted_text: str = "",
        previous_reports: Optional[List[Dict]] = None,
    ) -> Dict[str, Any]:
        """
        Main Dengue ML inference entry point.

        Parameters
        ----------
        entities : list
            NER entity list from pipeline_worker (entity_type, parameter_name, numeric_value).
        extracted_text : str
            Raw OCR text — used for keyword-based dengue screening trigger.
        previous_reports : list, optional
            List of previous lab_dict snapshots for platelet trend analysis.

        Returns
        -------
        dict with keys:
            disease_screened, dengue, overall_risk,
            critical_flags, platelet_trend, model_version
        """
        lab_dict = self._build_lab_dict(entities)
        logger.info(f"DengueService: lab_dict extracted — {len(lab_dict)} parameters")

        result: Dict[str, Any] = {
            "disease_screened": "Dengue Fever + Malaria",
            "dengue": None,
            "malaria": None,
            "overall_risk": "None Detected",
            "critical_flags": [],
            "platelet_trend": None,
            "model_version": "DengueNet v5 (Calibrated Dual-Expert Penta-Ensemble)",
            "active_expert": None,
            "clinical_ratios": {},
            "extracted_biomarkers": {},
            "predicted_grade": 0,
            "severity_label": "No Dengue Detected",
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

        # ── Run Dengue inference ───────────────────────────────────────────────
        try:
            dengue_result = self.clf.predict(lab_dict)
            result["dengue"] = dengue_result
            result["active_expert"] = dengue_result.get("active_expert")
            result["clinical_ratios"] = dengue_result.get("clinical_ratios", {})
            result["extracted_biomarkers"] = dengue_result.get("extracted_biomarkers", {})
            result["predicted_grade"] = dengue_result.get("predicted_grade", 0)
            result["severity_label"] = dengue_result.get("severity_label", "No Dengue Detected")
            result["severity_color"] = dengue_result.get("severity_color", "#10B981")
            result["confidence"] = dengue_result.get("confidence", 0.0)
            result["shap_explanations"] = dengue_result.get("shap_explanations", [])
            result["panic_alerts"] = dengue_result.get("panic_alerts", [])

            # ── Overall risk label ─────────────────────────────────────────────
            grade = dengue_result["predicted_grade"]
            risk_map = {
                0: "No Dengue Detected",
                1: "Low Risk — Dengue Without Warning Signs",
                2: "Moderate Risk — Dengue With Warning Signs",
                3: "HIGH RISK — Severe Dengue / DSS",
            }
            result["overall_risk"] = risk_map.get(grade, "Unknown")

            # ── Critical flags ─────────────────────────────────────────────────
            if grade >= 2:
                result["critical_flags"].append(
                    f"🦟 {dengue_result['severity_label']} detected "
                    f"(confidence: {dengue_result['confidence']}%)"
                )
            # Append panic alerts
            for alert in dengue_result.get("panic_alerts", []):
                result["critical_flags"].append(alert)

            # ── Platelet trend ─────────────────────────────────────────────────
            current_plt = lab_dict.get("Platelet Count")
            result["platelet_trend"] = self._assess_platelet_trend(
                current_plt, previous_reports
            )

        except Exception as e:
            logger.error(f"DengueService inference error: {e}")
            result["dengue"] = {"error": str(e)}
            result["overall_risk"] = "Error — inference failed"

        # ── Run MalariaNet v2.2 inference ─────────────────────────────────────
        try:
            malaria_result = self.malaria_clf.predict(
                lab_dict,
                species_hint=self._malaria_species_hint(extracted_text),
            )
            result["malaria"] = malaria_result
            result["malaria_grade"] = malaria_result.get("predicted_grade", 0)
            result["malaria_severity_label"] = malaria_result.get(
                "severity_label", "No Malaria"
            )
            result["malaria_confidence"] = malaria_result.get("confidence", 0.0)
            result["malaria_detection_probability"] = malaria_result.get(
                "detection_probability", 0.0
            )
            result["malaria_screening_state"] = malaria_result.get(
                "screening_state", "negative"
            )
            result["malaria_screening_equivocal"] = malaria_result.get(
                "screening_equivocal", False
            )
            result["malaria_reduced_cbc"] = malaria_result.get("reduced_cbc", False)
            result["malaria_input_completeness"] = malaria_result.get(
                "input_completeness", {}
            )
            result["malaria_shap_explanations"] = malaria_result.get(
                "shap_explanations", []
            )
            result["malaria_flags"] = malaria_result.get("clinical_flags", [])

            malaria_grade = malaria_result.get("predicted_grade", 0)
            if malaria_grade >= 2:
                result["critical_flags"].append(
                    f"🦟 {malaria_result.get('severity_label')} detected "
                    f"(confidence: {malaria_result.get('confidence')}%)"
                )
            for flag in malaria_result.get("who_severe_criteria_met", []):
                result["critical_flags"].append(flag)

            # Overall risk is the more urgent of the two diseases.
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
        except Exception as e:
            logger.error(f"MalariaService inference error: {e}")
            result["malaria"] = {"error": str(e)}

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

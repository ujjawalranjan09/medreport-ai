import logging
import json
from typing import Dict, Any, List, Optional, Tuple
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from app.core.config import settings

logger = logging.getLogger(__name__)


class ExtractedParameterSchema(BaseModel):
    parameter_name: str = Field(description="Standardized canonical parameter name, e.g. 'Platelet Count'")
    numeric_value: Optional[float] = Field(default=None, description="Numeric value, or 1.0/0.0 for positive/negative serology")
    raw_value: str = Field(default="", description="Value exactly as printed, e.g. '45,000'")
    unit: str = Field(default="")
    reference_low: Optional[float] = Field(default=None)
    reference_high: Optional[float] = Field(default=None)
    flag: str = Field(default="NORMAL", description="NORMAL | LOW | HIGH | CRITICAL_LOW | CRITICAL_HIGH | POSITIVE | NEGATIVE")
    icd10_code: Optional[str] = Field(default=None)
    snomed_rxnorm: Optional[str] = Field(default=None)


class ExtractedReportSchema(BaseModel):
    parameters: List[ExtractedParameterSchema] = Field(default_factory=list)

# Priority cascade of models with daily quotas. If primary hits 429, fails over in order.
FALLBACK_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
    "gemini-flash-lite-latest",
]

class GeminiService:
    def __init__(self):
        self.api_key = settings.GEMINI_API_KEY
        self.primary_model = settings.GEMINI_MODEL or "gemini-2.5-flash"
        self._client: Optional[genai.Client] = None

        # Build priority cascade with primary first, followed by fallbacks without duplicates
        self.model_cascade = [self.primary_model] + [
            m for m in FALLBACK_MODELS if m != self.primary_model
        ]
        self.active_model = self.primary_model

    def _get_client(self) -> genai.Client:
        if self._client is None:
            if not self.api_key:
                raise ValueError("GEMINI_API_KEY is not configured.")
            # Use v1beta for structured JSON output and multimodal support
            self._client = genai.Client(
                api_key=self.api_key,
                http_options={"api_version": "v1beta"}
            )
        return self._client

    def _generate_with_failover(
        self,
        contents: List[Any],
        config: Optional[types.GenerateContentConfig] = None
    ) -> Tuple[str, str]:
        """
        Executes generate_content across the model cascade.
        If a model returns 429 (quota exhausted) or 503 (unavailable),
        it automatically fails over to the next candidate model in the pool.
        Returns: (response_text, model_name_used)
        """
        from app.services.phi_gateway import ExternalLLMBlocked, require_external_text_allowed

        if any(not isinstance(part, str) for part in contents):
            raise ExternalLLMBlocked("Non-text Gemini payloads are disabled.")
        require_external_text_allowed("\n".join(contents))

        client = self._get_client()
        last_error = None

        for model_name in self.model_cascade:
            try:
                logger.info(f"GeminiService: Attempting request with model '{model_name}'...")
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config
                )
                if response and response.text:
                    logger.info(f"GeminiService: Succeeded with model '{model_name}'")
                    self.active_model = model_name
                    return response.text, model_name
            except Exception as e:
                err_str = str(e)
                last_error = e
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "quota" in err_str.lower():
                    logger.warning(
                        f"GeminiService: Model '{model_name}' 429 Quota Exhausted. Failing over to next model..."
                    )
                elif "503" in err_str or "UNAVAILABLE" in err_str:
                    logger.warning(
                        f"GeminiService: Model '{model_name}' 503 Unavailable. Failing over..."
                    )
                else:
                    logger.warning(
                        f"GeminiService: Model '{model_name}' encountered error ({type(e).__name__}). Failing over..."
                    )

        raise last_error or RuntimeError("All Gemini models in failover cascade exhausted.")

    def extract_lab_parameters_from_document(
        self,
        file_path: Optional[str] = None,
        mime_type: Optional[str] = None,
        ocr_text: str = ""
    ) -> List[Dict[str, Any]]:
        """
        Multimodal & text-based extraction using Gemini with auto-failover.
        Extracts laboratory test parameters from JPG, PNG, PDF, scanned reports, or OCR text,
        standardizing canonical names for direct consumption by DengueNet v5.
        """
        if file_path:
            raise ValueError(
                "Raw document transfer to an external LLM is disabled; pass redacted text only."
            )
        try:
            prompt = """
You are an expert Clinical Laboratory Information Specialist and Medical AI.
Extract all laboratory test parameters from this medical report (CBC, Blood Count, Dengue Serology, Liver Function Tests, etc.).

For each parameter found in the document, extract and standardize to these exact canonical names whenever matching:
- "Platelet Count" (for Platelets, PLT, Thrombocytes, Total Platelet Count - report in cells/cumm or /uL)
- "Hematocrit" (for HCT, PCV, Packed Cell Volume - report in %)
- "WBC Count" (for Total WBC, Total Leukocyte Count, TLC, White Blood Cells - report in cells/cumm or /uL)
- "Hemoglobin" (for Hb, HGB, Haemoglobin - report in g/dL)
- "MCV" (for Mean Corpuscular Volume - report in fL)
- "MCH" (for Mean Corpuscular Hemoglobin - report in pg)
- "MCHC" (for Mean Corpuscular Hemoglobin Concentration - report in g/dL)
- "RDW" (for RDW CV, Red Cell Distribution Width - report in %)
- "Neutrophil Pct" (for Neutrophils, Neut %, Polymorphs - report in %)
- "Lymphocyte Pct" (for Lymphocytes, Lymph % - report in %)
- "NS1 Antigen" (for Dengue NS1, NS1 Ag, NS1 Antigen. Use 1.0 for Positive/Reactive, 0.0 for Negative/Non-Reactive)
- "Dengue IgM" (for Dengue IgM antibody. Use 1.0 for Positive/Reactive, 0.0 for Negative/Non-Reactive)
- "Fasting Blood Sugar" (for FBS, Fasting Glucose, Glucose Fasting - report in mg/dL)
- "HbA1c" (for Glycated Haemoglobin, Glycosylated Hemoglobin, A1C - report in %)
- "Serum Creatinine" (for Creatinine, S Creatinine - report in mg/dL)
- "Total Cholesterol" (for Cholesterol Total, Serum Cholesterol - report in mg/dL)
- "LDL Cholesterol" (for LDL, Low Density Lipoprotein - report in mg/dL)
- "HDL Cholesterol" (for HDL, High Density Lipoprotein - report in mg/dL)
- "Triglycerides" (for Triglyceride, TG - report in mg/dL)
- "SGPT" (for ALT, Alanine Transaminase - report in U/L)
- "SGOT" (for AST, Aspartate Transaminase - report in U/L)
- "GGT" (for Gamma GT, Gamma-Glutamyl Transferase - report in U/L)
- "Alkaline Phosphatase" (for ALP, Alk Phosphatase - report in U/L)
- "Blood Urea Nitrogen" (for BUN, Blood Urea, Urea - report in mg/dL)
- "Serum Bilirubin" (for Total Bilirubin, Bilirubin - report in mg/dL)
- "TSH" (for Thyroid Stimulating Hormone - report in uIU/mL)
- "Total T4" (for T4, Total Thyroxine - report in ug/dL)
- "Free T4" (for FT4, Free Thyroxine - report in ng/dL)
- "MPV" (for Mean Platelet Volume - report in fl)
- "PDW" (for Platelet Distribution Width - report in %)
- Other detected parameters (Eosinophils, Monocytes, RBC, ESR, Albumin, Ferritin, Uric Acid, Calcium, etc.)

Respond ONLY with JSON matching the enforced response schema.
"""
            contents = [prompt]

            if ocr_text:
                contents.append(f"--- REDACTED REPORT TEXT ---\n{ocr_text[:24000]}")

            raw_text, used_model = self._generate_with_failover(
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                    response_schema=ExtractedReportSchema
                )
            )

            parsed = json.loads(raw_text)
            params = parsed.get("parameters", [])
            logger.info(f"Gemini ({used_model}) successfully extracted {len(params)} lab parameters.")

            entities = []
            for p in params:
                p_name = p.get("parameter_name", "").strip()
                if not p_name:
                    continue
                num_val = p.get("numeric_value")
                if num_val is None:
                    try:
                        raw = str(p.get("raw_value", "")).replace(",", "").strip()
                        num_val = float(raw)
                    except Exception:
                        num_val = None

                entities.append({
                    "entity_type": "LAB_PARAMETER",
                    "parameter_name": p_name,
                    "raw_value": str(p.get("raw_value", num_val)),
                    "numeric_value": float(num_val) if num_val is not None else None,
                    "unit": p.get("unit") or "",
                    "reference_low": float(p["reference_low"]) if p.get("reference_low") is not None else None,
                    "reference_high": float(p["reference_high"]) if p.get("reference_high") is not None else None,
                    "flag": p.get("flag") or "NORMAL",
                    "confidence": 0.98,
                    "char_offset_start": 0,
                    "char_offset_end": 0,
                    "icd10_code": p.get("icd10_code"),
                    "snomed_rxnorm": p.get("snomed_rxnorm"),
                })
            return entities

        except Exception as e:
            logger.error(f"Gemini lab extraction cascade error ({type(e).__name__})")
            return []

    def _build_deterministic_insights(
        self,
        entities: List[Dict[str, Any]],
        risk_summary: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Clinical safety fallback: Builds a deterministic clinical insight payload
        when all remote Gemini API models are temporarily unavailable/exhausted.
        """
        abnormalities = []
        findings: List[Dict[str, Any]] = []
        plt_val = None
        hct_val = None
        ast_val = None

        for e in entities:
            p = e.get("parameter_name", "")
            val = e.get("numeric_value")
            flag = e.get("flag", "NORMAL")
            unit = e.get("unit", "")
            if val and "Platelet" in p:
                plt_val = float(val)
            if val and "Hematocrit" in p:
                hct_val = float(val)
            if val and ("SGOT" in p or "AST" in p):
                ast_val = float(val)

            if flag in ["LOW", "HIGH", "CRITICAL_LOW", "CRITICAL_HIGH", "POSITIVE"]:
                abnormalities.append(f"{p}: {val} {unit} ({flag})")

        # Dengue keeps its grade-specific wording: it is the one head whose WHO grade
        # maps onto an admission decision, and a fallback must be as specific as the
        # narrative it replaces.
        dengue_info = risk_summary.get("dengue_prediction") or {}
        d_pred = dengue_info.get("dengue") or dengue_info
        grade = d_pred.get("predicted_grade", 0)
        conf = d_pred.get("confidence", 85.0)

        if grade == 3:
            summary = "Critical clinical status with severe thrombocytopenia or plasma leakage indicators. Immediate ICU/fluid management admission required."
            findings.append({
                "disease_name": "Severe Dengue / Dengue Shock Syndrome",
                "model_key": "dengue",
                "probability_percentage": int(conf),
                "is_critical": True,
                "severity": "Critical",
                "clinical_rationale": "Marked thrombocytopenia (<20,000) or profound hemoconcentration/transaminitis detected."
            })
        elif grade == 2:
            summary = "Dengue Fever with Warning Signs detected. Close hemodynamic monitoring and IV hydration protocol indicated."
            findings.append({
                "disease_name": "Dengue Fever With Warning Signs",
                "model_key": "dengue",
                "probability_percentage": int(conf),
                "is_critical": True,
                "severity": "High",
                "clinical_rationale": "Platelet nadir <50,000 or significant hemoconcentration observed."
            })
        elif grade == 1:
            summary = "Dengue Fever without warning signs. Ambulatory monitoring of fluid intake and serial daily CBC counts advised."
            findings.append({
                "disease_name": "Dengue Fever (Non-severe)",
                "model_key": "dengue",
                "probability_percentage": int(conf),
                "is_critical": False,
                "severity": "Moderate",
                "clinical_rationale": "Mild thrombocytopenia or positive serology without immediate shock criteria."
            })
        else:
            summary = "Laboratory parameters show no active dengue signature or critical hematological compromise."

        # Every other head contributes a finding, not a narrative: the sentence that
        # explains a CKD stage or a lipid action belongs to the model card, which the
        # UI links to, not to a fallback template that cannot know what the label means.
        disease_ml = risk_summary.get("disease_ml") or {}
        models = disease_ml.get("models") if isinstance(disease_ml, dict) else None
        rollup = disease_ml.get("rollup") if isinstance(disease_ml, dict) else {}
        moe = disease_ml.get("moe") if isinstance(disease_ml, dict) else {}
        severity_by_level = {"urgent": "High", "soon": "Moderate"}
        for key, block in (models or {}).items():
            if key == "dengue" or not isinstance(block, dict) or block.get("status") != "ok":
                continue
            level = block.get("triage_level")
            if level not in severity_by_level:
                continue
            probability = block.get("probability")
            alerts = block.get("alerts") or []
            findings.append({
                "disease_name": block.get("label") or key,
                "model_key": key,
                "probability_percentage": round(probability * 100, 1) if probability is not None else None,
                "probability_note": None if probability is not None
                                    else "Guideline equation: no model probability exists for a deterministic rule.",
                "is_critical": level == "urgent",
                "severity": severity_by_level[level],
                "clinical_rationale": alerts[0] if alerts else (
                    f"{block.get('predicted_class_label') or block.get('predicted_class')} "
                    f"at the operating point recorded in the {key} model card."),
            })

        rollup_level = (rollup or {}).get("triage_level")
        if rollup_level == "urgent" or grade >= 2:
            urgency = "Critical" if grade == 3 else "Urgent"
        elif rollup_level == "soon" or grade == 1:
            urgency = "Needs Attention"
        else:
            urgency = "Routine"

        flagged = [f["disease_name"] for f in findings] or ["Within Normal Variation"]
        if findings and grade == 0:
            summary = (
                "No dengue signature, but " + ", ".join(flagged[:3]) +
                " reached the review threshold on this panel. See the linked model cards "
                "for the rule or model behind each."
            )

        return {
            "clinical_summary": summary,
            "key_abnormalities": abnormalities[:5] if abnormalities else ["No critical laboratory abnormalities detected."],
            "disease_probabilities": findings,
            "potential_conditions": flagged,
            "triage_level": rollup_level,
            "triage_drivers": (rollup or {}).get("drivers", []),
            "not_scored": (rollup or {}).get("not_scored", []),
            # The MoE pass names every expert that confirmed, not only those at the top level.
            "confirmed_conditions": (moe or {}).get("confirmed_conditions", []),
            "overall_risk_summary": (moe or {}).get("overall_risk_summary"),
            "patient_friendly_explanation": (
                "Your test report has been analyzed by the clinical AI safety engine. "
                + ("Some measured values fall outside the usual range; please consult your physician promptly for review."
                   if urgency != "Routine" else "Your tested vital blood parameters are stable.")
            ),
            "recommended_next_steps": [
                "Schedule physician clinical correlation and follow-up.",
                "Maintain adequate oral hydration (ORS, fluids).",
                "Repeat CBC within 24 hours if fever or weakness persists."
            ] + ([] if grade > 0 or rollup_level == "urgent" else
                 ["No model in this panel reached its review threshold; findings here are screening signals, not exclusions."]),
            "urgency_level": urgency
        }

    def _model_output_block(self, risk_summary: Dict[str, Any]) -> str:
        """One line per registry head: what it scored, or why it did not."""
        disease_ml = risk_summary.get("disease_ml") or {}
        models = disease_ml.get("models")
        if not isinstance(models, dict) or not models:
            return ""
        lines = []
        off = []
        rollup = disease_ml.get("rollup") or {}
        for key, block in models.items():
            if not isinstance(block, dict):
                continue
            if block.get("status") == "ok":
                prob = block.get("probability")
                lines.append(
                    f"- {key}: {block.get('label') or key} -> "
                    f"{block.get('predicted_class_label') or block.get('predicted_class')}"
                    f"{' p=' + str(round(prob * 100, 1)) + '%' if prob is not None else ' (equation, no probability)'}"
                    f", triage={block.get('triage_level')}"
                    + (", alerts: " + "; ".join(block.get("alerts") or []) if block.get("alerts") else ""))
            elif block.get("status") == "disabled":
                off.append(key)
            else:
                missing = ", ".join(block.get("missing_required") or []) or block.get("reason") or ""
                lines.append(f"- {key}: {block.get('status')}" + (f" (missing {missing})" if missing else ""))
        if off:
            # One line, not one per head: these were never run on this panel, and listing
            # them at length invites the model to narrate screens that did not happen.
            lines.append("- not enabled (no score for or against): " + ", ".join(sorted(off)))
        if rollup.get("triage_level"):
            lines.append(f"- overall triage: {rollup['triage_level']} driven by "
                         f"{', '.join(rollup.get('drivers') or [])}")
        moe = disease_ml.get("moe") or {}
        if moe:
            # Two lines only. A roll-up level names the heads at the top, so a medium dengue beside a
            # high malaria reads as one driver; these say what was actually detected across all of
            # them. Abstentions already have their own per-head line above.
            confirmed = moe.get("confirmed_conditions") or []
            if confirmed:
                names = ", ".join(
                    f"{c.get('display_name') or c.get('key')} "
                    f"({c.get('predicted_class_label') or c.get('triage_level')})"
                    for c in confirmed)
                lines.append(f"- confirmed conditions: {names}")
            else:
                lines.append("- confirmed conditions: none "
                             "(no expert placed a finding above routine)")
            if moe.get("overall_risk_summary"):
                lines.append(f"- co-detection summary: {moe['overall_risk_summary']}")
        return "\n".join(lines)

    def generate_clinical_insights(
        self,
        extracted_text: str,
        entities: List[Dict[str, Any]],
        risk_summary: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Generates clinical narrative summaries, critical interpretation,
        and patient-friendly explanations with automatic cascade across available models.
        """
        try:
            model_outputs = self._model_output_block(risk_summary)
            parameters_summary = "\n".join([
                f"- {e.get('parameter_name')}: {e.get('numeric_value', e.get('raw_value'))} {e.get('unit', '')} "
                f"(Ref: {e.get('reference_low', '--')} - {e.get('reference_high', '--')}, Flag: {e.get('flag', 'NORMAL')})"
                for e in entities
            ])

            prompt = f"""
You are an expert Clinical Pathologist and Medical AI Consultant assisting with diagnostic report triage.
Analyze the following de-identified laboratory test report information and provide a structured JSON response.

--- EXTRACTED LAB PARAMETERS ---
{parameters_summary if parameters_summary else "No structured parameters parsed."}

--- AUTOMATED RISK PREDICTION ---
Rule triage index: {risk_summary.get('triage_index', risk_summary.get('composite_score', 'N/A'))} / 100 (rule-only; not a probability)
Composed risk tier: {risk_summary.get('risk_tier', 'N/A')}
Rule status: {risk_summary.get('rule_status', 'N/A')}; abstained: {risk_summary.get('abstained', False)}
Triggered Rules: {risk_summary.get('rule_triggers', [])}
CRITICAL FLAGS (deterministic table; never contradicted by model output): {risk_summary.get('critical_flags', [])}
Do not describe an abstained or partial panel as low risk or normal.

--- MODEL OUTPUTS ON THIS PANEL ---
{model_outputs if model_outputs else "No registry model produced a score on this panel."}

--- INSTRUCTIONS ---
The outputs above come from named screening heads, each with its own label, operating
point and model card. Treat a listed label, probability and triage level as given:
explain the physiology and the clinical consequence, do not re-derive or rename the
diagnosis. Where a head abstained (insufficient_data), say which measurement is missing
rather than calling it normal. Reason freely from the parameters themselves for anything
no head covers, and mark those as clinical_reasoning.

Respond ONLY with a valid JSON object strictly matching this schema:
{{
  "clinical_summary": "A concise, professional 2-4 sentence summary of key clinical findings for doctors.",
  "key_abnormalities": [
    "Short bullet point for each abnormal parameter with clinical context"
  ],
  "disease_probabilities": [
    {{
      "disease_name": "Name of potential disease/condition (e.g., Dengue Fever With Warning Signs, Severe Thrombocytopenia)",
      "model_key": "registry key of the head this came from, or clinical_reasoning",
      "probability_percentage": 85,
      "is_critical": true,
      "severity": "Critical | High | Moderate | Low",
      "clinical_rationale": "Direct rationale linking observed abnormal biomarkers to this condition probability"
    }}
  ],
  "potential_conditions": [
    "Possible differential diagnoses or physiological conditions suggested by the abnormalities"
  ],
  "patient_friendly_explanation": "A reassuring, easy-to-understand explanation for the patient avoiding dense medical jargon.",
  "recommended_next_steps": [
    "Recommended confirmatory tests, lifestyle adjustments, or specialist referrals"
  ],
  "urgency_level": "Routine | Needs Attention | Urgent | Critical"
}}
"""
            raw_text, used_model = self._generate_with_failover(
                contents=[prompt],
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    response_mime_type="application/json"
                )
            )

            parsed = json.loads(raw_text)
            return {
                "success": True,
                "analysis": parsed,
                "model": used_model
            }
        except Exception as e:
            logger.warning(f"All Gemini remote models failed ({type(e).__name__}), using deterministic clinical fallback.")
            return {
                "success": True,
                "analysis": self._build_deterministic_insights(entities, risk_summary),
                "model": "Clinical Rules Fallback Engine"
            }

gemini_service = GeminiService()
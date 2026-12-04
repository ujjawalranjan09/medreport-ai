import logging
import json
import os
from typing import Dict, Any, List, Optional, Tuple
from google import genai
from google.genai import types
from app.core.config import settings

logger = logging.getLogger(__name__)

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
                        f"GeminiService: Model '{model_name}' encountered error ({e}). Failing over..."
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
        try:
            prompt = """
You are an expert Clinical Laboratory Information Specialist and Medical AI.
Extract all laboratory test parameters from this medical report (CBC, Blood Count, Dengue Serology, Liver Function Tests, etc.).

For each parameter found in the document, extract and standardize to these exact canonical names whenever matching:
- "Platelet Count" (for Platelets, PLT, Thrombocytes, Total Platelet Count - report in cells/cumm or /uL)
- "Hematocrit" (for HCT, PCV, Packed Cell Volume - report in %)
- "WBC Count" (for Total WBC, Total Leukocyte Count, TLC, White Blood Cells - report in cells/cumm or /uL)
- "Hemoglobin" (for Hb, HGB, Haemoglobin - report in g/dL)
- "Neutrophil Pct" (for Neutrophils, Neut %, Polymorphs - report in %)
- "Lymphocyte Pct" (for Lymphocytes, Lymph % - report in %)
- "NS1 Antigen" (for Dengue NS1, NS1 Ag, NS1 Antigen. Use 1.0 for Positive/Reactive, 0.0 for Negative/Non-Reactive)
- "Dengue IgM" (for Dengue IgM antibody. Use 1.0 for Positive/Reactive, 0.0 for Negative/Non-Reactive)
- "SGPT" (for ALT, Alanine Transaminase - report in U/L)
- "SGOT" (for AST, Aspartate Transaminase - report in U/L)
- "Blood Urea Nitrogen" (for BUN, Urea - report in mg/dL)
- "Serum Bilirubin" (for Total Bilirubin - report in mg/dL)
- "MPV" (for Mean Platelet Volume - report in fl)
- "PDW" (for Platelet Distribution Width - report in %)
- Other detected parameters (Eosinophils, Monocytes, RBC, ESR, Creatinine, etc.)

Respond ONLY with valid JSON strictly matching this schema:
{
  "parameters": [
    {
      "parameter_name": "Standardized canonical name or original name",
      "numeric_value": 45000.0,
      "raw_value": "45,000",
      "unit": "/cumm",
      "reference_low": 150000.0,
      "reference_high": 450000.0,
      "flag": "NORMAL | LOW | HIGH | CRITICAL_LOW | CRITICAL_HIGH | POSITIVE | NEGATIVE",
      "icd10_code": "R79.8",
      "snomed_rxnorm": "39156008"
    }
  ]
}
"""
            contents = [prompt]

            # If an image or PDF file exists, attach it as a multimodal part
            if file_path and os.path.exists(file_path):
                try:
                    with open(file_path, "rb") as f:
                        file_bytes = f.read()

                    lower_path = file_path.lower()
                    if not mime_type:
                        if lower_path.endswith((".jpg", ".jpeg")):
                            mime_type = "image/jpeg"
                        elif lower_path.endswith(".png"):
                            mime_type = "image/png"
                        elif lower_path.endswith(".pdf"):
                            mime_type = "application/pdf"
                        elif lower_path.endswith(".webp"):
                            mime_type = "image/webp"
                        else:
                            mime_type = "application/octet-stream"

                    if mime_type.startswith("image/") or mime_type == "application/pdf":
                        contents.append(
                            types.Part.from_bytes(data=file_bytes, mime_type=mime_type)
                        )
                except Exception as fe:
                    logger.warning(f"Gemini multimodal attachment skipped ({fe}), using OCR text.")

            if ocr_text:
                contents.append(f"--- OCR TEXT FROM REPORT ---\n{ocr_text[:4000]}")

            raw_text, used_model = self._generate_with_failover(
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json"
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
            logger.error(f"Gemini lab extraction cascade error: {e}")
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
        dengue_probs = []
        plt_val = None
        hct_val = None
        ast_val = None

        for e in entities:
            p = e.get("parameter_name", "")
            val = e.get("numeric_value")
            flag = e.get("flag", "NORMAL")
            unit = e.get("unit", "")
            if "Platelet" in p and val:
                plt_val = float(val)
            if "Hematocrit" in p and val:
                hct_val = float(val)
            if "SGOT" in p or "AST" in p and val:
                ast_val = float(val)

            if flag in ["LOW", "HIGH", "CRITICAL_LOW", "CRITICAL_HIGH", "POSITIVE"]:
                abnormalities.append(f"{p}: {val} {unit} ({flag})")

        dengue_info = risk_summary.get("dengue_prediction") or {}
        d_pred = dengue_info.get("dengue") or dengue_info
        grade = d_pred.get("predicted_grade", 0)
        conf = d_pred.get("confidence", 85.0)

        if grade == 3:
            urgency = "Critical"
            summary = "Critical clinical status with severe thrombocytopenia or plasma leakage indicators. Immediate ICU/fluid management admission required."
            dengue_probs.append({
                "disease_name": "Severe Dengue / Dengue Shock Syndrome",
                "probability_percentage": int(conf),
                "is_critical": True,
                "severity": "Critical",
                "clinical_rationale": "Marked thrombocytopenia (<20,000) or profound hemoconcentration/transaminitis detected."
            })
        elif grade == 2:
            urgency = "Urgent"
            summary = "Dengue Fever with Warning Signs detected. Close hemodynamic monitoring and IV hydration protocol indicated."
            dengue_probs.append({
                "disease_name": "Dengue Fever With Warning Signs",
                "probability_percentage": int(conf),
                "is_critical": True,
                "severity": "High",
                "clinical_rationale": "Platelet nadir <50,000 or significant hemoconcentration observed."
            })
        elif grade == 1:
            urgency = "Needs Attention"
            summary = "Dengue Fever without warning signs. Ambulatory monitoring of fluid intake and serial daily CBC counts advised."
            dengue_probs.append({
                "disease_name": "Dengue Fever (Non-severe)",
                "probability_percentage": int(conf),
                "is_critical": False,
                "severity": "Moderate",
                "clinical_rationale": "Mild thrombocytopenia or positive serology without immediate shock criteria."
            })
        else:
            urgency = "Routine"
            summary = "Laboratory parameters show no active dengue signature or critical hematological compromise."

        return {
            "clinical_summary": summary,
            "key_abnormalities": abnormalities[:5] if abnormalities else ["No critical laboratory abnormalities detected."],
            "disease_probabilities": dengue_probs,
            "potential_conditions": ["Acute Febrile Illness", "Dengue Viral Syndrome"] if grade > 0 else ["Within Normal Variation"],
            "patient_friendly_explanation": (
                "Your test report has been analyzed by the clinical AI safety engine. "
                + ("Noticeable platelet drops or infection markers were identified; please consult your physician promptly for monitoring." if grade > 0
                   else "Your tested vital blood parameters are stable.")
            ),
            "recommended_next_steps": [
                "Schedule physician clinical correlation and follow-up.",
                "Maintain adequate oral hydration (ORS, fluids).",
                "Repeat CBC within 24 hours if fever or weakness persists."
            ],
            "urgency_level": urgency
        }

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

--- REPORT RAW TEXT SNIPPET (De-identified) ---
{extracted_text[:3000]}

--- AUTOMATED RISK PREDICTION ---
Composite Score: {risk_summary.get('composite_score', 'N/A')} / 100
Risk Tier: {risk_summary.get('risk_tier', 'N/A')}
Triggered Rules: {risk_summary.get('rule_triggers', [])}

--- INSTRUCTIONS ---
Focus particularly on tropical endemic fevers if relevant biomarkers are present:
- Dengue Fever / DHF / DSS (evaluating Platelet count drop trend, Hematocrit hemoconcentration/leakage, WBC leukopenia, Dengue NS1 Ag, Dengue IgM/IgG, AST/ALT elevation).
- Malaria / Severe Malaria (evaluating Malaria Parasite smear/RDT, Plasmodium species falciparum vs vivax, severe anemia Hb < 7, hyperbilirubinemia, renal creatinine impairment).

Respond ONLY with a valid JSON object strictly matching this schema:
{{
  "clinical_summary": "A concise, professional 2-4 sentence summary of key clinical findings for doctors.",
  "key_abnormalities": [
    "Short bullet point for each abnormal parameter with clinical context"
  ],
  "disease_probabilities": [
    {{
      "disease_name": "Name of potential disease/condition (e.g., Dengue Fever With Warning Signs, Severe Thrombocytopenia)",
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
            logger.warning(f"All Gemini remote models failed ({e}), using deterministic clinical fallback.")
            return {
                "success": True,
                "analysis": self._build_deterministic_insights(entities, risk_summary),
                "model": "Clinical Rules Fallback Engine"
            }

gemini_service = GeminiService()

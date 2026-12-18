from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
import uuid

from app.ml.features.schema import canonical_name, loinc_for

# The registry's urgency vocabulary exported verbatim. FHIR's RiskDegree value set
# (definite / probable / possible / rare) describes how certain an outcome is, not how fast it
# needs to be seen, so mapping "urgent" onto "definite" would assert a certainty the models never
# claim. A named local system keeps the words honest; the calibrated probability sits beside it in
# prediction.probabilityDecimal, and method carries the model version so the threshold is lookupable.
TRIAGE_DISPLAY = {"routine": "Routine - no follow-up beyond routine care",
                  "soon": "Soon - arrange clinician review",
                  "urgent": "Urgent - same-day clinician contact"}
TRIAGE_SYSTEM = "urn:medreport:triage-level"
# A report analyte the feature schema does not declare. Naming the gap is the point: an
# Observation with no code is unusable, and a wrong LOINC is worse than an admitted miss.
UNMAPPED_SYSTEM = "urn:medreport:unmapped-analyte"

class FHIRExportService:
    """
    HL7 FHIR R4 Bundle Serializer aligned with ABDM v6.5.0 DiagnosticReportLab Profile (FR-27).
    Generates standards-compliant DiagnosticReport and Observation resources.
    """

    @staticmethod
    def _observation_code(ent: Dict[str, Any]) -> Dict[str, Any]:
        """LOINC from the shared feature schema, never from the SNOMED/RxNorm column.

        The pre-registry serializer wrote `ent["snomed_rxnorm"]` into a coding whose system
        claimed http://loinc.org, so every Observation carried a SNOMED concept id labelled as a
        LOINC code. An unrecognised analyte gets a text-only coding instead: an absent LOINC is
        honest, a wrong one is not.
        """
        name = ent.get("parameter_name") or "Unknown"
        system, code = loinc_for(name)
        coding: Dict[str, Any] = {"display": name}
        if code:
            coding = {"system": system, "code": code, "display": name}
        else:
            coding["system"] = UNMAPPED_SYSTEM
        return {"coding": [coding], "text": name}

    @staticmethod
    def generate_diagnostic_report_bundle(
        report_id: str,
        patient_id: str,
        patient_name: str,
        patient_gender: str,
        dob_year: int,
        entities: List[Dict[str, Any]],
        risk_summary: Dict[str, Any]
    ) -> Dict[str, Any]:
        bundle_id = str(uuid.uuid4())
        report_fhir_id = f"report-{report_id}"
        patient_fhir_id = f"patient-{patient_id}"
        now_iso = datetime.now(timezone.utc).isoformat()

        entries = []

        # 1. Patient Resource
        patient_entry = {
            "fullUrl": f"urn:uuid:{patient_fhir_id}",
            "resource": {
                "resourceType": "Patient",
                "id": patient_fhir_id,
                "meta": {
                    "profile": ["https://nrces.in/ndhm/fhir/r4/StructureDefinition/Patient"]
                },
                "name": [
                    {
                        "use": "official",
                        "text": patient_name
                    }
                ],
                "gender": patient_gender.lower() if patient_gender else "unknown",
                "birthDate": f"{dob_year}-01-01" if dob_year else "1990-01-01"
            }
        }
        entries.append(patient_entry)

        # 2. Observation Resources for Lab Parameters
        observation_references = []
        # Canonical analyte name -> Observation reference, so a RiskAssessment can cite the
        # measurements it was actually scored on.
        obs_by_feature: Dict[str, str] = {}
        for ent in entities:
            if ent.get("entity_type") != "LAB_PARAMETER":
                continue
            
            obs_id = f"obs-{uuid.uuid4().hex[:12]}"
            obs_entry = {
                "fullUrl": f"urn:uuid:{obs_id}",
                "resource": {
                    "resourceType": "Observation",
                    "id": obs_id,
                    "meta": {
                        "profile": ["https://nrces.in/ndhm/fhir/r4/StructureDefinition/Observation"]
                    },
                    "status": "final",
                    "category": [
                        {
                            "coding": [
                                {
                                    "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                                    "code": "laboratory",
                                    "display": "Laboratory"
                                }
                            ]
                        }
                    ],
                    "code": FHIRExportService._observation_code(ent),
                    "subject": {
                        "reference": f"urn:uuid:{patient_fhir_id}"
                    },
                    "effectiveDateTime": now_iso,
                    "valueQuantity": {
                        "value": ent.get("numeric_value"),
                        "unit": ent.get("unit"),
                        "system": "http://unitsofmeasure.org"
                    },
                    "referenceRange": [
                        {
                            "low": {"value": ent.get("reference_low"), "unit": ent.get("unit")},
                            "high": {"value": ent.get("reference_high"), "unit": ent.get("unit")}
                        }
                    ],
                    "interpretation": [
                        {
                            "coding": [
                                {
                                    "system": "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation",
                                    "code": "N" if ent.get("flag") == "NORMAL" else ("H" if "HIGH" in ent.get("flag", "") else "L"),
                                    "display": ent.get("flag")
                                }
                            ]
                        }
                    ]
                }
            }
            entries.append(obs_entry)
            ref = {"reference": f"urn:uuid:{obs_id}"}
            observation_references.append(ref)
            obs_by_feature.setdefault(canonical_name(ent.get("parameter_name") or ""), ref)

        # 2.4 Deterministic rules channel (plan Task 9c): separate RiskAssessment, never
        # blended with a model probability, no probabilityDecimal by construction.
        rule_status = risk_summary.get("rule_status")
        if rule_status and risk_summary.get("triage_level") is not None:
            rules_block = {
                "status": "ok", "triage_level": "critical" if rule_status == "critical" else None,
                "predicted_class": risk_summary.get("triage_level"),
                "probability": None, "model_version": f"rules {risk_summary.get('table_version') or ''}".strip(),
                "note": (f"Deterministic critical rules ({risk_summary.get('table_version') or 'unknown table'}); "
                         f"status={rule_status}; triage_index={risk_summary.get('triage_index')}; "
                         f"abstained={bool(risk_summary.get('abstained'))}. Not a probability."),
                "feature_units": {f["parameter"]: f.get("canonical_unit") or f.get("unit")
                                  for f in (risk_summary.get("rule_flags") or [])
                                  if isinstance(f, dict) and f.get("parameter")},
            }
            if rule_status == "critical":
                entry = FHIRExportService._risk_assessment("rules", rules_block, patient_fhir_id,
                                                           obs_by_feature, now_iso)
                if entry is not None:
                    entries.append(entry)

        # 2.5 RiskAssessment per scored model, plus the roll-up (FR-27 / ABDM).
        # One resource per head rather than one merged score: the heads are not on a shared
        # scale, so combining them into a single FHIR prediction would be the same category
        # error as the old max(dengue_grade, malaria_grade).
        risk_entries, risk_refs = FHIRExportService._risk_assessments(
            risk_summary, patient_fhir_id, obs_by_feature, now_iso)
        # hasMember = composed overall; fall back to rules when there is no model rollup.
        _member_urls = [e["fullUrl"] for e in risk_entries if (e.get("fullUrl") or "").endswith("ra-overall")]
        if not _member_urls:
            _member_urls = [e["fullUrl"] for e in risk_entries if (e.get("fullUrl") or "").endswith("ra-rules")]
        _has_member = [{"reference": u} for u in _member_urls]
        entries.extend(risk_entries)

        # 3. DiagnosticReport Resource
        diagnostic_report_entry = {
            "fullUrl": f"urn:uuid:{report_fhir_id}",
            "resource": {
                "resourceType": "DiagnosticReport",
                "id": report_fhir_id,
                "meta": {
                    "profile": ["https://nrces.in/ndhm/fhir/r4/StructureDefinition/DiagnosticReportLab"]
                },
                "status": "final",
                "category": [
                    {
                        "coding": [
                            {
                                "system": "http://terminology.hl7.org/CodeSystem/v2-0074",
                                "code": "LAB",
                                "display": "Laboratory"
                            }
                        ]
                    }
                ],
                "code": {
                    "coding": [
                        {
                            "system": "http://loinc.org",
                            "code": "11502-2",
                            "display": "Laboratory report"
                        }
                    ],
                    "text": "Automated Laboratory Analysis & Risk Triage Report"
                },
                "subject": {
                    "reference": f"urn:uuid:{patient_fhir_id}"
                },
                "issued": now_iso,
                "result": observation_references,
                # The roll-up is a member of the report; the per-model resources stand on
                # their own and are referenced from it.
                "hasMember": _has_member,
                "conclusion": (f"Composed triage: {risk_summary.get('triage_level') or 'Unknown'} "
                               f"({risk_summary.get('risk_tier') or 'Unknown'}). Rule status: "
                               f"{risk_summary.get('rule_status') or 'unknown'}; triage_index (rule-only, "
                               f"not a probability): {risk_summary.get('triage_index')}. "
                               f"Legacy blended scores are labelled synthetic-xgboost-retired; none are exported.")
            }
        }
        entries.append(diagnostic_report_entry)

        bundle = {
            "resourceType": "Bundle",
            "id": bundle_id,
            "meta": {
                "lastUpdated": now_iso
            },
            "type": "collection",
            "entry": entries
        }
        return bundle
    @staticmethod
    def _risk_assessments(risk_summary: Dict[str, Any], patient_ref: str,
                          obs_by_feature: Dict[str, Dict[str, str]],
                          now_iso: str) -> tuple:
        """(bundle entries, references) for every head that produced a triage level.

        `prediction[].probabilityDecimal` is the calibrated probability the service floors to
        0.001/0.999, so an extreme value in an export means "outside the calibration range",
        not certainty. Guideline equations (eGFR staging, KFRE, lipid thresholds) have no
        probability by construction and are exported with the qualitative level only.
        """
        disease_ml = (risk_summary or {}).get("disease_ml") or {}
        models = disease_ml.get("models") or {}
        rollup = disease_ml.get("rollup") or {}
        entries: List[Dict[str, Any]] = []
        refs: List[Dict[str, str]] = []
        for key, block in models.items():
            if not isinstance(block, dict):
                continue
            entry = FHIRExportService._risk_assessment(key, block, patient_ref, obs_by_feature, now_iso)
            if entry is None:
                continue
            entries.append(entry)
            refs.append({"reference": entry["fullUrl"]})
        # ra-overall = composed rules+heads verdict (plan Task 9c), never the model-only
        # rollup: critical rules must win. Falls back to the model rollup only when no
        # composed level was persisted (pre-composition rows).
        _overall_level = (risk_summary or {}).get("triage_level")
        _overall_static = _overall_level in ("critical", "urgent", "soon", "routine")
        if _overall_static or rollup.get("triage_level"):
            moe = disease_ml.get("moe") or {}
            rollup_block = {
                "status": "ok", "triage_level": _overall_level if _overall_static else rollup["triage_level"],
                "predicted_class": None, "probability": None,
                "model_version": f"composed triage v1 (model rollup {disease_ml.get('schema_version', '2.0')})",
                "alerts": list(rollup.get("drivers") or []),
                "note": (f"Composed of deterministic rules (status={risk_summary.get('rule_status')}) and "
                         f"model rollup={rollup.get('triage_level')}; triage_index is rule-only, "
                         f"not a probability. Method: {rollup.get('method')}"),
                # Carried as text, not as a Condition resource: the MoE stage reports what a
                # screening model flagged, which is not a diagnosis anyone has verified.
                "confirmation_summary": moe.get("overall_risk_summary"),
            }
            entry = FHIRExportService._risk_assessment("overall", rollup_block, patient_ref,
                                                       obs_by_feature, now_iso)
            if entry is not None:
                entries.append(entry)
                refs.append({"reference": entry["fullUrl"]})
        return entries, refs

    @staticmethod
    def _risk_assessment(key: str, block: Dict[str, Any], patient_ref: str,
                         obs_by_feature: Dict[str, Dict[str, str]],
                         now_iso: str) -> Optional[Dict[str, Any]]:
        level = block.get("triage_level")
        if block.get("status") != "ok" or not level:
            # An abstention is not a low-risk finding, so it is simply absent from the export;
            # rollup.not_scored in the API response is where a consumer sees it.
            return None
        prediction: Dict[str, Any] = {
            "qualitativeRisk": {"coding": [{
                "system": TRIAGE_SYSTEM, "code": level,
                "display": TRIAGE_DISPLAY.get(level, level)}]}
        }
        probability = block.get("probability")
        if isinstance(probability, (int, float)):
            prediction["probabilityDecimal"] = round(float(probability), 4)
        # RiskAssessment.outcome.text is read by people, not code: a WHO head publishes
        # "Severe Dengue / DSS" there and keeps the grade in the block itself.
        outcome = block.get("predicted_class_label") or block.get("predicted_class")
        if outcome:
            prediction["outcome"] = {"text": str(outcome)}
        basis = [obs_by_feature[f] for f in sorted(block.get("feature_units") or {})
                 if f in obs_by_feature]
        # The confirmation sentence belongs in RiskAssessment.comment: FHIR R4 has no element for
        # "this head's own triage map placed the finding above routine", and inventing one would
        # silently drop the distinction between an abstention, a negative, and a positive screen.
        confirmation = block.get("confirmation") or {}
        parts = []
        if confirmation:
            confidence = confirmation.get("confidence")
            # "Not confirmed" rather than "negative": a head can detect something its own triage map
            # places at routine (thyroid subclinical dysfunction does), and a negative screen would
            # read as the analyte being normal.
            parts.append("Screen confirmed." if confirmation.get("confirmed")
                         else "Screen detected nothing above routine.")
            if confidence is not None:
                parts.append(f"probability {float(confidence):.2f};")
            if confirmation.get("basis"):
                parts.append(f"basis {confirmation['basis']}.")
        if block.get("confirmation_summary"):
            parts.append(str(block["confirmation_summary"]))
        resource: Dict[str, Any] = {
            "resourceType": "RiskAssessment",
            "id": f"ra-{key}",
            "status": "final",
            "subject": {"reference": f"urn:uuid:{patient_ref}"},
            "occurrenceDateTime": now_iso,
            "method": {"text": block.get("model_version") or key},
            "prediction": [prediction],
            "comment": " ".join(part for part in (
                block.get("label"), " ".join(parts) or None, block.get("note"),
                block.get("disclaimer")) if part) or key,
        }
        if basis:
            resource["basis"] = basis
        if block.get("model_card_url"):
            # RiskAssessment has no URL field for provenance; the card path belongs in the
            # identifier so a consumer can resolve which artifact produced this number.
            resource["identifier"] = [{
                "system": "urn:medreport:model-card",
                "value": f"{key} {block.get('model_version') or ''}".strip(),
                "use": "secondary",
                "type": {"text": block["model_card_url"]},
            }]
        return {"fullUrl": f"urn:uuid:ra-{key}", "resource": resource}


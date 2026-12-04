from datetime import datetime, timezone
from typing import List, Dict, Any
import uuid

class FHIRExportService:
    """
    HL7 FHIR R4 Bundle Serializer aligned with ABDM v6.5.0 DiagnosticReportLab Profile (FR-27).
    Generates standards-compliant DiagnosticReport and Observation resources.
    """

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
                    "code": {
                        "coding": [
                            {
                                "system": "http://loinc.org",
                                "code": ent.get("snomed_rxnorm", "UNKNOWN"),
                                "display": ent.get("parameter_name")
                            }
                        ],
                        "text": ent.get("parameter_name")
                    },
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
            observation_references.append({"reference": f"urn:uuid:{obs_id}"})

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
                "conclusion": f"Composite Risk Score: {risk_summary.get('composite_score')} ({risk_summary.get('risk_tier')}). Rule Score: {risk_summary.get('rule_score')}, XGBoost Score: {risk_summary.get('xgb_score')}."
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

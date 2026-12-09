import os
import time
from datetime import datetime, timezone
from sqlalchemy.orm import Session
from app.core.config import settings
from app.core.database import SessionLocal
from app.core.encryption import decrypt_file_data
from app.models.entities import (
    LabReport, AnalysisJob, ClinicalEntity, RiskAssessment,
    SHAPExplanation, CriticalAlert, Patient, User
)
from app.services.ocr_service import OCRService
from app.services.deid_service import DeIdentificationService
from app.services.ner_service import ClinicalNERService
from app.services.risk_service import RiskScoringService
from app.services.audit_service import AuditLogService
from app.services.alert_service import alert_hub
from app.services.gemini_service import gemini_service
from app.ml.disease_ml_service import disease_ml_service, demographics_from_patient

ocr_service = OCRService()
deid_service = DeIdentificationService()
ner_service = ClinicalNERService()
risk_service = RiskScoringService()

# The NER layer stores whatever name the document printed, so the trend query has to match
# every alias the panel might carry rather than only the canonical one.
PLATELET_NAMES = ("Platelet Count", "Platelets", "PLT", "Platelet",
                  "Thrombocytes", "Total Platelet Count")


def _prior_platelet_panels(db: Session, report: LabReport) -> list:
    """Up to three earlier platelet counts for this patient, oldest first.

    Feeds the dengue trajectory feature (RAPID_DECLINE / RECOVERING), which is the only place
    a previous report changes an output. Values come from the same NER pass as this report, so
    they are already in the units the current panel is in. Returns [] when nothing is stored,
    which leaves the feature at None instead of inventing a baseline.
    """
    if not report.patient_id:
        return []
    try:
        rows = (
            db.query(ClinicalEntity.numeric_value)
            .join(LabReport, LabReport.report_id == ClinicalEntity.report_id)
            .filter(LabReport.patient_id == report.patient_id,
                    LabReport.report_id != report.report_id,
                    ClinicalEntity.parameter_name.in_(PLATELET_NAMES),
                    ClinicalEntity.numeric_value.isnot(None))
            .order_by(LabReport.created_at.desc())
            .limit(3)
            .all()
        )
    except Exception:
        # A missing history is a degraded feature, not a failed pipeline.
        return []
    return [{"Platelet Count": value} for (value,) in reversed(rows)]

def process_report_pipeline(report_id: str):
    """
    Synchronous / Async pipeline execution matching Sequence Diagram (Figure 5.6)
    1. Fetch encrypted raw file & decrypt
    2. Run OpenCV preprocessing & Tesseract 5.4 bilingual (eng+hin) OCR
    3. DPDP Act 2023 PHI De-identification & Token Vault
    4. BioClinicalBERT NER & ICD-10/SNOMED CT/RxNorm mapping
    5. Rule-Based Clinical Reasoning + XGBoost Risk Scoring + SHAP Trees
    6. Persist structured entities, scores, explanations, and SHA-256 hash-chained audit
    7. Trigger Real-time alert if Critical
    """
    db: Session = SessionLocal()
    start_time = time.time()
    
    try:
        report = db.query(LabReport).filter(LabReport.report_id == report_id).first()
        if not report:
            return
            
        job = db.query(AnalysisJob).filter(AnalysisJob.report_id == report_id).first()
        if not job:
            job = AnalysisJob(report_id=report_id)
            db.add(job)
            db.commit()
            db.refresh(job)

        job.started_at = datetime.now(timezone.utc)
        job.queue_state = "IN_PROGRESS"
        report.status = "PROCESSING"
        db.commit()

        # Step 1: Read & Decrypt raw file
        if not os.path.exists(report.file_uri):
            raise FileNotFoundError(f"Report file {report.file_uri} not found")
            
        with open(report.file_uri, "rb") as f:
            encrypted_bytes = f.read()
        raw_bytes = decrypt_file_data(encrypted_bytes)

        # Temporary write for OCR and Gemini multimodal consumption (preserve extension)
        ext = os.path.splitext(report.original_filename or "")[1] or ".pdf"
        temp_path = f"{report.file_uri}{ext}"
        with open(temp_path, "wb") as f:
            f.write(raw_bytes)

        # Step 2: Bilingual OCR Extraction
        ocr_result = ocr_service.extract_text_from_file(
            temp_path,
            lang=report.ocr_lang,
            original_filename=report.original_filename
        )

        extracted_raw_text = ocr_result.get("text", "")
        job.ocr_confidence = ocr_result.get("confidence", 0.0)

        if ocr_result.get("is_flagged"):
            report.qc_flagged = True
            report.qc_reason = ocr_result.get("qc_reason", "")
            report.status = "MANUAL_REVIEW"

        # Step 2.5: Gemini Multimodal Lab Extraction (JPG, PNG, Scanned, PDF)
        gemini_entities = []
        try:
            gemini_entities = gemini_service.extract_lab_parameters_from_document(
                file_path=temp_path,
                ocr_text=extracted_raw_text
            )
        except Exception as ge:
            print(f"Gemini document lab extraction error: {ge}")

        # Clean up temporary decrypted file safely
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass

        # Step 3: PHI De-Identification
        deid_text, token_vault = deid_service.deidentify(extracted_raw_text)
        AuditLogService.log_event(
            db,
            action_type="DE_ID",
            resource_ref=f"report:{report_id}",
            actor_id=report.uploaded_by,
            details={"tokens_count": len(token_vault)}
        )

        # Step 4: Clinical NER & Terminology Normalization
        ner_entities = ner_service.extract_entities(deid_text)

        # Merge extracted entities: Prioritize Gemini's high-precision standardized extraction
        combined_entities = []
        seen_names = set()

        for g_ent in gemini_entities:
            p_name = g_ent.get("parameter_name", "").strip().lower()
            if p_name and p_name not in seen_names:
                seen_names.add(p_name)
                combined_entities.append(g_ent)

        for n_ent in ner_entities:
            p_name = n_ent.get("parameter_name", "").strip().lower()
            if p_name and p_name not in seen_names:
                seen_names.add(p_name)
                combined_entities.append(n_ent)

        entities = combined_entities if combined_entities else ner_entities

        for ent in entities:
            db_ent = ClinicalEntity(
                report_id=report_id,
                entity_type=ent["entity_type"],
                parameter_name=ent["parameter_name"],
                raw_value=ent["raw_value"],
                numeric_value=ent["numeric_value"],
                unit=ent["unit"],
                reference_low=ent["reference_low"],
                reference_high=ent["reference_high"],
                flag=ent["flag"],
                confidence=ent["confidence"],
                char_offset_start=ent.get("char_offset_start", 0),
                char_offset_end=ent.get("char_offset_end", 0),
                icd10_code=ent.get("icd10_code"),
                snomed_rxnorm=ent.get("snomed_rxnorm")
            )
            db.add(db_ent)

        # Step 5: Hybrid Risk Scoring & SHAP Explanations
        risk_output = risk_service.calculate_hybrid_risk(entities)

        # Step 5.5: Registry-driven lab-panel screening (v2 schema: models + rollup)
        disease_ml_result = disease_ml_service.run_inference(
            entities=entities,
            extracted_text=deid_text,
            demographics=demographics_from_patient(report.patient, report.created_at),
            previous_reports=_prior_platelet_panels(db, report),
        )

        # Step 5.6: Gemini Clinical Insights & Patient-friendly Explanations
        gemini_res = gemini_service.generate_clinical_insights(
            extracted_text=deid_text,
            entities=entities,
            risk_summary={
                "composite_score": risk_output["composite_score"],
                "risk_tier": risk_output["risk_tier"],
                "rule_triggers": risk_output.get("rule_triggers", []),
                "disease_ml": disease_ml_result,
                "dengue_prediction": disease_ml_result.get("dengue"),
                "malaria_prediction": disease_ml_result.get("malaria"),
            }
        )
        gemini_data = gemini_res.get("analysis") if (gemini_res and gemini_res.get("success")) else {}
        if not isinstance(gemini_data, dict):
            gemini_data = {}

        # Merge the registry output into the insights payload
        gemini_data["disease_ml_results"] = disease_ml_result
        gemini_data["disease_ml_rollup"] = disease_ml_result.get("rollup")

        assessment = RiskAssessment(
            report_id=report_id,
            rule_score=risk_output["rule_score"],
            xgb_score=risk_output["xgb_score"],
            composite_0_100=risk_output["composite_score"],
            risk_tier=risk_output["risk_tier"],
            rule_triggers=risk_output["rule_triggers"],
            gemini_insights=gemini_data
        )
        db.add(assessment)
        db.flush()

        # Add SHAP explanation rows
        for s in risk_output["shap_explanations"]:
            shap_row = SHAPExplanation(
                assessment_id=assessment.assessment_id,
                feature_name=s["feature_name"],
                feature_value=s["feature_value"],
                shap_value=s["shap_value"],
                rank_order=s["rank_order"]
            )
            db.add(shap_row)

        # Add Critical Alerts
        for alert in risk_output["critical_alerts"]:
            crit_alert = CriticalAlert(
                assessment_id=assessment.assessment_id,
                parameter_name=alert["parameter"],
                severity=alert["severity"],
                message=alert["message"]
            )
            db.add(crit_alert)

        # Update Job & Report status
        end_time = time.time()
        job.finished_at = datetime.now(timezone.utc)
        job.latency_ms = int((end_time - start_time) * 1000)
        job.queue_state = "SUCCESS"
        if report.status != "MANUAL_REVIEW":
            report.status = "COMPLETED"

        db.commit()

        # Step 6: Hash-Chained Audit Log Entry
        AuditLogService.log_event(
            db,
            action_type="INFERENCE",
            resource_ref=f"assessment:{assessment.assessment_id}",
            actor_id=report.uploaded_by,
            details={
                "composite_score": risk_output["composite_score"],
                "risk_tier": risk_output["risk_tier"],
                "latency_ms": job.latency_ms,
                "entities_count": len(entities)
            }
        )

        return {
            "success": True,
            "report_id": report_id,
            "risk_tier": risk_output["risk_tier"],
            "composite_score": risk_output["composite_score"],
            "disease_ml": disease_ml_result,
            "malaria_prediction": disease_ml_result.get("malaria"),
        }

    except Exception as e:
        db.rollback()
        if 'job' in locals() and job:
            job.queue_state = "FAILED"
            job.error_message = str(e)
        if 'report' in locals() and report:
            report.status = "FAILED"
        db.commit()
        return {"success": False, "error": str(e)}
    finally:
        db.close()

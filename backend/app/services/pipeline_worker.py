import os
import tempfile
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
from app.services.storage_service import get_bytes as storage_get_bytes
from app.services.ocr_service import OCRService
from app.services.deid_service import DeIdentificationService
from app.services.ner_service import ClinicalNERService
from app.services.risk_service import RiskScoringService
from app.services.audit_service import AuditLogService
from app.services.alert_service import alert_hub
from app.services.gemini_service import gemini_service
from app.services.phi_vault_service import PHIVaultService
from app.ml.disease_ml_service import disease_ml_service, demographics_from_patient
from app.ml.features.schema import canonical_name

ocr_service = OCRService()
deid_service = DeIdentificationService()
ner_service = ClinicalNERService()
risk_service = RiskScoringService()
phi_vault_service = PHIVaultService()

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

def _merge_entities(gemini_entities: list, ner_entities: list) -> list:
    """Merge Gemini + NER entities deduped by canonical_name().

    "Hb" (Gemini) and "Hemoglobin" (NER) canonicalize to the same feature, so
    they must not become two ClinicalEntity rows. Gemini wins (higher precision).
    """
    combined = []
    seen = set()
    for ent in list(gemini_entities) + list(ner_entities):
        name = (ent.get("parameter_name") or "").strip()
        if not name:
            continue
        key = canonical_name(name)
        if key in seen:
            continue
        seen.add(key)
        combined.append(ent)
    return combined


def process_report_pipeline(report_id: str, raise_on_error: bool = False):
    """
    Synchronous / Async pipeline execution matching Sequence Diagram (Figure 5.6)
    1. Fetch encrypted raw file & decrypt
    2. Run OpenCV preprocessing & Tesseract 5.4 bilingual (eng+hin) OCR
    3. DPDP Act 2023 PHI De-identification & Token Vault
    4. BioClinicalBERT NER & ICD-10/SNOMED CT/RxNorm mapping
    5. Rule-Based Clinical Reasoning + XGBoost Risk Scoring + SHAP Trees
    6. Persist structured entities, scores, explanations, and SHA-256 hash-chained audit
    7. Trigger Real-time alert if Critical

    Idempotent (async reliability plan): a SUCCESS job with a persisted
    RiskAssessment is a no-op on redelivery; otherwise partial rows from a
    crashed earlier attempt are deleted up front so retries never duplicate.
    ``raise_on_error=True`` (queue wrapper) re-raises after marking FAILED so
    app.worker.tasks can classify transient vs permanent; legacy callers keep
    the no-raise {"success": False} dict contract.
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

        # Idempotency guard: already-successful jobs never re-run (redelivery no-op).
        existing_assessment = db.query(RiskAssessment).filter(
            RiskAssessment.report_id == report_id).first()
        if job.queue_state == "SUCCESS" and existing_assessment is not None:
            db.rollback()
            return {"success": True, "already_completed": True, "report_id": report_id,
                    "risk_tier": existing_assessment.risk_tier,
                    "composite_score": existing_assessment.composite_0_100}

        # Clear partial rows from any crashed earlier attempt before re-running.
        # (The PHI vault is intentionally kept: store() upserts by report_id.)
        db.query(CriticalAlert).filter(
            CriticalAlert.assessment_id == existing_assessment.assessment_id).delete(
            synchronize_session=False) if existing_assessment else None
        if existing_assessment is not None:
            db.query(SHAPExplanation).filter(
                SHAPExplanation.assessment_id == existing_assessment.assessment_id).delete(
                synchronize_session=False)
            db.delete(existing_assessment)
        db.query(ClinicalEntity).filter(
            ClinicalEntity.report_id == report_id).delete(synchronize_session=False)

        job.started_at = datetime.now(timezone.utc)
        job.queue_state = "IN_PROGRESS"
        report.status = "PROCESSING"
        db.commit()

        # Step 1: Read & Decrypt raw file (local path or s3:// via storage dispatch)
        try:
            encrypted_bytes = storage_get_bytes(report.file_uri)
        except FileNotFoundError:
            raise FileNotFoundError(f"Report file {report.file_uri} not found")
        raw_bytes = decrypt_file_data(encrypted_bytes)

        # Temporary write for OCR and Gemini multimodal consumption (preserve extension).
        # ponytail: system temp dir (never beside storage), cleanup in finally.
        ext = os.path.splitext(report.original_filename or "")[1] or ".pdf"
        fd, temp_path = tempfile.mkstemp(suffix=ext, prefix="medreport_")
        try:
            with os.fdopen(fd, "wb") as f:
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

            # Step 3: PHI De-Identification (DPDP boundary: runs BEFORE any
            # text leaves for Gemini). The encrypted vault is persisted here,
            # before NER/external calls; a vault write failure is fail-closed.
            deid_text, token_vault = deid_service.deidentify(extracted_raw_text)
            phi_vault_service.store(
                db,
                report_id=report_id,
                deidentified_text=deid_text,
                token_map=token_vault,
            )
            AuditLogService.log_event(
                db,
                action_type="DE_ID",
                resource_ref=f"report:{report_id}",
                actor_id=report.uploaded_by,
                details={"tokens_count": len(token_vault)}
            )

            # Step 4: Clinical NER & Terminology Normalization
            ner_entities = ner_service.extract_entities(deid_text)

            # Step 2.5: Gemini extraction on de-identified text only. Raw
            # files never cross this boundary. Skipped entirely when NER
            # already found >= 3 parameters and OCR confidence is high.
            gemini_entities = []
            try:
                ner_count = len(ner_entities or [])
                ocr_conf = float(ocr_result.get("confidence") or 0.0)
                if not (ner_count >= 3 and ocr_conf >= 85.0):
                    gemini_entities = gemini_service.extract_lab_parameters_from_document(
                        ocr_text=deid_text
                    )
            except Exception as ge:
                print(f"Gemini document lab extraction failed ({type(ge).__name__})")
        finally:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except Exception:
                    pass

        # Merge extracted entities: Prioritize Gemini's high-precision standardized extraction
        entities = _merge_entities(gemini_entities, ner_entities)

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

        # Step 5: deterministic critical rules (plan §4.3)
        risk_output = risk_service.assess(entities)

        # Step 5.5: Registry-driven lab-panel screening (v2 schema: models + rollup)
        disease_ml_result = disease_ml_service.run_inference(
            entities=entities,
            extracted_text=deid_text,
            demographics=demographics_from_patient(report.patient, report.created_at),
            previous_reports=_prior_platelet_panels(db, report),
        )

        # Step 5.5b: compose rules + heads (plan §4.4) — never blended
        from app.ml import registry as _reg
        from app.ml.rollup import compose_overall as _compose
        _policy = {k: _reg.gate_status(k).get("policy") for k in (disease_ml_result.get("models") or {})}
        _models = disease_ml_result.get("models") or {}
        composed = _compose(risk_output, disease_ml_result.get("rollup") or {},
                            _models, _policy)
        risk_output = dict(risk_output)
        risk_output["overall"] = composed
        risk_output["triage_level"] = composed.get("triage_level")
        risk_output["risk_tier"] = composed.get("risk_tier") or risk_output.get("risk_tier")
        risk_output["composite_score"] = composed.get("triage_index")

        # Step 5.6: Gemini Clinical Insights & Patient-friendly Explanations
        gemini_res = gemini_service.generate_clinical_insights(
            extracted_text=deid_text,
            entities=entities,
            risk_summary={
                "composite_score": risk_output["composite_score"],
                "risk_tier": risk_output["risk_tier"],
                "rule_triggers": risk_output.get("rule_triggers", []),
                "overall_triage": risk_output.get("overall"),
                "rule_status": risk_output.get("status"),
                "critical_flags": risk_output.get("flags"),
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
        gemini_data["composed_triage"] = risk_output.get("overall")
        gemini_data["disease_ml_rollup"] = disease_ml_result.get("rollup")

        # Immutable version snapshot (clinical workflow plan, Component 2):
        # rules table + each head's version/artifact/mode/regulatory class.
        from app.ml import regulatory as _regulatory
        _snapshot = _regulatory.model_versions_snapshot(
            risk_output.get("table_version"), _models, _policy)

        assessment = RiskAssessment(
            report_id=report_id,
            rule_score=risk_output.get("rule_score"),
            xgb_score=risk_output.get("xgb_score"),
            composite_0_100=risk_output.get("composite_score"),
            triage_index=risk_output.get("triage_index"),
            triage_level=risk_output.get("triage_level"),
            risk_tier=risk_output["risk_tier"],
            rule_status=risk_output.get("status"),
            table_version=risk_output.get("table_version"),
            rule_coverage=risk_output.get("coverage"),
            rule_flags=risk_output.get("flags"),
            abstained=bool(risk_output.get("abstained")),
            provenance={"method": risk_output.get("method"),
                        "table_version": risk_output.get("table_version"),
                        "table_status": risk_output.get("table_status"),
                        "overall": risk_output.get("overall")},
            rule_triggers=risk_output["rule_triggers"],
            gemini_insights=gemini_data,
            model_versions=_snapshot,
            regulatory_classification="NON_DEVICE_CDS_AND_SHADOW_SAMD"
        )
        db.add(assessment)
        db.flush()

        # SHAP rows: legacy synthetic path retired — new rows carry none.
        for s in risk_output.get("shap_explanations") or []:
            shap_row = SHAPExplanation(
                assessment_id=assessment.assessment_id,
                feature_name=s["feature_name"],
                feature_value=s["feature_value"],
                shap_value=s["shap_value"],
                rank_order=s["rank_order"]
            )
            db.add(shap_row)

        # Add Critical Alerts (approved table only; engine suppresses otherwise)
        for alert in risk_output.get("critical_alerts") or []:
            crit_alert = CriticalAlert(
                assessment_id=assessment.assessment_id,
                parameter_name=alert["parameter"],
                severity=alert["severity"],
                message=alert["message"],
                details=alert.get("details")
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

        try:
            from app.ml import monitoring as _mon
            _mon.record("pipeline_completed", latency_ms=job.latency_ms,
                        rule_status=risk_output.get("status"),
                        triage_level=risk_output.get("triage_level"),
                        disabled_heads=[k for k, b in (disease_ml_result.get("models") or {}).items()
                                        if isinstance(b, dict) and b.get("status") == "disabled"],
                        calibration_statuses=[b.get("calibration_status") for b in
                            (disease_ml_result.get("models") or {}).values() if isinstance(b, dict)])
        except Exception:
            pass

        # Step 6: Hash-Chained Audit Log Entry
        AuditLogService.log_event(
            db,
            action_type="INFERENCE",
            resource_ref=f"assessment:{assessment.assessment_id}",
            actor_id=report.uploaded_by,
            details={
                "triage_index": risk_output.get("triage_index"),
                "risk_tier": risk_output["risk_tier"],
                "composed_triage": risk_output.get("overall"),
                "rule_status": risk_output.get("status"),
                "table_version": risk_output.get("table_version"),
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
        if raise_on_error:
            raise
        return {"success": False, "error": str(e)}
    finally:
        db.close()
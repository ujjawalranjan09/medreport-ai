"""HITL OCR cell QC: verified-cell rescoring without duplicate assessments.

Reuses the pipeline's Step-5 composition (rules -> registry heads -> rollup)
on the corrected entity set, then replaces the RiskAssessment + alerts in
one transaction. Gemini insights are preserved from the prior assessment
(they describe the document; the corrected panel drives the scores).
"""
from __future__ import annotations

from datetime import datetime, timezone

from app.models.entities import (
    CriticalAlert, LabReport, RiskAssessment, SHAPExplanation,
)


def _entity_dict(e) -> dict:
    return {
        "entity_type": e.entity_type, "parameter_name": e.parameter_name,
        "raw_value": e.raw_value, "numeric_value": e.numeric_value, "unit": e.unit,
        "reference_low": e.reference_low, "reference_high": e.reference_high,
        "flag": e.flag, "confidence": e.confidence,
        "char_offset_start": e.char_offset_start, "char_offset_end": e.char_offset_end,
        "icd10_code": e.icd10_code, "snomed_rxnorm": e.snomed_rxnorm,
    }


def _rescore(db, report: LabReport) -> RiskAssessment:
    from app.services.risk_service import RiskScoringService
    from app.ml.disease_ml_service import disease_ml_service, demographics_from_patient
    from app.ml import registry as _reg
    from app.ml.rollup import compose_overall as _compose
    from app.ml import regulatory as _regulatory

    entities = [_entity_dict(e) for e in report.entities]
    risk_output = RiskScoringService().assess(entities)
    disease_ml_result = disease_ml_service.run_inference(
        entities=entities, demographics=demographics_from_patient(report.patient, report.created_at),
        previous_reports=[])
    _policy = {k: _reg.gate_status(k).get("policy") for k in (disease_ml_result.get("models") or {})}
    _models = disease_ml_result.get("models") or {}
    composed = _compose(risk_output, disease_ml_result.get("rollup") or {}, _models, _policy)
    risk_output = dict(risk_output)
    risk_output["overall"] = composed
    risk_output["triage_level"] = composed.get("triage_level")
    risk_output["risk_tier"] = composed.get("risk_tier") or risk_output.get("risk_tier")
    risk_output["composite_score"] = composed.get("triage_index")

    old = report.risk_assessment
    gemini_data = dict(old.gemini_insights or {}) if old else {}
    gemini_data["disease_ml_results"] = disease_ml_result
    gemini_data["composed_triage"] = risk_output.get("overall")
    gemini_data["disease_ml_rollup"] = disease_ml_result.get("rollup")
    snapshot = _regulatory.model_versions_snapshot(
        risk_output.get("table_version"), _models, _policy)

    if old is not None:
        db.query(CriticalAlert).filter_by(assessment_id=old.assessment_id).delete(synchronize_session=False)
        db.query(SHAPExplanation).filter_by(assessment_id=old.assessment_id).delete(synchronize_session=False)
        # Update in-place so existing ClinicianOverride foreign keys stay intact on PostgreSQL.
        old.rule_score = risk_output.get("rule_score")
        old.xgb_score = risk_output.get("xgb_score")
        old.composite_0_100 = risk_output.get("composite_score")
        old.triage_index = risk_output.get("triage_index")
        old.triage_level = risk_output.get("triage_level")
        old.risk_tier = risk_output["risk_tier"]
        old.rule_status = risk_output.get("status")
        old.table_version = risk_output.get("table_version")
        old.rule_coverage = risk_output.get("coverage")
        old.rule_flags = risk_output.get("flags")
        old.abstained = bool(risk_output.get("abstained"))
        old.provenance = {"method": risk_output.get("method"), "table_version": risk_output.get("table_version"),
                          "table_status": risk_output.get("table_status"), "overall": risk_output.get("overall"),
                          "rescored_after_qc": True}
        old.rule_triggers = risk_output["rule_triggers"]
        old.gemini_insights = gemini_data
        old.model_versions = snapshot
        old.regulatory_classification = "NON_DEVICE_CDS_AND_SHADOW_SAMD"
        old.clinician_signed_off = False
        old.signed_off_by = None
        old.signed_off_at = None
        new = old
        db.flush()
    else:
        new = RiskAssessment(
            report_id=report.report_id,
            rule_score=risk_output.get("rule_score"), xgb_score=risk_output.get("xgb_score"),
            composite_0_100=risk_output.get("composite_score"),
            triage_index=risk_output.get("triage_index"),
            triage_level=risk_output.get("triage_level"), risk_tier=risk_output["risk_tier"],
            rule_status=risk_output.get("status"), table_version=risk_output.get("table_version"),
            rule_coverage=risk_output.get("coverage"), rule_flags=risk_output.get("flags"),
            abstained=bool(risk_output.get("abstained")),
            provenance={"method": risk_output.get("method"), "table_version": risk_output.get("table_version"),
                        "table_status": risk_output.get("table_status"), "overall": risk_output.get("overall"),
                        "rescored_after_qc": True},
            rule_triggers=risk_output["rule_triggers"], gemini_insights=gemini_data,
            model_versions=snapshot, regulatory_classification="NON_DEVICE_CDS_AND_SHADOW_SAMD",
        )
        db.add(new); db.flush()
    for s in risk_output.get("shap_explanations") or []:
        db.add(SHAPExplanation(assessment_id=new.assessment_id, feature_name=s["feature_name"],
                               feature_value=s["feature_value"], shap_value=s["shap_value"],
                               rank_order=s["rank_order"]))
    for alert in risk_output.get("critical_alerts") or []:
        db.add(CriticalAlert(assessment_id=new.assessment_id, parameter_name=alert["parameter"],
                             severity=alert["severity"], message=alert["message"],
                             details=alert.get("details")))
    return new

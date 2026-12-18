"""CDSCO regulatory classification per subsystem (Indian MDR 2017 framing).

Fail-closed gating: learned heads stay shadow/advisory until prospective
local-cohort validation is recorded (validation.py gates do the enforcement;
this module classifies and describes). Published equations (ckd_stage/kfre)
and transparent deterministic rules are Non-Device CDS; OCR/de-id/FHIR are
administrative utilities.
"""
from __future__ import annotations

import hashlib
import os

from app.core.config import settings

FRAMEWORK = "CDSCO Medical Devices Rules 2017 (MDR) / IMDRF SaMD"
INTENDED_USE = (
    "Clinical decision support for laboratory-result review by a qualified clinician "
    "who independently reviews all inputs and outputs. Not a substitute for clinical "
    "judgment; not for autonomous diagnosis or treatment."
)

# component -> (classification, intended-use note)
_CLASSIFICATIONS = {
    "rules": ("NON_DEVICE_CDS", "Deterministic published critical-value rules; transparent and independently reviewable."),
    "ckd_stage": ("NON_DEVICE_CDS", "Published KDIGO eGFR staging equation; transparent, no learned parameters."),
    "ckd_kfre": ("NON_DEVICE_CDS", "Published KFRE equation; transparent, no learned parameters."),
    "ascvd": ("CDSCO_CLASS_C", "Pooled Cohort Equations; disabled pending coefficient verification (pce_unverified)."),
    "anemia": ("CDSCO_CLASS_B", "Learned screening head; shadow until prospective local validation."),
    "diabetes": ("CDSCO_CLASS_B", "Learned screening head; shadow until prospective local validation."),
    "nafld": ("CDSCO_CLASS_B", "Learned screening head; shadow until prospective local validation."),
    "dyslipidemia": ("CDSCO_CLASS_B", "Learned screening head; shadow until prospective local validation."),
    "dengue": ("CDSCO_CLASS_C", "Infectious-disease risk head; shadow until prospective local validation."),
    "malaria": ("CDSCO_CLASS_C", "Infectious-disease risk head; disabled/shadow until prospective local validation."),
    "thyroid_nhanes": ("CDSCO_CLASS_B", "Learned screening head; advisory until prospective local validation."),
    "ocr": ("ADMIN_UTILITY", "OCR extraction; administrative health IT, clinician-verifiable."),
    "deidentification": ("ADMIN_UTILITY", "DPDP de-identification; administrative health IT."),
    "fhir_export": ("ADMIN_UTILITY", "FHIR serialization; interoperability utility."),
}


def classification_for(component: str) -> str:
    return _CLASSIFICATIONS.get(component, ("ADMIN_UTILITY", "Administrative utility."))[0]


def _artifact_sha256(key: str) -> str | None:
    path = os.path.join(settings.ML_ARTIFACT_DIR or "", key, "v1.0", "model.joblib")
    if not os.path.exists(path):
        path = os.path.join(settings.ML_ARTIFACT_DIR or "", key, "v1.0", "model.pkl")
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_versions_snapshot(rules_table_version: str | None, models: dict | None,
                            policies: dict | None = None) -> dict:
    """Immutable snapshot persisted on every RiskAssessment.

    {head: {version, artifact_sha256, mode, regulatory_class}} plus the
    deterministic rules table version under "rules".
    """
    from app.ml import registry

    snap: dict = {}
    if rules_table_version:
        snap["rules"] = {"version": rules_table_version, "table_version": rules_table_version,
                         "artifact_sha256": None, "mode": "active",
                         "regulatory_class": classification_for("rules")}
    for key, block in (models or {}).items():
        version = None
        if isinstance(block, dict):
            version = block.get("model_version") or block.get("version")
        if not version:
            try:
                version = registry.get_model(key).model_version  # type: ignore[attr-defined]
            except Exception:
                version = "v1.0"
        policy = (policies or {}).get(key) or {}
        snap[key] = {"version": version, "artifact_sha256": _artifact_sha256(key),
                     "mode": policy.get("mode") or (block.get("mode") if isinstance(block, dict) else None),
                     "regulatory_class": classification_for(key)}
    return snap


def regulatory_status() -> dict:
    """Per-component matrix for GET /ml/regulatory-status (fail-closed modes)."""
    from app.ml.validation import _HEAD_POLICIES  # noqa: PLC2701 - single source of launch policies

    components = []
    for comp, (cls, note) in _CLASSIFICATIONS.items():
        policy = _HEAD_POLICIES.get(comp, {})
        components.append({
            "component": comp, "classification": cls,
            "mode": policy.get("mode", "active" if cls in ("NON_DEVICE_CDS", "ADMIN_UTILITY") else "shadow"),
            "advisory_only": bool(policy.get("advisory_only")),
            "max_level": policy.get("max_level"),
            "requires_local_calibration": bool(policy.get("requires_local_calibration")),
            "intended_use": note,
        })
    return {"framework": FRAMEWORK, "intended_use": INTENDED_USE, "components": components}

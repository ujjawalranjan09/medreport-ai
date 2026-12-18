"""Model discovery and model cards.

`/ml/metadata` is what the generic frontend card reads before a report exists:
declared inputs, units, the triage map and the headline metrics. `/ml/cards/{key}`
serves the generated card so a clinician can see how a number was produced without
the repository being public.

Both are read-only and never trigger training: an unresolvable model is reported as
unavailable, which is the same answer the inference path gives.
"""

from __future__ import annotations

import os

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.core.deps import get_current_user
from app.models.entities import User
from app.ml import recalibration, registry
from app.ml.disease_ml_service import SCHEMA_VERSION

router = APIRouter(prefix="/ml", tags=["ML registry"])


def _artifact_dir(key: str, version: str | None = None) -> str:
    root = settings.ML_ARTIFACT_DIR or os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "ml", "artifacts"))
    if version:
        return os.path.join(root, key, version)
    base = os.path.join(root, key)
    if os.path.isdir(base):
        versions = sorted(os.listdir(base))
        if versions:
            return os.path.join(base, versions[-1])
    return base


@router.get("/metadata")
def model_metadata(_: User = Depends(get_current_user)) -> dict:
    """Enabled keys, their declared inputs and recorded metrics."""
    enabled = set(registry.enabled_models())
    out = []
    for key in registry.known_models():
        head = registry.get_model(key) if key in enabled else None
        directory = _artifact_dir(key)
        card = _read_json(os.path.join(directory, "model_card.json"))
        # Read from disk, not from the loaded head: the deployment question is "does this
        # installation carry a local prior", which is true whether or not the model is enabled.
        recal = recalibration.load(directory)
        gate = registry.gate_status(key)
        policy = gate.get("policy") or {}
        mode = str(getattr(settings, "ML_CALIBRATION_MODE", "required") or "required")
        calib_status = recalibration.calibration_status(
            recal, mode=mode, is_probability_head=key not in ("ckd_stage", "ckd_kfre", "ascvd"))
        out.append({
            "key": key,
            "enabled": key in enabled,
            "loaded": head is not None,
            "activation_policy": policy,
            "gate_status": gate.get("status"),
            "validation_status": gate.get("status"),
            "disabled_reason": gate.get("reason") if gate.get("status") == "disabled" else None,
            "gate_reason": gate.get("reason"),
            "remediation": gate.get("remediation"),
            "calibration_status": calib_status,
            "calibration_mode": mode,
            "metadata": head.metadata() if head is not None else (card or {}).get("metadata"),
            "card_available": bool(card) or os.path.exists(os.path.join(directory, "model_card.md")),
            "metrics": (card or {}).get("metrics"),
            "recalibration": None if recal is None else {
                "method": recal["method"],
                "slope": round(recal["slope"], 4),
                "intercept": round(recal["intercept"], 4),
                "threshold": recal["threshold"],
                "fitted_on": recal["fitted_on"],
            },
        })
    return {"schema_version": SCHEMA_VERSION, "models": out}


@router.get("/cards/{key}")
def model_card(key: str, _: User = Depends(get_current_user)) -> dict:
    """The generated markdown card plus its machine-readable twin."""
    if key not in registry.known_models():
        raise HTTPException(status_code=404, detail=f"'{key}' is not a registered model")
    directory = _artifact_dir(key)
    md_path = os.path.join(directory, "model_card.md")
    if not os.path.exists(md_path):
        return {
            "key": key,
            "available": False,
            "reason": ("No model card in the artifact directory. Learned heads get one from "
                       "`python -m app.ml.training.train --task %s`; guideline calculators are "
                       "documented in app/ml/labels.py instead." % key),
        }
    with open(md_path, encoding="utf-8") as handle:
        markdown = handle.read()
    return {"key": key, "available": True, "artifact_dir": directory,
            "markdown": markdown, "card": _read_json(os.path.join(directory, "model_card.json"))}


def _read_json(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    import json

    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


@router.get("/regulatory-status")
def regulatory_status(_: User = Depends(get_current_user)) -> dict:
    from app.ml.regulatory import regulatory_status as _status
    return _status()


@router.get("/drift-summary")
def drift_summary(db: Session = Depends(get_db), _: User = Depends(get_current_user)) -> dict:
    """Recent-population analyte PSI vs training-reference stats (best-effort).

    ponytail: raw reference cohorts are not stored; PSI is computed where a
    reference sample exists (tests/callers), otherwise reported as
    reference_unavailable with the current-population stats only.
    """
    from collections import defaultdict
    from app.ml.drift import reference_sample_for, psi_for, psi_level
    from app.models.entities import ClinicalEntity, ClinicianOverride, RiskAssessment as _RA

    recent = defaultdict(list)
    rows = (db.query(ClinicalEntity)
            .filter(ClinicalEntity.numeric_value.isnot(None))
            .order_by(ClinicalEntity.char_offset_start.desc()).limit(5000).all())
    for r in rows:
        if r.numeric_value is not None:
            recent[r.parameter_name].append(float(r.numeric_value))

    key_by_analyte = {"Hemoglobin": "anemia", "HbA1c": "diabetes", "eGFR": "ckd",
                      "Creatinine": "ckd", "TSH": "thyroid_nhanes"}
    summary = {}
    for analyte, values in recent.items():
        key = key_by_analyte.get(analyte, "anemia")
        stats = reference_sample_for(key, analyte)
        entry = {"n_current": len(values), "level": "insufficient_data"}
        if isinstance(stats, dict) and stats.get("mean") is not None and len(values) >= 10:
            # Reconstruct a reference sample from summary quantiles (uniform grid).
            import numpy as _np
            lo, med, hi = stats.get("min"), stats.get("median"), stats.get("max")
            if lo is not None and hi is not None and med is not None:
                ref = list(_np.linspace(float(lo), float(hi), 200))
                psi = psi_for(ref, values)
                entry = {"psi": round(psi, 6), "level": psi_level(psi),
                         "n_current": len(values), "reference": "training_summary_quantiles"}
        summary[analyte] = entry
    total = db.query(_RA).count()
    abstained = db.query(_RA).filter(_RA.abstained.is_(True)).count()
    overrides = db.query(ClinicianOverride).count()
    return {"analytes": summary, "analyte_count": len(summary),
            "assessment_count": total, "override_count": overrides,
            "abstention_rate": round(abstained / total, 6) if total else 0.0,
            "override_rate": round(overrides / total, 6) if total else 0.0}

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
        out.append({
            "key": key,
            "enabled": key in enabled,
            "loaded": head is not None,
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

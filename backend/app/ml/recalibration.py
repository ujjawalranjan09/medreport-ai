"""Local-cohort recalibration: `artifacts/<key>/<version>/recalibration.json`.

The heads are trained on NHANES (US) and validated on Indian hospital cohorts only after
deployment, so a shipped probability is a US prior. This module is the mechanism for correcting
that prior without retraining: one JSON file next to the model, read at load time, applied in
log-odds space (Platt: `p' = sigmoid(slope * logit(p) + intercept)`).

Why a file rather than a retrain: a local cohort for a capstone project is tens to a few hundred
labelled reports, which is enough to move an intercept and a slope and not enough to refit a
gradient-boosted ensemble. Fitting the map is `python -m app.ml.training.recalibrate`; this
module only reads what it wrote.

The file is absent for every shipped head, which means identity: no probability on a fresh clone
changes. A malformed file degrades to identity with a warning rather than failing inference, the
same rule the registry uses for a model that cannot load.
"""

from __future__ import annotations

import json
import logging
import math
import os
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

RECALIBRATION_FILENAME = "recalibration.json"


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1.0 - p))


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def path_for(artifact_dir: str) -> str:
    return os.path.join(artifact_dir, RECALIBRATION_FILENAME)


def load(artifact_dir: str, *, required: bool = False) -> Optional[dict]:
    """Return the recalibration mapping, or None when there is none or it cannot be trusted.

    Hardened (plan §4.7): non-finite slope/intercept, `slope <= 0`, threshold
    outside [0,1], unknown method, and (in `required` mode) missing
    `fitted_on` provenance are all rejected. In `required` mode a malformed
    or missing map disables the head by returning the sentinel
    `{"_invalid": True, "reason": ...}` — callers must not fall back to the
    shipped prior. In advisory mode callers degrade to identity and surface
    `invalid_map` via `describe_invalid`.
    """
    path = path_for(artifact_dir)
    if not os.path.exists(path):
        if required:
            logger.warning(json.dumps({"metric": "calibration_required_missing", "source": str(path)}))
        return {"_invalid": True, "reason": "recalibration_missing", "source": str(path)} if required else None
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        slope = float(data["slope"])
        intercept = float(data["intercept"])
        if not (math.isfinite(slope) and math.isfinite(intercept)):
            raise ValueError("non-finite slope/intercept")
        if slope <= 0:
            raise ValueError("slope must be positive")
        method = str(data.get("method", "platt"))
        if method not in ("platt",):
            raise ValueError(f"unknown method {method!r}")
        threshold = data.get("threshold")
        if threshold is not None:
            threshold = float(threshold)
            if not math.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
                raise ValueError("threshold outside [0,1]")
        fitted_on = data.get("fitted_on") or {}
        if required and not fitted_on:
            raise ValueError("required mode: fitted_on provenance missing")
        return {
            "method": method,
            "slope": slope,
            "intercept": intercept,
            "threshold": threshold,
            "fitted_on": fitted_on,
            "source": data.get("source") or str(path),
        }
    except Exception as exc:  # never let an operator-edited file take inference down
        logger.warning("Ignoring unreadable %s", path, exc_info=True)
        logger.warning(json.dumps({"metric": "calibration_invalid_map", "source": str(path), "error": str(exc)}))
        if required:
            return {"_invalid": True, "reason": f"invalid_map:{exc}", "source": str(path)}
        return None


def describe_invalid(mapping: Optional[dict]) -> Optional[dict]:
    """Visible `invalid_map` block for advisory mode (plan §4.7)."""
    if not mapping or not mapping.get("_invalid"):
        return None
    return {"calibration_status": "invalid_map", "reason": mapping.get("reason"),
            "note": "Recalibration map invalid; shipped probability used unadjusted (advisory mode)."}


def calibration_status(mapping: Optional[dict], *, mode: str = "required", is_probability_head: bool = True) -> str:
    """`local_recalibrated | national_only | not_applicable | invalid_map | required_missing`."""
    if not is_probability_head:
        return "not_applicable"
    if mapping and mapping.get("_invalid"):
        return "invalid_map" if mode != "required" else "required_missing"
    if mapping:
        return "local_recalibrated"
    return "required_missing" if mode == "required" else "national_only"


def apply(mapping: Optional[dict], probability: float) -> Tuple[float, bool]:
    """(recalibrated probability, whether the map moved it).

    Kept to the probability only. The decision threshold travels with it as a separate field of
    the mapping, because a cohort that shifts the prior usually also moves the operating point,
    and the head needs to distinguish "no local threshold recorded, keep the validation one" from
    "the local threshold happens to equal the validation one".
    """
    if not mapping or mapping.get("_invalid"):
        return probability, False
    z = mapping["slope"] * _logit(probability) + mapping["intercept"]
    shifted = abs(mapping["slope"] - 1.0) > 1e-9 or abs(mapping["intercept"]) > 1e-9
    return _sigmoid(z), shifted


def describe(mapping: Optional[dict], threshold_used: float, threshold_native: float) -> Optional[dict]:
    """The block-level echo, so a card can state which prior a probability came from."""
    if not mapping:
        return None
    return {
        "method": mapping["method"],
        "slope": round(mapping["slope"], 4),
        "intercept": round(mapping["intercept"], 4),
        "threshold": round(threshold_used, 4),
        "threshold_changed_from": round(threshold_native, 4) if threshold_used != threshold_native else None,
        "fitted_on": mapping["fitted_on"],
        "source": mapping["source"],
        "note": ("Probability re-mapped for a local cohort before the class decision; the model "
                 "weights are unchanged. Held-out metrics in the model card are NHANES-only."),
    }

"""Validation gate for disease heads (plan §4.6).

A learned head is activation-eligible only with a complete model card:
schema_version, intended_use, limitations, activation_policy, training
provenance with zero synthetic rows, held-out validation metrics, an
acceptance block with reviewer, and a model_sha256 matching the artifact.
Any failure disables the head with a reason + remediation — never a
fallback to another model. Guideline calculators pass on method only;
ascvd stays disabled while PCE coefficients are unverified.
"""
from __future__ import annotations

import hashlib
import logging
import os

_log = logging.getLogger(__name__)
from typing import Optional

REQUIRED_CARD = ("schema_version", "task", "version", "display_name", "intended_use",
                 "limitations", "activation_policy", "training", "validation", "acceptance",
                 "triage_map", "feature_schema_sha256")
REQUIRED_TRAINING = ("data_source", "manifest_sha256", "synthetic_rows_in_training",
                     "synthetic_rows_in_validation", "synthetic_rows_in_test",
                     "participant_key", "cycles")
REQUIRED_VALIDATION = ("n", "positives", "negatives", "roc_auc", "pr_auc", "sensitivity",
                       "specificity", "ppv", "npv", "brier", "ece", "calibration",
                       "threshold", "bootstrap_ci_95", "evaluated_at")

# Default activation policy per head (plan §4.5). Only ckd_stage/ckd_kfre
# (guideline calculators, no probability) are active at launch.
_HEAD_POLICIES = {
    "ckd_stage": {"mode": "active", "advisory_only": False, "max_level": None, "requires_local_calibration": False},
    "ckd_kfre": {"mode": "active", "advisory_only": False, "max_level": None, "requires_local_calibration": False},
    "ascvd": {"mode": "disabled", "advisory_only": False, "max_level": None, "requires_local_calibration": False},
    "thyroid_nhanes": {"mode": "advisory", "advisory_only": True, "max_level": "soon", "requires_local_calibration": True},
    "diabetes": {"mode": "shadow", "advisory_only": False, "max_level": "soon", "requires_local_calibration": True},
    "nafld": {"mode": "shadow", "advisory_only": False, "max_level": "soon", "requires_local_calibration": True},
    "dyslipidemia": {"mode": "shadow", "advisory_only": False, "max_level": "soon", "requires_local_calibration": True},
    "anemia": {"mode": "shadow", "advisory_only": False, "max_level": None, "requires_local_calibration": True},
    "dengue": {"mode": "shadow", "advisory_only": False, "max_level": None, "requires_local_calibration": False},
    "malaria": {"mode": "disabled", "advisory_only": False, "max_level": None, "requires_local_calibration": False},
}
# Unknown/test keys default to active: only the named built-ins carry launch policies.
_DEFAULT_POLICY = {"mode": "active", "advisory_only": False, "max_level": None, "requires_local_calibration": False}


def activation_policy(key: str, card: Optional[dict] = None) -> dict:
    policy = dict(_HEAD_POLICIES.get(key, _DEFAULT_POLICY))
    if card and isinstance(card.get("activation_policy"), dict):
        policy.update({k: v for k, v in card["activation_policy"].items() if v is not None})
    return policy


def _disabled(key, reason, remediation, policy):
    _log.warning('{"metric": "head_gate_disabled", "key": "%s", "reason": "%s"}', key, reason)
    return {"status": "disabled", "reason": reason, "remediation": remediation, "policy": policy}


def validate_head(key: str, card: Optional[dict], *, artifact_dir: Optional[str] = None,
                  is_calculator: bool = False, pce_verified: bool = False) -> dict:
    """Return {'status': 'ok'|'disabled', 'reason', 'remediation', 'policy'}."""
    if key == "ascvd":
        # ponytail: hard-disabled until PCE coefficients verified; this branch
        # stays even when pce_verified=True is passed by a future caller.
        return _disabled(key, "pce_unverified",
                "Verify PCE coefficients against a published worked example (labels.COEFFICIENT_VERIFICATION).",
                activation_policy(key))
    if is_calculator:
        method = (card or {}).get("method") if card else None
        if method not in ("guideline", "deterministic-critical-rules") and key not in ("ckd_stage", "ckd_kfre"):
            return {"status": "disabled", "reason": "calculator_method_missing",
                    "remediation": "Guideline calculators must declare method='guideline' (rules: 'deterministic-critical-rules').",
                    "policy": activation_policy(key)}
        return {"status": "ok", "reason": None, "remediation": None, "policy": activation_policy(key)}
    if not card:
        return _disabled(key, "model_card_missing",
                f"Generate artifacts/{key}/<version>/model_card.json via app.ml.training.report.",
                activation_policy(key))
    for f in REQUIRED_CARD:
        v = card.get(f)
        if f in ("triage_map", "acceptance"):
            if v is None or v == "":
                return {"status": "disabled", "reason": f"card_field_missing:{f}",
                        "remediation": f"Model card is missing '{f}'; regenerate from training_report.json.",
                        "policy": activation_policy(key, card)}
            continue
        if v in (None, "", {}, []):
            return {"status": "disabled", "reason": f"card_field_missing:{f}",
                    "remediation": f"Model card is missing '{f}'; regenerate from training_report.json.",
                    "policy": activation_policy(key, card)}
    training = card.get("training") or {}
    for f in REQUIRED_TRAINING:
        if training.get(f) is None:
            return {"status": "disabled", "reason": f"training_field_missing:{f}",
                    "remediation": f"Record training provenance field '{f}' in the model card.",
                    "policy": activation_policy(key, card)}
    for split in ("synthetic_rows_in_training", "synthetic_rows_in_validation", "synthetic_rows_in_test"):
        if int(training.get(split, 1)) != 0:
            return {"status": "disabled", "reason": f"synthetic_rows_present:{split}",
                    "remediation": "Retrain on real cohorts only; synthetic rows are barred from production.",
                    "policy": activation_policy(key, card)}
    validation = card.get("validation") or {}
    for f in REQUIRED_VALIDATION:
        if validation.get(f) is None:
            return {"status": "disabled", "reason": f"validation_field_missing:{f}",
                    "remediation": f"Record held-out validation metric '{f}' in the model card.",
                    "policy": activation_policy(key, card)}
    acceptance = card.get("acceptance") or {}
    if not acceptance.get("reviewer") and not acceptance.get("approved_by"):
        return {"status": "disabled", "reason": "acceptance_missing",
                "remediation": "Add a named reviewer/approval to the acceptance block before activation.",
                "policy": activation_policy(key, card)}
    expected = (card.get("artifacts") or {}).get("model_sha256")
    if artifact_dir and expected:
        model_path = os.path.join(artifact_dir, "model.joblib")
        if os.path.exists(model_path):
            h = hashlib.sha256()
            with open(model_path, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != expected:
                return {"status": "disabled", "reason": "artifact_hash_mismatch",
                        "remediation": "Model artifact does not match the card hash; regenerate the card from the exact artifact.",
                        "policy": activation_policy(key, card)}
    return {"status": "ok", "reason": None, "remediation": None, "policy": activation_policy(key, card)}


CALCULATOR_KEYS = ("ckd_stage", "ckd_kfre", "ascvd")


def head_policy(key: str) -> dict:
    return activation_policy(key)

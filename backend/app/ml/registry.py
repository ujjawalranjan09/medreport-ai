"""Lazy disease-model registry.

Adding a model is a decorator plus an entry in ML_ENABLED_MODELS. Nothing here
imports a model module at package import time: DengueService previously trained
DengueNet on import (dengue_model.py:494), which is why the test suite spent ~30s
per collection. `load` paths are import strings resolved on first use and cached.
"""

from __future__ import annotations

import importlib
import logging
import os
import threading
from typing import Callable, Optional

from app.ml.base import STATUS_DISABLED, BaseDiseaseModel
from app.core.config import settings

logger = logging.getLogger(__name__)

# key -> (module path, attribute name) or a factory callable.
_ENTRIES: dict[str, tuple[str, str] | Callable[[], BaseDiseaseModel]] = {}
_INSTANCES: dict[str, BaseDiseaseModel] = {}
_LOADED: set[str] = set()
_LOCK = threading.RLock()


def register(key: str, loader: tuple[str, str] | Callable[[], BaseDiseaseModel]):
    """Declare a model. `loader` is ("app.ml.anemia_model", "anemia_classifier")
    or a zero-arg factory; neither runs until get_model() is called."""
    _ENTRIES[key] = loader
    return loader


def known_models() -> list[str]:
    return sorted(_ENTRIES)


def enabled_models() -> list[str]:
    from app.core.config import settings

    configured = [k.strip() for k in str(settings.ML_ENABLED_MODELS).split(",") if k.strip()]
    return [k for k in configured if k in _ENTRIES] or configured


def get_model(key: str) -> Optional[BaseDiseaseModel]:
    """Resolve and load one model, or return None if it is not registered."""
    with _LOCK:
        if key in _INSTANCES:
            return _INSTANCES[key]
        entry = _ENTRIES.get(key)
        if entry is None:
            logger.warning("ML model '%s' is not registered", key)
            return None
        try:
            if callable(entry):
                instance = entry()
            else:
                module_path, attr = entry
                instance = getattr(importlib.import_module(module_path), attr)
            if key not in _LOADED:
                instance.load()
                _LOADED.add(key)
            _gate(key, instance)
            _INSTANCES[key] = instance
            return instance
        except FileNotFoundError as exc:
            logger.error("ML model '%s' artifact missing: %s", key, exc)
            return None
        except Exception:  # a broken model must not take down the pipeline
            logger.exception("ML model '%s' failed to load", key)
            return None


_BUILTIN_KEYS = {"dengue", "malaria", "anemia", "diabetes", "ckd_stage", "ckd_kfre",
               "ascvd", "nafld", "dyslipidemia", "thyroid_nhanes"}
_GATE_FAILURES: dict[str, dict] = {}


def _gate(key: str, instance) -> None:
    """Validation gate (plan §4.6). Built-in registrations are gated; test-only
    registrations (fake heads without artifact machinery) are exempt. A failure
    is recorded for /ml/metadata and the instance is marked disabled in place."""
    if key not in _BUILTIN_KEYS:
        return
    from app.ml import validation as V
    is_calc = key in V.CALCULATOR_KEYS
    card = getattr(instance, "card", None) or getattr(instance, "model_card", None)
    artifact_dir = None
    if hasattr(instance, "artifact_dir"):
        try:
            artifact_dir = instance.artifact_dir()
        except Exception:
            artifact_dir = None
    if key in ("dengue", "malaria"):
        # Legacy heads: require explicit zero-synthetic manifest in model_info.
        info = getattr(getattr(instance, "_clf", None), "model_info", {}) or {}
        ok = info.get("synthetic_rows_in_training") == 0
        result = {"status": "ok" if ok else "disabled",
                  "reason": None if ok else "legacy_synthetic_manifest_missing",
                  "remediation": None if ok else "Write a zero-synthetic manifest (synthetic_rows_in_training: 0) for this legacy head.",
                  "policy": V.activation_policy(key)}
        # malaria: disabled until manifest exists (plan §4.5)
        if key == "malaria" and ok:
            result = {"status": "disabled", "reason": "malaria_manifest_pending",
                      "remediation": "Malaria stays disabled until fallback removal is verified and a zero-synthetic manifest is written.",
                      "policy": V.activation_policy(key)}
    else:
        result = V.validate_head(key, card if isinstance(card, dict) else None,
                                 artifact_dir=artifact_dir, is_calculator=is_calc)
    if result["status"] != "ok":
        _GATE_FAILURES[key] = result
        try:
            instance._gate_disabled = result
        except Exception:
            pass
    else:
        _GATE_FAILURES.pop(key, None)


def gate_status(key: str) -> dict:
    from app.ml import validation as V
    if key in _GATE_FAILURES:
        return _GATE_FAILURES[key]
    # Pre-load honesty: validate the on-disk card without loading the model,
    # so /ml/metadata never reports ok for a head that would fail the gate.
    if key in _BUILTIN_KEYS and key not in ("dengue", "malaria"):
        import glob as _glob
        import json as _json
        cards = sorted(_glob.glob(os.path.join(settings.ML_ARTIFACT_DIR, key, "*", "model_card.json")))
        card = None
        if cards:
            try:
                card = _json.load(open(cards[-1], encoding="utf-8"))
            except Exception:
                card = None
        res = V.validate_head(key, card, artifact_dir=os.path.dirname(cards[-1]) if cards else None,
                              is_calculator=key in V.CALCULATOR_KEYS)
        if res["status"] != "ok":
            _GATE_FAILURES[key] = res
        return res
    return {"status": "ok", "reason": None, "remediation": None, "policy": V.activation_policy(key)}


def warm_all() -> dict[str, bool]:
    return {key: get_model(key) is not None for key in enabled_models()}


def reset() -> None:
    """Drop cached instances (tests, retrain flows)."""
    _GATE_FAILURES.clear()
    with _LOCK:
        _INSTANCES.clear()
        _LOADED.clear()


def disabled_block(key: str) -> dict:
    return {
        "status": STATUS_DISABLED,
        "model_version": key,
        "note": "Model is registered but not listed in ML_ENABLED_MODELS.",
    }


# Built-in entries. Dengue/malaria resolve through adapters.py, which gives the
# pre-registry singletons the BaseDiseaseModel contract without rewriting them; the
# singletons themselves stay importable for the existing model-info routers.
register("dengue", ("app.ml.adapters", "dengue_head"))
register("malaria", ("app.ml.adapters", "malaria_head"))
register("anemia", ("app.ml.anemia_model", "anemia_classifier"))
# Guideline equations ride the same registry as the learned heads: same abstention contract,
# same triage vocabulary, but the result block carries no probability.
register("ckd_stage", ("app.ml.calculators", "ckd_stage_calculator"))
register("ckd_kfre", ("app.ml.calculators", "ckd_kfre_calculator"))
register("ascvd", ("app.ml.calculators", "ascvd_calculator"))
# Learned lab-panel heads (plan P3). thyroid_uci is deliberately absent: 215 rows of legacy
# assays is a benchmark cohort, and it must not be reachable from a real report.
register("diabetes", ("app.ml.lab_models", "glycemic_head"))
register("nafld", ("app.ml.lab_models", "nafld_head"))
register("dyslipidemia", ("app.ml.lab_models", "dyslipidemia_head"))
register("thyroid_nhanes", ("app.ml.lab_models", "thyroid_nhanes_head"))

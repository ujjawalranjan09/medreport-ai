"""Lazy disease-model registry.

Adding a model is a decorator plus an entry in ML_ENABLED_MODELS. Nothing here
imports a model module at package import time: DengueService previously trained
DengueNet on import (dengue_model.py:494), which is why the test suite spent ~30s
per collection. `load` paths are import strings resolved on first use and cached.
"""

from __future__ import annotations

import importlib
import logging
import threading
from typing import Callable, Optional

from app.ml.base import STATUS_DISABLED, BaseDiseaseModel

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
            _INSTANCES[key] = instance
            return instance
        except FileNotFoundError as exc:
            logger.error("ML model '%s' artifact missing: %s", key, exc)
            return None
        except Exception:  # a broken model must not take down the pipeline
            logger.exception("ML model '%s' failed to load", key)
            return None


def warm_all() -> dict[str, bool]:
    return {key: get_model(key) is not None for key in enabled_models()}


def reset() -> None:
    """Drop cached instances (tests, retrain flows)."""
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

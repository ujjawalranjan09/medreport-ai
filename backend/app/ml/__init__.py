"""
ML Module — Disease-Specific Classifiers
==========================================
Exports (resolved lazily on first attribute access):
  - dengue_classifier   : DengueNet ensemble (XGBoost + RF + GB)
  - malaria_classifier  : MalariaNet dual-stage ensemble (LogReg + ExtraTrees + XGBoost for detection; XGBoost + RF + GB for severity)
  - disease_ml_service  : Orchestration service (use this in pipeline)

Nothing is imported at package load: importing app.ml.labels must not pull in
shap, catboost and two fitted ensembles. Prefer app.ml.registry.get_model(key)
for new code.
"""

from importlib import import_module

_LAZY_ATTRS = {
    "dengue_classifier": ("app.ml.dengue_model", "dengue_classifier"),
    "malaria_classifier": ("app.ml.malaria_model", "malaria_classifier"),
    "disease_ml_service": ("app.ml.disease_ml_service", "disease_ml_service"),
}

__all__ = list(_LAZY_ATTRS)


def __getattr__(name: str):
    target = _LAZY_ATTRS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr = target
    return getattr(import_module(module_name), attr)


def __dir__():
    return sorted(set(__all__) | set(globals()))

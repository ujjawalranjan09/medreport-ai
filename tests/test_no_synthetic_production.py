"""No synthetic-trained model in the production serving path (plan §9)."""
import inspect
import os
import re

ROOT = os.path.join(os.path.dirname(__file__), "..", "backend", "app")


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


def test_risk_service_has_no_synthetic_training():
    src = _read("services/risk_service.py")
    src = src.replace("shap_explanations", "")  # compat payload key, not the explainer lib
    for bad in ("XGBClassifier", "xgboost", "TreeExplainer", "shap", "NORMAL_DEFAULTS",
                "make_classification", "synthetic", "np.random"):
        assert bad.lower() not in src.lower(), bad


def test_risk_service_constructs_without_training():
    import app.services.risk_service as rs
    src = inspect.getsource(rs.RiskScoringService.__init__)
    assert "fit" not in src and "train" not in src.lower()


def test_no_synthetic_fallback_callable_in_malaria():
    src = _read("ml/malaria_model.py")
    assert "_synthetic_fallback()" not in src.split("def _synthetic_fallback")[1][:600] or \
        "retired" in src.lower()
    # the generator body must raise, not synthesize rows
    assert "np.random" not in src.split("def _synthetic_fallback")[1].split("def ")[0]


def test_runtime_training_guards_present():
    for rel in ("ml/dengue_model.py", "ml/malaria_model.py"):
        assert "ML_ALLOW_RUNTIME_TRAINING" in _read(rel), rel


def test_pipeline_uses_deterministic_service():
    src = _read("services/pipeline_worker.py")
    assert "calculate_hybrid_risk" not in src
    assert "risk_service.assess" in src


def test_ascvd_disabled_and_thyroid_uci_unregistered():
    from app.ml import registry, validation
    assert "thyroid_uci" not in registry.known_models()
    r = validation.validate_head("ascvd", None, is_calculator=True)
    assert r["status"] == "disabled" and r["reason"] == "pce_unverified"


def test_no_synthetic_in_serving_modules():
    offenders = []
    for rel in ("services/risk_service.py", "ml/rule_triage.py", "ml/critical_values.py",
                "ml/validation.py", "ml/recalibration.py"):
        src = _read(rel)
        if re.search(r"make_classification|XGBClassifier\(", src):
            offenders.append(rel)
    assert offenders == []

"""Task 6: legacy heads load-only, strict inputs, no synthetic fallback."""
import inspect

from app.ml.adapters import DengueNetAdapter, MalariaNetAdapter
from app.ml import malaria_model, dengue_model
from app.core.config import settings


def test_runtime_training_off_by_default():
    assert settings.ML_ALLOW_RUNTIME_TRAINING is False
    assert settings.ML_HEAD_MODE == "shadow"
    assert settings.ML_CALIBRATION_MODE == "required"


def test_malaria_synthetic_fallback_retired():
    src = inspect.getsource(malaria_model._synthetic_fallback)
    assert "raise" in src
    assert "default_rng" not in src and "np.random" not in src and "make_classification" not in src


def test_dengue_strict_inputs_exact_missing():
    a = DengueNetAdapter()
    chk = a.check_inputs({"Platelet Count": 95})
    assert not chk.ok
    assert "Hematocrit" in chk.missing_required
    assert a.check_inputs({f: 1.0 for f in a.required_features}).ok


def test_dengue_serology_requires_both():
    a = DengueNetAdapter()
    lab = {f: 1.0 for f in a.required_features}
    lab["NS1 Antigen"] = 1.0
    chk = a.check_inputs(lab)
    assert not chk.ok and "Dengue IgM" in chk.missing_required


def test_malaria_strict_inputs():
    a = MalariaNetAdapter()
    chk = a.check_inputs({"Hemoglobin": 12})
    assert not chk.ok
    assert "Platelet Count" in chk.missing_required
    assert a.check_inputs({f: 1.0 for f in a.required_features}).ok


def test_no_default_fill_in_adapters():
    import app.ml.adapters as ad
    src = chr(10).join(inspect.getsource(o) for o in (ad.DengueNetAdapter, ad.MalariaNetAdapter, ad._LegacyAdapter))
    assert "DENGUE_DEFAULTS" not in src
    assert "_fill" not in src

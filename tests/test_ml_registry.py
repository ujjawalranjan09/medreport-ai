"""Registry behaviour: laziness, resolution, failure containment.

These run without a single trained artifact. Anything that needs `model.joblib` belongs in the
model tests, not here - the registry's job is to never let a missing or broken model become a
pipeline failure.
"""

import os
import sys

import pytest

from app.ml import registry
from app.ml.adapters import DengueNetAdapter, MalariaNetAdapter
from app.ml.base import STATUS_DISABLED, STATUS_OK, BaseDiseaseModel

BACKEND_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))

EXPECTED_KEYS = {"dengue", "malaria", "anemia", "diabetes", "ckd_stage", "ckd_kfre",
                 "ascvd", "nafld", "dyslipidemia", "thyroid_nhanes"}


class _NeverLoads(BaseDiseaseModel):
    key = "boom"
    display_name = "BoomNet"

    def load(self):
        raise RuntimeError("artifact corrupt")

    def predict(self, lab, explain=True):  # pragma: no cover - load fails first
        return {"status": STATUS_OK}


def test_every_planned_head_is_registered():
    assert EXPECTED_KEYS <= set(registry.known_models())


def test_thyroid_uci_stays_out_of_the_registry():
    """A 215-row legacy assay cohort is a benchmark, not something a real report may score
    against; it must not be reachable by adding it to ML_ENABLED_MODELS either."""
    assert "thyroid_uci" not in registry.known_models()
    assert registry.get_model("thyroid_uci") is None


def test_importing_the_registry_does_not_import_a_model_module():
    """Checked in a fresh interpreter: by the time this file runs, other tests have legitimately
    imported the model modules, and `sys.modules` cannot be un-touched. Laziness is what keeps
    collection off the 30-second DengueNet training path, so it has to be asserted somewhere."""
    import subprocess

    probe = (
        "import sys; import app.ml.registry as r;"
        "leaked=[m for m in ('app.ml.dengue_model','app.ml.anemia_model','app.ml.lab_models',"
        "'app.ml.calculators','app.ml.adapters','app.ml.malaria_model')"
        "if m in sys.modules]; print(','.join(leaked))"
    )
    env = dict(os.environ, PYTHONPATH=BACKEND_ROOT)
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "", f"registry import pulled in: {out.stdout.strip()}"


def test_unknown_key_returns_none_without_raising():
    assert registry.get_model("not_a_model") is None


def test_a_failing_load_is_contained(ml_registry):
    ml_registry.register("boom", lambda: _NeverLoads())
    assert ml_registry.get_model("boom") is None


class _LoadsFine(BaseDiseaseModel):
    key = "fine"
    display_name = "FineNet"

    def load(self):
        return None

    def predict(self, lab, explain=True):
        return {"status": STATUS_OK, "triage_level": "routine"}


def test_instances_are_cached_until_reset(ml_registry):
    built = []

    def factory():
        built.append(1)
        return _LoadsFine()

    ml_registry.register("fine", factory)
    ml_registry.get_model("fine")
    ml_registry.get_model("fine")
    assert len(built) == 1, "the factory ran twice; instances are not cached"
    ml_registry.reset()
    assert ml_registry._INSTANCES == {}


def test_a_head_that_never_loads_is_never_cached(ml_registry):
    """The corollary, and the reason load failures are not swallowed into _INSTANCES: a model
    whose artifact is missing must be retried after a retrain instead of staying None."""
    ml_registry.register("boom", lambda: _NeverLoads())
    assert ml_registry.get_model("boom") is None
    assert "boom" not in ml_registry._INSTANCES
    assert "boom" not in ml_registry._LOADED


def test_enabled_models_follows_configuration(ml_registry, monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "ML_ENABLED_MODELS", "dengue, anemia,ghost_key", raising=False)
    assert ml_registry.enabled_models() == ["dengue", "anemia"]
    monkeypatch.setattr(settings, "ML_ENABLED_MODELS", "", raising=False)
    assert ml_registry.enabled_models() == []


def test_warm_all_reports_per_key_without_raising(ml_registry, monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "ML_ENABLED_MODELS", "dengue,boom", raising=False)
    ml_registry.register("boom", lambda: _NeverLoads())
    warmed = ml_registry.warm_all()
    assert set(warmed) == {"dengue", "boom"}
    assert warmed["boom"] is False


def test_disabled_block_is_distinguishable_from_an_abstention():
    block = registry.disabled_block("anemia")
    assert block["status"] == STATUS_DISABLED
    assert "ML_ENABLED_MODELS" in block["note"]
    assert "missing_required" not in block, "a disabled head has no panel opinion to report"


def test_adapter_gives_dengue_the_base_contract():
    """The registry needs load(); the pre-registry singletons only had ensure_ready()."""
    head = registry.get_model("dengue")
    assert head is not None, "the dengue adapter failed to resolve"
    assert isinstance(head, BaseDiseaseModel)
    assert head.canonical_inputs is False, "DengueNet vectors are per-cumm and positional"


class _LegacyStub:
    """Stands in for DengueNet/MalariaNet so the adapter's output contract is testable
    without loading a training cache."""

    threshold_cbc = 0.5
    threshold = 0.5

    def __init__(self, severity_label):
        self.severity_label = severity_label

    def predict(self, lab, species_hint=None, explain=True):
        return {"predicted_grade": 3, "severity_label": self.severity_label,
                "class_probabilities": {"No Dengue": 0.0, "3": 100.0},
                "detection_probability": 97.0, "shap_explanations": [],
                "panic_alerts": ["Platelets < 100k"], "who_severe_criteria_met": [],
                "clinical_flags": [], "needs_urgent_care": True}


@pytest.mark.parametrize("adapter_cls,grade_label", [
    (DengueNetAdapter, "Severe Dengue / DSS"),
    (MalariaNetAdapter, "Severe Malaria"),
])
def test_who_heads_publish_the_grade_and_its_name(adapter_cls, grade_label):
    """`predicted_class` must stay the grade because it keys `triage_map` and the model card;
    the generic card prints `predicted_class_label`, which used to render a bare "3"."""
    head = adapter_cls()          # a fresh instance: the registry singleton stays untrained
    head._clf = _LegacyStub(grade_label)
    full = {"Platelet Count": 95, "Hemoglobin": 11.2, "Hematocrit": 34.0,
            "WBC Count": 3.1, "Neutrophil Pct": 78, "Lymphocyte Pct": 14,
            "Parasite Index": 2.1, "SGPT": 40, "SGOT": 35, "Blood Urea Nitrogen": 12,
            "Serum Bilirubin": 0.8, "MPV": 10.5, "PDW": 15.2, "NS1 Antigen": 1, "Dengue IgM": 0}
    block = head.predict(full, explain=False)
    assert block["status"] == STATUS_OK
    assert block["predicted_class"] == "3"
    assert block["predicted_class"] in head.triage_map
    assert block["predicted_class_label"] == grade_label
    assert block["triage_level"] == head.triage_for(block["predicted_class"])


def test_the_two_artifact_roots_are_the_same_directory(monkeypatch):
    """`core/config.py` and `training/common.py` each derive the artifact root, and the card
    router reads the settings one while the heads read the training one. When the default
    gained an extra ".." the heads still loaded but every card reported card_available=false,
    so the divergence is invisible to inference and obvious to a reader of /ml/metadata."""
    from app.core import config as config_module
    from app.ml.training import common as training_common

    monkeypatch.delenv("ML_ARTIFACT_DIR", raising=False)
    default = config_module.Settings.model_fields["ML_ARTIFACT_DIR"].default
    assert os.path.abspath(default) == os.path.abspath(training_common.ARTIFACT_DIR)

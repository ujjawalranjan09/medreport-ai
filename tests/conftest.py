import json
import os
import sys
import tempfile

import pytest

BACKEND_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if BACKEND_ROOT not in sys.path:
    sys.path.insert(0, BACKEND_ROOT)

# Must be set before app.core.config is imported so the engines bind to an isolated database.
os.environ["DATABASE_URL"] = os.environ.get(
    "TEST_DATABASE_URL",
    "sqlite:///" + os.path.join(tempfile.mkdtemp(prefix="medreport_test_"), "test.db").replace("\\", "/"),
)

# PHI compliance tests: isolated keys, external LLM off. Assignment (not
# setdefault) so a developer's real KMS/LLM environment never leaks in.
os.environ["EXTERNAL_LLM_MODE"] = "disabled"
os.environ["PHI_VAULT_PROVIDER"] = "local"
os.environ["PHI_VAULT_ACTIVE_KEY_ID"] = "test-v1"
os.environ["PHI_VAULT_LOCAL_KEYS"] = json.dumps(
    {"test-v1": "11" * 32, "test-v2": "22" * 32}
)


@pytest.fixture(scope="session", autouse=True)
def _schema():
    """Create the tables once per session.

    `app/main.py` calls create_all at import time, so a test that touches the database only
    passed when another file happened to import the app first. Running one file, or letting CI
    split the suite, turned that into `no such table: audit_logs`.
    """
    from app.core.database import Base, engine
    import app.models.entities  # noqa: F401  (registers the tables on Base.metadata)

    Base.metadata.create_all(bind=engine)
    yield


@pytest.fixture
def ml_registry():
    """An isolated registry view for orchestration tests.

    Yields the registry module with its entry table snapshotted, so a test can `register()` a
    stub under a real or invented key without leaking into the rest of the suite. Nothing here
    touches artifacts or training data: the point is to test the envelope, not the models.
    """
    from app.ml import registry

    saved = dict(registry._ENTRIES)
    registry.reset()
    try:
        yield registry
    finally:
        registry._ENTRIES.clear()
        registry._ENTRIES.update(saved)
        registry.reset()


@pytest.fixture
def fake_model():
    """Factory for a head that returns a canned block, so abstentions and errors are testable
    without a trained artifact on disk."""
    from app.ml.base import STATUS_OK, BaseDiseaseModel

    class _FakeHead(BaseDiseaseModel):
        key = "fake"
        display_name = "FakeNet"
        required_features = ("Platelet Count",)

        def __init__(self, block=None, raises=None):
            super().__init__()
            self.block = block or {"status": STATUS_OK, "triage_level": "routine",
                                   "probability": 0.2, "predicted_class": "none"}
            self.raises = raises
            self.seen = None

        def load(self):
            return None

        def predict(self, lab, explain=True):
            self.seen = dict(lab)
            if self.raises:
                raise self.raises
            return dict(self.block)

    return _FakeHead

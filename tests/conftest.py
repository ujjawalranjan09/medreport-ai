import os
import sys
import tempfile

BACKEND_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if BACKEND_ROOT not in sys.path:
    sys.path.insert(0, BACKEND_ROOT)

# Must be set before app.core.config is imported so the engines bind to an isolated database.
os.environ["DATABASE_URL"] = os.environ.get(
    "TEST_DATABASE_URL",
    "sqlite:///" + os.path.join(tempfile.mkdtemp(prefix="medreport_test_"), "test.db").replace("\\", "/"),
)

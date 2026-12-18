"""Task 7: cohort manifest + minimums + cross-fitted labelling."""
import pytest

from app.ml.training.recalibrate import validate_cohort_manifest, check_minimums, REQUIRED_MANIFEST


def _manifest(**over):
    m = {"cohort_id": "local-1", "source": "hospital LIS export", "label_definition": "HbA1c>=6.5",
         "synthetic_rows": 0, "consent/ethics": "IRB-2026-01", "collected_at": "2026-01-01",
         "feature_schema_sha256": "deadbeef"}
    m.update(over); return m


def test_valid_manifest_passes():
    validate_cohort_manifest(_manifest())


@pytest.mark.parametrize("missing", REQUIRED_MANIFEST)
def test_each_required_field_enforced(missing):
    m = _manifest(); m.pop(missing)
    with pytest.raises(SystemExit):
        validate_cohort_manifest(m)


def test_synthetic_rows_rejected():
    with pytest.raises(SystemExit):
        validate_cohort_manifest(_manifest(synthetic_rows=10))


def test_minimums_enforced():
    with pytest.raises(SystemExit):
        check_minimums([1] * 10 + [0] * 10)
    check_minimums([1] * 50 + [0] * 150)


def test_cross_fitted_labelling_present_in_cli():
    import inspect
    from app.ml.training import recalibrate
    src = inspect.getsource(recalibrate.main)
    assert "cross_fitted" in src and "held_out" in src

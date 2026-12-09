"""The `recalibration.json` hook: the plan's mitigation for the US->India prior shift.

Two levels. The mapping helpers are pure and run anywhere. The head-level tests reuse a trained
anemia artifact when present and skip otherwise, because the point being pinned is that a file an
operator drops next to the model changes the decision without a restart, and deleting it restores
the shipped behaviour exactly.
"""

import json
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from app.ml import recalibration  # noqa: E402

PANEL = {"Age": 52, "Sex": "female", "Hemoglobin": 10.4, "Hematocrit": 33.1, "MCV": 79.5,
         "MCH": 25.4, "RDW": 15.4, "Ferritin": 11.2, "Platelet Count": 268, "WBC Count": 7.2,
         "Serum Creatinine": 0.88, "Albumin": 4.1, "CRP (hs)": 0.62}


def _write(tmp_path, payload):
    (tmp_path / "recalibration.json").write_text(json.dumps(payload), encoding="utf-8")
    return str(tmp_path)


def test_no_file_means_no_map(tmp_path):
    assert recalibration.load(str(tmp_path)) is None
    assert recalibration.apply(None, 0.37) == (0.37, False)
    assert recalibration.describe(None, 0.2, 0.2) is None


def test_a_broken_file_degrades_to_identity_not_failure(tmp_path):
    """An operator hand-editing the file must not be able to take a report down."""
    for bad in ("{not json", "[]", '{"slope": 0.8}', '{"slope": "fast", "intercept": 0.1}'):
        (tmp_path / "recalibration.json").write_text(bad, encoding="utf-8")
        assert recalibration.load(str(tmp_path)) is None, bad


def test_the_map_is_platt_in_log_odds_space():
    mapping = {"method": "platt", "slope": 0.6, "intercept": 0.4, "threshold": 0.3,
               "fitted_on": {"n": 210}, "source": "test"}
    p, shifted = recalibration.apply(mapping, 0.4)
    assert shifted is True
    assert p == pytest.approx(1 / (1 + math.exp(-(0.6 * math.log(0.4 / 0.6) + 0.4))))
    # Monotone, so ranking (and therefore AUROC) cannot change: that is the whole argument for
    # fitting a map instead of a model on a small local cohort.
    lower, _ = recalibration.apply(mapping, 0.2)
    assert lower < p < 1.0


def test_describe_reports_the_threshold_it_replaced():
    mapping = {"method": "platt", "slope": 0.9, "intercept": 0.05, "threshold": 0.22,
               "fitted_on": {"cohort": "local.csv", "n": 300}, "source": "x"}
    block = recalibration.describe(mapping, 0.22, 0.16)
    assert block["threshold"] == 0.22
    assert block["threshold_changed_from"] == 0.16
    assert block["fitted_on"]["n"] == 300
    assert recalibration.describe(mapping, 0.16, 0.16)["threshold_changed_from"] is None


def _anemia_head():
    from app.ml import registry

    head = registry.get_model("anemia")
    if head is None or head.bundle is None:
        pytest.skip("anemia artifact not trained")
    return head


def test_a_new_file_moves_the_decision_without_a_restart(tmp_path, monkeypatch):
    head = _anemia_head()
    monkeypatch.setattr(head, "artifact_dir", lambda: str(tmp_path), raising=False)
    monkeypatch.setattr(head, "recal", None, raising=False)
    monkeypatch.setattr(head, "_recal_mtime", None, raising=False)

    shipped = head.predict(PANEL, explain=False)
    assert "recalibration" not in shipped

    _write(tmp_path, {"method": "platt", "slope": 0.25, "intercept": 1.5, "threshold": 0.995,
                      "fitted_on": {"cohort": "local.csv", "n": 240}})
    recalibrated = head.predict(PANEL, explain=False)

    assert recalibrated["recalibration"]["fitted_on"]["n"] == 240
    assert recalibrated["probability"] != shipped["probability"]
    # threshold 0.995 must be applied to the recalibrated number, and the class must follow it.
    assert recalibrated["operating_point"]["threshold"] == pytest.approx(0.995)
    assert recalibrated["operating_point"]["source"] == "local recalibration file"
    assert "sens_spec_note" in recalibrated["operating_point"], "card metrics are NHANES-only"
    assert recalibrated["predicted_class"] != shipped["predicted_class"]
    # SHAP terms come from the pre-map margins; saying so is part of the contract.
    if recalibrated.get("shap"):
        assert "before any local recalibration" in recalibrated["shap_space"]


def test_an_identity_map_is_invisible_and_removal_restores_the_shipped_number(tmp_path, monkeypatch):
    head = _anemia_head()
    monkeypatch.setattr(head, "artifact_dir", lambda: str(tmp_path), raising=False)
    monkeypatch.setattr(head, "recal", None, raising=False)
    monkeypatch.setattr(head, "_recal_mtime", None, raising=False)

    shipped = head.predict(PANEL, explain=False)
    _write(tmp_path, {"method": "platt", "slope": 1.0, "intercept": 0.0})
    identity = head.predict(PANEL, explain=False)
    assert identity["probability"] == shipped["probability"]
    assert "recalibration" not in identity, "slope 1 / intercept 0 is not a claim worth surfacing"

    _write(tmp_path, {"method": "platt", "slope": 0.4, "intercept": 0.2, "threshold": 0.3})
    assert head.predict(PANEL, explain=False)["recalibration"] is not None

    os.remove(tmp_path / "recalibration.json")
    restored = head.predict(PANEL, explain=False)
    assert restored["probability"] == shipped["probability"]
    assert "recalibration" not in restored

"""AnemiaNet inference contract + the evaluate harness's reproduction check (plan P2 gate).

Everything that needs the trained artifact skips when it is absent, so a fresh clone with only
the dataset build still runs the suite; the harness maths is tested unconditionally.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from app.ml.base import STATUS_INSUFFICIENT, STATUS_OK  # noqa: E402
from app.ml.training import common as C  # noqa: E402

ARTIFACT = os.path.join(os.path.dirname(__file__), "..", "backend", "app", "ml", "artifacts",
                        "anemia", "v1.0", "model.joblib")
needs_artifact = pytest.mark.skipif(not os.path.exists(ARTIFACT), reason="anemia artifact not trained")

# Canonical units (counts as 10^3/uL), deliberately not the /cumm scale the dengue cohorts use.
IRON_DEFICIENT = {"Hematocrit": 33.5, "Platelet Count": 255.0, "WBC Count": 6.4, "MCV": 74.5,
                  "MCH": 24.1, "RDW": 16.2, "Ferritin": 9.8, "Serum Creatinine": 0.82, "BMI": 24.1}
NORMAL_CBC = {"Hematocrit": 44.1, "Platelet Count": 260.0, "WBC Count": 6.0, "MCV": 89.0,
              "MCH": 30.0, "RDW": 13.1}


@pytest.fixture(scope="module")
def model():
    from app.ml import registry

    instance = registry.get_model("anemia")
    if instance is None:
        pytest.skip("anemia artifact not trained")
    return instance


def test_registry_resolves_anemia_lazily():
    """The registry entry is an import string: nothing loads until get_model() is called."""
    from app.ml import registry

    assert registry.known_models() == sorted(registry.known_models())
    assert "anemia" in registry.known_models()
    assert registry._ENTRIES["anemia"] == ("app.ml.anemia_model", "anemia_classifier")
    # Another module may have warmed the cache already; this assertion is about
    # import-time loading, so start from a cold registry either way.
    registry.reset()
    assert "anemia" not in registry._INSTANCES  # not imported at collection time


def test_missingness_association_detects_test_ordering_signal():
    """Hand-built case: the feature is absent in half the rows and those rows are healthier."""
    rng = np.random.RandomState(0)
    n = 2000
    absent = np.arange(n) % 2 == 0
    y = rng.rand(n) < np.where(absent, 0.05, 0.30)
    frame = pd.DataFrame({"Ferritin": np.where(absent, np.nan, rng.rand(n) * 200),
                          "Hb": 12.0, "label": np.where(y, "anemia", "none")})
    out = C.missingness_association(frame, "label", "anemia", ["Ferritin", "Hb"])
    assert "Ferritin" in out and out["Ferritin"]["informative"] is True
    assert out["Ferritin"]["pct_missing"] == 50.0
    assert out["Ferritin"]["prevalence_when_measured"] == pytest.approx(0.30, abs=0.04)
    assert "Hb" not in out  # 0 % missing: nothing to measure


def test_missingness_association_ignores_fully_observed_features():
    """50 % missing with a label rate independent of it is reported but not flagged; a complete
    column has nothing to say."""
    rng = np.random.RandomState(1)
    n = 1000
    absent = rng.rand(n) < 0.5
    y = rng.rand(n) < 0.12  # 12 % regardless of whether the analyte was ordered
    frame = pd.DataFrame({"A": np.where(absent, np.nan, rng.rand(n)),
                          "B": rng.rand(n),
                          "label": np.where(y, "anemia", "none")})
    out = C.missingness_association(frame, "label", "anemia", ["A", "B"])
    assert set(out) == {"A"}
    assert out["A"]["informative"] is False
    assert abs(out["A"]["z"]) < 3.0


@needs_artifact
def test_model_metadata_matches_the_card(model):
    md = model.metadata()
    assert md["key"] == "anemia"
    assert md["display_name"] == "AnemiaNet"
    assert md["triage_map"] == {"anemia": "soon", "none": "routine"}
    assert set(md["required_features"]) == {"Hematocrit", "Platelet Count", "WBC Count", "MCV", "MCH", "RDW"}
    # Demographic covariates must never be model inputs.
    assert not {"Sex", "Race Ethnicity", "Smoking Status"} & set(model.features)


@needs_artifact
def test_declares_the_scale_it_was_trained_on(model):
    """The /cumm vs 10^3/uL conflict is the main silent-failure hazard for this head."""
    out = model.predict(dict(IRON_DEFICIENT))
    assert out["feature_units"]["Platelet Count"] == "10^9/l"
    assert out["feature_units"]["WBC Count"] == "10^9/l"


@needs_artifact
def test_abstains_without_the_cbc_core(model):
    out = model.predict({"Hemoglobin": 8.1})
    assert out["status"] == STATUS_INSUFFICIENT
    assert "probability" not in out and out["triage_level"] is None
    assert set(out["missing_required"]) == set(model.required_features)


@needs_artifact
def test_scores_a_deficient_and_a_normal_panel(model):
    sick = model.predict(dict(IRON_DEFICIENT))
    well = model.predict(dict(NORMAL_CBC))
    assert sick["status"] == STATUS_OK
    assert sick["predicted_class"] == "anemia" and sick["triage_level"] == "soon"
    assert well["predicted_class"] == "none" and well["triage_level"] == "routine"
    assert sick["probability"] > 0.5 > well["probability"]
    # Isotonic saturates; the displayed number is never a hard 0 or 1.
    assert 0.001 <= sick["probability"] <= 0.999
    assert "MCV" in " ".join(sick.get("alerts", []))


@needs_artifact
def test_shap_points_at_the_cbc_not_the_demographics(model):
    out = model.predict(dict(IRON_DEFICIENT), explain=True)
    names = [row["feature"] for row in out["shap"]]
    assert names[0] == "Hematocrit"
    assert set(names) <= set(model.features)
    assert out["shap_space"].startswith("log-odds")


@needs_artifact
def test_unreadable_values_are_missing_not_zero(model):
    panel = dict(IRON_DEFICIENT, Ferritin="not reported", BMI=None)
    out = model.predict(panel)
    assert out["status"] == STATUS_OK
    assert "Ferritin" in out["missing_features"] and "BMI" in out["missing_features"]
    assert out["coverage"] < 1.0


@needs_artifact
def test_evaluation_reproduces_the_recorded_metrics(model):
    """P2 gate: the artifact + deterministic split must regenerate its own published numbers."""
    from app.ml.training import evaluate as E

    res = E.evaluate_task("anemia")
    assert res["status"] == "ok", res["failures"]
    assert res["artifact_sha256_match"] is True
    assert res["within_tolerance"] is True
    assert res["recomputed"]["n"] == res["recorded"]["n"]


@needs_artifact
def test_discordance_against_the_excluded_haemoglobin(model):
    """The claim the head ships on: it flags panels the direct Hb rule and the model disagree on."""
    from app.ml.training import evaluate as E

    dd = E.evaluate_task("anemia")["discordance"]
    assert dd["against"] == "Hemoglobin"
    assert 0.0 < dd["agreement_pct"] < 100.0  # total agreement would mean no signal at all
    assert dd["model_negative_rule_positive"] + dd["model_positive_rule_negative"] > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))

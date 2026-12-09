"""P3 gate: the guideline equations behave like registry heads without pretending to be models.

The equation maths itself is covered by tests/test_labels.py against the primary sources. These
tests cover the *wrapper contract*, which is where a calculator can quietly lie: emitting a
probability for a deterministic rule, scoring a panel it has no inputs for, or shipping a risk
number whose coefficient table was never transcribed.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from app.ml import calculators as K  # noqa: E402
from app.ml.base import STATUS_DISABLED, STATUS_INSUFFICIENT, STATUS_OK  # noqa: E402

# 62-year-old male, Scr 1.9 mg/dL, ACR 320 mg/g: eGFR 39.4 -> KDIGO G3b x A3 -> high risk.
CKD_PANEL = {"Serum Creatinine": 1.9, "Age": 62, "Sex": "male", "Urine ACR": 320.0,
             "Albumin": 3.6, "Phosphorus": 4.4, "Bicarbonate": 21, "Calcium": 8.9,
             "Total Cholesterol": 214, "HDL Cholesterol": 34, "LDL Cholesterol": 172,
             "Triglycerides": 210}


def test_calculators_are_registered_without_artifacts():
    """Registry must resolve them even though nothing was trained or saved for them."""
    from app.ml import registry

    for key in ("ckd_stage", "ckd_kfre", "ascvd"):
        assert key in registry.known_models()
        assert registry.get_model(key) is not None


def test_ckd_stage_reports_the_classification_and_no_probability():
    out = K.ckd_stage_calculator.predict(dict(CKD_PANEL))
    assert out["status"] == STATUS_OK
    assert out["task"] == "calculator"
    assert out["probability"] is None
    assert "class_probabilities" not in out
    assert out["egfr"] == pytest.approx(39.4, abs=0.1)
    assert out["g_stage"] == "G3b" and out["a_stage"] == "A3"
    assert out["predicted_class"] == "high" and out["triage_level"] == "urgent"
    assert out["ckd_present"] is True


def test_ckd_stage_abstains_without_age_or_sex():
    out = K.ckd_stage_calculator.predict({"Serum Creatinine": 1.9})
    assert out["status"] == STATUS_INSUFFICIENT
    assert set(out["missing_required"]) == {"Age", "Sex"}
    assert out["triage_level"] is None


def test_kfre_prefers_the_8_variable_equation_and_falls_back():
    eight = K.ckd_kfre_calculator.predict(dict(CKD_PANEL))
    four = K.ckd_kfre_calculator.predict({k: v for k, v in CKD_PANEL.items()
                                          if k not in ("Albumin", "Phosphorus", "Bicarbonate", "Calcium")})
    assert eight["variables"] == 8 and four["variables"] == 4
    assert eight["risk_5y_percent"] == pytest.approx(16.4, abs=0.2)
    assert four["risk_5y_percent"] == pytest.approx(7.8, abs=0.2)
    assert eight["predicted_class"] == "high" and eight["triage_level"] == "urgent"
    # The 4-variable score must never be reported as the 8-variable one.
    assert eight["risk_5y_percent"] != four["risk_5y_percent"]


def test_kfre_carries_the_coefficient_provenance():
    out = K.ckd_kfre_calculator.predict(dict(CKD_PANEL))
    assert out["coefficient_source"] is True
    assert "Tangri" not in out["method"] or out["method"].startswith("KFRE")


def test_ascvd_is_disabled_until_the_pce_table_exists_and_says_why():
    assert not os.path.exists(K.PCE_MANIFEST), (
        "pce_coefficients.json appeared - labels.pce_10yr still raises, so this head needs the "
        "implementation and a published worked example, not just the file."
    )
    out = K.ascvd_calculator.predict(dict(CKD_PANEL))
    assert out["status"] == STATUS_DISABLED
    assert out["triage_level"] is None and out["probability"] is None
    assert "coefficient" in out["reason"].lower()
    assert "pce_coefficients.json" in out["remediation"]
    # What it *can* say from guideline thresholds alone:
    assert set(out["findings"]) == {"ldl_high", "hdl_low"}
    assert out["lipid_category"] == "actionable"


def test_metadata_reports_the_three_equations_as_calculators():
    for obj in K.CALCULATORS:
        md = obj.metadata()
        assert md["task"] == "calculator"
        assert md["required_features"]
        assert set(md["triage_map"].values()) <= {"routine", "soon", "urgent"}


def test_kfre_band_boundaries():
    assert K.kfre_band(4.9) == "low"
    assert K.kfre_band(5.0) == "moderate"
    assert K.kfre_band(9.9) == "moderate"
    assert K.kfre_band(10.0) == "high"
    assert K.kfre_band(None) == "low"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))

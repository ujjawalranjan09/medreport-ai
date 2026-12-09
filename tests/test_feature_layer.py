"""Golden tests for the shared feature layer (plan §1.6, gate §1.8 item 4).

The point of this file is regression safety, not coverage. The ratio arithmetic was
consolidated out of two duplicate implementations (data_loader.compute_clinical_ratios
and DengueClassifier._enrich_lab_dict) into features/clinical_ratios.py. Dengue's
cached feature vectors were built by the originals, so the consolidated code must
agree with them *exactly* - not to a tolerance. The reference below is a literal
transcription of the pre-refactor source lines, written independently of the module
under test, and the comparison is byte-level.
"""

import math
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from app.ml.features import clinical_ratios as CR  # noqa: E402
from app.ml.features import plausibility as PL  # noqa: E402
from app.ml.features import schema as SC  # noqa: E402
from app.ml.features import units as U  # noqa: E402

EPS = 1e-5


# ─── Ratios: byte-level agreement with the pre-refactor formulas ─────────────


def reference_ratios(plt, hct, wbc, neut, lymph, sgot, sgpt, mpv):
    """Verbatim transcription of data_loader.py:94-100."""
    return {
        "PLI": (hct / (plt + EPS)) * 100.0,
        "NLR": neut / (lymph + EPS),
        "TLP": (plt * wbc) / 1e6,
        "SII": (plt * neut) / (lymph + EPS),
        "De_Ritis_Ratio": sgot / (sgpt + EPS),
        "PCT": (plt * mpv) / 10000.0,
        "LHI": (hct * 1000.0) / (wbc + EPS),
    }


CASES = [
    # Platelet /cumm, Hct %, WBC /cumm, differential %, transaminases U/L, MPV fl.
    (250000, 42.0, 7000, 55.0, 35.0, 25.0, 30.0, 10.0),
    (95000, 55.0, 2100, 82.0, 8.0, 120.0, 90.0, 12.5),
    (410000, 38.5, 11500, 61.0, 27.0, 18.0, 22.0, 8.2),
    (1, 8.0, 1, 0.0, 100.0, 0.0, 0.0, 3.0),          # degenerate: guards must hold
    (1500000, 75.0, 200000, 100.0, 0.0, 10000, 10000, 30.0),
]


@pytest.mark.parametrize("plt,hct,wbc,neut,lymph,sgot,sgpt,mpv", CASES)
def test_ratios_match_the_original_implementation_exactly(plt, hct, wbc, neut, lymph, sgot, sgpt, mpv):
    lab = {
        "Platelet Count": plt, "Hematocrit": hct, "WBC Count": wbc,
        "Neutrophil Pct": neut, "Lymphocyte Pct": lymph,
        "SGOT": sgot, "SGPT": sgpt, "MPV": mpv,
    }
    got = CR.compute_ratios(lab)
    want = reference_ratios(plt, hct, wbc, neut, lymph, sgot, sgpt, mpv)
    assert got.keys() >= want.keys()
    for key, value in want.items():
        assert got[key] == value, f"{key}: {got[key]!r} != {value!r}"


def test_hand_checked_ratio_values():
    """Arithmetic done by hand, so a transcription error in the reference above fails too."""
    got = CR.compute_ratios({
        "Platelet Count": 250000, "Hematocrit": 42.0, "WBC Count": 7000,
        "Neutrophil Pct": 55.0, "Lymphocyte Pct": 35.0,
        "SGOT": 25.0, "SGPT": 30.0, "MPV": 10.0,
    })
    assert got["TLP"] == 250000 * 7000 / 1e6 == 1750.0
    assert got["PCT"] == 250000 * 10 / 10000 == 250.0
    assert math.isclose(got["NLR"], 55 / 35, rel_tol=1e-6)
    assert math.isclose(got["De_Ritis_Ratio"], 25 / 30, rel_tol=1e-6)
    assert math.isclose(got["PLI"], 4200 / 250000, rel_tol=1e-6)


def test_legacy_defaults_reproduce_the_loader_behaviour():
    """data_loader filled absent SGOT/SGPT/MPV with cohort means; dengue's cache depends on it."""
    got = CR.compute_ratios({"Platelet Count": 250000, "Hematocrit": 42.0, "WBC Count": 7000,
                             "Neutrophil Pct": 55.0, "Lymphocyte Pct": 35.0})
    assert got["De_Ritis_Ratio"] == 25.0 / (30.0 + EPS)      # BASE_DEFAULTS SGOT/SGPT
    assert got["PCT"] == 250000 * 10.0 / 10000.0             # BASE_DEFAULTS MPV


def test_custom_defaults_override_base():
    from app.ml.data_loader import FEATURE_DEFAULTS

    assert FEATURE_DEFAULTS["SGOT"] == CR.BASE_DEFAULTS["SGOT"]
    got = CR.compute_ratios({"SGPT": 50.0}, defaults={"SGOT": 40.0})
    assert got["De_Ritis_Ratio"] == 40.0 / (50.0 + EPS)


def test_new_heads_do_not_invent_a_denominator():
    """legacy_defaults=False must omit the ratio, never fill a cohort mean."""
    got = CR.compute_ratios({"Platelet Count": 250.0}, legacy_defaults=False)
    assert "De_Ritis_Ratio" not in got
    assert "PCT" not in got
    assert "PLI" not in got


def test_lab_panel_ratios_only_when_inputs_present():
    got = CR.compute_ratios({
        "Triglycerides": 200.0, "HDL Cholesterol": 40.0, "Total Cholesterol": 190.0,
        "Calcium": 9.0, "Albumin": 3.5, "Platelets x10^9/L": 220.0, "SGOT": 33.0,
    }, legacy_defaults=False)
    assert got["TG_HDL"] == 200.0 / (40.0 + EPS)
    assert got["NON_HDL"] == 150.0
    assert got["CORRECTED_CALC"] == 9.0 + 0.8 * (4.0 - 3.5)
    assert got["AST_PLT"] == 33.0 / (220.0 + EPS)
    assert "PLI" not in got


def test_with_ratios_leaves_the_input_dict_untouched():
    lab = {"Platelet Count": 250000, "Hematocrit": 42.0}
    merged = CR.with_ratios(lab, legacy_defaults=False)
    assert "PLI" not in lab
    assert merged["PLI"] == (42.0 / (250000 + EPS)) * 100.0


def test_data_loader_adapter_agrees_with_the_shared_layer():
    """The DataFrame path used to build every cached dengue vector is unchanged."""
    from app.ml.data_loader import FEATURE_DEFAULTS, compute_clinical_ratios

    frame = pd.DataFrame([{
        "Platelet Count": 142000, "Hematocrit": 44.0, "WBC Count": 4300,
        "Neutrophil Pct": 68.0, "Lymphocyte Pct": 18.0,
        "SGOT": 41.0, "SGPT": 36.0, "MPV": 11.4,
    }])
    out = compute_clinical_ratios(frame.copy()).iloc[0]
    want = CR.compute_ratios(frame.iloc[0].to_dict(), defaults=FEATURE_DEFAULTS)
    for key, value in want.items():
        assert out[key] == value


def test_adapter_preserves_a_precomputed_ratio_column():
    from app.ml.data_loader import compute_clinical_ratios

    frame = pd.DataFrame([{
        "Platelet Count": 250000, "Hematocrit": 42.0, "WBC Count": 7000,
        "Neutrophil Pct": 55.0, "Lymphocyte Pct": 35.0, "PLI": 999.0,
    }])
    assert compute_clinical_ratios(frame)["PLI"][0] == 999.0


def test_platelet_scale_helper():
    assert CR.platelets_to_10e9(250000) == 250.0
    assert CR.platelets_to_10e9(250.0) == 250.0
    assert CR.platelets_to_10e9(None) is None


def test_ratio_definitions_are_documented_for_every_emitted_key():
    lab = {
        "Platelet Count": 250.0, "Platelets x10^9/L": 250.0, "Hematocrit": 42.0,
        "WBC Count": 7.0, "Neutrophil Pct": 55.0, "Lymphocyte Pct": 35.0,
        "SGOT": 25.0, "SGPT": 30.0, "MPV": 10.0, "Triglycerides": 200.0,
        "HDL Cholesterol": 40.0, "Total Cholesterol": 190.0, "Calcium": 9.0, "Albumin": 4.0,
    }
    assert set(CR.compute_ratios(lab, legacy_defaults=False)) <= set(CR.RATIO_DEFINITIONS)


# ─── Units ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "feature,value,unit,expected",
    [
        ("Serum Creatinine", 100.0, "µmol/L", 100 / 88.4),
        ("Serum Creatinine", 100.0, "umol/l", 100 / 88.4),
        ("Fasting Blood Sugar", 5.5, "mmol/L", 5.5 * 18.018),
        ("Hemoglobin", 130.0, "g/L", 13.0),
        ("Hematocrit", 0.42, "L/L", 42.0),
        ("Total Cholesterol", 5.0, "mmol/L", 5.0 * 38.67),
        ("HDL Cholesterol", 1.2, "mmol/L", 1.2 * 38.89),
        ("Triglycerides", 2.0, "mmol/L", 2.0 * 88.57),
        ("Urine ACR", 10.0, "mg/mmol", 88.4),
        ("CRP (hs)", 5.0, "mg/L", 0.5),
        ("Free T4", 16.0, "pmol/L", 16 / 12.87),
        ("Total T3", 2.0, "nmol/L", 2 / 0.651),
        ("Serum Bilirubin", 34.208, "µmol/L", 2.0),
        ("25-OH Vitamin D", 49.92, "nmol/L", 20.0),
        ("Calcium", 2.5, "mmol/L", 10.02),
    ],
)
def test_si_to_conventional_conversions(feature, value, unit, expected):
    got, _ = U.convert(feature, value, unit)
    assert got == pytest.approx(expected, rel=1e-3, abs=1e-3)


def test_hba1c_uses_the_ifcc_master_equation_not_a_linear_factor():
    # NGSP% = IFCC/10.929 + 2.15. 48 mmol/mol is the ADA diabetes cut-off (~6.5%).
    got, target = U.convert("HbA1c", 48.0, "mmol/mol")
    assert target == "%"
    assert got == pytest.approx(48 / 10.929 + 2.15, abs=0.01)  # ifcc_to_ngsp rounds to 2 dp
    assert 6.4 < got < 6.7


def test_native_units_are_identity():
    for feature, unit in [("Hemoglobin", "g/dL"), ("Serum Creatinine", "mg/dL"),
                          ("HbA1c", "%"), ("Urine ACR", "mg/g")]:
        got, _ = U.convert(feature, 12.34, unit)
        assert got == 12.34


def test_unknown_units_pass_through_unchanged():
    """Guessing a unit from magnitude is prohibited; plausibility.py must reject instead."""
    got, returned = U.convert("Serum Creatinine", 130.0, "something-weird")
    assert got == 130.0
    assert returned == "something-weird"
    assert U.is_known_unit("Serum Creatinine", "something-weird") is False
    assert U.is_known_unit("Nonexistent Assay", "mg/dL") is False


def test_a_bare_number_is_never_rescaled():
    """130 with no unit stays 130. It is then dropped by plausibility rather than
    silently reinterpreted as umol/L - the documented no-guessing policy."""
    value, _ = U.convert("Serum Creatinine", 130.0, None)
    ok, reason = PL.check("Serum Creatinine", value)
    assert ok is False
    assert "outside_hard_bounds" in reason


def test_unit_normalisation_handles_greek_and_spaced_spellings():
    assert U.normalize_unit("  μmol/L ") == "µmol/l"
    assert U.normalize_unit("MICROmol/L") == "µmol/l"
    assert U.normalize_unit(None) == ""


def test_conversion_target_unit_matches_the_canonical_spec():
    """The first CONVERSIONS key is the conversion target; it must equal the schema's
    declared unit so the manifest and the schema cannot drift apart."""
    for feature, table in U.CONVERSIONS.items():
        spec = SC.CANONICAL_FEATURES.get(feature)
        if spec is None or not spec.unit:
            continue
        assert next(iter(table)) == U.normalize_unit(spec.unit), feature


def test_ascii_spelling_of_micro_is_folded():
    """Reports print "uIU/mL" and "ug/dL" far more often than the Greek form."""
    assert U.normalize_unit("uIU/mL") == U.normalize_unit("µIU/mL") == "µiu/ml"
    assert U.normalize_unit("ug/dL") == "µg/dl"
    assert U.convert("TSH", 6.0, "uIU/mL")[0] == 6.0
    assert U.is_known_unit("TSH", "uIU/mL") is True
    # A unit that merely starts with "u" is not a micro-prefix.
    assert U.normalize_unit("units/L") == "units/l"


def test_cell_count_unit_spellings_reach_the_training_scale():
    """An Indian panel prints platelets and WBC as absolute counts; the heads are trained on
    10^9/L. A spelling missing from the table does not rescale, so the value survives as 95,000
    and plausibility drops the analyte the head needs most."""
    for unit in ("/uL", "per uL", "/cumm", "/cmm", "cells/uL", "no/cumm", "mm3", "/mm3", "uL", "µL"):
        assert U.convert("Platelet Count", 95000.0, unit)[0] == 95.0, unit
    for unit in ("10^3/uL", "thou/uL", "K/uL", "10^9/L", "x10^9/L"):
        assert U.convert("Platelet Count", 95.0, unit)[0] == 95.0, unit
    # "lakhs/cumm" is the per-cumm count written in lakhs, so x100 lands on 10^9/L.
    assert U.convert("Platelet Count", 1.5, "lakhs/cumm")[0] == 150.0
    assert U.convert("WBC Count", 3100.0, "/cumm")[0] == 3.1
    assert U.convert("WBC Count", 3.1, "10^9/L")[0] == 3.1


def test_canonicalize_maps_a_real_panel_onto_the_declared_features():
    """End-to-end of the naming and scale path the lab-panel heads depend on."""
    entities = [
        {"parameter_name": "Platelet Count", "numeric_value": 95000.0, "unit": "/uL"},
        {"parameter_name": "AST", "numeric_value": 52.0, "unit": "U/L"},
        {"parameter_name": "SGPT", "numeric_value": 61.0, "unit": "U/L"},
        {"parameter_name": "Glucose, Fasting", "numeric_value": 131.0, "unit": "mg/dL"},
        {"parameter_name": "PCV", "numeric_value": 45.0, "unit": "%"},
        {"parameter_name": "Creatinine", "numeric_value": 203.0, "unit": "µmol/L"},
    ]
    lab = SC.canonicalize(entities)
    assert lab["Platelet Count"] == 95.0
    assert lab["AST"] == 52.0 and lab["ALT"] == 61.0
    assert lab["Fasting Blood Sugar"] == 131.0
    assert lab["Hematocrit"] == 45.0
    assert abs(lab["Serum Creatinine"] - 203.0 / 88.4) < 0.01


# ─── Plausibility ────────────────────────────────────────────────────────────


def test_out_of_range_values_are_dropped_not_clipped():
    report = PL.filter_lab({"Hemoglobin": 130.0, "Platelet Count": 250.0, "MCV": 88.0})
    assert report.kept == {"Platelet Count": 250.0, "MCV": 88.0}
    assert report.dropped["Hemoglobin"] == (130.0, "outside_hard_bounds[2.0,25.0]")
    # Clipping would have produced a fabricated 25.0 g/dL.
    assert 25.0 not in report.kept.values()


def test_bicarbonate_is_bounds_checked():
    """Regression: the key was misspelled "BICarbonate", so bicarbonate was never checked.
    KFRE's 8-variable term depends on it."""
    assert "Bicarbonate" in PL.HARD_BOUNDS
    assert PL.check("Bicarbonate", 30.0)[0] is True
    assert PL.check("Bicarbonate", 120.0)[0] is False
    assert "BICarbonate" not in PL.HARD_BOUNDS


def test_non_numeric_and_missing_values_are_dropped_with_distinct_reasons():
    report = PL.filter_lab({"Hemoglobin": "low", "MCV": None, "Platelet Count": 250.0})
    assert report.dropped["Hemoglobin"] == (None, "non_numeric")
    assert report.dropped["MCV"] == (None, "missing")
    assert set(report.kept) == {"Platelet Count"}


def test_features_without_declared_bounds_pass():
    assert PL.check("Some Undocumented Marker", 1e9) == (True, "unbounded_feature")


def test_bounds_note_for_model_cards():
    assert PL.note("Hemoglobin") == "2.0-25.0"
    assert PL.note("Not A Feature") == "unbounded"


def test_legacy_dengue_scales_are_not_lab_panel_scales():
    """Known integration constraint for plan §P4: the dengue cohorts carry platelets in
    /cumm and the canonical schema in 10^9/L, so dengue input must not be routed through
    the lab-panel plausibility filter without platelets_to_10e9() first."""
    assert PL.check("Platelet Count", 250000.0)[0] is False
    assert PL.check("Platelet Count", CR.platelets_to_10e9(250000.0))[0] is True


# ─── Canonical schema ────────────────────────────────────────────────────────


def test_canonical_registry_is_well_formed():
    assert len(SC.CANONICAL_FEATURES) >= 47
    for name, spec in SC.CANONICAL_FEATURES.items():
        assert spec.name == name
        assert isinstance(spec.aliases, tuple)
        # Quantitative assays must declare the unit every scoring function expects;
        # categorical specs (Sex, Smoking Status) legitimately have none.
        if spec.datatype == "float":
            assert spec.unit, f"{name} is numeric but has no target unit"
        else:
            assert spec.datatype == "str", f"{name} has an undeclared datatype"
        if spec.loinc is not None:
            assert spec.loinc_display, f"{name} has a LOINC code with no display text"


def test_loinc_lookup_never_returns_a_snomed_code():
    """The fhir_service defect: SNOMED values were written into the LOINC system field."""
    system, code = SC.loinc_for("Hemoglobin")
    assert (system, code) == ("http://loinc.org", "718-7")
    assert SC.loinc_for("MPV") == (None, None)          # deliberately unassigned
    assert SC.loinc_for("Gibberish Parameter") == (None, None)


def test_lab_panel_aliases_resolve():
    assert SC.canonical_name("PPBS") == "Postprandial Glucose"
    assert SC.canonical_name("  HbA1C:  ") == "HbA1c"
    assert SC.canonical_name("Unseen Spelling") == "Unseen Spelling"


def test_merged_aliases_never_rename_a_canonical_analyte_back_to_legacy():
    """canonicalize() may only map a report spelling onto a name a head declares.

    The dengue table maps AST->SGOT and the lab-panel table maps SGOT->AST. Merged naively, a
    report that prints the modern "AST" was renamed to SGOT and the nafld head, which declares
    AST, never saw the transaminases. Chasing each target through the canonical table cancels
    that pair, and a cancelled self-mapping is dropped because canonical_name() returns the
    cleaned input anyway.
    """
    from app.ml.disease_ml_service import PARAM_ALIASES

    merged = SC.aliases()
    canonical = set(SC.CANONICAL_FEATURES)
    for raw, target in merged.items():
        assert raw != target, f"{raw}: self-mapping should be dropped"
        assert target in canonical or target == SC.canonical_name(target), f"{raw} -> {target}"

    # The legacy labels resolve onto the canonical ones, in both directions.
    assert merged["SGOT"] == "AST" and merged["SGPT"] == "ALT"
    assert SC.canonical_name("AST") == "AST", "a modern panel must not be renamed to SGOT"
    assert SC.canonical_name("ALT") == "ALT"

    # Dengue spellings that the heads actually consume still resolve.
    for raw in ("Neutrophils", "NEUT %", "Lymphocytes", "PLT", "Thrombocytes", "HGB"):
        assert SC.canonical_name(raw) == PARAM_ALIASES[raw], raw
    # And a name nothing knows passes through untouched rather than being coerced.
    assert SC.canonical_name("Some Novel Assay") == "Some Novel Assay"
    assert set(SC.LAB_PANEL_ALIASES) - set(PARAM_ALIASES)


def test_ratios_read_both_transaminase_spellings():
    """Guards the P4 hazard: canonicalize() emits AST/ALT, dengue vectors carry SGOT/SGPT."""
    legacy = CR.compute_ratios({"SGOT": 40.0, "SGPT": 50.0}, legacy_defaults=False)
    modern = CR.compute_ratios({"AST": 40.0, "ALT": 50.0}, legacy_defaults=False)
    assert legacy["De_Ritis_Ratio"] == modern["De_Ritis_Ratio"] == 40.0 / (50.0 + EPS)
    # The legacy spelling wins when a report somehow carries both.
    both = CR.compute_ratios({"SGOT": 40.0, "AST": 99.0, "SGPT": 50.0}, legacy_defaults=False)
    assert both["De_Ritis_Ratio"] == 40.0 / (50.0 + EPS)


def test_task_requirements_drive_inputs():
    assert "Hemoglobin" in SC.required_for("anemia")
    assert "Serum Creatinine" in SC.required_for("ckd_stage")
    assert "Albumin" in SC.required_for("nafld")


def test_canonicalize_converts_and_keeps_categorical_text():
    entities = [
        {"parameter_name": "HB", "numeric_value": 130, "unit": "g/L", "raw_value": "130 g/L"},
        {"parameter_name": "HbA1c", "numeric_value": 48, "unit": "mmol/mol", "raw_value": "48"},
        {"parameter_name": "Sex", "numeric_value": None, "unit": None, "raw_value": "Female"},
        {"parameter_name": "Serum Creatinine", "numeric_value": None, "unit": None, "raw_value": "not reported"},
    ]
    lab = SC.canonicalize(entities)
    assert lab["Hemoglobin"] == pytest.approx(13.0)
    assert lab["HbA1c"] == pytest.approx(6.54, abs=0.01)
    assert lab["Sex"] == "Female"
    assert "Serum Creatinine" not in lab


# ─── Manifest mirror ─────────────────────────────────────────────────────────


def test_unit_conversion_manifest_mirrors_the_code():
    import json

    path = os.path.join(os.path.dirname(__file__), "..", "backend", "app", "ml", "data",
                        "manifests", "unit_conversions.json")
    with open(path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    assert manifest["conversions"].keys() == U.CONVERSIONS.keys()
    assert manifest["conversions"]["Hemoglobin"]["g/l"] == 0.1
    assert "guessing" in manifest["policy"]

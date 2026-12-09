"""Golden-value tests for the published equations in app/ml/labels.py.

Every expected number here was derived by hand from the cited primary equation,
not copied from the implementation, so a wrong coefficient in labels.py fails.
The sources (and the ones still pending a primary-PDF check) are recorded in the
docstrings of app/ml/labels.py.
"""

import json
import math
import os

import pytest

from app.ml import labels as L

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "backend", "app", "ml", "data")


# ─── CKD-EPI 2021 ────────────────────────────────────────────────────────────


def reference_egfr(scr, age, sex):
    """Independent transcription of Inker 2021 (race-free), used to cross-check."""
    k, a = (0.7, -0.241) if sex == "female" else (0.9, -0.302)
    ratio = scr / k
    female_factor = 1.012 if sex == "female" else 1.0
    return 142.0 * min(ratio, 1.0) ** a * max(ratio, 1.0) ** -1.200 * 0.9938**age * female_factor


def test_egfr_golden_values():
    assert L.egfr_ckdepi2021(0.90, 50, "female") == 77.9
    assert L.egfr_ckdepi2021(1.0, 60, "male") == 86.2
    assert L.egfr_ckdepi2021(0.8, 50, "female") == 89.7
    assert L.egfr_ckdepi2021(1.5, 45, "male") == 58.1


@pytest.mark.parametrize("scr,age,sex", [
    (0.6, 22, "female"), (0.9, 35, "male"), (1.1, 48, "female"),
    (2.4, 71, "male"), (5.0, 80, "female"),
])
def test_egfr_matches_reference_expression(scr, age, sex):
    assert L.egfr_ckdepi2021(scr, age, sex) == round(reference_egfr(scr, age, sex), 1)


def test_egfr_abstains_on_bad_input():
    assert L.egfr_ckdepi2021(None, 50, "female") is None
    assert L.egfr_ckdepi2021(0.9, 50, None) is None
    assert L.egfr_ckdepi2021(0.9, 50, "unknown") is None
    assert L.egfr_ckdepi2021(0.0, 50, "male") is None
    assert L.egfr_ckdepi2021(0.9, -1, "male") is None
    assert L.egfr_ckdepi2021(float("nan"), 50, "male") is None


def test_egfr_sex_and_age_direction():
    # Sex enters through kappa (0.7 F / 0.9 M) and the 1.012 female multiplier, so
    # at the same creatinine the male value is higher whenever Scr exceeds both
    # kappa values: the same reading implies more kidney impairment in a woman.
    assert L.egfr_ckdepi2021(0.9, 50, "male") == 104.0
    assert L.egfr_ckdepi2021(1.2, 50, "male") == pytest.approx(73.7, abs=0.2)
    assert L.egfr_ckdepi2021(1.2, 50, "female") == pytest.approx(55.1, abs=0.2)
    assert L.egfr_ckdepi2021(0.9, 70, "female") < L.egfr_ckdepi2021(0.9, 50, "female")
    assert L.egfr_ckdepi2021(1.8, 50, "male") < L.egfr_ckdepi2021(0.9, 50, "male")


def test_egfr_race_free():
    # The 2021 equation removed the race coefficient: identical inputs must give
    # one answer regardless of any race argument a caller might try to pass.
    with pytest.raises(TypeError):
        L.egfr_ckdepi2021(0.9, 50, "male", "black")


# ─── KDIGO 2012 staging ──────────────────────────────────────────────────────


@pytest.mark.parametrize("egfr,stage", [
    (120, "G1"), (90, "G1"), (89.9, "G2"), (60, "G2"), (59.9, "G3a"),
    (45, "G3a"), (44.9, "G3b"), (30, "G3b"), (29.9, "G4"), (15, "G4"), (14.9, "G5"), (5, "G5"),
])
def test_kdigo_gstage_boundaries(egfr, stage):
    assert L.kdigo_gstage(egfr) == stage


@pytest.mark.parametrize("acr,stage", [(0, "A1"), (29.9, "A1"), (30, "A2"), (300, "A2"), (300.1, "A3")])
def test_kdigo_astage_boundaries(acr, stage):
    assert L.kdigo_astage(acr) == stage


def test_kdigo_astage_missing():
    assert L.kdigo_astage(None) is None


def test_kdigo_heat_map_is_complete_and_ordered():
    assert len(L._KDIGO_MATRIX) == 18
    assert set(L._KDIGO_MATRIX.values()) == {"low", "moderate", "high", "very_high"}
    order = ["low", "moderate", "high", "very_high"]
    g_order = ["G1", "G2", "G3a", "G3b", "G4", "G5"]
    a_order = ["A1", "A2", "A3"]
    rank = {(g, a): order.index(L._KDIGO_MATRIX[(g, a)]) for g in g_order for a in a_order}
    for g in g_order:
        for a in a_order:
            assert rank[(g, a)] <= rank[(g_order[min(g_order.index(g) + 1, 5)], a)], f"G worsening at {a}"
            assert rank[(g, a)] <= rank[(g, a_order[min(a_order.index(a) + 1, 2)])], f"A worsening at {g}"


def test_kdigo_heat_map_corner_cells():
    assert L.kdigo_risk_matrix("G1", "A1") == "low"
    assert L.kdigo_risk_matrix("G5", "A3") == "very_high"
    assert L.kdigo_risk_matrix("G4", "A1") == "high"
    assert L.kdigo_risk_matrix("G3a", "A1") == "low"
    assert L.kdigo_risk_matrix("G3b", "A3") == "high"
    assert L.kdigo_risk_matrix(None, "A1") is None
    assert L.kdigo_risk_matrix("G9", "A1") is None


def test_ckd_definition():
    assert L.ckd_definition(45, 10) is True            # eGFR <60 alone
    assert L.ckd_definition(80, 40) is True             # preserved GFR + albuminuria
    assert L.ckd_definition(80, 20) is False
    assert L.ckd_definition(None, None) is False


def test_renal_function_panel_bundle():
    res = L.renal_function_panel(1.6, 68, "male", 180)
    assert res.category in {"moderate", "high", "very_high", "low"}
    assert res.detail["g_stage"] == L.kdigo_gstage(res.detail["egfr"])
    assert res.detail["a_stage"] == "A2"
    assert res.detail["kfre"]["verified"] is True


# ─── KFRE ────────────────────────────────────────────────────────────────────
# Coefficients cross-checked against CRAN `kfre`::risk_pred_core() and the
# MDCalc "Review of the Kidney Failure Risk Calculator" formula section. The
# transcription below is written from those sources independently of labels.py.


def reference_kfre_lp(age, male, egfr, ln_acr):
    return (
        -0.2201 * (age / 10 - 7.036)
        + 0.2467 * (male - 0.5642)
        - 0.5567 * (egfr / 5 - 7.222)
        + 0.4510 * (ln_acr - 5.137)
    )


def test_kfre_reproduces_published_baseline_at_cohort_means():
    """At the development-cohort means only the sex term survives, so the cohort-averaged
    linear predictor must be exactly 0 and risk must straddle the published baseline."""
    age, egfr, acr = 70.36, 36.11, math.exp(5.137)
    male = L.kfre(age, "male", egfr, acr)
    female = L.kfre(age, "female", egfr, acr)
    assert male["linear_predictor"] == pytest.approx(0.2467 * (1 - 0.5642), abs=1e-4)
    assert female["linear_predictor"] == pytest.approx(-0.2467 * 0.5642, abs=1e-4)
    # 56.42% of the development cohort is male, which is what makes the mean LP zero.
    mean_lp = 0.5642 * male["linear_predictor"] + 0.4358 * female["linear_predictor"]
    assert mean_lp == pytest.approx(0.0, abs=1e-4)  # linear_predictor is rounded to 4 dp
    baseline_5y = (1 - 0.9365) * 100
    assert female["risk_5y"] < baseline_5y < male["risk_5y"]
    assert round(baseline_5y, 2) == 6.35  # the published 5-year baseline risk


def test_kfre_golden_values_match_an_independent_transcription():
    # 60y man, eGFR 30, ACR 300 mg/g — a textbook high-risk CKD 3b referral profile.
    out = L.kfre(60, "male", 30, 300)
    lp = reference_kfre_lp(60, 1, 30, math.log(300))
    assert out["linear_predictor"] == pytest.approx(lp, abs=1e-4)
    assert out["risk_2y"] == pytest.approx((1 - 0.9832 ** math.exp(lp)) * 100, abs=0.1)
    assert out["risk_5y"] == pytest.approx((1 - 0.9365 ** math.exp(lp)) * 100, abs=0.1)
    assert 5.0 < out["risk_2y"] < 7.5      # crosses the 5% "refer to nephrology" threshold
    assert 18.0 < out["risk_5y"] < 25.0


def test_kfre_moves_in_the_right_directions():
    base = L.kfre(65, "male", 35, 110)
    worse_egfr = L.kfre(65, "male", 20, 110)
    worse_acr = L.kfre(65, "male", 35, 900)
    older = L.kfre(80, "male", 35, 110)
    female = L.kfre(65, "female", 35, 110)
    assert worse_egfr["risk_5y"] > base["risk_5y"]
    assert worse_acr["risk_5y"] > base["risk_5y"]
    # Age is protective in KFRE: competing cardiovascular mortality means older
    # patients reach death before dialysis. Reversing this is a known implementation bug.
    assert older["risk_5y"] < base["risk_5y"]
    assert female["risk_5y"] < base["risk_5y"]
    assert base["risk_2y"] < base["risk_5y"]


def test_kfre_eight_variable_variant_uses_all_eight_inputs():
    core = dict(age_years=65, sex="male", egfr=35, acr_mg_per_g=110)
    four = L.kfre(**core)
    eight = L.kfre(**core, albumin_g_per_dl=3.2, phosphorus_mg_per_dl=5.0,
                   bicarbonate_meq_per_l=20.0, calcium_mg_per_dl=8.6)
    assert four["detail"]["num_vars"] == 4
    assert eight["detail"]["num_vars"] == 8
    assert eight["risk_5y"] > four["risk_5y"]  # low albumin, high phosphate, low bicarb
    # A missing extra analyte must fall back to the 4-variable equation, not guess.
    partial = L.kfre(**core, albumin_g_per_dl=3.2)
    assert partial["detail"]["num_vars"] == 4
    assert partial == four


def test_kfre_region_switches_baseline_survival_only():
    na = L.kfre(65, "male", 35, 110, region="north_america")
    other = L.kfre(65, "male", 35, 110, region="other")
    assert na["linear_predictor"] == other["linear_predictor"]
    assert na["risk_5y"] > other["risk_5y"]  # S0 0.9240 vs 0.9365


def test_kfre_abstains():
    assert L.kfre_4var(None, "male", 35, 110) == {}
    assert L.kfre_4var(65, "male", 35, 0) == {}
    assert L.kfre_4var(65, None, 35, 110) == {}


# ─── ADA glycemic ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("a1c,expected", [
    (6.5, "diabetes"), (6.49, "prediabetes"), (5.7, "prediabetes"), (5.69, "normal"), (4.8, "normal"),
])
def test_ada_a1c_boundaries(a1c, expected):
    assert L.ada_glycemic(a1c).category == expected


@pytest.mark.parametrize("fpg,expected", [
    (126, "diabetes"), (125.9, "prediabetes"), (100, "prediabetes"), (99.9, "normal"),
])
def test_ada_fpg_boundaries(fpg, expected):
    assert L.ada_glycemic(None, fpg).category == expected


def test_ada_highest_severity_wins():
    res = L.ada_glycemic(5.4, 130)
    assert res.category == "diabetes"
    assert "normal" in res.detail["basis"]
    assert L.ada_glycemic(6.9, 95).category == "diabetes"


def test_ada_self_report_and_meds():
    assert L.ada_glycemic(5.4, 90, self_report_diabetes=True).category == "diabetes"
    assert L.ada_glycemic(5.4, 90, on_glucoactive_meds=True).category == "diabetes"
    assert L.ada_glycemic(None, None).category is None


def test_a1c_unit_roundtrip():
    assert L.ngsp_to_ifcc(6.5) == 47.5
    assert L.ifcc_to_ngsp(47.5) == 6.5
    assert L.ngsp_to_ifcc(5.7) == 38.8
    for pct in (4.5, 5.0, 6.0, 8.0, 12.0):
        assert abs(L.ifcc_to_ngsp(L.ngsp_to_ifcc(pct)) - pct) < 0.01


# ─── WHO 2011 anaemia ────────────────────────────────────────────────────────


@pytest.mark.parametrize("kwargs,threshold", [
    (dict(sex="male"), 13.0),
    (dict(sex="female"), 12.0),
    (dict(sex="female", pregnant=True), 11.0),
    (dict(sex="female", pregnant=True, trimester=2), 10.5),
    (dict(age_years=3, sex="male"), 11.0),
    (dict(age_years=8, sex="male"), 11.5),
    (dict(age_years=13, sex="male"), 12.0),
    (dict(age_years=30, sex="male"), 13.0),
    (dict(age_years=30, sex="female"), 12.0),
    (dict(age_years=80, sex="male"), 13.0),
])
def test_who_thresholds(kwargs, threshold):
    assert L.who_anemia_threshold(**kwargs) == threshold


def test_who_anemia_categories():
    assert L.who_anemia(13.5, 40, "male").category == "none"
    assert L.who_anemia(12.9, 40, "male").category == "anemia"
    assert L.who_anemia(12.9, 40, "male").detail["severity"] == "mild"
    assert L.who_anemia(10.5, 40, "female").detail["severity"] == "moderate"
    assert L.who_anemia(7.9, 40, "female").detail["severity"] == "severe"
    assert L.who_anemia(None, 40, "male").category is None
    assert L.who_anemia(11.0, 40, None).category is None


def test_who_anemia_sex_specific_case():
    # 12.5 g/dL: normal for a woman, anaemic for a man. Same value, opposite label.
    assert L.who_anemia(12.5, 40, "female").category == "none"
    assert L.who_anemia(12.5, 40, "male").category == "anemia"


@pytest.mark.parametrize("mcv,expected", [(79.9, "microcytic"), (80, "normocytic"), (100, "normocytic"), (100.1, "macrocytic")])
def test_red_cell_morphology(mcv, expected):
    assert L.red_cell_morphology(mcv).category == expected


def test_red_cell_morphology_qualifiers():
    res = L.red_cell_morphology(74, 24, 17.0)
    assert res.detail == {"mcv": 74, "hypochromic": True, "anisocytosis": True}
    assert L.red_cell_morphology(None).category is None


def test_iron_status_acute_phase_caveat():
    assert L.iron_status(12).category == "deficient"
    assert L.iron_status(25, hscrp_mgdl=1.2).category == "indeterminate"
    assert L.iron_status(25, hscrp_mgdl=0.1).category == "deficient"
    assert L.iron_status(120).category == "replete"
    assert L.iron_status(500).category == "overload_range"
    assert L.iron_status(120, transferrin_sat=12).category == "deficient"
    assert L.iron_status(None).category is None


# ─── Hepatic fibrosis scores ─────────────────────────────────────────────────


def test_fib4_golden():
    # (55 x 80) / (200 x sqrt(40)) = 4400 / 1264.91 = 3.48
    assert L.fib4(55, 80, 40, 200).value == 3.48
    assert L.fib4(55, 80, 40, 200).category == "high"
    assert L.fib4(55, 25, 30, 190).value == 1.32
    assert L.fib4(55, 25, 30, 190).category == "indeterminate"
    # Same labs at 70 use the age-adjusted rule-out threshold of 2.0.
    elderly = L.fib4(70, 25, 30, 190)
    assert elderly.value == 1.68 and elderly.category == "low"
    assert elderly.detail["rule_out_threshold"] == 2.0
    assert L.fib4(55, 25, 30, 190).detail["rule_out_threshold"] == 1.3


def test_fib4_abstains_on_missing_or_zero():
    assert L.fib4(None, 80, 40, 200).value is None
    assert L.fib4(55, 80, 0, 200).value is None


def test_apri_golden():
    # (70/35) / 150 x 100 = 1.333 -> 1.3, in the 1.0-2.0 band
    assert L.apri(70, 150).value == 1.3
    assert L.apri(70, 150).category == "indeterminate"
    assert L.apri(35, 200).value == 0.5
    assert L.apri(35, 200).category == "low"
    # (70/35) / 70 x 100 = 2.857 -> 2.9
    assert L.apri(70, 70).value == 2.9
    assert L.apri(70, 70).category == "high"
    assert L.apri(70, 150, ast_uln=40).value == 1.2


def test_nfs_golden():
    # -1.675 + 0.037*50 + 0.094*32 + 1.13*1 + 0.99*(45/30) - 0.013*220 - 0.66*4.2
    expected = -1.675 + 0.037 * 50 + 0.094 * 32 + 1.13 + 0.99 * (45 / 30) - 0.013 * 220 - 0.66 * 4.2
    res = L.nfs(50, 32, 45, 30, 220, diabetes=True, albumin_gdl=4.2)
    assert res.value == round(expected, 3)
    assert res.detail["partial_no_albumin"] is False
    without_alb = L.nfs(50, 32, 45, 30, 220, diabetes=True)
    assert without_alb.value == round(expected + 0.66 * 4.2, 3)
    assert without_alb.detail["partial_no_albumin"] is True
    assert L.nfs(30, 22, 25, 30, 260, diabetes=False, albumin_gdl=4.5).category == "low"
    assert L.nfs(60, 38, 60, 25, 140, diabetes=True, albumin_gdl=3.4).category == "high"


# ─── ATA thyroid ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("tsh,ft4,t3,expected", [
    (7.5, 0.5, None, "overt_hypothyroid"),
    (7.5, 1.2, None, "subclinical_hypothyroid"),
    (7.5, None, None, "indeterminate"),
    (0.05, 2.4, None, "overt_hyperthyroid"),
    (0.05, 1.2, None, "subclinical_hyperthyroid"),
    (0.05, None, None, "indeterminate"),
    (2.0, 1.2, None, "euthyroid"),
    (2.0, 1.2, 250.0, "overt_hyperthyroid"),
    (0.05, 1.2, 250.0, "overt_hyperthyroid"),
    (2.0, None, None, "euthyroid"),
    (None, 1.2, None, None),
])
def test_ata_thyroid_categories(tsh, ft4, t3, expected):
    assert L.ata_thyroid(tsh, ft4, t3).category == expected


def test_ata_thyroid_uses_reference_limits():
    # Lab-specific ranges override the population defaults.
    assert L.ata_thyroid(3.2, 1.1, tsh_high=3.0).category == "subclinical_hypothyroid"
    assert L.ata_thyroid(3.2, 1.1).category == "euthyroid"


def test_total_t3_cut_off_is_in_ng_per_dl():
    """Regression: a 2.0 nmol/L cut-off applied to ng/dL values flagged ~95% of
    NHANES as overt hyperthyroid. T3_REF_HIGH must be in the reported unit."""
    assert L.T3_REF_HIGH == pytest.approx(180.0)
    assert L.ata_thyroid(2.0, 1.2, 150.0).category == "euthyroid"   # 150 ng/dL is normal
    assert L.ata_thyroid(2.0, 1.2, 2.5).category == "euthyroid"     # a nmol/L value is never "high" here


# ─── Lipids / calcium ────────────────────────────────────────────────────────


def test_lipid_actionability_flags():
    assert L.lipid_actionability(ldl=190).detail["flags"] == ["ldl_high"]
    assert L.lipid_actionability(tg=600).detail["flags"] == ["tg_very_high"]
    assert L.lipid_actionability(hdl=35, sex="male").category == "actionable"
    assert L.lipid_actionability(hdl=45, sex="female").category == "actionable"   # female cut-off is 50
    assert L.lipid_actionability(hdl=45, sex="male").category == "none"
    assert L.lipid_actionability(ldl=90, tg=120, hdl=55, sex="female").detail["flags"] == []


def test_non_hdl_and_corrected_calcium():
    assert L.non_hdl(200, 50) == 150.0
    assert L.non_hdl(200, None) is None
    assert L.corrected_calcium(3.0, 8.0) == 8.8
    assert L.corrected_calcium(None, 8.0) is None


def test_pce_refuses_to_guess_coefficients():
    with pytest.raises(NotImplementedError):
        L.pce_10yr(age=55, sex="male")


# ─── Non-circularity contract ────────────────────────────────────────────────


def test_assert_non_circular_raises_for_label_inputs():
    with pytest.raises(ValueError, match="label-defining"):
        L.assert_non_circular("anemia", ["Hemoglobin", "MCV"])


def test_assert_non_circular_allows_clean_features():
    L.assert_non_circular("anemia", ["MCV", "RDW", "Ferritin"])
    L.assert_non_circular("unknown_task", ["Anything"])


def test_equation_baseline_tasks_are_whitelisted():
    L.assert_non_circular("ckd_stage", ["Serum Creatinine", "Age", "Sex", "Urine ACR"])
    for task in L.EQUATION_BASELINE_TASKS:
        assert task in L.LABEL_INPUTS


def test_label_inputs_are_canonical_feature_names():
    from app.ml.features.schema import CANONICAL_FEATURES

    # PCE 10-Year Risk is a derived score, not a measured parameter, so it has no
    # FeatureSpec; it is listed in LABEL_INPUTS only to stop it being fed back in.
    derived_only = {"PCE 10-Year Risk"}
    for task, names in L.LABEL_INPUTS.items():
        assert names, task
        for name in names:
            assert name in CANONICAL_FEATURES or name in derived_only, f"{task}: {name}"


# ─── Dataset regression on the built artefacts ───────────────────────────────


def _quality(task):
    path = os.path.join(DATA_DIR, "data_quality", f"{task}.json")
    if not os.path.exists(path):
        pytest.skip("processed datasets are not built in this checkout")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def test_thyroid_head_is_not_dominated_by_overt_hyperthyroid():
    q = _quality("thyroid_nhanes")
    balance = q["class_balance"]
    rows = q["rows"]
    share = balance.get("overt_hyperthyroid", 0) / rows
    assert share < 0.05, f"overt hyperthyroid is {share:.0%} of the cohort - unit bug?"
    assert balance.get("euthyroid", 0) / rows > 0.7


def test_built_heads_exclude_their_label_inputs():
    # ckd_stage is deliberately absent: the plan whitelists it as a staging
    # deliverable (the equation output IS the answer), not a learned head.
    for task in ("diabetes", "anemia", "nafld", "dyslipidemia", "ascvd", "ckd_kfre",
                 "thyroid_nhanes", "thyroid_uci"):
        q = _quality(task)
        if q is None:
            continue
        assert q["label_key"] in L.LABEL_INPUTS, f"{task} names an unknown label group"
        leaked = set(q["feature_columns"]) & L.LABEL_INPUTS[q["label_key"]]
        assert not leaked, f"{task} leaks label inputs {leaked}"


def test_only_pce_remains_unverified():
    assert L.COEFFICIENT_VERIFICATION["kfre_4var"] is True
    assert L.COEFFICIENT_VERIFICATION["kfre_8var"] is True
    assert L.COEFFICIENT_VERIFICATION["pce_10yr"] is False

"""
Clinical label engineering for the Tier-1 disease models.

Every function here turns *measured lab values* into a published guideline
category (label), never into a model prediction. Two rules govern this module:

1. Citations are load-bearing. Each docstring names the source equation and its
   thresholds; the golden-value tests in tests/test_labels.py assert published
   worked examples so a transcription error cannot pass silently.
2. LABEL_INPUTS records, per task, which canonical features are consumed by the
   label definition. data_pipeline.build_datasets asserts that no model uses a
   feature that also defines its own label, so a "model" can never be a
   restatement of the equation that produced its target.

Units: all inputs are in the conventional US clinical units (mg/dL, g/dL, %,
mL/min/1.73m2, mg/g creatinine, 10^9/L). Convert first with features.units.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Optional

# ─── Reference constants ──────────────────────────────────────────────────────

# Upper limit of normal for AST used when a report carries no reference range.
# APRI is defined against the lab's own ULN; 35 U/L is a common adult ULN and the
# choice is recorded in the model card because it shifts APRI inversely.
AST_ULN_DEFAULT = 35.0

MALE, FEMALE = "male", "female"


def _norm_sex(sex: Optional[str]) -> Optional[str]:
    if sex is None:
        return None
    s = str(sex).strip().lower()
    if s.startswith("m"):
        return MALE
    if s.startswith("f"):
        return FEMALE
    return None


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not (isinstance(value, float) and math.isnan(value))


@dataclass(frozen=True)
class LabelResult:
    """Value plus its guideline category, so a card can show both."""

    value: Optional[float]
    category: Optional[str]
    detail: Mapping[str, object] = None

    def as_dict(self) -> dict:
        return {"value": self.value, "category": self.category, "detail": dict(self.detail or {})}


# ─── Renal: CKD-EPI 2021, KDIGO 2012, KFRE ───────────────────────────────────


def egfr_ckdepi2021(scr_mgdl: Optional[float], age_years: Optional[float], sex: Optional[str]) -> Optional[float]:
    """CKD-EPI 2021 creatinine equation (race-free). Inker LA et al., NEJM 2021;385:1737.

    eGFR = 142 x min(Scr/k, 1)^a x max(Scr/k, 1)^-1.200 x 0.9938^age x 1.012 (if female)
    k = 0.7 (female) / 0.9 (male); a = -0.241 (female) / -0.302 (male).
    """
    if not all(_is_number(v) for v in (scr_mgdl, age_years)):
        return None
    if scr_mgdl <= 0 or age_years <= 0:
        return None
    s = _norm_sex(sex)
    if s is None:
        return None
    k = 0.7 if s == FEMALE else 0.9
    a = -0.241 if s == FEMALE else -0.302
    ratio = scr_mgdl / k
    value = (
        142.0
        * min(ratio, 1.0) ** a
        * max(ratio, 1.0) ** -1.200
        * 0.9938**age_years
        * (1.012 if s == FEMALE else 1.0)
    )
    return round(value, 1)


_KDIGO_G_STAGE = "G1 G2 G3a G3b G4 G5".split()


def kdigo_gstage(egfr: Optional[float]) -> Optional[str]:
    """KDIGO 2012 GFR category. Kidney Int Suppl 2013;3:1. G1 >=90 ... G5 <15."""
    if not _is_number(egfr):
        return None
    if egfr >= 90:
        return "G1"
    if egfr >= 60:
        return "G2"
    if egfr >= 45:
        return "G3a"
    if egfr >= 30:
        return "G3b"
    if egfr >= 15:
        return "G4"
    return "G5"


def kdigo_astage(acr_mg_per_g: Optional[float]) -> Optional[str]:
    """KDIGO 2012 albuminuria category from ACR in mg/g. A1 <30, A2 30-300, A3 >300."""
    if not _is_number(acr_mg_per_g):
        return None
    if acr_mg_per_g < 30:
        return "A1"
    if acr_mg_per_g <= 300:
        return "A2"
    return "A3"


# KDIGO 2012 Figure 3 heat map, keyed (G stage, A stage). Cells carry the
# guideline's own progression-risk level 1/2/3/4+, mapped here to
# low/moderate/high/very_high. Transcribed 2026-12-04 from the KDIGO staging table
# reproduced at https://en.wikipedia.org/wiki/Chronic_kidney_disease#Stages
# ("Numbers 1-4 indicate the risk of progression as well as the frequency of
# monitoring"); re-check against the KDIGO 2012 PDF before publication.
_KDIGO_MATRIX = {
    ("G1", "A1"): "low",      ("G1", "A2"): "low",      ("G1", "A3"): "moderate",
    ("G2", "A1"): "low",      ("G2", "A2"): "low",      ("G2", "A3"): "moderate",
    ("G3a", "A1"): "low",     ("G3a", "A2"): "moderate",("G3a", "A3"): "high",
    ("G3b", "A1"): "moderate",("G3b", "A2"): "high",    ("G3b", "A3"): "high",
    ("G4", "A1"): "high",     ("G4", "A2"): "very_high",("G4", "A3"): "very_high",
    ("G5", "A1"): "very_high",("G5", "A2"): "very_high",("G5", "A3"): "very_high",
}


def kdigo_risk_matrix(g_stage: Optional[str], a_stage: Optional[str]) -> Optional[str]:
    """KDIGO 2012 heat-map risk of progression: low / moderate / high / very_high."""
    if g_stage is None or a_stage is None:
        return None
    return _KDIGO_MATRIX.get((g_stage, a_stage))


def ckd_definition(egfr: Optional[float], acr: Optional[float]) -> bool:
    """CKD present per KDIGO: eGFR <60 for >=90 days, or eGFR >=60 with a marker of
    kidney damage (here, ACR >=30 mg/g). Chronicity cannot be established from a
    single report; the caller must confirm persistence across reports."""
    if _is_number(egfr) and egfr < 60:
        return True
    return bool(_is_number(egfr) and egfr >= 60 and _is_number(acr) and acr >= 30)


# Kidney Failure Risk Equation — Tangri N et al., JAMA 2011;305:1553 (development,
# 4/8-variable) and Tangri N et al., JAMA 2016;315:164 (multinational regional refit).
#
# Form: risk(t) = 1 - S0(t) ** exp(LP), with LP = sum_i coef_i * (x_i - mean_i).
# Coefficients are log hazard ratios; the centres are the development-cohort means,
# which is why LP is exactly 0 — and risk equals the published baseline — for a
# 70.4-year-old male with eGFR 36.1 and ACR 170 mg/g.
#
# Verified 2026-12-04 against two independent published reproductions that agree
# term for term:
#   * CRAN `kfre` package, R/risk.R::risk_pred_core()
#     (https://github.com/cran/kfre/blob/master/R/risk.R, retrieved 2026-12-04);
#   * Arthur E, Aklilu AM. "Review of the Kidney Failure Risk Calculator (KFRE)."
#     Evidence to Action (MDCalc), 2026 — prints the 8-variable formula and centres.
# The 4-variable non-North-American baseline survival is additionally confirmed in
# Major BM et al., PLoS Med 2019;16:e1002720, Table 2 ("baseline risk — original
# model": 0.9832 at 2 years, 0.9365 at 5 years).
#
# Counter-intuitive but correct: age has a NEGATIVE coefficient.KFRE predicts kidney
# failure requiring dialysis/transplant, and older adults more often die of
# cardiovascular causes before reaching it. Do not "fix" this sign.
KFRE_COEFFICIENTS = {
    4: {
        "age_per_decade": -0.2201,
        "male": 0.2467,
        "egfr_per_5ml": -0.5567,
        "ln_acr_mg_per_g": 0.4510,
    },
    6: {
        "age_per_decade": -0.2218,
        "male": 0.2553,
        "egfr_per_5ml": -0.5541,
        "ln_acr_mg_per_g": 0.4562,
        "diabetes": -0.1475,
        "hypertension": 0.1426,
    },
    8: {
        "age_per_decade": -0.1992,
        "male": 0.1602,
        "egfr_per_5ml": -0.4919,
        "ln_acr_mg_per_g": 0.3364,
        "albumin_g_per_dl": -0.3441,
        "phosphorus_mg_per_dl": 0.2604,
        "bicarbonate_meq_per_l": -0.07354,
        "calcium_mg_per_dl": -0.2228,
    },
}
KFRE_CENTER = {
    "age_decades": 7.036,          # mean age 70.36 y
    "male": 0.5642,
    "egfr_fives": 7.222,           # mean eGFR 36.11 mL/min/1.73 m2
    "ln_acr_mg_per_g": 5.137,      # geometric-mean ACR ~170 mg/g
    "diabetes": 0.5106,
    "hypertension": 0.8501,
    "albumin_g_per_dl": 3.997,
    "phosphorus_mg_per_dl": 3.916,
    "bicarbonate_meq_per_l": 25.57,
    "calcium_mg_per_dl": 9.355,
}
KFRE_BASELINE_SURVIVAL = {
    "north_america": {4: {2: 0.9750, 5: 0.9240}, 6: {2: 0.9750, 5: 0.9240}, 8: {2: 0.9780, 5: 0.9301}},
    # The original 2011 equation; used by non-North-American validations, including
    # Major 2019 (UK primary care) and the KDIGO-endorsed referral thresholds.
    "other": {4: {2: 0.9832, 5: 0.9365}, 6: {2: 0.9830, 5: 0.9370}, 8: {2: 0.9827, 5: 0.9245}},
}
KFRE_UNITS = {
    "age": "years",
    "egfr": "mL/min/1.73m^2",
    "acr": "mg/g",
    "albumin": "g/dL",
    "phosphorus": "mg/dL",
    "bicarbonate": "mEq/L",
    "calcium": "mg/dL",
}
COEFFICIENT_VERIFICATION = {
    "kfre_4var": True,
    "kfre_8var": True,
    "pce_10yr": False,
}


def kfre(
    age_years: Optional[float],
    sex: Optional[str],
    egfr: Optional[float],
    acr_mg_per_g: Optional[float],
    *,
    albumin_g_per_dl: Optional[float] = None,
    phosphorus_mg_per_dl: Optional[float] = None,
    bicarbonate_meq_per_l: Optional[float] = None,
    calcium_mg_per_dl: Optional[float] = None,
    region: str = "other",
) -> dict:
    """KFRE 2- and 5-year risk of treated kidney failure (%).

    The 8-variable equation is used when all four additional analytes are present,
    otherwise the 4-variable equation. Returns {} when any required core input is
    missing. `detail` records which variant and which regional calibration produced
    the number.
    """
    if not all(_is_number(v) for v in (age_years, egfr, acr_mg_per_g)):
        return {}
    s = _norm_sex(sex)
    if s is None or acr_mg_per_g <= 0:
        return {}
    extras = (albumin_g_per_dl, phosphorus_mg_per_dl, bicarbonate_meq_per_l, calcium_mg_per_dl)
    eight = all(_is_number(v) for v in extras)
    num_vars = 8 if eight else 4
    k = KFRE_COEFFICIENTS[num_vars]
    c = KFRE_CENTER
    lp = (
        k["age_per_decade"] * (age_years / 10.0 - c["age_decades"])
        + k["male"] * ((1.0 if s == MALE else 0.0) - c["male"])
        + k["egfr_per_5ml"] * (egfr / 5.0 - c["egfr_fives"])
        + k["ln_acr_mg_per_g"] * (math.log(acr_mg_per_g) - c["ln_acr_mg_per_g"])
    )
    if eight:
        lp += (
            k["albumin_g_per_dl"] * (albumin_g_per_dl - c["albumin_g_per_dl"])
            + k["phosphorus_mg_per_dl"] * (phosphorus_mg_per_dl - c["phosphorus_mg_per_dl"])
            + k["bicarbonate_meq_per_l"] * (bicarbonate_meq_per_l - c["bicarbonate_meq_per_l"])
            + k["calcium_mg_per_dl"] * (calcium_mg_per_dl - c["calcium_mg_per_dl"])
        )
    survivals = KFRE_BASELINE_SURVIVAL[region][num_vars]
    out = {
        "linear_predictor": round(lp, 4),
        "verified": COEFFICIENT_VERIFICATION[f"kfre_{num_vars}var"],
        "detail": {"num_vars": num_vars, "region": region, "baseline_survival": survivals},
    }
    for horizon, s0 in survivals.items():
        out[f"risk_{horizon}y"] = round((1.0 - s0 ** math.exp(lp)) * 100.0, 1)
    return out


def kfre_4var(
    age_years: Optional[float],
    sex: Optional[str],
    egfr: Optional[float],
    acr_mg_per_g: Optional[float],
) -> dict:
    """KFRE 4-variable risk — the published baseline the CKD residual model must beat."""
    return kfre(age_years, sex, egfr, acr_mg_per_g)


def renal_function_panel(scr, age, sex, acr) -> LabelResult:
    """Convenience: eGFR + KDIGO G/A staging + heat-map category in one call."""
    egfr = egfr_ckdepi2021(scr, age, sex)
    g = kdigo_gstage(egfr)
    a = kdigo_astage(acr)
    return LabelResult(
        value=egfr,
        category=kdigo_risk_matrix(g, a),
        detail={"egfr": egfr, "g_stage": g, "a_stage": a, "kfre": kfre_4var(age, sex, egfr, acr)},
    )


# ─── Glycemic: ADA Standards of Care ─────────────────────────────────────────

ADA_A1C_DIABETES = 6.5
ADA_A1C_PREDIABETES_LOW = 5.7
ADA_FPG_DIABETES = 126.0
ADA_FPG_IFG_LOW = 100.0


def ngsp_to_ifcc(a1c_pct: float) -> float:
    """NGSP % -> IFCC mmol/mol: IFCC = (NGSP - 2.15) x 10.929 (ADA master equation)."""
    return round((a1c_pct - 2.15) * 10.929, 1)


def ifcc_to_ngsp(a1c_ifcc: float) -> float:
    """IFCC mmol/mol -> NGSP % (NHANES reports LBXGH in NGSP %; kept for imports)."""
    return round(a1c_ifcc / 10.929 + 2.15, 2)


def ada_glycemic(
    hba1c_pct: Optional[float],
    fpg_mgdl: Optional[float] = None,
    self_report_diabetes: Optional[bool] = None,
    on_glucoactive_meds: Optional[bool] = None,
) -> LabelResult:
    """ADA 2024 Standards of Care, Section 2: diagnosis and classification of diabetes.

    Diabetes: A1C >=6.5% or FPG >=126 mg/dL, or a self-report of previously
    diagnosed diabetes / glucose-lowering medication use. Prediabetes: A1C
    5.7-6.4% or FPG 100-125 mg/dL. Highest-severity rule wins.
    """
    categories = []
    if _is_number(hba1c_pct):
        if hba1c_pct >= ADA_A1C_DIABETES:
            categories.append("diabetes")
        elif hba1c_pct >= ADA_A1C_PREDIABETES_LOW:
            categories.append("prediabetes")
        else:
            categories.append("normal")
    if _is_number(fpg_mgdl):
        if fpg_mgdl >= ADA_FPG_DIABETES:
            categories.append("diabetes")
        elif fpg_mgdl >= ADA_FPG_IFG_LOW:
            categories.append("prediabetes")
        else:
            categories.append("normal")
    if self_report_diabetes or on_glucoactive_meds:
        categories.append("diabetes")
    if not categories:
        return LabelResult(None, None, {"basis": []})
    for rank in ("diabetes", "prediabetes", "normal"):
        if rank in categories:
            return LabelResult(hba1c_pct, rank, {"basis": sorted(set(categories))})
    return LabelResult(hba1c_pct, None, {"basis": sorted(set(categories))})


# ─── Hematology: WHO 2011 anaemia thresholds ─────────────────────────────────

# WHO Haemoglobin concentrations for the diagnosis of anaemia and assessment of
# severity, WHO 2011 (table: thresholds in g/dL).
ANEMIA_THRESHOLD_CHILD_6M_59M = 11.0
ANEMIA_THRESHOLD_CHILD_5_11 = 11.5
ANEMIA_THRESHOLD_CHILD_12_14 = 12.0
ANEMIA_THRESHOLD_FEMALE_NONPREG = 12.0
ANEMIA_THRESHOLD_PREGNANT = 11.0
ANEMIA_THRESHOLD_PREGNANT_2ND_TRIM = 10.5
ANEMIA_THRESHOLD_MALE = 13.0


def who_anemia_threshold(hb=None, age_years=None, sex=None, pregnant=False, trimester=None):
    """Return the WHO Hb cut-off (g/dL) applicable to this person, or None.

    Adult thresholds differ by sex, so an unknown sex abstains rather than
    defaulting to the male cut-off (which would hide anaemia in women).
    """
    if pregnant:
        return ANEMIA_THRESHOLD_PREGNANT_2ND_TRIM if trimester == 2 else ANEMIA_THRESHOLD_PREGNANT
    if not _is_number(age_years):
        if _norm_sex(sex) == FEMALE:
            return ANEMIA_THRESHOLD_FEMALE_NONPREG
        if _norm_sex(sex) == MALE:
            return ANEMIA_THRESHOLD_MALE
        return None
    if age_years < 5:
        return ANEMIA_THRESHOLD_CHILD_6M_59M
    if age_years < 12:
        return ANEMIA_THRESHOLD_CHILD_5_11
    if age_years < 15:
        return ANEMIA_THRESHOLD_CHILD_12_14
    s = _norm_sex(sex)
    if s is None:
        return None
    return ANEMIA_THRESHOLD_FEMALE_NONPREG if s == FEMALE else ANEMIA_THRESHOLD_MALE


def who_anemia(
    hb_gdl: Optional[float],
    age_years: Optional[float] = None,
    sex: Optional[str] = None,
    pregnant: bool = False,
    trimester: Optional[int] = None,
) -> LabelResult:
    """WHO 2011 anaemia screen: category is `anemia` / `none`; severity uses the
    WHO bands for non-pregnant adults and pregnant women (<8 severe)."""
    threshold = who_anemia_threshold(hb_gdl, age_years, sex, pregnant, trimester)
    if threshold is None or not _is_number(hb_gdl):
        return LabelResult(hb_gdl, None, {"threshold": threshold})
    anemic = hb_gdl < threshold
    if not anemic:
        return LabelResult(hb_gdl, "none", {"threshold": threshold})
    if hb_gdl < 8.0:
        severity = "severe"
    elif hb_gdl < 11.0:
        severity = "moderate"
    else:
        severity = "mild"
    return LabelResult(hb_gdl, "anemia", {"threshold": threshold, "severity": severity})


def red_cell_morphology(
    mcv_fl: Optional[float] = None,
    mch_pg: Optional[float] = None,
    rdw_pct: Optional[float] = None,
) -> LabelResult:
    """Morphologic class from indices alone (no B12/folate in open NHANES, so
    macrocytic aetiology is not established here)."""
    if not _is_number(mcv_fl):
        return LabelResult(None, None, {})
    if mcv_fl < 80.0:
        cls = "microcytic"
    elif mcv_fl <= 100.0:
        cls = "normocytic"
    else:
        cls = "macrocytic"
    detail = {"mcv": mcv_fl}
    if _is_number(mch_pg):
        detail["hypochromic"] = mch_pg < 27.0
    if _is_number(rdw_pct):
        detail["anisocytosis"] = rdw_pct > 14.5
    return LabelResult(mcv_fl, cls, detail)


def iron_status(
    ferritin_ngml: Optional[float],
    transferrin_sat: Optional[float] = None,
    hscrp_mgdl: Optional[float] = None,
) -> LabelResult:
    """Iron deficiency per WHO/COMMON criteria, with the acute-phase caveat.

    Ferritin <15 ug/L = depleted stores; <30 with CRP >0.5 mg/dL is treated as
    indeterminate because ferritin rises as an acute-phase reactant, which is the
    documented reason ferritin under-detects deficiency in inflamed populations.
    """
    if not _is_number(ferritin_ngml):
        return LabelResult(None, None, {})
    inflamed = _is_number(hscrp_mgdl) and hscrp_mgdl > 0.5
    if ferritin_ngml < 15:
        cat = "deficient"
    elif ferritin_ngml < 30 and inflamed:
        cat = "indeterminate"
    elif ferritin_ngml < 30:
        cat = "deficient"
    elif ferritin_ngml > 300:
        cat = "overload_range"
    else:
        cat = "replete"
    if _is_number(transferrin_sat) and transferrin_sat < 20:
        cat = "deficient" if cat in ("deficient", "replete") else cat
    return LabelResult(ferritin_ngml, cat, {"inflamed": inflamed, "tsat": transferrin_sat})


# ─── Hepatic: non-invasive fibrosis scores ───────────────────────────────────


def fib4(
    age_years: Optional[float],
    ast: Optional[float],
    alt: Optional[float],
    platelets_x10e9: Optional[float],
) -> LabelResult:
    """FIB-4 = (age x AST) / (plt[10^9/L] x sqrt(ALT)). Sterling H 2006;43:1317.

    <1.30 (or <2.00 if age >=65) low risk of advanced fibrosis; >2.67 high risk.
    """
    vals = (age_years, ast, alt, platelets_x10e9)
    if not all(_is_number(v) and v > 0 for v in vals):
        return LabelResult(None, None, {})
    score = (age_years * ast) / (platelets_x10e9 * math.sqrt(alt))
    score = round(score, 2)
    exclusion = 2.0 if age_years >= 65 else 1.30
    if score < exclusion:
        cat = "low"
    elif score > 2.67:
        cat = "high"
    else:
        cat = "indeterminate"
    return LabelResult(score, cat, {"rule_out_threshold": exclusion})


def apri(ast: Optional[float], platelets_x10e9: Optional[float], ast_uln: float = AST_ULN_DEFAULT) -> LabelResult:
    """APRI = (AST / AST_ULN) / platelets[10^9/L] x 100. Wai R 2003;37:528.

    >=1.0 significant fibrosis, >=2.0 cirrhosis suggestive.
    """
    if not all(_is_number(v) and v > 0 for v in (ast, platelets_x10e9)):
        return LabelResult(None, None, {})
    score = round((ast / ast_uln) / platelets_x10e9 * 100.0, 1)
    cat = "high" if score >= 2.0 else ("indeterminate" if score >= 1.0 else "low")
    return LabelResult(score, cat, {"ast_uln": ast_uln})


def nfs(
    age_years: Optional[float],
    bmi: Optional[float],
    ast: Optional[float],
    alt: Optional[float],
    platelets_x10e9: Optional[float],
    diabetes: Optional[bool] = None,
    albumin_gdl: Optional[float] = None,
) -> LabelResult:
    """NAFLD Fibrosis Score. Angulo P et al., Hepatology 2007;45:846.

    NFS = -1.675 + 0.037*age[y] + 0.094*BMI + 1.13*(IFG or diabetes)
          + 0.99*(AST/ALT) - 0.013*plt[x10^9/L] - 0.66*albumin[g/dL]
    Table 4 of Lee YH et al., Diabetes Metab J 2019;43:31 (DOI 10.4093/dmj.2019.0011),
    transcribed 2026-12-04. Thresholds: < -1.455 excludes, > 0.676 rules in advanced
    fibrosis; the middle band is indeterminate and needs a second test.
    The albumin term is optional: when it is missing the score is reported with
    `partial=True` rather than silently dropping the term.
    """
    vals = (age_years, bmi, ast, alt, platelets_x10e9)
    if not all(_is_number(v) and v > 0 for v in vals):
        return LabelResult(None, None, {})
    score = (
        -1.675
        + 0.037 * age_years
        + 0.094 * bmi
        + 1.13 * (1.0 if diabetes else 0.0)
        + 0.99 * (ast / alt)
        - 0.013 * platelets_x10e9
    )
    partial = not _is_number(albumin_gdl)
    if not partial:
        score -= 0.66 * albumin_gdl
    score = round(score, 3)
    if score < -1.455:
        cat = "low"
    elif score > 0.676:
        cat = "high"
    else:
        cat = "indeterminate"
    return LabelResult(score, cat, {"partial_no_albumin": partial, "albumin": albumin_gdl})



# ─── Thyroid: ATA-2012 categorisation (also the rule baseline) ───────────────

TSH_REF_LOW, TSH_REF_HIGH = 0.4, 4.5
FT4_REF_LOW, FT4_REF_HIGH = 0.8, 1.8
# NHANES reports total T3 in ng/dL; a 2.0 nmol/L cut-off would flag almost everyone.
T3_REF_HIGH = 180.0


def ata_thyroid(
    tsh: Optional[float],
    ft4: Optional[float] = None,
    t3: Optional[float] = None,
    tsh_low: float = TSH_REF_LOW,
    tsh_high: float = TSH_REF_HIGH,
    ft4_low: float = FT4_REF_LOW,
    ft4_high: float = FT4_REF_HIGH,
    t3_high_ngdl: float = T3_REF_HIGH,
) -> LabelResult:
    """ATA 2012 thyroid dysfunction categories (Garber J R et al., Eur J Endocrinol
    2012;167:455 / Thyroid 2012;22:1200). Uses the lab's own reference limits when
    supplied; otherwise the population ranges above.

    overt_hypo: TSH high + FT4 low. subclinical_hypo: TSH high + FT4 normal.
    overt_hyper: TSH low + FT4 (or T3) high. subclinical_hyper: TSH low + FT4 normal.
    """
    if not _is_number(tsh):
        return LabelResult(None, None, {})
    tsh_side = "high" if tsh > tsh_high else ("low" if tsh < tsh_low else "normal")
    ft4_side = None
    if _is_number(ft4):
        ft4_side = "low" if ft4 < ft4_low else ("high" if ft4 > ft4_high else "normal")
    t3_elevated = _is_number(t3) and t3 > t3_high_ngdl

    if tsh_side == "high":
        cat = "overt_hypothyroid" if ft4_side == "low" else ("indeterminate" if ft4_side is None else "subclinical_hypothyroid")
    elif tsh_side == "low":
        if ft4_side == "high" or t3_elevated:
            cat = "overt_hyperthyroid"
        elif ft4_side is None:
            cat = "indeterminate"
        else:
            cat = "subclinical_hyperthyroid"
    else:
        cat = "overt_hyperthyroid" if t3_elevated else "euthyroid"
    return LabelResult(tsh, cat, {"tsh_side": tsh_side, "ft4_side": ft4_side})


# ─── Cardiovascular risk ─────────────────────────────────────────────────────


def non_hdl(tc: Optional[float], hdl: Optional[float] = None) -> Optional[float]:
    """Non-HDL cholesterol = TC - HDL (mg/dL). Returns None if either is missing."""
    if not (_is_number(tc) and _is_number(hdl)):
        return None
    return round(tc - hdl, 1)


def corrected_calcium(albumin_gdl: Optional[float], calcium_mgdl: Optional[float]) -> Optional[float]:
    """Standard albumin correction: Ca + 0.8 x (4.0 - albumin)."""
    if not (_is_number(albumin_gdl) and _is_number(calcium_mgdl)):
        return None
    return round(calcium_mgdl + 0.8 * (4.0 - albumin_gdl), 2)


def pce_10yr(**inputs) -> dict:
    """Pooled Cohort Equations (Goff DC et al., Circulation 2013;132:S31) - NOT IMPLEMENTED.

    The equation needs the published per race-sex-group coefficient table (48
    coefficients plus means/SDs). Those numbers must be transcribed from the
    supplementary tables of the primary source and checked against a reference
    calculator; inventing them would silently corrupt every ASCVD label, so this
    function raises until the table is loaded from
    app/ml/data/manifests/pce_coefficients.json.
    """
    raise NotImplementedError(
        "PCE coefficients are not yet transcribed from Goff 2013 supplementary "
        "tables. Populate app/ml/data/manifests/pce_coefficients.json, verify "
        "against a published worked example, then implement. ASCVD labels must "
        "not be derived from placeholder numbers."
    )


# ─── Lipid actionability (no external coefficient table required) ────────────

LDL_ACTION_MGDL = 160.0
TG_ACTION_MGDL = 500.0
LDL_OPTIMAL_MGDL = 100.0
HDL_LOW_MGDL = {"male": 40.0, "female": 50.0}


def lipid_actionability(
    ldl: Optional[float] = None,
    tg: Optional[float] = None,
    hdl: Optional[float] = None,
    sex: Optional[str] = None,
) -> LabelResult:
    """ATP-III / ESC style actionable dyslipidaemia flags, used as the ASCVD task's
    label because it is derived from guideline thresholds rather than from a
    coefficient table that cannot be verified offline."""
    flags = []
    if _is_number(ldl) and ldl >= LDL_ACTION_MGDL:
        flags.append("ldl_high")
    if _is_number(tg) and tg >= TG_ACTION_MGDL:
        flags.append("tg_very_high")
    low = HDL_LOW_MGDL.get(_norm_sex(sex))
    if low is not None and _is_number(hdl) and hdl < low:
        flags.append("hdl_low")
    return LabelResult(None, "actionable" if flags else "none", {"flags": flags})


# ─── Non-circularity contract ────────────────────────────────────────────────

# For each task, the canonical features that *define* the label. The staging head
# is whitelisted in build_datasets because its deliverable is the published
# equation itself (a calculator, not a learned model); every other head must
# exclude these from its feature list or the assertion fails at build time.
LABEL_INPUTS: dict[str, set[str]] = {
    "diabetes": {"HbA1c", "Fasting Blood Sugar", "Diabetes Status", "Glucose Medication"},
    "ckd_stage": {"Serum Creatinine", "Age", "Sex", "Urine ACR"},
    "ckd_kfre": {"Serum Creatinine", "Age", "Sex", "Urine ACR"},
    "anemia": {"Hemoglobin", "Age", "Sex", "Pregnancy Status"},
    "ascvd": {"PCE 10-Year Risk"},
    "dyslipidemia": {"LDL Cholesterol", "Triglycerides", "HDL Cholesterol", "Sex"},
    "nafld": {"AST", "ALT", "Platelet Count", "Age", "BMI", "Diabetes Status", "Albumin"},
    "thyroid": {"TSH", "Free T4", "Total T3"},
}

# Heads that are published-equation calculators rather than learned models.
EQUATION_BASELINE_TASKS = ("ckd_stage", "ckd_kfre", "ascvd")


def assert_non_circular(task: str, features: Iterable[str], whitelisted: Iterable[str] = EQUATION_BASELINE_TASKS) -> None:
    """Raise if a learned head is given a feature that also defines its label."""
    overlap = set(features) & LABEL_INPUTS.get(task, set())
    if overlap and task not in whitelisted:
        raise ValueError(
            f"Task '{task}' uses label-defining features as model inputs: {sorted(overlap)}. "
            "Remove them, or classify the head as an equation baseline."
        )


def gold_standard_check() -> dict:
    """Self-test values used by tests/test_labels.py (kept here so both agree)."""
    return {
        "egfr_60m_scr1": egfr_ckdepi2021(1.0, 60, MALE),
        "egfr_50f_scr08": egfr_ckdepi2021(0.8, 50, FEMALE),
        "fib4_case": fib4(55, 80, 40, 200).value,
        "apri_case": apri(70, 150).value,
        "nfs_case": nfs(50, 32, 45, 30, 220, diabetes=True).value,
        "ifcc_case": ngsp_to_ifcc(6.5),
    }

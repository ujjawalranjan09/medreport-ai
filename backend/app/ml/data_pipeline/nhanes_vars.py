"""Verified NHANES column -> canonical feature names.

Every name here was read off the downloaded .xpt files (pandas.read_sas column
list plus the NAMESTR label block), not from memory. Units are the source units
the build step sees; where a canonical feature's storage unit differs, the
conversion is delegated to app.ml.features.units rather than repeated here.

Two findings that memory got wrong and the files got right:

* In BIOPRO, LBXSATSI is ALT and LBXSASSI is AST (the letter order is the
  opposite of what the abbreviations suggest). Confirmed in both the 2021-2023
  and 2017-2018 files by the embedded variable labels.
* The triglyceride file stores TG as LBXTLG in 2021-2023 and LBXTR in
  2017-2018, and the 2021-2023 cycle has no blood-pressure file at all
  (DEHOX_L / BPX_L / P_BPX are all 404), which is why the ASCVD head is built
  from 2017-2018.
"""

from __future__ import annotations

DEMO_MAP = {
    "RIDAGEYR": "Age",
    "RIAGENDR": "_sex_code",
    "RIDRETH3": "_race_code",
    "RIDEXPRG": "_pregnant_code",
}

LAB_MAP: dict[str, dict[str, str]] = {
    "GHB": {"LBXGH": "HbA1c"},
    "GLU": {"LBXGLU": "Fasting Blood Sugar"},
    "BIOPRO": {
        "LBXSCR": "Serum Creatinine",
        "LBXSBU": "Blood Urea Nitrogen",
        "LBXSAL": "Albumin",
        "LBXSTB": "Serum Bilirubin",
        "LBXSCA": "Calcium",
        "LBXSPH": "Phosphorus",
        "LBXSC3SI": "Bicarbonate",
        "LBXSUA": "Uric Acid",
        "LBXSASSI": "AST",
        "LBXSATSI": "ALT",
        "LBXSGTSI": "GGT",
        "LBXSAPSI": "Alkaline Phosphatase",
    },
    "ALB_CR": {"URDACT": "Urine ACR"},
    "CBC": {
        "LBXHGB": "Hemoglobin",
        "LBXHCT": "Hematocrit",
        "LBXPLTSI": "Platelet Count",
        "LBXWBCSI": "WBC Count",
        "LBXNEPCT": "Neutrophil Pct",
        "LBXLYPCT": "Lymphocyte Pct",
        "LBXMCVSI": "MCV",
        "LBXMCHSI": "MCH",
        "LBXRDW": "RDW",
        "LBXMPSI": "PDW",
    },
    "FERTIN": {"LBXFER": "Ferritin"},
    "TCHOL": {"LBXTC": "Total Cholesterol"},
    "HDL": {"LBDHDD": "HDL Cholesterol"},
    "TRIGLY": {"LBXTLG": "Triglycerides", "LBXTR": "Triglycerides", "LBDLDL": "LDL Cholesterol"},
    "HSCRP": {"LBXHSCRP": "CRP (hs)"},
    "BMX": {"BMXBMI": "BMI"},
    "DIQ": {"DIQ010": "_diabetes_code"},
    "SMQ": {"SMQ040": "_smoking_code"},
    "THYROD": {
        "LBXTSH1": "TSH",
        "LBXT4F": "Free T4",
        "LBXTT4": "Total T4",
        "LBXTT3": "Total T3",
        "LBXTPO": "Anti-TPO Antibody",
    },
    "BPQ": {"BPQ020": "_htn_code", "BPQ040": "_bp_meds_code"},
    "BPX": {
        "BPXSY1": "_sbp_1",
        "BPXSY2": "_sbp_2",
        "BPXSY3": "_sbp_3",
        "BPXSY4": "_sbp_4",
        "BPXDI1": "_dbp_1",
        "BPXDI2": "_dbp_2",
        "BPXDI3": "_dbp_3",
        "BPXDI4": "_dbp_4",
    },
}

# Weighting / design variables carried through untouched.
DESIGN_VARS = ("WTMEC2YR", "WTPH2YR", "WTSAF2YR", "WTINT2YR", "SDMVPSU", "SDMVSTRA")

# cycle -> (file prefix/suffix pattern, component base names actually downloaded)
CYCLE_COMPONENTS: dict[str, tuple[str, list[str]]] = {
    "2021-2023": ("{base}_L", ["DEMO", "GHB", "GLU", "BIOPRO", "ALB_CR", "CBC", "FERTIN", "TCHOL", "HDL", "TRIGLY", "HSCRP", "BMX", "DIQ", "SMQ"]),
    "2017-2020P": ("P_{base}", ["DEMO", "GHB", "GLU", "BIOPRO", "ALB_CR", "CBC", "FERTIN", "TCHOL", "HDL", "TRIGLY", "SMQ"]),
    "2017-2018": ("{base}_J", ["DEMO", "GHB", "GLU", "BIOPRO", "ALB_CR", "CBC", "FERTIN", "TCHOL", "HDL", "TRIGLY", "HSCRP", "BMX", "DIQ", "SMQ", "BPX", "BPQ"]),
    "2007-2008": ("THYROD_E", ["THYROD", "DEMO"]),
    "2011-2012": ("THYROD_G", ["THYROD", "DEMO"]),
}

# NHANES coded values -> the strings labels.py and the feature schema expect.
SEX_CODE = {1: "male", 2: "female"}
PREGNANT_CODE = {1: "yes"}
DIABETES_CODE = {1: "yes", 2: "no", 3: "borderline"}
# BPQ020 "ever told you had high blood pressure", BPQ040 "taking BP medication".
HTN_CODE = {1: "yes", 2: "no", 3: "borderline"}
BP_MEDS_CODE = {1: "yes", 2: "no"}
# SMQ040 asks "have you smoked at least 100 cigarettes in your ENTIRE life?"
SMOKING_CODE = {1: "ever", 2: "never"}
RACE_CODE = {
    1: "white",
    2: "black",
    3: "hispanic",
    4: "other",
    6: "nonhispanic_white",
    7: "nonhispanic_black",
    8: "hispanic",
    9: "other",
}


# Components whose released file name does not follow the cycle pattern.
FILE_OVERRIDES = {
    ("2007-2008", "DEMO"): "DEMO_E",
    ("2011-2012", "DEMO"): "DEMO_G",
}


def file_for(cycle: str, base: str) -> str:
    override = FILE_OVERRIDES.get((cycle, base))
    if override:
        return override
    pattern = CYCLE_COMPONENTS[cycle][0]
    return pattern.format(base=base)


def column_map_for(base: str) -> dict[str, str]:
    """Source column -> canonical name for one component file."""
    if base == "DEMO":
        return dict(DEMO_MAP)
    return dict(LAB_MAP.get(base, {}))

"""Unit conversion for heterogeneous lab reports.

Indian lab reports arrive in SI units (mmol/L, umol/L, g/L) while every scoring
function in labels.py is defined against conventional US units. Conversions are
declared once here, are applied in features.canonicalize(), and are mirrored in
app/ml/data/manifests/unit_conversions.json so the data pipeline and the runtime
service cannot drift apart.

Detection is unit-string driven, never value driven: a hemoglobin of 130 is
almost certainly g/L, but a creatinine of 130 could be umol/L or an input error,
so guessing from magnitude is not allowed.
"""

from __future__ import annotations

from typing import Optional

# canonical feature -> {source_unit_lower: multiply-by}
#
# Cell-count spellings, first key = the canonical unit the heads are trained in. The leading
# "u" forms are folded to "µ" by normalize_unit(), so both spellings of "/µL" are listed.
_CELL_COUNT_UNITS: dict[str, float] = {
    "10^9/l": 1.0, "10^3/ul": 1.0, "10*3/ul": 1.0, "10e9/l": 1.0, "x10^9/l": 1.0,
    "thou/ul": 1.0, "k/ul": 1.0, "10^3/mm3": 1.0,
    "/cumm": 0.001, "per ul": 0.001, "/ul": 0.001, "ul": 0.001, "µl": 0.001, "/µl": 0.001,
    "cells/ul": 0.001, "cells/cumm": 0.001, "no/ul": 0.001, "no/cumm": 0.001,
    "/cmm": 0.001, "per cmm": 0.001, "mm3": 0.001, "/mm3": 0.001, "cu mm": 0.001,
}

CONVERSIONS: dict[str, dict[str, float]] = {
    "Serum Creatinine": {"mg/dl": 1.0, "µmol/l": 1 / 88.4, "umol/l": 1 / 88.4, "mcmol/l": 1 / 88.4},
    "Fasting Blood Sugar": {"mg/dl": 1.0, "mmol/l": 18.018},
    "Blood Glucose": {"mg/dl": 1.0, "mmol/l": 18.018},
    "Hemoglobin": {"g/dl": 1.0, "g/l": 0.1, "gm%": 1.0},
    "Hematocrit": {"%": 1.0, "l/l": 100.0},
    "Total Cholesterol": {"mg/dl": 1.0, "mmol/l": 38.67},
    "LDL Cholesterol": {"mg/dl": 1.0, "mmol/l": 38.67},
    "HDL Cholesterol": {"mg/dl": 1.0, "mmol/l": 38.89},
    "Triglycerides": {"mg/dl": 1.0, "mmol/l": 88.57},
    "Serum Bilirubin": {"mg/dl": 1.0, "µmol/l": 1 / 17.104, "umol/l": 1 / 17.104},
    "Albumin": {"g/dl": 1.0, "g/l": 0.1},
    "Uric Acid": {"mg/dl": 1.0, "µmol/l": 1 / 59.48, "umol/l": 1 / 59.48},
    "Ferritin": {"ng/ml": 1.0, "µg/l": 1.0, "ug/l": 1.0},
    "TSH": {"µiu/ml": 1.0, "uiu/ml": 1.0, "miu/l": 1.0},
    "Free T4": {"ng/dl": 1.0, "pmol/l": 1 / 12.87},
    "Total T4": {"µg/dl": 1.0, "ug/dl": 1.0, "nmol/l": 1 / 12.87},
    "Total T3": {"ng/dl": 1.0, "nmol/l": 1 / 0.651},
    "HbA1c": {"%": 1.0, "ngsp": 1.0},
    "25-OH Vitamin D": {"ng/ml": 1.0, "nmol/l": 1 / 2.496},
    "Vitamin B12": {"pg/ml": 1.0, "pmol/l": 1 / 0.7378},
    "Urine ACR": {"mg/g": 1.0, "mg/mmol": 8.84},
    # schema.py's canonical unit for the cell counts is 10^9/L, which is numerically the same
    # scale as the NHANES 10^3/uL columns the heads were trained on (PLTSI, LBXWBCSI). Indian
    # reports print the same analyte as absolute counts per cmm, 1e3 larger. DengueNet is the
    # exception: its cohorts are all per-cumm and its ratios (PLI, SII, TLP) are defined on that
    # scale, so the dengue path must not be canonicalised through this table.
    # A printed "lakhs/cmm" is 10^5/mL, i.e. the per-cumm count written in lakhs: x100 to reach
    # 10^9/L. Indian panels use this spelling for platelets far more often than the absolute count.
    "Platelet Count": _CELL_COUNT_UNITS | {"lakhs/cumm": 100.0, "lakhs/ul": 100.0,
                                           "lakhs/cmm": 100.0, "lakhs/dl": 100.0},
    "WBC Count": _CELL_COUNT_UNITS,
    "CRP (hs)": {"mg/dl": 1.0, "mg/l": 0.1},
    "Urea": {"mg/dl": 1.0, "mmol/l": 6.006},
    "Potassium": {"mEq/l": 1.0, "mmol/l": 1.0},
    "Serum Potassium": {"mEq/l": 1.0, "mmol/l": 1.0},
    "Post Prandial Glucose": {"mg/dl": 1.0, "mmol/l": 18.018},
    "Blood Urea Nitrogen": {"mg/dl": 1.0, "mmol/l": 2.801},
    "SGPT": {"u/l": 1.0},
    "SGOT": {"u/l": 1.0},
    "Parasite Index": {"%": 1.0},
    "Sodium": {"mEq/l": 1.0, "mmol/l": 1.0},
    "Calcium": {"mg/dl": 1.0, "mmol/l": 4.008},
}

# HbA1c reported on the IFCC scale needs the master equation, not a linear factor.
HBA1C_IFCC_UNITS = ("mmol/mol", "ifcc")


# A leading ASCII "u" is how Indian and most EHR-printed reports spell the Greek mu.
# Without folding it, "uIU/mL" is not found in CONVERSIONS and passes through
# unconverted, which is exactly the silent-scale error this module exists to prevent.
_MICRO_PREFIXES = ("uiu", "ug", "umol", "ul", "usi")


def normalize_unit(unit: Optional[str]) -> str:
    if not unit:
        return ""
    out = str(unit).strip().lower().replace("μ", "µ").replace("micro", "µ")
    if out.startswith("u") and out.startswith(_MICRO_PREFIXES):
        out = "µ" + out[1:]
    return out


def _norm_table(feature: str):
    table = CONVERSIONS.get(feature)
    if table is None:
        return None
    return {normalize_unit(k): v for k, v in table.items()}


def convert(feature: str, value: Optional[float], unit: Optional[str]) -> tuple[Optional[float], Optional[str]]:
    """Return (value_in_target_unit, target_unit). Unknown units pass through
    unchanged so plausibility bounds can reject them rather than a silent guess."""
    if value is None:
        return None, None
    src = normalize_unit(unit)
    table = _norm_table(feature)
    if not src:
        return value, next(iter(table), None) if table else None
    if feature == "HbA1c" and src in HBA1C_IFCC_UNITS:
        from app.ml.labels import ifcc_to_ngsp

        return ifcc_to_ngsp(value), "%"
    if table is None or src not in table:
        return value, src
    return round(value * table[src], 4), next(iter(table))


def is_known_unit(feature: str, unit: Optional[str]) -> bool:
    table = _norm_table(feature)
    if table is None:
        return False
    src = normalize_unit(unit)
    return (not src) or src in table or (feature == "HbA1c" and src in HBA1C_IFCC_UNITS)


def as_dict() -> dict:
    """Serialisable view for manifests/unit_conversions.json."""
    return {
        "conversions": {k: {u: round(f, 6) for u, f in v.items()} for k, v in CONVERSIONS.items()},
        "special": {"HbA1c mmol/mol": "IFCC -> NGSP master equation (NGSP = IFCC/10.929 + 2.15)"},
        "policy": "value-based unit guessing is prohibited; unknown units pass through and are bounded by plausibility.py",
    }

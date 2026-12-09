"""Shared engineered ratios for every disease model.

The seven dengue ratios previously existed twice: compute_clinical_ratios() in
ml/data_loader.py and DengueClassifier._enrich_lab_dict() in ml/dengue_model.py.
Both are replaced by this module, and tests/test_feature_layer.py asserts
byte-level agreement with the original formulas so dengue feature vectors and
their cache signatures do not change.

Division guards keep the original `+ 1e-5` behaviour exactly: altering them would
shift every cached dengue input.
"""

from __future__ import annotations

from typing import Mapping, MutableMapping, Optional

# Defaults preserved from data_loader.FEATURE_DEFAULTS so that a missing assay
# produces the same ratio value the dengue model saw before consolidation.
BASE_DEFAULTS: dict[str, float] = {
    "Platelet Count": 250000.0,   # /cumm in the legacy cohorts
    "Hematocrit": 42.0,
    "WBC Count": 7000.0,
    "Hemoglobin": 14.0,
    "Neutrophil Pct": 55.0,
    "Lymphocyte Pct": 35.0,
    "SGOT": 25.0,
    "SGPT": 30.0,
    "MPV": 10.0,
}

EPS = 1e-5

RATIO_DEFINITIONS: dict[str, str] = {
    "PLI": "(Hematocrit / (Platelet Count + 1e-5)) * 100",
    "NLR": "Neutrophil Pct / (Lymphocyte Pct + 1e-5)",
    "TLP": "(Platelet Count * WBC Count) / 1e6",
    "SII": "(Platelet Count * Neutrophil Pct) / (Lymphocyte Pct + 1e-5)",
    "De_Ritis_Ratio": "SGOT / (SGPT + 1e-5)",
    "PCT": "(Platelet Count * MPV) / 10000",
    "LHI": "(Hematocrit * 1000) / (WBC Count + 1e-5)",
    "AST_PLT": "SGOT / (Platelet Count[10^9/L] + 1e-5)",
    "TG_HDL": "Triglycerides / (HDL Cholesterol + 1e-5)",
    "NON_HDL": "Total Cholesterol - HDL Cholesterol",
    "ACR": "Urine Albumin / Urine Creatinine (mg/mmol) * 8.84 -> mg/g",
    "CORRECTED_CALC": "Calcium + 0.8 * (4.0 - Albumin)",
}


def compute_ratios(
    lab: MutableMapping[str, Optional[float]],
    *,
    legacy_defaults: bool = True,
    defaults: Optional[Mapping[str, float]] = None,
) -> dict[str, float]:
    """Return only the ratios whose inputs are available.

    legacy_defaults=True reproduces the dengue loader's behaviour: absent SGOT /
    SGPT / MPV fall back to the cohort means, which is what the cached training
    vectors contain. New lab-panel heads pass legacy_defaults=False so a missing
    assay stays missing instead of becoming a fabricated denominator.

    `defaults` overrides BASE_DEFAULTS for callers that keep their own cohort means
    (DengueClassifier.defaults). It must not be passed with legacy_defaults=False.
    """
    fallback = BASE_DEFAULTS if defaults is None else defaults
    out: dict[str, float] = {}

    def value(*keys: str) -> Optional[float]:
        """First present key wins. Dengue cohorts spell transaminases SGOT/SGPT and
        NHANES-derived features spell them AST/ALT; the ratio is the same either way,
        so the shared layer accepts both instead of picking a winner."""
        for key in keys:
            got = lab.get(key)
            if got is not None:
                return got
        return fallback.get(keys[0]) if legacy_defaults else None

    plt = value("Platelet Count")
    hct = value("Hematocrit")
    wbc = value("WBC Count")
    neut = value("Neutrophil Pct")
    lymph = value("Lymphocyte Pct")
    ast = value("SGOT", "AST")
    alt = value("SGPT", "ALT")
    mpv = value("MPV")

    if hct is not None and plt is not None:
        out["PLI"] = (hct / (plt + EPS)) * 100.0
    if neut is not None and lymph is not None:
        out["NLR"] = neut / (lymph + EPS)
    if plt is not None and wbc is not None:
        out["TLP"] = (plt * wbc) / 1e6
    if plt is not None and neut is not None and lymph is not None:
        out["SII"] = (plt * neut) / (lymph + EPS)
    if ast is not None and alt is not None:
        out["De_Ritis_Ratio"] = ast / (alt + EPS)
    if plt is not None and mpv is not None:
        out["PCT"] = (plt * mpv) / 10000.0
    if hct is not None and wbc is not None:
        out["LHI"] = (hct * 1000.0) / (wbc + EPS)

    # Lab-panel ratios (new heads). Platelets arrive as 10^9/L in NHANES-derived
    # features but /cumm in the legacy dengue cohorts, so AST_PLT is computed from
    # whichever unit the caller's platelet value is in.
    plt_billed = lab.get("Platelets x10^9/L")
    if ast is not None and plt_billed is not None:
        out["AST_PLT"] = ast / (plt_billed + EPS)
    tg = lab.get("Triglycerides")
    hdl = lab.get("HDL Cholesterol")
    if tg is not None and hdl is not None:
        out["TG_HDL"] = tg / (hdl + EPS)
    tc = lab.get("Total Cholesterol")
    if tc is not None and hdl is not None:
        out["NON_HDL"] = tc - hdl
    ca = lab.get("Calcium")
    alb = lab.get("Albumin")
    if ca is not None and alb is not None:
        out["CORRECTED_CALC"] = ca + 0.8 * (4.0 - alb)

    return out


def with_ratios(lab: MutableMapping[str, Optional[float]], **kwargs) -> dict:
    """Return a copy of `lab` with ratios merged in (loader-friendly shape)."""
    merged = dict(lab)
    merged.update(compute_ratios(merged, **kwargs))
    return merged


def platelets_to_10e9(value: Optional[float]) -> Optional[float]:
    """Legacy cohorts report /cumm (x10^9/L * 1000); NHANES-derived features use 10^9/L."""
    if value is None:
        return None
    return value / 1000.0 if value > 1000.0 else value

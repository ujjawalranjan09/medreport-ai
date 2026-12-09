"""Plausibility bounds for canonical lab features.

Values outside the hard bounds are dropped (treated as missing), never clipped.
Clipping turns an OCR error such as "13.0 g/dL" read as "130" into a fabricated
physiologic value; dropping it leaves the model to abstain, which is the same
policy malaria_data_loader._RANGES already applies and which the malaria model
card documents as deliberately chosen over median imputation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

# (lo, hi) in the canonical target unit. Bounds are "compatible with life and
# with the assay", not clinical reference ranges.
HARD_BOUNDS: dict[str, tuple[float, float]] = {
    "Hemoglobin": (2.0, 25.0),            # g/dL
    "Hematocrit": (8.0, 75.0),            # %
    "Platelet Count": (1.0, 1500.0),      # 10^9/L
    "WBC Count": (0.1, 200.0),            # 10^9/L
    "Neutrophil Pct": (0.0, 100.0),
    "Lymphocyte Pct": (0.0, 100.0),
    "MCV": (50.0, 150.0),                 # fL
    "MCH": (15.0, 50.0),                  # pg
    "RDW": (9.0, 40.0),                   # %
    "MPV": (3.0, 30.0),                   # fL
    "PDW": (5.0, 40.0),                   # %
    "Fasting Blood Sugar": (20.0, 900.0),  # mg/dL
    "HbA1c": (3.0, 20.0),                 # % NGSP
    "Serum Creatinine": (0.1, 20.0),      # mg/dL
    "Blood Urea Nitrogen": (1.0, 300.0),  # mg/dL
    "Urea": (1.0, 300.0),
    "Total Cholesterol": (30.0, 800.0),   # mg/dL
    "LDL Cholesterol": (5.0, 600.0),
    "HDL Cholesterol": (5.0, 200.0),
    "Triglycerides": (10.0, 5000.0),
    "AST": (1.0, 10000.0),                # U/L
    "ALT": (1.0, 10000.0),
    "Alkaline Phosphatase": (5.0, 3000.0),
    "GGT": (1.0, 5000.0),
    "Serum Bilirubin": (0.05, 60.0),      # mg/dL
    "Albumin": (0.5, 7.0),                # g/dL
    "Ferritin": (0.5, 20000.0),           # ng/mL
    "Transferrin Saturation": (0.0, 150.0),
    "CRP (hs)": (0.0, 50.0),              # mg/dL
    "Urine ACR": (0.0, 30000.0),          # mg/g
    "TSH": (0.001, 300.0),                # uIU/mL
    "Free T4": (0.05, 10.0),              # ng/dL
    "Total T4": (0.2, 30.0),
    "Total T3": (5.0, 1500.0),            # ng/dL
    "Uric Acid": (0.5, 30.0),             # mg/dL
    "Calcium": (4.0, 20.0),               # mg/dL
    "Potassium": (1.5, 10.0),             # mEq/L
    "Sodium": (100.0, 180.0),
    "Bicarbonate": (5.0, 45.0),            # mEq/L
    "Phosphorus": (0.5, 15.0),
    "Vitamin B12": (20.0, 5000.0),        # pg/mL
    "25-OH Vitamin D": (1.0, 200.0),      # ng/mL
    "Age": (0.0, 110.0),                  # years
    "BMI": (10.0, 90.0),                  # kg/m2
    "Systolic BP": (50.0, 300.0),         # mmHg
    "Diastolic BP": (20.0, 200.0),
}


@dataclass(frozen=True)
class PlausibilityReport:
    kept: Mapping[str, float]
    dropped: Mapping[str, tuple[Optional[float], str]]

    @property
    def violations(self) -> dict:
        return dict(self.dropped)


def check(feature: str, value: Optional[float], known_bounds: bool = True) -> tuple[bool, str]:
    """(ok, reason). Unknown features pass: bounds are maintained deliberately."""
    if not known_bounds:
        return False, "non_numeric"
    if value is None:
        return False, "missing"
    bounds = HARD_BOUNDS.get(feature)
    if bounds is None:
        return True, "unbounded_feature"
    lo, hi = bounds
    if value < lo or value > hi:
        return False, f"outside_hard_bounds[{lo},{hi}]"
    return True, "ok"


def filter_lab(lab: Mapping[str, Optional[float]]) -> PlausibilityReport:
    kept: dict[str, float] = {}
    dropped: dict[str, tuple[Optional[float], str]] = {}
    for feature, value in lab.items():
        if value is None:
            dropped[feature] = (None, "missing")
        elif not isinstance(value, (int, float)):
            dropped[feature] = (None, "non_numeric")
        else:
            ok, reason = check(feature, value)
            if ok:
                kept[feature] = value
            else:
                dropped[feature] = (value, reason)
    return PlausibilityReport(kept, dropped)


def note(feature: str) -> str:
    """Human-readable bound text for model cards and error messages."""
    bounds = HARD_BOUNDS.get(feature)
    return f"{bounds[0]}-{bounds[1]}" if bounds else "unbounded"

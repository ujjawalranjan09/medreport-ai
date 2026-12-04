"""
Malaria Multi-Cohort Data Loader
================================
Harmonizes six real-world malaria cohorts collected from public repositories
into two supervised datasets:

  1. Detection dataset  : malaria vs. non-malaria (CBC features)
  2. Severity dataset   : uncomplicated (1) vs. severe (3) malaria

Sources
-------
- Bangladesh : Mendeley Data 10.17632/t8n3z7s89h.4  (2,190 patients, CC BY 4.0)
- Ghana      : BMC Medicine 10.1186/s12916-020-01823-3, Additional file 2
               (2,207 patients, CC BY 4.0)
- Burkina Faso: Mendeley Data 10.17632/cf49v47z4c.2 (300 patients, CC BY 4.0)
- Hong Kong  : Mendeley Data 10.17632/4y7zjr3n2x.1  (70 patients, CC BY-NC 3.0)
- Ghana Ashanti: Harvard Dataverse 10.7910/DVN/NGBMZM (582 cleaned, external)
- Mumbai     : BMC Infect Dis 10.1186/s12879-021-06704-5 (1,230 cleaned, external)

The raw files are never modified. Every cleaning/normalization step lives here
so that provenance and unit handling are auditable.

See ``data/malaria/README.md`` for citations, unit conversions and limitations.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "malaria")

BANGLADESH_PATH = os.path.join(DATA_DIR, "bangladesh_malaria_2191.csv")
GHANA_PATH = os.path.join(DATA_DIR, "ghana_bmc_hematology.xlsx")
BURKINA_PATH = os.path.join(DATA_DIR, "burkina_faso_vector_borne_300.csv")
HONGKONG_PATH = os.path.join(DATA_DIR, "hongkong_malaria_70.xlsx")
GHANA_ASHANTI_PATH = os.path.join(DATA_DIR, "ghana_ashanti_external.xlsx")
MUMBAI_PATH = os.path.join(DATA_DIR, "mumbai_malaria_1235.xlsx")

SOURCE_PATHS = {
    "bangladesh": BANGLADESH_PATH,
    "ghana": GHANA_PATH,
    "burkina_faso": BURKINA_PATH,
    "hong_kong": HONGKONG_PATH,
    "ghana_ashanti": GHANA_ASHANTI_PATH,
    "mumbai": MUMBAI_PATH,
}

# Sources used to fit the detection stage. The remaining cohorts are held out
# for external validation, so reported external metrics are not in-sample.
DETECTION_TRAINING_SOURCES = ("bangladesh", "ghana")
SEVERITY_TRAINING_SOURCES = ("ghana",)
EXTERNAL_SOURCES = ("burkina_faso", "hong_kong", "ghana_ashanti", "mumbai")

# CBC-only features used for malaria detection. "Malaria Parasite" is
# intentionally excluded to prevent label leakage from RDT/microscopy.
DETECTION_FEATURES = [
    "Hemoglobin",
    "WBC Count",
    "Platelet Count",
    "Neutrophil Pct",
    "Lymphocyte Pct",
    "Hematocrit",
]

# Additional features used for severity staging.
SEVERITY_FEATURES = DETECTION_FEATURES + [
    "Parasite Index",
    "Serum Bilirubin",
    "Serum Creatinine",
    "Blood Urea Nitrogen",
    "SGPT",
]

# Backwards-compatible schema exposed by the model / API.
MALARIA_FEATURES = [
    "Malaria Parasite",
    "Parasite Index",
    "Hemoglobin",
    "Platelet Count",
    "Serum Bilirubin",
    "Serum Creatinine",
    "Blood Urea Nitrogen",
    "WBC Count",
    "Fasting Blood Sugar",
    "SGPT",
]

FEATURE_DEFAULTS: Dict[str, float] = {
    "Hemoglobin": 13.5,
    "WBC Count": 7_500.0,
    "Platelet Count": 250_000.0,
    "Neutrophil Pct": 58.0,
    "Lymphocyte Pct": 33.0,
    "Hematocrit": 40.0,
    "Parasite Index": 0.0,
    "Serum Bilirubin": 0.8,
    "Serum Creatinine": 0.9,
    "Blood Urea Nitrogen": 14.0,
    "SGPT": 30.0,
    "Fasting Blood Sugar": 90.0,
    "Malaria Parasite": 0.0,
}

# Plausibility bounds used to reject unit-mangled entries.
_RANGES = {
    "Hemoglobin": (2.0, 22.0),
    "WBC Count": (200.0, 80_000.0),
    "Platelet Count": (5_000.0, 1_500_000.0),
    "Neutrophil Pct": (0.0, 100.0),
    "Lymphocyte Pct": (0.0, 100.0),
    "Hematocrit": (8.0, 65.0),
    "Parasite Index": (0.0, 60.0),
    "Serum Bilirubin": (0.05, 40.0),
    "Serum Creatinine": (0.1, 20.0),
    "Blood Urea Nitrogen": (1.0, 250.0),
    "SGPT": (1.0, 5_000.0),
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _numeric(series: pd.Series) -> pd.Series:
    """Parse numbers that may use comma decimals or stray text."""
    return pd.to_numeric(
        series.astype(str).str.replace(",", ".", regex=False).str.strip(),
        errors="coerce",
    )


def _clip_features(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    for feature in features:
        low, high = _RANGES[feature]
        df[feature] = df[feature].where(df[feature].between(low, high))
    return df


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {feature: pd.Series(dtype="float64") for feature in SEVERITY_FEATURES}
    )


def _finalize(
    frame: pd.DataFrame,
    features: List[str],
    min_present: int,
    impute: bool = True,
) -> pd.DataFrame:
    """
    Require a minimum number of measured features, then optionally impute.

    ``impute=False`` keeps ``NaN`` for unmeasured labs. The model uses that path
    so missingness is visible to the estimators instead of being replaced by a
    population default that looks like a real measurement.
    """
    present = frame[features].notna().sum(axis=1)
    frame = frame.loc[present >= min_present].copy()
    if impute:
        for feature in features:
            frame[feature] = frame[feature].fillna(FEATURE_DEFAULTS[feature])
    return frame


# ── Source adapters ───────────────────────────────────────────────────────────

def _load_bangladesh(keep_missing: bool = False) -> pd.DataFrame:
    """
    Bangladesh cohort: CBC + malaria RDT/microscopy result.
    No severity label, so it contributes to detection only.
    """
    raw = pd.read_csv(BANGLADESH_PATH)
    out = pd.DataFrame(index=raw.index)

    out["Hemoglobin"] = _numeric(raw["Hemoglobin(Hb%)"])
    out["WBC Count"] = _numeric(raw["Total WBC count(/cumm)"])
    out["Platelet Count"] = _numeric(raw["Platelet Count"])
    out["Neutrophil Pct"] = _numeric(raw["Neutrophils"])
    out["Lymphocyte Pct"] = _numeric(raw["Lymphocytes"])
    out["Hematocrit"] = _numeric(raw["HTC/PCV(%)"])

    result = raw["Result"].astype(str).str.strip().str.lower()
    out["label"] = result.map({"positive": 1, "negative": 0})
    out["severity"] = np.nan
    out["source"] = "bangladesh"

    out = _clip_features(out, DETECTION_FEATURES)
    return _finalize(out, DETECTION_FEATURES, min_present=3, impute=not keep_missing)


def _load_ghana(keep_missing: bool = False) -> pd.DataFrame:
    """
    Ghana cohort (BMC Medicine): CBC, parasite density and an explicit
    three-way clinical diagnosis. Contributes to detection and severity.
    """
    raw = pd.read_excel(
        GHANA_PATH, sheet_name="Table S2 Hematological Raw Data", header=0
    )
    out = pd.DataFrame(index=raw.index)

    out["Hemoglobin"] = _numeric(raw["hb_level"])
    out["WBC Count"] = _numeric(raw["wbc_count"]) * 1_000.0       # ×10³/µL
    out["Platelet Count"] = _numeric(raw["platelet_count"]) * 1_000.0
    out["Neutrophil Pct"] = _numeric(raw["neutrophils_percent"])
    out["Lymphocyte Pct"] = _numeric(raw["lymphocytes_percent"])
    out["Hematocrit"] = _numeric(raw["hematocrit"])

    rbc = _numeric(raw["rbc_count"]) * 1_000_000.0                # ×10⁶/µL
    density = _numeric(raw["parasite_density"])
    out["Parasite Index"] = np.where(
        (rbc > 0) & density.notna(), (density / rbc) * 100.0, np.nan
    )

    out["Serum Bilirubin"] = np.nan
    out["Serum Creatinine"] = np.nan
    out["Blood Urea Nitrogen"] = np.nan
    out["SGPT"] = np.nan

    diagnosis = raw["Clinical_Diagnosis"].astype(str).str.strip().str.lower()
    out["label"] = diagnosis.isin(["uncomplicated malaria", "severe malaria"]).astype(int)
    out["severity"] = np.select(
        [diagnosis == "uncomplicated malaria", diagnosis == "severe malaria"],
        [1.0, 3.0],
        default=np.nan,
    )
    out["source"] = "ghana"

    out = _clip_features(out, SEVERITY_FEATURES)
    return _finalize(out, SEVERITY_FEATURES, min_present=3, impute=not keep_missing)


def _load_burkina_faso(keep_missing: bool = False) -> pd.DataFrame:
    """
    Burkina Faso cohort: 109-variable clinical form. Only malaria diagnosis
    and a subset of hematology fields are usable; units are heterogeneous and
    values are filtered conservatively. Detection only.
    """
    raw = pd.read_csv(BURKINA_PATH, sep=";", encoding="utf-8")
    out = pd.DataFrame(index=raw.index)

    wbc = _numeric(
        raw[
            "Nombre de globules blancs (cellules/ML) / White blood cell count / WBC count (cells/ML)"
        ]
    )
    # Values below 100 are reported in ×10³/µL, larger values are cells/µL.
    out["WBC Count"] = np.where(wbc < 100, wbc * 1_000.0, wbc)

    plt = _numeric(raw["Numération plaquettaire Platelet count"])
    out["Platelet Count"] = np.where(plt < 1_500, plt * 1_000.0, plt)

    neut = _numeric(raw["Neutrophiles / Neutrophils"])
    out["Neutrophil Pct"] = np.where(neut <= 100, neut, np.nan)

    lymph = _numeric(raw["Lymphocytes "])
    out["Lymphocyte Pct"] = np.where(lymph <= 100, lymph, np.nan)

    hct = _numeric(raw["Hematocrite (Hematrocrit)"])
    # Some rows store a fraction, others an implausible value (likely Hb).
    out["Hematocrit"] = np.where(hct <= 1.0, hct * 100.0, hct)

    out["Hemoglobin"] = np.nan
    out["Parasite Index"] = np.nan
    out["Serum Bilirubin"] = np.nan
    out["Serum Creatinine"] = np.nan
    out["Blood Urea Nitrogen"] = np.nan
    out["SGPT"] = np.nan

    label = _numeric(raw["Maladies diagnostiquées/Paludisme (Malaria)"])
    out["label"] = label.fillna(0).astype(int)
    out.loc[label.isna(), "label"] = np.nan
    out["severity"] = np.nan
    out["source"] = "burkina_faso"

    out = _clip_features(out, DETECTION_FEATURES)
    return _finalize(out, DETECTION_FEATURES, min_present=2, impute=not keep_missing)


def _load_hong_kong(keep_missing: bool = False) -> pd.DataFrame:
    """
    Hong Kong cohort: all patients are malaria positive. Provides organ
    dysfunction labs and a complications flag for severity staging.
    ``999`` is the dataset's missing-value sentinel.
    """
    raw = pd.read_excel(
        HONGKONG_PATH, sheet_name="Malaria_Study_Data_Entry2020-07", header=0
    )
    out = pd.DataFrame(index=raw.index)

    def lab(column: str) -> pd.Series:
        values = _numeric(raw[column])
        return values.replace(999.0, np.nan)

    out["Hemoglobin"] = lab("First Hb")
    out["WBC Count"] = lab("First WBC") * 1_000.0
    out["Platelet Count"] = lab("First Plt") * 1_000.0
    out["Neutrophil Pct"] = np.nan
    out["Lymphocyte Pct"] = np.nan
    out["Hematocrit"] = np.nan

    falciparum = lab("First parasitaemia (falciparum)")
    non_falciparum = lab("Fist parasitaemia (non-falciparum)")
    out["Parasite Index"] = pd.concat([falciparum, non_falciparum], axis=1).max(axis=1)

    out["Serum Bilirubin"] = lab("First Bili") / 17.1      # µmol/L → mg/dL
    out["Serum Creatinine"] = lab("First Cr") / 88.4       # µmol/L → mg/dL
    out["Blood Urea Nitrogen"] = lab("First Urea") * 2.8   # mmol/L → mg/dL
    out["SGPT"] = lab("First ALT")

    out["label"] = 1
    complications = raw["Complications"].notna()
    out["severity"] = np.where(complications, 3.0, 1.0)
    out["source"] = "hong_kong"

    out = _clip_features(out, SEVERITY_FEATURES)
    return _finalize(out, SEVERITY_FEATURES, min_present=2, impute=not keep_missing)


_ADAPTERS = {
    "bangladesh": _load_bangladesh,
    "ghana": _load_ghana,
    "burkina_faso": _load_burkina_faso,
    "hong_kong": _load_hong_kong,
}


def _load_ghana_ashanti(keep_missing: bool = False) -> pd.DataFrame:
    """
    Independent Ashanti-region cross-sectional cohort (Harvard Dataverse,
    DOI 10.7910/DVN/NGBMZM). Used for external testing only.
    """
    raw = pd.read_excel(GHANA_ASHANTI_PATH, sheet_name="Combined Data", header=0)
    out = pd.DataFrame(index=raw.index)

    out["Hemoglobin"] = _numeric(raw["HGB/g/dl"])
    out["WBC Count"] = _numeric(raw["WBC / 10^3/µL"]) * 1_000.0
    out["Platelet Count"] = _numeric(raw["PLT/10^3/µL"]) * 1_000.0
    out["Neutrophil Pct"] = _numeric(raw["NEUT/%"])
    out["Lymphocyte Pct"] = _numeric(raw["LYM/%"])
    out["Hematocrit"] = _numeric(raw["HCT/ %"])

    rbc = _numeric(raw["RBC /10^6/µl"]) * 1_000_000.0
    density = _numeric(raw["PDensity/µl"])
    out["Parasite Index"] = np.where(
        (rbc > 0) & density.notna(), (density / rbc) * 100.0, np.nan
    )

    out["Serum Bilirubin"] = np.nan
    out["Serum Creatinine"] = np.nan
    out["Blood Urea Nitrogen"] = np.nan
    out["SGPT"] = np.nan

    out["label"] = (density > 0).astype(int)
    out["severity"] = np.nan
    out["source"] = "ghana_ashanti"

    out = _clip_features(out, SEVERITY_FEATURES)
    return _finalize(out, SEVERITY_FEATURES, min_present=3, impute=not keep_missing)


_ADAPTERS["ghana_ashanti"] = _load_ghana_ashanti


def _load_mumbai(keep_missing: bool = False) -> pd.DataFrame:
    """
    Independent Mumbai (India) case-control cohort (BMC Infectious Diseases
    2021, Additional file 2, sheet "Raw Cleaned"). Includes P. vivax and
    P. falciparum cases plus dengue and non-malaria febrile controls.
    Used for external testing only; no Hb/HCT/neutrophil values are published.
    """
    raw = pd.read_excel(MUMBAI_PATH, sheet_name="Raw Cleaned", header=0)
    out = pd.DataFrame(index=raw.index)

    out["Hemoglobin"] = np.nan
    out["WBC Count"] = _numeric(raw["WBC"]) * 1_000.0        # ×10³/µL
    out["Platelet Count"] = _numeric(raw["PLT"]) * 1_000.0   # ×10³/µL
    out["Neutrophil Pct"] = np.nan
    out["Lymphocyte Pct"] = _numeric(raw["%LYM"])
    out["Hematocrit"] = np.nan
    out["Parasite Index"] = _numeric(raw["Parasitemia %"])

    out["Serum Bilirubin"] = np.nan
    out["Serum Creatinine"] = np.nan
    out["Blood Urea Nitrogen"] = np.nan
    out["SGPT"] = np.nan

    group = raw["M, N, D, MD"].astype(str).str.strip().str.upper()
    # PV / PF / PV+PF are malaria; MD is a mixed malaria-dengue label.
    out["label"] = group.isin(["PV", "PF", "PV+PF", "MD", "M"]).astype(int)
    out["severity"] = np.nan
    out["source"] = "mumbai"

    out = _clip_features(out, SEVERITY_FEATURES)
    return _finalize(out, DETECTION_FEATURES, min_present=2, impute=not keep_missing)


_ADAPTERS["mumbai"] = _load_mumbai


# ── Public API ────────────────────────────────────────────────────────────────

def available_sources() -> List[str]:
    """Return the sources whose raw files are present on disk."""
    return [name for name, path in SOURCE_PATHS.items() if os.path.exists(path)]


def load_source(name: str, keep_missing: bool = False) -> pd.DataFrame:
    """
    Load and harmonize one source by name.

    ``keep_missing=True`` leaves unmeasured labs as ``NaN`` instead of filling
    them with population reference defaults.
    """
    if name not in _ADAPTERS:
        raise ValueError(f"Unknown malaria source: {name}")
    if not os.path.exists(SOURCE_PATHS[name]):
        raise FileNotFoundError(SOURCE_PATHS[name])
    return _ADAPTERS[name](keep_missing=keep_missing)


def load_detection_dataset(
    keep_missing: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """
    Build the binary malaria detection dataset from the development cohorts
    (Bangladesh + Ghana). Other cohorts stay held out for external testing.

    Returns
    -------
    X : ndarray of shape (n_samples, len(DETECTION_FEATURES))
    y : ndarray of shape (n_samples,)
    source_counts : dict of source → row count
    """
    frames = []
    counts: Dict[str, int] = {}
    for name in DETECTION_TRAINING_SOURCES:
        try:
            frame = load_source(name, keep_missing=keep_missing)
        except Exception as exc:  # pragma: no cover - defensive
            logger.error("Malaria source %s failed to load: %s", name, exc)
            continue
        frame = frame.dropna(subset=["label"])
        if frame.empty:
            continue
        frames.append(frame)
        counts[name] = int(len(frame))

    if not frames:
        return np.empty((0, len(DETECTION_FEATURES))), np.empty((0,)), {}

    combined = pd.concat(frames, ignore_index=True)
    combined = _finalize(
        combined, DETECTION_FEATURES, min_present=2, impute=not keep_missing
    )
    X = combined[DETECTION_FEATURES].to_numpy(dtype=np.float32)
    y = combined["label"].to_numpy(dtype=np.int32)
    return X, y, counts


def load_severity_dataset(
    keep_missing: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """
    Build the severity training dataset from Ghana. Hong Kong is retained as
    an external severity test cohort. Classes: 1 = uncomplicated, 3 = severe.
    """
    frames = []
    counts: Dict[str, int] = {}
    for name in SEVERITY_TRAINING_SOURCES:
        if not os.path.exists(SOURCE_PATHS[name]):
            continue
        frame = load_source(name, keep_missing=keep_missing)
        frame = frame.dropna(subset=["severity"])
        frame = frame[frame["severity"].isin([1.0, 3.0])]
        if frame.empty:
            continue
        frames.append(frame)
        counts[name] = int(len(frame))

    if not frames:
        return np.empty((0, len(SEVERITY_FEATURES))), np.empty((0,)), {}

    combined = pd.concat(frames, ignore_index=True)
    combined = _finalize(
        combined, SEVERITY_FEATURES, min_present=2, impute=not keep_missing
    )
    X = combined[SEVERITY_FEATURES].to_numpy(dtype=np.float32)
    y = combined["severity"].to_numpy(dtype=np.int32)
    return X, y, counts


def load_external_validation(
    keep_missing: bool = False,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Return held-out external cohorts for detection evaluation.

    Burkina Faso contributes cleaned rows; Hong Kong is all-positive and
    therefore measures sensitivity only; Ashanti is an independent 601-patient
    cross-sectional cohort with both positives and negatives.
    """
    cohorts: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for name in EXTERNAL_SOURCES:
        if not os.path.exists(SOURCE_PATHS[name]):
            continue
        try:
            frame = load_source(name, keep_missing=keep_missing).dropna(subset=["label"])
            frame = _finalize(
                frame, DETECTION_FEATURES, min_present=2, impute=not keep_missing
            )
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("External malaria cohort %s unavailable: %s", name, exc)
            continue
        cohorts[name] = (
            frame[DETECTION_FEATURES].to_numpy(dtype=np.float32),
            frame["label"].to_numpy(dtype=np.int32),
        )
    return cohorts


def load_severity_external(
    keep_missing: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return the held-out Hong Kong severity cohort (1 = uncomplicated, 3 = severe)."""
    if not os.path.exists(HONGKONG_PATH):
        return np.empty((0, len(SEVERITY_FEATURES))), np.empty((0,))
    frame = _load_hong_kong(keep_missing=keep_missing).dropna(subset=["severity"])
    frame = _finalize(
        frame, SEVERITY_FEATURES, min_present=2, impute=not keep_missing
    )
    return (
        frame[SEVERITY_FEATURES].to_numpy(dtype=np.float32),
        frame["severity"].to_numpy(dtype=np.int32),
    )


def dataset_summary() -> Dict[str, Dict[str, int]]:
    """Lightweight row/label counts for each available source."""
    summary: Dict[str, Dict[str, int]] = {}
    for name in available_sources():
        try:
            frame = load_source(name)
        except Exception as exc:  # pragma: no cover - defensive
            summary[name] = {"error": 1, "message": str(exc)[:120]}
            continue
        summary[name] = {
            "rows": int(len(frame)),
            "positive": int((frame["label"] == 1).sum()),
            "negative": int((frame["label"] == 0).sum()),
            "severity_labeled": int(frame["severity"].notna().sum()),
            "role": "training" if name in DETECTION_TRAINING_SOURCES else "external",
        }
    return summary


def data_signature() -> str:
    """
    Fingerprint of the raw files (path, size, mtime). Used to invalidate the
    trained model cache when a dataset changes.
    """
    parts = []
    for name, path in SOURCE_PATHS.items():
        if os.path.exists(path):
            stat = os.stat(path)
            parts.append(f"{name}:{stat.st_size}:{int(stat.st_mtime)}")
    return "|".join(parts)

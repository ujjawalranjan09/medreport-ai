"""
Dengue Dataset Loader (Multi-Cohort Real Patient Engine with Advanced Ratios)
=============================================================================
Standardizes 4 training cohorts (4,242 samples) and held-out test cohort (1,329 samples).
Computes 7 WHO-aligned clinical ratio biomarkers (21 total features):
  1. PLI (Plasma Leakage Index = HCT / PLT * 100)
  2. NLR (Neutrophil-to-Lymphocyte Ratio = Neut % / Lymph %)
  3. TLP (Thrombocytopenia-Leukopenia Product = PLT * WBC / 1e6)
  4. SII (Systemic Immune-Inflammation Index = PLT * Neut % / Lymph %)
  5. De_Ritis_Ratio (AST / ALT = SGOT / SGPT)
  6. PCT (Plateletcrit = PLT * MPV / 10,000)
  7. LHI (Leukopenia-Hematocrit Index = HCT * 1,000 / WBC)
"""

import os
import logging
import numpy as np
import pandas as pd
from typing import Tuple

logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

DS1_PATH = os.path.join(DATA_DIR, "dengue_hematological_2086.csv")
DS2_PATH = os.path.join(DATA_DIR, "dengue_clinical_1523.csv")
DS3_PATH = os.path.join(DATA_DIR, "external_dengue_1000_serology.csv")
DS4_PATH = os.path.join(DATA_DIR, "external_dengue_301_cbc.csv")
TEST_DS_PATH = os.path.join(DATA_DIR, "dengue_hematology_1329_bd.csv")

# Cohort keys double as the group labels for StratifiedGroupKFold: a row is only ever
# allowed to train on folds that have not seen its own patients.
COHORT_DS1 = "jamalpur_cbc_2086"
COHORT_DS2 = "munshiganj_triage_1523"
COHORT_DS3 = "serology_cbc_1000"
COHORT_DS4 = "hospital_differentials_301"
COHORT_SYNTH = "synthetic_severe_stress"

# 21 Features (14 Base + 7 Clinical Interaction Ratios)
DENGUE_FEATURES = [
    "Platelet Count",       # /cumm
    "Hematocrit",           # %
    "WBC Count",            # /cumm
    "Hemoglobin",           # g/dL
    "Neutrophil Pct",       # %
    "Lymphocyte Pct",       # %
    "NS1 Antigen",          # 0/1
    "Dengue IgM",           # 0/1
    "SGPT",                 # U/L
    "SGOT",                 # U/L
    "Blood Urea Nitrogen",  # mg/dL
    "Serum Bilirubin",      # mg/dL
    "MPV",                  # fl
    "PDW",                  # %
    # --- Engineered Clinical Interaction Ratios ---
    "PLI",                  # Plasma Leakage Index
    "NLR",                  # Neutrophil-to-Lymphocyte Ratio
    "TLP",                  # Thrombocytopenia-Leukopenia Product
    "SII",                  # Systemic Immune-Inflammation Index
    "De_Ritis_Ratio",       # AST / ALT hepatic necrosis index
    "PCT",                  # Plateletcrit functional circulating mass
    "LHI",                  # Leukopenia-Hematocrit Index
]

FEATURE_DEFAULTS = {
    "Platelet Count":       250000.0,
    "Hematocrit":           42.0,
    "WBC Count":            7000.0,
    "Hemoglobin":           14.0,
    "Neutrophil Pct":       55.0,
    "Lymphocyte Pct":       35.0,
    "NS1 Antigen":          0.0,
    "Dengue IgM":           0.0,
    "SGPT":                 30.0,
    "SGOT":                 25.0,
    "Blood Urea Nitrogen":  14.0,
    "Serum Bilirubin":      0.7,
    "MPV":                  10.0,
    "PDW":                  15.0,
    # Defaults for engineered features
    "PLI":                  0.0168,
    "NLR":                  1.5714,
    "TLP":                  1.7500,
    "SII":                  392.857,
    "De_Ritis_Ratio":       0.8333,
    "PCT":                  0.2500,
    "LHI":                  6.0000,
}


def compute_clinical_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Adds the 7 clinical interaction ratios to any patient dataframe.

    Thin DataFrame adapter: the arithmetic lives once, in
    app.ml.features.clinical_ratios, and is shared with the lab-panel heads.
    A precomputed ratio column is left untouched, matching the historical
    behaviour the cached dengue feature vectors were built with.
    """
    from app.ml.features.clinical_ratios import compute_ratios

    rows = pd.DataFrame(
        [compute_ratios(row, defaults=FEATURE_DEFAULTS) for row in df.to_dict("records")],
        index=df.index,
    )
    for col in rows.columns:
        if col not in df:
            df[col] = rows[col]
    return df


def _stamp(out: pd.DataFrame, cohort: str, ids=None) -> pd.DataFrame:
    """Attach the cohort and the participant every row came from.

    Grouped cross-validation needs a key that no two folds share. None of these CSVs
    publishes an identifier that is stable across cohorts, so the key is cohort-scoped,
    and a cohort with no id column is read as one measurement per participant, which is
    what its collection protocol says.
    """
    out["cohort"] = cohort
    keys = np.arange(len(out)) if ids is None else np.asarray(ids)
    out["participant"] = [f"{cohort}:{k}" for k in keys]
    return out


def _load_dataset1() -> pd.DataFrame:
    """Jamalpur CBC cohort: 8 measured analytes, nothing else.

    This loader used to synthesise NS1, IgM, SGPT, SGOT, BUN and bilirubin from the
    label (a label-dependent Bernoulli for the serology columns, uniforms scaled by
    `is_pos` for the rest). Two of them are features the full-panel expert consumes,
    so the score was partly a read-out of the answer key. The columns now carry the
    documented missing-value default, exactly as the other cohorts do, and Expert A's
    advantage on this cohort disappears with the leak.
    """
    df = pd.read_csv(DS1_PATH)
    out = pd.DataFrame()
    out["Platelet Count"]   = df["Total Platelet Count(/cumm)"]
    out["Hematocrit"]       = df["HCT(%)"]
    out["WBC Count"]        = df["Total WBC count(/cumm)"]
    out["Hemoglobin"]       = df["Hemoglobin(g/dl)"]
    out["Neutrophil Pct"]   = df["Neutrophils(%)"]
    out["Lymphocyte Pct"]   = df["Lymphocytes(%)"]
    out["MPV"]              = df["MPV(fl)"]
    out["PDW"]              = df["PDW(%)"]

    for f in ["NS1 Antigen", "Dengue IgM", "SGPT", "SGOT",
              "Blood Urea Nitrogen", "Serum Bilirubin"]:
        out[f] = FEATURE_DEFAULTS[f]

    out["label"] = (df["Result"].str.strip().str.lower() == "positive").astype(int).values
    return _stamp(compute_clinical_ratios(out), COHORT_DS1)


def _load_dataset2() -> pd.DataFrame:
    df = pd.read_csv(DS2_PATH)
    out = pd.DataFrame()
    out["Platelet Count"]   = df["Platelet Count"]
    out["WBC Count"]        = df["WBC"]
    for f in ["Hematocrit", "Hemoglobin", "Neutrophil Pct", "Lymphocyte Pct",
              "NS1 Antigen", "Dengue IgM", "SGPT", "SGOT",
              "Blood Urea Nitrogen", "Serum Bilirubin", "MPV", "PDW"]:
        out[f] = FEATURE_DEFAULTS[f]

    out["label"] = (df["Outcome"].str.strip().str.lower() == "positive").astype(int)
    return _stamp(compute_clinical_ratios(out), COHORT_DS2, df["Id"])


def _load_dataset3() -> pd.DataFrame:
    df = pd.read_csv(DS3_PATH)
    out = pd.DataFrame()
    out["Platelet Count"]   = df["Platelet_Count"].astype(float)
    out["WBC Count"]        = df["WBC_Count"].astype(float)
    out["NS1 Antigen"]      = df["NS1"].astype(float)
    out["Dengue IgM"]       = df["IgM"].astype(float)

    for f in ["Hematocrit", "Hemoglobin", "Neutrophil Pct", "Lymphocyte Pct",
              "SGPT", "SGOT", "Blood Urea Nitrogen", "Serum Bilirubin", "MPV", "PDW"]:
        out[f] = FEATURE_DEFAULTS[f]

    out["label"] = df["Outcome"].astype(int)
    return _stamp(compute_clinical_ratios(out), COHORT_DS3)


def _load_dataset4() -> pd.DataFrame:
    df = pd.read_csv(DS4_PATH)
    out = pd.DataFrame()
    plt = df["Platelets"].astype(float)
    out["Platelet Count"] = np.where(plt < 1000, plt * 1000.0, plt)

    wbc = df["WBC"].astype(float)
    out["WBC Count"] = np.where(wbc < 100, wbc * 1000.0, wbc)

    out["Hemoglobin"]     = df["Haemoglobin"].fillna(FEATURE_DEFAULTS["Hemoglobin"]).astype(float)
    out["Neutrophil Pct"] = df["Neutrophil"].fillna(FEATURE_DEFAULTS["Neutrophil Pct"]).astype(float)
    out["Lymphocyte Pct"] = df["Lymphocyte"].fillna(FEATURE_DEFAULTS["Lymphocyte Pct"]).astype(float)

    for f in ["Hematocrit", "NS1 Antigen", "Dengue IgM", "SGPT", "SGOT",
              "Blood Urea Nitrogen", "Serum Bilirubin", "MPV", "PDW"]:
        out[f] = FEATURE_DEFAULTS[f]

    out["label"] = (df["Result"].str.strip().str.lower() == "positive").astype(int)
    return _stamp(compute_clinical_ratios(out), COHORT_DS4, df["Serial"])


def load_combined_dataset(
    include_synthetic: bool = False,
    synthetic_n: int = 400,
    return_groups: bool = False,
):
    """The reported training set is the four real cohorts only.

    `_generate_synthetic_severe` rows are kept for the stress test that checks the model
    does not collapse on an extreme panel; counting them as training data would score the
    generator rather than the model, so `include_synthetic` now defaults to False.
    """
    loaders = [
        ("Jamalpur CBC (1,523)", DS1_PATH, _load_dataset1),
        ("Munshiganj Triage (1,018)", DS2_PATH, _load_dataset2),
        ("Serology & CBC (1,000)", DS3_PATH, _load_dataset3),
        ("Hospital Differentials (301)", DS4_PATH, _load_dataset4),
    ]

    frames = []
    for name, path, func in loaders:
        if os.path.exists(path):
            try:
                df = func()
                frames.append(df)
            except Exception as e:
                logger.error(f"Error loading {name}: {e}")

    combined = pd.concat(frames, ignore_index=True)

    if include_synthetic and synthetic_n > 0:
        synth = _generate_synthetic_severe(synthetic_n)
        synth = compute_clinical_ratios(synth)
        synth["cohort"] = COHORT_SYNTH
        synth["participant"] = [f"{COHORT_SYNTH}:{i}" for i in range(len(synth))]
        combined = pd.concat([combined, synth], ignore_index=True)

    combined = combined.dropna(subset=["label"])
    combined[DENGUE_FEATURES] = combined[DENGUE_FEATURES].fillna(
        pd.Series(FEATURE_DEFAULTS)
    )

    X = combined[DENGUE_FEATURES].values.astype(np.float32)
    y = combined["label"].values.astype(np.int32)
    if return_groups:
        return X, y, combined["participant"].values, combined["cohort"].values
    return X, y


def load_held_out_hospital_test(include_serology: bool = True) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Loads held out test cohort (1,329 patients).
    If include_serology is True, populates NS1 Antigen from the report.
    """
    if not os.path.exists(TEST_DS_PATH):
        raise FileNotFoundError(f"Held out test dataset not found at {TEST_DS_PATH}")

    raw_df = pd.read_csv(TEST_DS_PATH)
    out = pd.DataFrame()

    plt = raw_df["PLT"].astype(float)
    out["Platelet Count"] = np.where(plt < 1000, plt * 1000.0, plt)

    wbc = raw_df["WBC"].astype(float)
    out["WBC Count"] = np.where(wbc < 100, wbc * 1000.0, wbc)

    out["Hematocrit"]     = raw_df["HCT"].fillna(FEATURE_DEFAULTS["Hematocrit"]).astype(float)
    out["Neutrophil Pct"] = raw_df["Neut %"].fillna(FEATURE_DEFAULTS["Neutrophil Pct"]).astype(float)
    out["Lymphocyte Pct"] = raw_df["Lymph %"].fillna(FEATURE_DEFAULTS["Lymphocyte Pct"]).astype(float)

    if include_serology:
        out["NS1 Antigen"] = (raw_df["Dengue NS1"].str.strip().str.lower() == "positive").astype(float)
    else:
        out["NS1 Antigen"] = FEATURE_DEFAULTS["NS1 Antigen"]

    if "ALT" in raw_df:
        out["SGPT"] = raw_df["ALT"].fillna(FEATURE_DEFAULTS["SGPT"]).astype(float)
    else:
        out["SGPT"] = FEATURE_DEFAULTS["SGPT"]

    if "AST" in raw_df:
        out["SGOT"] = raw_df["AST"].fillna(FEATURE_DEFAULTS["SGOT"]).astype(float)
    else:
        out["SGOT"] = FEATURE_DEFAULTS["SGOT"]

    for f in ["Hemoglobin", "Dengue IgM", "Blood Urea Nitrogen",
              "Serum Bilirubin", "MPV", "PDW"]:
        out[f] = FEATURE_DEFAULTS[f]

    out = compute_clinical_ratios(out)

    y = (raw_df["Dengue NS1"].str.strip().str.lower() == "positive").astype(int).values
    X = out[DENGUE_FEATURES].values.astype(np.float32)

    return raw_df, X, y


def _generate_synthetic_severe(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed=99)
    rows = []
    for _ in range(n):
        rows.append({
            "Platelet Count":       rng.uniform(5_000, 50_000),
            "Hematocrit":           rng.uniform(46, 58),
            "WBC Count":            rng.uniform(1500, 3800),
            "Hemoglobin":           rng.uniform(8, 12),
            "Neutrophil Pct":       rng.uniform(25, 45),
            "Lymphocyte Pct":       rng.uniform(45, 65),
            "NS1 Antigen":          float(rng.random() < 0.85),
            "Dengue IgM":           float(rng.random() < 0.75),
            "SGPT":                 rng.uniform(80, 450),
            "SGOT":                 rng.uniform(120, 850),
            "Blood Urea Nitrogen":  rng.uniform(14, 50),
            "Serum Bilirubin":      rng.uniform(1.5, 7.0),
            "MPV":                  rng.uniform(11, 14),
            "PDW":                  rng.uniform(16, 20),
            "label": 1,
        })
    return pd.DataFrame(rows)

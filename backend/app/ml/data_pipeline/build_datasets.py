"""Raw NHANES/UCI files -> one deterministic parquet per task + a quality report.

Run from backend/:

    python -m app.ml.data_pipeline.build_datasets --task all
    python -m app.ml.data_pipeline.build_datasets --task anemia

Determinism contract: rows are sorted by SEQN, columns are emitted in a fixed
order, dtypes are pinned, and nothing reads the wall clock. Two consecutive runs
produce byte-identical parquet files, which is what lets a reviewer check the
hash recorded in data_quality/<task>.json.

Label inputs never enter `feature_columns`: labels.assert_non_circular is called
per task and the resulting feature list is written to the quality report so the
training step reads the audited list instead of re-deriving it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from typing import Callable, Optional

import pandas as pd

from app.ml import labels as L
from app.ml.features import plausibility, units

from . import nhanes_vars as NV
from .fetch_nhanes import MANIFEST_PATH, RAW_DIR, sha256_of

DATA_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
PROCESSED_DIR = os.path.join(DATA_ROOT, "processed")
QUALITY_DIR = os.path.join(DATA_ROOT, "data_quality")
UCI_DIR = os.path.join(DATA_ROOT, "raw", "uci")

COVARIATES = ("Sex", "Age", "Race Ethnicity", "Pregnancy Status", "Diabetes Status", "Smoking Status",
            "Hypertension Status", "BP Treatment")


# ─── loading ────────────────────────────────────────────────────────────────

def read_xpt(path: str) -> pd.DataFrame:
    """pandas.read_sas: pyreadstat still raises UnicodeDecodeError on labels
    containing a raw 0xB5 micro sign, which 2017-2018 files have."""
    frame = pd.read_sas(path, format="xport")
    frame.columns = [str(c).strip() for c in frame.columns]
    return frame


def load_cycle(cycle: str, bases: Optional[list[str]] = None) -> pd.DataFrame:
    bases = bases if bases is not None else _cycle_bases(cycle)
    merged: Optional[pd.DataFrame] = None
    for base in bases:
        fname = NV.file_for(cycle, base)
        path = os.path.join(RAW_DIR, cycle, f"{fname}.xpt")
        if not os.path.exists(path):
            continue
        frame = read_xpt(path)
        renames = {k: v for k, v in NV.column_map_for(base).items() if k in frame.columns}
        keep = ["SEQN"] + list(renames) + [v for v in NV.DESIGN_VARS if v in frame.columns]
        frame = frame[keep].rename(columns=renames)
        if frame["SEQN"].duplicated().any():
            raise ValueError(f"{cycle}/{fname}: duplicated SEQN, expected one row per participant")
        if merged is None:
            merged = frame
        else:
            new = [c for c in frame.columns if c not in merged.columns or c == "SEQN"]
            merged = merged.merge(frame[new], on="SEQN", how="outer")
    if merged is None:
        raise FileNotFoundError(f"No files for cycle {cycle}; run app.ml.data_pipeline.fetch_nhanes first")
    return _derive(merged)


def _cycle_bases(cycle: str) -> list[str]:
    return NV.CYCLE_COMPONENTS[cycle][1]


def _derive(frame: pd.DataFrame) -> pd.DataFrame:
    if "_sex_code" in frame:
        frame["Sex"] = frame["_sex_code"].map(NV.SEX_CODE)
    if "_race_code" in frame:
        frame["Race Ethnicity"] = frame["_race_code"].map(NV.RACE_CODE)
    if "_pregnant_code" in frame:
        frame["Pregnancy Status"] = frame["_pregnant_code"].map(NV.PREGNANT_CODE).fillna("no")
    if "_diabetes_code" in frame:
        frame["Diabetes Status"] = frame["_diabetes_code"].map(NV.DIABETES_CODE).fillna("unknown")
    if "_smoking_code" in frame:
        frame["Smoking Status"] = frame["_smoking_code"].map(NV.SMOKING_CODE).fillna("unknown")
    if "_htn_code" in frame:
        frame["Hypertension Status"] = frame["_htn_code"].map(NV.HTN_CODE).fillna("unknown")
    if "_bp_meds_code" in frame:
        frame["BP Treatment"] = frame["_bp_meds_code"].map(NV.BP_MEDS_CODE).fillna("unknown")
    sbp = [c for c in ("_sbp_1", "_sbp_2", "_sbp_3", "_sbp_4") if c in frame]
    if sbp:
        frame["Systolic BP"] = frame[sbp].mean(axis=1, skipna=True)
    dbp = [c for c in ("_dbp_1", "_dbp_2", "_dbp_3", "_dbp_4") if c in frame]
    if dbp:
        frame["Diastolic BP"] = frame[dbp].mean(axis=1, skipna=True)
    # CRP arrives as mg/L; the canonical storage unit is mg/dL.
    if "CRP (hs)" in frame:
        converted = [units.convert("CRP (hs)", v, "mg/L")[0] for v in frame["CRP (hs)"]]
        frame["CRP (hs)"] = pd.Series(converted, index=frame.index, dtype="float64")
    return frame.drop(columns=[c for c in frame.columns if c.startswith("_") and c != "_"], errors="ignore")


def canonical_lab_columns(frame: pd.DataFrame) -> list[str]:
    from app.ml.features.schema import CANONICAL_FEATURES

    return [c for c in frame.columns if c in CANONICAL_FEATURES]


def clean_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop implausible values to NaN (never clip) and report what was dropped."""
    out = frame.copy()
    dropped: dict[str, int] = {}
    cols = canonical_lab_columns(out)
    numeric_cols = [c for c in cols if c not in ("Sex", "Age", "Smoking Status", "Diabetes Status", "Pregnancy Status", "Race Ethnicity")]
    for col in numeric_cols:
        series = pd.to_numeric(out[col], errors="coerce")
        report = plausibility.filter_lab({col: None})
        del report
        ok = series.map(lambda v: plausibility.check(col, None if pd.isna(v) else float(v))[0])
        dropped[col] = int((~ok & series.notna()).sum())
        out[col] = series.where(ok)
    return out, {k: v for k, v in dropped.items() if v}


# ─── task definitions ───────────────────────────────────────────────────────

def _diabetes_labels(df: pd.DataFrame) -> pd.DataFrame:
    res = df.apply(
        lambda r: L.ada_glycemic(
            r.get("HbA1c"),
            r.get("Fasting Blood Sugar"),
            self_report_diabetes=(r.get("Diabetes Status") == "yes"),
        ),
        axis=1,
    )
    df["label"] = [r.category for r in res]
    df["label_detail_a1c"] = [r.detail.get("a1c_category") for r in res]
    return df


def _ckd_labels(df: pd.DataFrame) -> pd.DataFrame:
    res = df.apply(lambda r: L.renal_function_panel(r.get("Serum Creatinine"), r.get("Age"), r.get("Sex"), r.get("Urine ACR")), axis=1)
    df["egfr"] = [r.detail.get("egfr") for r in res]
    df["label"] = [r.category for r in res]
    df["g_stage"] = [r.detail.get("g_stage") for r in res]
    df["a_stage"] = [r.detail.get("a_stage") for r in res]
    df["baseline_kfre_5y"] = [r.detail.get("kfre", {}).get("risk_5y") for r in res]
    df["baseline_kfre_2y"] = [r.detail.get("kfre", {}).get("risk_2y") for r in res]
    return df


def _anemia_labels(df: pd.DataFrame) -> pd.DataFrame:
    res = df.apply(
        lambda r: L.who_anemia(r.get("Hemoglobin"), r.get("Age"), r.get("Sex"), pregnant=(r.get("Pregnancy Status") == "yes")),
        axis=1,
    )
    df["label"] = ["anemia" if r.category == "anemia" else "none" for r in res]
    df["severity"] = [r.detail.get("severity") for r in res]
    morph = df.apply(lambda r: L.red_cell_morphology(r.get("MCV"), r.get("MCH"), r.get("RDW")), axis=1)
    df["morphology"] = [r.category for r in morph]
    iron = df.apply(lambda r: L.iron_status(r.get("Ferritin"), hscrp_mgdl=r.get("CRP (hs)")), axis=1)
    df["iron_class"] = [r.category for r in iron]
    return df


def _nafld_labels(df: pd.DataFrame) -> pd.DataFrame:
    f4 = df.apply(lambda r: L.fib4(r.get("Age"), r.get("AST"), r.get("ALT"), r.get("Platelet Count")), axis=1)
    df["baseline_fib4"] = [r.value for r in f4]
    df["label"] = ["advanced_fibrosis_risk" if r.category in ("high", "indeterminate") else "low" for r in f4]
    ap = df.apply(lambda r: L.apri(r.get("AST"), r.get("Platelet Count")), axis=1)
    df["baseline_apri"] = [r.value for r in ap]
    nf = df.apply(lambda r: L.nfs(r.get("Age"), r.get("BMI"), r.get("AST"), r.get("ALT"), r.get("Platelet Count"),
                                  (r.get("Diabetes Status") == "yes"), r.get("Albumin")), axis=1)
    df["baseline_nfs"] = [r.value for r in nf]
    return df


def _lipid_labels(df: pd.DataFrame) -> pd.DataFrame:
    res = df.apply(lambda r: L.lipid_actionability(r.get("LDL Cholesterol"), r.get("Triglycerides"), r.get("HDL Cholesterol"), r.get("Sex")), axis=1)
    df["label"] = [r.category for r in res]
    df["lipid_flags"] = ["|".join(r.detail.get("flags", [])) for r in res]
    df["non_hdl"] = [
        L.non_hdl(t, h) for t, h in zip(df.get("Total Cholesterol"), df.get("HDL Cholesterol"))
    ]
    return df


def _ascvd_labels(df: pd.DataFrame) -> pd.DataFrame:
    res = df.apply(lambda r: L.lipid_actionability(r.get("LDL Cholesterol"), r.get("Triglycerides"), r.get("HDL Cholesterol"), r.get("Sex")), axis=1)
    df["label"] = [r.category for r in res]
    df["baseline_pce_10y"] = [None] * len(df)
    return df


def _thyroid_labels(df: pd.DataFrame) -> pd.DataFrame:
    res = df.apply(lambda r: L.ata_thyroid(r.get("TSH"), r.get("Free T4"), r.get("Total T3")), axis=1)
    df["label"] = [r.category for r in res]
    return df


TASKS: dict[str, dict] = {
    "diabetes": dict(cycle="2021-2023", require=["HbA1c"], min_age=20, label_fn=_diabetes_labels,
                     note="ADA 3-class from HbA1c and FPG; glycemic inputs excluded from features."),
    "ckd_stage": dict(cycle="2021-2023", require=["Serum Creatinine", "Urine ACR"], min_age=20, label_fn=_ckd_labels,
                      note="KDIGO G/A heat-map category from CKD-EPI 2021 eGFR; equation baseline, not a learned model."),
    "ckd_kfre": dict(cycle="2021-2023", require=["Serum Creatinine", "Urine ACR"], min_age=20, label_fn=_ckd_labels,
                     extra_filter=lambda d: d[d["egfr"] >= 60],
                     note="Residual head: KFRE inputs removed from features, label is the KDIGO high/very-high composite."),
    "anemia": dict(cycle="2021-2023", require=["Hemoglobin", "MCV"], min_age=18, label_fn=_anemia_labels,
                   note="WHO 2011 Hb threshold + morphologic class; no B12 in open NHANES."),
    "nafld": dict(cycle="2021-2023", require=["AST", "ALT", "Platelet Count"], min_age=20, label_fn=_nafld_labels,
                  note="FIB-4 surrogate label; no biopsy or elastography exists in NHANES."),
    "dyslipidemia": dict(cycle="2021-2023", require=["LDL Cholesterol", "Triglycerides", "HDL Cholesterol"], min_age=20,
                         label_fn=_lipid_labels, note="Guideline-threshold rule on the lipid panel itself."),
    "ascvd": dict(cycle="2017-2018", require=["Total Cholesterol", "HDL Cholesterol", "Systolic BP"], min_age=40, max_age=79,
                  label_fn=_ascvd_labels,
                  note="2017-2018 is the only cycle with blood pressure; PCE label pending coefficient transcription."),
    "thyroid_nhanes": dict(cycle="2007-2008", require=["TSH", "Free T4"], label_fn=_thyroid_labels, second_cycle="2011-2012",
                           label_key="thyroid",
                           note="Two NHANES thyroid panels pooled with a cycle covariate; never pooled with UCI."),
}


def build_task(name: str, write: bool = True) -> dict:
    spec = TASKS[name]
    frame = load_cycle(spec["cycle"])
    if spec.get("second_cycle"):
        second = load_cycle(spec["second_cycle"])
        second["cycle"] = spec["second_cycle"]
        frame["cycle"] = spec["cycle"]
        frame = pd.concat([frame, second], ignore_index=True)
    else:
        frame["cycle"] = spec["cycle"]

    frame = frame[frame["SEQN"].notna()].copy()
    if spec.get("min_age") is not None and "Age" in frame:
        frame = frame[frame["Age"] >= spec["min_age"]]
    if spec.get("max_age") is not None and "Age" in frame:
        frame = frame[frame["Age"] <= spec["max_age"]]
    for col in spec["require"]:
        if col not in frame:
            raise ValueError(f"task {name}: required column {col} absent from cycle {spec['cycle']}")
        frame = frame[frame[col].notna()]

    frame, dropped = clean_frame(frame)
    for col in spec["require"]:
        frame = frame[frame[col].notna()]
    frame["label"] = None
    frame = spec["label_fn"](frame)
    if spec.get("extra_filter") is not None:
        frame = spec["extra_filter"](frame)

    label_key = spec.get("label_key", name)
    frame = frame.sort_values("SEQN").reset_index(drop=True)
    lab_cols = [c for c in canonical_lab_columns(frame) if pd.api.types.is_numeric_dtype(frame[c])]
    feature_columns = [c for c in lab_cols if c not in L.LABEL_INPUTS[label_key]] + [
        c for c in COVARIATES if c in frame.columns and c not in L.LABEL_INPUTS[label_key] and c not in lab_cols
    ]
    L.assert_non_circular(label_key, feature_columns)

    order = ["SEQN", "cycle", "label"] + lab_cols + [c for c in COVARIATES if c in frame.columns] + \
            [c for c in frame.columns if c.startswith(("baseline_", "label_", "egfr", "g_stage", "a_stage", "severity", "morphology", "iron_class", "lipid_flags", "non_hdl"))] + \
            [c for c in frame.columns if c.startswith(("WT", "SDMV"))]
    ordered = frame[[c for c in dict.fromkeys(order) if c in frame.columns]].copy()
    for col in ordered.columns:
        if col == "SEQN":
            ordered[col] = pd.to_numeric(ordered[col], errors="coerce").astype("int64")
        elif col in ("cycle", "label") or col.startswith(("g_stage", "a_stage", "severity", "morphology", "iron_class", "lipid_flags")) or (col in COVARIATES and not pd.api.types.is_numeric_dtype(ordered[col])):
            # "Age" is a covariate too but stays numeric; only the genuinely categorical
            # covariates (Sex, Race Ethnicity, status flags) become pandas "string".
            ordered[col] = ordered[col].astype("string")

    quality = summarize(name, ordered, spec, feature_columns, dropped, label_key)
    if write:
        os.makedirs(PROCESSED_DIR, exist_ok=True)
        os.makedirs(QUALITY_DIR, exist_ok=True)
        path = os.path.join(PROCESSED_DIR, f"{name}.parquet")
        ordered.to_parquet(path, index=False)
        quality["parquet_sha256"] = sha256_of(path)
        quality["parquet_bytes"] = os.path.getsize(path)
        with open(os.path.join(QUALITY_DIR, f"{name}.json"), "w", encoding="utf-8") as handle:
            json.dump(quality, handle, indent=2, sort_keys=True)
            handle.write("\n")
    return quality


def summarize(name: str, frame: pd.DataFrame, spec: dict, feature_columns: list[str], dropped: dict,
              label_key: str) -> dict:
    missing = {c: round(float(frame[c].isna().mean() * 100), 2) for c in frame.columns if frame[c].isna().any()}
    balance = frame["label"].value_counts(dropna=False).to_dict()
    weights = {c: round(float(frame[c].sum()), 2) for c in frame.columns if c.startswith("WT") and c in frame}
    return {
        "task": name,
        # Which labels.LABEL_INPUTS entry the exclusion audit was run against.
        # Differs from `task` only for the pooled thyroid head.
        "label_key": label_key,
        "cycle": spec["cycle"],
        "rows": int(len(frame)),
        "unique_seqn": int(frame["SEQN"].nunique()),
        "duplicate_rows": int(frame.drop(columns=["SEQN"]).duplicated().sum()),
        "label_column": "label",
        "class_balance": {str(k): int(v) for k, v in balance.items()},
        "feature_columns": feature_columns,
        "excluded_as_label_inputs": sorted(set(canonical_lab_columns(frame)) - set(feature_columns)),
        "plausibility_drops": dropped,
        "missingness_pct": missing,
        "weight_sums": weights,
        "note": spec["note"],
        "source_manifest_sha256": sha256_of(MANIFEST_PATH) if os.path.exists(MANIFEST_PATH) else None,
    }


# ─── UCI thyroid head (kept separate by mandate) ────────────────────────────

def build_thyroid_uci() -> dict:
    """UCI 1986 thyroid. Two files, kept apart on purpose:

    * uci_thyroid_new.parquet - 215 rows, every attribute documented in
      new-thyroid.names (Coomans 1983): T3-resin uptake, TT4, T3, basal TSH, TRH
      stimulation. This is the head we can actually describe in a model card.
    * uci_thyroid_ann.parquet - 7,200 rows, 15 binary + 6 continuous attributes
      whose analyte identities the donor's own readme says it does not know.
      Reported as a benchmark, never as a clinical feature set.
    """
    src_dir = os.path.join(UCI_DIR, "thyroid")
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(QUALITY_DIR, exist_ok=True)
    out = {}
    for stem, label in [("new", "thyroid_uci"), ("ann", "thyroid_uci_ann")]:
        path = os.path.join(src_dir, f"uci_thyroid_{stem}.parquet")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Run python -m app.ml.data_pipeline.fetch_uci --dataset thyroid first ({path})")
        frame = pd.read_parquet(path)
        frame = frame.sort_values(list(frame.columns[:1])).reset_index(drop=True)
        dest = os.path.join(PROCESSED_DIR, f"{label}.parquet")
        frame.to_parquet(dest, index=False)
        numeric = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c]) and c != "diagnosis_code"]
        out[label] = {
            "task": label,
            "label_key": "thyroid",
            "cycle": "UCI 1986 (Garavan Institute / Daimler-Benz)",
            "rows": int(len(frame)),
            "class_balance": {str(k): int(v) for k, v in frame["label"].value_counts(dropna=False).items()},
            "feature_columns": numeric,
            "label_column": "label",
            "missingness_pct": {c: round(float(frame[c].isna().mean() * 100), 2) for c in numeric if frame[c].isna().any()},
            "note": (
                "Separate head: 1986 assay units, never pooled with NHANES; compared against the ATA rule baseline."
                if stem == "new"
                else "Attribute semantics are undocumented in the source zip (readme: 'I don't know any more details'). "
                     "Usable as a benchmark only."
            ),
            "parquet_sha256": sha256_of(dest),
        }
    for label, quality in out.items():
        with open(os.path.join(QUALITY_DIR, f"{label}.json"), "w", encoding="utf-8") as handle:
            json.dump(quality, handle, indent=2, sort_keys=True)
            handle.write("\n")
    return out["thyroid_uci"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build processed task datasets from raw cohort files.")
    parser.add_argument("--task", default="all", choices=["all", *TASKS, "thyroid_uci"])
    parser.add_argument("--dry-run", action="store_true", help="Report quality without writing parquet")
    args = parser.parse_args(argv)

    names = [*TASKS, "thyroid_uci"] if args.task == "all" else [args.task]
    for name in names:
        if name == "thyroid_uci":
            quality = build_thyroid_uci()
        else:
            quality = build_task(name, write=not args.dry_run)
        print(
            f"{name:14s} rows={quality['rows']:6d} "
            f"features={len(quality.get('feature_columns', [])):2d} "
            f"labels={json.dumps(quality['class_balance'], sort_keys=True)[:110]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

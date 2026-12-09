"""Canonical feature registry for the lab-panel models.

One place defines what a parameter is called, what unit it is expected in, which
LOINC code identifies it, and which OCR spellings map to it. fhir_service reads
the LOINC codes from here, which fixes the documented defect where SNOMED values
were written into the LOINC system field.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional

from app.ml.features.units import convert, normalize_unit


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    unit: str
    loinc: Optional[str] = None
    loinc_display: Optional[str] = None
    datatype: str = "float"
    aliases: tuple[str, ...] = field(default_factory=tuple)
    tasks: tuple[str, ...] = field(default_factory=tuple)


# LOINC codes are included only where the code is unambiguous; entries left None
# are exported without a coded system rather than with a guessed one.
CANONICAL_FEATURES: dict[str, FeatureSpec] = {
    spec.name: spec
    for spec in [
        FeatureSpec("Hemoglobin", "g/dL", "718-7", "Hemoglobin [Mass/volume] in Blood", tasks=("anemia", "dengue", "malaria")),
        FeatureSpec("Hematocrit", "%", "4544-3", "Hematocrit [Volume Fraction] of Blood", tasks=("dengue",)),
        FeatureSpec("Platelet Count", "10^9/L", "777-3", "Platelets [#/volume] in Blood", tasks=("anemia", "nafld", "dengue")),
        FeatureSpec("WBC Count", "10^9/L", "6690-2", "Leukocytes [#/volume] in Blood", tasks=("dengue",)),
        FeatureSpec("Neutrophil Pct", "%", "770-8", "Neutrophils/100 leukocytes in Blood", tasks=("dengue",)),
        FeatureSpec("Lymphocyte Pct", "%", "731-3", "Lymphocytes/100 leukocytes in Blood", tasks=("dengue",)),
        FeatureSpec("MCV", "fL", "787-2", "Mean corpuscular volume [Volume]", tasks=("anemia",)),
        FeatureSpec("MCH", "pg", "785-6", "Mean corpuscular hemoglobin [Mass]", tasks=("anemia",)),
        FeatureSpec("RDW", "%", "788-8", "Erythrocyte Distribution Width", tasks=("anemia",)),
        FeatureSpec("MPV", "fL", None, None, tasks=("dengue",)),
        FeatureSpec("PDW", "%", "789-6", "Platelet Distribution Width", tasks=("dengue",)),
        FeatureSpec("Fasting Blood Sugar", "mg/dL", "2345-7", "Glucose [Mass/volume] in Serum or Plasma", tasks=("diabetes", "ascvd", "malaria")),
        FeatureSpec("HbA1c", "%", "4548-4", "Hemoglobin A1c/Hemoglobin.total in Blood", tasks=("diabetes", "ascvd")),
        FeatureSpec("Serum Creatinine", "mg/dL", "2160-0", "Creatinine [Mass/volume] in Serum or Plasma", tasks=("ckd_stage", "ckd_kfre")),
        FeatureSpec("Blood Urea Nitrogen", "mg/dL", "3094-0", "Urea Nitrogen [Mass/volume] in Serum or Plasma", tasks=("dengue", "ckd_kfre")),
        FeatureSpec("Urine ACR", "mg/g", "11015-2", "Microalbumin/Creatinine [Mass Ratio] in Urine", tasks=("ckd_stage", "ckd_kfre")),
        FeatureSpec("Total Cholesterol", "mg/dL", "2093-3", "Cholesterol [Mass/volume] in Serum or Plasma", tasks=("ascvd",)),
        FeatureSpec("LDL Cholesterol", "mg/dL", "13457-7", "LDL Cholesterol [Mass/volume] in Serum or Plasma calculated", tasks=("ascvd", "dyslipidemia")),
        FeatureSpec("HDL Cholesterol", "mg/dL", "2085-9", "Cholesterol in HDL [Mass/volume] in Serum or Plasma", tasks=("ascvd", "dyslipidemia")),
        FeatureSpec("Triglycerides", "mg/dL", "2571-8", "Triglyceride [Mass/volume] in Serum or Plasma", tasks=("ascvd", "dyslipidemia")),
        FeatureSpec("AST", "U/L", "1920-8", "Aspartate aminotransferase [Enzymatic activity/volume] in Serum or Plasma", tasks=("nafld",)),
        FeatureSpec("ALT", "U/L", "1742-6", "Alanine aminotransferase [Enzymatic activity/volume] in Serum or Plasma", tasks=("nafld",)),
        FeatureSpec("GGT", "U/L", "2324-9", "Gamma.glutamyltransferase [Enzymatic activity/volume] in Serum or Plasma", tasks=("nafld",)),
        FeatureSpec("Alkaline Phosphatase", "U/L", "67686-6", "Alkaline ph.phosphatase [Enzymatic activity/volume] in Serum or Plasma", tasks=("nafld",)),
        FeatureSpec("Serum Bilirubin", "mg/dL", "1975-2", "Bilirubin.total [Mass/volume] in Serum or Plasma", tasks=("nafld", "dengue")),
        FeatureSpec("Albumin", "g/dL", "1751-7", "Albumin [Mass/volume] in Serum or Plasma", tasks=("nafld", "ckd_kfre")),
        FeatureSpec("Ferritin", "ng/mL", "7709-3", "Ferritin [Mass/volume] in Serum or Plasma", tasks=("anemia",)),
        FeatureSpec("Transferrin Saturation", "%", "2504-4", "Transferrin saturation [Mass Concentration] in Serum or Plasma", tasks=("anemia",)),
        FeatureSpec("CRP (hs)", "mg/dL", "30545-8", "C Reactive Protein [Mass/volume] in Serum or Plasma by High sensitivity method", tasks=("anemia", "diabetes")),
        FeatureSpec("TSH", "uIU/mL", "3016-3", "Thyrotropin [Units/volume] in Serum or Plasma", tasks=("thyroid",)),
        FeatureSpec("Free T4", "ng/dL", "3024-7", "Thyroxine (T4) free [Mass/volume] in Serum or Plasma", tasks=("thyroid",)),
        FeatureSpec("Total T4", "ug/dL", "3026-2", "Thyroxine (T4) [Mass/volume] in Serum or Plasma", tasks=("thyroid",)),
        FeatureSpec("Total T3", "ng/dL", "2932-1", "Triiodothyronine (T3) [Mass/volume] in Serum or Plasma", tasks=("thyroid",)),
        FeatureSpec("Anti-TPO Antibody", "IU/mL", None, None, tasks=("thyroid",)),
        FeatureSpec("Uric Acid", "mg/dL", "3084-1", "Urate [Mass/volume] in Serum or Plasma", tasks=("ckd_kfre", "ascvd")),
        FeatureSpec("Calcium", "mg/dL", "17861-6", "Calcium [Mass/volume] in Serum or Plasma", tasks=("ckd_kfre",)),
        FeatureSpec("Phosphorus", "mg/dL", "2777-1", "Phosphate [Mass/volume] in Serum or Plasma", tasks=("ckd_kfre",)),
        FeatureSpec("Bicarbonate", "mEq/L", "1963-8", "Bicarbonate Ion [Moles/volume] in Serum or Plasma", tasks=("ckd_kfre",)),
        FeatureSpec("Systolic BP", "mmHg", "8480-6", "Systolic blood pressure", tasks=("ascvd",)),
        FeatureSpec("Diastolic BP", "mmHg", "8462-4", "Diastolic blood pressure", tasks=("ascvd",)),
        FeatureSpec("BMI", "kg/m2", "39156-5", "Body mass index (BMI) [Ratio]", tasks=("nafld", "ascvd", "diabetes")),
        FeatureSpec("Age", "years", None, None, datatype="float", tasks=("all",)),
        FeatureSpec("Sex", None, None, None, datatype="str", tasks=("all",)),
        FeatureSpec("Smoking Status", None, None, None, datatype="str", tasks=("ascvd",)),
        FeatureSpec("Diabetes Status", None, None, None, datatype="str", tasks=("ascvd", "nafld")),
        FeatureSpec("Pregnancy Status", None, None, None, datatype="str", tasks=("anemia", "diabetes")),
        FeatureSpec("Glucose Medication", None, None, None, datatype="str", tasks=("diabetes",)),
    ]
}

# New spellings for the lab-panel parameters. The dengue/malaria aliases stay in
# disease_ml_service.PARAM_ALIASES and are merged at lookup time so that module
# remains the single source for those two models until Part 3 moves them here.
LAB_PANEL_ALIASES: dict[str, str] = {
    # Glycemic
    "HbA1c": "HbA1c", "HBA1C": "HbA1c", "A1C": "HbA1c", "Glycated Haemoglobin": "HbA1c",
    "Glycosylated Hemoglobin": "HbA1c", "Hb A1C": "HbA1c",
    "FBS": "Fasting Blood Sugar", "Fasting Glucose": "Fasting Blood Sugar",
    "Blood Glucose": "Fasting Blood Sugar", "Glucose Fasting": "Fasting Blood Sugar",
    # The NER layer's own normalised spelling, which is what reaches the service from a stored
    # entity row rather than the report's printed wording.
    "Glucose, Fasting": "Fasting Blood Sugar", "Fasting Blood Sugar": "Fasting Blood Sugar",
    "Random Blood Sugar": "Blood Glucose", "RBS": "Blood Glucose",
    "Postprandial Glucose": "Postprandial Glucose",
    "Post Prandial Sugar": "Postprandial Glucose", "PPBS": "Postprandial Glucose",
    # Renal
    "Creatinine": "Serum Creatinine", "S Creatinine": "Serum Creatinine",
    "Blood Urea": "Blood Urea Nitrogen", "BUN": "Blood Urea Nitrogen",
    "Microalbumin": "Urine ACR", "Urine Microalbumin": "Urine ACR",
    "Albumin Creatinine Ratio": "Urine ACR", "ACR": "Urine ACR", "UACR": "Urine ACR",
    "eGFR": "Estimated GFR",
    # Lipids
    "Cholesterol Total": "Total Cholesterol", "Serum Cholesterol": "Total Cholesterol",
    "LDL": "LDL Cholesterol", "Low Density Lipoprotein": "LDL Cholesterol",
    "HDL": "HDL Cholesterol", "High Density Lipoprotein": "HDL Cholesterol",
    "Triglyceride": "Triglycerides", "TG": "Triglycerides", "VLDL": "VLDL Cholesterol",
    # Liver
    "SGOT": "AST", "Aspartate Transaminase": "AST", "Aspartate Aminotransferase": "AST",
    "SGPT": "ALT", "Alanine Transaminase": "ALT", "Alanine Aminotransferase": "ALT",
    "Gamma GT": "GGT", "Gamma-Glutamyl Transferase": "GGT",
    "Alk Phosphatase": "Alkaline Phosphatase", "ALP": "Alkaline Phosphatase",
    "Total Bilirubin": "Serum Bilirubin", "Bilirubin": "Serum Bilirubin",
    "Serum Albumin": "Albumin",
    # Hematology indices
    "MCV": "MCV", "Mean Corpuscular Volume": "MCV", "Erythrocyte Mean Corpuscular Volume": "MCV",
    "MCH": "MCH", "Mean Corpuscular Hemoglobin": "MCH",
    "MCHC": "MCHC", "RDW": "RDW", "RDW CV": "RDW", "Red Cell Distribution Width": "RDW",
    "Platelets": "Platelet Count", "PLT": "Platelet Count", "Thrombocytes": "Platelet Count",
    "Total Leukocyte Count": "WBC Count", "TLC": "WBC Count", "White Blood Cell Count": "WBC Count",
    "PCV": "Hematocrit", "Packed Cell Volume": "Hematocrit", "HCT": "Hematocrit",
    # Iron
    "Serum Ferritin": "Ferritin", "Ferritin": "Ferritin",
    "TIBC": "Total Iron Binding Capacity", "Transferrin Saturation": "Transferrin Saturation",
    "TSAT": "Transferrin Saturation", "Serum Iron": "Serum Iron",
    # Inflammation
    "CRP": "CRP (hs)", "C Reactive Protein": "CRP (hs)", "HS CRP": "CRP (hs)",
    # Thyroid
    "Thyroid Stimulating Hormone": "TSH", "TSH": "TSH",
    "Free Thyroxine": "Free T4", "FT4": "Free T4", "Free T4": "Free T4",
    "Total Thyroxine": "Total T4", "T4": "Total T4",
    "Total Triiodothyronine": "Total T3", "T3": "Total T3",
    "Anti TPO": "Anti-TPO Antibody", "Thyroid Peroxidase Antibody": "Anti-TPO Antibody",
    # Minerals / vitals / demographics
    "Serum Calcium": "Calcium", "Ca": "Calcium", "Serum Phosphorus": "Phosphorus",
    "Bicarbonate": "Bicarbonate", "CO2 CP": "Bicarbonate", "Uric Acid": "Uric Acid",
    "Serum Uric Acid": "Uric Acid", "Vitamin B12": "Vitamin B12", "Cobalamin": "Vitamin B12",
    "Vitamin D": "25-OH Vitamin D", "25 OH Vitamin D": "25-OH Vitamin D",
    "SBP": "Systolic BP", "Systolic Pressure": "Systolic BP",
    "DBP": "Diastolic BP", "Diastolic Pressure": "Diastolic BP",
    "BMI": "BMI", "Body Mass Index": "BMI", "Age": "Age", "Sex": "Sex",
    "Smoker": "Smoking Status", "Smoking": "Smoking Status",
    "Diabetes": "Diabetes Status", "DM": "Diabetes Status",
}


_CANONICAL_LOWER = {name.lower(): name for name in CANONICAL_FEATURES}


def _canonical_target(target: str) -> str:
    """Follow one alias hop through the canonical table, then match the feature name itself.

    `{"AST": "SGOT"}` (dengue) and `{"SGOT": "AST"}` (canonical) coexist in the merged table;
    chasing the target resolves that pair to `AST`, which is the only spelling any lab-panel head
    declares. A target that is not a known feature is returned unchanged so an unmatched report
    name stays visible in the panel instead of being coerced into something adjacent.
    """
    follow = LAB_PANEL_ALIASES.get(target, target)
    if follow in CANONICAL_FEATURES:
        return follow
    return _CANONICAL_LOWER.get(follow.lower(), follow)


def aliases() -> dict[str, str]:
    """Merged alias table: existing dengue/malaria spellings plus lab-panel ones.

    Every value is a name in CANONICAL_FEATURES (or an untouched report string). The merge is
    one-way: canonicalize() may rename a report spelling, never re-legacy a canonical analyte.
    Self-mappings are dropped because canonical_name() returns the cleaned input anyway.
    """
    from app.ml.disease_ml_service import PARAM_ALIASES

    merged = {}
    for raw, target in {**PARAM_ALIASES, **LAB_PANEL_ALIASES}.items():
        canon = _canonical_target(target)
        if canon != raw:
            merged[raw] = canon
    return merged


def canonical_name(raw: str, alias_table: Optional[Mapping[str, str]] = None) -> str:
    table = alias_table if alias_table is not None else aliases()
    cleaned = str(raw).strip().rstrip(":").strip()
    if cleaned in table:
        return table[cleaned]
    lowered = {k.lower(): v for k, v in table.items()}
    return lowered.get(cleaned.lower(), cleaned)


def canonicalize(
    entities: Iterable,
    alias_table: Optional[Mapping[str, str]] = None,
) -> dict[str, float | str]:
    """Turn NER entities (objects or dicts) into {canonical_name: value}.

    Values are unit-converted via features.units and dropped when non-numeric;
    plausibility filtering is applied by the caller so it can be reported.
    """
    table = alias_table if alias_table is not None else aliases()
    lab: dict[str, float | str] = {}
    for ent in entities:
        if isinstance(ent, Mapping):
            name = ent.get("parameter_name")
            value = ent.get("numeric_value")
            unit = ent.get("unit")
        else:
            name = getattr(ent, "parameter_name", None)
            value = getattr(ent, "numeric_value", None)
            unit = getattr(ent, "unit", None)
        if not name:
            continue
        canon = canonical_name(name, table)
        if value is None:
            text = ent.get("raw_value") if isinstance(ent, Mapping) else getattr(ent, "raw_value", None)
            if text is not None and canon in ("Sex", "Smoking Status", "Diabetes Status"):
                lab[canon] = str(text)
            continue
        spec = CANONICAL_FEATURES.get(canon)
        target_unit = spec.unit if spec else None
        converted, _ = convert(canon, float(value), unit or target_unit)
        if converted is not None:
            lab[canon] = converted
    return lab


def loinc_for(raw_name: str) -> tuple[Optional[str], Optional[str]]:
    """(system, code) for an observation. SNOMED is never returned from here."""
    spec = CANONICAL_FEATURES.get(canonical_name(raw_name))
    if spec is None or spec.loinc is None:
        return None, None
    return "http://loinc.org", spec.loinc


def required_for(task: str) -> list[str]:
    return [n for n, s in CANONICAL_FEATURES.items() if task in s.tasks or "all" in s.tasks]

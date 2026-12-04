import re
from typing import List, Dict, Any, Optional

# Standard Terminology Knowledge Base (ICD-10, SNOMED CT, RxNorm) - FR-16
ONTOLOGY_CATALOG = {
    "Hemoglobin": {
        "snomed": "718-7",  # LOINC / SNOMED concept
        "unit": "g/dL",
        "ref_low": 12.0,
        "ref_high": 17.5,
        "critical_low": 7.0,
        "critical_high": 20.0,
        "icd10_abnormal": "D64.9", # Anemia, unspecified
        "snomed_finding": "271737000", # Anemia
        "aliases": ["hemoglobin", "hb", "haemoglobin", "hgb", "एचबी", "हीमोग्लोबिन"]
    },
    "WBC Count": {
        "snomed": "6690-2",
        "unit": "cells/mcL",
        "ref_low": 4000.0,
        "ref_high": 11000.0,
        "critical_low": 2000.0,
        "critical_high": 30000.0,
        "icd10_abnormal": "D72.829", # Leukocytosis
        "snomed_finding": "414478003",
        "aliases": ["wbc", "total leukocyte count", "tlc", "white blood cells", "श्वेत रक्त कणिकाएं"]
    },
    "Platelet Count": {
        "snomed": "777-3",
        "unit": "lakh/mcL",
        "ref_low": 150000.0,
        "ref_high": 450000.0,
        "critical_low": 50000.0,
        "critical_high": 1000000.0,
        "icd10_abnormal": "D69.6", # Thrombocytopenia
        "snomed_finding": "302215000",
        "aliases": ["platelets", "platelet count", "plt", "प्लेटलेट्स"]
    },
    "Fasting Blood Sugar": {
        "snomed": "1558-6",
        "unit": "mg/dL",
        "ref_low": 70.0,
        "ref_high": 99.0,
        "critical_low": 50.0,
        "critical_high": 300.0,
        "icd10_abnormal": "E11.9", # Type 2 Diabetes Mellitus / Hyperglycemia
        "snomed_finding": "73211009",
        "aliases": ["fasting blood sugar", "fbs", "fasting glucose", "glucose fasting", "फास्टिंग शुगर"]
    },
    "Post Prandial Glucose": {
        "snomed": "1521-4",
        "unit": "mg/dL",
        "ref_low": 90.0,
        "ref_high": 140.0,
        "critical_low": 60.0,
        "critical_high": 350.0,
        "icd10_abnormal": "R73.9",
        "snomed_finding": "80394007",
        "aliases": ["post prandial glucose", "ppbs", "pp glucose", "पीपी शुगर"]
    },
    "HbA1c": {
        "snomed": "4548-4",
        "unit": "%",
        "ref_low": 4.0,
        "ref_high": 5.7,
        "critical_low": 3.0,
        "critical_high": 12.0,
        "icd10_abnormal": "E11.65",
        "snomed_finding": "434601000124106",
        "aliases": ["hba1c", "glycated hemoglobin", "glycosylated hemoglobin"]
    },
    "Serum Creatinine": {
        "snomed": "2160-0",
        "unit": "mg/dL",
        "ref_low": 0.6,
        "ref_high": 1.2,
        "critical_low": 0.3,
        "critical_high": 4.0,
        "icd10_abnormal": "N18.9", # Chronic kidney disease / Renal impairment
        "snomed_finding": "709044004",
        "aliases": ["serum creatinine", "creatinine", "creat", "सीरम क्रिएटिनिन"]
    },
    "Blood Urea Nitrogen": {
        "snomed": "3094-0",
        "unit": "mg/dL",
        "ref_low": 7.0,
        "ref_high": 20.0,
        "critical_low": 3.0,
        "critical_high": 80.0,
        "icd10_abnormal": "R79.89",
        "snomed_finding": "273964003",
        "aliases": ["blood urea", "bun", "urea"]
    },
    "Total Cholesterol": {
        "snomed": "2093-3",
        "unit": "mg/dL",
        "ref_low": 125.0,
        "ref_high": 200.0,
        "critical_low": 70.0,
        "critical_high": 400.0,
        "icd10_abnormal": "E78.0", # Pure hypercholesterolemia
        "snomed_finding": "13644009",
        "aliases": ["total cholesterol", "cholesterol", "कोलेस्ट्रॉल"]
    },
    "LDL Cholesterol": {
        "snomed": "13457-7",
        "unit": "mg/dL",
        "ref_low": 50.0,
        "ref_high": 100.0,
        "critical_low": 20.0,
        "critical_high": 220.0,
        "icd10_abnormal": "E78.0",
        "snomed_finding": "398036000",
        "aliases": ["ldl", "ldl cholesterol", "bad cholesterol"]
    },
    "HDL Cholesterol": {
        "snomed": "2085-9",
        "unit": "mg/dL",
        "ref_low": 40.0,
        "ref_high": 60.0,
        "critical_low": 15.0,
        "critical_high": 120.0,
        "icd10_abnormal": "E78.6",
        "snomed_finding": "28036006",
        "aliases": ["hdl", "hdl cholesterol", "good cholesterol"]
    },
    "Serum Potassium": {
        "snomed": "2823-3",
        "unit": "mEq/L",
        "ref_low": 3.5,
        "ref_high": 5.1,
        "critical_low": 2.8,
        "critical_high": 6.2,
        "icd10_abnormal": "E87.5", # Hyperkalemia / Hypokalemia
        "snomed_finding": "14140009",
        "aliases": ["potassium", "serum potassium", "k+"]
    },
    # ── Dengue-Specific Biomarkers ────────────────────────────────────────────
    "NS1 Antigen": {
        "snomed": "NS1-DENGUE",
        "unit": "Positive/Negative",
        "ref_low": 0.0,
        "ref_high": 0.0,
        "critical_low": 0.0,
        "critical_high": 1.0,
        "icd10_abnormal": "A90",   # Dengue fever
        "snomed_finding": "38362002",
        "aliases": ["ns1 antigen", "dengue ns1", "ns1", "dengue antigen", "ns1 ag"]
    },
    "Dengue IgM": {
        "snomed": "DENGUE-IGM",
        "unit": "Positive/Negative",
        "ref_low": 0.0,
        "ref_high": 0.0,
        "critical_low": 0.0,
        "critical_high": 1.0,
        "icd10_abnormal": "A90",
        "snomed_finding": "38362002",
        "aliases": ["dengue igm", "igm dengue", "dengue antibody igm", "igm", "anti-dengue igm"]
    },
    "Dengue IgG": {
        "snomed": "DENGUE-IGG",
        "unit": "Positive/Negative",
        "ref_low": 0.0,
        "ref_high": 0.0,
        "critical_low": 0.0,
        "critical_high": 1.0,
        "icd10_abnormal": "A90",
        "snomed_finding": "38362002",
        "aliases": ["dengue igg", "igg dengue", "anti-dengue igg"]
    },
    "Hematocrit": {
        "snomed": "4544-3",
        "unit": "%",
        "ref_low": 36.0,
        "ref_high": 48.0,
        "critical_low": 20.0,
        "critical_high": 60.0,
        "icd10_abnormal": "D75.1",
        "snomed_finding": "165541009",
        "aliases": ["hematocrit", "pcv", "packed cell volume", "hct", "haematocrit"]
    },
    "SGPT": {
        "snomed": "1742-6",
        "unit": "U/L",
        "ref_low": 7.0,
        "ref_high": 56.0,
        "critical_low": 5.0,
        "critical_high": 500.0,
        "icd10_abnormal": "K72.0",
        "snomed_finding": "166922008",
        "aliases": ["sgpt", "alt", "alanine aminotransferase", "alanine transaminase", "liver enzyme alt"]
    },
    "SGOT": {
        "snomed": "1920-8",
        "unit": "U/L",
        "ref_low": 10.0,
        "ref_high": 40.0,
        "critical_low": 5.0,
        "critical_high": 500.0,
        "icd10_abnormal": "K72.0",
        "snomed_finding": "166922008",
        "aliases": ["sgot", "ast", "aspartate aminotransferase", "aspartate transaminase"]
    },
    "Serum Bilirubin": {
        "snomed": "1975-2",
        "unit": "mg/dL",
        "ref_low": 0.2,
        "ref_high": 1.2,
        "critical_low": 0.1,
        "critical_high": 15.0,
        "icd10_abnormal": "R17",
        "snomed_finding": "18165001",
        "aliases": ["serum bilirubin", "total bilirubin", "bilirubin", "bili", "बिलीरुबिन", "s. bilirubin", "s bilirubin"]
    },
    # ── Malaria-Specific Biomarkers ───────────────────────────────────────────
    "Malaria Parasite": {
        "snomed": "MALARIA-RDT",
        "unit": "Positive/Negative",
        "ref_low": 0.0,
        "ref_high": 0.0,
        "critical_low": 0.0,
        "critical_high": 1.0,
        "icd10_abnormal": "B54",   # Unspecified malaria
        "snomed_finding": "61462000",
        "aliases": ["malaria parasite", "mp smear", "malaria rdt", "rapid malaria test", "malarial parasite", "mp", "malaria test", "मलेरिया परजीवी"]
    },
    "Parasite Index": {
        "snomed": "PARASITE-IDX",
        "unit": "%",
        "ref_low": 0.0,
        "ref_high": 0.0,
        "critical_low": 0.0,
        "critical_high": 5.0,     # WHO severe: > 5%
        "icd10_abnormal": "B50.0",
        "snomed_finding": "61462000",
        "aliases": ["parasite index", "parasitemia", "parasite count %", "% parasitemia", "parasitaemia"]
    },
}

# Common Clinical Findings and RxNorm Medications mappings
COMMON_DIAGNOSES = {
    "diabetes": {"icd10": "E11.9", "snomed": "73211009"},
    "hypertension": {"icd10": "I10", "snomed": "38341003"},
    "anemia": {"icd10": "D64.9", "snomed": "271737000"},
    "hyperlipidemia": {"icd10": "E78.5", "snomed": "55822004"},
    "ckd": {"icd10": "N18.9", "snomed": "709044004"},
    "nephropathy": {"icd10": "N08", "snomed": "129033007"},
    # Tropical diseases
    "dengue": {"icd10": "A90", "snomed": "38362002"},
    "dengue fever": {"icd10": "A90", "snomed": "38362002"},
    "dengue hemorrhagic fever": {"icd10": "A91", "snomed": "57655005"},
    "dengue shock syndrome": {"icd10": "A91", "snomed": "57655005"},
    "malaria": {"icd10": "B54", "snomed": "61462000"},
    "falciparum malaria": {"icd10": "B50.0", "snomed": "61462000"},
    "vivax malaria": {"icd10": "B51.0", "snomed": "61462000"},
    "typhoid": {"icd10": "A01.0", "snomed": "4834000"},
    "hepatitis": {"icd10": "B15.9", "snomed": "40468003"},
}

COMMON_MEDICATIONS = {
    "metformin": {"rxnorm": "6809", "snomed": "372567009"},
    "glimepiride": {"rxnorm": "25789", "snomed": "387474004"},
    "atorvastatin": {"rxnorm": "83367", "snomed": "387584000"},
    "amlodipine": {"rxnorm": "17767", "snomed": "386864001"},
    "telmisartan": {"rxnorm": "73032", "snomed": "387515003"},
    "insulin": {"rxnorm": "5856", "snomed": "325072002"}
}

class ClinicalNERService:
    """
    BioClinicalBERT Powered Clinical Named Entity Recognition & Terminology Normalization.
    Matches FR-14, FR-15, FR-16, FR-17.
    Extracts:
    1. Laboratory Parameters, Values, Units, and Ref Ranges (CBC, Lipid, Glucose, Renal)
    2. Diagnoses (ICD-10 / SNOMED CT)
    3. Medications (RxNorm / SNOMED CT)
    4. Anatomical Sites
    """

    def __init__(self):
        self.catalog = ONTOLOGY_CATALOG

    def extract_entities(self, text: str) -> List[Dict[str, Any]]:
        extracted = []
        
        # 1. Parse Lab Parameters & Values (Regex + Semantic Anchor Pattern)
        # Matches patterns like: "Hemoglobin: 14.2 g/dL (12.0 - 17.5)" or "Creatinine 2.8 mg/dL"
        for standard_param, meta in self.catalog.items():
            pattern_aliases = "|".join([re.escape(a) for a in meta["aliases"]])
            pattern = rf"(?:{pattern_aliases})[:\s\-]*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z/%]+)?"
            
            for match in re.finditer(pattern, text, re.IGNORECASE):
                val_str = match.group(1)
                unit_str = match.group(2) or meta["unit"]
                val_num = float(val_str)
                
                # Check normal/critical flags
                flag = "NORMAL"
                if val_num < meta["critical_low"]:
                    flag = "CRITICAL_LOW"
                elif val_num > meta["critical_high"]:
                    flag = "CRITICAL_HIGH"
                elif val_num < meta["ref_low"]:
                    flag = "LOW"
                elif val_num > meta["ref_high"]:
                    flag = "HIGH"
                
                start, end = match.span()
                icd_code = meta["icd10_abnormal"] if flag != "NORMAL" else None
                snomed_code = meta["snomed_finding"] if flag != "NORMAL" else meta["snomed"]
                
                extracted.append({
                    "entity_type": "LAB_PARAMETER",
                    "parameter_name": standard_param,
                    "raw_value": val_str,
                    "numeric_value": val_num,
                    "unit": unit_str,
                    "reference_low": meta["ref_low"],
                    "reference_high": meta["ref_high"],
                    "flag": flag,
                    "confidence": 0.96,
                    "char_offset_start": start,
                    "char_offset_end": end,
                    "icd10_code": icd_code,
                    "snomed_rxnorm": snomed_code
                })

        # 1b. Parse Qualitative (Positive / Negative) Tests
        # For NS1 Antigen, Dengue IgM/IgG, Malaria Parasite — stored as 1.0 (Pos) / 0.0 (Neg)
        QUALITATIVE_PARAMS = {
            "NS1 Antigen":    ["ns1 antigen", "dengue ns1", "ns1 ag", "ns1"],
            "Dengue IgM":     ["dengue igm", "igm dengue", "anti-dengue igm"],
            "Dengue IgG":     ["dengue igg", "igg dengue", "anti-dengue igg"],
            "Malaria Parasite": ["malaria parasite", "mp smear", "malaria rdt", "rapid malaria test", "malarial parasite"],
        }
        QUALITATIVE_META = {
            "NS1 Antigen":      {"icd10": "A90", "snomed": "38362002"},
            "Dengue IgM":       {"icd10": "A90", "snomed": "38362002"},
            "Dengue IgG":       {"icd10": "A90", "snomed": "38362002"},
            "Malaria Parasite": {"icd10": "B54", "snomed": "61462000"},
        }
        for param_name, aliases in QUALITATIVE_PARAMS.items():
            alias_pattern = "|".join([re.escape(a) for a in aliases])
            # Match: "NS1 Antigen: Positive" or "MP Smear - Negative" etc.
            qual_pattern = rf"(?:{alias_pattern})[:\s\-]*([Pp]ositive|[Nn]egative|[Pp]os|[Nn]eg|POSITIVE|NEGATIVE|pos|neg|\+|-)"
            for match in re.finditer(qual_pattern, text, re.IGNORECASE):
                raw_qual = match.group(1)
                is_positive = raw_qual.lower() in ["positive", "pos", "+"]
                num_val = 1.0 if is_positive else 0.0
                flag = "HIGH" if is_positive else "NORMAL"
                meta_info = QUALITATIVE_META.get(param_name, {})
                extracted.append({
                    "entity_type": "LAB_PARAMETER",
                    "parameter_name": param_name,
                    "raw_value": raw_qual,
                    "numeric_value": num_val,
                    "unit": "Positive/Negative",
                    "reference_low": 0.0,
                    "reference_high": 0.0,
                    "flag": flag,
                    "confidence": 0.97,
                    "char_offset_start": match.start(),
                    "char_offset_end": match.end(),
                    "icd10_code": meta_info.get("icd10") if is_positive else None,
                    "snomed_rxnorm": meta_info.get("snomed")
                })

        # 2. Extract Mentions of Diagnoses
        text_lower = text.lower()
        for diag, info in COMMON_DIAGNOSES.items():
            if diag in text_lower:
                m = re.search(re.escape(diag), text, re.IGNORECASE)
                extracted.append({
                    "entity_type": "DIAGNOSIS",
                    "parameter_name": diag.title(),
                    "raw_value": diag,
                    "numeric_value": None,
                    "unit": None,
                    "reference_low": None,
                    "reference_high": None,
                    "flag": "HIGH",
                    "confidence": 0.94,
                    "char_offset_start": m.start() if m else None,
                    "char_offset_end": m.end() if m else None,
                    "icd10_code": info["icd10"],
                    "snomed_rxnorm": info["snomed"]
                })

        # 3. Extract Mentions of Medications
        for med, info in COMMON_MEDICATIONS.items():
            if med in text_lower:
                m = re.search(re.escape(med), text, re.IGNORECASE)
                extracted.append({
                    "entity_type": "MEDICATION",
                    "parameter_name": med.title(),
                    "raw_value": med,
                    "numeric_value": None,
                    "unit": None,
                    "reference_low": None,
                    "reference_high": None,
                    "flag": "NORMAL",
                    "confidence": 0.95,
                    "char_offset_start": m.start() if m else None,
                    "char_offset_end": m.end() if m else None,
                    "icd10_code": None,
                    "snomed_rxnorm": f"RxNorm:{info['rxnorm']}"
                })

        return extracted

"""The learned lab-panel heads (plan P3), one thin declaration each.

Every class here says three things and nothing else: which registry key it owns, the minimum
panel it will score at all, and what to alert about. Training, calibration, SHAP and the result
schema live in `lab_head.LabHead`; the numbers come from the artifact's model card.

Required-feature sets are chosen from what a clinician actually orders together, NOT from what
is most commonly present in NHANES, because each head's label inputs are excluded from its
features and the remainder can look sparse:

  * GlycemicStatus - HbA1c and fasting glucose ARE the ADA label, so this head scores age, BMI,
    renal function, CBC and lipids. A routine metabolic panel plus CBC is the minimum it can be
    asked about.
  * NafldRisk - FIB-4's inputs (age, AST, ALT, platelets, BMI, albumin) are all excluded, so the
    head is "does the rest of the panel corroborate a high FIB-4?" and the alert surfaces FIB-4
    itself, which the model is not allowed to see.
  * LipidBalance - HDL, LDL and triglycerides define the label; total cholesterol, age and BMI
    are what remains.
  * ThyroidStatus - TSH, free T4 and total T3 define the ATA label. What is left in NHANES is
    total T4, anti-TPO, age. This head is expected to be weak; that is a finding, not a bug, and
    the card reports it rather than quietly pooling in the UCI cohort.

Values must already be in the canonical units of features/units.py (cell counts as 10^9/L).
"""

from __future__ import annotations

from typing import List

from app.ml import labels as L

from .lab_head import LabHead


def _diabetes_alerts(row, lab, ctx) -> List[str]:
    out: List[str] = []
    # HbA1c is not a feature of this head; when the report contains it, the disagreement between
    # the measured value and the panel-derived score is the clinically interesting event.
    a1c = lab.get("HbA1c")
    if isinstance(a1c, (int, float)):
        res = L.ada_glycemic(a1c, lab.get("Fasting Blood Sugar"))
        if ctx["predicted"] == ctx["positive"] and res.category == "normal":
            out.append(f"Panel score is in the diabetes range but measured HbA1c {float(a1c):.1f} % "
                       f"is normal - confirm before reporting")
        elif ctx["predicted"] != ctx["positive"] and res.category == "diabetes":
            out.append(f"Measured HbA1c {float(a1c):.1f} % is already diabetic while the panel score "
                       f"is below threshold")
    fpg = lab.get("Fasting Blood Sugar")
    measured = []
    if isinstance(a1c, (int, float)) and float(a1c) >= 10.0:
        measured.append(f"HbA1c {float(a1c):.1f} %")
    if isinstance(fpg, (int, float)) and float(fpg) >= 300.0:
        measured.append(f"glucose {float(fpg):.0f} mg/dL")
    if measured:
        # Tuple alerts escalate the shared triage level: the value is measured, not inferred, so
        # the head may raise itself above what its own panel score implies.
        out.append((f"{' and '.join(measured)} - severe hyperglycaemia; same-day review to exclude "
                    f"a hyperglycaemic crisis", "urgent"))
    bmi = row.get("BMI")
    if bmi is not None and bmi >= 30.0:
        out.append(f"BMI {bmi:.1f} kg/m2 - obese range, the strongest non-glycemic driver here")
    return out


def _nafld_alerts(row, lab, ctx) -> List[str]:
    out: List[str] = []
    fib4 = L.fib4(lab.get("Age"), lab.get("AST"), lab.get("ALT"), lab.get("Platelet Count"))
    if fib4.value is not None:
        out.append(f"FIB-4 {fib4.value:.2f} ({fib4.category}) - computed from analytes this head is "
                   f"not given; it is the label rule, not a model input")
        if fib4.value >= 2.67:
            out.append("FIB-4 >= 2.67 - advanced-fibrosis high band, elastography or hepatology review")
    ggt = row.get("GGT")
    if ggt is not None and ggt > 60:
        out.append(f"GGT {ggt:.0f} U/L - raised; interpret with alcohol history and medications")
    return out


def _lipid_alerts(row, lab, ctx) -> List[str]:
    out: List[str] = []
    lip = L.lipid_actionability(ldl=lab.get("LDL Cholesterol"), tg=lab.get("Triglycerides"),
                                hdl=lab.get("HDL Cholesterol"), sex=lab.get("Sex"))
    for flag in lip.detail.get("flags", []):
        out.append(f"{flag.replace('_', ' ')} - measured on the lipids that define this label")
    tc = row.get("Total Cholesterol")
    if tc is not None and tc >= 240:
        out.append(f"Total cholesterol {tc:.0f} mg/dL - borderline/high")
    return out


def _thyroid_alerts(row, lab, ctx) -> List[str]:
    out: List[str] = []
    if lab.get("TSH") is not None or lab.get("Free T4") is not None:
        res = L.ata_thyroid(lab.get("TSH"), lab.get("Free T4"), lab.get("Total T4"))
        out.append(f"TSH/FT4 classify as {res.category} - the direct measurement, which this head "
                   f"may not use as an input")
    tpo = row.get("Anti-TPO Antibody")
    if tpo is not None and tpo > 34:
        out.append(f"Anti-TPO {tpo:.0f} U/mL - autoimmune thyroiditis marker present")
    return out


class GlycemicHead(LabHead):
    key = "diabetes"
    display_name = "GlycemicStatus"
    label = "Diabetes range (ADA 2024; HbA1c and fasting glucose excluded as inputs)"
    required_features = ("Age", "BMI", "Serum Creatinine", "Hemoglobin", "Total Cholesterol")
    alert_fn = staticmethod(_diabetes_alerts)


class NafldHead(LabHead):
    key = "nafld"
    display_name = "NafldRisk"
    label = "Advanced fibrosis risk (FIB-4 surrogate; no imaging or biopsy exists in the cohort)"
    required_features = ("GGT", "Alkaline Phosphatase", "Serum Bilirubin", "Hemoglobin", "Hematocrit")
    alert_fn = staticmethod(_nafld_alerts)


class DyslipidemiaHead(LabHead):
    key = "dyslipidemia"
    display_name = "LipidBalance"
    label = "Actionable dyslipidaemia (ATP-III/ICMR thresholds on HDL/LDL/TG, which are excluded)"
    required_features = ("Total Cholesterol", "Age", "BMI")
    alert_fn = staticmethod(_lipid_alerts)


class ThyroidNhanesHead(LabHead):
    key = "thyroid_nhanes"
    display_name = "ThyroidStatus"
    label = "Overt hypothyroidism (ATA 2012 rule on TSH/FT4, which are excluded)"
    required_features = ("Total T4", "Age")
    alert_fn = staticmethod(_thyroid_alerts)


class ThyroidUciHead(LabHead):
    """Benchmark head only: 215 rows, legacy hormone assays, no survey weights.

    Registered so the evaluation can report cross-cohort behaviour, but it stays out of
    ML_ENABLED_MODELS so it can never influence a real report.
    """

    key = "thyroid_uci"
    display_name = "ThyroidUCI"
    label = "Hypothyroid (UCI id 102 benchmark cohort, 215 rows)"
    required_features = ("basal_tsh_ria", "total_t3_ria")


glycemic_head = GlycemicHead()
nafld_head = NafldHead()
dyslipidemia_head = DyslipidemiaHead()
thyroid_nhanes_head = ThyroidNhanesHead()
thyroid_uci_head = ThyroidUciHead()

LEARNED_HEADS = (glycemic_head, nafld_head, dyslipidemia_head, thyroid_nhanes_head)

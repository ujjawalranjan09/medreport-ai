"""Guideline calculators registered as heads: CKD staging, KFRE, ASCVD.

These three tasks are published equations, not learned models. Training an XGBoost to reproduce
a label that IS the equation measures arithmetic, not medicine (the ckd_kfre head had 46
positives in 4,890 rows), so they ship as deterministic calculators through the same registry,
the same abstention contract and the same result schema as the learned heads.

Two consequences the rest of the system must respect:
  * There is no probability. A rule either applies or it does not; the block reports the
    computed quantity and the class it maps to, never a fake `probability: 1.0`.
  * `Age` and `Sex` are inputs. They are demographic covariates deliberately excluded from the
    learned feature matrices, but CKD-EPI 2021 and KFRE are defined on them, so the caller
    passes the patient's age and sex into `lab` alongside the analytes.

CKD-EPI 2021 is race-free by construction; `labels.COEFFICIENT_VERIFICATION` records which
reference each constant table was checked against.
"""

from __future__ import annotations

import os
from typing import Mapping, Optional

from app.ml import labels as L
from app.ml.base import STATUS_DISABLED, STATUS_OK, BaseDiseaseModel

PCE_MANIFEST = os.path.join(os.path.dirname(__file__), "data", "manifests", "pce_coefficients.json")

# KDIGO 2012 heat-map categories -> shared urgency vocabulary.
CKD_TRIAGE = {"low": "routine", "moderate": "soon", "high": "urgent", "very_high": "urgent"}
_KFRE_BAND_LEVEL = {"high": "urgent", "moderate": "soon", "low": "routine"}


def kfre_band(risk_5y: Optional[float]) -> str:
    """Tangri 2011 risk groups: low <5%, moderate 5-10%, high >=10% over 5 years."""
    if risk_5y is None:
        return "low"
    if risk_5y >= 10.0:
        return "high"
    if risk_5y >= 5.0:
        return "moderate"
    return "low"


class BaseCalculator(BaseDiseaseModel):
    """No artifact, no estimator, no probability - only `predict` differs per equation."""

    task = "calculator"

    def load(self) -> None:
        return None

    def _shell(self, check, **extra) -> dict:
        out = {
            "status": STATUS_OK,
            "missing_required": [],
            "coverage": round(check.coverage, 2),
            "task": self.task,
            "label": self.label,
            "model_version": self.name,
            "model_card_url": f"/ml/cards/{self.key}",
            "probability": None,
            "disclaimer": self.disclaimer,
        }
        out.update(extra)
        return out


class CKDStageCalculator(BaseCalculator):
    key = "ckd_stage"
    version = "kdigo-2012"
    display_name = "KDIGO risk"
    label = "CKD stage (KDIGO 2012 G x A heat map)"
    required_features = ("Serum Creatinine", "Age", "Sex")
    optional_features = ("Urine ACR",)
    triage_map = CKD_TRIAGE

    def predict(self, lab: Mapping[str, object], explain: bool = True) -> dict:
        check = self.check_inputs(lab)
        if not check.ok:
            return self.unavailable(check)
        res = L.renal_function_panel(lab.get("Serum Creatinine"), lab.get("Age"),
                                     lab.get("Sex"), lab.get("Urine ACR"))
        egfr = res.detail.get("egfr")
        if egfr is None:
            return self.unavailable(check)
        category = res.category
        return self._shell(
            check,
            predicted_class=category,
            triage_level=self.triage_for(category),
            ckd_present=L.ckd_definition(egfr, lab.get("Urine ACR")),
            egfr=egfr,
            g_stage=res.detail.get("g_stage"),
            a_stage=res.detail.get("a_stage"),
            method="CKD-EPI 2021 (race-free) + KDIGO 2012 G x A classification",
            note=("Single-panel staging. KDIGO requires persistence beyond 3 months before "
                  "chronicity can be asserted, so this is a staging prompt, not a CKD diagnosis."),
            alerts=[f"eGFR {egfr} mL/min/1.73m2 ({res.detail.get('g_stage')}), "
                    f"ACR {lab.get('Urine ACR')} mg/g ({res.detail.get('a_stage')})"],
        )


class KFRECalculator(BaseCalculator):
    key = "ckd_kfre"
    version = "tangri-2011"
    display_name = "KFRE"
    label = "Kidney failure risk (KFRE 4/8-variable, Tangri 2011)"
    required_features = ("Serum Creatinine", "Age", "Sex", "Urine ACR")
    optional_features = ("Albumin", "Phosphorus", "Bicarbonate", "Calcium")
    triage_map = {"low": "routine", "moderate": "soon", "high": "urgent"}

    def predict(self, lab: Mapping[str, object], explain: bool = True) -> dict:
        check = self.check_inputs(lab)
        if not check.ok:
            return self.unavailable(check)
        egfr = L.egfr_ckdepi2021(lab.get("Serum Creatinine"), lab.get("Age"), lab.get("Sex"))
        if egfr is None:
            return self.unavailable(check)
        res = L.kfre(
            lab.get("Age"), lab.get("Sex"), egfr, lab.get("Urine ACR"),
            albumin_g_per_dl=lab.get("Albumin"), phosphorus_mg_per_dl=lab.get("Phosphorus"),
            bicarbonate_meq_per_l=lab.get("Bicarbonate"), calcium_mg_per_dl=lab.get("Calcium"),
        )
        if not res:
            return self.unavailable(check)
        if not ((egfr is not None and egfr < 60) or
                (lab.get("Urine ACR") is not None and float(lab.get("Urine ACR")) >= 30)):
            out = self._shell(check, predicted_class=None, triage_level=None,
                              egfr=egfr, risk_5y_percent=res.get("risk_5y"),
                              method="KFRE not applicable outside eGFR<60 / ACR>=30",
                              note="KFRE is intended for eGFR <60 with albuminuria; outside that population it returns not_applicable, not low risk.")
            out["status"] = "not_applicable"
            out["reason"] = "not_applicable"
            return out
        band = kfre_band(res.get("risk_5y"))
        return self._shell(
            check,
            predicted_class=band,
            triage_level=_KFRE_BAND_LEVEL[band],
            egfr=egfr,
            risk_5y_percent=res.get("risk_5y"),
            risk_2y_percent=res.get("risk_2y"),
            variables=res["detail"]["num_vars"],
            region=res["detail"]["region"],
            linear_predictor=res.get("linear_predictor"),
            coefficient_source=res.get("verified"),
            method=("KFRE 4-variable unless all four supplementary analytes are present, "
                    "then 8-variable"),
            note=("Risk of treated kidney failure, not of CKD. Intended for eGFR <60 with "
                  "albuminuria; applying it to a normal eGFR overstates absolute risk."),
        )


class ASCVDUnavailableCalculator(BaseCalculator):
    key = "ascvd"
    version = "pce-2013"
    display_name = "ASCVD risk"
    label = "10-year ASCVD risk (Pooled Cohort Equations 2013)"
    required_features = ("Age", "Sex", "Total Cholesterol", "HDL Cholesterol")
    triage_map = {"high": "urgent", "borderline": "soon", "intermediate": "soon", "low": "routine"}

    def predict(self, lab: Mapping[str, object], explain: bool = True) -> dict:
        check = self.check_inputs(lab)
        if not check.ok:
            return self.unavailable(check)
        if not os.path.exists(PCE_MANIFEST):
            lipids = L.lipid_actionability(
                ldl=lab.get("LDL Cholesterol"), tg=lab.get("Triglycerides"),
                hdl=lab.get("HDL Cholesterol"), sex=lab.get("Sex"))
            return {
                "status": STATUS_DISABLED,
                "missing_required": [],
                "coverage": round(check.coverage, 2),
                "task": self.task,
                "label": self.label,
                "model_version": self.name,
                "model_card_url": f"/ml/cards/{self.key}",
                "triage_level": None,
                "probability": None,
                "reason": ("The 2013 PCE coefficient table has not been transcribed from a "
                           "verifiable source, so no 10-year risk number is issued. Inventing 48 "
                           "coefficients would silently corrupt every ASCVD label."),
                "remediation": f"Populate {PCE_MANIFEST}, verify against a published worked example.",
                "findings": lipids.detail.get("flags", []),
                "lipid_category": lipids.category,
                "disclaimer": self.disclaimer,
            }
        with open(PCE_MANIFEST, encoding="utf-8") as handle:
            handle.read()
        raise NotImplementedError(
            "pce_coefficients.json is present but labels.pce_10yr() is still unimplemented; "
            "implement it against a published worked example before issuing a number."
        )


ckd_stage_calculator = CKDStageCalculator()
ckd_kfre_calculator = KFRECalculator()
ascvd_calculator = ASCVDUnavailableCalculator()

CALCULATORS = (ckd_stage_calculator, ckd_kfre_calculator, ascvd_calculator)

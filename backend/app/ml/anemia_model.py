"""AnemiaNet v1 - WHO 2011 anaemia detected from the rest of the panel.

Trained by `python -m app.ml.training.train --task anemia`; this module only declares the head
and its alert wording. Scoring machinery lives in `lab_head.LabHead`, shared with the other
lab-panel heads.

Two honesty notes the model card carries and the code must not contradict:
  * Hemoglobin is the WHO input and is therefore excluded from the feature set, but
    Hematocrit is retained. Hct tracks Hb closely, so this head largely recovers the excluded
    analyte by proxy. Its value is corroboration and OCR-discordance detection, not new
    predictive information (training_report.test.baseline_comparison._note, and the discordance
    rates from `python -m app.ml.training.evaluate --task anemia`).
  * Sex, race and the demographic covariates are never inputs. They exist in the frame so the
    evaluation can be broken down by them (card section 8).
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional

from .lab_head import LabHead

# The analytes a CBC returns together. Without these the head would be scoring a panel it has
# never seen; everything else is optional, and ferritin (78 % missing in NHANES, and whose
# *absence* is itself predictive - card section 7) least of all.
REQUIRED = ("Hematocrit", "Platelet Count", "WBC Count", "MCV", "MCH", "RDW")


def _alerts(row: Dict[str, Optional[float]], lab: Mapping[str, object],
            ctx: Mapping[str, object]) -> List[object]:
    out: List[object] = []
    hct = row.get("Hematocrit")
    if hct is not None and hct < 30.0:
        out.append(f"Hematocrit {hct:.0f} % - moderate or severe anaemia range")
    mcv = row.get("MCV")
    if mcv is not None:
        picture = "microcytic" if mcv < 80 else "macrocytic" if mcv > 100 else "normocytic"
        out.append(f"MCV {mcv:.0f} fL - {picture} picture")
    wbc = row.get("WBC Count")
    if wbc is not None and wbc >= 11.0:
        out.append("Raised WBC alongside anaemia - infection or inflammation to exclude")
    plt = row.get("Platelet Count")
    if plt is not None and plt < 150.0:
        out.append(f"Platelets {plt:.0f} x10^9/L - thrombocytopenia present with anaemia")
    ferr = row.get("Ferritin")
    if ferr is not None and ferr < 15.0:
        out.append(f"Ferritin {ferr:.1f} ng/mL - iron stores low; iron studies to confirm")
    # Hemoglobin is the analyte the WHO label is computed from, so this head never sees it.
    # A measured value is corroboration the model cannot have, and a critical value outranks
    # the screen: that is the only legitimate way for this block to escalate.
    hgb = _number(lab.get("Hemoglobin"))
    if hgb is not None:
        if hgb < 7.0:
            out.append((f"Hemoglobin {hgb:.1f} g/dL - critical anaemia; transfusion-range value",
                         "urgent"))
        elif ctx.get("predicted") == ctx.get("negative") and hgb < 12.0:
            out.append(f"Hemoglobin {hgb:.1f} g/dL is below the WHO threshold the model reads "
                       "indirectly through haematocrit - discordance to reconcile")
    return out


def _number(value: object) -> Optional[float]:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


class AnemiaNet(LabHead):
    key = "anemia"
    display_name = "AnemiaNet"
    label = "Anemia (WHO 2011)"
    required_features = REQUIRED
    alert_fn = staticmethod(_alerts)


anemia_classifier = AnemiaNet()

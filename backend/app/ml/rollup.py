"""Triage roll-up across heterogeneous heads (plan §2.2).

The pre-registry code combined dengue and malaria with `max(grade_a, grade_b)`, which silently
assumed both grades share a scale. They do not: a WHO 0-3 dengue grade, a KDIGO risk category and
an ADA diabetes class are different quantities. This module only combines values that are already
in the shared vocabulary - the `triage_level` each model maps onto explicitly from its own
card - so no cross-scale comparison is possible by construction.

Rules, in order:
  1. Only `status == "ok"` blocks contribute a level. abstentions, disabled heads and errors are
     listed separately; an absent score is never read as a reassuring one.
  2. The highest level wins, and every head at that level is reported as a driver.
  3. If nothing could be scored, the roll-up has no level rather than "routine".
"""

from __future__ import annotations

from typing import Mapping, Optional

from app.ml.base import STATUS_DISABLED, STATUS_OK, TRIAGE_LEVELS

LEVEL_ORDER = {level: index for index, level in enumerate(TRIAGE_LEVELS)}
DISCLAIMER = (
    "Research use only. Not a diagnosis. Each score is a guideline-rule or model output over the "
    "analytes present in this panel and must be reviewed by a qualified clinician."
)


def rollup(models: Mapping[str, dict]) -> dict:
    scored = {key: block for key, block in models.items()
              if isinstance(block, dict) and block.get("status") == STATUS_OK}
    abstained = sorted(key for key, block in models.items()
                       if isinstance(block, dict) and block.get("status") != STATUS_OK)
    # A subset of `abstained`, not a fourth bucket: a head the operator switched off is
    # missing information for a different reason than a head the panel was too thin for,
    # and the UI counts the two separately.
    disabled = sorted(key for key, block in models.items()
                      if isinstance(block, dict) and block.get("status") == STATUS_DISABLED)
    levels = {key: block.get("triage_level") for key, block in scored.items()}
    known = {k: v for k, v in levels.items() if v in LEVEL_ORDER}

    out: dict = {"schema_version": "2.0", "method": None, "drivers": [], "triage_level": None,
                  "scored": sorted(scored), "not_scored": abstained, "disabled": disabled,
                  "disclaimer": DISCLAIMER}
    if not known:
        out["method"] = ("no model had enough of the panel to score; nothing rolled up - "
                         "an absent result is not a normal result")
        out["note"] = ("Every head either abstained (insufficient_data), was disabled, or failed. "
                       "Treat this as missing information, not as low risk.")
        return out

    top = max(known.values(), key=lambda level: LEVEL_ORDER[level])
    out["triage_level"] = top
    out["drivers"] = sorted(key for key, level in known.items() if level == top)
    out["levels"] = dict(sorted(known.items()))
    out["method"] = (
        f"max over the shared urgency vocabulary (routine < soon < urgent), {len(known)} head(s) "
        f"scored; no comparison of raw grades, stages or probabilities across scales"
    )
    escalations = sorted(key for key, block in scored.items() if block.get("triage_escalation"))
    if escalations:
        out["escalated_by_measured_value"] = escalations
    return out


def level_rank(level: Optional[str]) -> int:
    return LEVEL_ORDER.get(level or "", -1)

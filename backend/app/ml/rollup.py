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


# ── Composition: rules + heads (plan §4.4) ────────────────────────────────────
OVERALL_LEVELS = ("routine", "soon", "urgent", "critical", "partial", "abstained")
_TIER_MAP = {"critical": "Critical", "urgent": "High", "soon": "Moderate", "routine": "Low",
             "partial": "Unknown", "abstained": "Unknown"}


def _cap_level(level, max_level):
    if level is None or max_level is None:
        return level
    return min(level, max_level, key=lambda l: LEVEL_ORDER.get(l, -1))


def compose_overall(rule_result, model_rollup, models, policy=None):
    """Compose rule channel + model rollup per §4.4 truth table.

    `policy` maps head key -> activation policy dict (mode/advisory_only/max_level).
    Advisory-only heads never drive the level; max_level caps a head.
    `triage_index` is never touched here — it stays rule-only.
    """
    policy = policy or {}
    rule_status = (rule_result or {}).get("status")
    advisory_models, capped = [], {}
    drivers = []
    effective_level = None
    roll = model_rollup or {}
    raw_level = roll.get("triage_level")
    # Recompute effective model level honoring policy caps/advisory exclusions
    # from the per-head blocks when available; fall back to the rollup level.
    levels = {}
    for key, block in (models or {}).items():
        if not isinstance(block, dict) or block.get("status") != STATUS_OK:
            continue
        pol = policy.get(key) or {}
        if pol.get("advisory_only"):
            advisory_models.append(key)
            continue
        lvl = block.get("triage_level")
        if lvl in LEVEL_ORDER:
            capped_lvl = _cap_level(lvl, pol.get("max_level"))
            if capped_lvl != lvl:
                capped[key] = capped_lvl
            levels[key] = capped_lvl
    if levels:
        effective_level = max(levels.values(), key=lambda l: LEVEL_ORDER[l])
        drivers = sorted(k for k, v in levels.items() if v == effective_level)
    elif raw_level in LEVEL_ORDER:
        # No per-head blocks supplied (e.g. disease service envelope only).
        # Exclude advisory heads from drivers if rollup came from them.
        effective_level = raw_level
        all_drivers = roll.get("drivers") or []
        for d in all_drivers:
            pol = policy.get(d) or {}
            if pol.get("advisory_only"):
                advisory_models.append(d)
            else:
                drivers.append(d)
        if not drivers and all_drivers:
            effective_level = None
    if rule_status == "critical":
        overall_status = "critical"
        drivers = sorted(set(drivers) | {a.get("rule_id") for a in (rule_result.get("critical_alerts") or []) if a.get("rule_id")})
    elif rule_status in ("no_critical_detected", "partial"):
        if effective_level in ("urgent", "soon"):
            overall_status = effective_level
        elif effective_level == "routine" and rule_status == "no_critical_detected":
            overall_status = "routine"
        else:
            overall_status = "partial"
    elif rule_status in ("no_data", "table_unapproved", "error"):
        if effective_level in ("urgent", "soon"):
            overall_status = effective_level
        else:
            overall_status = "abstained"
    else:
        overall_status = "abstained" if effective_level not in ("urgent", "soon") else effective_level
        if effective_level == "routine":
            overall_status = "partial" if rule_status == "partial" else "abstained"
    abstained = overall_status == "abstained"
    return {
        "schema_version": "1.0",
        "method": "Composed triage (rules + model heads)",
        "overall_status": overall_status,
        "status": overall_status,
        "triage_level": overall_status,
        "risk_tier": _TIER_MAP.get(overall_status, "Unknown"),
        "drivers": drivers,
        "rule_status": rule_status,
        "model_rollup": roll.get("triage_level") if isinstance(roll, dict) else None,
        "effective_model_level": effective_level,
        "advisory_models": sorted(set(advisory_models)),
        "capped_models": capped,
        "levels": levels,
        "coverage": (rule_result or {}).get("coverage"),
        "abstained": abstained,
        "reasons": [rule_status] if rule_status else [],
        "triage_index": (rule_result or {}).get("triage_index"),
        "rule_score": (rule_result or {}).get("rule_score"),
    }

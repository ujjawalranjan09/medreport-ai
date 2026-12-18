"""Pure deterministic critical-rule engine (plan §4.3).

No model, no imputation, no synthetic fill. Unknown/missing units are
`not_evaluated`. Rule score preserves the old service exactly: base 10
(only when at least one input is present), `max()` floors, cap 100.
Never call a synthetic fallback from here.
"""
from __future__ import annotations

import logging
from typing import Any, Iterable, Mapping, Optional

from app.ml import critical_values as cv
from app.ml.features import units

logger = logging.getLogger(__name__)
try:
    from app.ml import monitoring as _mon
except Exception:  # never let telemetry break triage
    class _mon:  # type: ignore
        @staticmethod
        def record(*a, **k): return {}
SCHEMA_VERSION = "1.0"
METHOD = "deterministic-critical-rules"
CORE_PANEL = cv.core_panel(cv.load_table()) if False else (
    "Serum Potassium", "Fasting Blood Sugar", "Serum Creatinine", "Hemoglobin", "Platelet Count")


def _entity_dict(entities: Iterable[Any]) -> dict:
    """entities: list of dicts {parameter_name, numeric_value, unit} -> {name: (value, unit)}."""
    lab: dict[str, tuple[float, Optional[str]]] = {}
    for ent in entities or []:
        if isinstance(ent, Mapping):
            name = ent.get("parameter_name")
            val = ent.get("numeric_value")
            if not name or val is None or ent.get("entity_type") not in (None, "LAB_PARAMETER"):
                continue
            try:
                lab[str(name)] = (float(val), ent.get("unit"))
            except (TypeError, ValueError):
                continue
        else:  # ORM entity
            name = getattr(ent, "parameter_name", None)
            val = getattr(ent, "numeric_value", None)
            if name and val is not None:
                lab[str(name)] = (float(val), getattr(ent, "unit", None))
    return lab


def evaluate(entities, table: dict, *, core_panel=None) -> dict:
    panel = tuple(core_panel or cv.core_panel(table))
    approved = cv.approved_table(table)
    lab = _entity_dict(entities)
    entries = table.get("entries") or {}

    evaluated, unknown_unit, flags, triggers, alerts = [], [], [], [], []
    rule_score: Optional[float] = None
    any_input = False

    for name, (raw_value, raw_unit) in lab.items():
        entry = entries.get(name)
        if entry is None:
            continue  # qualitative / out-of-table: never a panic rule
        any_input = True
        unit = raw_unit
        # Missing unit: unitless for table entries that are unitless in source?
        # Policy §4.2: missing/unknown unit is not_evaluated. Canonical unit
        # strings from NER (e.g. g/dL) are known; absence is not guessed.
        if unit is None or not str(unit).strip() or not units.is_known_unit(name, unit):
            # Potassium ships under the alias "Potassium" in CONVERSIONS.
            if name == "Serum Potassium" and unit and units.is_known_unit("Potassium", unit):
                value, canon_unit = units.convert("Potassium", raw_value, unit)
            else:
                unknown_unit.append(name)
                continue
        else:
            value, canon_unit = units.convert(name, raw_value, unit)
        if value is None:
            unknown_unit.append(name)
            continue
        evaluated.append(name)
        side = cv.flag_at(entry, value)
        if side is None:
            # Non-critical triage floors (glucose >=126 -> 60, creatinine >=2.0 -> 65).
            tri = entry.get("triage_high")
            if tri is not None and value >= tri and entry.get("score_floor_triage_high") is not None:
                if rule_score is None:
                    rule_score = 10.0
                rule_score = max(rule_score, float(entry["score_floor_triage_high"]))
                triggers.append(f"Triage threshold {name}: {value} {entry['unit']}")
            continue
        flag = "CRITICAL_LOW" if side == "low" else "CRITICAL_HIGH"
        flags.append({"parameter": name, "flag": flag, "value": raw_value,
                      "unit": unit, "canonical_value": value, "canonical_unit": entry["unit"]})
        floor = entry.get(f"score_floor_{side}")
        if floor is not None:
            if rule_score is None:
                rule_score = 10.0
            rule_score = max(rule_score, float(floor))
        msg = entry.get(f"message_{side}") or f"Critical {name} ({side})"
        msg = f"{msg}: {name} {value} {entry['unit']}"
        triggers.append(msg)
        if side in (entry.get("alert_on") or []) and approved:
            alerts.append({"rule_id": f"{name}_{side}", "parameter": name, "severity": "CRITICAL",
                           "message": msg, "details": {"rule_id": f"{name}_{side}", "parameter": name,
                           "side": side, "value": raw_value, "unit": unit,
                           "canonical_value": value, "canonical_unit": entry["unit"],
                           "table_version": table.get("table_version")}})
        elif side in (entry.get("alert_on") or []):
            # unapproved: keep flag visible, suppress alert (status handled below)
            pass

    if evaluated and rule_score is None:
        rule_score = 10.0
    if rule_score is not None:
        rule_score = min(100.0, float(rule_score))

    missing = [p for p in panel if p not in evaluated]
    coverage = {"core_panel": list(panel), "evaluated": sorted(evaluated),
                "present": sorted(set(evaluated) | set(unknown_unit)),
                "missing": missing, "unknown_unit": sorted(unknown_unit),
                "complete": not missing and not unknown_unit}

    if not approved:
        status = "table_unapproved"
    elif alerts:
        status = "critical"
    elif not any_input:
        status = "no_data"
    elif coverage["complete"]:
        status = "no_critical_detected"
    else:
        status = "partial"

    abstained = status in ("no_data", "table_unapproved")
    _mon.record("rule_evaluation", status=status, table_version=table.get("table_version"),
                abstained=abstained, unknown_unit=coverage["unknown_unit"],
                critical_alerts=len(alerts), flags=len(flags))
    return {
        "schema_version": SCHEMA_VERSION,
        "method": METHOD,
        "table_version": table.get("table_version"),
        "table_status": table.get("status"),
        "status": status,
        "rule_score": rule_score,
        "triage_index": rule_score,
        "composite_0_100": rule_score,
        "xgb_score": None,
        "risk_tier": _tier(status),
        "triggers": triggers,
        "rule_triggers": triggers,
        "flags": flags,
        "critical_alerts": alerts,
        "coverage": coverage,
        "abstained": abstained,
        "reason": None if not abstained else status,
        "shap_explanations": [],
    }


def _tier(status: str) -> str:
    return {"critical": "Critical", "no_critical_detected": "Low"}.get(status, "Unknown")

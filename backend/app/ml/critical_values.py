"""Loader/validator for the local critical-values table (plan §4.2).

One source of truth for critical thresholds. Boundaries are inclusive.
A draft/unapproved table still loads (so flags/tests run) but `approved`
is False, and the rule engine suppresses alerts and never claims
`no_critical_detected` for it.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

TABLE_PATH = Path(__file__).resolve().parent / "data" / "critical_values.json"
REQUIRED_META = ("table_version", "status", "jurisdiction", "source", "approved_by", "approved_at", "boundary", "entries")
_ENTRY_KEYS = ("canonical_name", "unit", "critical_low", "critical_high")


def load_table(path=None) -> dict:
    p = Path(path) if path else TABLE_PATH
    with open(p, encoding="utf-8") as fh:
        data = json.load(fh)
    validate_table(data)
    return data


def validate_table(data: dict) -> None:
    for key in REQUIRED_META:
        if key not in data:
            raise ValueError(f"critical table missing metadata: {key}")
    if data.get("status") == "approved" and (not data.get("approved_by") or not data.get("approved_at")):
        raise ValueError("approved critical table requires approved_by and approved_at")
    if data.get("boundary") != "inclusive":
        raise ValueError("critical table boundary must be 'inclusive'")
    entries = data.get("entries") or {}
    if not entries:
        raise ValueError("critical table has no entries")
    for name, entry in entries.items():
        for k in _ENTRY_KEYS:
            if k not in entry:
                raise ValueError(f"critical entry {name} missing {k}")
        if not entry.get("source"):
            raise ValueError(f"critical entry {name} missing source")
        if entry["critical_low"] > entry["critical_high"]:
            raise ValueError(f"critical entry {name} low exceeds high")
        if entry.get("canonical_name") != name:
            raise ValueError(f"critical entry key {name} != canonical_name {entry.get('canonical_name')}")


def approved_table(data: dict) -> bool:
    return bool(data.get("status") == "approved" and data.get("approved_by") and data.get("approved_at"))


def core_panel(data: dict):
    return tuple(data.get("core_panel") or (
        "Serum Potassium", "Fasting Blood Sugar", "Serum Creatinine", "Hemoglobin", "Platelet Count"))


def entry_for(data: dict, name: str):
    return (data.get("entries") or {}).get(name)


def flag_at(entry: dict, canonical_value: float):
    """Inclusive boundary: exactly at a threshold IS critical. Returns side or None."""
    if entry["critical_low"] is not None and canonical_value <= entry["critical_low"]:
        return "low"
    if entry["critical_high"] is not None and canonical_value >= entry["critical_high"]:
        return "high"
    return None

"""RiskScoringService facade over the deterministic rule engine (plan Task 4).

No learned model, no impact-explainer, no fabricated-row training, no default fill.
`calculate_hybrid_risk` is a deprecated alias returning the new payload
for one compatibility release: `xgb_score=None`, `shap_explanations=[]`,
`composite_score` mirrors the rule-only `triage_index`.
"""
from __future__ import annotations

from typing import List

from app.ml import critical_values as cv
from app.ml import rule_triage


class RiskScoringService:
    """Thin facade. Instantiation does no I/O beyond loading the table."""

    def __init__(self, table: dict | None = None):
        self.table = table or cv.load_table()

    def assess(self, entities: List[dict]) -> dict:
        return rule_triage.evaluate(entities, self.table)

    # Deprecated alias — kept so pipelines/tests patched against the old
    # name keep working for one release. Returns the new payload.
    def calculate_hybrid_risk(self, entities: List[dict]) -> dict:
        out = dict(self.assess(entities))
        out["composite_score"] = out.get("triage_index")
        return out

    def evaluate_rules(self, lab_dict):
        """Compatibility shim: {name: value} -> (score, triggers, alerts)."""
        entities = [{"entity_type": "LAB_PARAMETER", "parameter_name": k,
                     "numeric_value": v, "unit": None} for k, v in (lab_dict or {}).items()
                    if isinstance(v, (int, float))]
        result = self.assess(entities)
        return (result.get("rule_score") or 0.0), result.get("rule_triggers", []), result.get("critical_alerts", [])


risk_service = RiskScoringService()

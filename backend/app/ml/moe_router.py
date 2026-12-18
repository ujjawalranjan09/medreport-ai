"""Mixture-of-Experts routing, confirmation and co-detection aggregation.

The registry answers "score this panel with head X". A clinician reads a report asking two
different questions: which experts actually looked at this bloodwork (and why did the others
not), and what was found across all of them together. The roll-up in `rollup.py` collapses
every scored head into one urgency level and names only the heads at the top, so a medium
dengue alongside a high malaria surfaces as "urgent, driven by malaria" and the co-detection
disappears. This module adds the two stages around it.

Stage 1, `route`, is a panel-completeness gate built from the inputs each head already
declares (`check_inputs`), so no new required/optional vocabulary exists to drift out of sync.
The gate is ADVISORY: marker matches rank and explain the experts, and never remove one from
the pass. A patient can be co-infected and anaemic at once; a gate that traded a missed
co-infection for a faster pass would be the wrong trade in a triage tool.

Stage 2, `confirm`, owns the predict loop and derives a per-head decision. One rule covers
every head family because every declared `triage_map` already puts its benign class on
"routine" and its actionable classes on "soon"/"urgent": dengue and malaria map WHO grade 0
there, the guideline equations map KDIGO `low` and the Tangri `low` band there, and the learned
heads map their negative class there. Confirmation is therefore the head's own final
`triage_level`, read after any `triage_escalation` so a measured value still counts. `confirmed`
means "this head's triage map says the finding needs action", NOT "the condition is present" -
`thyroid_nhanes` deliberately maps subclinical hypo- and hyperthyroidism to routine, so those
are detections that do not confirm.

Stage 3, `aggregate`, publishes `confirmed_conditions`, `overall_triage` (the roll-up value,
reused rather than recomputed so the two can never disagree) and `overall_risk_summary`, the
co-detection sentence. The legacy `overall_risk` key stays the dengue-only string it has always
been; new readers use the summary.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

from app.ml.base import STATUS_ERROR, STATUS_OK, TRIAGE_LEVELS

MOE_SCHEMA_VERSION = "1.0"

# Ordered, human-meaningful analytes per head. Display order and priority only: a head with no
# marker matched still runs, because `check_inputs` (not this table) decides eligibility. Names
# are canonical features from features/schema.py, except the serology markers, which arrive as
# LAB_PARAMETER entities on the reports that order them.
SIGNATURE_MARKERS: Dict[str, Tuple[str, ...]] = {
    "dengue": ("NS1 Antigen", "Dengue IgM", "Platelet Count", "Hematocrit", "WBC Count"),
    "malaria": ("Parasite Index", "Platelet Count", "Hemoglobin", "WBC Count"),
    "anemia": ("Hemoglobin", "MCV", "RDW", "Ferritin"),
    "diabetes": ("HbA1c", "Fasting Blood Sugar"),
    "dyslipidemia": ("LDL Cholesterol", "Total Cholesterol", "Triglycerides", "HDL Cholesterol"),
    "nafld": ("ALT", "AST", "Platelet Count", "BMI"),
    "thyroid_nhanes": ("TSH", "Free T4", "Anti-TPO Antibody"),
    "ckd_stage": ("Serum Creatinine", "Urine ACR", "Age"),
    "ckd_kfre": ("Serum Creatinine", "Urine ACR", "Age", "Albumin"),
    "ascvd": ("Age", "Total Cholesterol", "HDL Cholesterol", "Systolic BP"),
}

# Phrases that show up in the narrative of a requisition or a prior-result line rather than as a
# measured analyte. Advisory context for the routing block; nothing here triggers a head.
TEXT_MARKERS: Dict[str, Tuple[str, ...]] = {
    "dengue": ("dengue", "ns1", "aedes", "dhf", "dss"),
    "malaria": ("malaria", "falciparum", "vivax", "malariae", "ovale", "parasite"),
    "anemia": ("anemia", "anaemia"),
    "diabetes": ("diabetes", "hba1c", "glycated"),
    "dyslipidemia": ("cholesterol", "triglyceride", "lipid"),
    "nafld": ("fatty liver", "steatosis", "nafld"),
    "thyroid_nhanes": ("thyroid", "tsh", "hypothyroid", "hyperthyroid"),
    "ckd_stage": ("kidney", "renal", "creatinine"),
    "ckd_kfre": ("kidney", "renal", "albuminuria"),
    "ascvd": ("cardiovascular", "cholesterol", "stent"),
}

@dataclass
class RoutingPlan:
    """Which experts run, which abstain, which are switched off, and why."""

    active: List[str] = field(default_factory=list)
    skipped: Dict[str, dict] = field(default_factory=dict)
    disabled: List[str] = field(default_factory=list)
    errored: List[str] = field(default_factory=list)
    routing: Dict[str, dict] = field(default_factory=dict)
    # The abstention block each skipped head produced for itself, via its own `unavailable()`.
    # Kept because the envelope must show `insufficient_data` with that head's `missing_required`:
    # a panel that was too thin is a different fact than a head the operator switched off.
    blocks: Dict[str, dict] = field(default_factory=dict)


def _triage_ceiling(head: Any) -> int:
    """How urgent this head is allowed to get, for display ordering only."""
    values = set(getattr(head, "triage_map", {}) or {})
    for tier, level in enumerate(reversed(TRIAGE_LEVELS)):
        if level in values:
            return tier
    return len(TRIAGE_LEVELS) - 1


def _select_lab(head: Any, legacy_lab: Mapping[str, Any], canonical_lab: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the lab dictionary (legacy or canonical) that `head` expects."""
    return legacy_lab if not getattr(head, "canonical_inputs", True) else canonical_lab


class MoERouter:
    """Routes a panel to the experts it can feed, then collects what they confirmed."""

    # ── Stage 1 ───────────────────────────────────────────────────────────────
    def route(self, labs: Tuple[Mapping[str, Any], Mapping[str, Any]],
              extracted_text: str = "") -> RoutingPlan:
        """`labs` is the (legacy, canonical) pair from `disease_ml_service._labs`."""
        from app.ml import registry

        legacy_lab, canonical_lab = labs
        plan = RoutingPlan()
        enabled = registry.enabled_models()

        for key in enabled:
            head = registry.get_model(key)
            if head is None:
                # Not loadable (missing artifact, broken import) is the same visible state as
                # not being enabled: the head never scored this panel.
                plan.disabled.append(key)
                plan.routing[key] = self._routing_block(key, head, legacy_lab, canonical_lab,
                                                        extracted_text, eligible=False,
                                                        gate="unavailable: artifact or import failed")
                continue
            lab = _select_lab(head, legacy_lab, canonical_lab)
            check = head.check_inputs(lab)
            eligible = bool(check.ok)
            gate = "panel-complete" if eligible else (
                "not-run: missing " + ", ".join(sorted(check.missing_required)))
            if eligible:
                plan.active.append(key)
            else:
                plan.skipped[key] = {"status": "insufficient_data", **check.as_dict()}
                unavailable = getattr(head, "unavailable", None)
                plan.blocks[key] = (unavailable(check) if callable(unavailable) else
                                    {"status": "insufficient_data", **check.as_dict()})
            plan.routing[key] = self._routing_block(key, head, legacy_lab, canonical_lab,
                                                    extracted_text, eligible=eligible, gate=gate)

        plan.disabled.extend(sorted(set(registry.known_models()) - set(enabled) - set(plan.disabled)))
        for key in plan.disabled:
            plan.routing.setdefault(key, {
                "activated_by": [], "text_markers": [], "priority": None, "eligible": False,
                "gate": "not enabled: absent from ML_ENABLED_MODELS",
                "display_name": key,
            })
        self._assign_priorities(plan)
        return plan

    def _routing_block(self, key: str, head: Any, legacy_lab: Mapping, canonical_lab: Mapping,
                       text: str, *, eligible: bool, gate: str) -> dict:
        # A marker counts when the report actually carries a value for it, in whichever dict this
        # head reads. Declaring a feature is not activation: `required_features` is what the head
        # needs to score at all, and the gate below already reports that.
        matched = [m for m in SIGNATURE_MARKERS.get(key, ())
                   if legacy_lab.get(m) is not None or canonical_lab.get(m) is not None]
        lowered = (text or "").lower()
        in_text = [phrase for phrase in TEXT_MARKERS.get(key, ()) if phrase in lowered]
        return {
            "activated_by": matched,
            "text_markers": in_text,
            "priority": None,          # filled by _assign_priorities
            "eligible": eligible,
            "gate": gate,
            "display_name": getattr(head, "display_name", None) or key,
        }

    def _assign_priorities(self, plan: RoutingPlan) -> None:
        """Most-evidenced, most-urgent head first. Ties break on key so the order is stable.

        This is presentation order inside the card grid. It never drops an expert from `active`.
        """
        from app.ml import registry

        def evidence(key: str) -> int:
            return len(plan.routing.get(key, {}).get("activated_by", []))

        def ceiling(key: str) -> int:
            head = registry.get_model(key)
            return _triage_ceiling(head) if head is not None else 9

        ordered = sorted(plan.active, key=lambda k: (-evidence(k), ceiling(k), k))
        for index, key in enumerate(ordered, start=1):
            plan.routing[key]["priority"] = index

    # ── Stage 2 ───────────────────────────────────────────────────────────────
    def confirm(self, labs: Tuple[Mapping[str, Any], Mapping[str, Any]],
                plan: RoutingPlan) -> Tuple[Dict[str, dict], Dict[str, dict]]:
        """Score every routed expert and decide, per expert, whether it confirmed.

        Errors are contained per head: one broken model costs its own card, not the panel.
        """
        from app.core.config import settings
        from app.ml import registry

        legacy_lab, canonical_lab = labs
        models: Dict[str, dict] = {}
        confirmations: Dict[str, dict] = {}

        for key in plan.active:
            head = registry.get_model(key)
            if head is None:  # raced with a reset(); treat as unavailable rather than raising
                models[key] = {"status": STATUS_ERROR, "model_version": key, "triage_level": None,
                               "reason": "head unresolvable at predict time",
                               "note": "Head vanished between routing and inference."}
                plan.errored.append(key)
                continue
            lab = _select_lab(head, legacy_lab, canonical_lab)
            try:
                block = head.predict(lab, explain=settings.ML_SHAP_ENABLED)
            except Exception as exc:
                models[key] = self._error_block(head, key, exc)
                plan.errored.append(key)
                continue
            models[key] = block
            confirmations[key] = self._confirm_block(key, block)
        return models, confirmations

    @staticmethod
    def _error_block(head: Any, key: str, exc: Exception) -> dict:
        return {
            "status": STATUS_ERROR,
            "model_version": getattr(head, "name", key),
            "triage_level": None,
            "reason": f"{type(exc).__name__}: {exc}",
            "note": "Head loaded but inference failed; nothing contributed to the roll-up.",
        }

    @staticmethod
    def _confirm_block(key: str, block: Mapping[str, Any]) -> dict:
        level = block.get("triage_level")
        confirmed = block.get("status") == STATUS_OK and level in ("soon", "urgent")
        probability = block.get("probability")
        grade = block.get("grade")
        operating = block.get("operating_point") or {}
        threshold = operating.get("threshold")
        if block.get("status") != STATUS_OK:
            # Nothing was decided, so there is nothing to give a basis. Attributing the abstention
            # to a guideline category would read as a decision the head never made.
            basis = f"not-scored:{block.get('status')}"
        elif grade is not None:
            basis = f"who-grade:{grade}"
        elif probability is not None and threshold is not None:
            basis = f"calibrated-threshold@{threshold}"
        elif probability is not None:
            basis = "calibrated-probability"
        else:
            # An equation head never emits a probability, so its basis is the guideline category.
            basis = f"guideline-category:{block.get('predicted_class')}"
        return {
            "confirmed": confirmed,
            # None stays None. Synthesising a confidence for a KDIGO stage would put a number on
            # a deterministic rule that the model card cannot support.
            "confidence": probability,
            "basis": basis,
            "triage_level": level,
            "predicted_class_label": (block.get("predicted_class_label")
                                      or block.get("predicted_class")),
            "escalated_by_measured_value": bool(block.get("triage_escalation")),
        }

    # ── Stage 3 ───────────────────────────────────────────────────────────────
    def aggregate(self, models: Mapping[str, dict], confirmations: Mapping[str, dict],
                  plan: RoutingPlan, rollup: Mapping[str, Any]) -> Dict[str, Any]:
        from app.ml.rollup import DISCLAIMER, LEVEL_ORDER

        confirmed = [key for key, block in confirmations.items() if block.get("confirmed")]
        ordered = sorted(confirmed, key=lambda k: (
            -LEVEL_ORDER.get(confirmations[k].get("triage_level") or "", -1),
            -(confirmations[k].get("confidence") if confirmations[k].get("confidence")
              is not None else -1.0),
            k,
        ))
        conditions = [{
            "key": key,
            "display_name": plan.routing.get(key, {}).get("display_name") or key,
            "triage_level": confirmations[key].get("triage_level"),
            "confidence": confirmations[key].get("confidence"),
            "predicted_class_label": confirmations[key].get("predicted_class_label"),
            "basis": confirmations[key].get("basis"),
        } for key in ordered]

        out: Dict[str, Any] = {
            "schema_version": MOE_SCHEMA_VERSION,
            "confirmed_conditions": conditions,
            "overall_triage": rollup.get("triage_level"),
            "overall_risk_summary": self._summary(conditions),
            "co_detections": len(conditions),
            "active_experts": list(plan.active),
            "skipped_experts": {key: {"missing_required": value.get("missing_required"),
                                      "coverage": value.get("coverage")}
                                for key, value in plan.skipped.items()},
            "disabled_experts": sorted(plan.disabled),
            "errored_experts": sorted(plan.errored),
            "routing": plan.routing,
            "method": ("panel-completeness gate over each head's declared required features; "
                       "advisory marker ranking that never suppresses an eligible expert; "
                       "confirmation = the head's own final triage_level above routine, after any "
                       "escalation on a measured value"),
            "disclaimer": DISCLAIMER,
        }
        if rollup.get("note"):
            out["note"] = rollup["note"]
        return out

    @staticmethod
    def _summary(conditions: List[dict]) -> str:
        if not conditions:
            return "No condition confirmed"
        parts = [f"{c['display_name']} ({c['predicted_class_label'] or c['triage_level']})"
                 for c in conditions]
        if len(parts) == 1:
            return parts[0]
        return "Co-detection: " + " + ".join(parts)

"""Pydantic schema for disease-ML results (v2).

Stored inside RiskAssessment.gemini_insights["disease_ml_results"], so it must serialise to plain
JSON and must tolerate records written by the v1 dengue-only shape: `DiseaseMLResults` accepts the
legacy flat keys and exposes them under `legacy` instead of dropping them.

`extra="allow"` is load-bearing rather than laxness. The heads each add a handful of advisory
fields (a calculator emits `computed`, an abstention emits `note`, an escalation adds
`triage_escalation`), and a schema that silently discards undeclared keys would quietly delete the
honesty machinery this whole layer exists to surface. Declared fields are the stable contract;
anything else passes through.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "2.0"
TRIAGE_LEVELS = ("routine", "soon", "urgent")


class OperatingPoint(BaseModel):
    model_config = ConfigDict(extra="allow")

    threshold: Optional[float] = None
    sens: Optional[float] = Field(default=None, description="Validation-set sensitivity")
    spec: Optional[float] = Field(default=None, description="Validation-set specificity")
    ppv: Optional[float] = None
    npv: Optional[float] = None
    source: Optional[str] = None


class ShapTerm(BaseModel):
    """One explanation term.

    The registry heads emit `shap` (mean log-odds over calibration folds); the pre-registry
    malaria ensemble emits `shap_value` + `direction` per stage. Both must render through one
    component, so the older spelling is read into `shap` and kept.
    """

    model_config = ConfigDict(extra="allow")

    feature: str
    value: Optional[float] = None
    shap: Optional[float] = None
    shap_value: Optional[float] = None
    direction: Optional[str] = None

    @model_validator(mode="after")
    def _unify(self) -> "ShapTerm":
        if self.shap is None and self.shap_value is not None:
            self.shap = self.shap_value
        return self

    def magnitude(self) -> float:
        return abs(self.shap or 0.0)


class DiseaseModelResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    # The registry key is the mapping name in the envelope, so it is filled in by
    # DiseaseMLResults rather than repeated inside every block.
    key: str = ""
    status: str = Field(description="ok | insufficient_data | disabled | error")
    model_version: Optional[str] = None
    task: Optional[str] = None
    label: Optional[str] = None
    triage_level: Optional[str] = Field(default=None, description="routine | soon | urgent")
    triage_escalation: Optional[str] = Field(
        default=None, description="Alert text that raised this head above its own class decision")
    probability: Optional[float] = Field(
        default=None, description="Calibrated, floored; None for a deterministic guideline equation")
    calibrated_probability: Optional[float] = Field(
        default=None, description="Raw calibrator output before the display floor was applied")
    predicted_class: Optional[str] = None
    predicted_class_label: Optional[str] = Field(
        default=None,
        description="Human-readable name for `predicted_class`. WHO-grade heads keep the "
                    "numeric grade because it keys the triage map, so display should read this.")
    class_probabilities: Dict[str, float] = Field(default_factory=dict)
    operating_point: Optional[OperatingPoint] = None
    shap: List[ShapTerm] = Field(default_factory=list)
    shap_space: Optional[str] = None
    ratios: Dict[str, float] = Field(default_factory=dict)
    computed: Dict[str, Any] = Field(default_factory=dict, description="Label-style derived scores, e.g. FIB-4")
    alerts: List[str] = Field(default_factory=list)
    missing_required: List[str] = Field(default_factory=list)
    missing_features: List[str] = Field(default_factory=list)
    coverage: float = 0.0
    reason: Optional[str] = None
    note: Optional[str] = None
    notes: List[str] = Field(default_factory=list)
    model_card_url: Optional[str] = None
    metrics: Dict[str, float] = Field(default_factory=dict)
    bootstrap_ci_95: Optional[Dict[str, Any]] = None
    feature_units: Dict[str, str] = Field(default_factory=dict)
    held_out_covariates: List[str] = Field(default_factory=list)
    disclaimer: Optional[str] = None
    legacy: Dict[str, Any] = Field(default_factory=dict, description="Untouched pre-registry block (dengue, malaria)")
    # MoE stage 1/2 metadata, absent on a cached blob written before the router existed.
    routing: Optional[dict] = None
    confirmation: Optional[dict] = None


class ConfirmationBlock(BaseModel):
    """What the MoE stage 2 decided about one expert's answer.

    `confirmed` means the head's own `triage_map` placed this finding above `routine`, after any
    escalation on a measured value. It does not mean the condition is present: `thyroid_nhanes`
    maps subclinical hypo- and hyperthyroidism to routine, so those are detections that do not
    confirm. `confidence` is the head's probability, and stays `None` for a guideline equation.
    """

    model_config = ConfigDict(extra="allow")

    confirmed: bool = False
    confidence: Optional[float] = None
    basis: Optional[str] = None
    triage_level: Optional[str] = None
    predicted_class_label: Optional[str] = None
    escalated_by_measured_value: bool = False


class RoutingBlock(BaseModel):
    """Advisory stage-1 metadata: what the panel offered this expert, and whether it ran."""

    model_config = ConfigDict(extra="allow")

    activated_by: List[str] = Field(default_factory=list)
    text_markers: List[str] = Field(default_factory=list)
    priority: Optional[int] = None
    eligible: bool = False
    gate: Optional[str] = None
    display_name: Optional[str] = None


class ConfirmedCondition(BaseModel):
    model_config = ConfigDict(extra="allow")

    key: str
    display_name: Optional[str] = None
    triage_level: Optional[str] = None
    confidence: Optional[float] = None
    predicted_class_label: Optional[str] = None
    basis: Optional[str] = None


class MoESummary(BaseModel):
    """The routing decision and the co-detection list a roll-up level alone cannot express."""

    model_config = ConfigDict(extra="allow")

    schema_version: str = "1.0"
    confirmed_conditions: List[ConfirmedCondition] = Field(default_factory=list)
    overall_triage: Optional[str] = None
    overall_risk_summary: Optional[str] = None
    co_detections: int = 0
    active_experts: List[str] = Field(default_factory=list)
    skipped_experts: Dict[str, Any] = Field(default_factory=dict)
    disabled_experts: List[str] = Field(default_factory=list)
    errored_experts: List[str] = Field(default_factory=list)
    routing: Dict[str, RoutingBlock] = Field(default_factory=dict)
    method: Optional[str] = None
    note: Optional[str] = None
    disclaimer: str = (
        "Research use only. Not a diagnosis. Each score is a guideline-rule or model output over the "
        "analytes present in this panel and must be reviewed by a qualified clinician."
    )


class DiseaseRollup(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: str = SCHEMA_VERSION
    triage_level: Optional[str] = None
    drivers: List[str] = Field(default_factory=list)
    scored: List[str] = Field(default_factory=list)
    not_scored: List[str] = Field(default_factory=list)
    disabled: List[str] = Field(
        default_factory=list,
        description="Subset of `not_scored` whose heads are registered but absent from "
                    "ML_ENABLED_MODELS, i.e. switched off rather than out-scored by the panel.")
    levels: Dict[str, str] = Field(default_factory=dict)
    escalated_by_measured_value: List[str] = Field(default_factory=list)
    method: Optional[str] = None
    note: Optional[str] = None
    disclaimer: str = (
        "Research use only. Not a diagnosis. Requires clinician review before any "
        "clinical decision."
    )


class DiseaseMLResults(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: str = SCHEMA_VERSION
    models: Dict[str, DiseaseModelResult] = Field(default_factory=dict)
    rollup: DiseaseRollup = Field(default_factory=DiseaseRollup)
    moe: Optional[MoESummary] = Field(
        default=None,
        description="Routing and co-detection pass. None on a blob cached before the MoE stage "
                    "existed, which is why readers treat it as optional rather than recomputing.")
    demographics: Dict[str, Any] = Field(default_factory=dict)
    screened_models: List[str] = Field(default_factory=list)
    legacy: Dict[str, object] = Field(default_factory=dict, description="v1 flat keys preserved for old readers")

    @model_validator(mode="before")
    @classmethod
    def _label_models(cls, payload: Any) -> Any:
        """Fill each block's `key` from its name in the mapping.

        The envelope keys models by registry key and does not repeat it inside the block, so a
        card rendered from the model alone would not know which head produced it.
        """
        if isinstance(payload, dict) and isinstance(payload.get("models"), dict):
            blocks = {}
            for key, block in payload["models"].items():
                blocks[key] = dict(block, key=key) if isinstance(block, dict) else block
            payload = {**payload, "models": blocks}
        return payload

    @classmethod
    def from_any(cls, payload: Optional[dict]) -> "DiseaseMLResults":
        """Validate a v2 envelope, or wrap a v1 payload without losing its keys.

        Reports processed before the registry carry a flat dengue-only dict; those still have to
        render, and reading them must not look like a scored panel with no findings.
        """
        if not payload:
            return cls()
        if "models" in payload:
            return cls.model_validate(payload)
        return cls(legacy=dict(payload))

    @property
    def is_v2(self) -> bool:
        return bool(self.models)


def rollup_from(models: Dict[str, DiseaseModelResult]) -> DiseaseRollup:
    """Collapse per-model urgency into one level.

    Ranking is over the shared triage vocabulary only. The v1 code took
    max(dengue_grade, malaria_grade), which compared a WHO dengue severity grade
    with a malaria severity grade; those numbers are not on one scale.
    """
    rank = {level: i for i, level in enumerate(TRIAGE_LEVELS)}
    best: Optional[str] = None
    drivers: List[str] = []
    for key, model in models.items():
        if model.status != "ok" or model.triage_level not in rank:
            continue
        current = rank[model.triage_level]
        if best is None or current > rank[best]:
            best, drivers = model.triage_level, [key]
        elif current == rank[best]:
            drivers.append(key)
    return DiseaseRollup(triage_level=best, drivers=sorted(drivers),
                         scored=sorted(k for k, m in models.items() if m.status == "ok"),
                         not_scored=sorted(k for k, m in models.items() if m.status != "ok"))

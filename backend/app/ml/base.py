"""Contract every disease model implements.

The pre-registry design assumed each model returned a WHO 0-3 grade, which is why
DengueService could combine dengue and malaria with max(). A creatinine-based CKD
stage and a dengue grade are not the same scale, so the shared vocabulary here is
an urgency level (routine / soon / urgent) that each model maps onto explicitly,
plus an abstention state so a missing panel produces no number at all.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Mapping, Optional

TRIAGE_LEVELS = ("routine", "soon", "urgent")

STATUS_OK = "ok"
STATUS_INSUFFICIENT = "insufficient_data"
STATUS_DISABLED = "disabled"
STATUS_ERROR = "error"


@dataclass
class InputCheck:
    """Result of asking a model whether it has enough to say anything."""

    ok: bool
    missing_required: list[str] = field(default_factory=list)
    present: list[str] = field(default_factory=list)
    coverage: float = 0.0
    reason: Optional[str] = None

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "missing_required": sorted(self.missing_required),
            "present": sorted(self.present),
            "coverage": round(self.coverage, 2),
            "reason": self.reason,
        }


class BaseDiseaseModel(ABC):
    """Key, version and declared feature requirements drive both inference and the UI.

    Subclasses must not train or read artifacts in __init__; load() is called
    lazily by the registry so importing the ML package stays cheap.
    """

    key: str = ""
    version: str = ""
    display_name: str = ""
    task: str = "classification"
    label: str = ""
    required_features: tuple[str, ...] = ()
    optional_features: tuple[str, ...] = ()
    # Model-specific category -> shared urgency vocabulary. Declared rather than
    # inferred so the roll-up never has to compare incompatible scales.
    triage_map: Mapping[str, str] = {}
    disclaimer: str = (
        "Research use only. Not a diagnosis. Results must be reviewed by a "
        "qualified clinician before any clinical decision."
    )

    @property
    def name(self) -> str:
        return f"{self.display_name or self.key} {self.version}".strip()

    def check_inputs(self, lab: Mapping[str, object]) -> InputCheck:
        present = [f for f in self.required_features if lab.get(f) is not None]
        missing = [f for f in self.required_features if lab.get(f) is None]
        total = len(self.required_features) or 1
        return InputCheck(
            ok=not missing,
            missing_required=missing,
            present=present,
            coverage=len(present) / total,
            reason=None if not missing else f"missing {len(missing)} of {total} required features",
        )

    def triage_for(self, predicted_class: Optional[str]) -> str:
        return self.triage_map.get(predicted_class or "", "routine")

    @abstractmethod
    def load(self) -> None:
        """Load or build the estimator. Idempotent; called once by the registry."""

    @abstractmethod
    def predict(self, lab: Mapping[str, object], explain: bool = True) -> dict:
        """Return the per-model block of the v2 result schema (no roll-up)."""

    def metadata(self) -> dict:
        return {
            "key": self.key,
            "model_version": self.name,
            "display_name": self.display_name or self.key,
            "task": self.task,
            "label": self.label,
            "required_features": list(self.required_features),
            "optional_features": list(self.optional_features),
            "triage_map": dict(self.triage_map),
            "disclaimer": self.disclaimer,
        }

    def unavailable(self, check: InputCheck) -> dict:
        return {
            "status": STATUS_INSUFFICIENT,
            "missing_required": sorted(check.missing_required),
            "coverage": round(check.coverage, 2),
            "triage_level": None,
            "reason": check.reason,
            "note": "No prediction issued: the panel does not contain the required measurements.",
        }

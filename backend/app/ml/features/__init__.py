"""Shared feature layer for all disease models: ratios, canonical schema, units,
plausibility bounds. Imported by the data pipeline (offline) and by every model
adapter (online) so the two cannot disagree about what a feature is."""

from app.ml.features.clinical_ratios import compute_ratios, platelets_to_10e9, with_ratios
from app.ml.features.plausibility import HARD_BOUNDS, PlausibilityReport, check, filter_lab
from app.ml.features.schema import (
    CANONICAL_FEATURES,
    LAB_PANEL_ALIASES,
    FeatureSpec,
    aliases,
    canonical_name,
    canonicalize,
    loinc_for,
    required_for,
)
from app.ml.features.units import CONVERSIONS, convert, is_known_unit, normalize_unit

__all__ = [
    "CANONICAL_FEATURES",
    "CONVERSIONS",
    "FeatureSpec",
    "HARD_BOUNDS",
    "LAB_PANEL_ALIASES",
    "PlausibilityReport",
    "aliases",
    "canonical_name",
    "canonicalize",
    "check",
    "compute_ratios",
    "convert",
    "filter_lab",
    "is_known_unit",
    "loinc_for",
    "normalize_unit",
    "platelets_to_10e9",
    "required_for",
    "with_ratios",
]

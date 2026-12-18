"""Population Stability Index (PSI) drift vs reference distributions.

PSI = sum (actual% - expected%) * ln(actual%/expected%) over decile bins of
the reference sample. <0.10 stable, 0.10-0.25 moderate, >0.25 significant.
Reference quantiles come from training-report/feature-schema artifacts when
available; tests and the drift endpoint also accept raw reference samples.
"""
from __future__ import annotations

import math
import os

from app.core.config import settings

_EPS = 1e-6


def _quantile(sorted_vals, q):
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, max(0, int(q * len(sorted_vals))))
    return sorted_vals[idx]


def _decile_edges(ref_sorted):
    return sorted({_quantile(ref_sorted, i / 10) for i in range(1, 10) if _quantile(ref_sorted, i / 10) is not None})


def _bin_shares(values, edges):
    counts = [0] * (len(edges) + 1)
    for v in values:
        b = 0
        while b < len(edges) and v > edges[b]:
            b += 1
        counts[b] += 1
    total = max(1, len(values))
    return [(c + _EPS) / (total + _EPS * len(counts)) for c in counts]


def psi_for(reference, current) -> float:
    ref = sorted(float(x) for x in reference if x is not None)
    cur = [float(x) for x in current if x is not None]
    if len(ref) < 10 or len(cur) < 10:
        return 0.0
    edges = _decile_edges(ref)
    exp = _bin_shares(ref, edges)
    act = _bin_shares(cur, edges)
    return sum((a - e) * math.log(a / e) for a, e in zip(act, exp))


def psi_level(psi: float) -> str:
    if psi < 0.10:
        return "stable"
    if psi < 0.25:
        return "moderate"
    return "significant"


def compute_feature_drift(reference: dict, current: dict) -> dict:
    out = {}
    for feat, ref_vals in (reference or {}).items():
        if feat not in (current or {}):
            continue
        psi = psi_for(ref_vals, current[feat])
        out[feat] = {"psi": round(psi, 6), "level": psi_level(psi),
                     "n_reference": len(ref_vals), "n_current": len(current[feat])}
    return out


def reference_sample_for(key: str, feature: str):
    """Best-effort reference quantiles from training artifacts (no raw cohort stored).

    ponytail: artifacts carry summary stats, not raw rows; when unavailable
    the endpoint reports analyte_count=0 and PSI is computed by callers/tests
    with explicit reference samples. Full quantile sidecar = upgrade path.
    Returns (min, q1, median, q3, max) percentile tuple or None.
    """
    import json

    art = os.path.join(settings.ML_ARTIFACT_DIR or "", key, "v1.0", "training_report.json")
    if not os.path.exists(art):
        return None
    try:
        with open(art, encoding="utf-8") as f:
            report = json.load(f)
    except Exception:
        return None
    stats = ((report.get("dataset") or {}).get("feature_stats") or {}).get(feature)
    if not isinstance(stats, dict):
        return None
    return stats

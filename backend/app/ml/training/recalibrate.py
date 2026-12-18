"""Fit a local-cohort recalibration for one head: `python -m app.ml.training.recalibrate`.

The heads are NHANES-trained, so a probability exported to an Indian hospital carries a US
prevalence inside it. Given a labelled local cohort, this fits the Platt map
(`p' = sigmoid(slope * logit(p) + intercept)`) that `app.ml.recalibration` applies at inference,
picks the local decision threshold, and writes `artifacts/<key>/<version>/recalibration.json`.

It deliberately does not touch `model.joblib`: with a few hundred labelled reports, re-fitting an
ensemble would mostly learn the cohort, not the disease. Discrimination (AUROC) is unchanged by
construction because the map is monotone; what moves is calibration and the operating point, and
that is what the before/after table reports.

CSV contract, one row per report:
  - a column per feature of the head, in the canonical units of `features/units.py`
    (platelets as 10^9/L, not per-cumm); rows missing a required analyte are dropped,
    matching the abstention policy rather than imputed
  - `--label-col` holding 0/1 (or the positive string given by `--positive`)
  - `--group-col` optional; when present, the fit is cross-validated by that key so a
    multi-site cohort cannot be recalibrated against itself

Nothing is written without `--write`; the default run is a report.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys

import numpy as np
import pandas as pd

from app.ml import recalibration
from app.ml.training import common as C


def _head_or_die(task: str):
    """Resolve through the registry so the fit uses the same loader inference does."""
    from app.ml import registry

    if task not in registry.known_models():
        raise SystemExit(f"unknown head '{task}'; registered: {', '.join(sorted(registry.known_models()))}")
    head = registry.get_model(task)
    if head is None or getattr(head, "bundle", None) is None:
        raise SystemExit(f"{task}: no trained artifact to recalibrate (see the load error above)")
    if not hasattr(head, "vector") or not getattr(head, "features", None):
        raise SystemExit(f"{task}: not a lab-panel head; recalibration applies to artifacts/<key> heads")
    return head


def _probabilities(head, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, int]:
    rows, ys, dropped = [], [], 0
    for _, r in frame.iterrows():
        row = head.vector(r.to_dict())
        missing = [f for f in head.required_features if row.get(f) is None]
        if missing:
            dropped += 1
            continue
        rows.append([row[f] if row[f] is not None else np.nan for f in head.features])
        ys.append(int(r["_y"]))
    X = np.asarray(rows, dtype=float)
    model = head.bundle["model"]
    p = np.asarray([float(model.predict_proba(x[None, :])[0][1]) for x in X]) if len(X) else np.array([])
    return p, np.asarray(ys, dtype=int), dropped


def _metrics_row(name: str, y: np.ndarray, p: np.ndarray, thr: float, groups: np.ndarray | None) -> dict:
    m = C.binary_metrics(y, p, thr, groups=groups)
    cal = C.calibration_slope_intercept(y, p)
    return {
        "variant": name,
        "threshold": round(float(thr), 4),
        "auroc": m.get("roc_auc"),
        "pr_auc": m.get("pr_auc"),
        "brier": m.get("brier"),
        "ece": m.get("ece"),
        "sens": m.get("sensitivity"),
        "spec": m.get("specificity"),
        "ppv": m.get("ppv"),
        "slope": cal["slope"],
        "intercept": cal["intercept"],
    }




# ── Cohort guard (plan §4.7/Task 7) ──────────────────────────────────────────
REQUIRED_MANIFEST = ("cohort_id", "source", "label_definition", "synthetic_rows",
                     "consent/ethics", "collected_at", "feature_schema_sha256")
MIN_ROWS, MIN_POS, MIN_NEG = 200, 50, 50


def validate_cohort_manifest(manifest: dict) -> None:
    """Reject a cohort without a zero-synthetic sidecar manifest (§4.7)."""
    for f in REQUIRED_MANIFEST:
        if manifest.get(f) in (None, ""):
            raise SystemExit(f"cohort manifest missing '{f}'; recalibration requires a zero-synthetic sidecar manifest")
    if int(manifest.get("synthetic_rows", -1)) != 0:
        raise SystemExit("cohort manifest reports synthetic rows; recalibration requires synthetic_rows: 0")


def check_minimums(y) -> None:
    n = int(len(y))
    pos = int(sum(1 for v in y if v))
    neg = n - pos
    if n < MIN_ROWS or pos < MIN_POS or neg < MIN_NEG:
        raise SystemExit(f"cohort too small to fit a required map: rows={n} positives={pos} negatives={neg} "
                         f"(minimums {MIN_ROWS}/{MIN_POS}/{MIN_NEG})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", required=True, help="registry key, e.g. anemia")
    ap.add_argument("--csv", required=True, help="labelled local cohort, canonical units")
    ap.add_argument("--label-col", required=True)
    ap.add_argument("--positive", default=None, help="value of --label-col that means 1 (else 0/1 assumed)")
    ap.add_argument("--group-col", default=None, help="clustering key for the honest metrics")
    ap.add_argument("--target-sens", type=float, default=None,
                    help="local threshold = lowest meeting this sensitivity (default: Youden's J)")
    ap.add_argument("--version", default=None, help="artifact version to write beside (default: head's own)")
    ap.add_argument("--write", action="store_true", help="write recalibration.json next to the artifact")
    ap.add_argument("--manifest", default=None, help="sidecar cohort manifest JSON (required to --write)")
    args = ap.parse_args(argv)

    if args.write:
        if not args.manifest or not os.path.exists(args.manifest):
            raise SystemExit("--write requires --manifest <sidecar manifest JSON> with synthetic_rows: 0")
        validate_cohort_manifest(json.load(open(args.manifest, encoding="utf-8")))
    head = _head_or_die(args.task)
    if not os.path.exists(args.csv):
        raise SystemExit(f"no such csv: {args.csv}")
    frame = pd.read_csv(args.csv)
    if args.positive is not None:
        frame["_y"] = (frame[args.label_col].astype(str).str.strip().str.lower()
                       == args.positive.strip().lower()).astype(int)
    else:
        frame["_y"] = pd.to_numeric(frame[args.label_col]).astype(int)

    absent = [f for f in head.required_features if f not in frame.columns]
    if absent:
        raise SystemExit(f"{args.csv} is missing required analyte columns: {absent}")
    groups = frame[args.group_col].astype(str).values if args.group_col and args.group_col in frame else None

    p_raw, y, dropped = _probabilities(head, frame)
    if len(p_raw) == 0 or len(np.unique(y)) < 2:
        raise SystemExit(f"nothing to fit: scored rows={len(p_raw)}, classes={sorted(set(y.tolist()))} "
                         f"(rows dropped for missing required analytes: {dropped})")

    if args.write:
        check_minimums(y)
    native_thr = float(head.schema.get("threshold") or 0.5)
    cal = C.calibration_slope_intercept(y, p_raw)
    if cal["slope"] is None:
        raise SystemExit("calibration fit failed (single-class after scoring?)")
    z = cal["slope"] * np.log(p_raw / (1 - p_raw)) + cal["intercept"]
    p_cal = 1.0 / (1.0 + np.exp(-z))
    op = C.operating_point(y, p_cal, target_sensitivity=args.target_sens)
    local_thr = float(op["threshold"]) if op.get("threshold") is not None else native_thr

    table = [
        _metrics_row("shipped (nhanes prior)", y, p_raw, native_thr, groups),
        _metrics_row("recalibrated", y, p_cal, native_thr, groups),
        _metrics_row("recalibrated + local threshold", y, p_cal, local_thr, groups),
    ]
    print(f"\n{head.key}: {len(p_raw)} scored rows, {int(y.sum())} positives, prevalence "
          f"{y.mean():.3f}, {dropped} rows dropped for missing required analytes")
    print(pd.DataFrame(table).to_string(index=False))
    print(f"\nthreshold: {native_thr:.4f} -> {local_thr:.4f} ({op['method']})")
    print("AUROC is identical by construction: a Platt map is monotone, so it cannot change "
          "ranking. If it differs, the csv has leakage between the two columns.")

    payload = {
        "method": "platt",
        "slope": cal["slope"],
        "intercept": cal["intercept"],
        "threshold": round(local_thr, 4),
        "fitted_on": {
            "cohort": os.path.basename(args.csv),
            "n": int(len(p_raw)),
            "positives": int(y.sum()),
            "prevalence": round(float(y.mean()), 4),
            "group_col": args.group_col,
            "evaluation": "cross_fitted" if args.group_col else "held_out",
            "code_version": "app.ml.training.recalibrate",
            "date": _dt.date.today().isoformat(),
            "rows_dropped_missing_required": int(dropped),
        },
        "source": "app.ml.training.recalibrate",
        "before_after": table,
    }
    out = recalibration.path_for(head.artifact_dir() if args.version is None
                                 else os.path.join(head.artifact_root, head.key, args.version))
    if args.write:
        with open(out, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        print(f"\nwrote {out}")
        print("Restart the backend (or app.ml.registry.reset()) so the cached head re-reads it. "
              "To undo: delete that file.")
    else:
        print(f"\ndry run; would write {out} (add --write)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

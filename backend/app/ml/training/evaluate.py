"""Re-score a trained artifact and prove it still says what its card claims.

    cd backend
    python -m app.ml.training.evaluate --task anemia
    python -m app.ml.training.evaluate --task all --json

Three separate things are checked, because they fail for different reasons:

1. Artifact integrity - the joblib file on disk still hashes to the value in
   training_report.json. A retrain that was not recorded is exactly the accident this catches.
2. Metric reproduction - the deterministic participant split and the saved model reproduce
   the AUROC / sensitivity / specificity in the report. Any drift means the data files or the
   seed moved underneath a published number.
3. Discordance against the excluded analyte - for heads whose label is a rule over an input
   the model is not given (anaemia vs measured Hb), how often does the model disagree with the
   direct measurement, and in which direction. That rate, not the AUROC, is what makes the head
   worth shipping: it is the OCR / transcription-error detector the plan's framing depends on.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import Optional

import numpy as np
import pandas as pd

from . import common as C

# head -> (the analyte its label uses but its features exclude, human label for it)
DISCORDANCE_AGAINST = {
    "anemia": ("Hemoglobin", "WHO Hb threshold"),
    "diabetes": ("HbA1c", "ADA HbA1c >= 6.5%"),
    "nafld": ("baseline_fib4", "FIB-4 >= 1.30"),
    "dyslipidemia": ("LDL Cholesterol", "ATP-IV LDL >= 130 mg/dL"),
}
TOLERANCE = 1e-6


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discordance(test: pd.DataFrame, target: str, positive: str, y_hat: np.ndarray,
                column: str) -> Optional[dict]:
    if column not in test.columns:
        return None
    truth = (test[target] == positive).to_numpy().astype(int)
    agree = int((truth == y_hat).sum())
    fn = test[(truth == 1) & (y_hat == 0)]
    fp = test[(truth == 0) & (y_hat == 1)]
    key = "SEQN"
    return {
        "against": column,
        "agreement_pct": round(agree / len(test) * 100, 2),
        "model_negative_rule_positive": int(len(fn)),
        "model_positive_rule_negative": int(len(fp)),
        "example_missed_seqn": [int(v) for v in fn[key].head(5)],
        "example_flagged_seqn": [int(v) for v in fp[key].head(5)],
    }


def evaluate_task(task: str, version: Optional[str] = None) -> dict:
    from sklearn.metrics import confusion_matrix, roc_auc_score

    version = version or os.environ.get("ML_MODEL_VERSION", "v1.0")
    d = C.artifact_dir(task, version)
    report_path = os.path.join(d, "training_report.json")
    if not os.path.exists(report_path):
        return {"task": task, "status": "missing_artifact", "dir": d}
    with open(report_path, encoding="utf-8") as handle:
        report = json.load(handle)
    positive = report["dataset"]["positive_class"]
    import joblib

    bundle = joblib.load(os.path.join(d, "model.joblib"))
    ds = C.load_dataset(task, positive=positive)
    split = C.participant_split(ds, seed=report["split"]["seed"])
    feat = bundle["features"]

    result: dict = {"task": task, "version": version, "status": "ok", "dir": d}
    model_hash = sha256_file(os.path.join(d, "model.joblib"))
    result["artifact_sha256_match"] = model_hash == report["artifacts"]["model_sha256"]

    test = split.test
    X = test[feat].astype("float64")
    y = (test[ds.target] == positive).astype(int).to_numpy()
    proba = np.asarray(bundle["model"].predict_proba(X)[:, 1], dtype=float)
    threshold = float(bundle.get("threshold") or report["test"].get("threshold") or 0.5)
    y_hat = (proba >= threshold).astype(int)

    w = C.survey_weights(test)
    recomputed = {
        "roc_auc": round(float(roc_auc_score(y, proba, sample_weight=w)), 4),
        "roc_auc_unweighted": round(float(roc_auc_score(y, proba)), 4),
        "sensitivity": round(float(confusion_matrix(y, y_hat, labels=[0, 1])[1, 1] / max(y.sum(), 1)), 4),
        "specificity": round(float(confusion_matrix(y, y_hat, labels=[0, 1])[0, 0] / max((1 - y).sum(), 1)), 4),
        "n": int(len(y)),
    }
    # report.test.roc_auc is the survey-weighted figure; the unweighted twin is kept next to it
    # because that is the number an external reader can reproduce without the weights column.
    recorded = {k: report["test"].get(k) for k in ("roc_auc", "sensitivity", "specificity", "n")}
    recorded["roc_auc_unweighted"] = (report["test"].get("unweighted") or {}).get("roc_auc")
    result["recorded"] = recorded
    result["recomputed"] = recomputed
    result["metric_drift"] = {
        k: (None if recorded.get(k) is None else round(recomputed[k] - float(recorded[k]), 6))
        for k in ("roc_auc", "roc_auc_unweighted", "sensitivity", "specificity")
    }
    result["within_tolerance"] = all(
        abs(v or 0.0) <= TOLERANCE for v in result["metric_drift"].values()
    ) and recomputed["n"] == recorded["n"]
    column = DISCORDANCE_AGAINST.get(task, (None, None))[0]
    result["discordance"] = discordance(test, ds.target, positive, y_hat, column)
    result["failures"] = [
        name for name, ok in (("artifact_hash", result["artifact_sha256_match"]),
                              ("metrics_reproduce", result["within_tolerance"])) if not ok
    ]
    result["status"] = "ok" if not result["failures"] else "failed"
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Verify a trained head against its recorded report")
    ap.add_argument("--task", required=True)
    ap.add_argument("--version", default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    tasks = sorted(
        name for name in os.listdir(C.ARTIFACT_DIR)
        if os.path.exists(os.path.join(C.ARTIFACT_DIR, name, args.version or "v1.0", "training_report.json"))
    ) if args.task == "all" else [args.task]

    results = [evaluate_task(t, args.version) for t in tasks]
    if args.json:
        print(json.dumps(results if len(results) > 1 else results[0], indent=2))
    else:
        for r in results:
            print(f"\n{r['task']} {r.get('version', '')}: {r['status']}")
            if r["status"] == "missing_artifact":
                continue
            print(f"  recorded  {r['recorded']}")
            print(f"  recomputed{r['recomputed']}")
            print(f"  drift     {r['metric_drift']}  artifact hash match: {r['artifact_sha256_match']}")
            if r.get("discordance"):
                dd = r["discordance"]
                print(f"  vs {dd['against']}: {dd['agreement_pct']}% agree, "
                      f"{dd['model_negative_rule_positive']} missed, {dd['model_positive_rule_negative']} extra flags")
    return 1 if any(r.get("failures") for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())

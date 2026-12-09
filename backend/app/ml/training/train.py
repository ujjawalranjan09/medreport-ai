"""Fit one registry head end-to-end and write its artifacts (plan §2.3).

    cd backend
    python -m app.ml.training.train --task anemia
    python -m app.ml.training.train --task anemia --positive anemia --sens-target 0.90

The protocol is fixed here so no head can quietly invent its own: participant-level
70/15/15, hyperparameters frozen (no grid search against the validation label beyond the
calibrator choice), calibration selected by inner-fold Brier, test set scored once, and
the published equation for the same label evaluated on the identical test rows.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from typing import Optional

import numpy as np
import pandas as pd

from app.ml import labels as L

from . import common as C

# Which class is the "event" for each binary head, and what operating point the head is
# screening for. Declared here rather than derived, because "which class matters" is a
# clinical decision, not a data property.
HEADS: dict[str, dict] = {
    "diabetes": {"positive": "diabetes", "sens_target": None,
                 "baseline": "ADA rule on HbA1c/FPG alone (the label definition)"},
    "anemia": {"positive": "anemia", "sens_target": 0.90,
               "baseline": "WHO 2011 Hb threshold (the label definition)"},
    "nafld": {"positive": "advanced_fibrosis_risk", "sens_target": 0.80,
              "baseline": "FIB-4 >= 1.30"},
    "dyslipidemia": {"positive": "actionable", "sens_target": None,
                     "baseline": "ATP-IV / ICMR lipid thresholds"},
    "thyroid_nhanes": {"positive": "overt_hypothyroid", "sens_target": None,
                       "baseline": "ATA 2012 TSH/FT4 rule"},
    # Benchmark cohort only (215 rows, legacy assays, no weights): registered for the evaluation
    # chapter, never in ML_ENABLED_MODELS.
    "thyroid_uci": {"positive": "subnormal_functioning", "sens_target": None,
                    "baseline": "none - the UCI labels were expert-assigned, not rule-derived"},
}


def _version() -> str:
    return os.environ.get("ML_MODEL_VERSION", "v1.0")


def train_task(task: str, positive: Optional[str] = None,
               sens_target: Optional[float] = "default") -> dict:
    import joblib
    from sklearn.calibration import CalibratedClassifierCV

    cfg = HEADS.get(task, {})
    positive = positive or cfg.get("positive")
    if positive is None:
        raise SystemExit(f"--positive is required for {task}; known heads: {sorted(HEADS)}")
    if sens_target == "default":
        sens_target = cfg.get("sens_target")

    ds = C.load_dataset(task, positive=positive)
    if ds.positive not in set(ds.classes):
        raise SystemExit(f"{task}: '{positive}' not among labels {ds.classes}")
    # The columns the estimator actually sees: the audited list minus demographic covariates,
    # which are carried for subgroup reporting only (see common.CATEGORY_COVARIATES).
    feat = ds.model_features
    split = C.participant_split(ds)
    seed = C.default_seed()

    # ── 1. Grouped CV on the TRAIN rows only ────────────────────────────────────
    train_ds = C.Dataset(task=ds.task, frame=split.train, features=ds.features,
                         target=ds.target, positive=ds.positive, classes=ds.classes,
                         cycles=ds.cycles)
    cv = C.cv_auc(train_ds, lambda: C.xgb_classifier(seed=seed), n_splits=5, n_repeats=3, seed=seed)

    # ── 2. Calibration choice on train, validated on val ────────────────────────
    cal_choice = C.choose_calibrator(split.train, feat, ds.target, ds.positive, seed=seed)
    method = cal_choice["selected"] or "sigmoid"

    ytr = (split.train[ds.target] == ds.positive).astype(int).to_numpy()
    model = CalibratedClassifierCV(estimator=C.xgb_classifier(seed=seed), method=method, cv=5)
    model.fit(split.train[feat], ytr)

    yval = (split.val[ds.target] == ds.positive).astype(int).to_numpy()
    pval = model.predict_proba(split.val[feat])[:, 1]
    op = C.operating_point(yval, pval, target_sensitivity=sens_target)
    val_metrics = C.binary_metrics(yval, pval, threshold=op["threshold"] or 0.5)

    # ── 3. Test set, touched once ───────────────────────────────────────────────
    yte = (split.test[ds.target] == ds.positive).astype(int).to_numpy()
    pte = model.predict_proba(split.test[feat])[:, 1]
    test_metrics = C.binary_metrics(yte, pte, threshold=op["threshold"] or 0.5,
                                    weights=C.survey_weights(split.test),
                                    groups=split.test["SEQN"].to_numpy())
    test_metrics["operating_point"] = op
    test_metrics["subgroups"] = C.subgroup_metrics(split.test, yte, pte, op["threshold"] or 0.5)
    test_metrics["decision_curve"] = C.decision_curve(yte, pte)
    test_metrics["unweighted"] = C.binary_metrics(yte, pte, threshold=op["threshold"] or 0.5,
                                                 groups=split.test["SEQN"].to_numpy())

    # ── 4. Baselines on the identical rows ─────────────────────────────────────
    baselines = score_baselines(task, split.test, ds, positive)
    if baselines:
        test_metrics["baseline_comparison"] = baselines

    # ── 5. Artifacts ────────────────────────────────────────────────────────────
    version = _version()
    out_dir = C.artifact_dir(task, version)
    model_path = os.path.join(out_dir, "model.joblib")
    joblib.dump({"model": model, "features": feat, "positive": ds.positive,
                 "classes": ds.classes, "threshold": op["threshold"], "calibration": method,
                 "seed": seed, "version": version, "task": task}, model_path)
    C.write_json(os.path.join(out_dir, "feature_schema.json"), {
        "task": task, "version": version, "features": feat,
        "positive_class": ds.positive, "classes": ds.classes,
        "threshold": op["threshold"], "calibration": method,
        "covariates_excluded_from_model": [c for c in ds.features if c not in feat],
    })
    missingness = C.missingness_association(ds.frame, ds.target, ds.positive, feat)
    flagged = sorted(k for k, v in missingness.items() if v["informative"])

    report = {
        "task": task, "version": version, "protocol": "participant-level 70/15/15, "
            "5x3 grouped CV on train, calibration by inner-fold Brier, test scored once",
        "dataset": ds.describe(),
        "split": {"seed": seed, "fractions": list(split.fractions), "counts": split.counts,
                  "test_seqn_sha256": split.test_seqn_sha256,
                  "val_seqn_sha256": C.seqn_hash(split.val["SEQN"])},
        "informative_missingness": missingness,
        "grouped_cv_on_train": cv,
        "calibration": cal_choice,
        "validation": val_metrics,
        "test": test_metrics,
        "environment": {"python": platform.python_version(),
                        **{p: _pkg_version(p) for p in ("numpy", "pandas", "scikit-learn", "xgboost", "shap")},
                        "ml_seed": seed},
        "artifacts": {"model_sha256": C.sha256_file(model_path),
                      "data_quality_sha256": C.sha256_file(os.path.join(C.QUALITY_DIR, f"{task}.json"))},
        "notes": ["Prevalence in the retained rows is not population prevalence; report the "
                  "weighted figure from data_quality before quoting PPV."]
        + ([f"Missingness of {', '.join(flagged)} is itself predictive (|z|>3): part of the "
            "model's skill is predicting who was ordered that test, and the feature should not "
            "be read as a causal contributor in those rows."] if flagged else []),
    }
    C.write_json(os.path.join(out_dir, "training_report.json"), report)
    from .report import write_model_card

    write_model_card(task, version, report, out_dir)
    print(json.dumps({"task": task, "test_auc": test_metrics.get("roc_auc"),
                      "ci": test_metrics.get("bootstrap_ci_95"), "sens": test_metrics.get("sensitivity"),
                      "spec": test_metrics.get("specificity"), "threshold": op["threshold"],
                      "dir": out_dir}, indent=2))
    return report


def _pkg_version(name: str) -> Optional[str]:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return None


def score_baselines(task: str, test: pd.DataFrame, ds: C.Dataset, positive: str) -> dict:
    """Evaluate the published equation the label came from, on the same test rows.

    A baseline gets its own operating point (or its published cut-off, when one exists),
    because forcing it onto the model's threshold would be a different comparison than the
    one the plan asks for: "does the learned panel beat the score, each played well?".
    """
    out: dict[str, dict] = {}

    def add(name: str, scores: pd.Series, published_threshold: Optional[float] = None,
            inputs: Optional[frozenset] = None):
        values = pd.to_numeric(scores, errors="coerce").to_numpy(dtype="float64")
        if not np.isfinite(values).all():
            out[name] = {"status": "unavailable",
                         "reason": f"{int((~np.isfinite(values)).sum())} of {len(values)} rows lack the inputs"}
            return
        y = (test[ds.target] == positive).astype(int).to_numpy()
        if published_threshold is None:
            threshold = C.operating_point(y, values)["threshold"] or 0.5
            point = "Youden on the baseline's own scores"
        else:
            threshold = published_threshold
            point = "published cut-off"
        m = C.binary_metrics(y, values, threshold=threshold)
        row = {"roc_auc": m["roc_auc"], "sensitivity": m["sensitivity"],
               "specificity": m["specificity"], "threshold": threshold,
               "operating_point": point, "n": m["n"]}
        # A score built only from inputs the feature set excludes is the label itself seen from
        # the other side. Its AUROC is definitional, never a competitive baseline, and the card
        # must not let a reader put 0.96 next to the model's number as though they were comparable.
        label_inputs = set(L.LABEL_INPUTS.get(task, ()))
        if inputs is not None and label_inputs and frozenset(inputs) <= label_inputs:
            row["definitional"] = True
            row["caveat"] = ("built only from the analytes this head's label is computed from and "
                             "its features exclude; agreement is the label reproducing itself")
        out[name] = row

    if task == "nafld" and "baseline_fib4" in test:
        add("FIB-4 (Sterling 2006)", test["baseline_fib4"], published_threshold=1.30,
            inputs=frozenset({"Age", "AST", "ALT", "Platelet Count"}))
        add("APRI (Wai 2003)", test["baseline_apri"], published_threshold=0.7,
            inputs=frozenset({"AST", "Platelet Count"}))
        add("NFS (Angulo 2007)", test["baseline_nfs"], published_threshold=-1.455,
            inputs=frozenset({"Age", "BMI", "AST", "ALT", "Platelet Count", "Diabetes Status", "Albumin"}))
    if task in ("ckd_stage", "ckd_kfre") and "baseline_kfre_5y" in test:
        add("KFRE 5-year risk (Tangri 2011)", test["baseline_kfre_5y"],
            inputs=frozenset({"Age", "Sex", "Serum Creatinine", "Urine ACR"}))
    if task == "ascvd" and "baseline_pce_10y" in test:
        add("PCE 10-year (Goff 2013)", test["baseline_pce_10y"])

    if not out:
        out["_note"] = (
            f"No independent equation baseline exists for '{task}': its label IS the published "
            f"rule, applied to inputs the feature set deliberately excludes. The honest "
            f"comparator is those excluded inputs measured directly, which the product already "
            f"has in the same report - so this head must be framed as corroboration and "
            f"discordance detection, not as added predictive information."
        )
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Train one registry head with the plan §2.3 protocol")
    ap.add_argument("--task", required=True, help=f"one of {sorted(HEADS)} or any built dataset")
    ap.add_argument("--positive", default=None, help="event class; defaults to the table in train.py")
    ap.add_argument("--sens-target", default="default",
                    help="operating point: 'default' uses the head's declared target, or give 0-1")
    args = ap.parse_args(argv)
    sens = args.sens_target
    if sens not in ("default",):
        sens = float(sens)
    train_task(args.task, positive=args.positive, sens_target=sens)
    return 0


if __name__ == "__main__":
    sys.exit(main())

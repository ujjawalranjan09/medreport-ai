"""
Reproducible MalariaNet training entry point
============================================

Retrains the dual-stage malaria model from the raw cohorts in
``app/ml/data/malaria/`` and writes a machine-readable report next to the model
cache. Use this instead of relying on the module-level singleton to train as a
side effect of import.

Usage
-----
    PYTHONPATH=backend python -m app.ml.train_malaria
    PYTHONPATH=backend python -m app.ml.train_malaria --report malaria_metrics.json

The report records the interpreter and library versions, the training seed, the
raw-data fingerprint and every metric the model computes, so a result can be
traced back to the exact inputs and environment that produced it.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import datetime, timezone
from typing import Any, Dict

import numpy as np


def _environment() -> Dict[str, Any]:
    import joblib
    import pandas
    import shap
    import sklearn
    import xgboost

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pandas.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "shap": shap.__version__,
        "joblib": joblib.__version__,
    }


def build_report(classifier: Any) -> Dict[str, Any]:
    """Collect environment, data fingerprint and metrics for one trained model."""
    from app.ml import malaria_data_loader as mdl

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": classifier.model_info.get("version"),
        "random_seed": 42,
        "data_signature": mdl.data_signature(),
        "environment": _environment(),
        "model_info": classifier.model_info,
        "metrics": classifier.metrics,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train MalariaNet from raw cohorts")
    parser.add_argument(
        "--report",
        default=None,
        help="Path for the JSON metrics report (default: <cache dir>/malaria_training_report.json)",
    )
    parser.add_argument(
        "--no-force",
        action="store_true",
        help="Reuse a valid cache instead of retraining",
    )
    args = parser.parse_args(argv)

    # Import after argparse so --help is fast and does not load the datasets.
    from app.ml.malaria_model import MODEL_CACHE_PATH, MalariaClassifier, MODEL_VERSION

    classifier = MalariaClassifier(force_retrain=not args.no_force)
    report = build_report(classifier)

    report_path = args.report or os.path.join(
        os.path.dirname(MODEL_CACHE_PATH), "malaria_training_report.json"
    )
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, default=str)

    detection = classifier.metrics.get("detection", {})
    severity = classifier.metrics.get("severity", {})
    print(f"{MODEL_VERSION}")
    print(
        "detection hold-out: "
        f"AUC {detection.get('roc_auc')} | sens {detection.get('sensitivity')} "
        f"| spec {detection.get('specificity')} | Brier {detection.get('brier')} "
        f"| ECE {detection.get('ece')}"
    )
    print(
        "severity hold-out:  "
        f"AUC {severity.get('roc_auc')} | sens {severity.get('sensitivity')} "
        f"| spec {severity.get('specificity')} | Brier {severity.get('brier')}"
    )
    for name, entry in classifier.metrics.get("external_validation", {}).items():
        calibration = entry.get("calibration", {})
        print(
            f"  {name:<14} n={entry.get('n'):<5} AUC {entry.get('roc_auc')} "
            f"sens {entry.get('sensitivity')} spec {entry.get('specificity')} "
            f"Brier {calibration.get('brier')} ECE {calibration.get('ece')}"
        )
    print(f"report: {report_path}")
    print(f"cache:  {MODEL_CACHE_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Local-cohort recalibration protocol

Probability heads ship calibrated (isotonic, inner-fold Brier) on NHANES
(US) cohorts. `ML_CALIBRATION_MODE=required` refuses to present those priors
as locally calibrated: a head without a valid `recalibration.json` abstains.

To fit a local map:

1. Collect a labelled local cohort (canonical units, definitions in
   `backend/app/ml/labels.py`); minimums: 200 rows, ≥50 positives, ≥50
   negatives. No synthetic rows.
2. Write a sidecar manifest JSON: `cohort_id`, `source`, `label_definition`,
   `synthetic_rows: 0`, `consent/ethics`, `collected_at`,
   `feature_schema_sha256`.
3. Fit (dry run first, then `--write --manifest`):

   `python -m app.ml.training.recalibrate --task anemia --csv cohort.csv --label-col label --manifest manifest.json --write`

   Metrics are cross-fitted (grouped by `--group-col` when supplied) or
   held-out; the map is a monotone Platt family member and never touches
   `model.joblib`.
4. Record the cohort id in the head's model-card `acceptance` block before
   promoting the head out of shadow.

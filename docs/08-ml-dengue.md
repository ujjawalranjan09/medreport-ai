# 08 — Dengue ML Module

> **DengueNet v5 is superseded by DengueNet v5.1** (`MODEL_VERSION = "DengueNet v5.1"`
> in `dengue_model.py`). The v5-era findings below (label-derived serology in DS1,
> the hard-coded `cv_auc_mean: 0.9941`) are kept as history: they are exactly what
> v5.1 removed. The measured replacement numbers live in **§4 Validation** of this
> page and in [docs/paper/results.md](paper/results.md).

Covers:

- `backend/app/ml/data_loader.py` — cohort loading, participant stamping, ratio engineering
- `backend/app/ml/dengue_model.py` — DengueNet v5.1 (registered in the ML registry as
  key `dengue`, see [10-disease-service.md](10-disease-service.md))

---

## 1. Cohorts and files

Data lives in `backend/app/ml/data/`.

| Constant | File | Cohort key | Rows kept (per `model_info.cohorts`) |
|---|---|---|---|
| `DS1_PATH` | `dengue_hematological_2086.csv` | `jamalpur_cbc_2086` | 1,523 |
| `DS2_PATH` | `dengue_clinical_1523.csv` | `munshiganj_triage_1523` | 1,018 |
| `DS3_PATH` | `external_dengue_1000_serology.csv` | `serology_cbc_1000` | 1,000 |
| `DS4_PATH` | `external_dengue_301_cbc.csv` | `hospital_differentials_301` | 301 |
| `TEST_DS_PATH` | `dengue_hematology_1329_bd.csv` | (held-out hospital test set) | 1,329 |

The four real cohorts combine to **3,842 reported training rows**
(`n_samples` in `model_info`, `synthetic_rows_in_training: 0`).

### Participant stamping (`_stamp`)

Every loader now stamps two columns onto each frame:

- `cohort` — the cohort key above;
- `participant` — `"{cohort}:{id}"`, where the id is the cohort's own identifier
  column (`Id` for DS2, `Serial` for DS4) or the row index when the CSV publishes
  no stable id (DS1, DS3 — read as one measurement per participant, matching their
  collection protocol).

These keys are the group labels for participant-level cross-validation (§4). The
key is cohort-scoped because no identifier in these files is stable across cohorts.

## 2. Feature schema (21)

Fourteen base features:

`Platelet Count`, `Hematocrit`, `WBC Count`, `Hemoglobin`, `Neutrophil Pct`,
`Lymphocyte Pct`, `NS1 Antigen`, `Dengue IgM`, `SGPT`, `SGOT`,
`Blood Urea Nitrogen`, `Serum Bilirubin`, `MPV`, `PDW`.

Seven engineered ratios (`compute_clinical_ratios`, arithmetic shared with the
lab-panel heads via `app.ml.features.clinical_ratios.compute_ratios`):

| Name | Formula | Intent |
|---|---|---|
| `PLI` | `HCT / PLT × 100` | plasma leakage |
| `NLR` | `Neutrophil % / Lymphocyte %` | immune stress |
| `TLP` | `PLT × WBC / 1e6` | thrombocytopenia–leukopenia |
| `SII` | `PLT × Neutrophil % / Lymphocyte %` | systemic immune-inflammation |
| `De_Ritis_Ratio` | `SGOT / SGPT` | hepatic necrosis |
| `PCT` | `PLT × MPV / 10,000` | plateletcrit |
| `LHI` | `HCT × 1000 / WBC` | leukopenia–hematocrit |

Every divisor gets `+1e-5` to avoid division by zero. A ratio already present in
the input is kept, so a caller that measured it is never overwritten.

`FEATURE_DEFAULTS` holds the documented missing-value defaults used both at load
time (unmeasured analytes) and at inference (gaps in the feature vector).

## 3. Loaders

| Function | Purpose |
|---|---|
| `compute_clinical_ratios(df)` | Adds the seven ratio columns, leaving precomputed ones untouched |
| `load_combined_dataset(include_synthetic=False, synthetic_n=400, return_groups=False)` | Concatenates the four real cohorts; returns `(X, y)`, or `(X, y, participants, cohorts)` when `return_groups=True` |
| `load_held_out_hospital_test(include_serology=True)` | Returns the 1,329-patient BD hospital cohort for evaluation |
| `_generate_synthetic_severe(n)` | Severe-dengue-shaped rows kept **only** as a stress test that the model does not collapse on an extreme panel |

`include_synthetic` defaults to `False`: counting generator rows as training data
would score the generator, not the model. `train()` calls
`load_combined_dataset(return_groups=True)` and reports no synthetic rows.

### Label-derived columns in DS1 — the v5 leak, fixed in v5.1

The v5-era `_load_dataset1()` did **not** contain real serology or liver values; it
fabricated them from the ground-truth label:

```python
# v5 code, removed in v5.1
is_pos = (df["Result"].str.lower() == "positive").astype(int)
out["NS1 Antigen"] = (rng.random(len(df)) < (is_pos * 0.70 + 0.05))
out["Dengue IgM"]  = (rng.random(len(df)) < (is_pos * 0.55 + 0.03))
out["SGPT"] = rng.uniform(7, 45, len(df)) * (1 + is_pos * 0.8)
out["SGOT"] = rng.uniform(10, 40, len(df)) * (1 + is_pos * 1.4)
```

`NS1 Antigen` and `Dengue IgM` are inputs the full-panel expert consumes, so the
v5 score on this cohort was partly a read-out of the answer key. Today
`_load_dataset1()` reads only its eight measured analytes and sets `NS1 Antigen`,
`Dengue IgM`, `SGPT`, `SGOT`, `Blood Urea Nitrogen` and `Serum Bilirubin` to the
documented `FEATURE_DEFAULTS`, exactly like the other cohorts' unmeasured columns.

Why it mattered (measured, §4): with the fabricated columns gone, the
leave-cohort-out AUROC for `jamalpur_cbc_2086` collapses to **0.5216** — the CBC-only
cohort is genuinely hard to transfer to, and the pre-v5.1 combined-set scores were
inflated by the leak.

## 4. Validation (v5.1 — measured, not asserted)

`train()` writes **no constants** into `model_info` any more. `cv_auc_mean` and the
surrounding metrics are produced by two routines in `dengue_model.py`:

- `_grouped_cv(X, y, participants, threshold, n_splits=5)` — `StratifiedGroupKFold`
  on the `participant` key. The previous split ignored that these cohorts repeat
  patients, so the stored AUC was measured on rows the model had already seen (in
  another fold) from the same person.
- `_leave_cohort_out(X, y, cohorts, threshold)` — train on three cohorts, score the
  fourth: what the model does on a new hospital.
- `_calibration_slope(y, oof)` — slope of the logit calibration line on the pooled
  out-of-fold probabilities; 1.0 means the displayed percentages are honest, a
  slope well under 1 says the ensemble is overconfident.

Recorded in `model_info` (cohorts above are the four real ones; 3,842 rows, 0
synthetic):

| Expert | Features | Threshold | AUROC | PR-AUC | Sens | Spec | Calib. slope |
|---|---|---|---|---|---|---|---|
| A — full panel | 21 | 0.38 | 0.9354 ± 0.0072 | 0.9611 | 0.978 | 0.730 | 1.010 |
| B — CBC-only | 19 | 0.27 | 0.9338 ± 0.0066 | — | 0.985 | 0.698 | 0.992 |

(Full per-fold detail lives under `cv_full` / `cv_cbc` in `model_info`; the summary
is regenerated into [docs/paper/results.md](paper/results.md).)

`cv_auc_mean` is now **0.9354 (measured)**; the 0.9941 a reader used to see here was
a hard-coded literal from v5.

Leave-one-cohort-out, full panel (threshold 0.38):

| Held-out cohort | AUROC | Sens | Spec |
|---|---|---|---|
| `hospital_differentials_301` | 0.9185 | 0.899 | 0.777 |
| `jamalpur_cbc_2086` | 0.5216 | 0.520 | 0.520 |
| `munshiganj_triage_1523` | 0.9922 | 0.750 | 0.991 |
| `serology_cbc_1000` | 0.9999 | 1.000 | 0.784 |

How to read that table honestly:

- `jamalpur_cbc_2086` at 0.5216 is the post-fix measurement of the CBC-only Jamalpur
  cohort; before the leak was removed it was not distinguishable from strong
  performance. A model transferred to that cohort from the other three is at
  near-chance discrimination.
- `serology_cbc_1000` at 0.9999 is **not external validation**: in that cohort
  NS1/IgM are both model features and part of how the label was defined, so the
  number measures agreement with the serology result, not generalisation.
- The remaining folds train/test split rows that share patients without a cohort
  id, which is why grouping is on the `participant` key (§1), not plain stratified CV.

## 5. DengueNet v5.1 model

`DengueClassifier` in `dengue_model.py`; singleton `dengue_classifier`; the registry
resolves `dengue` through `DengueNetAdapter` in `app/ml/adapters.py`.

### Architecture

Dual-expert routing, each expert a **calibrated soft-voting penta-ensemble**:

| Member | Key parameters |
|---|---|
| XGBoost | 200 trees, depth 5, lr 0.04, `scale_pos_weight` |
| LightGBM | 180 trees, depth 6, 31 leaves, lr 0.04, `scale_pos_weight` |
| CatBoost | 200 iterations, depth 6, lr 0.04 |
| Random Forest | 150 trees, depth 8, `class_weight="balanced"` |
| Gradient Boosting | 140 trees, depth 4, lr 0.04 |

Voting weights `[3, 3, 3, 1, 1]`. The whole ensemble is wrapped in
`CalibratedClassifierCV(method="sigmoid", cv=3)` (Platt scaling).

| Expert | Inputs | Threshold | When active |
|---|---|---|---|
| A — Full Workup | 21 features | `threshold_full = 0.38` | `NS1 Antigen` or `Dengue IgM` present in the input dict |
| B — Rapid CBC Triage | 19 features (serology dropped) | `threshold_cbc = 0.27` | otherwise |

Thresholds are stored in the cache and restored on load. They are deliberately
below 0.5 to favour sensitivity.

### Training

```python
X_full, y, participants, cohorts = load_combined_dataset(return_groups=True)
X_cbc = X_full[:, cbc_indices]
scale_pos = n_negative / max(n_positive, 1)
# then: fit both experts, run _grouped_cv + _leave_cohort_out, cache model_info
```

Expert A is fitted on all 21 features, Expert B on the 19 CBC columns. Both are
fitted, then a `CalibratedClassifierCV` is fitted on the same data — note this is
still *in-sample* calibration, since the ensemble was already fitted on the full
set, so the calibrator's internal 3-fold split sees training rows the ensemble has
memorised. (The `cv_full.calibration_slope` in §4 is measured on out-of-fold
predictions and is the number to quote.)

SHAP: `TreeExplainer` on the fitted XGBoost member of Expert A.

Training is **deferred**: `DengueClassifier()` no longer fits at import.
`ensure_ready()` — called by `predict()`, `get_model_info()` and the registry
adapter's `load()` — loads the cache or trains on a miss. `ML_EAGER_TRAIN=true`
opts back into warm-up at startup.

### Cache

`dengue_model_cache.pkl`, invalidated by the `MODEL_VERSION` string
(`"DengueNet v5.1"`): a v5-era cache fails the version check and is rebuilt rather
than reused, which is what forces the leak-removed data and the measured
`model_info` through after this change. The superseded v5 artifact is preserved as
`dengue_model_cache.v5-leaky.pkl`. Still no data-signature invalidation (unlike
malaria): replacing a CSV with the same version string does not force a retrain —
bump `MODEL_VERSION` when data changes.

Cache contents: `model_full`, `model_cbc`, `explainer`, `model_info`,
`threshold_full`, `threshold_cbc`, `version`.

### Inference — `predict(lab_dict, explain=True)`

1. `_enrich_lab_dict` adds missing ratios from raw values.
2. `has_serology = "NS1 Antigen" in lab_dict or "Dengue IgM" in lab_dict`.
3. Build the feature vector for the active expert, filling gaps with
   `DENGUE_DEFAULTS`.
4. `_check_panic_rules` evaluates five rules, taking the highest forced grade.
5. `predict_proba`; `ml_positive = prob_positive >= threshold`.
6. Grade logic:

```python
if ml_positive == 0 and forced_grade is None:
    grade, confidence = 0, max(proba)
else:
    grade = forced_grade if forced_grade is not None else _grade_from_biomarkers(lab_dict)
    confidence = max(proba) if forced_grade is None else 1.0
```

7. SHAP only when `explain` **and** serology is present (i.e. Expert A only).

### `_grade_from_biomarkers` fallback

| Condition | Grade |
|---|---|
| `PLT < 20,000 or HCT > 54 or SGOT > 500` | 3 |
| `PLT < 50,000 or HCT > 48` | 2 |
| otherwise | 1 |

### Panic rules (`DENGUE_PANIC_RULES`)

| Condition | Message | Forced grade |
|---|---|---|
| `PLT < 20,000` | Severe dengue / DSS risk | 3 |
| `HCT > 54` | Severe plasma leakage | 3 |
| `SGOT > 1,000` | Dengue hepatitis | 3 |
| `PLT < 50,000 and HCT > 48` | Warning signs confirmed | 2 |
| `NS1 positive and PLT < 100,000` | Active viraemia + thrombocytopenia | 2 |

Rules read the original `lab_dict`, not the defaults-filled vector, so a missing
value cannot trigger a rule.

### Output payload

```json
{
  "disease": "Dengue Fever",
  "predicted_grade": 0..3,
  "severity_label": "No Dengue | ... Without Warning Signs | ... With Warning Signs | Severe Dengue / DSS",
  "severity_color": "green|yellow|orange|red",
  "confidence": 0..100,
  "class_probabilities": {"No Dengue": 62.0, "Dengue Without Warning Signs": 0.0, "Dengue With Warning Signs": 38.0, "Severe Dengue / DSS": 0.0},
  "class_probabilities_note": "Two-part output: ...",
  "shap_explanations": [{"feature", "value", "shap_value", "direction"}],
  "is_positive": bool,
  "needs_urgent_care": grade >= 2,
  "panic_alerts": ["..."],
  "active_expert": "Expert A (Full-Panel Workup) | Expert B (Rapid CBC Triage)",
  "clinical_ratios": {"PLI": ..., "NLR": ..., "TLP": ..., "SII": ..., "De_Ritis_Ratio": ..., "PCT": ..., "LHI": ...},
  "extracted_biomarkers": {only keys actually supplied},
  "model_info": {...}
}
```

`class_probabilities` is a **two-part output** (v5.1): the positive/negative split
is the calibrated model probability, and the entire positive mass is placed on the
WHO sub-grade the *measured panel* would be read at (`forced_grade` if a panic rule
fired, else `_grade_from_biomarkers`). Sub-grade probabilities are therefore not
learned quantities — the payload carries `class_probabilities_note` saying so.
Below the decision threshold the mass on the graded labels is still positive
probability: a negative call is a cut, not an observed absence. The values sum to
100 (the remaining graded labels stay at 0.0).

### `predict_batch(X, threshold=None, is_cbc_only=False)`

Used by benchmark scripts. For `is_cbc_only=True`, slices 21-column input down to
the 19 CBC columns when necessary.

## 6. Known limitations

1. `jamalpur_cbc_2086` at leave-cohort-out AUROC 0.5216: transferred to that
   CBC-only cohort, the model barely discriminates. The strong combined-set CV is
   not that cohort's performance.
2. The `serology_cbc_1000` score (0.9999) reflects feature/label overlap and must
   not be quoted as external validation.
3. Calibration is fitted in-sample on top of an already-fitted ensemble (§5); only
   the out-of-fold slopes (1.010 / 0.992) are honest measurements.
4. No data-signature invalidation; replacing a CSV does not force a retrain —
   `MODEL_VERSION` must be bumped.
5. DS1/DS3 participant keys are row indices (one-measurement-per-participant
   assumption), so within-cohort duplicate patients would not be grouped.
6. SHAP is unavailable for Expert B, which is the common path when no serology is
   reported.
7. `confidence` is `max(proba)` for the "no disease" branch, which measures
   certainty of the negative class rather than certainty of the grade.
8. Cache is not compressed and contains five tree ensembles per expert.

## 7. Related documents

- Malaria counterpart: [09-ml-malaria.md](09-ml-malaria.md)
- Registry-driven service around it: [10-disease-service.md](10-disease-service.md)
- Regenerated result tables: [docs/paper/results.md](paper/results.md)
- Benchmark scripts: [13-testing-and-tooling.md](13-testing-and-tooling.md)

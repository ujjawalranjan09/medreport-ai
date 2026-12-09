# 09 — Malaria ML Module

> **MalariaNet v2.2 is now one registry model among ten.** It is registered under
> key `malaria` (`app/ml/registry.py`) and reaches the shared result schema through
> `MalariaNetAdapter` in `app/ml/adapters.py` — see
> [10-disease-service.md](10-disease-service.md) for the envelope. It is also
> **lazy**: importing `app.ml.malaria_model` loads nothing and trains nothing;
> weights and metrics only exist after `ensure_ready()` runs (first `predict`,
> `predict_batch` or `get_model_info`). The validation content below is unchanged
> and matches `docs/paper/results.md`.

Covers:

- `backend/app/ml/malaria_data_loader.py` — six real cohorts, harmonisation, plausibility clipping
- `backend/app/ml/malaria_model.py` — MalariaNet v2.2 (registry key `malaria`)

---

## 1. Design intent

Malaria is modelled as a **CBC-first screen plus a severity stage**:

1. **Detection** uses only routine haematology — no parasite result — so the model
   can flag malaria before RDT/microscopy is reported.
2. **Severity** uses the detection features plus parasite index, bilirubin,
   creatinine, BUN and SGPT.
3. Any explicit RDT/microscopy result overrides the screen in **both**
   directions.

Deliberate exclusion: `Malaria Parasite` is kept **out** of `DETECTION_FEATURES`
to prevent label leakage from the diagnostic test.

---

## 2. Cohorts

Data lives in `backend/app/ml/data/malaria/`.

| Key | File | Role | n |
|---|---|---|---|
| `bangladesh` | `bangladesh_malaria_2191.csv` | detection training | 2,191 |
| `ghana` | `ghana_bmc_hematology.xlsx` | detection + severity training | — |
| `burkina_faso` | `burkina_faso_vector_borne_300.csv` | external | 300 |
| `hong_kong` | `hongkong_malaria_70.xlsx` | external | 70 |
| `ghana_ashanti` | `ghana_ashanti_external.xlsx` | external | — |
| `mumbai` | `mumbai_malaria_1235.xlsx` | external | 1,235 |

```python
DETECTION_TRAINING_SOURCES = ("bangladesh", "ghana")
SEVERITY_TRAINING_SOURCES   = ("ghana",)
EXTERNAL_SOURCES            = ("burkina_faso", "hong_kong", "ghana_ashanti", "mumbai")
```

The four external cohorts are **never used for fitting**; they are evaluated
after training and their metrics are stored in the cache. Hong Kong is licensed
CC BY-NC 3.0, which restricts commercial use of that cohort (and of a model whose
evaluation depends on it) — see `data/malaria/README.md`.

---

## 3. Feature schema

### Detection (6 features)

`Hemoglobin`, `WBC Count`, `Platelet Count`, `Neutrophil Pct`,
`Lymphocyte Pct`, `Hematocrit`

### Severity (11 features)

Detection features plus `Parasite Index`, `Serum Bilirubin`, `Serum Creatinine`,
`Blood Urea Nitrogen`, `SGPT`.

### Reported schema (10 features)

`malaria_model.MALARIA_FEATURES` is a backward-compatible list
(`Malaria Parasite`, `Parasite Index`, `Hemoglobin`, `Platelet Count`,
`Serum Bilirubin`, `Serum Creatinine`, `Blood Urea Nitrogen`, `WBC Count`,
`Fasting Blood Sugar`, `SGPT`) exposed through `model_info` and the API. It is
**not** the training schema; it is what the UI and older callers expect.

### Reference values and plausibility

`FEATURE_DEFAULTS` holds clinically neutral reference fills (Hb 13.5, WBC 7,500,
PLT 250,000, etc.).

`_RANGES` bounds each feature; values outside the range are treated as
unit-mangled and clipped/rejected by `_clip_features`. Examples: Hb 2–22 g/dL,
WBC 200–80,000, platelets 5,000–1,500,000, parasite index 0–60 %, creatinine
0.1–20 mg/dL.

`_numeric()` parses comma decimals and strips stray text before coercion.

---

## 4. Missing-value policy

This is the most important behavioural change in v2.2.

- Loaders accept `keep_missing=True`; `train()` uses it, so unmeasured labs stay
  `NaN` through harmonisation.
- `_build_feature_vector` keeps `NaN` rather than substituting defaults.
- Each estimator is wrapped in a `Pipeline` whose first step is
  `ReferenceImputer` — fills `NaN` with the documented reference value *inside*
  the model, so training and inference apply the same transformation.
- Every prediction returns `input_completeness` with `measured`, `missing`,
  `n_measured`, `n_features`.
- `reduced_cbc = len(missing) >= 3`, surfaced as a flag and in the UI.

`ReferenceImputer` exists because scikit-learn 1.9 rejects a multi-value constant
`SimpleImputer.fill_value`. It is a small `BaseEstimator`/`TransformerMixin` with
`fit`/`transform`, `fill_values`, and an optional indicator.

Rejected alternatives (measured, then reverted):

| Approach | Result |
|---|---|
| Train-median imputation | Mumbai specificity 0.72 → 0.31 |
| Per-feature missingness indicators | Mumbai specificity → 0.40, unseen "3 missing" pattern |
| Covariate-shift importance weighting | no material AUC change |

---

## 5. Training

```python
X_detect, y_detect, detect_counts = load_detection_dataset(keep_missing=True)
X_sev,    y_sev,    sev_counts    = load_severity_dataset(keep_missing=True)
```

- If loading fails or yields a single class, `_synthetic_fallback()` is used and
  the source counts record `"synthetic"`.
- Severity labels are stored as 1/3; the binary estimator is trained on
  `y_sev == 3`.
- Each stage goes through `_fit_stage`, which fits a stratified hold-out, computes
  metrics, and returns `(model, explainer, preprocessor, metrics)`.

### Ensembles

| Stage | Members |
|---|---|
| Detection | Logistic Regression + ExtraTrees + XGBoost (soft voting) |
| Severity | XGBoost + Random Forest + Gradient Boosting (soft voting) |

Both use the same `ReferenceImputer` preprocessing.

### Cache

`malaria_model_cache.pkl`, `compress=3` (~6.9 MB).

Invalidation: `MODEL_VERSION` mismatch **or** `data_signature()` mismatch.
`data_signature()` hashes the source files, so adding or replacing a CSV forces a
retrain.

---

## 6. Thresholds and state machine

```python
DETECTION_THRESHOLD  = 0.50
SCREENING_THRESHOLD  = 0.45
SEVERITY_THRESHOLD   = 0.50
WARNING_PLATELET_THRESHOLD = 100_000
```

`screening_state(probability, explicit_positive, explicit_negative)`:

| Condition | State |
|---|---|
| explicit positive | `positive` |
| explicit negative | `negative` |
| `p >= 0.50` | `positive` |
| `0.45 <= p < 0.50` | `equivocal` |
| `p < 0.45` | `negative` |

Only `positive` counts as detected. `equivocal` produces a flag asking for RDT or
microscopy confirmation and is not treated as a confident negative.

---

## 7. `predict(lab_dict, species_hint=None, explain=True)`

1. Build the detection vector (NaN-preserving).
2. Parse `Malaria Parasite`: `>= 1.0` → explicit positive, `== 0.0` → explicit
   negative.
3. Detection probability from the ensemble (0.0 if the model is unavailable).
4. `state` → `detected`, `screening_equivocal`.
5. `_who_severe_flags` evaluates WHO lab criteria:

| Criterion | Threshold |
|---|---|
| Severe anemia | Hb < 7 g/dL |
| Severe thrombocytopenia | platelets < 50,000/µL |
| Jaundice | bilirubin > 3 mg/dL |
| AKI | creatinine > 3 mg/dL |
| Hyperparasitemia | parasite index > 5 % |
| Hypoglycemia | glucose < 40 mg/dL |

Any flag sets `severe_override`.

6. If detected:
   - severity probability from the severity ensemble,
   - `>= 0.50` → grade 3, else grade 1,
   - platelets < 100,000 → promote grade 1 to 2 (`warning_promotion`),
   - `severe_override` → grade 3, confidence ≥ 0.95.
7. SHAP: severity explainer for grade 3, detection explainer otherwise.
8. An explicit positive with grade 0 is raised to grade 1 with confidence ≥ 0.5.

### Output

Registry consumers no longer read this dict directly. `registry.get_model("malaria")`
returns the **`MalariaNetAdapter` block**:

```json
{
  "status": "ok", "triage_level": "routine|soon|urgent",
  "probability": <detection probability, 0-1>,
  "predicted_class": "<WHO grade 0..3>", "predicted_class_label": "<severity_label>",
  "class_probabilities": {...},
  "shap": [...], "alerts": [...who_severe_criteria_met + clinical_flags...],
  "coverage": 0..1, "missing_required": [...],
  "screening_state": "positive|equivocal|negative", "screening_equivocal": bool,
  "input_completeness": {...}, "model_card_url": "/ml/cards/malaria",
  "disclaimer": "...", "legacy": { <the pre-registry payload below> }
}
```

If the panel has no haematology at all, the block is the abstention shape from
`base.py` (`status: "insufficient_data"`, no probability) — see
[10-disease-service.md](10-disease-service.md).

The dict below is the untouched pre-registry payload, now nested under `legacy`.
The `stage`/`active_model` keys exist **here only** — they are not keys of
`get_model_info()`:

```json
{
  "disease": "Malaria",
  "predicted_grade": 0..3,
  "severity_label": "No Malaria | Uncomplicated Malaria | Malaria With Warning Signs | Severe Malaria",
  "severity_color": "green|yellow|orange|red",
  "confidence": 0..100,
  "detection_probability": 0..100,
  "class_probabilities": {...},
  "who_severe_criteria_met": ["..."],
  "clinical_flags": ["..."],
  "shap_explanations": [{"feature","value","shap_value","direction"}],
  "species_context": "falciparum/vivax description or null",
  "is_positive": bool,
  "screening_state": "positive|equivocal|negative",
  "screening_equivocal": bool,
  "reduced_cbc": bool,
  "input_completeness": {"measured": [...], "missing": [...], "n_measured": 6, "n_features": 6},
  "needs_urgent_care": grade >= 3,
  "warning_signs": grade == 2,
  "explicit_test_positive": bool,
  "explicit_test_negative": bool,
  "stage": "two-stage CBC + severity ensemble",
  "active_model": "MalariaNet v2.2",
  "model_info": {...}
}
```

`class_probabilities` is a presentation mapping, not a calibrated distribution:
grade 2 is derived by moving all of grade 1's mass, and the four values need not
sum to 100.

### `get_model_info()`

Because loading is lazy, `get_model_info()` calls `ensure_ready()` first — it
returns `{}`-until-trained metadata only after a successful cache load or
`train()`. The dict it returns now has these keys (not `stage` / `active_model`):

```
version, model_type (per stage), n_features_detection, n_features_severity,
detection_features, severity_features, n_detection_samples, n_severity_samples,
detection_sources, severity_sources, data_source,
detection_threshold (0.50), screening_threshold (0.45), severity_threshold (0.50),
missing_value_policy, external_validation_summary (n / roc_auc / sens / spec / brier
per cohort), calibration (holdout brier, ece, slope, intercept + a note that
per-cohort Platt refits are upper bounds)
```

---

## 8. Measured performance (v2.2)

Stored in `metrics` and `backend/app/ml/malaria_training_report.json`.

### Internal stratification hold-out

| Stage | AUC | Sensitivity | Specificity | Brier | ECE | Slope |
|---|---|---|---|---|---|---|
| Detection | 0.8361 | 0.7565 | 0.7571 | 0.1652 | 0.0244 | 1.13 |
| Severity | 0.9421 | 0.8571 | 0.9220 | 0.0874 | — | — |

Detection is well calibrated *in-distribution* (ECE 0.024), which is why no global
recalibrator was adopted.

### External detection at threshold 0.50

| Cohort | AUC | Sens | Spec |
|---|---|---|---|
| Mumbai | 0.8693 | 0.8893 | 0.7211 |
| Ashanti | 0.6902 | 0.5914 | 0.6973 |
| Burkina Faso | 0.6365 | 0.4292 | 0.6923 |
| Hong Kong | — | 0.9412 | — |

### External at the 0.45 equivocal band

| Cohort | Sens | Spec |
|---|---|---|
| Mumbai | 0.9426 | 0.5933 |
| Ashanti | 0.6452 | 0.6319 |
| Burkina Faso | 0.4558 | 0.6538 |
| Hong Kong | 0.9706 | — |

### External severity

AUC 0.8656 · sens 0.6667 · spec 0.9032 · n = 68 with 6 severe cases.

### Calibration under shift

| Cohort | Brier | ECE | Slope |
|---|---|---|---|
| Mumbai | 0.188 | 0.262 | 2.36 |
| Ashanti | 0.201 | 0.247 | 0.64 |
| Burkina Faso | 0.359 | 0.466 | 0.39 |
| Hong Kong | 0.112 | 0.323 | — |

Interpretation: the model is calibrated on the training population and
**mis-calibrated on external cohorts**, with slopes far from 1. Per-cohort Platt
refits (`platt_recalibrated`, `predictive_values_at_0.50/0.45`) are reported as
local upper bounds, not deployable performance, because they are fitted on the
same cohort they are scored on.

Domain adaptation (covariate-shift importance weighting) was measured and not
adopted: Ashanti 0.686 → 0.687, Burkina 0.637 → 0.638, Mumbai 0.869 → 0.868.

---

## 9. Operational notes

- `train_malaria.py` is the reproducible CLI:

  ```bash
  cd backend && PYTHONPATH=. python -m app.ml.train_malaria
  ```

  It writes `malaria_training_report.json` with environment, seed, data
  signature and all metrics. It does not modify the cache unless training
  succeeds.

- Model version is part of the cache key; bump `MODEL_VERSION` after changing
  features or preprocessing.
- Importing `malaria_model` no longer loads or trains: the module-level singleton
  `malaria_classifier = MalariaClassifier()` defers `_load_or_train()` to the first
  `ensure_ready()` (from `predict`, `predict_batch` or `get_model_info`), and the
  registry resolves the module lazily too. A cold cache makes the **first scored
  request** slow, not every API import; `ML_EAGER_TRAIN=true` restores warm-up.

## 10. Limitations

1. Asia/Africa cohort shift is large; specificity on Burkina Faso is ~0.69 and
   sensitivity ~0.43 at 0.50.
2. Severity external sample is tiny (6 severe cases); confidence intervals are
   wide and not currently computed.
3. No co-endemic negative controls (dengue, typhoid, healthy febrile) are in the
   external cohorts, so specificity is measured against malaria-tested
   populations, not against all febrile illness.
4. The Hong Kong cohort is non-commercial.
5. No prospective validation.
6. `class_probabilities` is a presentation heuristic.

## 11. Related documents

- Dengue counterpart: [08-ml-dengue.md](08-ml-dengue.md)
- Facade that combines both: [10-disease-service.md](10-disease-service.md)
- Training data licensing: `backend/app/ml/data/malaria/README.md`

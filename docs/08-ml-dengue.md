# 08 — Dengue ML Module

Covers:

- `backend/app/ml/data_loader.py` — cohort loading, harmonisation, ratio engineering
- `backend/app/ml/dengue_model.py` — DengueNet v5

---

## 1. Cohorts and files

Data lives in `backend/app/ml/data/`.

| Constant | File | Role |
|---|---|---|
| `DS1_PATH` | `dengue_hematological_2086.csv` | CBC haematology cohort |
| `DS2_PATH` | `dengue_clinical_1523.csv` | clinical cohort |
| `DS3_PATH` | `external_dengue_1000_serology.csv` | serology cohort |
| `DS4_PATH` | `external_dengue_301_cbc.csv` | external CBC cohort |
| `TEST_DS_PATH` | `dengue_hematology_1329_bd.csv` | held-out hospital test set |

## 2. Feature schema (21)

Fourteen base features:

`Platelet Count`, `Hematocrit`, `WBC Count`, `Hemoglobin`, `Neutrophil Pct`,
`Lymphocyte Pct`, `NS1 Antigen`, `Dengue IgM`, `SGPT`, `SGOT`,
`Blood Urea Nitrogen`, `Serum Bilirubin`, `MPV`, `PDW`.

Seven engineered ratios (`compute_clinical_ratios`):

| Name | Formula | Intent |
|---|---|---|
| `PLI` | `HCT / PLT × 100` | plasma leakage |
| `NLR` | `Neutrophil % / Lymphocyte %` | immune stress |
| `TLP` | `PLT × WBC / 1e6` | thrombocytopenia–leukopenia |
| `SII` | `PLT × Neutrophil % / Lymphocyte %` | systemic immune-inflammation |
| `De_Ritis_Ratio` | `SGOT / SGPT` | hepatic necrosis |
| `PCT` | `PLT × MPV / 10,000` | plateletcrit |
| `LHI` | `HCT × 1000 / WBC` | leukopenia–hematocrit |

Every divisor gets `+1e-5` to avoid division by zero. Missing optional columns
(`SGOT`, `SGPT`, `MPV`) are filled with `FEATURE_DEFAULTS` before the ratio is
computed.

`FEATURE_DEFAULTS` also holds population-normal defaults used at inference for
any missing feature.

## 3. Loaders

| Function | Purpose |
|---|---|
| `compute_clinical_ratios(df)` | Adds the seven ratio columns in place |
| `load_combined_dataset(include_synthetic=True, synthetic_n=400)` | Concatenates the four cohorts (+ optional synthetic severe cases), returns `(X, y)` |
| `load_held_out_hospital_test(include_serology=True)` | Returns features + labels + serology mask for evaluation |
| `_generate_synthetic_severe(n)` | Generates severe-dengue-shaped rows |

### ⚠ Data-integrity finding: label-derived columns in DS1

`_load_dataset1()` does **not** contain real serology or liver values. It
fabricates them from the ground-truth label:

```python
is_pos = (df["Result"].str.lower() == "positive").astype(int)
out["NS1 Antigen"] = (rng.random(len(df)) < (is_pos * 0.70 + 0.05))
out["Dengue IgM"]  = (rng.random(len(df)) < (is_pos * 0.55 + 0.03))
out["SGPT"] = rng.uniform(7, 45, len(df)) * (1 + is_pos * 0.8)
out["SGOT"] = rng.uniform(10, 40, len(df)) * (1 + is_pos * 1.4)
```

`NS1 Antigen` is positive for ~75 % of true positives and ~5 % of negatives. Any
model trained on this cohort learns the label from a column generated from the
label. The same applies to `Dengue IgM`, and to a lesser extent to AST/ALT.

Practical consequence: reported performance on the combined training set is
optimistic, and the "serology present" routing will look far better than it will
on real reports. The held-out `TEST_DS_PATH` cohort is the only honest signal.

### ⚠ Hard-coded metric

`DengueClassifier.train()` writes:

```python
"cv_auc_mean": 0.9941,
```

This is a literal, not a measured value. Do not quote it as a cross-validation
result without recomputing.

## 4. DengueNet v5 model

`DengueClassifier` in `dengue_model.py`; singleton `dengue_classifier`.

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
X_full, y = load_combined_dataset(include_synthetic=True, synthetic_n=400)
X_cbc = X_full[:, cbc_indices]
scale_pos = n_negative / max(n_positive, 1)
```

Expert A is fitted on all 21 features, Expert B on the 19 CBC columns. Both are
fitted, then a `CalibratedClassifierCV` is fitted on the same data — note this is
*in-sample* calibration, since the ensemble was already fitted on the full set,
so the calibrator's internal 3-fold split sees training rows the ensemble has
memorised.

SHAP: `TreeExplainer` on the fitted XGBoost member of Expert A.

Cache: `dengue_model_cache.pkl`, invalidated only by the `"DengueNet v5"` version
string (no data signature, unlike malaria).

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
  "class_probabilities": {"No Dengue": 62.0, "Dengue Without Warning Signs": 19.0, "Dengue With Warning Signs": 0.0, "Severe Dengue / DSS": 0.0},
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

`class_probabilities` is a presentation helper, not a full distribution: grade 1
gets half the positive mass, grades 2/3 start at 0 and are overwritten with the
confidence when that grade is predicted. It will not sum to 100.

### `predict_batch(X, threshold=None, is_cbc_only=False)`

Used by benchmark scripts. For `is_cbc_only=True`, slices 21-column input down to
the 19 CBC columns when necessary.

### Cache contents

`model_full`, `model_cbc`, `explainer`, `model_info`, `threshold_full`,
`threshold_cbc`, `version`.

## 5. Known limitations

1. Label-derived serology/liver columns in DS1 inflate measured performance.
2. `cv_auc_mean` is hard-coded.
3. Calibration is fitted in-sample on top of an already-fitted ensemble.
4. No data-signature invalidation; replacing a CSV does not force a retrain.
5. SHAP is unavailable for Expert B, which is the common path when no serology is
   reported.
6. `confidence` is `max(proba)` for the "no disease" branch, which measures
   certainty of the negative class rather than certainty of the grade.
7. Cache is not compressed and contains five tree ensembles per expert.

## 6. Related documents

- Malaria counterpart: [09-ml-malaria.md](09-ml-malaria.md)
- Combined inference facade: [10-disease-service.md](10-disease-service.md)
- Benchmark scripts: [13-testing-and-tooling.md](13-testing-and-tooling.md)

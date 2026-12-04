# 10 — Disease Inference Service

`backend/app/ml/disease_ml_service.py`
Singleton: `disease_ml_service` (alias of `dengue_service`)

---

## 1. Purpose

One entry point that runs **both** disease models on the same NER extraction and
returns a single combined object. The pipeline and the report API depend on this
facade, not on the individual models.

Backwards compatibility matters here: the top-level keys are still "dengue
shaped" (`predicted_grade`, `severity_label`, `confidence`, `shap_explanations`)
because the original single-disease UI and cached payloads read them. Malaria is
added as a `malaria` sub-object plus flattened `malaria_*` keys.

---

## 2. Parameter normalisation

`PARAM_ALIASES` maps OCR/NER variants to canonical model feature names:

| Variant examples | Canonical |
|---|---|
| `Platelets`, `PLT`, `Thrombocytes`, `Total Platelet Count` | `Platelet Count` |
| `HCT`, `PCV`, `Packed Cell Volume` | `Hematocrit` |
| `TLC`, `WBC`, `Total Leukocyte Count` | `WBC Count` |
| `Hb`, `HGB`, `Haemoglobin` | `Hemoglobin` |
| `Neut`, `Neutrophils` | `Neutrophil Pct` |
| `Lymph`, `Lymphocytes` | `Lymphocyte Pct` |
| `NS1`, `Dengue NS1` | `NS1 Antigen` |
| `ALT` | `SGPT` |
| `AST` | `SGOT` |
| `BUN`, `Urea` | `Blood Urea Nitrogen` |
| `Total Bilirubin` | `Serum Bilirubin` |
| `MP Smear`, `Malaria RDT` | `Malaria Parasite` |

`_build_lab_dict(entities)` keeps only `entity_type == "LAB_PARAMETER"` rows with a
non-null `numeric_value`, aliases the name, and coerces to `float`. Later values
for the same canonical name overwrite earlier ones.

---

## 3. `run_inference(entities, extracted_text="", previous_reports=None)`

### Result skeleton

```python
{
  "disease_screened": "Dengue Fever + Malaria",
  "dengue": None,
  "malaria": None,
  "overall_risk": "None Detected",
  "critical_flags": [],
  "platelet_trend": None,
  # malaria flattened keys added when inference succeeds
}
```

### Dengue stage

`_should_run_dengue` always returns `True` (the service screens unconditionally;
the trigger checks only log a reason). It calls
`dengue_classifier.predict(lab_dict, explain=True)`.

On success:

- `result["dengue"] = dengue_result`
- top-level `predicted_grade`, `severity_label`, `confidence`, etc. are copied
  from the dengue result for backwards compatibility
- `overall_risk` from the dengue grade map
- `critical_flags` gets the severity message when grade ≥ 2, plus every
  `panic_alerts` entry
- `platelet_trend` from `previous_reports`

On exception: `dengue` becomes `{"error": ...}` and `overall_risk` becomes
`"Error — inference failed"`.

### Malaria stage

Calls `malaria_classifier.predict(lab_dict, species_hint=...)` where the species
hint is a naive case-insensitive scan of `extracted_text` for `falciparum`,
`vivax`, `malariae`, `ovale`.

Flattened keys:

`malaria_grade`, `malaria_severity_label`, `malaria_confidence`,
`malaria_detection_probability`, `malaria_screening_state`,
`malaria_screening_equivocal`, `malaria_reduced_cbc`,
`malaria_input_completeness`, `malaria_shap_explanations`, `malaria_flags`.

`critical_flags` gets a malaria message when grade ≥ 2 plus each
`who_severe_criteria_met` entry.

### Combined risk

```python
combined_grade = max(dengue_grade, malaria_grade)
```

| Grade | `overall_risk` |
|---|---|
| 0 | `No Dengue or Malaria Detected` |
| 1 | `Low Risk — Dengue or Uncomplicated Malaria` |
| 2 | `Moderate Risk — Warning Signs Present` |
| 3 | `HIGH RISK — Severe Dengue or Severe Malaria` |

⚠ The dengue branch writes `overall_risk` first from its own map, then the
malaria branch overwrites it with the combined map **only if**
`combined_grade > 0`. If both models return grade 0, `overall_risk` remains
`"No Dengue Detected"` — a dengue-only string — rather than the combined
"neither" wording. Cosmetic, but visible in the UI.

### Platelet trend

`_assess_platelet_trend(current, previous_reports)` compares the current platelet
count with the last value in `previous_reports`:

| Drop | Label |
|---|---|
| > 40 % | `RAPID_DECLINE` |
| > 20 % | `DECLINING` |
| < −10 % (i.e. rise > 10 %) | `RECOVERING` |
| otherwise | `STABLE` |

Returns `None` when either side is missing. The pipeline never passes
`previous_reports`, so this field is always `None` in production paths; it is
only useful for direct calls.

---

## 4. Consumption by the pipeline and API

`pipeline_worker` stores the whole object:

```python
gemini_data["disease_ml_results"] = disease_ml_result
```

`GET /reports/{id}` returns it as `dengue_prediction` (combined object) and
`disease_ml_result["malaria"]` as `malaria_prediction`. The UI therefore reads:

- dengue: `dengue_prediction` directly (top-level grade/label/confidence),
- malaria: `malaria_prediction` (the sub-object).

If the cache is missing, the report endpoint recomputes via `run_inference` from
persisted `ClinicalEntity` rows and writes the result back into
`risk_assessment.gemini_insights`.

`get_model_info()` / `get_malaria_model_info()` expose per-model metadata for
diagnostics; there is no HTTP route wired to them in `routers/`.

---

## 5. Failure semantics

| Failure | Effect |
|---|---|
| Dengue model raises | `dengue={"error"}`, overall risk set to error, malaria still runs |
| Malaria model raises | `malaria={"error"}`, dengue result retained |
| Both raise | both sub-objects are error dicts; `overall_risk` is the dengue error string |
| Empty/absent lab values | models run on defaults / NaN-imputed references and report completeness |

`run_inference` itself does not raise for model errors; only a failure before the
try blocks (e.g. malformed entities) would propagate.

---

## 6. Design notes and limits

1. **Unconditional screening** — `_should_run_dengue` is a no-op gate. Every
   report gets both disease scores, which is intentional for a screening demo but
   costs time and produces positives in non-endemic contexts.
2. **Name normalisation is table-driven** — an unlisted OCR variant silently
   becomes a distinct feature name and is ignored by the models.
3. **First value wins in NER, last value wins here.** NER dedupes by name during
   the pipeline merge; `_build_lab_dict` overwrites on duplicate canonical names.
   A report containing the same parameter twice (e.g. before/after values) keeps
   the last row.
4. **Malaria has no cross-disease interaction.** A positive dengue screen does not
   change malaria interpretation; they are independent models combined by `max`.
5. **Combined risk is grade-based, not probability-based** — a grade-2 warning
   sign outranks a 99 % grade-1 probability. That is clinically defensible but
   means `overall_risk` is not a monotone function of either probability.

## 7. Related documents

- [08-ml-dengue.md](08-ml-dengue.md)
- [09-ml-malaria.md](09-ml-malaria.md)
- [05-report-pipeline.md](05-report-pipeline.md)
- [11-frontend.md](11-frontend.md)

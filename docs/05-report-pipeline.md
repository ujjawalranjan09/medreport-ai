# 05 — Report Pipeline

`backend/app/services/pipeline_worker.py`
Entry point: `process_report_pipeline(report_id: str)`

---

## 1. Invocation and runtime

The upload router schedules the worker with FastAPI `BackgroundTasks`:

```python
background_tasks.add_task(process_report_pipeline, report_id)
```

Consequences:

- Runs **in the API process**, after the HTTP response is returned.
- No retry, no queue durability, no concurrency limit. N concurrent uploads run N
  concurrent pipelines, each loading the models (they are singletons, so the
  models are shared, but CPU contention is real).
- A process restart during processing leaves `report.status == "PROCESSING"` and
  `job.queue_state == "IN_PROGRESS"` forever; there is no reaper.
- `REDIS_URL` is configured but no worker uses it.

The worker opens its own session (`SessionLocal()`), independent of the request
session, because the request has already been committed.

---

## 2. Step-by-step

### Step 0 — Load and mark in progress

```python
report = db.query(LabReport).filter_by(report_id=report_id).first()
job = db.query(AnalysisJob).filter_by(report_id=report_id).first()  # created if absent
job.started_at = now(); job.queue_state = "IN_PROGRESS"
report.status = "PROCESSING"
db.commit()
```

If the report row does not exist the worker returns silently.

### Step 1 — Decrypt

Reads `report.file_uri` and calls `decrypt_file_data`. A missing file raises
`FileNotFoundError`, which lands in the generic `except` and marks the job
`FAILED`.

### Step 2 — Temp file

Writes the plaintext to `f"{report.file_uri}{ext}"`, i.e.
`<report_id>.enc.pdf`, preserving the original extension. This is needed because
OCR and Gemini dispatch on extension.

The temp file is removed after Gemini extraction (step 2.5). If step 1–2 fails
before the write, nothing to clean up; if the process dies in between, the
plaintext file stays on disk.

### Step 2a — OCR

```python
ocr_result = ocr_service.extract_text_from_file(temp_path, lang=report.ocr_lang,
                                                original_filename=report.original_filename)
job.ocr_confidence = ocr_result["confidence"]
if ocr_result["is_flagged"]:
    report.qc_flagged = True
    report.qc_reason = ocr_result["qc_reason"]
    report.status = "MANUAL_REVIEW"
```

Details in [06-clinical-services.md](06-clinical-services.md#1-ocr--ocr_servicepy).

### Step 2b — Gemini multimodal extraction

```python
gemini_entities = gemini_service.extract_lab_parameters_from_document(
    file_path=temp_path, ocr_text=extracted_raw_text)
```

Failures are swallowed (`print` + continue), producing `[]`.

**Privacy note:** this sends the decrypted document bytes (image/PDF) to Google
*before* de-identification. The OCR text path is also raw, not de-identified.

### Step 3 — De-identification

```python
deid_text, token_vault = deid_service.deidentify(extracted_raw_text)
```

Audits `DE_ID` with `tokens_count`. The text used for NER and Gemini narrative is
the de-identified text. `gemini_entities` extracted in 2b were derived from the
raw document, not this text.

### Step 4 — NER

```python
ner_entities = ner_service.extract_entities(deid_text)
```

### Step 5 — Merge entities

Order: Gemini entities first, then NER entities. Dedupe key is
`parameter_name.strip().lower()`. First occurrence wins, so a Gemini value
overrides a regex value for the same parameter.

```python
entities = combined_entities if combined_entities else ner_entities
```

Each entity is inserted as a `ClinicalEntity` row.

### Step 6 — Hybrid risk scoring

```python
risk_output = risk_service.calculate_hybrid_risk(entities)
```

Produces `rule_score`, `xgb_score`, `composite_score`, `risk_tier`,
`rule_triggers`, `critical_alerts`, `shap_explanations`.

### Step 7 — Disease models

```python
disease_ml_result = disease_ml_service.run_inference(
    entities=entities, extracted_text=deid_text)
```

Runs DengueNet v5 and MalariaNet v2.2 and combines the grades.

### Step 8 — Gemini narrative

```python
gemini_res = gemini_service.generate_clinical_insights(
    extracted_text=deid_text, entities=entities, risk_summary={...})
```

The `risk_summary` passed here includes `dengue_prediction` and
`malaria_prediction`, which the deterministic fallback uses to word the summary.

A non-dict `analysis` is normalised to `{}`, then
`gemini_data["disease_ml_results"] = disease_ml_result` is attached.

### Step 9 — Persist assessment

Creates `RiskAssessment` (rule/xgb/composite/tier/triggers/gemini_insights),
then `SHAPExplanation` rows (top 6), then `CriticalAlert` rows.

### Step 10 — Finalise

```python
job.finished_at = now(); job.latency_ms = int((end - start) * 1000)
job.queue_state = "SUCCESS"
if report.status != "MANUAL_REVIEW":
    report.status = "COMPLETED"
db.commit()
```

A low-confidence OCR run therefore completes with `MANUAL_REVIEW` but still has a
full assessment attached.

### Step 11 — Audit

Appends `INFERENCE` with composite score, tier, latency and entity count.

### Return value

```python
{
  "success": True,
  "report_id": ...,
  "risk_tier": ...,
  "composite_score": ...,
  "disease_ml": {...},
  "malaria_prediction": {...},
}
```

The HTTP client never sees this; it is only useful for direct/script invocation.

---

## 3. Error handling

```python
except Exception as e:
    db.rollback()
    job.queue_state = "FAILED"; job.error_message = str(e)
    report.status = "FAILED"
    db.commit()
    return {"success": False, "error": str(e)}
```

Because the rollback also discards the `IN_PROGRESS` update, the `FAILED` write is
the only durable state change. Partial artifacts inserted before the failure are
rolled back as well.

Two subtleties:

- If the failure happens *after* `db.commit()` of the assessment (step 10) but
  before the audit write, the report is `COMPLETED` with no `INFERENCE` entry.
- `finally: db.close()` always runs.

---

## 4. Timing and cost

| Step | Cost driver |
|---|---|
| OCR | pages × DPI 200 × OpenCV preprocessing + Tesseract |
| Gemini extraction | one multimodal request, failover may multiply it |
| NER | regex over the full text, fast |
| Risk scoring | one XGBoost predict + SHAP, milliseconds |
| Disease models | two ensembles, ~milliseconds after warm start |
| Gemini narrative | one request, failover may multiply it |

`job.latency_ms` records the total. First-ever request also pays model training
time if caches are absent (tens of seconds for malaria, longer for dengue).

---

## 5. Idempotency and re-runs

- `AnalysisJob.report_id` is unique, so re-running the worker reuses the job row.
- `RiskAssessment.report_id` is unique: re-running for a report that already has
  an assessment raises an integrity error and marks the job `FAILED`.
- `ClinicalEntity` rows are **not** deleted before re-insertion, so a manual
  re-run duplicates entities.
- The supported re-analysis path is `POST /reports/{id}/analyze-gemini`, which
  only refreshes the narrative and cached disease results, not entities or scores.

---

## 6. Observability

- Uses `print` in the Gemini extraction except-block instead of logging.
- `logging` is used in the services (Gemini, models) with module loggers; no
  handler or formatter is configured by the app.
- Latency and OCR confidence are persisted per job, so basic per-report metrics
  are queryable from `analysis_jobs`.
- No tracing, no request ids, no correlation id between HTTP request and
  background task.

---

## 7. Known gaps

1. Plaintext temp file is written outside the encrypted store and only removed on
   the happy path.
2. Re-run duplicates `ClinicalEntity` rows.
3. No stale-job recovery.
4. Raw document bytes and raw OCR text go to Gemini before de-identification.
5. `MANUAL_REVIEW` reports are still fully scored and visible in the UI.
6. No per-step timing; only total latency.

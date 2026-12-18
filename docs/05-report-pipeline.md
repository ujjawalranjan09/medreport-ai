# 05 — Report Pipeline

`backend/app/services/pipeline_worker.py`
Entry point: `process_report_pipeline(report_id: str)`

---


> **Historical note (risk-plan revision):** the values below predate the deterministic-rules migration. Current serving path: vendored critical rules (`triage_index`, rule-only, not a probability) + gated heads; `composite_score` is a deprecated mirror for one release and legacy rows are labelled `synthetic-xgboost-retired`. See `docs/16-risk-triage.md`.

## 1. Invocation and runtime

The upload router enqueues via `app.worker.tasks.enqueue_report_job`. Default
`TASK_QUEUE_MODE=inline` runs `process_report_pipeline` in-process
(FastAPI `BackgroundTasks`); `TASK_QUEUE_MODE=celery` dispatches to the durable
Celery `reports` queue (ack-late, worker-lost rejection, prefetch 1, exponential
backoff, DLQ after `JOB_MAX_RETRIES`).

Consequences:

- Runs **in the API process**, after the HTTP response is returned.
- Inline mode: no retry/durability (unchanged). Celery mode: retries with
  backoff, dead-lettering to `reports.dlq`, and redelivery on worker loss
  (`task_acks_late` + `task_reject_on_worker_lost`). Dead letters are listed at
  `GET /reports/jobs/dlq` and replayed with `POST /reports/{id}/retry`.
- A process restart during processing leaves `report.status == "PROCESSING"` and
  `job.queue_state == "IN_PROGRESS"`; in Celery mode the task is redelivered.
- `REDIS_URL` is the Celery broker fallback (`CELERY_BROKER_URL` overrides).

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

### Step 2b — Gemini text-only extraction (after de-identification + vault)

Pipeline order:

```text
encrypted upload -> local OCR -> local de-identification -> encrypted vault write
-> local clinical NER -> residual-PHI gate -> optional text-only Gemini
-> risk/ML -> audit
```

```python
gemini_entities = gemini_service.extract_lab_parameters_from_document(ocr_text=deid_text)
```

Failures are swallowed (`print` + continue), producing `[]`.

**Privacy note:** raw document bytes never leave the host. Text is sent only when
`EXTERNAL_LLM_MODE=redacted_text`, after local de-identification, encrypted vault
persistence, and the residual-PHI gate (`phi_gateway.py`). Default `disabled` = no
external call; local OCR/NER still run.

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

Produces `rule_score`, `xgb_score` (null for new rows), `triage_index`, `composite_score` (deprecated mirror), `risk_tier`,
`rule_triggers`, `critical_alerts`, `shap_explanations`.

### Step 7 — Disease models (registry-driven, v2)

```python
disease_ml_result = disease_ml_service.run_inference(
    entities=entities,
    extracted_text=deid_text,
    demographics=demographics_from_patient(report.patient, report.created_at),
    previous_reports=_prior_platelet_panels(db, report),
)
```

This step now:

1. Runs **every model the registry enables** (`ML_ENABLED_MODELS`, ten known
   keys: dengue, malaria, anemia, ckd_stage, ckd_kfre, ascvd, diabetes, nafld,
   dyslipidemia, thyroid_nhanes). A head that is enabled but whose artifact is
   missing is recorded as `disabled`, never replaced by a rule; a head whose
   predict raises is recorded as `error`.
2. **Abstains when required features are missing**: each head declares
   `required_features`, and a panel too thin for them yields
   `status: "insufficient_data"` with `missing_required` and `coverage` — no
   probability is emitted.
3. **Computes the triage roll-up** (`ml/rollup.py`): the max over the shared
   urgency vocabulary (`routine < soon < urgent`) of the `ok` blocks only, with
   `drivers`, `scored`, `not_scored`; when nothing scored, the roll-up has no
   level rather than "routine".
4. **Stores the v2 envelope with its `schema_version`** (`"2.0"`): `models`,
   `rollup`, `demographics`, plus the pre-registry top-level keys (`dengue`,
   `malaria`, `predicted_grade`, `combined_grade`, …) as deprecated aliases so
   existing readers keep working. Reports cached under v1 are detected by the
   missing `schema_version` and recomputed on read.

Inputs beyond the entities: `extracted_text` (de-identified) drives the keyword
screening trigger and the malaria species hint, and age/sex are read from the
report header or the patient profile (patient profile wins) because the
guideline equations (CKD-EPI, KFRE, ASCVD) are defined on them.
`previous_reports` is now passed via `_prior_platelet_panels(db, report)` —
prior lab_dict snapshots — so the platelet-trend annotation
(`RAPID_DECLINE` / `DECLINING` / `STABLE` / `RECOVERING`) has trend context
wherever the pipeline has it.

### Step 8 — Gemini narrative

```python
gemini_res = gemini_service.generate_clinical_insights(
    extracted_text=deid_text, entities=entities, risk_summary={...})
```

The `risk_summary` passed here includes the full v2 envelope under `disease_ml`
plus the deprecated `dengue_prediction` and `malaria_prediction` aliases. The
Gemini prompt is built from `result["models"]` (one line per scored or abstained
head, plus the roll-up line), not from hard-coded dengue/malaria sections.

A non-dict `analysis` is normalised to `{}`, then
`gemini_data["disease_ml_results"] = disease_ml_result` and
`gemini_data["disease_ml_rollup"] = disease_ml_result["rollup"]` are attached.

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
| Gemini extraction | one text-only request (failover may multiply it); none when disabled |
| NER | regex over the full text, fast |
| Risk scoring | one XGBoost predict + SHAP, milliseconds |
| Disease models | every enabled registry head: guideline calculators are pure arithmetic, learned heads are one predict each; ~milliseconds after warm start |
| Gemini narrative | one request, failover may multiply it |

`job.latency_ms` records the total. The ML registry loads lazily, so nothing
trains at app import; the first request that reaches a head pays its load — and
the dengue head retrains on a cache miss (tens of seconds for malaria, longer
for dengue). A lab-panel head without its artifact under `ML_ARTIFACT_DIR` does
not train at all: it reports `disabled` in the envelope.

---

## 5. Idempotency and re-runs

- `AnalysisJob.report_id` is unique, so re-running the worker reuses the job row.
- `RiskAssessment.report_id` is unique, but the worker is idempotent: a re-run
  for a report that already has a `SUCCESS` job + assessment is a no-op returning
  `already_completed`; otherwise partial rows (entities/alerts/SHAP/assessment)
  are deleted before recomputation. The PHI vault row is kept (upsert by
  `report_id`).
- `ClinicalEntity` rows **are** deleted before re-insertion on a non-success
  re-run, so entities are not duplicated.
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

1. Plaintext temp file is written to the system temp dir (`mkstemp`, outside the
   encrypted store) and removed in `finally` (success and failure paths).
2. Re-run duplicates `ClinicalEntity` rows.
3. Stale-job recovery is Celery-mode only (ack-late redelivery + DLQ replay);
   inline mode has none.
4. External LLM off by default (`EXTERNAL_LLM_MODE=disabled`); `redacted_text` never sends raw bytes.
5. `MANUAL_REVIEW` reports are still fully scored and visible in the UI.
6. No per-step timing; only total latency.

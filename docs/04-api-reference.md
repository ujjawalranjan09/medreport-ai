# 04 — API Reference

Covers `backend/app/routers/auth.py`, `reports.py`, `clinical.py`, `ml.py`, and
the WebSocket endpoint in `app/main.py`.

**Base URL** `http://127.0.0.1:8001` · **Prefix** `/api/v1` ·
**Auth** `Authorization: Bearer <JWT>`

---

## 1. Authentication — `/auth`

### `POST /auth/register`

Body (`UserRegister`):

```json
{
  "full_name": "Ramesh Kumar",
  "email": "ramesh@example.com",
  "password": "secret123",
  "role": "patient",
  "dob_year": 1968,
  "sex": "Male",
  "hospital_mrn": "MRN-123",
  "abha_token": "91-2345-6789-0123@abdm"
}
```

Behaviour:

1. Rejects a duplicate email with `400`.
2. Creates `User` with role lowercased.
3. If role is `patient`, also creates `Patient` (auto-fills DOB 1992, sex
   `Other`, generated MRN/ABHA when omitted) and one `GRANTED` consent for
   `CLINICAL_ANALYSIS_RISK_TRIAGE`.
4. Appends a `REGISTER` audit entry.
5. Returns a JWT immediately (`TokenResponse`).

Returns `access_token`, `token_type`, `user{user_id, full_name, email, role, patient_id}`.

Errors: `400` email already registered. Note there is no password policy and no
role allow-list.

### `POST /auth/login`

JSON body (`UserLogin`), not OAuth2 form data:

```json
{ "email": "doctor@medreport.ai", "password": "doctor123" }
```

Verifies bcrypt hash, appends a `LOGIN` audit entry, returns `TokenResponse`.
Errors: `401` incorrect credentials.

### `GET /auth/me`

Returns the current user plus `patient_id` when a patient profile exists.

---

## 2. Reports — `/reports`

### `POST /reports/upload`

`multipart/form-data`:

| Field | Type | Required | Notes |
|---|---|---|---|
| `file` | file | yes | ≤ 50 MB; PDF, image, DOCX, XLSX, TXT, CSV |
| `patient_id` | string | yes | must have `GRANTED` consent |
| `ocr_lang` | string | no | default `eng+hin` |

Roles: `lab_staff`, `doctor`, `patient`.

Flow: consent check → size check → extension + magic-byte gate → AES-GCM encrypt →
store via the configured storage backend (local `<UPLOAD_DIR>/<report_id>.enc` by
default, or MinIO/AWS S3 `s3://` when `STORAGE_BACKEND=s3`) → create `LabReport`
(with `file_sha256`) + `AnalysisJob` → `UPLOAD` audit → enqueue
`process_report_pipeline` (inline `BackgroundTasks`, or Celery `reports` queue when
`TASK_QUEUE_MODE=celery`).

**Idempotency (fixed):** send header `Idempotency-Key: <key>`. A replay with the same
key returns the existing `{report_id, job_id}` with `status` reflecting the original
job instead of creating a duplicate report. `file_sha256` is always recorded and
indexed for content-level dedupe audits, but only the header triggers replay.

Response:

```json
{
  "message": "Report uploaded successfully. Async analysis started.",
  "report_id": "...",
  "job_id": "...",
  "status": "QUEUED"
}
```

Errors: `403` consent missing/revoked, `400` file > 50 MB.

Notes:

- MIME type is **not** validated despite the docstring; only size is checked.
- The patient ownership check is missing: any patient-role user can upload to any
  `patient_id` that has granted consent.
- The upload has no idempotency key; retrying creates duplicate reports.
  **Fixed** — see the `Idempotency-Key` header above.

### `GET /reports/jobs/dlq`

Roles: `lab_staff`, `doctor`, `compliance`. Lists `AnalysisJob` rows in
`DEAD_LETTER` state (all retries exhausted). Each entry carries `job_id`,
`report_id`, `attempt_count`, `max_attempts`, `error_message`, `dead_lettered_at`.

### `POST /reports/{report_id}/retry`

Roles: `lab_staff`, `doctor`, `compliance`. Replays a dead-lettered (or failed)
job: attempts reset, `queue_state` → `PENDING`, re-enqueued. Returns the job summary.

### `PATCH /reports/{report_id}/qc/entities`

Roles: `lab_staff`, `doctor`. HITL OCR cell correction (clinical workflow plan).
Body: `{entities: [{entity_id, parameter_name?, raw_value?, numeric_value?, unit?}]}`.

For each cell: the pre-edit `raw_value` is preserved into `original_raw_value`, the
value/unit are updated, `flag` is recomputed via the NER flag table, `qc_verified`
is set and `qc_edited_by` recorded. The report is then **automatically re-scored**
(rules + registry heads + roll-up recomputed on the corrected panel, assessment and
alerts replaced atomically — no duplicate `RiskAssessment`). When **all** cells are
verified, `qc_flagged` clears and `MANUAL_REVIEW` → `COMPLETED`. Appends a
`HITL_OCR_QC` audit entry. Response: `{report_id, status, qc_verified, qc_flagged,
rescored, edited_entity_ids}`.

### `POST /reports/{report_id}/override`

Role: `doctor` only. Structured clinician override. Body:
`{overridden_risk_tier, overridden_triage_level?, reason_code, rationale}` where
`overridden_risk_tier ∈ {Low, Moderate, High, Critical, Unknown}`,
`reason_code ∈ {CLINICAL_CONTEXT, OCR_ARTIFACT, LAB_ERROR, GUIDELINE_EXCEPTION,
OTHER}`, and `rationale` must be non-empty (else `422`).

The original model output is **never mutated**: a `ClinicianOverride` row is created
carrying the original tier/level, the overridden values, and a copy of the
`model_versions` snapshot. Appends a `CLINICIAN_OVERRIDE` audit entry. Response
echoes the override with `override_id` and both risk values.

### `GET /reports`

Lists visible reports, newest first.

- `patient` sees only reports whose `patient_id` matches their profile.
- `doctor`, `lab_staff`, `compliance` see all reports.

Item shape:

```json
{
  "report_id": "...",
  "patient_id": "...",
  "patient_name": "...",
  "original_filename": "...",
  "ocr_lang": "eng+hin",
  "status": "COMPLETED",
  "qc_flagged": false,
  "qc_reason": null,
  "created_at": "...",
  "composite_score": 87.5,
  "risk_tier": "Critical",
  "clinician_signed_off": false
}
```

### `GET /reports/compare`

Doctor only (`require_role(["doctor"])`). Side-by-side comparison of two reports
for the same patient. Baseline = the earlier report by `created_at`, so
`report_a` and `report_b` may be passed in either order. Both must exist and
belong to the same patient with timestamps.

Logs a `REPORT_COMPARE` audit entry on the baseline report with
`compared_with` = the other report ID.

Response:

```json
{
  "patient_id": "...",
  "baseline": {"report_id": "...", "date": "2026-01-05", "filename": "...",
               "composite_score": 42.0, "risk_tier": "Moderate"},
  "current": {"report_id": "...", "date": "2026-02-02", "filename": "...",
              "composite_score": 61.5, "risk_tier": "High"},
  "risk_delta": 19.5,
  "risk_direction": "WORSENED",
  "rows": [
    {"parameter_name": "Hemoglobin", "unit": "g/dL",
     "baseline_value": 13.1, "baseline_flag": "NORMAL",
     "baseline_reference_low": 13.0, "baseline_reference_high": 17.0,
     "current_value": 11.2, "current_flag": "LOW",
     "delta": -1.9, "delta_pct": -14.5, "status": "WORSENED"}
  ]
}
```

`rows` is sorted by parameter name and unions both reports, so a marker present
on only one side appears with `status` `NEW` (no baseline) or `REMOVED` (no
current) and null values/deltas. `status` compares flag severity
(`NORMAL`/`LOW`/`HIGH` = 1, `CRITICAL_LOW`/`CRITICAL_HIGH` = 2):
`IMPROVED` when severity falls, `WORSENED` when it rises, `STABLE` otherwise.
`delta` is current − baseline rounded to 3 decimals; `delta_pct` is that divided
by the absolute baseline value (1 decimal) and is null when the baseline is zero
or either value is missing.

Errors: `404` when either report is absent, `400` when the reports belong to
different patients or either has no timestamp. The doctor workspace's compare
mode sends exactly two selected report IDs.

### `GET /reports/{report_id}`

Full detail, `403` for a patient reading someone else's report, `404` if absent.

Writes a `VIEW` audit entry on every read.

Response includes:

- identity: `report_id`, `patient_id`, `patient_name`, `hospital_mrn`,
  `original_filename`, `status`, `created_at`
- job: `ocr_confidence`, `latency_ms`, `qc_flagged`, `qc_reason`
- `entities[]`: `entity_id`, `parameter_name`, `raw_value`, `numeric_value`,
  `unit`, `reference_low/high`, `flag`, `icd10_code`, `snomed_rxnorm`
- `risk_assessment` (nullable): scores, tier, `rule_triggers`,
  `gemini_insights`, `disease_ml`, `dengue_prediction`, `malaria_prediction`,
  `shap_explanations[]`, `critical_alerts[]`, sign-off fields
- top-level `disease_ml` (the v2 envelope) plus the deprecated
  `dengue_prediction` / `malaria_prediction` aliases

Important: `disease_ml` is the v2 envelope produced by
`disease_ml_service.run_inference`: `schema_version: "2.0"`, a `models` block per
enabled registry key, the `rollup` triage roll-up, the `moe` routing/co-detection
block (see below; absent on a blob cached before the MoE router existed, which is
why readers treat it as optional rather than recomputing), resolved
`demographics`, and the pre-registry top-level keys kept as deprecated aliases
(`dengue`, `malaria`, `predicted_grade`, `combined_grade`, `malaria_*`).
`run_inference` also mirrors `moe`, `confirmed_conditions` and
`overall_risk_summary` as flat top-level keys; the legacy `overall_risk` string
is untouched and keeps its dengue-only meaning — new code reads
`overall_risk_summary`.
`dengue_prediction` historically carried the whole blob and still does for one
release; `malaria_prediction` is the malaria sub-object only. The cached blob
lives in `risk_assessment.gemini_insights["disease_ml_results"]`; if it predates
v2 (no `schema_version: "2.0"`) and entities exist, the detail endpoint
re-runs inference, writes the fresh envelope back to the cache and commits.

The v2 shape on this response:

```json
{
  "disease_ml": {
    "schema_version": "2.0",
    "models": {
      "dengue":  { "status": "ok", "triage_level": "urgent", "probability": 0.91,
                    "class_probabilities": {"...": 0.0}, "shap": [],
                    "alerts": [], "missing_required": [], "coverage": 1.0,
                    "feature_units": {"...": "g/dL"}, "held_out_covariates": [],
                                        "model_card_url": "/ml/cards/dengue",
                    "disclaimer": "Research use only. …",
                    "routing": { "activated_by": ["NS1 Antigen", "Platelet Count"],
                                  "priority": 1, "eligible": true,
                                  "gate": "panel-complete", "display_name": "DengueNet",
                                  "...": "same block as moe.routing.dengue" },
                    "confirmation": { "confirmed": true, "confidence": 0.91,
                                       "triage_level": "urgent",
                                       "predicted_class_label": "Severe Dengue / DSS",
                                       "basis": "who-grade:3",
                                       "escalated_by_measured_value": false },
                    "legacy": { "predicted_grade": 3, "...": "untouched v1 block" } },
      "anemia":  { "status": "ok", "triage_level": "soon", "...": "..." },
      "ckd_kfre": { "status": "insufficient_data", "triage_level": null,
                    "missing_required": ["Urine ACR"], "coverage": 0.5,
                    "routing": { "eligible": false, "priority": null,
                                  "gate": "not-run: missing Urine ACR", "...": "..." },
                    "confirmation": { "confirmed": false,
                                       "basis": "not-scored:insufficient_data", "...": "..." },
                    "note": "No prediction issued: …" }
    },
    "rollup": {
      "schema_version": "2.0", "triage_level": "urgent", "drivers": ["dengue"],
      "scored": ["anemia", "dengue", "..."], "not_scored": ["ckd_kfre", "..."],
      "disabled": ["thyroid_nhanes", "..."],
      "method": "max over the shared urgency vocabulary (routine < soon < urgent), …",
      "escalated_by_measured_value": ["..."], "note": "...", "disclaimer": "..."
    },
    "moe": {
      "schema_version": "1.0",
      "confirmed_conditions": [
        { "key": "dengue", "display_name": "DengueNet", "triage_level": "urgent",
          "confidence": 0.91, "predicted_class_label": "Severe Dengue / DSS",
          "basis": "who-grade:3" },
        { "key": "anemia", "display_name": "AnemiaNet", "triage_level": "soon",
          "confidence": 0.64, "predicted_class_label": "Anemia",
          "basis": "calibrated-threshold@0.42" }
      ],
      "overall_triage": "urgent",
      "overall_risk_summary": "Co-detection: DengueNet (Severe Dengue / DSS) + AnemiaNet (Anemia)",
      "co_detections": 2,
      "active_experts": ["dengue", "anemia", "..."],
      "skipped_experts": { "ckd_kfre": { "missing_required": ["Urine ACR"], "coverage": 0.5 } },
      "disabled_experts": ["thyroid_nhanes", "..."],
      "errored_experts": [],
      "routing": {
        "dengue": { "activated_by": ["NS1 Antigen", "Platelet Count"], "text_markers": ["dengue"],
                     "priority": 1, "eligible": true, "gate": "panel-complete",
                     "display_name": "DengueNet" },
        "ckd_kfre": { "activated_by": [], "text_markers": ["kidney"], "priority": null,
                       "eligible": false, "gate": "not-run: missing Urine ACR",
                       "display_name": "KFRE" },
        "...": "one block per known key, including the disabled ones"
      },
      "method": "panel-completeness gate over each head's declared required features; …",
      "disclaimer": "Research use only. Not a diagnosis. …"
    },
    "confirmed_conditions": ["...", "flat mirror of moe.confirmed_conditions"],
    "overall_risk_summary": "Co-detection: DengueNet (…) + AnemiaNet (…)",
    "demographics": { "Age": 34, "Sex": "female" },
    "dengue": { "...": "deprecated alias" },
    "combined_grade": 3,
    "combined_grade_note": "Deprecated: max() over the two WHO 0-3 grades. …"
  }
}
```

### `POST /reports/{report_id}/signoff`

Role: `doctor`. Body `{ "clinician_notes": "..." }`.

Sets `clinician_signed_off`, `clinician_notes`, `signed_off_by`, `signed_off_at`,
commits, and appends a `SIGN_OFF` audit entry.

**Previously a known defect, now fixed.** `reports.py` imports
`datetime, timezone` at the top of the module, so the `signed_off_at` write no
longer raises `NameError`.

Nothing prevents signing off twice or signing off an incomplete report.

### `GET /reports/{report_id}/fhir`

Roles: `doctor`, `lab_staff`, `compliance`.

Builds a FHIR R4 `Bundle` (`type: collection`) with:

1. `Patient` (NDHM profile, name, gender, birth year)
2. one `Observation` per `LAB_PARAMETER`
3. one `RiskAssessment` per scored registry head, plus a synthetic `overall` one carrying the
   roll-up level — see §5.5 of [docs/10-disease-service.md](./10-disease-service.md). An
   abstaining or disabled head emits nothing: an absent score is not a low score.
4. `DiagnosticReport` (LOINC `11502-2`) referencing the observations, with `hasMember` pointing at
   the `overall` `RiskAssessment`

Persists an `FHIRExport` row, appends an `FHIR_EXPORT` audit, returns the bundle.

**Previously a known defect, now fixed.** Each `Observation.code.coding[0]` is
built by `FHIRExportService._observation_code`, which resolves the LOINC code
through `app/ml/features/schema.py::loinc_for` (the canonical feature registry)
and never reads `entity.snomed_rxnorm` for the LOINC slot. An analyte with no
unambiguous LOINC code gets a text-only coding under system
`urn:medreport:unmapped-analyte` instead of a guessed one.

**No `Condition` resources are emitted.** A screening confirmation is not a diagnosis, and the
exporter cannot attest a verification status, so the MoE outcome travels as text in
`RiskAssessment.comment` ("Screen confirmed." / "Screen detected nothing above routine.", then
probability and `basis`) and, for the `overall` assessment, the co-detection sentence. The only
coding systems in a bundle are LOINC, UCUM, the HL7 v3 observation-category/interpretation systems,
and the two local `urn:medreport:*` systems; the `snomed_rxnorm` and `icd10_code` entity columns are
not exported at all.

### `POST /reports/{report_id}/analyze-gemini`

Re-runs registry inference and the Gemini narrative on demand, caches the v2
envelope in `risk_assessment.gemini_insights["disease_ml_results"]` (and the
roll-up under `disease_ml_rollup`), returns `{success, analysis, model}`.
Patients may only trigger this for their own report.

If Gemini fails at the transport level the service returns a deterministic
fallback with `success: true`, so this endpoint rarely returns `500`; it returns
`500` only when the service explicitly reports failure.

### `GET /reports/{report_id}/summary-pdf`

Any authenticated user, but a `patient` may only download their own report
(`403` otherwise). Generates the patient-facing summary PDF on demand with
`app/services/pdf_service.py`: the plain-language
`gemini_insights.patient_friendly_explanation`, the overall risk tier and
composite score, an abnormal-marker table (parameter, value, unit, reference
range, flag) with tier colours, `urgency_level`, `recommended_next_steps` and
`key_abnormalities` when present, a sign-off line when the report is signed, and
the AI-assistance disclaimer.

Returns `application/pdf` with
`Content-Disposition: attachment; filename="summary-<first 8 of report_id>.pdf"`.
When the report has no narrative, the PDF still generates and states that no
summary is available rather than failing. Logs a `SUMMARY_EXPORT` audit entry
with `details.format = "pdf"`; `404` for an unknown report.

---

## 3. Clinical & governance — `/clinical`

### `GET /clinical/consent/{patient_id}`

Returns `ConsentRecord[]`. A patient may only read their own.

⚠ The patient branch dereferences `current_user.patient_profile.patient_id`
without checking for `None`, so a patient user without a profile raises
`AttributeError` → 500.

### `POST /clinical/consent/grant`

Any authenticated user can grant consent for any `patient_id`; there is no
ownership check and no role restriction. Creates a new `GRANTED` row (older rows
are not superseded) and audits `CONSENT_CHANGE`.

### `POST /clinical/consent/{consent_id}/revoke`

Sets `status=REVOKED`, `revoked_at`, audits. No ownership check.

### `GET /clinical/trends/{patient_id}`

Aggregates `COMPLETED` reports in ascending time order for:

`Hemoglobin`, `Fasting Blood Sugar`, `HbA1c`, `Serum Creatinine`,
`Total Cholesterol`, `LDL Cholesterol`

Response:

```json
{
  "patient_id": "...",
  "biomarker_trends": {
    "HbA1c": [
      {"date": "2026-01-12", "value": 7.4, "unit": "%", "flag": "HIGH", "report_id": "..."}
    ]
  }
}
```

⚠ No ownership or role check: any authenticated user can read any patient's
longitudinal trends by ID.

### `GET /clinical/risk-trends/{patient_id}`

Returns the composite risk score and tier across all `COMPLETED` reports,
oldest first, for longitudinal risk charts. Enforces patient access through
`_assert_patient_access`: a `patient` may read only their own (`403` otherwise);
clinical staff (`doctor`, `lab_staff`, `compliance`) may read any patient.

Response:

```json
{"patient_id": "...", "risk_trends": [
  {"date": "2026-01-05", "report_id": "...", "composite_score": 42.0,
   "risk_tier": "Moderate", "filename": "lab.pdf"}
]}
```

Reports with no `RiskAssessment` are skipped. This endpoint is the only one of
the two trend routes that checks ownership — `/clinical/trends` does not.

### `GET /clinical/alerts`

Roles: `doctor`, `lab_staff`. Newest first, joins through
`assessment → report → patient` for the patient name.

### `POST /clinical/alerts/ack`

Role: `doctor`. Sets `ack_at`, `ack_by`, audits `ALERT_ACK`.

### `GET /clinical/audit/verify`

Roles: `doctor`, `compliance`. Recomputes the full hash chain:

```json
{
  "total_records": 42,
  "is_valid": true,
  "tampered_entries": [],
  "latest_hash": "<sha256>"
}
```

### `GET /clinical/audit/logs`

Roles: `doctor`, `compliance`. Latest 100 entries with actor name, action,
resource, payload and both hashes.

### `GET /clinical/patients`

Roles: `doctor`, `lab_staff`. All patient profiles with name, email, MRN, birth
year, sex, ABHA token.

### `POST /clinical/patients`

Roles: `doctor`, `lab_staff`. Raw `dict` body:

```json
{
  "full_name": "New Patient",
  "email": "new@example.com",
  "password": "optional; defaults to patient123",
  "dob_year": 1990,
  "sex": "Female",
  "hospital_mrn": "optional",
  "abha_token": "optional"
}
```

Creates user + patient + granted consent, audits `PATIENT_CREATE`. Only
`full_name` and `email` are validated; `dob_year` is coerced with `int(...)` and
will raise `ValueError` → 500 on non-numeric input.

---

## 4. ML registry — `/ml` (`routers/ml.py`)

Both routes require any authenticated user (`get_current_user`) and are read-only:
they never trigger training. An unresolvable or unregistered model is reported as
unavailable, the same answer the inference path gives.

### `GET /ml/metadata`

Lists every **known** registry key (not just enabled ones) with its declared
inputs and recorded metrics. Response:

```json
{
  "schema_version": "2.0",
  "models": [
    {
      "key": "anemia",
      "enabled": true,
      "loaded": true,
      "metadata": {
        "key": "anemia", "model_version": "…", "display_name": "AnemiaNet",
        "task": "classification", "label": "…",
        "required_features": ["…"], "optional_features": ["…"],
        "triage_map": {"<predicted class>": "routine|soon|urgent", "...": "…"},
        "disclaimer": "Research use only. …"
      },
      "card_available": true,
      "metrics": { "roc_auc": "…", "pr_auc": "…", "sensitivity": "…",
                   "specificity": "…", "brier": "…", "ece": "…", "n": "…" },
      "recalibration": null
    }
  ]
}
```

`enabled` comes from `ML_ENABLED_MODELS`; `loaded` is whether the lazy registry
could resolve and load the head (disabled or artifact-missing keys report
`loaded: false`, and their `metadata` falls back to the stored model card).
`metrics` are read from `model_card.json` in the artifact directory.

`recalibration` is `null` unless an operator dropped `recalibration.json` beside that
artifact, in which case it carries `{method, slope, intercept, threshold, fitted_on}` —
read from disk, so it is reported for disabled keys too and tells an auditor whether the
installation is scoring with local priors without needing a report. The same object appears
per report inside `disease_ml.models.<key>.recalibration`; see
[10 — Disease service](./10-disease-service.md) §8.

### `GET /ml/cards/{key}`

Serves the generated model card so a clinician can see how a number was produced.

- Unknown key → `404` `"'<key>' is not a registered model"`.
- Registered but no card written yet → `{key, available: false, reason}`, where
  the reason names the retrain command
  (`python -m app.ml.training.train --task <key>`) or points guideline
  calculators at `app/ml/labels.py` documentation.
- Card present → `{key, available: true, artifact_dir, markdown, card}`, i.e. the
  generated `model_card.md` text plus its machine-readable `model_card.json`
  twin.

### `GET /ml/regulatory-status`

Any authenticated user. Serves the CDSCO MDR 2017 classification matrix
([18 — Regulatory](18-regulatory-cdsco.md)): `framework`, `intended_use`, and one
row per component — `classification` (`NON_DEVICE_CDS`, `CDSCO_CLASS_B`,
`CDSCO_CLASS_C`, or `ADMIN_UTILITY`), launch `mode` (`active` / `shadow` /
`advisory` / `disabled`), `advisory_only`, `max_level`, `requires_local_calibration`,
`intended_use`. Learned heads stay `shadow`/`advisory` until prospective local
validation is recorded (fail-closed).

### `GET /ml/drift-summary`

Any authenticated user. Population drift and override governance:
`analytes` (per-analyte Population Stability Index vs the training-reference
distribution, or `insufficient_data` when no reference/sample exists),
`analyte_count`, `assessment_count`, `override_count`, `abstention_rate`,
`override_rate`.

---

## 5. ABDM gateway — `/abdm` (`routers/abdm.py`)

`ABDM_MODE=mock` (default) is a deterministic offline simulator — no network call,
safe for demo/tests. `ABDM_MODE=sandbox` requires `ABDM_CLIENT_ID` +
`ABDM_HIP_ID`; without credentials the gateway fails closed with `503` instead of
pretending to push. Live sandbox push is not yet wired (see
[18 — Regulatory](18-regulatory-cdsco.md)).

### `POST /abdm/m1/verify-abha`

Any authenticated user (patients: own record only). Body
`{patient_id, abha_address}`. Validates the ABHA address/number format, links it to
`Patient.abha_token`, appends an `ABDM_ABHA_LINK` audit entry.

### `POST /abdm/m2/push-report/{report_id}`

Roles: `doctor`, `lab_staff`, `compliance`. Builds the FHIR
`DiagnosticReportLab` bundle (same generator as `GET /reports/{id}/fhir`) and pushes
it to the gateway. `422` when the report has no risk assessment. Appends an
`ABDM_HIP_PUSH` audit entry.

### `POST /abdm/m3/consent-artefact`

Any authenticated user (patients: own record only). Body
`{patient_id, artefact_id, purpose, hi_types[], date_from?, date_to?}`. Creates a
`GRANTED` `ConsentRecord` and an `ABDM_CONSENT` audit entry.

### `POST /abdm/m3/consent-artefact/{artefact_id}/revoke`

Revokes the patient's `GRANTED` consent records and appends an
`ABDM_CONSENT_REVOKE` audit entry.

---

## 6. WebSocket — `/ws/alerts/{doctor_id}`

```python
await alert_hub.connect(websocket, doctor_id)
while True:
    await websocket.receive_text()   # heartbeat only
```

The socket accepts the connection and keeps it open; received text is discarded.
The hub supports `broadcast_to_doctor` / `broadcast_to_all_doctors`, but nothing
in the pipeline calls them, so clients receive no messages today.

There is no authentication on the socket — any client can subscribe as any
`doctor_id`.

---

## 7. Error model

Standard FastAPI shape:

```json
{ "detail": "Human-readable message" }
```

| Code | Meaning |
|---|---|
| 400 | Validation failure, duplicate email, oversize file |
| 401 | Missing/invalid JWT, bad credentials |
| 403 | Role violation, ownership violation, missing consent |
| 404 | Report/consent/alert not found |
| 500 | Unhandled exception (see the known defects above) |

## 8. Endpoint / permission matrix

| Endpoint | doctor | lab_staff | patient | compliance |
|---|---|---|---|---|
| `POST /auth/*` | public | public | public | public |
| `POST /reports/upload` | ✅ | ✅ | ✅ (any patient id) | ❌ |
| `GET /reports` | all | all | own | all |
| `GET /reports/compare` | ✅ | ❌ | ❌ | ❌ |
| `GET /reports/{id}` | ✅ | ✅ | own only | ✅ |
| `GET /reports/{id}/summary-pdf` | ✅ | ✅ | own only | ✅ |
| `POST /reports/{id}/signoff` | ✅ | ❌ | ❌ | ❌ |
| `GET /reports/{id}/fhir` | ✅ | ✅ | ❌ | ✅ |
| `POST /reports/{id}/analyze-gemini` | ✅ | ✅ | own only | ✅ |
| `GET /clinical/consent/{id}` | ✅ | ✅ | own only | ✅ |
| `POST /clinical/consent/grant` | ✅ | ✅ | ✅ (any id) | ✅ |
| `GET /clinical/trends/{id}` | ✅ | ✅ | ✅ (any id) | ✅ |
| `GET /clinical/risk-trends/{id}` | ✅ | ✅ | own only | ✅ |
| `GET /clinical/alerts` | ✅ | ✅ | ❌ | ❌ |
| `POST /clinical/alerts/ack` | ✅ | ❌ | ❌ | ❌ |
| `GET /clinical/audit/*` | ✅ | ❌ | ❌ | ✅ |
| `GET/POST /clinical/patients` | ✅ | ✅ | ❌ | ❌ |
| `GET /ml/metadata` | ✅ | ✅ | ✅ | ✅ |
| `GET /ml/cards/{key}` | ✅ | ✅ | ✅ | ✅ |
| `GET /ml/regulatory-status` | ✅ | ✅ | ✅ | ✅ |
| `GET /ml/drift-summary` | ✅ | ✅ | ✅ | ✅ |
| `GET /reports/jobs/dlq` | ✅ | ✅ | ❌ | ✅ |
| `POST /reports/{id}/retry` | ✅ | ✅ | ❌ | ✅ |
| `PATCH /reports/{id}/qc/entities` | ✅ | ✅ | ❌ | ❌ |
| `POST /reports/{id}/override` | ✅ | ❌ | ❌ | ❌ |
| `POST /abdm/m1/verify-abha` | ✅ | ✅ | own only | ✅ |
| `POST /abdm/m2/push-report/{id}` | ✅ | ✅ | ❌ | ✅ |
| `POST /abdm/m3/consent-artefact` | ✅ | ✅ | own only | ✅ |
| `POST /abdm/m3/consent-artefact/{id}/revoke` | ✅ | ✅ | own only | ✅ |

Rows marked "any id" are the authorization gaps described above.

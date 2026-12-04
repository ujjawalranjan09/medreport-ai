# 04 — API Reference

Covers `backend/app/routers/auth.py`, `reports.py`, `clinical.py`, and the
WebSocket endpoint in `app/main.py`.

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

Flow: consent check → size check → AES-GCM encrypt → write
`<UPLOAD_DIR>/<report_id>.enc` → create `LabReport` + `AnalysisJob` → `UPLOAD`
audit → enqueue `process_report_pipeline`.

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
  `gemini_insights`, `dengue_prediction`, `malaria_prediction`,
  `shap_explanations[]`, `critical_alerts[]`, sign-off fields
- top-level `dengue_prediction` and `malaria_prediction`

Important: `dengue_prediction` is the **combined** inference object produced by
`DiseaseService.run_inference`. It contains `.dengue` and `.malaria` sub-objects.
`malaria_prediction` is the malaria sub-object only. If the cache is missing, the
endpoint recomputes both models from stored entities and writes the result back
to `risk_assessment.gemini_insights["disease_ml_results"]`.

### `POST /reports/{report_id}/signoff`

Role: `doctor`. Body `{ "clinician_notes": "..." }`.

Sets `clinician_signed_off`, `clinician_notes`, `signed_off_by`, `signed_off_at`,
commits, and appends a `SIGN_OFF` audit entry.

⚠ **Known defect.** The handler calls `datetime.now(timezone.utc)` but
`reports.py` does not import `datetime` or `timezone`. This endpoint raises
`NameError` at runtime. Fix:

```python
from datetime import datetime, timezone
```

Nothing prevents signing off twice or signing off an incomplete report.

### `GET /reports/{report_id}/fhir`

Roles: `doctor`, `lab_staff`, `compliance`.

Builds a FHIR R4 `Bundle` (`type: collection`) with:

1. `Patient` (NDHM profile, name, gender, birth year)
2. one `Observation` per `LAB_PARAMETER`
3. `DiagnosticReport` (LOINC `11502-2`) referencing the observations

Persists an `FHIRExport` row, appends an `FHIR_EXPORT` audit, returns the bundle.

⚠ **Known defect.** Each `Observation.code.coding[0]` uses
`system: "http://loinc.org"` but the `code` value comes from
`entity.snomed_rxnorm`, which the NER populates with SNOMED codes (and with
`RxNorm:...` strings for medications). The resulting LOINC-coded observations
carry non-LOINC codes.

### `POST /reports/{report_id}/analyze-gemini`

Re-runs Gemini narrative plus both disease models on demand, caches the result in
`risk_assessment.gemini_insights`, returns `{success, analysis, model}`.
Patients may only trigger this for their own report.

If Gemini fails at the transport level the service returns a deterministic
fallback with `success: true`, so this endpoint rarely returns `500`; it returns
`500` only when the service explicitly reports failure.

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

## 4. WebSocket — `/ws/alerts/{doctor_id}`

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

## 5. Error model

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

## 6. Endpoint / permission matrix

| Endpoint | doctor | lab_staff | patient | compliance |
|---|---|---|---|---|
| `POST /auth/*` | public | public | public | public |
| `POST /reports/upload` | ✅ | ✅ | ✅ (any patient id) | ❌ |
| `GET /reports` | all | all | own | all |
| `GET /reports/{id}` | ✅ | ✅ | own only | ✅ |
| `POST /reports/{id}/signoff` | ✅ | ❌ | ❌ | ❌ |
| `GET /reports/{id}/fhir` | ✅ | ✅ | ❌ | ✅ |
| `POST /reports/{id}/analyze-gemini` | ✅ | ✅ | own only | ✅ |
| `GET /clinical/consent/{id}` | ✅ | ✅ | own only | ✅ |
| `POST /clinical/consent/grant` | ✅ | ✅ | ✅ (any id) | ✅ |
| `GET /clinical/trends/{id}` | ✅ | ✅ | ✅ (any id) | ✅ |
| `GET /clinical/alerts` | ✅ | ✅ | ❌ | ❌ |
| `POST /clinical/alerts/ack` | ✅ | ❌ | ❌ | ❌ |
| `GET /clinical/audit/*` | ✅ | ❌ | ❌ | ✅ |
| `GET/POST /clinical/patients` | ✅ | ✅ | ❌ | ❌ |

Rows marked "any id" are the authorization gaps described above.

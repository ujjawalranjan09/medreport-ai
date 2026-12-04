# 03 — Data Models & Schemas

Covers `backend/app/models/entities.py` (11 SQLAlchemy tables) and
`backend/app/schemas/schemas.py` (Pydantic request/response models).

---

## 1. Conventions

- Every primary key is `String(36)` holding a UUID4 string
  (`gen_uuid()`), not a native UUID column.
- Every timestamp is `DateTime(timezone=True)` defaulting to `utc_now()`.
- JSON columns use SQLAlchemy `JSON` (maps to `json`/`jsonb` depending on the
  driver and migration state).
- There are no migrations (no Alembic). Schema changes require
  `Base.metadata.create_all` on a fresh database or manual DDL.

---

## 2. Entity reference

### 2.1 `users`

| Column | Type | Notes |
|---|---|---|
| `user_id` | String(36) PK | UUID |
| `full_name` | String(255) | required |
| `email` | String(255) unique, indexed | login identifier |
| `password_hash` | String(255) | bcrypt |
| `role` | String(50) | `doctor`, `lab_staff`, `patient`, `compliance` |
| `created_at` | DateTime(tz) | |

Relationships: 1:1 `Patient` (`patient_profile`), 1:N `LabReport`
(`uploaded_reports`), 1:N `AuditLog`.

### 2.2 `patients`

| Column | Type | Notes |
|---|---|---|
| `patient_id` | String(36) PK | |
| `user_id` | FK `users.user_id`, unique | one profile per user |
| `abha_token` | String(100) unique, nullable | ABDM ABHA address |
| `dob_year` | Integer nullable | year only |
| `sex` | String(20) nullable | `Male`, `Female`, `Other` |
| `hospital_mrn` | String(100) unique, nullable | MRN |
| `created_at` | DateTime(tz) | |

Relationships: `user`, `consents`, `reports`.

### 2.3 `consent_records`

| Column | Type | Notes |
|---|---|---|
| `consent_id` | String(36) PK | |
| `patient_id` | FK `patients.patient_id` | |
| `purpose_code` | String(100) | default `CLINICAL_ANALYSIS_RISK_TRIAGE` |
| `status` | String(50) | `GRANTED`, `REVOKED`, `EXPIRED` |
| `granted_at` | DateTime(tz) | |
| `revoked_at` | DateTime(tz) nullable | |

Consent is checked on upload only; it is not re-checked when reading a report.

### 2.4 `lab_reports`

| Column | Type | Notes |
|---|---|---|
| `report_id` | String(36) PK | also the ciphertext filename stem |
| `patient_id` | FK `patients.patient_id` | |
| `uploaded_by` | FK `users.user_id` | |
| `file_uri` | String(500) | absolute path to `.enc` |
| `original_filename` | String(255) | drives extension-based parsing |
| `ocr_lang` | String(50) | default `eng+hin` |
| `status` | String(50) | `QUEUED`, `PROCESSING`, `COMPLETED`, `MANUAL_REVIEW`, `FAILED` |
| `qc_flagged` | Boolean | low OCR confidence |
| `qc_reason` | String(255) nullable | |
| `created_at` | DateTime(tz) | |

Relationships: 1:1 `AnalysisJob`, 1:1 `RiskAssessment`, 1:N `ClinicalEntity`,
1:N `FHIRExport`.

### 2.5 `analysis_jobs`

| Column | Type | Notes |
|---|---|---|
| `job_id` | String(36) PK | |
| `report_id` | FK, unique | |
| `queue_state` | String(50) | `PENDING`, `IN_PROGRESS`, `SUCCESS`, `FAILED` |
| `started_at`, `finished_at` | DateTime(tz) nullable | |
| `latency_ms` | Integer nullable | measured wall time |
| `ocr_confidence` | Float nullable | mean word confidence |
| `error_message` | Text nullable | exception string |

### 2.6 `clinical_entities`

| Column | Type | Notes |
|---|---|---|
| `entity_id` | String(36) PK | |
| `report_id` | FK | |
| `entity_type` | String(50) | `LAB_PARAMETER`, `DIAGNOSIS`, `MEDICATION` |
| `parameter_name` | String(100) | canonical name |
| `raw_value` | String(100) | as printed |
| `numeric_value` | Float nullable | qualitative tests use 1.0/0.0 |
| `unit` | String(50) | |
| `reference_low`, `reference_high` | Float nullable | |
| `flag` | String(50) | `NORMAL`, `LOW`, `HIGH`, `CRITICAL_LOW`, `CRITICAL_HIGH` |
| `confidence` | Float | extractor confidence |
| `char_offset_start`, `char_offset_end` | Integer | provenance into the de-identified text |
| `icd10_code` | String(50) nullable | |
| `snomed_rxnorm` | String(100) nullable | LOINC/SNOMED/RxNorm code |

`entity_type = "ANATOMICAL_SITE"` is documented in the schema comments but is
never produced by the current extractors.

### 2.7 `risk_assessments`

| Column | Type | Notes |
|---|---|---|
| `assessment_id` | String(36) PK | |
| `report_id` | FK, unique | |
| `rule_score` | Float | 0–100 deterministic |
| `xgb_score` | Float | 0–100 model probability |
| `composite_0_100` | Float | blended score |
| `risk_tier` | String(50) | `Low`, `Moderate`, `High`, `Critical` |
| `rule_triggers` | JSON | human-readable strings |
| `gemini_insights` | JSON nullable | narrative payload **and** cached `disease_ml_results` |
| `clinician_notes` | Text nullable | |
| `clinician_signed_off` | Boolean | |
| `signed_off_by` | FK `users.user_id` nullable | |
| `signed_off_at` | DateTime(tz) nullable | |
| `created_at` | DateTime(tz) | |

`gemini_insights` is overloaded: it holds both the Gemini narrative object and
the cached disease-model output under `disease_ml_results`. Readers must tolerate
either shape.

### 2.8 `shap_explanations`

| Column | Type | Notes |
|---|---|---|
| `shap_id` | String(36) PK | |
| `assessment_id` | FK | |
| `feature_name` | String(100) | |
| `feature_value` | Float | |
| `shap_value` | Float | marginal contribution |
| `rank_order` | Integer | 1 = most important |

Top-6 features only; computed on the synthetic risk model, not the disease models.

### 2.9 `critical_alerts`

| Column | Type | Notes |
|---|---|---|
| `alert_id` | String(36) PK | |
| `assessment_id` | FK | |
| `doctor_id` | FK `users.user_id` nullable | never populated by the pipeline |
| `parameter_name` | String(100) | |
| `severity` | String(50) | `CRITICAL`, `HIGH` |
| `message` | String(500) | |
| `created_at` | DateTime(tz) | |
| `ack_at` | DateTime(tz) nullable | |
| `ack_by` | FK `users.user_id` nullable | |

Alerts are stored and listed; the WebSocket hub exists but nothing in the
pipeline calls `broadcast_to_doctor`, so no real-time push occurs today.

### 2.10 `fhir_exports`

| Column | Type | Notes |
|---|---|---|
| `export_id` | String(36) PK | |
| `report_id` | FK | |
| `bundle_type` | String(50) | default `DiagnosticReportLab` |
| `exported_by` | FK `users.user_id` | |
| `bundle_json` | JSON | full Bundle |
| `exported_at` | DateTime(tz) | |

A new row is created on every export; exports are not deduplicated.

### 2.11 `audit_logs`

| Column | Type | Notes |
|---|---|---|
| `log_id` | String(36) PK | |
| `actor_id` | FK `users.user_id` nullable | null = system |
| `action_type` | String(100) | `UPLOAD`, `VIEW`, `DE_ID`, `INFERENCE`, `SIGN_OFF`, `ALERT_ACK`, `CONSENT_CHANGE`, `FHIR_EXPORT`, `LOGIN`, `REGISTER`, `PATIENT_CREATE` |
| `resource_ref` | String(255) | e.g. `report:<uuid>` |
| `details` | JSON | `{raw_payload, meta}` |
| `timestamp` | DateTime(tz) | |
| `prev_hash` | String(64) | previous `record_hash` |
| `record_hash` | String(64) | `SHA256(prev_hash || payload)` |

No `UPDATE`/`DELETE` protection exists at the database level; append-only is a
convention enforced by there being no update code path.

---

## 3. Relationship diagram

```
users 1──1 patients 1──N consent_records
  │              │
  │              └──N lab_reports 1──1 analysis_jobs
  │                        │
  │                        ├──N clinical_entities
  │                        ├──1 risk_assessments 1──N shap_explanations
  │                        │                     └──N critical_alerts
  │                        └──N fhir_exports
  └──N audit_logs
```

Cascade behaviour is not configured: deleting a report will fail or orphan rows
depending on the database's default FK handling.

---

## 4. Pydantic schemas — `schemas/schemas.py`

| Model | Fields | Used by |
|---|---|---|
| `UserRegister` | `full_name`, `email` (EmailStr), `password`, `role`, optional `dob_year`, `sex`, `hospital_mrn`, `abha_token` | `POST /auth/register` |
| `UserLogin` | `email`, `password` | `POST /auth/login` |
| `TokenResponse` | `access_token`, `token_type`, `user: dict` | Both auth responses |
| `ConsentCreate` | `patient_id`, `purpose_code` (default `CLINICAL_ANALYSIS_RISK_TRIAGE`) | `POST /clinical/consent/grant` |
| `ConsentResponse` | `consent_id`, `patient_id`, `purpose_code`, `status`, `granted_at`, `revoked_at` | `GET /clinical/consent/{id}` |
| `ClinicalSignOff` | `clinician_notes` | `POST /reports/{id}/signoff` |
| `AlertAck` | `alert_id` | `POST /clinical/alerts/ack` |
| `ComplianceVerificationResponse` | `total_records`, `is_valid`, `tampered_entries`, `latest_hash` | `GET /clinical/audit/verify` |

Gaps worth knowing:

- `POST /clinical/patients` takes a raw `dict`, so it has no schema validation
  and no OpenAPI body documentation.
- Report detail and list responses are plain dicts; they are not typed, so the
  frontend treats them as `any`.
- `UserRegister.role` is a free string, not an enum.

---

## 5. Data-shape contract with the ML layer

The pipeline hands the models **lists of entity dicts**, not ORM rows:

```python
{
  "entity_type": "LAB_PARAMETER",
  "parameter_name": "Platelet Count",
  "raw_value": "45000",
  "numeric_value": 45000.0,
  "unit": "/cumm",
  "reference_low": 150000.0,
  "reference_high": 450000.0,
  "flag": "LOW",
  "confidence": 0.98,
  "char_offset_start": 0,
  "char_offset_end": 0,
  "icd10_code": "D69.6",
  "snomed_rxnorm": "302215000",
}
```

`risk_service.calculate_hybrid_risk` and
`disease_ml_service.run_inference` both consume this shape and only look at
`entity_type == "LAB_PARAMETER"` with a non-null `numeric_value`. Any change to
this contract affects four consumers.

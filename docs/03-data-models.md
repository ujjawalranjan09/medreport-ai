# 03 — Data Models & Schemas

Covers `backend/app/models/entities.py` (12 SQLAlchemy tables),
`backend/app/schemas/schemas.py` (Pydantic request/response models) and
`backend/app/schemas/disease_ml.py` (the v2 disease-ML result schema).

---


> **Historical note (risk-plan revision):** the values below predate the deterministic-rules migration. Current serving path: vendored critical rules (`triage_index`, rule-only, not a probability) + gated heads; `composite_score` is a deprecated mirror for one release and legacy rows are labelled `synthetic-xgboost-retired`. See `docs/16-risk-triage.md`.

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
| `file_uri` | String(500) | local path or `s3://` URI (encrypted blob) |
| `file_sha256` | String(64) nullable, indexed | SHA-256 of the plaintext upload bytes |
| `idempotency_key` | String(128) nullable, unique | `Idempotency-Key` header value; partial-unique in PG |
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
| `queue_state` | String(50) | `PENDING`, `IN_PROGRESS`, `RETRYING`, `SUCCESS`, `DEAD_LETTER`, `FAILED` |
| `attempt_count` | Integer, default 0, NOT NULL | attempts so far |
| `max_attempts` | Integer, default 3, NOT NULL | retry ceiling before dead-lettering |
| `worker_task_id` | String(128) nullable | Celery task id (null in inline mode) |
| `next_retry_at` | DateTime(tz) nullable | backoff schedule |
| `dead_lettered_at` | DateTime(tz) nullable | when the job exhausted retries |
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
| `qc_verified` | Boolean, default false | HITL-verified cell (`PATCH /reports/{id}/qc/entities`) |
| `qc_edited_by` | String(36) nullable | user who verified/edited the cell |
| `original_raw_value` | String(100) nullable | pre-edit raw value, set on first QC edit |

`entity_type = "ANATOMICAL_SITE"` is documented in the schema comments but is
never produced by the current extractors.

### 2.7 `risk_assessments`

| Column | Type | Notes |
|---|---|---|
| `assessment_id` | String(36) PK | |
| `report_id` | FK, unique | |
| `rule_score` | Float nullable | 0–100 deterministic rule severity; null when abstained |
| `xgb_score` | Float nullable | retired synthetic score; always null for new rows (`synthetic-xgboost-retired`) |
| `composite_0_100` | Float nullable | deprecated mirror of the composed triage index; not a probability |
| `triage_index` | Float nullable | rule-only index (not a probability) |
| `triage_level` | String(50) nullable | composed overall level (`routine`/`soon`/`urgent`/`critical`/`unknown`) |
| `rule_status`, `table_version`, `rule_coverage` (JSON), `rule_flags` (JSON) | nullable | deterministic-rules provenance (see [16](16-risk-triage.md)) |
| `abstained` | Boolean, default false | incomplete panel — no overall triage issued |
| `provenance` | JSON nullable | legacy/synthetic markers for pre-migration rows |
| `model_versions` | JSON nullable | immutable snapshot `{head: {version, artifact_sha256, mode, regulatory_class}}` + rules table (see [18](18-regulatory-cdsco.md)) |
| `regulatory_classification` | String(64), default `NON_DEVICE_CDS_AND_SHADOW_SAMD` | CDSCO framing of the assessment |
| `risk_tier` | String(50) | `Low`, `Moderate`, `High`, `Critical` |
| `rule_triggers` | JSON | human-readable strings |
| `gemini_insights` | JSON nullable | narrative payload **and** cached `disease_ml_results` |
| `clinician_notes` | Text nullable | |
| `clinician_signed_off` | Boolean | |
| `signed_off_by` | FK `users.user_id` nullable | |
| `signed_off_at` | DateTime(tz) nullable | |
| `created_at` | DateTime(tz) | |

`gemini_insights` is overloaded: it holds both the Gemini narrative object and
the cached disease-model output under `disease_ml_results` — today the full v2
envelope (`schema_version`, `models`, `rollup`, `moe`, `demographics`, plus the
deprecated flat keys) — with the roll-up also mirrored into
`disease_ml_rollup`. Readers must tolerate either shape: a pre-registry v1 blob
has no `schema_version`, and the report-detail endpoint recomputes those.

### 2.8 `shap_explanations`

| Column | Type | Notes |
|---|---|---|
| `shap_id` | String(36) PK | |
| `assessment_id` | FK | |
| `feature_name` | String(100) | |
| `feature_value` | Float | |
| `shap_value` | Float | marginal contribution |
| `rank_order` | Integer | 1 = most important |

Top-6 features only; legacy rows were computed on the retired synthetic risk model (labelled `synthetic-xgboost-retired`); new rows carry none.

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
| `action_type` | String(100) | `UPLOAD`, `VIEW`, `DE_ID`, `INFERENCE`, `SIGN_OFF`, `ALERT_ACK`, `CONSENT_CHANGE`, `FHIR_EXPORT`, `LOGIN`, `REGISTER`, `PATIENT_CREATE`, `HITL_OCR_QC`, `CLINICIAN_OVERRIDE`, `ABDM_ABHA_LINK`, `ABDM_HIP_PUSH`, `ABDM_CONSENT`, `ABDM_CONSENT_REVOKE` |
| `resource_ref` | String(255) | e.g. `report:<uuid>` |
| `details` | JSON | `{raw_payload, meta}` |
| `timestamp` | DateTime(tz) | |
| `prev_hash` | String(64) | previous `record_hash` |
| `record_hash` | String(64) | `SHA256(prev_hash || payload)` |

No `UPDATE`/`DELETE` protection exists at the database level; append-only is a
convention enforced by there being no update code path.

---

### 2.12 `phi_token_vault`

| Column | Type | Notes |
|---|---|---|
| `vault_id` | String(36) PK | UUID |
| `report_id` | String(36) FK unique, indexed | one vault row per report, cascade delete |
| `ciphertext` | LargeBinary | `nonce(12) \| AES-256-GCM(DEK, JSON payload, aad=report_id)`; payload = `{version, deidentified_text, tokens}` |
| `wrapped_dek` | LargeBinary | per-report DEK wrapped by local KEK or AWS KMS |
| `key_provider` | String(32) | `local` or `aws_kms` |
| `kek_id` | String(255) indexed | active key id / KMS ARN at write time |
| `token_count` | Integer | number of PHI tokens (no plaintext columns) |
| `created_at`, `rotated_at` | DateTime(tz) | `rotated_at` set on DEK re-wrap |

Generated by `Base.metadata.create_all()`; production DDL:
`backend/app/migrations/001_phi_token_vault.sql`. Rotation:
`python -m app.cli.rotate_phi_vault` (re-wraps DEKs only, ciphertext untouched).

### 2.13 `clinician_overrides`

| Column | Type | Notes |
|---|---|---|
| `override_id` | String(36) PK | |
| `assessment_id` | FK `risk_assessments.assessment_id`, indexed | |
| `clinician_id` | FK `users.user_id` | the overriding doctor |
| `original_risk_tier` / `overridden_risk_tier` | String(50) | model tier vs clinician tier (original never mutated) |
| `original_triage_level` / `overridden_triage_level` | String(50) nullable | composed level before/after |
| `reason_code` | String(50) | `CLINICAL_CONTEXT`, `OCR_ARTIFACT`, `LAB_ERROR`, `GUIDELINE_EXCEPTION`, `OTHER` |
| `rationale` | Text | required free text |
| `model_versions_snapshot` | JSON nullable | copy of the assessment snapshot at override time |
| `created_at` | DateTime(tz) | |

Created by `POST /reports/{report_id}/override` (doctor only); see
[04 §2](04-api-reference.md). DDL: migration `004_clinical_workflow_governance.sql`.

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

### 4.1 Disease-ML schemas — `schemas/disease_ml.py`

These types describe the v2 inference envelope stored inside
`RiskAssessment.gemini_insights["disease_ml_results"]` and surfaced on report
responses as `disease_ml` (re-exported through `schemas/schemas.py`, whose
`RiskAssessmentDetail` declares `disease_ml: Optional[DiseaseMLResults]` plus the
deprecated `dengue_prediction` / `malaria_prediction` dicts). Every model uses
`extra="allow"`: heads emit advisory fields the schema does not declare, and
dropping them would delete the honesty machinery (`triage_escalation`, notes,
partial-score flags) the layer exists to surface.

`DiseaseMLResults` (the envelope):

| Field | Notes |
|---|---|
| `schema_version` | `"2.0"`; a cached blob without it is v1 |
| `models` | `Dict[key, DiseaseModelResult]`, one block per registry key; the `key` field is filled from the mapping name |
| `rollup` | `DiseaseRollup` — see below |
| `moe` | `MoESummary` — see below; **Optional**, and `None` on a blob cached before the MoE router existed, which is why readers treat it as absent-allowed rather than recomputing |
| `demographics` | Age/sex resolved for this run (header block or patient profile) |
| `screened_models` | Sorted list of keys that ran |
| `legacy` | v1 flat keys (e.g. `dengue`, `malaria`, `predicted_grade`, `combined_grade`) preserved by `from_any()` for old readers |

`DiseaseModelResult` (one per model block): `status`
(`ok` / `insufficient_data` / `disabled` / `error` — the `STATUS_*` constants in
`ml/base.py`), `triage_level` (`routine` / `soon` / `urgent`, from
`ml/base.TRIAGE_LEVELS`; `None` when not scored), `probability` (calibrated,
floored; `None` for deterministic guideline equations),
`calibrated_probability`, `predicted_class` (the `triage_map` key),
`predicted_class_label` (the same decision in words, for display),
`class_probabilities`,
`operating_point`, `shap` (`ShapTerm[]`), `ratios`, `computed` (label-style
derived scores, e.g. FIB-4), `alerts`, `missing_required`, `coverage`,
`feature_units`, `held_out_covariates`, `model_card_url`, `disclaimer`,
`triage_escalation`, `legacy` (the untouched pre-registry block for dengue
and malaria), and the MoE stage metadata `routing` (`RoutingBlock` — what the
panel offered this expert) and `confirmation` (`ConfirmationBlock` — what the
router decided about its answer). Those two are typed as plain `dict`s on the
model because both classes are declared after it; both are `Optional` and
absent on a blob cached before the router existed.

`DiseaseRollup`: `triage_level` (highest level among `status == "ok"` blocks;
`None` when nothing scored — an absent result is never read as `routine`),
`drivers` (every head at that level), `scored` / `not_scored` (`disabled`, the subset
`ML_ENABLED_MODELS` left out, is listed in both), `levels`,
`escalated_by_measured_value`, `method`, `note`, `disclaimer`,
`schema_version`.

The MoE classes (`moe_router.py` is the producer; see
[docs/10-disease-service.md](10-disease-service.md) §5.5):

`MoESummary` (the envelope's `moe` block): `schema_version` (`"1.0"` — the MoE
block versions itself; the *envelope* stays `"2.0"` because `reports.py` uses
that value as the cache-freshness trigger), `confirmed_conditions`
(`ConfirmedCondition[]`, sorted urgent → soon, then confidence descending with
`None` last, then key), `overall_triage` (`rollup.triage_level` verbatim, so the
two can never disagree), `overall_risk_summary` (the co-detection sentence:
`"Co-detection: A (…) + B (…)"` for ≥ 2 confirmations, `"Name (class)"` for 1,
`"No condition confirmed"` for 0), `co_detections` (count), `active_experts`,
`skipped_experts` (`{key: {missing_required, coverage}}` — the panel was too
thin), `disabled_experts` (the deployment switched the head off; never shares a
list with `skipped_experts`), `errored_experts`, `routing`
(`Dict[key, RoutingBlock]`), `method`, `note`, `disclaimer`.

`ConfirmedCondition`: `key`, `display_name`, `triage_level`, `confidence`,
`predicted_class_label`, `basis`.

`ConfirmationBlock` (nested in each model block): `confirmed`, `confidence`,
`basis`, `triage_level`, `predicted_class_label`,
`escalated_by_measured_value`. `confirmed` means `status == "ok"` and the head's
**final** `triage_level` (after any `triage_escalation`) is `soon` or `urgent` —
the head's own `triage_map` placed the finding above routine, **not** that the
condition is present (`thyroid_nhanes` deliberately maps subclinical hypo- and
hyperthyroidism to `routine`, so those are detections that do not confirm).
`confidence` is the block's probability and stays `None` for a deterministic
guideline equation; `basis` names the rule that decided (`who-grade:2`,
`calibrated-threshold@0.42`, `calibrated-probability`, `guideline-category:high`,
`not-scored:insufficient_data`).

`RoutingBlock`: `activated_by` (marker analytes the report actually carries a
value for — declaring a feature is not activation), `text_markers` (phrases
matched in the requisition text; context only, nothing here triggers a head),
`priority` (display order, `None` until assigned), `eligible` (did the panel
feed this head), `gate` (`"panel-complete"` | `"not-run: missing X"` |
`"not enabled: absent from ML_ENABLED_MODELS"` |
`"unavailable: artifact or import failed"`), `display_name`. The stage is
**advisory**: `priority` ranks and explains and never suppresses an eligible
expert — every panel-complete head runs.

`run_inference` additionally mirrors `moe`, `confirmed_conditions` and
`overall_risk_summary` as flat top-level keys so a reader that only walks the
legacy keys still sees every confirmed condition. The legacy `overall_risk`
string is untouched and keeps its dengue-only meaning;
`overall_risk_summary` is the field new code should read.

Deprecated aliases: the top-level `dengue`, `malaria`, `predicted_grade`,
`combined_grade` and `malaria_*` keys still ride in the stored blob for one
release; `combined_grade` is specifically `max(dengue_grade, malaria_grade)` over
the two WHO 0–3 heads only, and `rollup.triage_level` is the field new code
should read.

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

`run_inference` additionally takes `extracted_text` (keyword screening, malaria
species hint, header-block age/sex), `demographics` (patient-profile age/sex,
which outrank the text) and `previous_reports` (prior lab_dict snapshots, used
for the platelet-trend annotation). Inside, the entities are built twice: a
legacy alias-mapped dict goes to the dengue/malaria adapters, and a canonical
dict — alias → unit conversion → plausibility drop via `ml/features/` — goes to
every other registry head.

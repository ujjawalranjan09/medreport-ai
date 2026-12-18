# 01 — System Overview

## 1. What the system does

MedReport AI turns an unstructured laboratory report — a scanned PDF, a photo of
a printed report, a DOCX, an XLSX, or plain text — into a structured, risk-scored,
explainable clinical record.

The pipeline has four analytical layers, applied in order:

| Layer | What it decides | Where |
|---|---|---|
| Deterministic panic rules | Is any value immediately life-threatening? | `services/risk_service.py::evaluate_rules` |
| Deterministic rule triage | Rule severity + triage index (not a probability); the retired synthetic XGBoost head (`xgb_score`) is always null for new rows | `services/risk_service.py`, `ml/rule_triage.py`, `ml/critical_values.py` (see 16) |
| Registry disease panel | Per-head triage level (`routine` / `soon` / `urgent`) for every enabled model, rolled up into one level | `ml/registry.py` (10 keys), `ml/rollup.py`, `ml/disease_ml_service.py` — DengueNet/MalariaNet grades survive only as deprecated aliases |
| Gemini narrative layer | Clinician summary + patient-friendly explanation | `services/gemini_service.py` |

All four are persisted with the report and shown in the UI. Gemini is optional:
a deterministic rules-based fallback produces the narrative when every model in
the failover cascade fails.

## 2. Architecture

```
React SPA (Vite :5173)
   │  routes: / · /login · /doctor · /lab · /patient · /audit
   │  /api/v1 proxy → :8001
   ▼
FastAPI application (:8001)
   ├── routers/auth.py       register / login / me
   ├── routers/reports.py    upload / list / compare / detail / summary PDF / sign-off / FHIR / re-analysis
   ├── routers/clinical.py  consent / biomarker + risk trends / alerts / audit / patients
   ├── routers/ml.py        metadata · cards/{key} · regulatory-status · drift-summary
   ├── routers/abdm.py      ABDM gateway M1 ABHA link · M2 HIP push · M3 consent artefact
   └── WS /ws/alerts/{doctor_id}
   │
   ├── worker (inline BackgroundTasks | Celery) → services/pipeline_worker.py
   │       ├── core/encryption.py      decrypt
   │       ├── services/ocr_service.py  OpenCV + Tesseract
   │       ├── services/gemini_service.py  text-only extraction (gated)
   │       ├── services/deid_service.py    PHI tokenization
   │       ├── services/ner_service.py     ontology extraction
   │       ├── services/risk_service.py    deterministic rules only; snapshot {model version, artifact sha, mode, class} → risk_assessments.model_versions
   │       ├── ml/disease_ml_service.py    registry-driven models → v2 envelope + triage roll-up
   │       ├── services/gemini_service.py  narratives
   │       └── services/audit_service.py   hash-chained log
   │
   └── PostgreSQL 16 (12 tables, SQLAlchemy 2 ORM)
```

## 3. Request lifecycle (upload → result)

1. `POST /api/v1/reports/upload` with a bearer token, a file, `patient_id` and
   optional `ocr_lang`.
2. Router checks a `GRANTED` `ConsentRecord` exists for the patient (403 if not).
3. File is read into memory; anything over **50 MB** is rejected.
4. Bytes are encrypted with AES-256-GCM and written to
   `storage/encrypted_reports/<report_id>.enc`.
5. `LabReport(status="QUEUED")` and `AnalysisJob(queue_state="PENDING")` rows are
   created, an `UPLOAD` audit entry is appended, and the response returns
   `report_id` + `job_id`.
6. The job is enqueued — inline `BackgroundTasks` by default, or Celery (`reports` queue, ack-late + retry/DLQ) when `TASK_QUEUE_MODE=celery`; `process_report_pipeline(report_id)` runs in the
   same process, after the response is returned.
7. The worker decrypts to a temp file, OCRs, extracts parameters, de-identifies,
   runs NER, scores risk, runs every enabled model in the lazy ML registry (ten
   known keys; heads abstain when the panel lacks their required features) and
   computes the triage roll-up, asks Gemini for the narrative, and persists
   entities, assessment, SHAP rows and alerts.
8. Report becomes `COMPLETED`, or `MANUAL_REVIEW` if OCR confidence < 75 %, or
   `FAILED` on exception.
9. The SPA refetches `GET /api/v1/reports` and, for the selected report,
   `GET /api/v1/reports/{id}` on mount, tab switch and explicit refresh — there
   is no polling loop.

The default queue is in-process (inline); set `TASK_QUEUE_MODE=celery` for the durable Celery+Redis worker (`backend/app/worker/`). `REDIS_URL` is
configured but unused. Consequence: work runs inside the API process, so a
restart mid-job leaves `PROCESSING` rows behind.

For a step-by-step local setup, see
[15-getting-started.md](15-getting-started.md).

## 4. Roles

| Role | Capabilities |
|---|---|
| `doctor` | Upload, list all reports, view any report, sign off, FHIR export, acknowledge alerts, audit verify/logs, create patients |
| `lab_staff` | Upload, list all reports, view any report, FHIR export, list/create patients |
| `patient` | Upload for self, list and view own reports only, manage own consent, view own trends |
| `compliance` | Read-only risk dashboard, FHIR export, audit verify/logs |

Enforcement is split: `require_role(...)` guards routes, and inline ownership
checks restrict patients to their own `patient_id`. Database row-level security
is *attempted* via `set_rls_context()` but no RLS policies are defined in the
repository, so application checks are the real boundary.

## 5. Repository map

```
medreport ai/
├── backend/
│   ├── seed_data.py                  demo users/patients/consents
│   ├── test_pipeline_e2e.py          end-to-end script
│   ├── check_reports_api.py          ad-hoc API smoke test
│   └── app/
│       ├── main.py                   FastAPI app, CORS, routers, WebSocket
│       ├── core/                     config, database, security, encryption, deps
│       ├── models/entities.py        12 SQLAlchemy tables (+ clinician_overrides)
│       ├── schemas/schemas.py        Pydantic request/response models
│       ├── schemas/disease_ml.py     v2 disease-ML envelope schemas
│       ├── routers/                  auth, reports, clinical, ml, abdm
│       ├── worker/                   celery_app.py + tasks.py (queue state machine, DLQ)
│       ├── services/                 OCR, deid, NER, risk, Gemini, FHIR, PDF, audit, alerts, pipeline
│       └── ml/                       lazy model registry (10 keys), base/rollup contracts,
│                                     dengue + malaria models, lab heads, calculators, labels,
│                                     features/, training/, data_pipeline/, artifacts/
├── frontend/
│   ├── vite.config.ts                dev proxy → 127.0.0.1:8001
│   └── src/
│       ├── App.tsx                   shell/router only (~700 lines)
│       ├── pages/DoctorDashboard.tsx · LabDashboard.tsx · PatientPortal.tsx · AuditDashboard.tsx
│       ├── api/                        client.ts + reports.ts (typed fetch, QC/override)
│       ├── pages/                    public landing (/) and sign-in (/login)
│       ├── auth/session.ts           token storage + role → workspace table
│       └── styles/theme.css          design tokens, both themes
├── tests/                            conftest.py + 34 test_*.py modules (registry, rollup, labels,
│                                     feature layer, API, pipeline…), tests/golden/ golden files
├── docs/                             this documentation set
├── storage/encrypted_reports/        AES-GCM ciphertext
├── tessdata/                         eng + hin traineddata
└── DOCUMENTATION.md                  single-file reference
```

## 6. Technology stack

| Layer | Technology |
|---|---|
| Web | FastAPI ≥ 0.115, Uvicorn ≥ 0.30, Pydantic 2 |
| DB | PostgreSQL 16, SQLAlchemy 2 (`psycopg2-binary`) |
| Auth | PyJWT (HS256), passlib + bcrypt |
| Crypto | `cryptography` — AES-256-GCM |
| OCR | Tesseract 5.4 via pytesseract, OpenCV, pdf2image, PyMuPDF, pypdf |
| Office | python-docx, openpyxl |
| ML | scikit-learn, XGBoost, LightGBM, CatBoost, SHAP, NumPy, Pandas, joblib |
| LLM | `google-genai` (Gemini 2.5 / 3.x flash family) |
| Interop | FHIR R4 bundles built as dicts (no validator dependency at runtime) |
| Frontend | React 19, TypeScript, Vite 6, Recharts 2, lucide-react, Tailwind CDN |

## 7. Data stores

| Store | Contents | Lifetime |
|---|---|---|
| PostgreSQL | Users, patients, consents, reports, jobs, entities, assessments, SHAP rows, alerts, FHIR exports, audit log | Persistent |
| `storage/encrypted_reports/` (local) or S3/MinIO bucket (`STORAGE_BACKEND=s3`, `s3://` URIs) | AES-256-GCM ciphertext per report | Persistent |
| `backend/app/ml/*_model_cache.pkl` | Trained model + metrics + explainers | Persistent, invalidated by version/data signature |
| De-identification token vault | Token → original PHI | **Encrypted DB vault** (`phi_token_vault`, envelope encryption, audited re-identification) |
| External LLM gate | `EXTERNAL_LLM_MODE` | `disabled` default (zero egress); opt-in `redacted_text` |
| Gemini | De-identified text only, only when `EXTERNAL_LLM_MODE=redacted_text` | External |

## 8. Failure philosophy

- OCR failure → falls back to English-only OCR, then to native text extraction
  for PDFs.
- Gemini failure → deterministic rules-based narrative, `model` field reports
  `"Clinical Rules Fallback Engine"`.
- Disease model failure → the individual registry head reports `status:
  "error"` (or abstains with `insufficient_data`) inside its `models` block and
  is excluded from the triage roll-up; a head whose artifact is missing reports
  `disabled`. The rest of the pipeline continues.
- Pipeline exception → transaction rollback, job `FAILED`, report `FAILED`,
  `error_message` stored.

The pipeline deliberately prefers a degraded result over a failed request, with
the exception that a missing consent always blocks upload.

## 9. Where to go next

- Backend internals: [02-backend-core.md](02-backend-core.md)
- Database and payload shapes: [03-data-models.md](03-data-models.md)
- Endpoints: [04-api-reference.md](04-api-reference.md)
- Pipeline step by step: [05-report-pipeline.md](05-report-pipeline.md)

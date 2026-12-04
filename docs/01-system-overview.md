# 01 — System Overview

## 1. What the system does

MedReport AI turns an unstructured laboratory report — a scanned PDF, a photo of
a printed report, a DOCX, an XLSX, or plain text — into a structured, risk-scored,
explainable clinical record.

The pipeline has four analytical layers, applied in order:

| Layer | What it decides | Where |
|---|---|---|
| Deterministic panic rules | Is any value immediately life-threatening? | `services/risk_service.py::evaluate_rules` |
| Hybrid tabular risk model | What is the overall 0–100 risk tier? | `services/risk_service.py` (XGBoost + rule blend) |
| Disease-specific ensembles | Dengue grade 0–3, malaria grade 0–3 | `ml/dengue_model.py`, `ml/malaria_model.py` |
| Gemini narrative layer | Clinician summary + patient-friendly explanation | `services/gemini_service.py` |

All four are persisted with the report and shown in the UI. Gemini is optional:
a deterministic rules-based fallback produces the narrative when every model in
the failover cascade fails.

## 2. Architecture

```
React SPA (Vite :5173)
   │  /api/v1 proxy → :8001
   ▼
FastAPI application (:8001)
   ├── routers/auth.py       register / login / me
   ├── routers/reports.py    upload / list / detail / sign-off / FHIR / re-analysis
   ├── routers/clinical.py   consent / trends / alerts / audit / patients
   └── WS /ws/alerts/{doctor_id}
   │
   ├── BackgroundTasks → services/pipeline_worker.py
   │       ├── core/encryption.py      decrypt
   │       ├── services/ocr_service.py  OpenCV + Tesseract
   │       ├── services/gemini_service.py  multimodal extraction
   │       ├── services/deid_service.py    PHI tokenization
   │       ├── services/ner_service.py     ontology extraction
   │       ├── services/risk_service.py    rules + XGBoost + SHAP
   │       ├── ml/disease_ml_service.py    dengue + malaria
   │       ├── services/gemini_service.py  narratives
   │       └── services/audit_service.py   hash-chained log
   │
   └── PostgreSQL 16 (11 tables, SQLAlchemy 2 ORM)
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
6. FastAPI `BackgroundTasks` runs `process_report_pipeline(report_id)` in the
   same process, after the response is returned.
7. The worker decrypts to a temp file, OCRs, extracts parameters, de-identifies,
   runs NER, scores risk, runs both disease models, asks Gemini for the narrative,
   and persists entities, assessment, SHAP rows and alerts.
8. Report becomes `COMPLETED`, or `MANUAL_REVIEW` if OCR confidence < 75 %, or
   `FAILED` on exception.
9. The SPA polls `GET /api/v1/reports` and loads
   `GET /api/v1/reports/{id}` for the detail view.

There is no external queue: no Redis or Celery worker is used. `REDIS_URL` is
configured but unused. Consequence: work runs inside the API process, so a
restart mid-job leaves `PROCESSING` rows behind.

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
│       ├── models/entities.py        11 SQLAlchemy tables
│       ├── schemas/schemas.py        Pydantic request/response models
│       ├── routers/                  auth, reports, clinical
│       ├── services/                 OCR, deid, NER, risk, Gemini, FHIR, audit, alerts, pipeline
│       └── ml/                       dengue + malaria models, loaders, benchmarks
├── frontend/
│   ├── vite.config.ts                dev proxy → 127.0.0.1:8001
│   └── src/App.tsx                   entire SPA (~2,165 lines)
├── tests/                            test_pipeline.py, test_malaria_model.py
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
| `storage/encrypted_reports/` | AES-256-GCM ciphertext per report | Persistent |
| `backend/app/ml/*_model_cache.pkl` | Trained model + metrics + explainers | Persistent, invalidated by version/data signature |
| De-identification token vault | Token → original PHI | **In-memory only**, lost on restart |
| Gemini | De-identified text and, for multimodal extraction, the decrypted document bytes | External |

## 8. Failure philosophy

- OCR failure → falls back to English-only OCR, then to native text extraction
  for PDFs.
- Gemini failure → deterministic rules-based narrative, `model` field reports
  `"Clinical Rules Fallback Engine"`.
- Disease model failure → error captured in `malaria` / `dengue` sub-object; the
  rest of the pipeline continues.
- Pipeline exception → transaction rollback, job `FAILED`, report `FAILED`,
  `error_message` stored.

The pipeline deliberately prefers a degraded result over a failed request, with
the exception that a missing consent always blocks upload.

## 9. Where to go next

- Backend internals: [02-backend-core.md](02-backend-core.md)
- Database and payload shapes: [03-data-models.md](03-data-models.md)
- Endpoints: [04-api-reference.md](04-api-reference.md)
- Pipeline step by step: [05-report-pipeline.md](05-report-pipeline.md)

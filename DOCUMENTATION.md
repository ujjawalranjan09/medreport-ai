# MedReport AI — Complete Technical Documentation

> AI-Based Medical Report Analysis, Risk Scoring & Clinical Triage Platform
>
> **Project ID:** 2026-27-AIML-25
> **Institution:** Swami Keshwanand Institute of Technology, Management & Gramothan (SKIT), Jaipur
> **Affiliation:** Rajasthan Technical University (RTU), Kota
> **Session:** 2026-27
> **Version:** 1.0.0

---

## Table of Contents

1. [Overview](#1-overview)
2. [Feature Summary](#2-feature-summary)
3. [Technology Stack](#3-technology-stack)
4. [Repository Layout](#4-repository-layout)
5. [System Architecture](#5-system-architecture)
6. [Getting Started](#6-getting-started)
7. [Configuration & Environment Variables](#7-configuration--environment-variables)
8. [Database Schema](#8-database-schema)
9. [API Reference](#9-api-reference)
10. [Report Processing Pipeline](#10-report-processing-pipeline)
11. [Machine Learning Subsystems](#11-machine-learning-subsystems)
12. [Gemini LLM Integration](#12-gemini-llm-integration)
13. [Security, Privacy & Compliance](#13-security-privacy--compliance)
14. [Frontend Application](#14-frontend-application)
15. [Testing & Verification](#15-testing--verification)
16. [Utility Scripts](#16-utility-scripts)
17. [Known Limitations & Gaps](#17-known-limitations--gaps)
18. [Troubleshooting](#18-troubleshooting)
19. [Glossary](#19-glossary)

---

## 1. Overview

**MedReport AI** is a full-stack clinical AI platform that converts unstructured laboratory reports (CBC, lipid profile, blood glucose, renal function, dengue serology, malaria tests) into structured, risk-scored, explainable clinical summaries.

The system combines four analytical layers:

1. **Deterministic clinical panic rules** — auditable thresholds for immediately life-threatening values.
2. **Hybrid tabular risk model** — XGBoost classifier blended with the rule score, explained with SHAP.
3. **Disease-specific ensembles** — DengueNet v5 (calibrated dual-expert penta-ensemble) and MalariaNet v2.2 (dual-stage, six real cohorts).
4. **Gemini LLM narrative layer** — clinician-facing summary and patient-friendly explanation, with a deterministic fallback when the API is unavailable.

It is built for the Indian regulatory context: **DPDP Act 2023** consent management, PHI de-identification, **ABDM/NDHM FHIR R4** interoperability, and an append-only SHA-256 hash-chained audit trail.

### Team

| Role | Name |
|---|---|
| Mentor | Hari Mohan Bhati (Dept. of Information Technology) |
| Coordinator | Dr. Priyanka Yadav (Dept. of Information Technology) |
| Student | Ujjawal Ranjan (23ESKIT179) |
| Student | Suffiyan Khan (23ESKIT169) |
| Student | Sumit Saini (23ESKIT170) |
| Student | Yash Goyal (23ESKIT187) |

---

## 2. Feature Summary

| # | Capability | Implementation |
|---|---|---|
| 1 | Multi-format ingestion (PDF, PNG, JPG, DOCX, XLSX, TXT, CSV) up to 50 MB | `routers/reports.py`, `services/ocr_service.py` |
| 2 | AES-256-GCM encryption at rest for every uploaded file | `core/encryption.py` |
| 3 | OpenCV preprocessing (grayscale, denoise, CLAHE, adaptive threshold, deskew) | `services/ocr_service.py` |
| 4 | Bilingual Hindi + English OCR via Tesseract 5.4 (`eng+hin`) | `services/ocr_service.py` |
| 5 | OCR quality control — flag confidence below 75 % for manual review | `services/ocr_service.py`, `pipeline_worker.py` |
| 6 | DPDP Act 2023 consent grant/revoke with purpose codes | `routers/clinical.py`, `ConsentRecord` |
| 7 | PHI de-identification with reversible token vault (names, Aadhaar, ABHA, phone, DOB, PIN) | `services/deid_service.py` |
| 8 | Clinical NER + ICD-10 / SNOMED CT / LOINC / RxNorm normalization | `services/ner_service.py` |
| 9 | Hybrid rule + XGBoost risk scoring, 4 tiers, SHAP TreeExplainer | `services/risk_service.py` |
| 10 | DengueNet v5 dual-expert penta-ensemble with 21 biomarkers and 7 engineered ratios | `ml/dengue_model.py`, `ml/data_loader.py` |
| 11 | MalariaNet v2.2 dual-stage detection + WHO severity staging on six real cohorts | `ml/malaria_model.py`, `ml/malaria_data_loader.py` |
| 12 | Gemini multimodal extraction + clinical narratives with model failover | `services/gemini_service.py` |
| 13 | Real-time critical alert WebSocket hub and clinician acknowledgement | `services/alert_service.py`, `routers/clinical.py` |
| 14 | Role-based dashboards: doctor, lab staff, patient, compliance | `frontend/src/App.tsx` |
| 15 | Longitudinal biomarker trends (HbA1c, LDL, creatinine, etc.) | `routers/clinical.py` |
| 16 | HL7 FHIR R4 `DiagnosticReportLab` + `Observation` bundle export | `services/fhir_service.py` |
| 17 | SHA-256 hash-chained audit log + integrity verification endpoint | `services/audit_service.py`, `routers/clinical.py` |
| 18 | Clinician sign-off workflow with notes | `routers/reports.py` |

---

## 3. Technology Stack

### Backend

| Layer | Technology |
|---|---|
| Web framework | FastAPI ≥ 0.115, Uvicorn ≥ 0.30 |
| Validation / settings | Pydantic ≥ 2.7, pydantic-settings ≥ 2.2 |
| ORM / database | SQLAlchemy ≥ 2.0, PostgreSQL 16 (`psycopg2-binary`) |
| Auth | PyJWT (HS256), passlib + bcrypt |
| Encryption | `cryptography` (AES-256-GCM) |
| OCR / imaging | Tesseract 5.4 via pytesseract, OpenCV, pdf2image, PyMuPDF, pypdf, Pillow |
| Office documents | python-docx (`docx`), openpyxl |
| Classical ML | scikit-learn, XGBoost, LightGBM, CatBoost, SHAP, NumPy, Pandas, joblib |
| Generative AI | `google-genai` (Gemini 2.5 / 3.x flash family) |
| Interoperability | `fhir.resources` ≥ 7.0 (bundles are hand-built dicts) |
| Reporting | reportlab, python-docx, openpyxl |
| Testing | pytest |

### Frontend

| Layer | Technology |
|---|---|
| UI | React 19 + TypeScript (strict mode disabled) |
| Build | Vite 6, `@vitejs/plugin-react` |
| Charts | Recharts 2 |
| Icons | lucide-react |
| Styling | Tailwind CSS via CDN (`cdn.tailwindcss.com`) + inline utility classes |
| State | React hooks + `localStorage` |

### Data & Models

| Artifact | Location |
|---|---|
| Dengue training cohorts (5 CSVs, ~4,242 train + 1,329 held-out) | `backend/app/ml/data/` |
| Trained model cache | `backend/app/ml/dengue_model_cache.pkl` |
| CatBoost training traces | `catboost_info/` |
| Tesseract language data (`eng`, `hin`) | `tessdata/` |
| Encrypted uploaded reports | `storage/encrypted_reports/` |

---

## 4. Repository Layout

```
medreport ai/
├── README.md                     # Original project overview
├── DOCUMENTATION.md              # This document
├── .env                          # GEMINI_API_KEY, GEMINI_MODEL
├── requirements.txt              # Python dependencies
├── package.json                  # Root JS metadata (frontend lives in frontend/)
│
├── backend/
│   ├── seed_data.py              # Demo users / patients / consents
│   ├── check_reports_api.py      # Ad-hoc API smoke script
│   ├── test_pipeline_e2e.py      # End-to-end pipeline script
│   └── app/
│       ├── main.py               # FastAPI app, CORS, routers, WebSocket
│       ├── core/
│       │   ├── config.py         # Settings + .env loading
│       │   ├── database.py       # Engine, session, RLS context
│       │   ├── deps.py           # JWT auth dependency + role guard
│       │   ├── encryption.py     # AES-256-GCM helpers
│       │   └── security.py       # bcrypt, JWT, SHA-256 hash chain
│       ├── models/entities.py    # 11 SQLAlchemy tables
│       ├── schemas/schemas.py    # Pydantic request/response models
│       ├── routers/
│       │   ├── auth.py           # register / login / me
│       │   ├── reports.py        # upload, list, detail, sign-off, FHIR, re-analysis
│       │   └── clinical.py       # consent, trends, alerts, audit, patients
│       ├── services/
│       │   ├── ocr_service.py    # preprocessing + Tesseract
│       │   ├── deid_service.py   # PHI redaction + token vault
│       │   ├── ner_service.py    # ontology catalog + entity extraction
│       │   ├── risk_service.py   # panic rules + XGBoost + SHAP
│       │   ├── gemini_service.py # multimodal extraction + narratives + failover
│       │   ├── fhir_service.py   # FHIR R4 bundle builder
│       │   ├── audit_service.py  # hash-chained audit log
│       │   ├── alert_service.py  # WebSocket alert hub
│       │   └── pipeline_worker.py# orchestrates the full analysis
│       └── ml/
│           ├── __init__.py
│           ├── data_loader.py    # multi-cohort loader + ratio engineering
│           ├── dengue_model.py   # DengueNet v5
│           ├── malaria_model.py  # MalariaNet v2.2
│           ├── malaria_data_loader.py
│           ├── data/malaria/     # six public cohorts + provenance README
│           ├── disease_ml_service.py # Dengue inference facade
│           ├── run_full_comparison_benchmark.py
│           ├── train_and_evaluate_new_cohort.py
│           ├── test_*_accuracy.py
│           └── data/             # CSV cohorts + dataset README
│
├── frontend/
│   ├── index.html                # Tailwind CDN + fonts
│   ├── vite.config.ts            # Dev proxy to backend
│   ├── tsconfig.json
│   └── src/
│       ├── main.tsx              # React root
│       └── App.tsx               # Entire SPA (~1,900 lines)
│
├── tests/test_pipeline.py        # Core unit/integration tests
├── storage/encrypted_reports/    # AES-GCM ciphertext files
├── tessdata/                     # eng.traineddata, hin.traineddata
├── sample_dengue_report.txt
├── generate_samples.py           # Builds synthetic PDF lab reports
├── generate_docx_report.py       # Generates the project report DOCX
├── ingest_test.py                # Injects sample PDFs into pipeline
└── test_*.py                     # Ad-hoc upload / Gemini / quota scripts
```

---

## 5. System Architecture

### 5.1 Component View

```
┌──────────────────────────────────────────────────────────────────────┐
│                        React SPA (Vite, :5173)                       │
│  Doctor │ Lab Staff │ Patient │ Audit/Compliance tabs                │
│  JWT in localStorage · Recharts · Tailwind CDN                       │
└───────────────────────────────┬──────────────────────────────────────┘
                                │  HTTP /api/v1 (dev proxy → :8001)
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│                      FastAPI application (:8000/8001)                │
│  CORS · OAuth2 bearer · role guards · WebSocket /ws/alerts/{id}      │
│                                                                      │
│  auth.py        reports.py                 clinical.py               │
│  ─────────      ─────────────              ─────────────             │
│  register       upload (encrypt+enqueue)   consent grant/revoke      │
│  login          list / detail              trends                     │
│  me             sign-off / FHIR            alerts / audit / patients  │
└───────┬───────────────────────┬──────────────────────┬───────────────┘
        │                       │                      │
        ▼                       ▼                      ▼
┌───────────────┐   ┌────────────────────────┐   ┌──────────────────┐
│ PostgreSQL 16 │   │ BackgroundTasks worker │   │  WebSocket hub   │
│ 11 tables     │   │ pipeline_worker.py     │   │ alert_service.py │
│ RLS context   │   └───────────┬────────────┘   └──────────────────┘
└───────────────┘               │
                                ▼
        ┌────────────────────────────────────────────────┐
        │ 1. AES-GCM decrypt  → temp file                │
        │ 2. OpenCV + Tesseract OCR (eng+hin)            │
        │ 3. Gemini multimodal lab extraction            │
        │ 4. PHI de-identification + token vault         │
        │ 5. Clinical NER + ontology normalization       │
        │ 6. Hybrid risk scoring + SHAP                  │
        │ 7. DengueNet v5 + MalariaNet inference         │
        │ 8. Gemini narratives (fallback: rules engine)  │
        │ 9. Persist entities/assessment/alerts/audit    │
        └────────────────────────────────────────────────┘
```

### 5.2 Request Lifecycle (Upload → Result)

1. Client posts multipart `file` + `patient_id` + `ocr_lang` with a bearer token.
2. Router verifies a `GRANTED` consent exists for the patient.
3. File is size-checked (≤ 50 MB), encrypted with AES-256-GCM, stored as `storage/encrypted_reports/<report_id>.enc`.
4. `LabReport` (`QUEUED`) + `AnalysisJob` (`PENDING`) rows are created; an `UPLOAD` audit entry is appended.
5. FastAPI `BackgroundTasks` invokes `process_report_pipeline(report_id)`.
6. The worker decrypts, OCRs, de-identifies, extracts entities, scores risk, runs disease models, fetches Gemini insights, and persists everything.
7. Status becomes `COMPLETED` (or `MANUAL_REVIEW` if OCR confidence < 75 %, `FAILED` on error).
8. The UI polls `GET /reports`; the client refreshes to see the result. (The WebSocket hub exists but is not connected by the current SPA.)

### 5.3 Role Matrix

| Capability | Doctor | Lab Staff | Patient | Compliance |
|---|---|---|---|---|
| Upload report | ✅ | ✅ | ✅ (own) | ❌ |
| List reports | all | all | own only | — |
| View report detail | ✅ | ✅ | own only | — |
| Sign off | ✅ | ❌ | ❌ | ❌ |
| FHIR export | ✅ | ✅ | ❌ | ✅ |
| Consent manage | ✅ | ✅ | ✅ | — |
| Trends | ✅ | ✅ | ✅ | — |
| Alerts list | ✅ | ✅ | ❌ | ❌ |
| Alert acknowledge | ✅ | ❌ | ❌ | ❌ |
| Audit verify/logs | ✅ | ❌ | ❌ | ✅ |
| Patient list/create | ✅ | ✅ | ❌ | ❌ |

> Note: the router-level matrix above is what the backend enforces. The UI additionally hides tabs by role.

---

## 6. Getting Started

### 6.1 Prerequisites

- Python 3.11+ (3.13 used in development)
- Node.js 20+ and npm
- PostgreSQL 16+ on `localhost:5432`
- Tesseract OCR 5.4+ with `eng` and `hin` trained data
  - Windows default: `C:\Program Files\Tesseract-OCR\tesseract.exe`
  - Project-local data: `tessdata/`
- Poppler (for `pdf2image`) or PyMuPDF fallback
- A Gemini API key (optional for core pipeline; deterministic fallback is used if absent)

### 6.2 Database Preparation

```bash
createdb medreport_db
# Default DSN: postgresql://postgres@localhost:5432/medreport_db
```

Tables are auto-created on application startup by `Base.metadata.create_all(bind=engine)`.

### 6.3 Backend Setup

```bash
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash
pip install -r requirements.txt

# Seed demo accounts, patients and consent records
python -c "import sys; sys.path.insert(0, 'backend'); import seed_data; seed_data.seed()"

# Start the API
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8001 --reload
```

> **Port discrepancy:** the README documents port `8000`, but `frontend/vite.config.ts` proxies `/api` and `/ws` to `http://127.0.0.1:8001`. Use **8001** unless you also edit the Vite config. If you prefer 8000, update the proxy target.

Interactive API docs: <http://127.0.0.1:8001/docs>

### 6.4 Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. The SPA attempts an automatic demo login as `doctor@medreport.ai` on first load.

### 6.5 Production Build

```bash
cd frontend
npm run build        # tsc && vite build → frontend/dist
npm run preview
```

Serve `frontend/dist` behind any static host; point `/api` at the FastAPI instance.

### 6.6 Demo Credentials

| Role | Email | Password |
|---|---|---|
| Doctor | `doctor@medreport.ai` | `doctor123` |
| Lab Staff | `lab@medreport.ai` | `lab123` |
| Patient (critical profile) | `ramesh.kumar@gmail.com` | `patient123` |
| Patient (diabetic profile) | `sunita.verma@gmail.com` | `patient123` |

New patients registered by a doctor/lab staff member default to password `patient123`.

---

## 7. Configuration & Environment Variables

Settings live in `backend/app/core/config.py` and are loaded from the repository-root `.env` (and process environment). All values have defaults, several of which are **development secrets and must be overridden in production**.

| Variable | Default | Purpose |
|---|---|---|
| `PROJECT_NAME` | `MedReport AI` | API title |
| `PROJECT_ID` | `2026-27-AIML-25` | Academic project identifier |
| `VERSION` | `1.0.0` | API version |
| `API_V1_STR` | `/api/v1` | Router prefix |
| `GEMINI_API_KEY` | *hardcoded fallback key* | Google Gemini key — **replace** |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Primary model; fallback cascade is built in |
| `DATABASE_URL` | `postgresql://postgres@localhost:5432/medreport_db` | SQLAlchemy DSN |
| `JWT_SECRET` | *hardcoded dev secret* | HS256 signing key — **replace** |
| `JWT_ALGORITHM` | `HS256` | JWT algorithm |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `1440` (24 h) | Token lifetime |
| `AES_STORAGE_KEY` | 64-hex dev key | AES-256-GCM key (first 32 bytes used) |
| `UPLOAD_DIR` | `storage/encrypted_reports` | Ciphertext storage |
| `TESSERACT_CMD` | `C:\Program Files\Tesseract-OCR\tesseract.exe` | OCR binary |
| `TESSDATA_DIR` | `tessdata/` | Trained data directory |
| `REDIS_URL` | `redis://localhost:6379/0` | Reserved; no worker currently uses it |

`.env` in this repository contains `GEMINI_API_KEY` and `GEMINI_MODEL`.

> **Security warning:** rotate `JWT_SECRET`, `AES_STORAGE_KEY`, and the Gemini key before any deployment. Never commit real keys.

---

## 8. Database Schema

All primary keys are UUID strings (`String(36)`). Timestamps are timezone-aware UTC. Defined in `backend/app/models/entities.py`.

### 8.1 `users`

| Column | Type | Notes |
|---|---|---|
| `user_id` | String(36) PK | UUID |
| `full_name` | String(255) | required |
| `email` | String(255) unique, indexed | login identifier |
| `password_hash` | String(255) | bcrypt |
| `role` | String(50) | `doctor`, `lab_staff`, `patient`, `compliance` |
| `created_at` | DateTime(tz) | default now |

Relationships: 1:1 `Patient`, 1:N `LabReport` (uploader), 1:N `AuditLog`.

### 8.2 `patients`

| Column | Type | Notes |
|---|---|---|
| `patient_id` | String(36) PK | |
| `user_id` | FK `users.user_id`, unique | |
| `abha_token` | String(100), unique, nullable | ABDM ABHA address |
| `dob_year` | Integer, nullable | year only (privacy) |
| `sex` | String(20) | Male / Female / Other |
| `hospital_mrn` | String(100), unique, nullable | Medical Record Number |
| `created_at` | DateTime(tz) | |

### 8.3 `consent_records`

| Column | Type | Notes |
|---|---|---|
| `consent_id` | String(36) PK | |
| `patient_id` | FK `patients.patient_id` | |
| `purpose_code` | String(100) | default `CLINICAL_ANALYSIS_RISK_TRIAGE` |
| `status` | String(50) | `GRANTED`, `REVOKED`, `EXPIRED` |
| `granted_at` | DateTime(tz) | |
| `revoked_at` | DateTime(tz), nullable | |

### 8.4 `lab_reports`

| Column | Type | Notes |
|---|---|---|
| `report_id` | String(36) PK | also used as ciphertext filename |
| `patient_id` | FK `patients.patient_id` | |
| `uploaded_by` | FK `users.user_id` | |
| `file_uri` | String(500) | path to `.enc` file |
| `original_filename` | String(255) | drives extension-based parsing |
| `ocr_lang` | String(50) | default `eng+hin` |
| `status` | String(50) | `QUEUED`, `PROCESSING`, `COMPLETED`, `MANUAL_REVIEW`, `FAILED` |
| `qc_flagged` | Boolean | low OCR confidence |
| `qc_reason` | String(255) | |
| `created_at` | DateTime(tz) | |

Relationships: 1:1 `AnalysisJob`, 1:1 `RiskAssessment`, 1:N `ClinicalEntity`, 1:N `FHIRExport`.

### 8.5 `analysis_jobs`

| Column | Type | Notes |
|---|---|---|
| `job_id` | String(36) PK | |
| `report_id` | FK, unique | |
| `queue_state` | String(50) | `PENDING`, `IN_PROGRESS`, `SUCCESS`, `FAILED` |
| `started_at`, `finished_at` | DateTime(tz) | |
| `latency_ms` | Integer | pipeline duration |
| `ocr_confidence` | Float | mean word confidence |
| `error_message` | Text | failure detail |

### 8.6 `clinical_entities`

| Column | Type | Notes |
|---|---|---|
| `entity_id` | String(36) PK | |
| `report_id` | FK | |
| `entity_type` | String(50) | `LAB_PARAMETER`, `DIAGNOSIS`, `MEDICATION`, `ANATOMICAL_SITE` |
| `parameter_name` | String(100) | canonical name |
| `raw_value` | String(100) | as printed |
| `numeric_value` | Float, nullable | qualitative tests use 1.0/0.0 |
| `unit` | String(50) | |
| `reference_low`, `reference_high` | Float | |
| `flag` | String(50) | `NORMAL`, `LOW`, `HIGH`, `CRITICAL_LOW`, `CRITICAL_HIGH` |
| `confidence` | Float | |
| `char_offset_start`, `char_offset_end` | Integer | provenance into source text |
| `icd10_code` | String(50) | diagnosis mapping |
| `snomed_rxnorm` | String(100) | LOINC/SNOMED/RxNorm mapping |

### 8.7 `risk_assessments`

| Column | Type | Notes |
|---|---|---|
| `assessment_id` | String(36) PK | |
| `report_id` | FK, unique | |
| `rule_score` | Float | 0–100 deterministic |
| `xgb_score` | Float | 0–100 model probability |
| `composite_0_100` | Float | blended final score |
| `risk_tier` | String(50) | Low / Moderate / High / Critical |
| `rule_triggers` | JSON | human-readable triggers |
| `gemini_insights` | JSON | narrative payload + `disease_ml_results` cache |
| `clinician_notes` | Text | sign-off note |
| `clinician_signed_off` | Boolean | |
| `signed_off_by` | FK `users.user_id` | |
| `signed_off_at` | DateTime(tz) | |
| `created_at` | DateTime(tz) | |

### 8.8 `shap_explanations`

| Column | Type | Notes |
|---|---|---|
| `shap_id` | PK | |
| `assessment_id` | FK | |
| `feature_name` | String(100) | |
| `feature_value` | Float | |
| `shap_value` | Float | marginal contribution |
| `rank_order` | Integer | 1 = most important |

### 8.9 `critical_alerts`

| Column | Type | Notes |
|---|---|---|
| `alert_id` | PK | |
| `assessment_id` | FK | |
| `doctor_id` | FK `users.user_id`, nullable | assignment |
| `parameter_name` | String(100) | |
| `severity` | String(50) | `CRITICAL`, `HIGH` |
| `message` | String(500) | |
| `created_at` | DateTime(tz) | |
| `ack_at`, `ack_by` | | acknowledgement |

### 8.10 `fhir_exports`

| Column | Type | Notes |
|---|---|---|
| `export_id` | PK | |
| `report_id` | FK | |
| `bundle_type` | String(50) | `DiagnosticReportLab` |
| `exported_by` | FK `users.user_id` | |
| `bundle_json` | JSON | full FHIR Bundle |
| `exported_at` | DateTime(tz) | |

### 8.11 `audit_logs`

| Column | Type | Notes |
|---|---|---|
| `log_id` | PK | |
| `actor_id` | FK `users.user_id`, nullable | null = system worker |
| `action_type` | String(100) | `UPLOAD`, `VIEW`, `DE_ID`, `INFERENCE`, `SIGN_OFF`, `ALERT_ACK`, `CONSENT_CHANGE`, `FHIR_EXPORT`, `LOGIN`, `REGISTER`, `SEED`, `PATIENT_CREATE` |
| `resource_ref` | String(255) | e.g. `report:<uuid>` |
| `details` | JSON | `{ raw_payload, meta }` |
| `timestamp` | DateTime(tz) | |
| `prev_hash` | String(64) | previous record hash |
| `record_hash` | String(64) | SHA-256 chain hash |

### Entity Relationship Summary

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

### Row-Level Security

`core/database.py::set_rls_context()` issues `SET LOCAL app.current_user_id` and `SET LOCAL app.current_role` for each authenticated request. `SET LOCAL` only applies inside a transaction and is silently rolled back if unavailable. Application-level filters in `reports.py` (patient sees only own reports) are the primary enforcement; database RLS policies themselves are not defined in this repository.

---

## 9. API Reference

Base URL: `http://127.0.0.1:8001`
Prefix: `/api/v1`
Auth: `Authorization: Bearer <JWT>` (OAuth2 password flow; `tokenUrl=/api/v1/auth/login`)

### 9.1 System

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/` | none | Service metadata: project, project_id, version, status, docs |
| WS | `/ws/alerts/{doctor_id}` | none (connection-level) | Receives JSON alert pushes; client pings kept alive |

### 9.2 Authentication — `/api/v1/auth`

#### `POST /auth/register`

Creates a user. Patients also get a `Patient` profile and a default granted consent.

Request:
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
Response `TokenResponse`:
```json
{
  "access_token": "<jwt>",
  "token_type": "bearer",
  "user": {
    "user_id": "...",
    "full_name": "Ramesh Kumar",
    "email": "ramesh@example.com",
    "role": "patient",
    "patient_id": "..."
  }
}
```
Errors: `400` email already registered.

#### `POST /auth/login`

```json
{ "email": "doctor@medreport.ai", "password": "doctor123" }
```
Returns `TokenResponse`. Errors: `401` incorrect credentials. Writes a `LOGIN` audit entry.

#### `GET /auth/me`

Returns the current user object (`user_id`, `full_name`, `email`, `role`, `patient_id`). Requires bearer token.

### 9.3 Reports — `/api/v1/reports`

#### `POST /reports/upload`

`multipart/form-data`:

| Field | Type | Required | Notes |
|---|---|---|---|
| `file` | file | yes | ≤ 50 MB; PDF, images, DOCX, XLSX, TXT, CSV |
| `patient_id` | string | yes | must have GRANTED consent |
| `ocr_lang` | string | no | default `eng+hin` |

Roles: `lab_staff`, `doctor`, `patient`.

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

Side effects: AES-256-GCM encryption, DB rows, `UPLOAD` audit, background pipeline task.

#### `GET /reports`

Lists visible reports, newest first. Patients see only their own. Each item:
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

#### `GET /reports/{report_id}`

Full detail. Patients may only read their own (`403` otherwise). Writes a `VIEW` audit entry. Response includes:

- `report_id`, `patient_id`, `patient_name`, `hospital_mrn`, `original_filename`, `status`
- `ocr_confidence`, `latency_ms`, `qc_flagged`, `qc_reason`
- `entities[]` — `entity_id`, `parameter_name`, `raw_value`, `numeric_value`, `unit`, `reference_low/high`, `flag`, `icd10_code`, `snomed_rxnorm`
- `risk_assessment` (nullable):
  - `assessment_id`, `rule_score`, `xgb_score`, `composite_score`, `risk_tier`
  - `rule_triggers[]`, `gemini_insights`, `dengue_prediction`, `malaria_prediction`
  - `shap_explanations[]` (`feature_name`, `feature_value`, `shap_value`, `rank_order`)
  - `critical_alerts[]` (`alert_id`, `parameter_name`, `severity`, `message`, `ack_at`)
  - `clinician_signed_off`, `clinician_notes`
- `dengue_prediction`, `malaria_prediction`, `created_at`

`dengue_prediction` is the combined disease-inference object (it contains both `.dengue` and `.malaria`); `malaria_prediction` is the MalariaNet v2.2 sub-object. If cached disease results are absent, the endpoint recomputes both models from stored entities and caches them.

#### `POST /reports/{report_id}/signoff`

Role: `doctor`. Body:
```json
{ "clinician_notes": "Reviewed. Admit for IV fluids and serial CBC." }
```
Sets `clinician_signed_off`, signer, timestamp; appends `SIGN_OFF` audit. Errors: `404`.

> ⚠️ Implementation gap: `reports.py` uses `datetime.now(timezone.utc)` in this handler but does not import `datetime`/`timezone`, so this endpoint currently raises `NameError` at runtime. Add `from datetime import datetime, timezone` to fix.

#### `GET /reports/{report_id}/fhir`

Roles: `doctor`, `lab_staff`, `compliance`. Builds and persists a FHIR R4 `Bundle` (`type: collection`) containing:

1. `Patient` (NDHM profile, name, gender, birth year)
2. One `Observation` per `LAB_PARAMETER` (LOINC code, valueQuantity, referenceRange, interpretation)
3. `DiagnosticReport` (LOINC `11502-2`, result references, conclusion with risk summary)

Writes `FHIR_EXPORT` audit. Returns the bundle JSON.

#### `POST /reports/{report_id}/analyze-gemini`

Re-runs Gemini clinical narrative plus DengueNet and MalariaNet inference on demand and caches the result in `risk_assessment.gemini_insights`. Patients may trigger only for their own reports. Returns `{ success, analysis, model }`.

### 9.4 Clinical, Consent & Governance — `/api/v1/clinical`

#### `GET /clinical/consent/{patient_id}`

Returns `ConsentRecord[]` for the patient. Patients are restricted to their own ID.

#### `POST /clinical/consent/grant`

```json
{ "patient_id": "...", "purpose_code": "CLINICAL_ANALYSIS_RISK_TRIAGE" }
```
Creates a `GRANTED` consent and writes `CONSENT_CHANGE` audit.

#### `POST /clinical/consent/{consent_id}/revoke`

Sets `status=REVOKED`, `revoked_at`; audits the change.

#### `GET /clinical/trends/{patient_id}`

Aggregates completed reports into time series for:
`Hemoglobin`, `Fasting Blood Sugar`, `HbA1c`, `Serum Creatinine`, `Total Cholesterol`, `LDL Cholesterol`.

Response:
```json
{
  "patient_id": "...",
  "biomarker_trends": {
    "HbA1c": [
      { "date": "2026-01-12", "value": 7.4, "unit": "%", "flag": "HIGH", "report_id": "..." }
    ]
  }
}
```

#### `GET /clinical/alerts`

Roles: `doctor`, `lab_staff`. Newest first; includes patient name, parameter, severity, message, created/ack times.

#### `POST /clinical/alerts/ack`

Role: `doctor`. Body `{ "alert_id": "..." }`. Sets `ack_at`/`ack_by`, writes `ALERT_ACK` audit.

#### `GET /clinical/audit/verify`

Roles: `doctor`, `compliance`. Recomputes the entire hash chain and returns:
```json
{
  "total_records": 42,
  "is_valid": true,
  "tampered_entries": [],
  "latest_hash": "<sha256>"
}
```

#### `GET /clinical/audit/logs`

Roles: `doctor`, `compliance`. Latest 100 entries with actor name, action, resource, payload and hashes.

#### `GET /clinical/patients`

Roles: `doctor`, `lab_staff`. All patient profiles with name, email, MRN, birth year, sex, ABHA token.

#### `POST /clinical/patients`

Roles: `doctor`, `lab_staff`. Body:
```json
{
  "full_name": "New Patient",
  "email": "new@example.com",
  "password": "optional; defaults to patient123",
  "dob_year": 1990,
  "sex": "Female",
  "hospital_mrn": "optional auto-generated",
  "abha_token": "optional auto-generated"
}
```
Creates user + patient + granted consent, writes `PATIENT_CREATE` audit.

### 9.5 Error Model

FastAPI standard:
```json
{ "detail": "Human-readable message" }
```
Common codes: `400` validation, `401` invalid/missing JWT, `403` role or ownership violation / missing consent, `404` not found, `500` provider or pipeline failure.

---

## 10. Report Processing Pipeline

Implemented in `backend/app/services/pipeline_worker.py::process_report_pipeline`.

| Step | Action | Failure behavior |
|---|---|---|
| 1 | Load `LabReport` + `AnalysisJob`; mark `PROCESSING`/`IN_PROGRESS` | Abort if report missing |
| 2 | Read `.enc` file, AES-256-GCM decrypt | Raises if file missing/invalid |
| 3 | Write decrypted temp file with original extension | — |
| 4 | OCR: text/CSV/JSON/MD, DOCX, XLSX parsed natively; PDF via pdf2image → PyMuPDF → pypdf; images via OpenCV + Tesseract | Tesseract failure falls back to English OCR |
| 5 | Record `ocr_confidence`; if < 75 % set `MANUAL_REVIEW` + QC reason | — |
| 6 | Gemini multimodal extraction (`extract_lab_parameters_from_document`) | Returns `[]` on failure; pipeline continues |
| 7 | Delete temp decrypted file | Best effort |
| 8 | PHI de-identification, token vault, `DE_ID` audit | — |
| 9 | Regex NER + ontology normalization | — |
| 10 | Merge entities: Gemini first, then regex, deduplicated by lowercase parameter name | — |
| 11 | Persist `ClinicalEntity` rows | — |
| 12 | Hybrid risk scoring (rules + XGBoost + SHAP) | — |
| 13 | DengueNet v5 inference | Errors captured in result, pipeline continues |
| 14 | Gemini clinical insights (with deterministic fallback) | Always returns a result dict |
| 15 | Persist `RiskAssessment`, `SHAPExplanation`, `CriticalAlert` rows | — |
| 16 | Mark job `SUCCESS`, set latency, report `COMPLETED` (unless `MANUAL_REVIEW`) | — |
| 17 | Append `INFERENCE` audit entry | — |
| 18 | On exception: rollback, job `FAILED`, report `FAILED`, store `error_message` | Returns `{success:false}` |

### OCR preprocessing details

1. Grayscale
2. Gaussian blur (3×3)
3. CLAHE contrast normalization (clip 2.0, 8×8 tiles)
4. Adaptive Gaussian threshold (11, 2)
5. Deskew via `minAreaRect` when |angle| is between 0.5° and 45°
6. Tesseract config: `--oem 1 --psm 3`, optional `--tessdata-dir`

Confidence is the mean of per-page Tesseract word confidences.

### Merge & deduplication rule

```python
seen = set()
combined = []
for e in gemini_entities + ner_entities:
    key = e["parameter_name"].strip().lower()
    if key and key not in seen:
        seen.add(key); combined.append(e)
entities = combined or ner_entities
```

---

## 11. Machine Learning Subsystems

### 11.1 Clinical NER & Ontology (`ner_service.py`)

A rule/knowledge-base extractor (the README describes a fine-tuned BioClinicalBERT; the shipped implementation is a deterministic ontology + regex engine).

- **Catalog:** 20+ lab parameters, each with LOINC/SNOMED code, unit, normal range, critical bounds, abnormal ICD-10 code, SNOMED finding, and aliases (English + Hindi).
- **Qualitative tests:** NS1 Antigen, Dengue IgM/IgG, Malaria Parasite → numeric `1.0` (positive) / `0.0` (negative).
- **Diagnoses:** diabetes, hypertension, anemia, hyperlipidemia, CKD, dengue/DHF/DSS, malaria species, typhoid, hepatitis → ICD-10 + SNOMED.
- **Medications:** metformin, glimepiride, atorvastatin, amlodipine, telmisartan, insulin → RxNorm + SNOMED.
- **Output:** character offsets for provenance, confidence (0.94–0.97), flag classification.

Flag logic:

```
value < critical_low   → CRITICAL_LOW
value > critical_high  → CRITICAL_HIGH
value < ref_low        → LOW
value > ref_high       → HIGH
otherwise              → NORMAL
```

### 11.2 Deterministic Panic Rules (`risk_service.py`)

| Parameter | Threshold | Rule score floor | Alert |
|---|---|---|---|
| Serum Potassium | ≥ 6.2 mEq/L | 95 | CRITICAL hyperkalemia |
| Serum Potassium | ≤ 2.8 mEq/L | 90 | CRITICAL hypokalemia |
| Fasting Blood Sugar | ≤ 50 mg/dL | 92 | CRITICAL hypoglycemia |
| Fasting Blood Sugar | ≥ 300 mg/dL | 88 | CRITICAL hyperglycemia (DKA/HHS) |
| Fasting Blood Sugar | ≥ 126 mg/dL | 60 | Diabetes indicator |
| Serum Creatinine | ≥ 4.0 mg/dL | 90 | Acute renal failure |
| Serum Creatinine | ≥ 2.0 mg/dL | 65 | Marked renal impairment |
| Hemoglobin | ≤ 7.0 g/dL | 85 | Severe anemia |
| Hemoglobin | ≤ 9.5 g/dL | 55 | Moderate anemia |
| Platelet Count | ≤ 50,000 /mcL | 88 | Critical thrombocytopenia |

Base rule score is 10.

### 11.3 Hybrid Risk Score (`risk_service.py`)

```
S = min(100, max(R_rule, α·R_rule + (1−α)·(100·P_xgb)))
```
with **α = 0.55**. `P_xgb` comes from an XGBoost classifier trained at service startup on 1,500 synthetic profiles (seed 42, 15 % critical, 25 % high) over 12 features. Missing features are imputed with physiological medians (`NORMAL_DEFAULTS`).

Tiers:

| Score | Tier |
|---|---|
| 0–25 | Low |
| 26–50 | Moderate |
| 51–75 | High |
| 76–100 | Critical |

Top 6 features by absolute SHAP value are stored as `SHAPExplanation` rows.

> The model is generated in-memory at import time; it is **not a clinically validated model** and is intended for demonstration.

### 11.4 DengueNet v5 (`ml/dengue_model.py`)

**Architecture:** dual-expert routing, each expert a 5-model soft-voting ensemble (XGBoost, LightGBM, CatBoost, Random Forest, Gradient Boosting), wrapped in 3-fold sigmoid (Platt) calibration.

- **Expert A — Full Workup:** 21 features including serology (NS1, IgM). Default routing threshold `0.38`.
- **Expert B — Rapid CBC Triage:** 19 features, serology excluded. Default threshold `0.27`.
- Routing: if `NS1 Antigen` or `Dengue IgM` is present, Expert A; otherwise Expert B.

**21 features:** Platelet Count, Hematocrit, WBC Count, Hemoglobin, Neutrophil %, Lymphocyte %, NS1 Antigen, Dengue IgM, SGPT, SGOT, BUN, Serum Bilirubin, MPV, PDW, plus 7 engineered ratios:

| Ratio | Formula | Clinical intent |
|---|---|---|
| PLI | HCT / PLT × 100 | Plasma leakage |
| NLR | Neutrophil % / Lymphocyte % | Immune stress |
| TLP | PLT × WBC / 1e6 | Thrombocytopenia–leukopenia |
| SII | PLT × Neutrophil % / Lymphocyte % | Systemic immune-inflammation |
| De Ritis | SGOT / SGPT | Hepatic necrosis |
| PCT | PLT × MPV / 10,000 | Plateletcrit |
| LHI | HCT × 1000 / WBC | Leukopenia–hematocrit |

**Grades:** 0 = No Dengue, 1 = Without Warning Signs, 2 = With Warning Signs, 3 = Severe Dengue / DSS.

**Panic overrides (bypass ML):**

- Platelets < 20,000 → grade 3
- Hematocrit > 54 % → grade 3
- SGOT > 1,000 U/L → grade 3
- Platelets < 50,000 **and** HCT > 48 % → grade 2
- NS1 positive **and** Platelets < 100,000 → grade 2

**Training data:** `data_loader.load_combined_dataset(include_synthetic=True, synthetic_n=400)` from four cohorts (~4,242 real samples) plus engineered ratios. Cached to `dengue_model_cache.pkl` with version check.

**Output payload:** grade, severity label/color, confidence %, class probabilities, SHAP top-6, `is_positive`, `needs_urgent_care`, panic alerts, active expert, clinical ratios, extracted biomarkers, model info.

**Clinical ratio display thresholds (UI):**

| Ratio | Normal display range |
|---|---|
| PLI | < 150 |
| NLR | 1.0–3.0 |
| TLP | < 0.05 |
| SII | 200–800 |
| De Ritis | < 1.0 |
| PCT | 0.15–0.40 |
| LHI | 4.0–10.0 |

### 11.5 MalariaNet v2.2 (`ml/malaria_model.py`)

MalariaNet v2.2 is a **dual-stage, multi-cohort** classifier trained on real patient data collected from six public cohorts. `ml/malaria_data_loader.py` harmonizes units and labels; `ml/data/malaria/README.md` records provenance, licenses and citations.

**Stage 1 — detection (binary).** Logistic Regression + ExtraTrees + XGBoost soft-voting ensemble (weights 2:1:1) over six CBC features: Hemoglobin, WBC Count, Platelet Count, Neutrophil %, Lymphocyte %, Hematocrit. The linear member stabilizes transfer across cohorts while the tree members capture non-linear CBC interactions. Trained on 4,397 patients from Bangladesh (2,190) and the BMC Ghana cohort (2,207). `Malaria Parasite` is deliberately excluded from training features to avoid label leakage.

**Stage 2 — severity (binary).** A second ensemble (XGBoost + Random Forest + Gradient Boosting) over the six CBC features plus Parasite Index, Serum Bilirubin, Serum Creatinine, Blood Urea Nitrogen and SGPT. Trained on 1,229 Ghana malaria cases (703 uncomplicated, 526 severe).

**Inference rules.** Every prediction resolves to one of three screening states (`screening_state`): `positive`, `equivocal`, or `negative`. Explicit RDT/microscopy results outrank the model in both directions. Probabilities in the 0.45–0.50 band are reported as negative but flagged for RDT/microscopy confirmation (`screening_equivocal: true`). Grade 1 is promoted to grade 2 when platelets are < 100,000/µL; WHO laboratory criteria override the model to grade 3:

- Hb < 7 g/dL
- Platelets < 50,000/µL
- Bilirubin > 3 mg/dL
- Creatinine > 3 mg/dL
- Parasite index > 5 %
- Fasting glucose < 60 mg/dL

Grades 0–3 (No / Uncomplicated / With Warning Signs / Severe). Each prediction includes detection probability, class probabilities, SHAP top-6, WHO criteria flags, warning-sign flag, species context, and full model metadata.

**Datasets**

| Cohort | Records | Role | License |
|---|---|---|---|
| Bangladesh (Mendeley) | 2,190 | detection training | CC BY 4.0 |
| Ghana BMC Medicine | 2,207 (1,229 malaria) | detection + severity training | CC BY 4.0 |
| Burkina Faso (Mendeley) | 252 cleaned | external detection | CC BY 4.0 |
| Hong Kong (Mendeley) | 68 | external detection + severity | CC BY-NC 3.0 |
| Ghana Ashanti (Harvard Dataverse) | 582 cleaned | external detection | CC BY 4.0 |
| Mumbai, India (BMC Infect Dis) | 1,230 cleaned | external detection | CC BY 4.0 |

**Measured performance** (stratified 80/20 hold-out for internal rows; external cohorts never used for fitting):

| Evaluation | AUC | Sensitivity | Specificity |
|---|---|---|---|
| Detection hold-out (880) | 0.836 | 0.757 | 0.757 |
| Severity hold-out (246) | 0.942 | 0.857 | 0.922 |
| Mumbai external (1,230) | 0.869 | 0.889 | 0.721 |
| Ghana Ashanti external (582) | 0.690 | 0.591 | 0.697 |
| Burkina Faso external (252) | 0.637 | 0.429 | 0.692 |
| Hong Kong detection (68, all positive) | — | 0.941 | — |
| Hong Kong severity (68; 6 severe) | 0.866 | 0.667 | 0.903 |

The v2.1 blend raises Mumbai sensitivity from 0.779 to 0.889 and Ashanti from 0.484 to 0.591, with AUC improving to 0.869 and 0.690 respectively. The trade-off is lower specificity (0.721 Mumbai, 0.697 Ashanti), which is deliberate for a screening tool; the 0.45 equivocal band recovers additional suspects (Mumbai sensitivity 0.943, Ashanti 0.645) for confirmatory testing.

The low sensitivity on the Ashanti and Burkina community cohorts is a real domain-shift limitation: those patients have lower parasite densities and less pronounced CBC changes than the hospital training cohorts. The model is therefore a triage adjunct, not a stand-alone rule-out test. The Hong Kong cohort is non-commercial (CC BY-NC 3.0).

**Probability calibration.** The internal hold-out is well calibrated (Brier 0.165, ECE 0.024, slope 1.13). External cohorts are not, and the shift is large enough that the 0.50 threshold should not be transplanted across sites:

| Cohort | Brier | ECE | Calibration slope | Brier after local Platt |
|---|---|---|---|---|
| Mumbai | 0.188 | 0.262 | 2.36 | 0.114 |
| Ghana Ashanti | 0.201 | 0.247 | 0.64 | 0.126 |
| Burkina Faso | 0.359 | 0.466 | 0.39 | 0.083 |
| Hong Kong | 0.112 | 0.323 | — | 0.112 |

A slope above 1 (Mumbai 2.36) means the model is over-confident there; below 1 (Ashanti 0.64, Burkina 0.39) means it is under-confident and compressed. The `platt_recalibrated` metrics show the sensitivity/specificity achievable by relearning the probability scale on a local labelled sample; that is the recommended deployment path and it requires local labels. Every external metric also carries `predictive_values_at_0.50` and `predictive_values_at_0.45` — PPV/NPV across prevalences 1–50 % — because a rule with 0.72 specificity has a PPV of roughly 0.14 at 5 % prevalence.

**Missing laboratory values.** Unmeasured features stay `NaN` through the loader and the feature vector. Each estimator pipeline fills them with clinically neutral reference values, and each prediction reports `input_completeness` (measured/missing features) plus `reduced_cbc` when three or more CBC features are absent. Reference fills are therefore never silent. Two alternatives were measured and rejected:

- *Training-cohort median fill* pushed an entire external cohort to positive (Mumbai specificity 0.72 → 0.31) because the development cohorts are malaria-enriched.
- *Explicit missingness indicators* fed the trees an unseen "three features missing" pattern (Mumbai has no Hb, HCT or neutrophils) and cut Mumbai specificity to 0.40.

**Domain adaptation.** Covariate-shift importance weighting was evaluated for the weak cohorts: density-ratio weights were estimated with a target-vs-training classifier and the three detection members were refitted with those weights. It produced no material change (Ashanti AUC 0.686 → 0.687, Burkina 0.637 → 0.638, Mumbai 0.869 → 0.868), so it was not adopted. The gap is driven by disease prevalence and parasite density, not by feature-distribution shift alone.

Predictions are cached at `backend/app/ml/malaria_model_cache.pkl` (joblib `compress=3`, ~6.9 MB) and invalidated automatically when any dataset file changes (size/mtime signature). Retrain deterministically with:

```bash
PYTHONPATH=backend python -m app.ml.train_malaria
```

which writes `backend/app/ml/malaria_training_report.json` (interpreter and library versions, seed, data fingerprint, all metrics).

### 11.6 Data Loader (`ml/data_loader.py`)

- DS1 `dengue_hematological_2086.csv`
- DS2 `dengue_clinical_1523.csv`
- DS3 `external_dengue_1000_serology.csv`
- DS4 `external_dengue_301_cbc.csv`
- Held-out `dengue_hematology_1329_bd.csv`
- Optional synthetic severe cases (`_generate_synthetic_severe`)
- `compute_clinical_ratios()` derives the 7 ratios
- `load_held_out_hospital_test(include_serology)` returns features + labels for evaluation

Dataset provenance and licenses are described in `backend/app/ml/data/README.md` (CC BY 4.0, Mendeley Data).

### 11.7 Benchmark & Accuracy Scripts

| Script | Purpose |
|---|---|
| `run_full_comparison_benchmark.py` | Compare model variants/cohorts |
| `train_and_evaluate_new_cohort.py` | Train/evaluate on a new cohort |
| `test_dengue_accuracy.py` | Dengue accuracy report |
| `test_external_accuracy.py` | External cohort validation |
| `test_new_datasets_all_versions.py` | All-version comparison |

Run them with `backend` on `PYTHONPATH`.

---

## 12. Gemini LLM Integration

`services/gemini_service.py` wraps `google-genai` with `api_version=v1beta`.

### Model failover cascade

1. `GEMINI_MODEL` (default `gemini-2.5-flash`)
2. `gemini-2.5-flash-lite`
3. `gemini-3.6-flash`
4. `gemini-3.5-flash-lite`
5. `gemini-3.1-flash-lite`
6. `gemini-flash-latest`
7. `gemini-flash-lite-latest`

On HTTP 429 / `RESOURCE_EXHAUSTED` / quota errors or 503 / `UNAVAILABLE`, it advances to the next model. All failures raise, and callers fall back safely.

### 12.1 Multimodal lab extraction

`extract_lab_parameters_from_document(file_path, mime_type, ocr_text)`:

- Sends the prompt plus inline bytes for images (JPEG/PNG/WebP) or PDFs, and up to 4,000 chars of OCR text.
- Requests strict JSON with `parameters[]`: canonical name, numeric/raw value, unit, reference range, flag, ICD-10, SNOMED/RxNorm.
- Canonicalizes names for DengueNet and MalariaNet (Platelet Count, Hematocrit, WBC Count, Hemoglobin, Neutrophil/Lymphocyte %, NS1, IgM, SGPT, SGOT, BUN, Bilirubin, Creatinine, Malaria Parasite/RDT, Parasite Index, FBS, MPV, PDW).
- Returns structured entity dicts with confidence 0.98; returns `[]` on any error.

### 12.2 Clinical insights

`generate_clinical_insights(extracted_text, entities, risk_summary)` returns:

```json
{
  "success": true,
  "analysis": {
    "clinical_summary": "...",
    "key_abnormalities": ["..."],
    "disease_probabilities": [
      {
        "disease_name": "Dengue Fever With Warning Signs",
        "probability_percentage": 85,
        "is_critical": true,
        "severity": "High",
        "clinical_rationale": "..."
      }
    ],
    "potential_conditions": ["..."],
    "patient_friendly_explanation": "...",
    "recommended_next_steps": ["..."],
    "urgency_level": "Routine | Needs Attention | Urgent | Critical"
  },
  "model": "gemini-2.5-flash"
}
```

When every model fails, `_build_deterministic_insights()` produces a rules-based payload from flags and the DengueNet prediction, with `model = "Clinical Rules Fallback Engine"`.

> PHI note: the pipeline sends de-identified text to Gemini, but the multimodal extraction path sends the **decrypted original document bytes** to Google before de-identification. This is a privacy consideration for real deployments.

---

## 13. Security, Privacy & Compliance

### 13.1 Authentication

- JWT HS256, `sub` = user_id, `role`, `exp`, `iat`.
- 24-hour expiry, bcrypt password hashing via passlib.
- OAuth2 bearer extraction in `core/deps.py`; `require_role([...])` guards routes.

### 13.2 Encryption at Rest

`core/encryption.py`:

```
stored = IV(12 bytes) || GCM tag(16 bytes) || ciphertext
key    = bytes.fromhex(AES_STORAGE_KEY)[:32]
```

AES-256-GCM provides confidentiality and integrity. Files live in `storage/encrypted_reports/<uuid>.enc`.

### 13.3 PHI De-identification

`DeIdentificationService` detects and tokenizes:

| Category | Patterns |
|---|---|
| Patient name | `Patient Name:` / `Name:` / Hindi labels; `Mr./Mrs./Ms./Shri/Smt.` |
| Aadhaar | 12 digits in 4-4-4 groups or contiguous, starting 2–9 |
| ABHA | `XX-XXXX-XXXX-XXXX`, `*@abdm` |
| Phone | Indian 10-digit mobiles, `+91`, landline formats |
| DOB | `DOB:` / `Date of Birth` / `जन्म तिथि` and date patterns |
| PIN code | 6-digit Indian PIN |

Tokens look like `[PATIENT_NAME_TOKEN_AB12CD34]`. The in-memory `vault` maps token → original for authorized re-identification via `reidentify()`.

> The vault is **in-memory only** and is not persisted; re-identification data is lost when the process restarts. For production, use an isolated encrypted vault.

### 13.4 DPDP Act 2023 Consent

- Consent is checked before every upload (`GRANTED` required).
- Purpose codes are stored per consent (default `CLINICAL_ANALYSIS_RISK_TRIAGE`).
- Revocation records `revoked_at` and blocks future uploads.
- All consent changes are audited.

### 13.5 Audit Hash Chain

```
record_hash = SHA256(prev_hash || JSON(payload, sort_keys=True))
genesis     = "0" × 64
```

`verify_integrity()` walks entries in timestamp order, checks `prev_hash` linkage and recomputes each hash. Any mismatch is returned in `tampered_entries` with the reason and index.

> Chain integrity depends on the stored `raw_payload`; edits to `details` are detectable because the payload is embedded.

### 13.6 FHIR R4 / ABDM

Bundles use NDHM profile URLs:

- `https://nrces.in/ndhm/fhir/r4/StructureDefinition/Patient`
- `.../Observation`
- `.../DiagnosticReportLab`

Observation coding uses LOINC; interpretation uses HL7 v3 (`N`/`H`/`L`).

### 13.7 Security Hardening Checklist for Deployment

- [ ] Replace `JWT_SECRET` and `AES_STORAGE_KEY` with high-entropy secrets from a secret manager.
- [ ] Rotate and restrict the committed Gemini key.
- [ ] Restrict CORS `allow_origins` (currently `*` with credentials).
- [ ] Terminate TLS and add HSTS.
- [ ] Add rate limiting on auth and upload.
- [ ] Define actual PostgreSQL RLS policies.
- [ ] Persist the token vault in an isolated encrypted store.
- [ ] Add malware scanning for uploads.
- [ ] Back up the audit chain to append-only storage.
- [ ] Obtain DPDP-compliant consent text and data-retention policy.

---

## 14. Frontend Application

Single-page React app in `frontend/src/App.tsx`.

### 14.1 Bootstrap

- `main.tsx` mounts `<App />` under `React.StrictMode`.
- On mount, `App` restores `token` + `user` from `localStorage`. If absent, it auto-logs in as the demo doctor.
- Session changes update `localStorage`; logout clears both keys and opens the login modal.

### 14.2 Tabs / Views

| Tab | Visible to | Contents |
|---|---|---|
| **Doctor** | doctor, compliance | KPI cards, prioritized risk queue, risk charts, selected report detail, SHAP waterfall, DengueNet v5 card, sign-off form, FHIR download |
| **Lab** | lab_staff, doctor | Upload panel, ingestion queue, OCR confidence/QC status, patient roster, manual review indicators |
| **Patient** | all roles (patient sees own) | Report list, plain-language summary, entity table, biomarker trend line charts, consent controls |
| **Audit** | doctor, compliance, lab_staff | Hash-chain verification result, latest audit entries with hashes/actors |

### 14.3 Key Components & State

- `DengueNetV5Card` — renders grade banner, panic alerts, confidence, active expert, 7 clinical ratios, SHAP drivers, class probabilities.
- `MalariaNetV2Card` — renders malaria grade, detection probability, an equivocal-screen banner, a reduced/partial-CBC notice, held-out cohort metrics (AUC/sensitivity/specificity), WHO criteria flags, four-grade probability breakdown, SHAP drivers, species context and a research-use disclaimer.
- Theme toggle (dark/light) persisted in `localStorage`.
- Login modal, add-patient modal.
- Charts: Recharts `BarChart` (SHAP contributions), `LineChart` (trends with reference lines).

### 14.4 API Usage

| UI action | Endpoint |
|---|---|
| Login | `POST /api/v1/auth/login` |
| Load reports | `GET /api/v1/reports` |
| Report detail | `GET /api/v1/reports/{id}` |
| Upload | `POST /api/v1/reports/upload` |
| Sign off | `POST /api/v1/reports/{id}/signoff` |
| Gemini re-analysis | `POST /api/v1/reports/{id}/analyze-gemini` |
| FHIR download | `GET /api/v1/reports/{id}/fhir` |
| Alerts | `GET /api/v1/clinical/alerts`, `POST /clinical/alerts/ack` |
| Patients | `GET/POST /api/v1/clinical/patients` |
| Trends | `GET /api/v1/clinical/trends/{patientId}` |
| Audit verify | `GET /api/v1/clinical/audit/verify` |

### 14.5 Styling

- Tailwind loaded from a CDN in `index.html`; the app relies on utility classes directly.
- Inter + JetBrains Mono via Google Fonts.
- Design is dark-first with a light theme variant.

> Because Tailwind is a CDN runtime, production builds are not tree-shaken and depend on network access to `cdn.tailwindcss.com`. For production, install Tailwind and build CSS locally.

---

## 15. Testing & Verification

### 15.1 Core Suite — `tests/test_pipeline.py`

Run:

```bash
python -m pytest tests/test_pipeline.py -v
```

Coverage:

| Test | Validates |
|---|---|
| `test_phi_deidentification_dpdp` | Name/Aadhaar/phone removed; clinical values preserved; vault populated |
| `test_aes256_storage_encryption` | Encrypt/decrypt round-trip |
| `test_clinical_ner_and_terminology` | NER extraction, critical flag, ICD-10 mapping |
| `test_hybrid_risk_scoring_and_shap` | Critical tier ≥ 76, SHAP rows, alerts |
| `test_fhir_r4_export` | Bundle structure: Patient → Observation → DiagnosticReport |
| `test_cryptographic_audit_hash_chain` | Chain validity against a live database |

> The audit test requires PostgreSQL and a seeded DB. The risk test is quick but the NER/risk imports initialize ML models.

### 15.2 Malaria Suite — `tests/test_malaria_model.py`

Run:

```bash
python -m pytest tests/test_malaria_model.py -v
```

Coverage:

| Test | Validates |
|---|---|
| `test_malaria_datasets_load_with_expected_cohorts` | Six cohorts load; detection training rows = Bangladesh + Ghana only; severity labels are 1/3 |
| `test_external_cohorts_are_held_out` | Burkina, Hong Kong, Ashanti and Mumbai are excluded from training |
| `test_malaria_model_metrics_and_external_auc` | Internal AUC thresholds; Mumbai external AUC > 0.80, sensitivity > 0.80, specificity > 0.65, and equivocal-band sensitivity ≥ confirmed sensitivity |
| `test_equivocal_screening_band_is_configured` | Locked operating points: `screening_threshold == 0.45`, `detection_threshold == 0.50` |
| `test_screening_state_maps_probabilities_to_three_way_decision` | <0.45 negative, 0.45–0.50 equivocal, ≥0.50 positive; explicit RDT result outranks the model both ways |
| `test_prediction_reports_input_completeness` | Measured/missing features reported; ≥3 missing CBC features sets `reduced_cbc` and a partial-CBC warning |
| `test_external_metrics_report_calibration_and_predictive_values` | Brier/ECE/slope present; PPV rises with prevalence; Platt-recalibrated operating point present; model-info summary matches metrics |
| `test_negative_patient_is_not_malaria` | Normal CBC with negative test returns grade 0 |
| `test_severe_malaria_case_triggers_grade_3` | WHO severe criteria force grade 3 |
| `test_platelet_warning_promotes_positive_case` | Platelets < 100k promote a positive case to grade ≥ 2 |

> The first run trains MalariaNet v2.2 (~30 s) and writes `backend/app/ml/malaria_model_cache.pkl`; later runs load the cache.

### 15.3 End-to-End

```bash
python backend/test_pipeline_e2e.py
```

### 15.4 Ad-hoc Scripts

- `test_upload_pipeline.py`, `test_uploaded_images.py`, `test_new_user_images.py`
- `test_model_multimodal.py`, `test_model_quotas.py`
- `ingest_test.py` (hardcoded absolute paths — edit before use)

### 15.5 Manual Verification Checklist

1. `GET /` returns operational status.
2. Login with each demo role returns a JWT.
3. Doctor can see all reports; patient sees only their own.
4. Upload a sample report; status transitions `QUEUED → PROCESSING → COMPLETED`.
5. Risk tier, SHAP rows, and entities appear in detail.
6. FHIR export contains Patient, Observation(s), DiagnosticReport.
7. Critical alert appears and can be acknowledged.
8. Consent revoke blocks upload (`403`).
9. Audit verify returns `is_valid: true`.
10. Tamper with a row in `audit_logs` and confirm `is_valid: false`.

---

## 16. Utility Scripts

| Script | Purpose | Notes |
|---|---|---|
| `generate_samples.py` | Creates synthetic PDF lab reports under `sample_reports/` | Critical renal + diabetic lipid profiles |
| `generate_docx_report.py` | Generates `Dengue_Model_Evolution_and_Architecture_Report.docx` | Project report generation |
| `extract_two_images.py` | Calls Gemini on two sample images | Hardcoded local paths |
| `ingest_test.py` | Encrypts sample PDFs, creates DB rows, runs pipeline | Hardcoded paths |
| `backend/seed_data.py` | Seeds demo users, patients, consents | Idempotent |
| `backend/check_reports_api.py` | Quick report API smoke check | |
| `backend/test_pipeline_e2e.py` | Full pipeline exercise | |

---

## 17. Known Limitations & Gaps

These are observable in the current codebase and should be addressed before production use.

1. **Sign-off runtime bug:** `routers/reports.py` references `datetime`/`timezone` without importing them. `POST /reports/{id}/signoff` raises `NameError`.
2. **Port mismatch:** README says `8000`; Vite proxy targets `8001`.
3. **Committed secrets:** `GEMINI_API_KEY`, `JWT_SECRET`, and `AES_STORAGE_KEY` have usable defaults in source and `.env`.
4. **CORS wildcard with credentials:** `allow_origins=["*"]` + `allow_credentials=True` is insecure and invalid for some browsers.
5. **In-memory token vault:** no persistence of re-identification mappings.
6. **RLS is contextual only:** `set_rls_context` sets session variables, but no database policies are created.
7. **Patient authorization gaps:** `GET /clinical/trends/{patient_id}` does not verify that a patient is requesting their own data (any authenticated user can request any patient's trends). `GET /clinical/consent/{patient_id}` dereferences `patient_profile` without a null check.
8. **Malaria external generalization:** MalariaNet v2.2 detects malaria from CBC alone and transfers well to the Mumbai cohort (AUC 0.869, sensitivity 0.889) but less well to low-density community cohorts in Ashanti (AUC 0.690, sensitivity 0.591) and Burkina Faso (AUC 0.637, sensitivity 0.429). Use RDT/microscopy confirmation; do not treat a negative CBC screen as rule-out.
9. **BioClinicalBERT not present:** NER is a deterministic ontology/regex engine, not a transformer model.
10. **Synthetic tabular risk model:** `RiskScoringService` trains on generated data at import; not clinically validated.
11. **In-process background work:** `BackgroundTasks` is not durable across restarts; `REDIS_URL`/Celery are configured but unused.
12. **WebSocket alerts unused by UI:** the hub and endpoint exist, but the SPA polls instead.
13. **Synchronous evidence:** pipeline worker is sync and blocks a thread for OCR/ML.
14. **No DB migrations:** schema is created with `create_all`; no Alembic history.
15. **OCR language data:** requires `eng.traineddata` and `hin.traineddata` in `tessdata/` or the system Tesseract installation.
16. **Temp decrypted files:** written next to ciphertext during processing; removed best-effort but could persist after a crash.
17. **Hardcoded benchmark metrics:** `cv_auc_mean: 0.9941` and similar values in `model_info` are constants, not computed at runtime.
18. **No frontend test suite:** no unit/E2E tests are configured.
19. **Duplicate node_modules trees:** both root and `frontend/` declare frontend dependencies, which can drift (root pins React 19.3 / Vite 8; frontend pins React 19.0 / Vite 6).

---

## 18. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError: lightgbm` / `catboost` | Missing deps | `pip install lightgbm catboost joblib` |
| `sqlalchemy.exc.OperationalError` at startup | PostgreSQL not running / wrong DSN | Start PostgreSQL, set `DATABASE_URL` |
| Upload returns `403` | No GRANTED consent | Grant consent or seed the patient |
| Report stuck `QUEUED` | Background task crashed | Check server logs; inspect `analysis_jobs.error_message` |
| Report `MANUAL_REVIEW` | OCR confidence < 75 % | Improve scan quality; review manually |
| Empty entities | Unsupported scan / OCR failure | Try a text/CSV upload or a higher-DPI image |
| `GEMINI_API_KEY is not configured` | No key | Set `.env` or rely on fallback insights |
| Gemini 429 | Quota exhausted | Failover handles it; otherwise wait or change key |
| `TesseractNotFoundError` | Binary path wrong | Set `TESSERACT_CMD` |
| `pdf2image` error | Poppler missing | Install Poppler or rely on PyMuPDF fallback |
| Login works but all lists empty | No seeded data | Run `seed_data.seed()` |
| Frontend 404 on `/api` | Backend port mismatch | Run backend on `8001` or edit the Vite proxy |
| CORS error | Origin mismatch | Add the origin to the CORS list (and remove `*` in production) |
| Audit verify fails after manual edits | Hash mismatch (expected) | Restore the row or accept tamper detection |

---

## 19. Glossary

| Term | Meaning |
|---|---|
| **ABDM / ABHA** | Ayushman Bharat Digital Mission / Ayushman Bharat Health Account |
| **CBC** | Complete Blood Count |
| **DPDP Act 2023** | India's Digital Personal Data Protection Act |
| **DSS / DHF** | Dengue Shock Syndrome / Dengue Hemorrhagic Fever |
| **FHIR R4** | Fast Healthcare Interoperability Resources, release 4 |
| **ICD-10** | International Classification of Diseases, 10th revision |
| **LOINC** | Logical Observation Identifiers Names and Codes |
| **MRN** | Medical Record Number |
| **NDHM** | National Digital Health Mission (now ABDM) |
| **NER** | Named Entity Recognition |
| **PHI** | Protected Health Information |
| **PLI / NLR / SII / TLP / PCT / LHI** | Engineered hematological ratios used by DengueNet |
| **RLS** | PostgreSQL Row-Level Security |
| **RxNorm** | Normalized naming system for clinical drugs |
| **SHAP** | SHapley Additive exPlanations |
| **SNOMED CT** | Systematized Nomenclature of Medicine — Clinical Terms |
| **XAI** | Explainable AI |
| **WHO grade** | Dengue severity classification (0–3) used by DengueNet |

---

### Document Scope

This document reflects the code as shipped in this repository. Where the README and implementation differ, the implementation is described and the discrepancy is called out. Generated artifacts (`frontend/dist`, `__pycache__`, `node_modules`, `storage/encrypted_reports`) are runtime output and are not part of the application source.

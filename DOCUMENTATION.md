# MedReport AI
> **Historical note (risk-plan revision):** the values below predate the deterministic-rules migration. Current serving path: vendored critical rules (`triage_index`, rule-only, not a probability) + gated heads; `composite_score` is a deprecated mirror for one release and legacy rows are labelled `synthetic-xgboost-retired`. See `docs/16-risk-triage.md`.
 — Complete Technical Documentation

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
3. **Registry-driven multi-model layer** — ten lazily-loaded heads behind `app/ml/registry.py`: the DengueNet v5.1 and MalariaNet v2.2 ensembles, five learned lab-panel heads (anemia, diabetes, NAFLD, dyslipidemia, thyroid), and three guideline calculators (KDIGO CKD staging, KFRE, ASCVD). Every head returns the same v2 result envelope and rolls up onto one shared triage vocabulary (`routine` / `soon` / `urgent`).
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
| 10 | DengueNet v5.1 dual-expert penta-ensemble (21 biomarkers, 7 engineered ratios), leak-free training, grouped CV + leave-cohort-out metrics | `ml/dengue_model.py`, `ml/data_loader.py` |
| 11 | MalariaNet v2.2 dual-stage detection + WHO severity staging on six real cohorts | `ml/malaria_model.py`, `ml/malaria_data_loader.py` |
| 12 | Registry-driven lab-panel heads (AnemiaNet, GlycemicStatus, FibrosisSignal, LipidAction, ThyroidPattern) + guideline calculators (KDIGO CKD, KFRE, ASCVD), each with an explicit abstention contract | `ml/registry.py`, `ml/lab_models.py`, `ml/anemia_model.py`, `ml/calculators.py` |
| 13 | Gemini text-only (gated) extraction + clinical narratives with model failover | `services/gemini_service.py` |
| 14 | Real-time critical alert WebSocket hub and clinician acknowledgement | `services/alert_service.py`, `routers/clinical.py` |
| 15 | Role-based dashboards: doctor, lab staff, patient, compliance | `frontend/src/App.tsx`, `frontend/src/auth/session.ts` |
| 16 | Longitudinal biomarker trends (HbA1c, LDL, creatinine, etc.) | `routers/clinical.py` |
| 17 | HL7 FHIR R4 `DiagnosticReportLab` + `Observation` bundle export | `services/fhir_service.py` |
| 18 | SHA-256 hash-chained audit log + integrity verification endpoint | `services/audit_service.py`, `routers/clinical.py` |
| 19 | Clinician sign-off workflow with notes | `routers/reports.py` |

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
| State | React hooks + `localStorage`; routes via react-router |

### Data & Models

| Artifact | Location |
|---|---|
| Dengue training cohorts (4 real cohorts = 3,842 reported training rows, per `docs/paper/results.md §3`) + held-out `dengue_hematology_1329_bd.csv` | `backend/app/ml/data/` |
| Malaria cohorts (six public datasets + provenance README) | `backend/app/ml/data/malaria/` |
| NHANES/UCI raw downloads, manifests, processed task parquets | `backend/app/ml/data/raw/`, `data/manifests/`, `data/processed/` |
| Trained head artifacts (`model.joblib`, `feature_schema.json`, `model_card.json`/`.md`, `training_report.json`) | `backend/app/ml/artifacts/<key>/v1.0/` |
| DengueNet v5.1 model cache (version-checked; rebuilt on stale caches) | `backend/app/ml/dengue_model_cache.pkl` |
| MalariaNet model cache | `backend/app/ml/malaria_model_cache.pkl` |
| CatBoost training traces | `catboost_info/` |
| Tesseract language data (`eng`, `hin`) | `tessdata/` |
| Encrypted uploaded reports | `storage/encrypted_reports/` |

---

## 4. Repository Layout

```
medreport ai/
├── README.md                     # Original project overview
├── DOCUMENTATION.md              # This document
├── .env                          # GEMINI_API_KEY, GEMINI_MODEL (+ optional ML_* settings)
├── .env.example                  # Documented template incl. the ML_* registry settings
├── requirements.txt              # Python dependencies
├── requirements-ml.txt           # ML-tier extras (locked variants alongside)
├── pytest.ini                    # testpaths=tests, `slow` marker declaration
├── package.json                  # Root JS metadata (frontend lives in frontend/)
├── docs/paper/                   # Generated evidence: results.md / results.json / figures/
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
│       ├── models/entities.py    # 12 SQLAlchemy tables
│       ├── schemas/schemas.py    # Pydantic request/response models
│       ├── routers/
│       │   ├── auth.py           # register / login / me
│       │   ├── reports.py        # upload, list, detail, sign-off, FHIR, re-analysis
│       │   ├── clinical.py       # consent, trends, alerts, audit, patients
│       │   └── ml.py             # GET /ml/metadata, GET /ml/cards/{key}
│       ├── services/
│       │   ├── ocr_service.py    # preprocessing + Tesseract
│       │   ├── deid_service.py   # PHI redaction + token vault
│       │   ├── ner_service.py    # ontology catalog + entity extraction
│       │   ├── risk_service.py   # panic rules + XGBoost + SHAP
│       │   ├── gemini_service.py # text-only extraction (EXTERNAL_LLM_MODE-gated) + narratives + failover
│       │   ├── fhir_service.py   # FHIR R4 bundle builder
│       │   ├── audit_service.py  # hash-chained audit log
│       │   ├── alert_service.py  # WebSocket alert hub
│       │   └── pipeline_worker.py# orchestrates the full analysis
│       └── ml/
│           ├── __init__.py
│           ├── registry.py       # Lazy model registry (decorator + ML_ENABLED_MODELS)
│           ├── base.py           # BaseDiseaseModel contract, InputCheck, TRIAGE_LEVELS
│           ├── rollup.py         # v2 triage roll-up across heterogeneous heads
│           ├── moe_router.py     # MoE routing gate, per-head confirmation, co-detection aggregation
│           ├── adapters.py       # BaseDiseaseModel wrappers for the two legacy ensembles
│           ├── recalibration.py  # optional local-cohort prior (recalibration.json), applied in log-odds space
│           ├── data_loader.py    # multi-cohort dengue loader + ratio engineering
│           ├── dengue_model.py   # DengueNet v5.1
│           ├── malaria_model.py  # MalariaNet v2.2
│           ├── malaria_data_loader.py
│           ├── anemia_model.py   # AnemiaNet v1 head
│           ├── lab_head.py       # Generic artifact-backed inference head (LabHead)
│           ├── lab_models.py     # GlycemicStatus / NafldRisk / LipidBalance / Thyroid heads
│           ├── calculators.py    # KDIGO CKD stage, KFRE, ASCVD guideline calculators
│           ├── labels.py         # Published-equation label engineering + citations
│           ├── features/         # Shared feature layer
│           │   ├── schema.py     #   canonical feature registry (names, units, LOINC, aliases)
│           │   ├── units.py      #   unit-string-driven conversions (SI ↔ conventional)
│           │   ├── plausibility.py # hard bounds: out-of-bound values dropped, never clipped
│           │   └── clinical_ratios.py # the 7 dengue ratios, shared offline/online
│           ├── data_pipeline/    # fetch_nhanes / fetch_uci / verify_manifest / build_datasets
│           ├── training/         # common.py / train.py / evaluate.py / report.py / recalibrate.py / consolidated_results.py / figures.py / model_card_template.md
│           ├── artifacts/        # <key>/v1.0/{model.joblib, feature_schema.json, model_card.json/.md, training_report.json}
│           ├── data/             # CSV cohorts, raw/, processed/, manifests/ + dataset README
│           ├── data/malaria/     # six public cohorts + provenance README
│           ├── disease_ml_service.py # registry orchestration → v2 envelope + legacy aliases
│           ├── run_full_comparison_benchmark.py
│           ├── train_and_evaluate_new_cohort.py
│           ├── train_malaria.py
│           └── test_*_accuracy.py
│
├── frontend/
│   ├── index.html                # Tailwind CDN + fonts
│   ├── vite.config.ts            # Dev proxy to backend
│   ├── tsconfig.json
│   └── src/
│       ├── main.tsx              # React root + BrowserRouter
│       ├── App.tsx               # shell/router (~700 lines); workspaces in pages/ (see Addendum)
│       ├── auth/session.ts       # Token storage + role → workspace table
│       ├── pages/                # HomePage.tsx, LoginPage.tsx (public routes)
│       ├── components/           # DiseaseModelCard.tsx (registry-driven v2 envelope renderer)
│       └── styles/theme.css      # Design tokens for both themes
│
├── tests/                        # conftest.py + 15 test modules + golden/ fixtures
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
│  /  /login  /doctor  /lab  /patient  /audit  ·  role-routed views      │
│  JWT in localStorage · Recharts · Tailwind CDN + theme.css           │
└───────────────────────────────┬──────────────────────────────────────┘
                                │  HTTP /api/v1 (dev proxy → :8001)
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│                      FastAPI application (:8001)                     │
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
│ 12 tables     │   │ pipeline_worker.py     │   │ alert_service.py │
│ RLS context   │   └───────────┬────────────┘   └──────────────────┘
└───────────────┘               │
                                ▼
        ┌────────────────────────────────────────────────┐
        │ 1. AES-GCM decrypt  → temp file                │
        │ 2. OpenCV + Tesseract OCR (eng+hin)            │
        │ 3. Gemini text-only lab extraction (after vault write)            │
        │ 4. PHI de-identification + token vault         │
        │ 5. Clinical NER + ontology normalization       │
        │ 6. Hybrid risk scoring + SHAP                  │
        │ 7. Registry multi-model inference (v2 envelope)│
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

> **Port:** `frontend/vite.config.ts` proxies `/api` and `/ws` to `http://127.0.0.1:8001`, so the
> dev backend runs on **8001**. The port is hard-coded in the proxy; to use another one, edit both.

Interactive API docs: <http://127.0.0.1:8001/docs>

### 6.4 Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. The landing page is public; signing in with a seeded
account routes you to the workspace your role is allowed to open (`/doctor` for a
doctor, `/lab` for lab staff, `/patient` for a patient). There is no automatic
demo login.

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

### 6.7 Optional: rebuilding the ML evidence from scratch

A fresh clone runs with the checked-in artifacts; nothing below is required to boot the API
(unregistered-artifact heads simply report `disabled`). From `backend/`:

```bash
# 1. Download + checksum NHANES / UCI raw files into app/ml/data/raw, record in manifests
python -m app.ml.data_pipeline.fetch_nhanes --cycle 2021-2023   # or the cycles in manifests/datasets.json
python -m app.ml.data_pipeline.fetch_uci
python -m app.ml.data_pipeline.verify_manifest                  # exits 1 on any hash mismatch

# 2. Raw files -> deterministic task parquets + quality reports
python -m app.ml.data_pipeline.build_datasets --task all

# 3. Train one artifact + model card per learned head
python -m app.ml.training.train --task anemia                   # also: diabetes, nafld, dyslipidemia, thyroid_nhanes

# 4. Regenerate the consolidated paper numbers and figures
python -m app.ml.training.consolidated_results                  # writes docs/paper/results.md + results.json
python -m app.ml.training.figures                               # writes docs/paper/figures/
```

DengueNet retrains itself on a cache miss (`python -c "from app.ml.dengue_model import dengue_classifier as d; d.ensure_ready()"`); MalariaNet via `python -m app.ml.train_malaria`.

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
| `ML_ENABLED_MODELS` | `dengue,malaria,anemia,diabetes,ckd_stage,ckd_kfre,ascvd,nafld,dyslipidemia,thyroid_nhanes` | The only list that makes a registry model run on a report; a registered but unlisted key reports `status: disabled` instead of falling back to a rule. `thyroid_uci` is deliberately absent from the registry |
| `ML_ARTIFACT_DIR` | `backend/app/ml/artifacts` | Root for `artifacts/<key>/<version>/` bundles |
| `ML_CACHE_DIR` | *(empty)* | Declared in `core/config.py`; no consumer yet — model caches remain module-local (`dengue_model_cache.pkl`, `malaria_model_cache.pkl`) |
| `ML_PRELOAD` | `false` | When true, the FastAPI lifespan handler in `main.py` spawns a daemon thread that calls `registry.warm_all()`, so models are ready before the first request instead of loading (or training) inside it. Off by default because warming can take minutes on a missing artifact; a failure there leaves the head `disabled` rather than stopping the app |
| `ML_EAGER_TRAIN` | `false` | Read by `dengue_model.py`/`malaria_model.py`: whether a cache-miss load may train eagerly instead of deferring to the first `ensure_ready()` |
| `ML_SHAP_ENABLED` | `true` | Computes the `shap` block per head; explanations are advisory and never fail a prediction |
| `ML_SEED` | `20240115` | Seed used by training and deterministic pipelines |

`.env` in this repository contains `GEMINI_API_KEY` and `GEMINI_MODEL`; `.env.example` documents the `ML_*` settings. A per-head artifact version can also be pinned with `ML_<KEY>_VERSION` (default `v1.0`, see `ml/lab_head.py`).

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
| `gemini_insights` | JSON | narrative payload + `disease_ml_results` cache (v2 envelope, `schema_version: "2.0"`) |
| `clinician_notes` | Text | sign-off note |
| `clinician_signed_off` | Boolean | |
| `signed_off_by` | FK `users.user_id` | |
| `signed_off_at` | DateTime(tz) | |
| `created_at` | DateTime(tz) | |

> The cached `disease_ml_results` blob carries `schema_version`. On read, `GET /reports/{id}` re-runs inference and updates the cache whenever the stored blob is missing or its schema version differs from `app.ml.disease_ml_service.SCHEMA_VERSION` (`"2.0"`), so pre-registry v1 envelopes are never rendered by the v2-aware cards.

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

`dengue_prediction` is the full disease-inference object: the **v2 envelope** (`schema_version: "2.0"`, one block per enabled registry key under `models`, a `rollup`, an `moe` routing/co-detection block, and `demographics`). `malaria_prediction` is the MalariaNet v2.2 legacy sub-object. If the cached blob is absent **or its `schema_version` is not `"2.0"`**, the endpoint recomputes the whole registry pass from stored entities, refreshes `gemini_insights.disease_ml_results`, and returns the fresh envelope. Legacy top-level keys (`dengue`, `malaria`, `predicted_grade`, `combined_grade`, …) are kept as deprecated aliases — see §11.6.

#### `GET /reports/compare`

Role: `doctor`. Side-by-side comparison of two reports for the same patient.
`report_a` and `report_b` may be passed in either order; the baseline is the
earlier report by `created_at`. Both must exist and belong to the same patient
with timestamps. Logs a `REPORT_COMPARE` audit entry on the baseline report with
`compared_with` = the other report ID.

Returns `patient_id`, `baseline`/`current` (`report_id`, `date`, `filename`,
`composite_score`, `risk_tier`), `risk_delta`, `risk_direction`
(`IMPROVED`/`WORSENED`/`STABLE`) and `rows` — one per unioned parameter name,
sorted by name, with `baseline_value`, `baseline_flag`,
`baseline_reference_low/high`, `current_value`, `current_flag`, `delta`
(current − baseline, 3 dp), `delta_pct` (1 dp, null when the baseline is zero)
and `status` (`NEW`, `REMOVED`, `IMPROVED`, `WORSENED`, `STABLE`, by flag
severity: `NORMAL`/`LOW`/`HIGH` = 1, `CRITICAL_LOW`/`CRITICAL_HIGH` = 2).

Errors: `404` when either report is absent, `400` when the reports belong to
different patients or either has no timestamp.

#### `POST /reports/{report_id}/signoff`

Role: `doctor`. Body:
```json
{ "clinician_notes": "Reviewed. Admit for IV fluids and serial CBC." }
```
Sets `clinician_signed_off`, signer, timestamp; appends `SIGN_OFF` audit. Errors: `404`.

> Note: an earlier version of this document flagged `reports.py` for using `datetime.now(timezone.utc)` in this handler without importing `datetime`/`timezone`. That is no longer true — `from datetime import datetime, timezone` is imported at the top of the module, so the endpoint sets `signed_off_at` normally.

#### `GET /reports/{report_id}/fhir`

Roles: `doctor`, `lab_staff`, `compliance`. Builds and persists a FHIR R4 `Bundle` (`type: collection`) containing:

1. `Patient` (NDHM profile, name, gender, birth year)
2. One `Observation` per `LAB_PARAMETER` (LOINC code from `features/schema.py::loinc_for`, valueQuantity, referenceRange, interpretation)
3. One `RiskAssessment` per registry head that scored (`status == "ok"` and a `triage_level`), plus a synthetic `overall` resource for the registry roll-up — each with `prediction[].qualitativeRisk` from the local `urn:medreport:triage-level` system, optional `probabilityDecimal`, `outcome.text`, `basis[]` pointing at the Observations that fed it, and the MoE confirmation carried as `comment` text
4. `DiagnosticReport` (LOINC `11502-2`, `result` → every Observation, `hasMember` → the `overall` RiskAssessment, conclusion with risk summary)

Writes `FHIR_EXPORT` audit. Returns the bundle JSON.

**No `Condition` resources are emitted.** A screening confirmation is not a diagnosis, and the
exporter cannot attest a clinical verification status, so the MoE outcome stays in
`RiskAssessment.comment` ("Screen confirmed." / "Screen detected nothing above routine.", then the
probability and the `basis` string). The only code systems appearing in a bundle are LOINC, UCUM,
the HL7 v3 observation-category/interpretation systems, and the two local `urn:medreport:*` systems;
the `icd10_code` and `snomed_rxnorm` entity columns are not exported.

#### `POST /reports/{report_id}/analyze-gemini`

Re-runs Gemini clinical narrative plus the full registry inference pass (`disease_ml_service.run_inference` → v2 envelope over every enabled model) on demand and caches the result in `risk_assessment.gemini_insights.disease_ml_results`. Patients may trigger only for their own reports. Returns `{ success, analysis, model }`.

#### `GET /reports/{report_id}/summary-pdf`

Any authenticated user, but a `patient` may only download their own report (`403` otherwise). Generates the patient-facing summary PDF on demand with `app/services/pdf_service.py`: the plain-language `gemini_insights.patient_friendly_explanation`, the overall risk tier and composite score, an abnormal-marker table (parameter, value, unit, reference range, flag) with tier colours, `urgency_level`, `recommended_next_steps` and `key_abnormalities` when present, a sign-off line when signed, and the AI-assistance disclaimer. Returns `application/pdf` with `Content-Disposition: attachment; filename="summary-<first 8 of report_id>.pdf"`; a missing narrative still produces a PDF saying no summary is available. Logs a `SUMMARY_EXPORT` audit entry with `details.format = "pdf"`; `404` for an unknown report.

### 9.4 ML Registry — `/api/v1/ml`

Both routes require a bearer token, are read-only, and never trigger training.

#### `GET /ml/metadata`

What the generic frontend card reads before a report exists: every known registry key with

```json
{
  "schema_version": "2.0",
  "models": [
    {
      "key": "anemia",
      "enabled": true,
      "loaded": true,
      "metadata": { "required_features": ["..."], "triage_map": {"...": "..."}, "disclaimer": "..." },
      "card_available": true,
      "metrics": { "roc_auc": 0.9898, "n": 901 }
    }
  ]
}
```

`enabled` reflects `ML_ENABLED_MODELS`; `loaded` is whether the head resolved (an unresolvable
model reports `loaded: false` — the same answer the inference path gives). `metrics` come from
the artifact's `model_card.json`.

#### `GET /ml/cards/{key}`

The generated model card: `{ key, available: true, artifact_dir, markdown, card }` for learned
heads (markdown + JSON twin under `artifacts/<key>/<version>/`). Keys with no card — the
guideline calculators — return `available: false` with a reason pointing at
`app/ml/labels.py` or the `training.train` command. Unknown keys return `404`.

### 9.5 Clinical, Consent & Governance — `/api/v1/clinical`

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

Note: this route has no ownership or role check — any authenticated user can read any patient's trends by ID.

#### `GET /clinical/risk-trends/{patient_id}`

Returns the composite risk score and tier across all `COMPLETED` reports, oldest first, for longitudinal risk charts. Enforces patient access through `_assert_patient_access`: a `patient` may read only their own (`403` otherwise); clinical staff (`doctor`, `lab_staff`, `compliance`) may read any patient.

Response:
```json
{"patient_id": "...", "risk_trends": [
  {"date": "2026-01-05", "report_id": "...", "composite_score": 42.0,
   "risk_tier": "Moderate", "filename": "lab.pdf"}
]}
```

Reports with no `RiskAssessment` are skipped. This is the only one of the two trend routes that checks ownership.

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

### 9.6 Error Model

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
| 6 | Gemini text-only extraction (`extract_lab_parameters_from_document`) | Returns `[]` on failure; pipeline continues |
| 7 | Delete temp decrypted file | Best effort |
| 8 | PHI de-identification, token vault, `DE_ID` audit | — |
| 9 | Regex NER + ontology normalization | — |
| 10 | Merge entities: Gemini first, then regex, deduplicated by lowercase parameter name | — |
| 11 | Persist `ClinicalEntity` rows | — |
| 12 | Hybrid risk scoring (rules + XGBoost + SHAP) | — |
| 13 | Registry inference: `disease_ml_service.run_inference` runs every head in `ML_ENABLED_MODELS` (raw legacy dict for DengueNet/MalariaNet, canonicalized SI dict for the lab-panel heads) and returns the v2 envelope + deprecated legacy aliases | Per-head failure is captured inside the envelope as `status: "error"`; the pipeline continues |
| 14 | Gemini clinical insights (with deterministic fallback), built disease-agnostically from the envelope's `models`/`rollup` | Always returns a result dict |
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

### Disease-result write path (v2 envelope)

The worker stores the full envelope from `run_inference` inside the insights JSON —
`gemini_insights["disease_ml_results"]` (the whole `{schema_version, models, rollup, moe, demographics}`
dict) and `gemini_insights["disease_ml_rollup"]` (the roll-up alone). The write itself is
single-pass; nothing is computed twice per report.

On **read** (`GET /reports/{id}`), a cached blob whose `schema_version` differs from the
service constant `SCHEMA_VERSION = "2.0"` — including pre-registry v1 blobs, which have no
`schema_version` at all — is treated as stale: the endpoint re-runs `run_inference` over the
stored entities (plus known patient demographics) and overwrites the cache before responding.
Cached v2 results are served as-is, so registry changes force recomputation without any
migration script.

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

### 11.4 DengueNet v5.1 (`ml/dengue_model.py`)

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

**Training data (v5.1 leak fix).** The reported training set is the four real cohorts — **3,842 rows** (`docs/paper/results.md` §3) — loaded via `data_loader.load_combined_dataset()`, which now defaults to `include_synthetic=False`. Before v5.1, `_load_dataset1` fabricated NS1, IgM, SGPT, SGOT, BUN and bilirubin **from the label** for the Jamalpur CBC cohort (a label-dependent Bernoulli for serology, `is_pos`-scaled uniforms for the rest); two of those are Expert A inputs, so part of the score was a readout of the answer key. The columns now carry the documented missing-value default, exactly as in the other cohorts, and `_stamp()` in `data_loader.py` attaches a cohort name and cohort-scoped participant key to every row so grouped validation is possible. Synthetic severe rows survive only as a stress test of the generator, never as reported training data. The cache at `dengue_model_cache.pkl` is version-checked against `MODEL_VERSION = "DengueNet v5.1"`, so pre-fix v5 caches are rebuilt, not reused.

**Measured performance (computed at training time).** The old hard-coded `cv_auc_mean: 0.9941` constant is gone; every number in `model_info` is measured on the loaded data via `StratifiedGroupKFold` (5 folds) grouped on the participant key, plus leave-one-cohort-out generalisation. Values below from `docs/paper/results.md` §3 / `dengue_classifier.model_info`:

| Evaluation (full-panel expert) | AUROC | Sensitivity | Specificity | Other |
|---|---|---|---|---|
| Grouped cross-validation | 0.9354 ± 0.0072 | 0.978 | 0.730 | PR-AUC 0.9611, calibration slope 1.010 |
| CBC-only expert (grouped CV) | 0.9338 ± 0.0066 | 0.985 | 0.698 | |

| Leave one cohort out | AUROC | Sensitivity | Specificity | Reading |
|---|---|---|---|---|
| hospital_differentials_301 | 0.9185 | 0.899 | 0.777 | |
| jamalpur_cbc_2086 | 0.5216 | 0.520 | 0.520 | the honest consequence of removing the label-derived leak — this cohort was previously scored near-perfectly on invented serology |
| munshiganj_triage_1523 | 0.9922 | 0.750 | 0.991 | |
| serology_cbc_1000 | 0.9999 | 1.000 | 0.784 | a label artifact (the cohort's CBC columns are defaults and its outcome *is* the serology), not external validation |

**Output payload:** grade, severity label/color, confidence %, `class_probabilities`, SHAP top-6, `is_positive`, `needs_urgent_care`, panic alerts, active expert, clinical ratios, extracted biomarkers, model info. The `class_probabilities` are a real two-part output (v5.1): the positive/negative split is the calibrated model probability, and the positive mass is placed on the WHO sub-grade assigned **from the measured panel** (platelets, haematocrit, AST) — documented in `class_probabilities_note`, sub-grade probabilities are not learned quantities.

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

The model is now a **lazy registry head** under key `malaria`, wrapped by `adapters.malaria_head` (`app/ml/registry.py`): nothing trains at package import, the ensemble loads on first `get_model("malaria")`, and its result block carries the untouched legacy payload under `legacy` with `triage_map = {0: routine, 1: soon, 2: soon, 3: urgent}`. Because of the lazy load, `model_info` is empty until `ensure_ready()` runs — `get_model_info()` calls it for you. The measured numbers below come from that populated `model_info` / `malaria_training_report.json`, and match `docs/paper/results.md` §3 (detection AUROC 0.8361, severity 0.9421).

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

### 11.6 Model registry, base contract and the v2 envelope

**Registry (`ml/registry.py`).** Ten keys are registered — `dengue`, `malaria`, `anemia`,
`diabetes`, `nafld`, `dyslipidemia`, `thyroid_nhanes`, `ckd_stage`, `ckd_kfre`, `ascvd` — each as
an import string or factory that **never runs at package import time**; `get_model(key)` resolves,
`load()`s once and caches, and a broken model or one whose artifact is missing resolves to `None`
so the envelope block reports `status: "disabled"` instead of falling back to a rule (a head
without its artifact logs the `training.train --task <key>` command that produces it). Adding a
model is one decorator call plus an entry in `ML_ENABLED_MODELS`. The envelope carries **every**
registered key: `run_all` scores the enabled list and then fills in `registry.disabled_block()`
for the registered keys it left out, so a narrowed deployment shows what it chose not to run
instead of silently dropping those cards. `thyroid_uci` is deliberately
**not registered**: its 215-row 1986 UCI cohort is a benchmark, and registry.py must not make it
reachable from a real report.

**Base contract (`ml/base.py`).** `BaseDiseaseModel` declares `key`, `version`,
`required_features`/`optional_features`, a `triage_map` from model-specific classes onto the
shared vocabulary `TRIAGE_LEVELS = ("routine", "soon", "urgent")`, and `check_inputs()` which
returns an `InputCheck` (`ok`, `missing_required`, `present`, `coverage`). A panel too thin for a
head's declared inputs **abstains**: `status: "insufficient_data"`, `triage_level: null`, no
probability emitted. Status constants: `STATUS_OK`, `STATUS_INSUFFICIENT`, `STATUS_DISABLED`,
`STATUS_ERROR`.

**Roll-up (`ml/rollup.py`).** Only `status: "ok"` blocks contribute a level; the highest level
wins (`routine < soon < urgent`), every head at that level is listed in `drivers`, and abstained /
disabled / errored keys are listed in `not_scored`, of which `disabled` repeats the registered keys
that `ML_ENABLED_MODELS` left out. Nothing scored ⇒ the roll-up has **no level**,
never a default "routine" — "an absent result is not a reassuring one". Heads that escalate on a
measured value (a tuple alert, e.g. HbA1c ≥ 10 %) appear in `escalated_by_measured_value`.

**MoE router (`ml/moe_router.py`).** The roll-up cannot say which experts looked at the panel nor
carry a co-detection, so the predict pass runs through three stages. `route()` gates each enabled
head on its own `check_inputs()` and records a per-head `routing` block (`activated_by`,
`text_markers`, `priority`, `eligible`, `gate`); the gate is **advisory** — priority ranks and
explains, and never suppresses an eligible expert, because a gate that traded a missed co-infection
for a shorter pass is the wrong trade in a triage tool. `confirm()` owns the predict loop (per-head
error containment) and applies one rule: `confirmed = status "ok" and triage_level in
("soon", "urgent")` — the head's own triage map placed the finding above routine **after any
escalation**, *not* that the condition is present (`thyroid_nhanes` maps subclinical dysfunction to
routine, so it detects without confirming); `confidence` stays `null` for a guideline equation.
`aggregate()` publishes the `moe` block, and each model block carries its nested `routing` /
`confirmation`. `run_inference` mirrors `moe`, `confirmed_conditions` and `overall_risk_summary`
flat; the legacy `overall_risk` string keeps its dengue-only meaning. The envelope's
`schema_version` deliberately stays `"2.0"` (`reports.py` uses it as the cache-freshness trigger);
the `moe` block versions itself `"1.0"`, and old cached blobs simply have no `moe` key — every
consumer guards on its presence. See docs/10-disease-service.md §5.5.

**Envelope (`ml/disease_ml_service.py`, `SCHEMA_VERSION = "2.0"`).**

```json
{
  "schema_version": "2.0",
  "models": {
    "<key>": {
      "status": "ok | insufficient_data | disabled | error",
      "triage_level": "routine | soon | urgent | null",
      "probability": 0.42, "class_probabilities": {"...": 0.42},
      "shap": [{"feature": "...", "value": 1.2, "shap": 0.31}],
      "alerts": ["..."], "missing_required": [], "coverage": 0.83,
      "feature_units": {"Hemoglobin": "g/dL"}, "held_out_covariates": ["Sex", "Race"],
      "model_card_url": "/ml/cards/<key>", "disclaimer": "Research use only. ...",
      "routing": { "activated_by": ["..."], "priority": 1, "eligible": true,
                    "gate": "panel-complete", "...": "absent on pre-MoE blobs" },
      "confirmation": { "confirmed": true, "confidence": 0.42, "basis": "who-grade:2",
                         "...": "confidence stays null for a guideline equation" },
      "legacy": { "...": "untouched DengueNet/MalariaNet payloads (adapters only)" }
    }
  },
  "rollup": { "triage_level": "urgent", "drivers": ["dengue"], "scored": ["..."],
              "not_scored": ["..."], "disabled": ["..."],
              "method": "max over the shared urgency vocabulary ...",
              "escalated_by_measured_value": ["..."], "note": "..." },
  "moe": { "schema_version": "1.0",
            "confirmed_conditions": [{ "key": "...", "display_name": "...", "triage_level": "...",
                                        "confidence": 0.42, "predicted_class_label": "...",
                                        "basis": "calibrated-threshold@0.42" }],
            "overall_triage": "urgent", "overall_risk_summary": "Co-detection: A (…) + B (…)",
            "co_detections": 2, "active_experts": ["..."],
            "skipped_experts": {"<key>": {"missing_required": ["..."], "coverage": 0.5}},
            "disabled_experts": ["..."], "errored_experts": [],
            "routing": {"<key>": {"...": "same shape as models.<key>.routing"}},
            "method": "panel-completeness gate ... advisory marker ranking ...",
            "note": "...", "disclaimer": "Research use only. Not a diagnosis. ..." },
  "confirmed_conditions": ["... mirror of moe.confirmed_conditions ..."],
  "overall_risk_summary": "Co-detection: A (…) + B (…)",
  "demographics": { "Age": 34, "Sex": "female" },

  "dengue": { "...": "deprecated alias → models.dengue.legacy" },
  "malaria": { "...": "deprecated alias → models.malaria.legacy" },
  "predicted_grade": 2, "combined_grade": 2,
  "combined_grade_note": "Deprecated: max() over the two WHO 0-3 grades ... read rollup.triage_level instead."
}
```

The legacy top-level keys (`dengue`, `malaria`, `predicted_grade`, `combined_grade`,
`malaria_grade`, …) survive unchanged because the cached insights blob, the model-info routers and
older readers still consume them; new code must read `models` / `rollup` / `moe`. Demographics (age, sex)
are parsed from the report header block or taken from the patient profile — they are inputs to
every guideline equation but never to the learned feature matrices.

### 11.7 Shared feature layer (`ml/features/`)

One definition of every analyte, used identically by the offline pipeline and the online service:

| Module | Role |
|---|---|
| `schema.py` | Canonical feature registry: name, expected unit, LOINC code (also read by `fhir_service`, fixing the documented SNOMED-in-LOINC defect), OCR aliases, per-task membership |
| `units.py` | Unit-string-driven conversions (SI ↔ conventional US units); values are never guessed from magnitude. Mirrored in `data/manifests/unit_conversions.json` |
| `plausibility.py` | Hard physiological bounds per feature; out-of-bound values are **dropped** (model then abstains), never clipped into fabricated values |
| `clinical_ratios.py` | The 7 dengue ratios, previously duplicated in `data_loader` and `dengue_model`; `tests/test_feature_layer.py` pins byte-level agreement with the original formulas |

### 11.8 Learned lab-panel heads (`ml/lab_models.py`, `ml/anemia_model.py`, `ml/lab_head.py`)

Five XGBoost heads trained on US NHANES (plus one unregistered UCI benchmark head). They share
`LabHead`: load the joblib bundle from `artifacts/<key>/v1.0/`, abstain if required features are
missing, score the canonical-unit vector, floor saturated isotonic probabilities to
[0.001, 0.999], emit averaged-over-calibration-folds SHAP and head-specific alerts — including
tuple alerts that can escalate `triage_level` on a measured value the model was not allowed to
see. Label inputs are excluded from features by `labels.LABEL_INPUTS` +
`data_pipeline.build_datasets` (`labels.assert_non_circular`), so no head is a restatement of the
equation that defined its target.

Measured held-out metrics (`docs/paper/results.md` §1; per-head detail, caveats and bootstrap CIs
in `backend/app/ml/artifacts/<key>/v1.0/model_card.md`):

| Head (`key`) | Positive class | Required features (abstain below) | n | AUROC (95% CI) | Sens | Spec | PPV | Threshold |
|---|---|---|---|---|---|---|---|---|
| AnemiaNet v1 (`anemia`) | anemia (WHO 2011; Hb is the label input) | Hct, Platelets, WBC, MCV, MCH, RDW | 901 | 0.9898 (0.9842–0.9935) | 0.938 | 0.955 | 0.717 | 0.1630 |
| GlycemicStatus v1 (`diabetes`) | diabetes (ADA 2024; HbA1c/FPG excluded as inputs) | Age, BMI, Creatinine, Hb, Total Cholesterol | 866 | 0.8868 (0.8476–0.8934) | 0.848 | 0.720 | 0.404 | 0.1743 |
| LipidAction v1 (`dyslipidemia`) | actionable (ATP-III/ICMR; HDL/LDL/TG excluded) | Total Cholesterol, Age, BMI | 457 | 0.8563 (0.7961–0.8549) | 0.784 | 0.685 | 0.521 | 0.2403 |
| FibrosisSignal v1 (`nafld`) | advanced-fibrosis risk (FIB-4 surrogate, **no biopsy/imaging label**) | GGT, ALP, Bilirubin, Hb, Hct | 811 | 0.8322 (0.7854–0.8388) | 0.815 | 0.677 | 0.378 | 0.1731 |
| ThyroidPattern v1 (`thyroid_nhanes`) | overt hypothyroid (ATA 2012; TSH/FT4 excluded) | Total T4, Age | 1237 | 0.7867 (0.6585–0.8124) | 0.500 | 0.847 | 0.075 | 0.0296 |

Notes the cards insist on: AnemiaNet keeps Hematocrit while excluding Hemoglobin, so it largely
recovers the withheld analyte by proxy — its value is corroboration and OCR-discordance detection,
not new information. The thyroid head is a screening pattern with low PPV (rare positive class in
the source cycles), and the UCI variant (`thyroid_uci`, 215 rows of 1986 assays) stays out of the
registry entirely. Heads whose required features include BMI, GGT, ALP or Total T4 abstain on
CBC-only Indian panels — correctly, as `insufficient_data`.

### 11.9 Guideline calculators (`ml/calculators.py`)

Three tasks are published equations, not learned models — training an XGBoost to reproduce a label
that *is* the equation measures arithmetic, not medicine — so they ride the same registry under
`task: "calculator"` with the same abstention contract, and their result blocks carry
**`probability: null`** by construction. `Age` and `Sex` are genuine inputs and are passed in from
the demographics extraction; all coefficient tables are verified against published worked
examples (`tests/test_labels.py`, `labels.COEFFICIENT_VERIFICATION`).

| Key | Equation | Required inputs | Output → triage |
|---|---|---|---|
| `ckd_stage` | CKD-EPI 2021 (race-free) eGFR + KDIGO 2012 G×A heat map | Creatinine, Age, Sex (optional Urine ACR) | low→routine, moderate→soon, high/very_high→urgent; a staging prompt, not a CKD diagnosis (no 3-month persistence available) |
| `ckd_kfre` | Tangri 2011 KFRE, 4-variable unless all four supplementary analytes present (then 8) | Creatinine, Age, Sex, Urine ACR | low <5 % / moderate 5–10 % / high ≥10 % five-year kidney-failure risk → routine/soon/urgent |
| `ascvd` | Pooled Cohort Equations 2013 | Age, Sex, Total Cholesterol, HDL | Currently reports `status: "disabled"`: the 48 PCE coefficients have no verifiable transcription (`data/manifests/pce_coefficients.json` absent), so no risk number is issued; the block still surfaces measured lipid findings. `labels.pce_10yr()` is unimplemented by design |

### 11.10 Data Loader (`ml/data_loader.py`)

- DS1 `dengue_hematological_2086.csv` → cohort key `jamalpur_cbc_2086`
- DS2 `dengue_clinical_1523.csv` → `munshiganj_triage_1523`
- DS3 `external_dengue_1000_serology.csv` → `serology_cbc_1000`
- DS4 `external_dengue_301_cbc.csv` → `hospital_differentials_301`
- Held-out `dengue_hematology_1329_bd.csv` (`load_held_out_hospital_test(include_serology)`)
- `_stamp(out, cohort, ids)` attaches `cohort` + a cohort-scoped `participant` key to every row;
  these are the group labels for `StratifiedGroupKFold`, so a patient can never train on a fold
  that has seen their own samples
- `compute_clinical_ratios()` delegates to `features/clinical_ratios.py` (7 ratios)
- Synthetic severe cases (`_generate_synthetic_severe`) exist for stress testing only;
  `load_combined_dataset(include_synthetic=False, ...)` is the default, and the reported training
  set is the 3,842 rows from the four real cohorts

Dataset provenance and licenses are described in `backend/app/ml/data/README.md` (CC BY 4.0,
Mendeley Data).

### 11.11 Data pipeline, training and paper artefacts

The reproducible path from public data to every quoted number (`app/ml/data_pipeline/`,
`app/ml/training/`), run from `backend/`:

| Command | Module | Output |
|---|---|---|
| `python -m app.ml.data_pipeline.fetch_nhanes --cycle <cycle>` | idempotent, checksummed, resumable downloads | `app/ml/data/raw/nhanes/…` + `manifests/datasets.json` entries (url, sha256, licence, citation) |
| `python -m app.ml.data_pipeline.fetch_uci` | UCI thyroid (id 102) static-zip fetch, hashed into the manifest | `app/ml/data/raw/uci/…` |
| `python -m app.ml.data_pipeline.verify_manifest` | re-hashes every raw file, asserts licence/citation fields | exit 1 on any mismatch |
| `python -m app.ml.data_pipeline.build_datasets --task all` | raw → one deterministic parquet per task (byte-identical reruns), audited feature lists via `labels.assert_non_circular` | `app/ml/data/processed/*.parquet`, `data/data_quality/<task>.json` |
| `python -m app.ml.training.train --task <key>` | fixed protocol: participant-level 70/15/15, frozen hyperparameters, calibration chosen by inner-fold Brier, test scored **once**, definitional-baseline comparison on the same rows | `artifacts/<key>/v1.0/{model.joblib, feature_schema.json, model_card.json, model_card.md, training_report.json}` |
| `python -m app.ml.training.evaluate --task <key>` | re-verifies a trained head against its recorded report | appended evidence for the card |
| `python -m app.ml.training.consolidated_results` | reads artifacts as they are (nothing retyped) | `docs/paper/results.md`, `docs/paper/results.json` |
| `python -m app.ml.training.recalibrate --task <key> --csv cohort.csv --label-col <col>` | fits slope/intercept + a local threshold on a labelled local cohort (dry run unless `--write`) | `artifacts/<key>/<version>/recalibration.json` |
| `python -m app.ml.training.figures` | renders from `training_report.json` only; missing fields skip with a warning | `docs/paper/figures/` |

Model cards are generated from `training_report.json` (`training/report.py`), so a card number
cannot drift from the run that produced it, and unmeasured values print as "not measured".

Older ad-hoc scripts remain for the legacy ensembles: `run_full_comparison_benchmark.py`,
`train_and_evaluate_new_cohort.py`, `test_dengue_accuracy.py`, `test_external_accuracy.py`,
`test_new_datasets_all_versions.py` (run with `backend` on `PYTHONPATH`), plus
`train_malaria.py` for the MalariaNet cache.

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

### 12.1 Text-only lab extraction

`extract_lab_parameters_from_document(file_path, mime_type, ocr_text)`:

- Sends the prompt plus inline bytes for images (JPEG/PNG/WebP) or PDFs, and up to 4,000 chars of OCR text.
- Requests strict JSON with `parameters[]`: canonical name, numeric/raw value, unit, reference range, flag, ICD-10, SNOMED/RxNorm.
- Canonicalizes names for the registry (Platelet Count, Hematocrit, WBC Count, Hemoglobin, Neutrophil/Lymphocyte %, NS1, IgM, SGPT, SGOT, BUN, Bilirubin, Creatinine, Malaria Parasite/RDT, Parasite Index, FBS, MPV, PDW, plus the lab-panel analytes mapped through `ml/features/schema.py` aliases).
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

The prompt is **disease-agnostic**: `_model_output_block()` renders one line per registry head from the v2 envelope's `result["models"]` — what each head scored (class, probability or "equation, no probability"), its alerts — plus the `rollup` line "overall triage: <level> driven by <drivers>", or the abstention reason for heads that did not score. Adding a model to the registry changes the narrative input without any prompt edit.

When every model fails, `_build_deterministic_insights()` produces the same rules-based payload from the flags and — again via `result["models"]`/`rollup`, not a hard-coded DengueNet read — a finding sentence per scored head, with `model = "Clinical Rules Fallback Engine"`.

> PHI note: Gemini receives **de-identified text only**, after local de-identification,
> encrypted vault persistence, and the residual-PHI gate. Raw document bytes never leave
> the host. `EXTERNAL_LLM_MODE=disabled` (default) sends nothing; `redacted_text` is opt-in.
> Regex redaction is not proof of anonymity.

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

> The vault is persisted **encrypted** in `phi_token_vault` (AES-256-GCM envelope,
> local KEK or AWS KMS; rotate with `python -m app.cli.rotate_phi_vault`).
> Re-identification is audited (`PHI_REIDENTIFY`, token count + purpose only).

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

`RiskAssessment` is emitted without an NDHM profile (none is published for it), with `id`
`ra-<model>` and `fullUrl` `urn:uuid:ra-<model>`, including `ra-overall` for the registry roll-up.

Observation coding uses LOINC (unresolved analytes fall back to the local
`urn:medreport:unmapped-analyte` system); interpretation uses HL7 v3 (`N`/`H`/`L`); triage levels
use the local `urn:medreport:triage-level` system, and model provenance rides in the
`urn:medreport:model-card` identifier. No `Condition` resources are produced and no SNOMED CT or
ICD-10 codes appear in a bundle.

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

Routed single-page React app: `frontend/src/App.tsx` for the workspaces,
`frontend/src/pages/` for the public landing and sign-in routes, and
`frontend/src/auth/session.ts` for the authentication/authorization split.

### 14.1 Bootstrap

- `main.tsx` mounts `<App />` under `React.StrictMode`, wrapped in `BrowserRouter`.
- On mount, `App` restores `token` + `user` through `readSession()`. With no
  session it renders the public page for the current path (`HomePage` on `/`,
  `LoginPage` on `/login`); no data is fetched and no workspace mounts.
- `signIn()` authenticates only. `App` then writes the session and navigates to
  `homePathFor(user.role)`, using the role from the API response.
- Logout clears both keys (`clearSession()`) and navigates to `/login`.

### 14.2 Routes / views

Authorization lives in one table (`ROLE_VIEWS` in `auth/session.ts`); an effect in
`App.tsx` redirects anyone who lands on a view their role cannot open.

| Route | Roles | Contents |
|---|---|---|
| `/` | public | Product overview, module map, pipeline, compliance grid |
| `/login` | public | Credential form; demo chips fill the fields but do not log in |
| `/doctor` | doctor, compliance | KPI cards, prioritized risk queue, risk charts, selected report detail, SHAP waterfall, registry model grid (`DiseaseModelGrid`), sign-off form, FHIR download |
| `/lab` | doctor, lab_staff | Upload panel, ingestion queue, OCR confidence/QC status, patient roster, manual review indicators |
| `/patient` | all roles | Report list, plain-language summary, entity table, biomarker trend line charts, consent controls |
| `/audit` | doctor, compliance | Hash-chain verification result, latest audit entries with hashes/actors |

`GET /clinical/audit/verify` and `/audit/logs` accept only `doctor` and
`compliance`, so the audit workspace is no longer offered to lab staff; the old
tab showed them a page that the API rejected with 403.

### 14.3 Key Components & State

- `frontend/src/components/DiseaseModelCard.tsx` — the single registry-driven renderer that replaced the hand-written `DengueNetV5Card` and `MalariaNetV2Card` (both deleted from `App.tsx`). It exports `DiseaseModelGrid`, which resolves the v2 envelope from whichever key the payload carries (`selectDiseaseML`), orders one card per model urgent → soon → routine → abstained (`insufficient_data`/`error`) → `disabled` (`orderModels`), and renders each block straight from its declared fields: triage badge, probability (a null calculator probability is printed as an equation, never as 0%), class probabilities, SHAP terms, alerts, coverage, `feature_units`, `missing_required`/`missing_features`, model metrics, the model-card link and the research-use disclaimer. Headline names/triage wording come from `GET /ml/metadata`, fetched once per session, with the registry key as fallback — so a newly registered model renders without a frontend change.
- Theme toggle (dark/light) persisted in `localStorage`.
- Add-patient modal (staff roles); sign-in moved to the `/login` route.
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
| Model registry metadata | `GET /api/v1/ml/metadata` (loaded once per session by `DiseaseModelGrid`; also reports any active `recalibration` per key) |
| Model card | `GET /api/v1/ml/cards/{key}` (linked from each card via `model_card_url`) |

### 14.5 Styling

- Tailwind loaded from a CDN in `index.html`; the app relies on utility classes directly.
- Inter + JetBrains Mono via Google Fonts.
- Design is dark-first with a light theme variant.

> Because Tailwind is a CDN runtime, production builds are not tree-shaken and depend on network access to `cdn.tailwindcss.com`. For production, install Tailwind and build CSS locally.

---

## 15. Testing & Verification

### 15.1 Full Suite

Run everything from the repository root:

```bash
python -m pytest tests -v            # full suite
python -m pytest tests -q -m 'not slow'   # fast CI lane (skips artifact-touching tests)
```

`pytest.ini` sets `testpaths = tests` and declares a `slow` marker for tests that touch or
retrain a model artifact (`test_dengue_model.py`, `test_malaria_model.py`, `test_ml_golden.py`);
they are excluded from the fast lane. All modules share `tests/conftest.py`, which puts
`backend/` on `sys.path`, points `DATABASE_URL` at a temporary SQLite database before
`app.core.config` is imported, and creates the schema once per session — so the suite needs no
PostgreSQL, a single test file runs standalone, and nothing touches `storage/`.

### 15.1.1 Inventory — 16 test modules

| Module | Covers |
|---|---|
| `test_pipeline.py` | Core PHI/AES/NER/risk/FHIR/audit-chain integration checks |
| `test_api_routers.py` | HTTP layer via `TestClient`: auth, RBAC, consent, patients, trends, reports scoping, the deprecated ML aliases, `/ml/metadata` + `/ml/cards/{key}`, alerts, audit verify + tamper detection |
| `test_dengue_model.py` (`slow`) | DengueNet v5.1 training path, no-leak defaults, measured `model_info` |
| `test_malaria_model.py` (`slow`) | MalariaNet cohorts, screening band, completeness, external metrics (table below) |
| `test_disease_ml_service.py` | v2 envelope assembly, legacy aliases, demographics extraction, dual lab dicts |
| `test_feature_layer.py` | Units, aliases, plausibility drops, byte-level agreement of the 7 ratios with the original formulas |
| `test_labels.py` | Published-equation labels against worked examples; `assert_non_circular` |
| `test_ml_registry.py` | Lazy resolution, disabled blocks, `known_models()` set, `thyroid_uci` absence |
| `test_ml_rollup.py` | Max-over-shared-vocabulary, abstentions never default to routine, escalation |
| `test_moe_router.py` | The three MoE stages: routing gate names missing analytes, advisory `priority` never suppresses an eligible expert, co-infection confirms both heads and names both, equation heads confirm with `confidence` null, disabled heads visible but unable to confirm, escalation confirms at the raised level, abstentions keep their own block, errors contain to `errored_experts`, `confirmed_conditions` urgent-then-confidence ordering |
| `test_ml_recalibration.py` | Platt map in log-odds space, identity/absent file, malformed file ignored, live file swap without restart, threshold + `sens_spec_note` |
| `test_ml_heads.py` | `LabHead` abstention, probability floor, feature echo, alert escalation |
| `test_ml_anemia.py` | AnemiaNet head behaviour and Hct-proxy caveat |
| `test_ml_calculators.py` | CKD-EPI/KDIGO/KFRE calculators; ASCVD stays `disabled` without the coefficient manifest |
| `test_ml_training.py` | Training harness determinism and artifact/card wiring |
| `test_ml_golden.py` (`slow`) | Golden-file regression of a canonical panel through the registry (see below) |

`tests/golden/` pins two anchors recorded at the registry/P0 boundary: `dengue_lab_vector.json`
(the exact feature vector that reaches DengueNet, so ratio consolidation cannot shift cached
positions) and `dengue_malaria_run_inference.json` (the full `run_inference` payload with volatile fields — `model_info`, `explain` — and the v2
envelope keys `schema_version`, `models`, `rollup`, `demographics`, `screened_models`,
`combined_grade*`, plus the three MoE mirrors `moe`, `confirmed_conditions`,
`overall_risk_summary`, excluded — the golden guards the dengue/malaria maths, and the MoE pass is
additive metadata over the same heads; the envelope itself is covered by
`test_disease_ml_service.py`, `test_ml_rollup.py` and `test_moe_router.py`). They were re-recorded
once at the v5.1 leak fix — dengue probabilities
moved, the malaria payload and input vector did not. Re-record deliberately:

```bash
RECORD_GOLDEN=1 python -m pytest tests/test_ml_golden.py
```

### 15.1.2 Core Suite — `tests/test_pipeline.py`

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
| `test_fhir_r4_export` | Bundle opens `Patient` → `Observation` → `DiagnosticReport` (holds for a bundle with no registry output; `RiskAssessment` entries are inserted before the report) |
| `test_fhir_observation_code_is_loinc_not_snomed` | Codes come from `features/schema.py` (`777-3`, not the row's SNOMED `429709005`); an unmapped analyte gets a non-LOINC system instead of a borrowed code |
| `test_fhir_emits_one_risk_assessment_per_scored_model` | `ra-ckd_stage` + `ra-overall` only (the `insufficient_data` head is absent), local triage coding, no `probabilityDecimal` for an equation, `method.text` = model version, `basis` cites the creatinine Observation, `DiagnosticReport.hasMember` → `urn:uuid:ra-overall` |
| `test_fhir_bundle_without_disease_ml_has_no_risk_assessment` | A pre-registry report exports its measurements and invents nothing |
| `test_cryptographic_audit_hash_chain` | Chain validity against a live database |

> The schema-failure this note used to describe (`no such table: audit_logs` when a single
> file ran first) is fixed: `conftest.py` now creates the tables once per session via an autouse
> fixture, so any file runs standalone. The risk/NER tests still initialise the service-layer models.

### 15.2 HTTP Router Suite — `tests/test_api_routers.py`

```bash
python -m pytest tests/test_api_routers.py -v
```

Using `fastapi.testclient.TestClient`, this suite covers root health, register /
login / `me`, duplicate email and bad credentials, invalid tokens, RBAC denial
for patients, consent grant + revoke, doctor-created patients and validations,
trends shape, report scoping, alerts, and audit-chain verification plus tamper
detection. Importing `app.main` creates the SQLite schema; because the registry is lazy
(`app/ml/registry.py`), collecting this suite no longer trains DengueNet the way the
pre-registry service did on package import.

### 15.3 Malaria Suite — `tests/test_malaria_model.py`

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

### 15.4 End-to-End

```bash
python backend/test_pipeline_e2e.py
```

### 15.5 Ad-hoc Scripts

- `test_upload_pipeline.py`, `test_uploaded_images.py`, `test_new_user_images.py`
- `test_model_multimodal.py`, `test_model_quotas.py`
- `ingest_test.py` (hardcoded absolute paths — edit before use)

### 15.6 Manual Verification Checklist

1. `GET /` returns operational status.
2. Login with each demo role returns a JWT.
3. Doctor can see all reports; patient sees only their own.
4. Upload a sample report; status transitions `QUEUED → PROCESSING → COMPLETED`.
5. Risk tier, SHAP rows, and entities appear in detail.
6. FHIR export contains `Patient`, one `Observation` per lab parameter, one `RiskAssessment` per
   scored registry head plus `ra-overall` (none at all when the report has no registry output), and
   a `DiagnosticReport` whose `hasMember` points at the roll-up. No `Condition` resources.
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

### 16.1 ML data & training commands (run from `backend/`)

| Command | Purpose |
|---|---|
| `python -m app.ml.data_pipeline.fetch_nhanes --cycle <cycle>` | Idempotent, checksummed, resumable NHANES download; records url/sha256/licence/citation in `data/manifests/datasets.json` |
| `python -m app.ml.data_pipeline.fetch_uci` | Fetches UCI thyroid id 102 via the canonical static zip, hashed into the manifest |
| `python -m app.ml.data_pipeline.verify_manifest` | Re-hashes every raw file; exits 1 on mismatch or missing provenance fields |
| `python -m app.ml.data_pipeline.build_datasets --task all` | Raw → deterministic per-task parquet + quality report; enforces `labels.assert_non_circular` |
| `python -m app.ml.training.train --task <key>` | Fits one head end-to-end; writes `artifacts/<key>/v1.0/` bundle + generated model card |
| `python -m app.ml.training.evaluate --task <key>` | Verifies a trained head against its recorded report (`--json` for machine output) |
| `python -m app.ml.training.consolidated_results` | Regenerates `docs/paper/results.md` + `results.json` from the artifacts themselves |
| `python -m app.ml.training.recalibrate` | Fits and (with `--write`) stores a local-cohort prior for one head |
| `python -m app.ml.training.figures` | Renders `docs/paper/figures/` from stored `training_report.json` files (never retrains) |
| `python -m app.ml.train_malaria` | Deterministic MalariaNet retrain; writes `malaria_training_report.json` |
| `RECORD_GOLDEN=1 python -m pytest tests/test_ml_golden.py` | Re-records the golden regression fixtures (§15.1) |

Legacy ensemble ad-hoc scripts (`run_full_comparison_benchmark.py`,
`train_and_evaluate_new_cohort.py`, `test_dengue_accuracy.py`, `test_external_accuracy.py`,
`test_new_datasets_all_versions.py`) still live under `app/ml/` and need `backend` on `PYTHONPATH`.

---

## 17. Known Limitations & Gaps

These are observable in the current codebase and should be addressed before production use.

1. ~~**Sign-off runtime bug**~~ — fixed: `routers/reports.py` now imports `datetime`/`timezone` at the top, and `POST /reports/{id}/signoff` sets `signed_off_at` normally.
2. ~~**Port mismatch:** README says `8000`; Vite proxy targets `8001`.~~ — resolved: the README,
   `docs/14`/`docs/15`/`docs/quickstart` and `frontend/vite.config.ts` all use **8001**.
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
17. ~~**Hardcoded benchmark metrics**~~ — **resolved in v5.1**: the constant `cv_auc_mean: 0.9941` is gone. DengueNet's `model_info` is now built from participant-grouped `StratifiedGroupKFold` and leave-cohort-out folds computed at training time, and every learned head's metrics come from the generated `model_card.json` written by `training.train` — `docs/paper/results.md`/`results.json` are regenerated by `training.consolidated_results`, never retyped.
18. **No frontend test suite:** no unit/E2E tests are configured.
19. **Duplicate node_modules trees:** both root and `frontend/` declare frontend dependencies, which can drift (root pins React 19.3 / Vite 8; frontend pins React 19.0 / Vite 6).
20. **Registry models are research-only:** every head emits the `BaseDiseaseModel.disclaimer` string ("Research use only. Not a diagnosis…"), the guideline calculators are staging prompts rather than diagnoses (KDIGO requires >3-month persistence for chronicity; KFRE is intended for eGFR <60 with albuminuria), and no model has clinical-validation, prospective or regulatory clearance.
21. **US NHANES → India domain shift:** the five learned heads (anemia, diabetes, NAFLD, dyslipidemia, thyroid) are trained on US NHANES survey cycles. Applying them to an Indian outpatient population is domain transfer, and the malaria cohorts showed in this project that transfer can cost real sensitivity (§11.5, model-card limitations). No Indian validation cohort exists for these heads. **Mechanism available:** `ml/recalibration.py` applies a fitted Platt map from `artifacts/<key>/<version>/recalibration.json` (fitted by `python -m app.ml.training.recalibrate`) before the class decision, so a deployment can correct the prior without retraining. **Still missing:** the cohort. No `recalibration.json` ships, so every published probability is the unmapped NHANES prior.
22. **Cross-sectional labels, no outcomes:** every NHANES-derived label is a rule over analytes measured in one visit — no prior report, no trend, no outcome follow-up. KFRE in particular is a risk equation whose survival outcome (treated kidney failure) cannot be measured in this data; nothing in the registry predicts progression, decompensation or death.
23. **Surrogate NAFLD label:** the `nafld` head's target is the FIB-4/NFS/APRI rule (FIB-4 ≥ 1.30 high band per its card), because no imaging or biopsy exists in the cohort — it detects agreement with a blood-based surrogate, not histological steatohepatitis.
24. **Aging thyroid panels:** the NHANES thyroid head trains on the 2007-2008 and 2011-2012 cycles (`THYROD_E`/`THYROD_G`; `data/manifests/datasets.json`), and the UCI benchmark cohort is 1986 Garavan Institute assays. Pooling them is refused (`fetch_uci.py`), and `thyroid_uci` is deliberately **unregistered** so it can never score a real report; its held-out AUROC is 0.7867 with PPV 0.075 — a screening pattern, not a diagnosis.
25. **No B12/folate in open NHANES:** the anemia head's morphologic typing (micro/normo/macrocytic) is from indices alone; B12 and folate assays are not in the open NHANES files used here, so a macrocytic picture raises an alert but cannot be attributed to a vitamin deficiency by this system (`labels.py`, `anemia_model.py`).
26. **BMI-dependent heads abstain on CBC-only Indian panels:** `diabetes` and `dyslipidemia` list BMI in `required_features`, and `nafld`/`thyroid_nhanes` need GGT/ALP or Total T4 — analytes an Indian CBC-only panel usually omits. Those heads return `insufficient_data` (correctly) instead of guessing, which means real-world coverage of the registry on routine Indian panels is narrower than the benchmark n suggests.
27. **Transaminases are constant across the dengue cohorts:** after the v5.1 leak fix, none of the four dengue training cohorts contributes measured SGPT/SGOT (DS1 now fills the documented defaults), so De Ritis and the transaminase features carry no discriminative signal in training — the panic-override rule on SGOT > 1,000 U/L and Expert A's edge depend on values the model largely learned as constants.
28. **Informative missingness:** a feature's absence is itself predictive (e.g. ferritin, 78 % missing in NHANES — its missingness pattern marks who got the test, `artifacts/anemia/v1.0/model_card.md` §7). Heads see NaN and XGBoost's learned default directions, which exploits this signal statistically without any head being able to distinguish "not ordered" from "ordered and failed".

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
| **abstention** | A head's refusal to score a panel that lacks its `required_features`: `status: "insufficient_data"`, `triage_level: null`, no probability. An absent result, not a normal one (`base.py::unavailable`) |
| **CBC** | Complete Blood Count |
| **calibration slope** | Fit of observed outcome on the model's predicted log-odds; 1.0 is ideal, >1 over-confident, <1 compressed/under-confident (`common.py::calibration_slope_intercept`) |
| **coverage** | Fraction of a head's declared features present in this panel (`InputCheck.coverage`, 0–1), reported per result block |
| **definitional baseline** | When a head's label *is* the published equation, the model cannot be a competitive baseline against it; such a comparison is marked "definitional, never a competitive baseline" and the card must say so (`train.py`) |
| **DPDP Act 2023** | India's Digital Personal Data Protection Act |
| **DSS / DHF** | Dengue Shock Syndrome / Dengue Hemorrhagic Fever |
| **DCA / net benefit** | Decision-curve analysis: `TP/total − FP/total·(t/(1−t))` at a threshold, compared against treat-all and treat-none (`common.py::decision_curve`) |
| **ECE** | Expected Calibration Error: prevalence-weighted gap between mean predicted probability and observed rate within equal-width bins (`common.py::expected_calibration_error`) |
| **FHIR R4** | Fast Healthcare Interoperability Resources, release 4 |
| **grouped CV** | Cross-validation whose folds never split a participant (grouped on the stamped participant key), stratified by class; DengueNet uses `StratifiedGroupKFold`, training uses 5-fold × 3 repeats |
| **ICD-10** | International Classification of Diseases, 10th revision |
| **leave-cohort-out** | Train on all but one cohort, score the held-out cohort: a transfer/domain-shift estimate (`dengue_model._leave_cohort_out`) |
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
| **triage_level** | The shared urgency vocabulary `TRIAGE_LEVELS = ("routine", "soon", "urgent")`; each head maps its own classes onto it and the roll-up takes the maximum (`base.py`, `rollup.py`) |
| **XAI** | Explainable AI |
| **WHO grade** | Dengue severity classification (0–3) used by DengueNet |

---

### Document Scope

This document reflects the code as shipped in this repository. Where the README and implementation differ, the implementation is described and the discrepancy is called out. Generated artifacts (`frontend/dist`, `__pycache__`, `node_modules`, `storage/encrypted_reports`) are runtime output and are not part of the application source.


---

## Addendum — 2026-12 clinical workflow, async reliability, regulatory

This single-file overview retains its historical body. The following supersedes
it where they conflict (authoritative detail in `docs/`):

- **Queue/storage:** `TASK_QUEUE_MODE=inline` (default) or `celery` (Celery+Redis,
  ack-late, retries/backoff, DLQ + `GET /reports/jobs/dlq` /
  `POST /reports/{id}/retry`); `STORAGE_BACKEND=local|s3`; upload accepts an
  `Idempotency-Key` header and records `file_sha256`. See `docs/14-deployment.md` §3.0.
- **Clinical workflow:** HITL OCR QC — `PATCH /reports/{id}/qc/entities` verifies
  cells and auto re-scores; doctor-only structured overrides —
  `POST /reports/{id}/override` (original output never mutated). See
  `docs/04-api-reference.md` and `docs/06-clinical-services.md` §9–10.
- **Governance:** every assessment persists a `model_versions` snapshot;
  `GET /ml/regulatory-status` serves the CDSCO MDR 2017 matrix;
  `GET /ml/drift-summary` serves PSI drift + abstention/override rates.
  Prospective validation: `python -m app.cli.prospective_eval`. See
  `docs/18-regulatory-cdsco.md`.
- **ABDM:** `ABDM_MODE=mock` (default offline M1/M2/M3 simulator) or `sandbox`
  (NHA credentials required, fail-closed `503`).
- **Frontend:** `App.tsx` is a ~700-line shell; workspaces live in
  `pages/DoctorDashboard.tsx`, `pages/LabDashboard.tsx` (QC editor),
  `pages/PatientPortal.tsx`, `pages/AuditDashboard.tsx` (regulatory/drift
  panels); typed calls in `api/client.ts` + `api/reports.ts`.
- **Data model:** 12 tables (added `clinician_overrides`); migration 004 adds
  QC columns + `model_versions`/`regulatory_classification`.

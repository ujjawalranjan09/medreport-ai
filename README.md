# MedReport AI: AI-Based Medical Report Analysis & Risk Scoring
**Project ID:** 2026-27-AIML-25  
**Institution:** Swami Keshwanand Institute of Technology, Management & Gramothan (SKIT), Jaipur  
**Affiliation:** Rajasthan Technical University (RTU), Kota  
**Session:** 2026-27  

---

## ⚠️ Research use only

Every score this platform produces is a **decision-support estimate, not a diagnosis** —
the same wording the pipeline itself attaches to every roll-up (`backend/app/ml/rollup.py`:
*"Research use only. Not a diagnosis."*). The registry heads are trained and validated on
**US reference cohorts** (NHANES, UCI); the domain shift from those US reference datasets to
the Indian hospital reports this product processes is a **stated limitation** of every model
card, not an afterthought: none of the heads has been validated on the South Asian outpatient
population that submits most reports. Guideline equations (KDIGO, KFRE, ASCVD) reproduce
published rules; learned heads corroborate them. Nothing here may drive a clinical decision
on its own, and a head that abstains (panel too thin, model disabled) must never be rendered
as a normal result — see `docs/12-security-compliance.md`.

## 📌 Overview
**MedReport AI** is a production-grade artificial intelligence platform engineered to transform unstructured laboratory reports (CBC, lipid profiles, blood glucose, and renal function tests) into structured, risk-scored clinical summaries with explainable AI (XAI) and standards-compliant interoperability.

### 👥 Project Team & Mentorship
- **Mentor:** Hari Mohan Bhati (Dept. of Information Technology)
- **Coordinator:** Dr. Priyanka Yadav (Dept. of Information Technology)
- **Student Team:**
  - Ujjawal Ranjan (23ESKIT179)
  - Suffiyan Khan (23ESKIT169)
  - Sumit Saini (23ESKIT170)
  - Yash Goyal (23ESKIT187)

---

## 🏗️ Architecture & Modules (Compliant with SRS v1.0)

1. **Module 1: Secure Ingestion & Bilingual Hindi-English OCR**
   - Supports PDF, PNG, and JPEG formats (up to 20MB) with MIME and header validation.
   - Encrypted at rest using **AES-256-GCM**.
   - Image deskewing, noise reduction, and contrast normalization via **OpenCV**.
   - Text extraction powered by **Tesseract 5.4** configured with `eng+hin` bilingual language models.
   - Automatic QC flagging for confidence < 75%.

2. **Module 2: PHI De-Identification & DPDP Act 2023 Compliance**
   - Detects and tokenizes Protected Health Information (Names, Mobile Numbers, Aadhaar, ABHA tokens, DOB, Pincodes) prior to ML inference.
   - Purpose-scoped consent tracking and revocation workflows.
   - Isolated token vault for authorized clinical re-identification.

3. **Module 3: Clinical NER & Terminology Normalization**
   - Fine-tuned **BioClinicalBERT** architecture for clinical entity extraction.
   - Normalization against standard terminologies: **ICD-10** (diagnoses), **SNOMED CT / LOINC** (clinical findings and observations), and **RxNorm** (medications).
   - Character offset tracking linking back to the source text.

4. **Module 4: Hybrid Risk Scoring & SHAP TreeExplainer**
   - **Deterministic Clinical Panic Rules** ($R_{rule}$): Immediate detection of acute life-threatening emergencies (e.g. Potassium $\ge 6.2$ mEq/L, Creatinine $\ge 4.0$ mg/dL, Fasting Sugar $\le 50$ mg/dL).
   - **XGBoost Classifier** ($P_{xgb}$): Multi-feature risk probability calibrated over retrospective patient laboratory profiles.
   - **Composite Risk Scoring Formula**:
     $$S = \min\left(100, \max\left(R_{rule}, \alpha R_{rule} + (1 - \alpha)(100 \cdot P_{xgb})\right)\right)$$
   - Four Calibrated Tiers: **Low** (0-25), **Moderate** (26-50), **High** (51-75), **Critical** (76-100).
   - **SHAP (TreeExplainer)**: Visual breakdown of exact marginal biomarker contributions for every prediction.
   - Real-time **WebSocket critical alerts** dispatched to clinicians.

5. **Module 5: Multi-Role Dashboards & Interoperability**
   - Public landing page and a separate sign-in page; every workspace is its own route (`/doctor`, `/lab`, `/patient`, `/audit`) and one role table (`frontend/src/auth/session.ts`) decides which of them a signed-in role may open.
   - **Doctor Dashboard**: Prioritized patient risk queues, structured lab tables, SHAP waterfall charts, and clinical verification sign-off notes.
   - **Laboratory Staff Dashboard**: Asynchronous ingestion queue, confidence monitor, and low-confidence manual QC review.
   - **Patient Portal**: Plain-language summaries, normal/abnormal flags, DPDP consent management, and longitudinal biomarker tracking (HbA1c, LDL, Creatinine, etc.).
   - **HL7 FHIR R4 Export**: Aligned with the **Ayushman Bharat Digital Mission (ABDM)** `DiagnosticReportLab` and `Observation` profiles.

6. **Module 6: Governance & Cryptographic Hash-Chained Audit Logs**
   - Append-only audit table with SHA-256 hash chaining:
     $$\text{record\_hash} = \text{SHA256}(\text{prev\_hash} \parallel \text{payload})$$
   - Real-time cryptographic integrity verification endpoint to detect tampering or unauthorized modifications.

---

## 🧠 Disease models (registry)

Ten keys are registered in `backend/app/ml/registry.py` and load **lazily** (nothing trains
at import time). Each model maps its own output classes onto the shared triage vocabulary
`routine < soon < urgent`; the mapping lives where the table says.

| Registry key | Display name | Kind | Triage mapping source |
|---|---|---|---|
| `dengue` | DengueNet | trained ensemble (dual expert) | `backend/app/ml/adapters.py` (`DENGUE_TRIAGE_MAP`) |
| `malaria` | MalariaNet | trained ensemble (detection + severity) | `backend/app/ml/adapters.py` (`MALARIA_TRIAGE_MAP`) |
| `anemia` | AnemiaNet | learned lab-panel head | artifact card `backend/app/ml/artifacts/anemia/v1.0/model_card.json` (class in `anemia_model.py`) |
| `diabetes` | GlycemicStatus | learned lab-panel head | artifact `.../diabetes/v1.0/model_card.json` (class in `lab_models.py`) |
| `nafld` | NafldRisk | learned lab-panel head | artifact `.../nafld/v1.0/model_card.json` (class in `lab_models.py`) |
| `dyslipidemia` | LipidBalance | learned lab-panel head | artifact `.../dyslipidemia/v1.0/model_card.json` (class in `lab_models.py`) |
| `thyroid_nhanes` | ThyroidStatus | learned lab-panel head | artifact `.../thyroid_nhanes/v1.0/model_card.json` (class in `lab_models.py`) |
| `ckd_stage` | KDIGO risk | guideline equation (no probability) | `backend/app/ml/calculators.py` (`CKD_TRIAGE`) |
| `ckd_kfre` | KFRE | guideline equation (no probability) | `backend/app/ml/calculators.py` |
| `ascvd` | ASCVD risk | guideline equation (no probability) | `backend/app/ml/calculators.py` |

A compiled `thyroid_uci` artifact exists on disk (UCI 1986 benchmark cohort, 215 rows) but is
**deliberately not registered** — it can never score a real report (`registry.py`).
Measured results per head are generated into [`docs/paper/results.md`](docs/paper/results.md).

---

## 🚀 Quickstart & Running Instructions

> A fuller step-by-step version lives in [`docs/15-getting-started.md`](docs/15-getting-started.md).

### 1. Prerequisites
- Python 3.11+
- Node.js 20+ & npm
- PostgreSQL 16+ (running on `localhost:5432`)
- Tesseract OCR 5.4+ with bilingual `eng+hin` models

### 2. Backend Setup
```powershell
# In the project root
$env:PYTHONPATH="backend"
python -m pip install -r requirements.txt

# Run database seed (creates tables, users, patients, and consent records)
python -c "import sys; sys.path.insert(0, 'backend'); import seed_data; seed_data.seed()"

# Start FastAPI server (port must be 8001 — `frontend/vite.config.ts` proxies /api and /ws to 127.0.0.1:8001)
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8001 --reload
```

### 3. Frontend Setup
```powershell
cd frontend
npm install
npm run dev
```
Open [http://localhost:5173](http://localhost:5173) in your browser. It shows the public overview; sign in with a seeded account (table in [`docs/15-getting-started.md`](docs/15-getting-started.md)) and you land on the workspace your role is authorised to open. No Docker or containers are involved — two local processes plus PostgreSQL.

### 4. Running Automated Tests
```powershell
python -m pytest tests -q              # everything from the repository root
python -m pytest tests -q -m 'not slow'  # fast subset (no model artefacts touched)
```
The suites (34 modules in `tests/`) run against an isolated SQLite database created by
`tests/conftest.py`, so no PostgreSQL seed is required for testing, and modules that need a
trained artifact skip when it is absent. See `docs/13-testing-and-tooling.md` for what each
module guards.

---

## 🗂️ Datasets

**Open datasets only.** Nothing patient-identifiable is generated by this project's own
clinical work; every cohort below is either a public survey release, a published open
dataset, or an already-anonymised cohort CSV in the repo tree. The full ledger — source,
licence, hash and permitted use per file — is
[`backend/app/ml/data/manifests/provenance.md`](backend/app/ml/data/manifests/provenance.md);
read it before quoting any model number.

- **NHANES (CDC/NCHS, public-use)** — cycles `2021-2023` (primary), `2017-2018` (ASCVD only,
  last cycle with blood pressure), `2007-2008` + `2011-2012` (thyroid panels). Unrestricted
  US Government work with an attribution requirement; the citation per file is stored in
  `manifests/datasets.json`.
- **UCI Machine Learning Repository** — Thyroid Disease Set (id 102, DOI 10.24432/C5J33W;
  benchmark cohort, never pooled with NHANES thyroid). The UCI CKD set (id 336) was fetched,
  hashed and then dropped.
- **Dengue and malaria cohorts** — the legacy CSV/XLSX cohorts already under
  `backend/app/ml/data/` (Mendeley Data CC BY 4.0 dengue files, the Bangladesh hold-out
  cohort, and the six malaria cohorts documented in `backend/app/ml/data/malaria/README.md`).
  Note two licence/provenance constraints: `hongkong_malaria_70.xlsx` is **CC BY-NC 3.0**
  (thesis evaluation only, no commercial use), and several dengue files still carry unverified
  provenance recorded in the ledger.

**Raw downloads are gitignored** — `data/raw/`, `**/*.csv`, `**/*.xlsx`, `**/*.parquet`,
`**/*.xpt` are all excluded (`.gitignore`), because date-stated haemogram cohorts are
re-identifiable in combination under the DPDP Act. Only manifests and aggregate quality
reports are tracked.

Rebuild everything from the repo root's pinned environment (`requirements-ml.lock`):

```bash
cd backend
python -m app.ml.data_pipeline.fetch_nhanes --cycle 2021-2023   # idempotent, checksummed
python -m app.ml.data_pipeline.fetch_uci --dataset thyroid
python -m app.ml.data_pipeline.verify_manifest                  # exit 1 on hash mismatch
python -m app.ml.data_pipeline.build_datasets --task all        # parquet + quality reports
python -m app.ml.training.train --task anemia                   # one head: artifact + model card
python -m app.ml.training.consolidated_results                  # regenerates docs/paper/results.md
python -m app.ml.training.figures                               # regenerates docs/paper/figures/
python -m app.ml.training.recalibrate --task anemia --csv cohort.csv \
    --label-col anemia --positive 1 --group-col MRN --write     # optional: local-cohort prior
```

---

## 🔒 Default Demo Credentials
| Role | Email | Password |
|---|---|---|
| **Doctor / Clinician** | `doctor@medreport.ai` | `doctor123` |
| **Lab Staff** | `lab@medreport.ai` | `lab123` |
| **Patient (Critical Profile)** | `ramesh.kumar@gmail.com` | `patient123` |
| **Patient (Diabetic Profile)** | `sunita.verma@gmail.com` | `patient123` |

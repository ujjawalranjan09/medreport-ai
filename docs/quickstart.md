# Quickstart Guide

Get **MedReport AI** running locally in a few minutes. For full details and troubleshooting, see [15-getting-started.md](15-getting-started.md).

---

## Prerequisites

- **Python** 3.11+ (3.12 / 3.13 tested)
- **Node.js** 20+ with `npm`
- **PostgreSQL** 14+ (16 recommended)
- **Tesseract OCR** 5.4 (`eng` + `hin` traineddata are included in `tessdata/`)
- **Poppler** (for PDF-to-image conversion via `pdf2image`)
- **Gemini API key** *(optional — falls back to deterministic narrative if omitted)*

---

## 1. Install Dependencies

From the repository root:

**PowerShell (Windows):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

cd frontend
npm install
cd ..
```

**Bash (macOS / Linux / Git Bash):**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cd frontend
npm install
cd ..
```

---

## 2. Configure Environment

Copy `.env.example` to `.env` and fill in your values:

```powershell
Copy-Item .env.example .env
```

Minimum required variables in `.env`:

```dotenv
DATABASE_URL=postgresql://postgres:<password>@localhost:5432/medreport_db
JWT_SECRET=<32+ random characters>
AES_STORAGE_KEY=<64 hex characters (32 bytes)>
GEMINI_API_KEY=<your-key>   # optional
TASK_QUEUE_MODE=inline      # or celery (needs Redis worker; see 14 §3.0)
STORAGE_BACKEND=local       # or s3 (MinIO/AWS)
ABDM_MODE=mock              # ABDM gateway simulator; sandbox needs NHA creds
```

Make sure the PostgreSQL database `medreport_db` exists before starting the backend.

---

## 3. Run the Application

Open two terminals from the repository root:

**Terminal 1 — Backend (FastAPI):**
```powershell
.\.venv\Scripts\Activate.ps1
cd backend
uvicorn app.main:app --reload --port 8001
```

**Terminal 2 — Frontend (Vite + React):**
```powershell
cd frontend
npm run dev
```

- **Frontend:** `http://localhost:5173`
- **Backend API:** `http://localhost:8001`
- **API Docs (Swagger):** `http://localhost:8001/docs`

The backend starts fast and **needs no dataset fetch or retraining**: the disease
models sit behind a lazy registry (`backend/app/ml/registry.py`) and load on first
use from local caches/artifacts; any learned head whose artifact is missing just
reports `disabled` while everything else keeps working. The Vite dev proxy is pinned
to `127.0.0.1:8001`, so keep the backend on that port (or edit `frontend/vite.config.ts`).

---

## 4. Optional: Rebuild Datasets & Retrain

Only needed to reproduce the models or `docs/paper/` numbers. All sources are open
(NHANES / UCI / cohort CSVs listed in `backend/app/ml/data/manifests/provenance.md`);
no credentials required. Raw downloads and built parquet are gitignored.

```powershell
pip install -r requirements-ml.lock    # exact ML environment of the current artifacts
cd backend
python -m app.ml.data_pipeline.fetch_nhanes --cycle 2021-2023   # then 2017-2018, 2007-2008, 2011-2012 as needed
python -m app.ml.data_pipeline.fetch_uci --dataset thyroid
python -m app.ml.data_pipeline.verify_manifest                  # exit 1 on any hash mismatch
python -m app.ml.data_pipeline.build_datasets --task all        # parquet + data_quality reports
python -m app.ml.training.train --task anemia                   # one head at a time (--positive, --sens-target optional)
python -m app.ml.training.consolidated_results                  # regenerates docs/paper/results.md
python -m app.ml.training.figures                               # regenerates docs/paper/figures/
```

---

## 5. Run Tests

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest tests -q                  # everything, from the repository root
python -m pytest tests -q -m "not slow"    # fast suite (no model artifacts)
```

No PostgreSQL or seeded data is needed (isolated SQLite via `tests/conftest.py`), and
artifact-dependent tests skip on a fresh clone. `RECORD_GOLDEN=1 python -m pytest
tests/test_ml_golden.py` re-records the golden files — deliberately only; see
[13-testing-and-tooling.md](13-testing-and-tooling.md).

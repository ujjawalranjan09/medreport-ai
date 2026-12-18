# 15 — Getting Started (Quick Start)

A condensed, copy-paste path from a fresh checkout to a running app. Everything
here runs as plain local processes — no Docker or other container runtime is
required by default (inline queue + local storage; see
[14 §3.0](14-deployment.md) for Celery/MinIO and the production compose stack). The
ABDM gateway defaults to the offline `mock` simulator (`ABDM_MODE=mock`). This guide
required. For production concerns, backups and hardening see
[14-deployment.md](14-deployment.md); for per-module detail start at
[01-system-overview.md](01-system-overview.md).

---

## 1. Prerequisites

| Component | Required | Notes |
|---|---|---|
| Python | 3.11+ (3.12/3.13 tested) | Backend, ML and tests |
| PostgreSQL | 16 (14+ works) | App database; not needed for the test suite |
| Node.js | 20+ with npm | Frontend dev server |
| Tesseract OCR | 5.4 | Bilingual OCR; `eng` + `hin` traineddata ship in `tessdata/` |
| Poppler | any recent build | Required by `pdf2image` for PDF→image |
| Gemini API key | optional | Without one the deterministic narrative fallback is used |

Windows defaults to `C:\Program Files\Tesseract-OCR\tesseract.exe`. On
Linux/macOS install Tesseract, Poppler and the `eng`/`hin` language data from your
package manager.

---

## 2. Install dependencies

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows (bash): source .venv/Scripts/activate
pip install -r requirements.txt

cd frontend
npm install
cd ..
```

`requirements.txt` lives at the repository root, not inside `backend/`.

---

## 3. Create `.env`

Copy the template and fill it in:

```bash
cp .env.example .env
```

Minimum contents:

```dotenv
DATABASE_URL=postgresql://postgres:<password>@localhost:5432/medreport_db
JWT_SECRET=<32+ random characters>
AES_STORAGE_KEY=<exactly 64 hex characters = 32 bytes>
GEMINI_API_KEY=<key>               # optional
GEMINI_MODEL=gemini-2.5-flash

# Only if Tesseract is not on PATH / at the Windows default location
TESSERACT_CMD=C:/Program Files/Tesseract-OCR/tesseract.exe
TESSDATA_DIR=C:/path/to/medreport ai/tessdata
```

Generate the two secrets instead of inventing them:

```bash
python -c "import secrets; print(secrets.token_hex(32))"   # JWT_SECRET
python -c "import secrets; print(secrets.token_hex(32))"   # AES_STORAGE_KEY
```

`AES_STORAGE_KEY` must be 64 hex characters. The app uses its first 32 bytes;
losing it makes every stored report unrecoverable.

`.env.example` additionally lists the ML-layer settings (`ML_ENABLED_MODELS`,
`ML_PRELOAD`, `ML_EAGER_TRAIN`, `ML_SHAP_ENABLED`, `ML_SEED`, `ML_ARTIFACT_DIR`);
their defaults are safe — the app runs out of the box, heads without an artifact
simply report `disabled`. See §3.1 of
[14-deployment.md](14-deployment.md#31-ml-layer-settings).

`.env` is loaded from the repository root by `backend/app/core/config.py`. The
defaults in that file are development-only placeholders — do not run with them.

---

## 4. Create and seed the database

```bash
createdb medreport_db     # or: psql -U postgres -c "CREATE DATABASE medreport_db;"
```

Tables are created automatically the first time the app is imported
(`Base.metadata.create_all`). There are no migrations: schema changes need a
fresh database or manual `ALTER TABLE`.

Seed the demo accounts:

```bash
cd backend
python seed_data.py
cd ..
```

The script is safe to re-run; it skips users that already exist.

---

## 5. Start the backend

```bash
cd backend
uvicorn app.main:app --reload --host 127.0.0.1 --port 8001
```

- API: <http://127.0.0.1:8001>
- Health: <http://127.0.0.1:8001/>
- OpenAPI / Swagger: <http://127.0.0.1:8001/docs>

Startup is fast: the disease models live behind a lazy registry
(`backend/app/ml/registry.py`) and importing the app trains nothing. Each model
loads on first use — DengueNet/MalariaNet from `*_model_cache.pkl` (training only on
a cache miss), the learned lab-panel heads from `backend/app/ml/artifacts/`, the
guideline heads by pure computation. **The app runs with no dataset fetch and no
retraining**: any head whose artifact is missing self-reports `disabled` and the
rest of the report pipeline is unaffected.

The port must stay **8001** unless you also change `frontend/vite.config.ts`;
the dev proxy targets `127.0.0.1:8001`.

---

## 6. Start the frontend

In a second terminal:

```bash
cd frontend
npm run dev
```

Open <http://localhost:5173>. The SPA calls relative `/api` and `/ws` URLs, which
Vite proxies to the backend, so both processes must be running. If 5173 is taken,
Vite picks the next port and prints it — the proxy still targets 8001.

Production build: `npm run build` (output in `frontend/dist/`), served behind a
reverse proxy that forwards `/api` to the backend. The app is routed
(`/login`, `/doctor`, `/lab`, `/patient`, `/audit`), so the host must fall back to
`index.html` for unknown paths instead of returning 404.

---

## 7. Log in and try a report

Open <http://localhost:5173>: you get the public landing page, not a dashboard.
Click **Sign in** and use one of the accounts created by `seed_data.py`:

| Role | Email | Password | Lands on |
|---|---|---|---|
| Doctor / clinician | `doctor@medreport.ai` | `doctor123` | `/doctor` |
| Lab staff | `lab@medreport.ai` | `lab123` | `/lab` |
| Patient (critical profile) | `ramesh.kumar@gmail.com` | `patient123` | `/patient` |
| Patient (diabetic profile) | `sunita.verma@gmail.com` | `patient123` | `/patient` |

The demo chips on the sign-in page only fill the form; the workspace is chosen
from the role the API returns, so editing the URL afterwards cannot widen it —
`/doctor` as a patient bounces back to `/patient`.

1. Log in as the doctor (or lab staff) and open **Laboratory Ingestion & QC**
   (`/lab`).
2. Choose a patient, pick a PDF/photo of a lab report, upload.
3. The report is encrypted, queued and processed in the background
   (`QUEUED → PROCESSING → COMPLETED`, or `MANUAL_REVIEW` when OCR confidence is
   below 75 %).
4. Refresh the list — the UI does not poll — then open the report to see the
   entity table, risk tier, one card per enabled model (with the triage roll-up
   and confirmed-conditions banner) and the narrative.

Sample reports can be generated with `python generate_samples.py` (repository
root).

---

## 8. Optional: ML datasets, retraining and the paper artefacts

None of this is needed to run the app (see §5). Do it when rebuilding the models or
reproducing the numbers in `docs/paper/results.md`. The pipeline needs the extra ML
packages — install them with `pip install -r requirements-ml.lock` (exact environment used
for the current artifacts) or `pip install -r requirements-ml.txt` (direct pins).

Everything is fetched from open sources; nothing requires a credential. The order is
**fetch → verify → build → train**:

```bash
cd backend
python -m app.ml.data_pipeline.fetch_nhanes --cycle 2021-2023    # idempotent, checksummed
python -m app.ml.data_pipeline.fetch_uci --dataset thyroid
python -m app.ml.data_pipeline.verify_manifest                   # exit 1 on any hash mismatch
python -m app.ml.data_pipeline.build_datasets --task all         # parquet + quality reports
python -m app.ml.training.train --task anemia                    # one head -> artifact + model card
```

`train` takes `--task` (required), `--positive` (defaults to the table in `train.py`)
and `--sens-target` (head default or an explicit 0–1). It writes
`backend/app/ml/artifacts/<key>/v1.0/` — `model.joblib`, `feature_schema.json`,
`training_report.json`, `model_card.md`/`model_card.json`. Raw downloads
(`data/raw/`) and the built parquet are gitignored by design; see
`backend/app/ml/data/README.md` and `manifests/provenance.md`.

Regenerate the paper artefacts after training — both read the artifacts as they are,
so the write-up cannot drift from the models:

```bash
python -m app.ml.training.consolidated_results   # docs/paper/results.md + results.json
python -m app.ml.training.figures                # docs/paper/figures/ (--tasks a,b,c to narrow)
```

Retrain the legacy ensembles on demand: `cd backend && PYTHONPATH=. python -m
app.ml.train_malaria` rebuilds MalariaNet; deleting
`backend/app/ml/dengue_model_cache.pkl` makes DengueNet retrain on the next request
(or at startup with `ML_EAGER_TRAIN=true`).

---

## 9. Run the tests

From the repository root:

```bash
python -m pytest tests -q                # everything
python -m pytest tests -q -m 'not slow'  # fast suite, no model artifacts touched
python -m pytest tests -m slow -q        # only the model-touching tests
```

Fifteen modules share `tests/conftest.py`, which uses an isolated temporary SQLite
database, so no PostgreSQL instance or seeded data is required, and they do not touch
`storage/`. Modules that need a trained artifact skip when it is absent, so the suite is
green on a fresh clone without retraining. `tests/test_ml_golden.py` pins the dengue
feature vector and the dengue/malaria payloads against `tests/golden/*.json`; re-record
only deliberately (`RECORD_GOLDEN=1 python -m pytest tests/test_ml_golden.py`) — drift in
`dengue_lab_vector` or the malaria payload is a regression, not a stale golden. See
[13-testing-and-tooling.md](13-testing-and-tooling.md) for the full module inventory.

---

## 10. Stop everything

Press `Ctrl+C` in the frontend and backend terminals. If a background pipeline
was mid-run, its report stays `PROCESSING`; there is no worker to resume it —
re-upload or reset the row.

---

## 11. First-run troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| App import fails with a database error | PostgreSQL down or `DATABASE_URL` wrong | Start PostgreSQL; check the DSN |
| `tesseract is not installed` | `TESSERACT_CMD` wrong / not on PATH | Set the path in `.env` or install Tesseract |
| `pdf2image` error | Poppler missing | Install Poppler and put it on `PATH` |
| Upload returns `403` | No `GRANTED` consent for that patient | Seed data or grant consent first |
| Report stuck at `QUEUED`/`PROCESSING` | Backend restarted mid-job | Re-upload; jobs run in-process, not in a queue |
| Sign-off returns `500` | Known `NameError` (`datetime` not imported in `routers/reports.py`) | Add `from datetime import datetime, timezone` — see [04-api-reference.md](04-api-reference.md) |
| Gemini text is generic | All models failed; fallback used | Check key/quota; response `model` is `Clinical Rules Fallback Engine` |
| CORS errors in browser | Wildcard origins with credentials | Use an explicit origin list |
| Frontend loads but every request fails | Backend not on port 8001 | Start it there or edit the Vite proxy |
| Landing page instead of a workspace | No session in `localStorage` — never signed in, or signed out | Sign in; there is no automatic demo login any more |
| A workspace redirects to another page | That role cannot open it (`ROLE_VIEWS` in `frontend/src/auth/session.ts`) | Use the role's own route; nav only lists allowed workspaces |
| Slow first report after a cold start | Lazy model load (cache read or first-use training) | Expected; later reports reuse the loaded singletons |

---

## 12. Where things live

```
backend/app/main.py            FastAPI app, CORS, routers, WebSocket
backend/app/core/              settings, DB session, auth, encryption
backend/app/routers/           auth, reports, clinical endpoints
backend/app/services/          OCR, de-identification, NER, risk, Gemini, FHIR, audit, pipeline
backend/app/ml/                lazy registry, dengue/malaria nets, lab heads, calculators
backend/app/ml/data/           open cohorts: raw/ (gitignored), processed/, manifests/
backend/app/ml/data_pipeline/  fetch / verify / build CLIs
backend/app/ml/training/       train / evaluate / report / figures harness
backend/app/ml/artifacts/      per-key model artifacts + cards (gitignored, regenerable)
frontend/src/main.tsx          React root, BrowserRouter
frontend/src/App.tsx           the four role workspaces
frontend/src/pages/            public landing + sign-in pages
frontend/src/auth/session.ts   token handling and the role → workspace table
frontend/src/styles/theme.css  design tokens shared by every page
pytest.ini                     testpaths + the `slow` marker
tests/                         pytest suites (isolated SQLite) + golden files
storage/encrypted_reports/     AES-256-GCM ciphertext (created on first upload)
tessdata/                      eng + hin OCR language data
```

Next: [02-backend-core.md](02-backend-core.md) for internals,
[04-api-reference.md](04-api-reference.md) for the endpoint contract.

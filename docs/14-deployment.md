# 14 — Deployment & Operations

---

## 1. Prerequisites

| Component | Version / notes |
|---|---|
| Python | 3.11+ (3.12 tested) |
| PostgreSQL | 16 (any 14+ that supports `JSON` and `SET LOCAL`) |
| Node.js | 20+ |
| Tesseract OCR | 5.4 with `eng` and `hin` traineddata |
| Poppler | Required by `pdf2image` on most platforms |
| Tessdata | Repository `tessdata/` directory or a system install |
| Gemini API key | Optional; without it the deterministic narrative fallback is used |

Windows note: `TESSERACT_CMD` defaults to
`C:\Program Files\Tesseract-OCR\tesseract.exe`. On Linux/macOS set it to
`/usr/bin/tesseract` or leave the file absent so pytesseract uses `PATH`.

---

## 2. Install

```bash
# backend
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# frontend
cd frontend && npm install && cd ..
```

`requirements.txt` lives at the repository root, not under `backend/`.

---

## 3. Configuration

Create `.env` at the repository root (loaded by `core/config.py`):

```dotenv
DATABASE_URL=postgresql://medreport:password@localhost:5432/medreport_db
JWT_SECRET=<64+ random chars>
AES_STORAGE_KEY=<64 hex chars = 32 bytes>
GEMINI_API_KEY=<key>
GEMINI_MODEL=gemini-2.5-flash
TESSERACT_CMD=C:/Program Files/Tesseract-OCR/tesseract.exe
TESSDATA_DIR=C:/path/to/medreport ai/tessdata
REDIS_URL=redis://localhost:6379/0   # reserved, unused
```

Do not run with the defaults in `config.py`.

---

## 4. Database

```sql
CREATE DATABASE medreport_db;
```

Tables are created automatically by `Base.metadata.create_all` when `app.main`
is imported. There are no migrations; schema changes require a fresh database or
manual `ALTER TABLE`.

Seed demo data:

```bash
cd backend
python seed_data.py
```

This creates the demo accounts used in the README (doctor, lab staff, patient)
with consents and patient profiles.

---

## 5. Run

### Backend

```bash
cd backend
uvicorn app.main:app --reload --host 127.0.0.1 --port 8001
```

- API: `http://127.0.0.1:8001`
- OpenAPI: `http://127.0.0.1:8001/docs`
- Health: `GET /`

First start is slow: importing the app loads/retrains the dengue and malaria
models and fits the synthetic risk model. Caches make subsequent starts faster.

### Frontend

```bash
cd frontend
npm run dev
```

`http://localhost:5173`, proxying `/api` and `/ws` to `127.0.0.1:8001`.

Production build:

```bash
npm run build      # dist/
npm run preview
```

Serve `dist/` behind a reverse proxy that forwards `/api` to the backend. The SPA
uses relative URLs, so the proxy is mandatory.

---

## 6. Ports and processes

| Process | Port | Notes |
|---|---|---|
| Uvicorn | 8001 | Hard-coded in the Vite proxy |
| Vite dev | 5173 | |
| PostgreSQL | 5432 | |

There is no separate worker process; background pipelines run inside Uvicorn. With
`--workers N`, each worker loads its own copy of the models (high memory) and
processes its own background tasks without coordination.

---

## 7. Model caches

| File | Size | Invalidation |
|---|---|---|
| `backend/app/ml/dengue_model_cache.pkl` | large (five ensembles × 2 experts) | version string only |
| `backend/app/ml/malaria_model_cache.pkl` | ~6.9 MB | version + data signature |

Behaviour:

- Missing cache → train on startup.
- Corrupt cache → log a warning and retrain.
- Delete a cache to force a rebuild.
- Malaria: `cd backend && PYTHONPATH=. python -m app.ml.train_malaria`.

Both models are process-wide singletons; training happens once per process.

---

## 8. Storage

```
storage/encrypted_reports/<report_id>.enc
```

- Created on first upload (`os.makedirs(exist_ok=True)`).
- Contains AES-GCM ciphertext only.
- Back this directory up together with the database; losing
  `AES_STORAGE_KEY` makes the files unrecoverable.
- The directory is not cleaned up when a report row is deleted (and there is no
  delete endpoint).

---

## 9. Resource sizing

| Resource | Notes |
|---|---|
| RAM | Dengue cache dominates; plan ≥ 4 GB for the API process |
| CPU | OCR is the bottleneck; model inference is milliseconds after warm-up |
| Disk | Ciphertext ≈ original file size + 28 bytes |
| DB | Mostly entities, SHAP rows and audit entries; grows with reports |

Gemini calls are the only network dependency and the main latency variable.

---

## 10. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| App import fails with a DB error | PostgreSQL down or `DATABASE_URL` wrong | Start PG, check DSN |
| `tesseract is not installed` | `TESSERACT_CMD` invalid | Set the path or install Tesseract |
| `pdf2image` error | Poppler missing | Install Poppler and add to `PATH` |
| Report stuck at `PROCESSING` | Process restarted mid-job | Re-upload, or reset rows manually |
| Report `FAILED` with no detail in UI | `error_message` only in `analysis_jobs` | Query the table |
| Sign-off returns 500 | Known `NameError` (`datetime` not imported in `reports.py`) | Add the import |
| Gemini returns fallback text | All seven models failed (quota/network) | Check key and quota; response `model` is `Clinical Rules Fallback Engine` |
| Malaria trains on every start | Data signature changed or cache version mismatch | Expected; check logs |
| `malaria_model_cache.pkl` very large | `compress=3` already applied; retrain if it grows | — |
| CORS errors in a browser | Wildcard origins with credentials | Use an explicit origin list |

Logs go to stdout (Uvicorn default). The app configures no log handlers; service
loggers inherit Uvicorn's configuration.

---

## 11. Backup and recovery

1. `pg_dump medreport_db` — all clinical and audit data.
2. Archive `storage/encrypted_reports/`.
3. Store `AES_STORAGE_KEY` and `JWT_SECRET` in a secret manager, **separately**
   from the backups.
4. Model caches are reproducible; exclude them from backups.

Restore order: database → storage → secrets → start the API. The audit chain
verifies only if the database is restored intact; a partial restore will show
tampered entries.

---

## 12. Pre-demo checklist

- [ ] `.env` present with rotated secrets.
- [ ] PostgreSQL running; `seed_data.py` executed.
- [ ] Tesseract + tessdata working (`hin` present for bilingual OCR).
- [ ] Backend on 8001, frontend on 5173.
- [ ] One PDF and one image sample ready for upload.
- [ ] Gemini key valid (or accept the deterministic fallback during the demo).
- [ ] Model caches warm so the first upload is fast.
- [ ] Audit tab verifies clean before the demo.

# 14 — Deployment & Operations

For the condensed local first run (install → `.env` → database → seed → run →
test), see [15-getting-started.md](15-getting-started.md). This file is the
fuller operations reference.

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
REDIS_URL=redis://localhost:6379/0   # Celery broker fallback; TASK_QUEUE_MODE defaults inline
ABDM_MODE=mock                      # ABDM gateway: mock (offline M1/M2/M3) | sandbox (needs NHA creds)
```

Do not run with the defaults in `config.py`.

### 3.0 Async processing & storage settings

| Setting | Default | Notes |
|---|---|---|
| `TASK_QUEUE_MODE` | `inline` | `inline` = BackgroundTasks in the API process; `celery` = durable Celery+Redis worker (`reports` queue) |
| `CELERY_BROKER_URL` / `CELERY_RESULT_BACKEND` | empty | empty → broker defaults to `REDIS_URL` |
| `JOB_MAX_RETRIES` / `JOB_RETRY_BACKOFF_BASE` | `3` / `10` | retry ceiling / base backoff seconds |
| `STORAGE_BACKEND` | `local` | `local` = `UPLOAD_DIR`; `s3` = MinIO/AWS S3 (`s3://` URIs) |
| `S3_ENDPOINT_URL`, `S3_BUCKET`, `S3_ACCESS_KEY`, `S3_SECRET_KEY`, `S3_REGION`, `S3_PREFIX` | `` / `medreport-encrypted` / `` / `` / `us-east-1` / `reports` | object storage |

Worker bootstrap: `python -m app.worker.celery_app` (or
`celery -A app.worker.celery_app worker --queues=reports,reports.dlq`). Dead
letters: `GET /reports/jobs/dlq`, replay `POST /reports/{id}/retry`. The compose
stack sets `TASK_QUEUE_MODE=celery` + `STORAGE_BACKEND=s3`; local/tests keep the
inline/local defaults so no Docker or Redis is required.

### 3.0a ABDM gateway settings

| Setting | Default | Notes |
|---|---|---|
| `ABDM_MODE` | `mock` | `mock` = offline M1/M2/M3 simulator (demo/tests); `sandbox` needs NHA credentials and HIP registration, fails closed `503` when absent |
| `ABDM_CLIENT_ID`, `ABDM_CLIENT_SECRET`, `ABDM_HIP_ID` | empty | sandbox credentials |
| `ABDM_GATEWAY_BASE_URL` | `https://api.abdm.gov.in` | NHA gateway base |

### 3.1 ML layer settings

`core/config.py` reads these from the environment; the defaults shown are the ones
in the file (and `.env.example`).

| Setting | Default | Behaviour |
|---|---|---|
| `ML_ENABLED_MODELS` | `dengue,malaria,anemia,diabetes,ckd_stage,ckd_kfre,ascvd,nafld,dyslipidemia,thyroid_nhanes` | Comma-separated registry keys — the only thing that makes a model run on a report. A registered but unlisted head reports `status: "disabled"` instead of silently falling back to a rule. |
| `ML_ARTIFACT_DIR` | `backend/app/ml/artifacts` | Root where the lab-panel heads look for `<key>/<version>/model.joblib` (+ `feature_schema.json`, `model_card.json`). |
| `ML_CACHE_DIR` | `""` (empty) | Declared in `config.py`; no other backend code reads it today, so treat it as reserved. |
| `ML_PRELOAD` | `false` | Warm-up switch: loading a model can mean reading a joblib artifact or, for dengue, training. With it off, inference happens on first request instead of at import. When true, the lifespan in `app.main` starts a daemon thread that calls `app.ml.registry.warm_all()` (returns a per-key success map) and logs `ML preload: N/M enabled models ready`; it never blocks or fails startup, because a head that cannot load reports `disabled` rather than raising. |
| `ML_EAGER_TRAIN` | `false` | When true, the DengueNet and MalariaNet constructors call `ensure_ready()` at import: a missing/stale `*_model_cache.pkl` is **retrained during startup** (slow first request traded for a slow boot). When false, that training happens on first use. Lab-panel heads are unaffected — they only read artifacts. |
| `ML_SHAP_ENABLED` | `true` | Passed to each head as `predict(..., explain=)`; off means no SHAP explanations in the result blocks. |
| `ML_SEED` | `20240115` | Determinism seed used by the training harness (`training/common.py`), recorded in every training report. |

**Artifacts must exist for every enabled learned head.** An enabled key whose
artifact is missing under `ML_ARTIFACT_DIR` self-reports `disabled` with the exact
retrain command in the load error (`run \`python -m app.ml.training.train --task
<key>\``); the app still starts and every other head still scores — nothing falls
back to a rule silently. Because artifacts are produced per key and version
(`artifacts/<key>/v1.0/`) and are **not committed** (`.gitignore` excludes
`backend/app/ml/artifacts/` and `*.joblib`), a fresh deployment trains the five
learned heads from the datasets (pipeline order in §2.2 of
[13-testing-and-tooling.md](13-testing-and-tooling.md)) or copies artifacts
between machines out of band, keeping each `model_card.json` beside the `model.joblib`
it describes.

**`docs/paper/` and the caches are build outputs, not deployables.** The model
caches (`*_model_cache.pkl`), `artifacts/`, `docs/paper/results.md`/`results.json`
and `docs/paper/figures/` are all regenerable by command — `train --task <key>`,
consolidated_results, figures — so a deployment ships code + settings and rebuilds,
rather than carrying trained binaries.

---

### 3.2 PHI vault & external LLM boundary

| Variable | Default | Notes |
|---|---|---|
| `EXTERNAL_LLM_MODE` | `disabled` | `disabled` = zero egress (no external call); `redacted_text` = opt-in text-only Gemini after local de-identification + residual-PHI gate. Raw files are never sent in either mode. |
| `PHI_VAULT_PROVIDER` | `local` | `local` (versioned keys) or `aws_kms` |
| `PHI_VAULT_ACTIVE_KEY_ID` + `PHI_VAULT_LOCAL_KEYS` | — | JSON map `{"v1": "<64 hex>"}`; generate with `python -c "import secrets; print(secrets.token_hex(32))"`; missing/malformed keys stop startup |
| `PHI_VAULT_KMS_KEY_ID` / `PHI_VAULT_KMS_REGION` | — | AWS KMS key ARN/alias + region; credentials via the standard SDK chain (instance/task role), never in `.env` |

Key rotation (from `backend/` with the app environment loaded):

```bash
# 1. Add the new key, keep old keys, set it active (PHI_VAULT_ACTIVE_KEY_ID or new KMS key)
python -m app.cli.rotate_phi_vault
# Expected: Re-wrapped N PHI vault data key(s) to the active key.
# 2. Verify: SELECT key_provider, kek_id, COUNT(*) FROM phi_token_vault GROUP BY 1, 2;
```

AWS KMS IAM needs only `kms:GenerateDataKey`, `kms:Decrypt`, `kms:ReEncrypt*`,
`kms:DescribeKey` on the approved keys. Encryption context
`{app: medreport-ai, purpose: phi-token-vault}` is mandatory on encrypt/decrypt/re-encrypt.
Keep the old KMS key enabled until every row is re-wrapped and verified.
Losing all KEKs/KMS keys makes re-identification impossible (key loss = data loss).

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
with consents and patient profiles, and is safe to re-run. The pytest suite does
not need this: `tests/conftest.py` gives it an isolated SQLite database.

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

Starts are fast: the registry loads models **lazily**, so importing the app trains
nothing. Each head resolves on first use — DengueNet/MalariaNet from their caches
(or by training on a cache miss, unless `ML_EAGER_TRAIN=true` moved that cost to
startup), lab-panel heads from `ML_ARTIFACT_DIR`. Expect the first report after a
cold start to be slower than later ones.

### Frontend

```bash
cd frontend
npm run dev
```

`http://localhost:5173`, proxying `/api` and `/ws` to `127.0.0.1:8001`
(`frontend/vite.config.ts` — the port is hard-coded there, so the backend must run
on 8001 unless you edit the proxy).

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
| Uvicorn | 8001 | Hard-coded in the Vite proxy (`frontend/vite.config.ts`) |
| Vite dev | 5173 | |
| PostgreSQL | 5432 | |

There is no separate worker process; background pipelines run inside Uvicorn. With
`--workers N`, each worker loads its own copy of the models (high memory) and
processes its own background tasks without coordination.

---

## 7. Model caches and artifacts

### 7.1 Legacy caches (dengue / malaria)

| File | Size | Invalidation |
|---|---|---|
| `backend/app/ml/dengue_model_cache.pkl` | large (five ensembles × 2 experts) | version string only |
| `backend/app/ml/malaria_model_cache.pkl` | ~6.9 MB | version + data signature |

Behaviour (now deferred to first use — importing the app trains nothing):

- Missing cache → train on first request (or at startup with `ML_EAGER_TRAIN=true`).
- Corrupt cache → log a warning and retrain.
- Delete a cache to force a rebuild.
- Malaria: `cd backend && PYTHONPATH=. python -m app.ml.train_malaria`.

Both models are process-wide singletons; training happens once per process.

### 7.2 Registry artifacts (learned lab-panel heads)

Five heads — `anemia`, `diabetes`, `nafld`, `dyslipidemia`, `thyroid_nhanes` — load a
joblib bundle plus `feature_schema.json` and `model_card.json` from
`<ML_ARTIFACT_DIR>/<key>/<version>/` (version defaults to `v1.0`; cards carry the
per-key `triage_map`). The three guideline heads (`ckd_stage`, `ckd_kfre`, `ascvd`)
are equations and need no artifact. An enabled key whose artifact is missing reports
`disabled` with the `python -m app.ml.training.train --task <key>` command — it never
falls back to a rule. A `thyroid_uci` artifact may exist on disk as a benchmark; that
key is deliberately unregistered, so it can never score a real report.

### 7.3 Local-cohort recalibration (optional, off by default)

`artifacts/<key>/<version>/recalibration.json` re-maps a head's probability for the deployment's
own population before the class decision (`app.ml/recalibration.py`, and
[docs/10-disease-service.md](./10-disease-service.md) §8). No file ships, so a fresh install
reproduces the published metrics.

```bash
cd backend
# cohort.csv: one row per report, head features in canonical units, plus the label column
python -m app.ml.training.recalibrate --task anemia --csv /path/sgrr.csv \
    --label-col anemia --positive 1 --group-col MRN            # dry run: before/after table
python -m app.ml.training.recalibrate --task anemia --csv /path/sgrr.csv \
    --label-col anemia --positive 1 --group-col MRN --write    # writes the json
```

Operational notes:

- Takes effect on the next report; no restart, and deleting the file reverts immediately.
- `GET /ml/metadata` shows the active `recalibration` per key, which is how an auditor confirms
  whether a deployment is running mapped priors.
- AUROC is unchanged by the map; sensitivity/specificity in the model card still describe NHANES,
  so record the cohort, `n` and date in `fitted_on` and re-state them when quoting results.
- Keep the file out of version control if the cohort is patient-derived: `fitted_on.cohort` names
  a dataset, not a patient, so the file itself is usually safe, but the CSV it was fitted from is
  not.

---

## 8. Storage

Encrypted blobs live either on local disk (default):

```
storage/encrypted_reports/<report_id>.enc
```

or in MinIO/AWS S3 when `STORAGE_BACKEND=s3` (`s3://<bucket>/<prefix>/<report_id>.enc`;
`file_uri` distinguishes the two). `docker-compose.yml` runs Postgres 16, Redis 7,
MinIO (API :9000, console :9001), the API, and the Celery worker; healthchecks gate
startup. The compose stack has not been smoke-tested on a Docker host from this
repo — run `docker compose up` and upload a report to verify MinIO + worker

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
- [ ] Backend on 8001, frontend on 5173 (the Vite proxy targets 8001).
- [ ] One PDF and one image sample ready for upload.
- [ ] Gemini key valid (or accept the deterministic fallback during the demo).
- [ ] `ML_ENABLED_MODELS` set; artifacts trained for every enabled learned head.
- [ ] Model caches/artifacts loaded once (score one report) so the demo's first upload is fast.
- [ ] Audit tab verifies clean before the demo.

## 13. Registry smoke test (manual, after any ML change)

The automated half of this is covered: envelope shapes and abstention in
`tests/test_disease_ml_service.py`, roll-up in `test_ml_rollup.py`, disabled status in
`test_ml_registry.py`, the legacy aliases and FHIR `RiskAssessment` in `test_api_routers.py` /
`test_pipeline.py`. What tests cannot cover is the rendered page against a live backend.

- [ ] `GET /api/v1/ml/metadata` lists every key in `ML_ENABLED_MODELS` and reports
      `card_available: true` for each trained learned head. If a head is trained but reports
      `false`, `ML_ARTIFACT_DIR` and `training/common.py`'s `ARTIFACT_DIR` have diverged
      (`tests/test_ml_registry.py` pins them equal, so this means an environment override).
- [ ] `recalibration` is `null` for every head unless this deployment fitted one; if it is set,
      the card shows the cohort, `n` and the new threshold under the probability.
- [ ] Upload a full CBC + biochemistry panel as a patient, open the report as the doctor:
      one card per registered model, ordered urgent → soon → routine, confirmed heads leading
      inside the scored band, `disabled` last and abstentions collapsed under
      "Not screened (missing biomarkers)", each showing the roll-up triage line and the
      research-use disclaimer.
- [ ] Upload a panel with no lipids and no BMI: the diabetes, dyslipidemia and NAFLD cards show
      `insufficient_data` with the missing analytes named, and **no** probability. A calculator
      (`ckd_stage`, `ascvd`) with its inputs present still shows an equation output.
- [ ] Set `ML_ENABLED_MODELS=dengue` and reload: the other heads still appear, as `disabled`
      cards ordered last, with the note naming the environment variable and no probability; the
      roll-up scores only dengue, lists the rest under `rollup.disabled`, and the footer reads
      "1 scored / 9 not enabled". The FHIR bundle then carries one `RiskAssessment` for the head
      that ran plus the roll-up, and `screened_models` is `["dengue"]`.
- [ ] Doctor and patient views of the same report agree on triage level; only the patient view
      shows the plain-language summary.
- [ ] After an upload, `GET /api/v1/reports/{id}` carries `disease_ml.moe` beside the roll-up:
      `active_experts` names the heads that ran, `skipped_experts` names each abstention with the
      analytes it was missing (`missing_required`), and `disabled_experts` is exactly the
      complement of `ML_ENABLED_MODELS`. In the UI the confirmed-conditions banner sits above the
      roll-up banner, and thin panels collapse into "Not screened (missing biomarkers)".
- [ ] `GET /api/v1/reports/{id}/fhir`: every scored head's `RiskAssessment` carries the
      confirmation wording in `comment` — "Screen confirmed." or "Screen detected nothing above
      routine.", then probability (equation heads have none) and `basis` — and the synthetic
      `overall` `RiskAssessment` carries the co-detection sentence
      (`moe.overall_risk_summary`). No `Condition` resources: a screening confirmation is not a
      diagnosis.
- [ ] Open a **pre-existing report** processed before the MoE stage (cached blob has no `moe`
      key; the envelope `schema_version` deliberately stayed `"2.0"`, so it is not recomputed):
      it renders with no confirmed-conditions banner and no console error — absence must look like
      an older report, never like a panel that confirmed nothing.
- [ ] `GET /api/v1/reports/{id}` still carries `dengue_prediction` and `malaria_prediction`
      (deprecated aliases, one release) alongside `disease_ml.models`.
- [ ] Every `Observation.code` is LOINC resolved through `features/schema.py::loinc_for` (an
      unmapped analyte gets the `urn:medreport:unmapped-analyte` system instead of a borrowed
      code), and the entity's `snomed_rxnorm` column never appears in a `http://loinc.org` slot.
      Those columns are not exported anywhere in the bundle.

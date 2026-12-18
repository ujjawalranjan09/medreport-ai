# 02 — Backend Core

Covers `backend/app/main.py` and `backend/app/core/`:
`config.py`, `database.py`, `security.py`, `encryption.py`, `deps.py`.

---

## 1. Application entry point — `app/main.py`

### What it does

- Creates all tables at import time: `Base.metadata.create_all(bind=engine)`.
- Builds the `FastAPI` app with title/version from settings.
- Registers CORS, four routers under `/api/v1` (`auth`, `reports`, `clinical`,
  `ml`), one WebSocket, and `/`.
- Exposes OpenAPI docs at `/docs`.

### Routes defined here

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | `{project, project_id, version, status, docs}` |
| WS | `/ws/alerts/{doctor_id}` | Alert push channel; accepts and discards client text (heartbeat) |

### CORS

```python
allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
```

⚠ **Known defect.** `allow_origins=["*"]` combined with `allow_credentials=True`
is rejected by browsers for credentialed requests and is unsafe in production.
Replace with an explicit origin list before any deployment.

### Startup side effects

Importing `app.main` imports `app.routers.*`, which imports
`app.services.pipeline_worker`, which constructs the OCR, de-identification, NER
and risk services at module level. `RiskScoringService.__init__` loads the versioned critical-values table only —
no training at import (the synthetic XGBoost service was retired; see
`docs/16-risk-triage.md`). The disease-ML layer also does not:
`app.ml.registry` is a **lazy registry** — `register(key, loader)` only stores an
import string or factory, and `get_model(key)` resolves the module, instantiates
and `load()`s it on first use (errors are logged, never raised into the
pipeline). Nothing in the ML package trains at import time, which is what
removed the ~30 s test-collection cost the pre-registry design had.
`registry.warm_all()` preloads every enabled model, and `ML_PRELOAD` (default `false`)
gates it: when true, `app.main`'s lifespan starts a daemon thread that calls `warm_all()`
and logs how many keys became ready, off the event loop so a slow load — dengue trains on a
cache miss — cannot delay serving or break startup. With the flag off, every model resolves
on first use.

### The `app/ml` package

| Module | Role |
|---|---|
| `registry.py` | Lazy key → model registry; ten registered keys (`dengue`, `malaria`, `anemia`, `ckd_stage`, `ckd_kfre`, `ascvd`, `diabetes`, `nafld`, `dyslipidemia`, `thyroid_nhanes`); `thyroid_uci` exists as an artifact but is deliberately not registered |
| `base.py` | `BaseDiseaseModel` contract, `InputCheck`, `TRIAGE_LEVELS = ("routine", "soon", "urgent")`, `STATUS_OK / STATUS_INSUFFICIENT / STATUS_ERROR / STATUS_DISABLED` |
| `rollup.py` | Triage roll-up over the shared urgency vocabulary (`max` of `triage_level`s of `ok` blocks only) |
| `recalibration.py` | Optional local-cohort prior per artifact (`recalibration.json`): Platt map in log-odds space plus a locally chosen threshold; absent file or unreadable file means identity |
| `disease_ml_service.py` | Orchestrator: builds legacy + canonical lab dicts, runs every enabled model, returns the v2 envelope plus deprecated top-level keys |
| `adapters.py` | `BaseDiseaseModel` wrappers for the pre-registry DengueNet/MalariaNet singletons (`canonical_inputs = False`, legacy payload under `legacy`) |
| `dengue_model.py` / `malaria_model.py` | The two legacy ensembles |
| `anemia_model.py` | AnemiaNet head |
| `lab_models.py` / `lab_head.py` | Learned lab-panel heads (diabetes, nafld, dyslipidemia, thyroid_nhanes) over one generic artifact-backed `LabHead` class |
| `calculators.py` | Guideline equations registered as heads (ckd_stage, ckd_kfre, ascvd) — no probability by construction |
| `labels.py` | Guideline label engineering (CKD-EPI 2021, KDIGO, KFRE, ADA, WHO anaemia, FIB-4/APRI/NFS, ATA, lipid thresholds) with the non-circularity contract |
| `features/` | Shared feature layer: canonical schema + LOINC (`schema.py`), unit conversions (`units.py`), plausibility bounds (`plausibility.py`), engineered ratios (`clinical_ratios.py`) |
| `training/` | `train.py`, `report.py` (model cards), `consolidated_results.py`, `figures.py` |
| `data_pipeline/` | `fetch_nhanes.py`, `fetch_uci.py`, `build_datasets.py`, `verify_manifest.py` |
| `artifacts/` | `artifacts/<key>/<version>/model.joblib + feature_schema.json + model_card.{md,json}` |

If PostgreSQL is unreachable, `create_all` raises at import and the app never
starts. There is no degraded/offline mode.

---

## 2. Settings — `core/config.py`

A `pydantic_settings.BaseSettings` subclass, loaded from the repository-root
`.env` first, then the process environment.

| Setting | Default | Notes |
|---|---|---|
| `PROJECT_NAME` | `MedReport AI` | API title |
| `PROJECT_ID` | `2026-27-AIML-25` | Academic project id |
| `VERSION` | `1.0.0` | |
| `API_V1_STR` | `/api/v1` | Router prefix |
| `GEMINI_API_KEY` | empty string | Unset → deterministic narrative fallback |
| `GEMINI_MODEL` | `gemini-2.5-flash` | First model in the failover cascade |
| `DATABASE_URL` | `postgresql://postgres@localhost:5432/medreport_db` | SQLAlchemy DSN |
| `JWT_SECRET` | hard-coded dev secret | ⚠ rotate |
| `JWT_ALGORITHM` | `HS256` | |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `1440` | 24 h |
| `AES_STORAGE_KEY` | `"0" * 64` | First 32 bytes used; replace before storing anything |
| `UPLOAD_DIR` | `<repo>/storage/encrypted_reports` | Absolute path |
| `TESSERACT_CMD` | `C:\Program Files\Tesseract-OCR\tesseract.exe` | Windows default |
| `TESSDATA_DIR` | `<repo>/tessdata` | |
| `REDIS_URL` | `redis://localhost:6379/0` | Celery broker fallback |
| `CELERY_BROKER_URL` / `CELERY_RESULT_BACKEND` | empty | empty → broker defaults to `REDIS_URL` |
| `TASK_QUEUE_MODE` | `inline` | `inline` (BackgroundTasks) or `celery` (durable worker) |
| `JOB_MAX_RETRIES` / `JOB_RETRY_BACKOFF_BASE` | `3` / `10` | retry ceiling / base seconds for backoff |
| `STORAGE_BACKEND` | `local` | `local` (UPLOAD_DIR) or `s3` (MinIO/AWS) |
| `S3_ENDPOINT_URL`, `S3_BUCKET`, `S3_ACCESS_KEY`, `S3_SECRET_KEY`, `S3_REGION`, `S3_PREFIX` | `` / `medreport-encrypted` / … / `us-east-1` / `reports` | S3/MinIO settings |
| `ABDM_MODE` | `mock` | `mock` (offline M1/M2/M3 simulator) or `sandbox` (needs NHA credentials, fail-closed) |
| `ABDM_CLIENT_ID`, `ABDM_CLIENT_SECRET`, `ABDM_HIP_ID`, `ABDM_GATEWAY_BASE_URL` | empty / `https://api.abdm.gov.in` | ABDM sandbox credentials |
| `ML_ENABLED_MODELS` | `dengue,malaria,anemia,diabetes,ckd_stage,ckd_kfre,ascvd,nafld,dyslipidemia,thyroid_nhanes` | Comma-separated registry keys; a registered but unlisted head reports `status: "disabled"` |
| `ML_ARTIFACT_DIR` | `backend/app/ml/artifacts` (absolute) | Per-head artifact root: `artifacts/<key>/<version>/` |
| `ML_PRELOAD` | `false` | Gates eager `registry.warm_all()`; with it off, models resolve on first use |
| `ML_SHAP_ENABLED` | `true` | Passed as `explain=` to every head's `predict()` |

Notes:

- `Config.case_sensitive = True`.
- `.env` is loaded twice: an explicit root path, then `load_dotenv()` for the
  current working directory. The second call can override the first if a
  different `.env` exists in the CWD.
- `.env.example` at the repository root is the template (it starts with a
  placeholder `[TEMPLATE]` line that `python-dotenv` ignores).
- The defaults are development secrets. Treat `JWT_SECRET` and
  `AES_STORAGE_KEY` as compromised; a missing `GEMINI_API_KEY` simply disables
  Gemini.

---

## 3. Database — `core/database.py`

```python
engine = create_engine(DATABASE_URL, pool_pre_ping=True, pool_size=10, max_overflow=20)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()
```

### `get_db()`

FastAPI dependency generator: yields a session and always closes it.

### `set_rls_context(db, user_id, role)`

Attempts:

```sql
SET LOCAL app.current_user_id = :uid
SET LOCAL app.current_role    = :role
```

`SET LOCAL` only holds inside a transaction and is discarded otherwise, which is
why the function wraps the calls in `try/except` and issues `db.commit()`.
It also calls `db.rollback()` on failure, which discards any uncommitted work in
that session.

⚠ **Known defect / limitation.** No RLS policies exist in the repository, so this
call has no enforcement effect. `SELECT`/`INSERT` grants are not restricted by
role either. Application-level checks in the routers are the real boundary.
Additionally, `db.commit()` inside `set_rls_context` ends the transaction, so the
`SET LOCAL` values do not survive into the request's subsequent queries.

### Connection requirements

- PostgreSQL 16 on the configured DSN.
- Users must be able to `CREATE TABLE` on first run.
- `pool_pre_ping` handles stale connections after a DB restart.

---

## 4. Authentication primitives — `core/security.py`

### Password hashing

```python
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
get_password_hash(password) -> str
verify_password(plain, hashed) -> bool
```

### JWT

```python
create_access_token(subject, role, expires_delta=None) -> str
decode_access_token(token) -> dict | None
```

Claims: `sub` (user id string), `role`, `exp`, `iat`. Algorithm and secret come
from settings. `decode_access_token` swallows all exceptions and returns `None`,
so callers treat any decode failure as unauthenticated.

### Hash chain primitives

```python
calculate_sha256(data: str) -> hex str
compute_hash_chain(prev_hash: str, payload: dict) -> hex str
# SHA256(prev_hash + json.dumps(payload, sort_keys=True, default=str))
```

`sort_keys=True` makes the digest deterministic across processes; `default=str`
keeps datetimes and UUIDs serialisable.

---

## 5. Storage encryption — `core/encryption.py`

AES-256-GCM with a 12-byte random IV and a 16-byte authentication tag.

```
stored bytes = IV(12) || TAG(16) || CIPHERTEXT
key          = bytes.fromhex(AES_STORAGE_KEY)[:32]
```

| Function | Behaviour |
|---|---|
| `encrypt_file_data(data)` | Generates a fresh IV per call, returns IV‖tag‖ciphertext |
| `decrypt_file_data(blob)` | Rejects blobs shorter than 28 bytes, splits IV/tag/ciphertext, verifies the tag |

Properties and limits:

- Confidentiality **and** integrity: a modified ciphertext raises
  `InvalidSignature` from `finalize()`.
- The same key encrypts every report; there is no per-report key derivation, so
  one key compromise exposes the whole archive.
- No AAD is bound, so file identity/metadata is not cryptographically tied to the
  ciphertext.
- The IV is random per call, which is correct for GCM.

---

## 6. Auth dependencies — `core/deps.py`

### `oauth2_scheme`

`OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login")`. Note: the login endpoint
accepts **JSON**, not form-encoded data, so the Swagger "Authorize" dialog will
not work as-is; the SPA sends the JSON body directly.

### `get_current_user(token, db) -> User`

1. Decode the JWT; `None` → 401 with `WWW-Authenticate: Bearer`.
2. Require `sub`; missing → 401.
3. Load the `User` row; missing → 401.
4. Call `set_rls_context(db, user_id, role)`.
5. Return the ORM object.

### `require_role(allowed_roles) -> dependency`

Returns a dependency that calls `get_current_user` and raises 403 when the role
is not in the list. Used as `Depends(require_role(["doctor"]))`.

### Role strings

`doctor`, `lab_staff`, `patient`, `compliance`. Registration lowercases the
incoming role, so `Doctor` and `doctor` both work — but an arbitrary string is
accepted, producing a user with no capabilities rather than an error.

---

## 7. Configuration checklist

Before running anywhere beyond a laptop:

- [ ] Set `JWT_SECRET` to a 32+ byte random value.
- [ ] Set `AES_STORAGE_KEY` to 64 random hex characters and store it outside the repo.
- [ ] Set a real `GEMINI_API_KEY` (or accept the deterministic fallback).
- [ ] Point `DATABASE_URL` at the intended database.
- [ ] Restrict CORS origins.
- [ ] Confirm `TESSERACT_CMD` and `TESSDATA_DIR` resolve on the host.

## 8. Related documents

- Models created by `Base.metadata.create_all`: [03-data-models.md](03-data-models.md)
- Routes built on these dependencies: [04-api-reference.md](04-api-reference.md)
- Threat model and hardening: [12-security-compliance.md](12-security-compliance.md)

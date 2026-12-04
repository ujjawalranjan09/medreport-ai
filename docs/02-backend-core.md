# 02 — Backend Core

Covers `backend/app/main.py` and `backend/app/core/`:
`config.py`, `database.py`, `security.py`, `encryption.py`, `deps.py`.

---

## 1. Application entry point — `app/main.py`

### What it does

- Creates all tables at import time: `Base.metadata.create_all(bind=engine)`.
- Builds the `FastAPI` app with title/version from settings.
- Registers CORS, three routers under `/api/v1`, one WebSocket, and `/`.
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
and risk services at module level. `RiskScoringService.__init__` trains a
synthetic XGBoost model, and `app.ml.disease_ml_service` loads/trains both disease
models. In practice this means **the first import of the app is also model
startup** and can take tens of seconds when caches are cold.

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
| `GEMINI_API_KEY` | hard-coded fallback string | ⚠ rotate; never commit |
| `GEMINI_MODEL` | `gemini-2.5-flash` | First model in the failover cascade |
| `DATABASE_URL` | `postgresql://postgres@localhost:5432/medreport_db` | SQLAlchemy DSN |
| `JWT_SECRET` | hard-coded dev secret | ⚠ rotate |
| `JWT_ALGORITHM` | `HS256` | |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `1440` | 24 h |
| `AES_STORAGE_KEY` | 64-hex dev key | First 32 bytes used |
| `UPLOAD_DIR` | `<repo>/storage/encrypted_reports` | Absolute path |
| `TESSERACT_CMD` | `C:\Program Files\Tesseract-OCR\tesseract.exe` | Windows default |
| `TESSDATA_DIR` | `<repo>/tessdata` | |
| `REDIS_URL` | `redis://localhost:6379/0` | Reserved, unused |

Notes:

- `Config.case_sensitive = True`.
- `.env` is loaded twice: an explicit root path, then `load_dotenv()` for the
  current working directory. The second call can override the first if a
  different `.env` exists in the CWD.
- The defaults are development secrets. Treat every one of them as compromised.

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

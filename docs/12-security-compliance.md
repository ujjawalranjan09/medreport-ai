# 12 — Security & Compliance

This file states what the code actually enforces, what it only appears to
enforce, and what must change before handling real patient data.

---

## 1. Controls that are implemented

| Control | Implementation | Location |
|---|---|---|
| Password hashing | bcrypt via passlib | `core/security.py` |
| Token auth | JWT HS256, 24 h expiry, `sub` + `role` | `core/security.py` |
| Role guards | `require_role([...])` dependency | `core/deps.py` |
| Ownership check | Patients restricted to their own `patient_id` on report read/write paths | `routers/reports.py` |
| Encryption at rest | AES-256-GCM, random IV, auth tag | `core/encryption.py` |
| Consent gate | Upload requires a `GRANTED` consent row | `routers/reports.py` |
| PHI redaction | Regex tokenisation of name/Aadhaar/ABHA/phone/PIN | `services/deid_service.py` |
| Audit trail | SHA-256 hash chain, append-only via code convention | `services/audit_service.py` |
| Audit verification | Full-chain recomputation endpoint | `routers/clinical.py` |
| Upload size limit | 50 MB | `routers/reports.py` |
| Low-confidence QC | OCR < 75 % → `MANUAL_REVIEW` | `services/ocr_service.py` |

---

## 2. Gaps that matter

### 2.1 Authorization

| Gap | Impact |
|---|---|
| `POST /clinical/consent/grant` has no ownership/role check | Any authenticated user can grant consent for any patient |
| `POST /clinical/consent/{id}/revoke` has no ownership check | Any user can revoke any consent |
| `GET /clinical/trends/{patient_id}` has no ownership/role check | Any authenticated user can read any patient's biomarker history |
| `POST /reports/upload` does not verify the patient belongs to the caller | A patient can upload against any consenting patient |
| WebSocket `/ws/alerts/{doctor_id}` is unauthenticated | Anyone can subscribe as any doctor |
| `POST /clinical/patients` defaults the password to `patient123` | Predictable credentials if the field is omitted |
| Registration accepts any role string | A caller can self-register as `doctor` or `compliance` |

### 2.2 Database row-level security

`set_rls_context()` issues `SET LOCAL` and commits, which ends the transaction
before the request's queries run. No RLS policies exist in the repo. The call is
effectively a no-op; application checks are the only boundary.

### 2.3 Secrets

`core/config.py` contains default values for `JWT_SECRET` and `AES_STORAGE_KEY`
(`GEMINI_API_KEY` defaults to empty and disables the LLM layer). If `.env` is
absent, the app starts with known secrets. Anyone with the repository can forge
tokens or decrypt stored files.

### 2.3a Job durability (async reliability)

Reports are encrypted at rest and, in Celery mode, processed by a worker with
ack-late delivery, bounded retries with backoff, and a dead-letter queue. A
worker killed mid-job redelivers the task instead of stranding the report in
`PROCESSING` forever (inline mode still has no reaper — see
[14 §3.2](14-deployment.md)). Uploads accept an `Idempotency-Key` header; replays
return the original report instead of duplicating it. Every job transition and
override/QC action is hash-chain audited (`HITL_OCR_QC`, `CLINICIAN_OVERRIDE`,
`ABDM_*`).

### 2.4 PHI handling

| Issue | Detail |
|---|---|
| Raw document sent to Gemini | **Removed.** Gemini receives text only, and only in `EXTERNAL_LLM_MODE=redacted_text`; default `disabled` sends nothing |
| De-identification is regex-only | Misses doctor names, addresses (beyond PIN), free-form dates |
| DOB pattern unused | **Fixed.** Span-based redaction applies DOB/DATE rules |
| PIN rule over-matches | **Fixed.** Bare six-digit lab values (e.g. `250000`) are preserved; only labelled PINs are redacted |
| Token vault persistence | **Fixed.** Encrypted DB vault (`phi_token_vault`, AES-256-GCM envelope, local KEK or AWS KMS) with audited re-identification and rotation |
| Plaintext temp file | Decrypted bytes written next to the ciphertext, removed only on the happy path |
| Patient name in audit details | `REGISTER` stores email; `SIGN_OFF` stores notes (may contain PHI) |

### 2.5 Transport and browser

- CORS is `allow_origins=["*"]` with credentials — unsafe and browser-rejected for
  credentialed requests.
- JWT is stored in `localStorage`, readable by any XSS.
- The SPA keeps authentication (`signIn()`, `readSession()`) separate from
  authorization (`ROLE_VIEWS` in `frontend/src/auth/session.ts`). That table only
  decides which route a role may render; every endpoint is still guarded
  server-side by `require_role`, and the two now agree — lab staff lost the audit
  tab because `/clinical/audit/*` returns 403 for them.
- No CSRF protection (bearer tokens make classic CSRF less relevant, but the
  wildcard CORS plus localStorage combination is still weak).
- No security headers (HSTS, CSP, `X-Content-Type-Options`, frame options) are
  set by the app.

### 2.6 Audit integrity

- The chain is stored in the same database as the data. A writer with DB access
  can rewrite history and recompute the chain.
- `log_event` commits the caller's session, so an audit write can commit unrelated
  pending changes.
- Ordering depends on `timestamp`; ties are broken by a random UUID, which can
  reorder entries.
- Reads (`VIEW`) are audited, but there is no rate limit or anomaly detection.

### 2.7 Operational

- No rate limiting on login or upload.
- No account lockout.
- No password policy or length check.
- No request size limit at the ASGI layer (only the 50 MB application check, after
  the body is read into memory).
- `Base.metadata.create_all` runs as the application user on every startup.

---

## 3. DPDP Act 2023 mapping

| Requirement | Status |
|---|---|
| Purpose-scoped consent | Partial — `purpose_code` exists, default `CLINICAL_ANALYSIS_RISK_TRIAGE`; not checked at read time |
| Consent revocation | Implemented for the record; does not block reads of existing reports |
| Data minimisation | Partial — full document stored encrypted; de-identification only after extraction |
| Retention/erasure | **Not implemented** — no delete path for reports or PHI |
| Audit trail | Implemented as a hash chain |
| Breach notification | Out of scope of the code |
| Grievance/consent manager | Not implemented |

The UI and docs describe the system as DPDP-aligned; treat that as design intent,
not certification.

---

## 4. Hardening checklist

**Must do before real data**

- [ ] Rotate `JWT_SECRET`, `AES_STORAGE_KEY`, `GEMINI_API_KEY`; load from a secret manager.
- [ ] Replace wildcard CORS with explicit origins.
- [ ] Add ownership/role checks to consent grant/revoke, trends, upload, and the WebSocket.
- [ ] Restrict registration roles (or require an admin to set them).
- [x] Apply the DOB pattern and tighten the PIN pattern (require a label or address context).
- [x] De-identify before any external call; raw documents never leave the host. Regex/NER redaction is not proof of anonymity — `EXTERNAL_LLM_MODE=disabled` is the strict zero-egress mode.
- [x] Delete the plaintext temp file in a `finally` block (pipeline).
- [ ] Add retention/erasure endpoints and a deletion job.
- [ ] Move JWTs to httpOnly cookies or add a strict CSP.

**Should do**

- [ ] Add login/upload rate limiting and lockout.
- [ ] Add password policy and a strength check.
- [ ] Define RLS policies and fix `set_rls_context` to run inside the request transaction.
- [ ] Add security headers middleware.
- [x] Persist the de-identification vault encrypted (`phi_token_vault`) with key rotation (`python -m app.cli.rotate_phi_vault`).
- [ ] Add a `POST /reports/{id}/reprocess` instead of manual re-runs that duplicate entities.
- [ ] Add audit-log write protection (separate role, no `UPDATE`/`DELETE` grants).

---

## 5. ML layer: research-use framing, cohort minimisation, abstention

### 5.1 Model output is research/explanatory only

Every model in the registry (`dengue`, `malaria`, `anemia`, `diabetes`, `ckd_stage`,
`ckd_kfre`, `ascvd`, `nafld`, `dyslipidemia`, `thyroid_nhanes`) produces a
**decision-support estimate, not a diagnosis**. The roll-up carries the disclaimer in code
(`app/ml/rollup.py`): *"Research use only. Not a diagnosis. Each score is a guideline-rule
or model output over the analytes present in this panel and must be reviewed by a qualified
clinician."* Every model card repeats the same non-guarantees: trained on US general-population
cohorts (NHANES/UCI), **not validated on the South Asian outpatient population** that submits
most reports here; cross-sectional inputs only; surrogate labels where no outcome exists
(NAFLD via FIB-4). Nothing may be presented to a user as a diagnosis or as cleared for a
clinical decision on its own.

### 5.2 DPDP angle: why the cohorts never land in git

Raw clinical files are **excluded from the repository by design**. `.gitignore` drops
`backend/app/ml/data/raw/`, every `**/*.csv`, `**/*.xlsx` and `**/*.parquet` under `data/`,
the caches and `backend/app/ml/artifacts/`. The reason, stated in
`backend/app/ml/data/manifests/provenance.md` §7 and the ignore file itself: a
per-participant, date-stated haemogram cohort is **re-identifiable in combination** — it is
individual-level clinical data under the DPDP Act even when the source is a public-use file.
What is committed instead is the *aggregate* half: `manifests/datasets.json` (hash, licence,
citation per downloaded file) and `data_quality/*.json` (row counts, class balance,
missingness, parquet sha256 — the fingerprint without the rows). Anyone may regenerate the
row-level tables with one deterministic command
(`fetch_nhanes → build_datasets`), and `verify_manifest.py` proves the local copy matches the
ledger. The trained artifacts and their model cards are versioned **per registry key** under
`backend/app/ml/artifacts/<key>/v1.0/` (`model.joblib`, `feature_schema.json`,
`training_report.json`, `model_card.md`/`model_card.json`), so a card's numbers always belong
to the run that produced the artifact sitting beside it.

### 5.3 Abstention is a safety feature

A head with too thin a panel returns `status: insufficient_data` with an explicit
`missing_required` list and **no probability** (`app/ml/base.py`); a key that is enabled but
whose artifact is missing reports `disabled`; a failed head reports `error` and contributes
nothing. The roll-up lists these in `not_scored` and, when nothing scored, states *"an absent
result is not a normal result"* — the UI and the product must never render an abstained model
as a normal (i.e. reassuring) result; `tests/test_ml_rollup.py` pins that semantics.
Silent rule fallbacks are the failure mode the design refuses: `run_all` deliberately emits
`disabled` instead of falling back to a rule (`app/ml/disease_ml_service.py`).

---

## 6. Demo-safe framing

If asked about compliance in a review:

- The platform **demonstrates** DPDP mechanics: consent records, purpose codes,
  revocation, PHI tokenisation, AES-GCM storage, and a verifiable audit chain.
- It is **not** production-certified: RLS is not enforced, authorization has gaps,
  and de-identification is regex-based.
- The dengue risk model (the 12-feature `risk_service`) is trained on **synthetic**
  data and is for demonstration; the malaria model is trained on public cohorts
  with the limitations listed in [09-ml-malaria.md](09-ml-malaria.md).
- The registry heads (see §5) are trained on public US cohorts and documented legacy
  dengue cohorts; per `manifests/provenance.md`, four dengue files still have unrecorded
  or unverified DOIs, which is a reproducibility gap to state openly, not hide.
- Safe one-liner for a reviewer: *"scores are research-use decision support validated on
  US reference data, abstention is explicit, and no raw cohort leaves a developer
  machine."*

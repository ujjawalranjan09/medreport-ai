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

`core/config.py` contains default values for `JWT_SECRET`, `AES_STORAGE_KEY` and
`GEMINI_API_KEY`. If `.env` is absent, the app starts with known secrets. Anyone
with the repository can forge tokens or decrypt stored files.

### 2.4 PHI handling

| Issue | Detail |
|---|---|
| Raw document sent to Gemini | Multimodal extraction runs **before** de-identification |
| De-identification is regex-only | Misses doctor names, addresses (beyond PIN), free-form dates |
| DOB pattern unused | `PATTERNS["DOB"]` is never applied |
| PIN rule over-matches | Redacts bare six-digit values such as `250000` |
| Token vault is in-memory | Re-identification impossible after restart; vault is not an isolated store |
| Plaintext temp file | Decrypted bytes written next to the ciphertext, removed only on the happy path |
| Patient name in audit details | `REGISTER` stores email; `SIGN_OFF` stores notes (may contain PHI) |

### 2.5 Transport and browser

- CORS is `allow_origins=["*"]` with credentials — unsafe and browser-rejected for
  credentialed requests.
- JWT is stored in `localStorage`, readable by any XSS.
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
- [ ] Apply the DOB pattern and tighten the PIN pattern (require a label or address context).
- [ ] De-identify before sending documents to Gemini, or use a covered endpoint with a DPA.
- [ ] Delete the plaintext temp file in a `finally` block.
- [ ] Add retention/erasure endpoints and a deletion job.
- [ ] Move JWTs to httpOnly cookies or add a strict CSP.

**Should do**

- [ ] Add login/upload rate limiting and lockout.
- [ ] Add password policy and a strength check.
- [ ] Define RLS policies and fix `set_rls_context` to run inside the request transaction.
- [ ] Add security headers middleware.
- [ ] Persist the de-identification vault encrypted, or drop re-identification and document it.
- [ ] Add a `POST /reports/{id}/reprocess` instead of manual re-runs that duplicate entities.
- [ ] Add audit-log write protection (separate role, no `UPDATE`/`DELETE` grants).

---

## 5. Demo-safe framing

If asked about compliance in a review:

- The platform **demonstrates** DPDP mechanics: consent records, purpose codes,
  revocation, PHI tokenisation, AES-GCM storage, and a verifiable audit chain.
- It is **not** production-certified: RLS is not enforced, authorization has gaps,
  and de-identification is regex-based.
- The dengue risk model (the 12-feature `risk_service`) is trained on **synthetic**
  data and is for demonstration; the malaria model is trained on public cohorts
  with the limitations listed in [09-ml-malaria.md](09-ml-malaria.md).

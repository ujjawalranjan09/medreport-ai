# MedReport AI — Module Documentation

Detailed, per-module documentation for the MedReport AI platform. Each file covers
one subsystem: its responsibilities, public interface, internal flow, data
contracts, configuration, failure modes, and known defects.

The single-file overview in `../DOCUMENTATION.md` remains the high-level
reference. These files go module by module and are meant to be read alongside
the code.

## Index

| # | Document | Covers |
|---|---|---|
| 01 | [System Overview](01-system-overview.md) | Purpose, architecture, request lifecycle, roles, repository map |
| 02 | [Backend Core](02-backend-core.md) | `app/main.py`, `core/config.py`, `core/database.py`, `core/security.py`, `core/encryption.py`, `core/deps.py` |
| 03 | [Data Models & Schemas](03-data-models.md) | `models/entities.py` (11 tables), `schemas/schemas.py`, relationships |
| 04 | [API Reference](04-api-reference.md) | `routers/auth.py`, `routers/reports.py`, `routers/clinical.py`, WebSocket |
| 05 | [Report Pipeline](05-report-pipeline.md) | `services/pipeline_worker.py` end-to-end orchestration |
| 06 | [Clinical Services](06-clinical-services.md) | OCR, de-identification, NER, hybrid risk scoring, audit chain, alert hub, FHIR export |
| 07 | [Gemini Integration](07-gemini-integration.md) | `services/gemini_service.py`, failover cascade, extraction, narratives, fallback |
| 08 | [Dengue ML Module](08-ml-dengue.md) | `ml/data_loader.py`, `ml/dengue_model.py` (DengueNet v5) |
| 09 | [Malaria ML Module](09-ml-malaria.md) | `ml/malaria_data_loader.py`, `ml/malaria_model.py` (MalariaNet v2.2) |
| 10 | [Disease Inference Service](10-disease-service.md) | `ml/disease_ml_service.py` — combined dengue + malaria facade |
| 11 | [Frontend](11-frontend.md) | `frontend/src/App.tsx`, tabs, cards, state, API usage |
| 12 | [Security & Compliance](12-security-compliance.md) | Auth, encryption, DPDP consent, PHI handling, audit, hardening checklist |
| 13 | [Testing & Tooling](13-testing-and-tooling.md) | `tests/`, ML benchmark scripts, root utility scripts |
| 14 | [Deployment & Operations](14-deployment.md) | Environment, setup, ports, model caches, troubleshooting |

## Reading order

- New to the codebase: 01 → 02 → 03 → 04 → 05.
- Working on the AI layer: 06 → 08 → 09 → 10.
- Working on the UI: 04 → 11.
- Security review or demo prep: 12 → 14.

## Conventions used in these documents

- **Path** — repository-relative (`backend/app/...`).
- **FR-n** — requirement identifiers used throughout the source docstrings.
- **⚠ Known defect** — behaviour that is wrong or fragile today, verified in the
  code, and worth fixing before a demo or deployment.
- **Inference** — the app-level combined object vs the per-disease objects is
  called out explicitly where it matters.

## Quick facts

| Item | Value |
|---|---|
| Backend | FastAPI, SQLAlchemy 2, PostgreSQL 16 |
| Frontend | React 19 + TypeScript, Vite 6, Tailwind via CDN |
| Dengue model | DengueNet v5 — dual-expert calibrated penta-ensemble |
| Malaria model | MalariaNet v2.2 — dual-stage ensemble, six public cohorts |
| Auth | JWT HS256, bcrypt, role guards |
| Storage encryption | AES-256-GCM |
| Audit | SHA-256 hash chain, append-only |
| Interop | HL7 FHIR R4 / ABDM NDHM bundles |
| Tests | `pytest tests/test_pipeline.py`, `pytest tests/test_malaria_model.py` |

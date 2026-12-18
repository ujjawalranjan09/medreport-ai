# 13 — Testing & Tooling

---

## 1. Test suites

Thirty-four modules live in `tests/` (repository root, not `backend/tests/`) and share
`tests/conftest.py`. Before `app.core.config` is imported, the conftest inserts
`backend/` into `sys.path` and points `DATABASE_URL` at a temporary SQLite file
(override with `TEST_DATABASE_URL`). Tests therefore never touch the real
PostgreSQL database or `storage/`. The conftest also creates the schema once per
session (`Base.metadata.create_all`), so any single file can be run alone.

`pytest.ini` at the repository root declares `testpaths = tests` and one marker:

```
slow: touches or retrains a model artifact; run with `pytest -m slow`, excluded from the fast CI suite
```

```bash
python -m pytest tests -q            # everything from the repository root
python -m pytest tests -q -m 'not slow'   # fast suite — no model artifacts touched
python -m pytest tests -q -m slow    # only the model-touching tests
```

The registry refactor removed import-time training, so collecting and running the
suite no longer retrains DengueNet; dengue/malaria/golden tests that do touch a
model or a cache carry `@pytest.mark.slow`, and modules that need a trained
artifact (`test_ml_heads.py`, `test_ml_anemia.py`, `test_ml_training.py`) skip
when the artifact or processed dataset is absent — a fresh clone runs the suite.

### Module inventory — what each file guards

| Module | Guards |
|---|---|
| `conftest.py` | Isolated SQLite database, `sys.path`, per-session schema creation, an `ml_registry` fixture with stub-head registration helpers |
| `test_api_routers.py` | HTTP layer via `TestClient`: health/auth, registration side effects (profile + default consent), RBAC, consent grant/revoke, patients, trends, report scoping including the deprecated `dengue_prediction`/`malaria_prediction` aliases, the ML discovery routes (`/ml/metadata`, `/ml/cards/{key}`), alerts, audit chain validity and tamper detection |
| `test_pipeline.py` | Clinical-service units with no network: PHI de-identification (Aadhaar/phone removed, values preserved, vault populated), AES-256-GCM round-trip, hybrid NER/terminology extraction, composite risk scoring + SHAP rows, FHIR R4 bundle shape, cryptographic audit hash chain |
| `test_labels.py` | Golden values for the published equations in `app/ml/labels.py` (CKD-EPI 2021, KDIGO staging, KFRE, FIB-4/APRI/NFS, WHO anaemia, ATA thyroid, lipid thresholds), hand-derived from the primary sources so a wrong coefficient fails; also keeps `manifests/unit_conversions.json` in sync |
| `test_feature_layer.py` | Byte-exact regression of the consolidated feature layer: unit conversions and clinical ratios must agree exactly with a transcription of the pre-refactor implementations (the cached DengueNet feature positions depend on it) |
| `test_ml_registry.py` | Registry behaviour without a single trained artifact: laziness (no import-time work), key resolution, containment of a corrupt/broken model, `warm_all()` reporting per key without raising, `disabled_block` semantics |
| `test_ml_heads.py` | The unified head contract, parametrised over the registered keys: abstain (`insufficient_data`) without the required panel, never emit a probability for a rule, keep triage inside `routine/soon/urgent`, never explain using an excluded demographic; artifact-dependent checks skip when untrained |
| `test_ml_calculators.py` | The three guideline equations (`ckd_stage`, `ckd_kfre`, `ascvd`) as registry heads: resolve without artifacts, report a classification with no probability, abstain on thin panels, and never ship a risk number whose coefficient table was not transcribed |
| `test_ml_anemia.py` | AnemiaNet inference contract against its trained artifact (skips when absent) plus the `training/evaluate` harness reproduction maths, which runs unconditionally |
| `test_ml_rollup.py` | Roll-up semantics: max over the shared urgency vocabulary with every driver named, `not_scored` collects abstentions and `disabled` names the subset the deployment switched off, and abstention is never treated as reassurance/routine |
| `test_ml_recalibration.py` | The local-cohort prior: identity when the file is absent, a malformed file ignored rather than fatal, the Platt map applied before the threshold, live file add/remove without a restart, and the `sens_spec_note` that keeps card metrics honest |
| `test_ml_training.py` | Training-harness properties the plan's protocol depends on: participant-level split integrity (no leakage between train/test), metric correctness on hand-computed inputs (Brier, ECE, operating point), determinism |
| `test_disease_ml_service.py` | The v2 envelope that `run_all`/`run_inference` produce — shape, roll-up integration, the legacy shim, the `moe` block and its three flat mirror keys (`moe`, `confirmed_conditions`, `overall_risk_summary`), and that a head left out of `ML_ENABLED_MODELS` still appears as `disabled` (and is excluded from `screened_models`) — with stubbed heads throughout, so it tests orchestration rather than any model's accuracy |
| `test_moe_router.py` | The three MoE stages (12 tests): the routing gate names the missing analytes and the panel-completeness split (CBC-only vs metabolic panels), a co-infection confirms both experts and names both in the summary, the advisory `priority` **never suppresses an eligible expert**, an equation head confirms on its guideline category with `confidence` staying `null`, a disabled expert is visible but can never confirm, a head escalated by a measured value confirms at the escalated level, "nothing confirmed" says so instead of implying reassurance, a routed-but-abstained head keeps its own `missing_required` block, an erroring head is contained to its own card and listed in `errored_experts`, `confirmed_conditions` order urgent-first then by confidence, and the router imports with no artifact present |
| `test_dengue_model.py` | DengueNet v5.1 data hygiene: DS1 contributes only measured analytes (the six label-fabricated columns now carry the missing-value default), the reported training set is the four real cohorts, participant keys are finer than one row per cohort (includes `slow` tests) |
| `test_malaria_model.py` | MalariaNet: all six cohorts load with expected shapes, external cohorts stay held out, metrics/external AUC thresholds, screening-band constants, three-way decision mapping, input-completeness reporting, WHO severity grading rules (includes `slow` tests) |
| `test_ml_golden.py` | Pins the dengue feature vector and the full dengue/malaria `run_inference` payloads to `tests/golden/*.json` (see §1.1) |
| `test_risk_rules.py` (+ `test_triage_composition.py`, `test_risk_characterization.py`, `test_critical_values.py`, `test_ner_critical_consistency.py`) | Deterministic rule triage: critical-value table validation, panic-panel abstention, triage-index composition, NER/rule threshold consistency (see [16](16-risk-triage.md)) |
| `test_validation_gate.py` (+ `test_no_synthetic_production.py`, `test_legacy_head_safety.py`, `test_recalibrate_cohort_guard.py`, `test_risk_migration.py`) | Fail-closed head gating (`shadow`/`advisory`/`disabled`), synthetic-head retirement, recalibration cohort guard, migration 002 provenance |
| `test_pipeline_risk.py` | Pipeline risk persistence: provenance + `model_versions` snapshot on every assessment |
| `test_async_reliability.py` | Storage backend (local/S3), Celery queue state machine (ack-late, retry/backoff, DLQ, replay), upload `Idempotency-Key` replay, `file_sha256` recording (see [14 §3.2](14-deployment.md)) |
| `test_clinical_workflow_governance.py` | Clinical workflow + regulatory governance: HITL QC rescore, clinician overrides, ABDM M1/M2/M3 (mock), PSI drift, `/ml/regulatory-status`, prospective-eval runner, migration 004 (see [18](18-regulatory-cdsco.md)) |

Run an individual module the same way, e.g.:

```bash
python -m pytest tests/test_api_routers.py -q
python -m pytest tests/test_ml_rollup.py -q
```

Both suites above emit `joblib`/NumPy `DeprecationWarning`s when a model cache is
unpickled during lazy loading; they are noise, not failures.

### 1.1 Golden files and the re-record procedure

`tests/test_ml_golden.py` records two anchors written at the P0 boundary:

| File | Pins |
|---|---|
| `tests/golden/dengue_lab_vector.json` | The exact feature vector that reaches DengueNet — every cached feature position depends on it |
| `tests/golden/dengue_malaria_run_inference.json` | The full dengue and malaria result payloads |

The payload anchor drops the volatile fields (`model_info`, `dengue_model_info`,
`malaria_model_info`, `explain`) and the envelope-level keys: the v2 set
(`schema_version`, `models`, `rollup`, `demographics`, `screened_models`,
`combined_grade`, `combined_grade_note`) plus the three MoE mirrors
(`moe`, `confirmed_conditions`, `overall_risk_summary`). The golden's job is to
prove the dengue/malaria maths did not move; the MoE pass is additive
routing/confirmation metadata over the same heads, so pinning it would make the
anchor track the router instead of the models (the router is
`test_moe_router.py`'s job).

Re-record **deliberately**, never to make a failure go away:

```bash
RECORD_GOLDEN=1 python -m pytest tests/test_ml_golden.py
```

The anchors have been re-recorded once since P0 — at the DengueNet v5.1 defect fix,
when the leaky synthetic columns were removed and the ensemble retrained, so the
dengue probabilities and `shap_explanations` legitimately moved. Critically, the
input-side anchor (`dengue_lab_vector`) and the whole malaria payload did **not**
move in that re-record. Treat drift in `dengue_lab_vector` or the malaria payload as
a **regression to investigate** (the ratio consolidation or the registry refactor
changed what reaches the model), not as a golden to refresh.

### 1.2 CI

`pytest.ini` exists at the repository root; there is still no GitHub Actions
workflow, so "CI" today means running the fast subset locally or in whatever
runner is added later:

```bash
python -m pytest tests -q -m 'not slow'
```

---

## 2. ML data pipeline, training harness and benchmark scripts

### 2.1 Data pipeline (`backend/app/ml/data_pipeline/`)

Run from `backend/` as modules; flags below are the ones argparse declares.

| Command | Flags | Purpose |
|---|---|---|
| `python -m app.ml.data_pipeline.fetch_nhanes` | `--cycle` (required; one of the cycles in `manifests/datasets.json`, e.g. `2021-2023`, `2017-2018`, `2017-2020P`, `2007-2008`, `2011-2012`), `--files` (component list), `--force`, `--dump-columns`, `--list` | Download NHANES `.XPT` files into `data/raw/` (idempotent: a file whose sha256 already matches the manifest is skipped), record provenance |
| `python -m app.ml.data_pipeline.fetch_uci` | `--dataset` (required; e.g. `thyroid`) | Fetch a UCI dataset into `data/raw/uci` with provenance |
| `python -m app.ml.data_pipeline.verify_manifest` | `--json` (machine-readable output for CI) | Verify every `manifests/datasets.json` entry against the files on disk; exit 1 on any hash mismatch, warnings for `status: not_available` probes |
| `python -m app.ml.data_pipeline.build_datasets` | `--task` (`all` default, or one task name including `thyroid_uci`), `--dry-run` (report quality without writing parquet) | Build `data/processed/*.parquet` + `data/data_quality/*.json` from the raw cohort files; deterministic (two consecutive builds are byte-identical) |

### 2.2 Training harness (`backend/app/ml/training/`)

| Command | Flags | Purpose |
|---|---|---|
| `python -m app.ml.training.train` | `--task` (required; a registered head or any built dataset), `--positive` (event class; defaults to the table in `train.py`), `--sens-target` (`default` = the head's declared target, or a 0–1 value) | Fit one registry head with the plan §2.3 protocol (participant-level 70/15/15, frozen hyperparameters, calibration by inner-fold Brier, published-equation baseline on the identical test rows); writes `artifacts/<key>/<version>/` (`model.joblib`, `feature_schema.json`, `training_report.json`, `model_card.md`/`.json`) |
| `python -m app.ml.training.evaluate` | `--task` (required, or `all`), `--version`, `--json` | Verify a trained head reproduces its recorded report |
| `python -m app.ml.training.recalibrate` | `--task`, `--csv`, `--label-col`, `--positive`, `--group-col`, `--target-sens`, `--version`, `--write` | Fit a Platt map + local threshold on a labelled local cohort and (with `--write`) store it as `artifacts/<key>/<version>/recalibration.json`; dry run prints the before/after table. Calibration lives inside `train` (inner-fold Brier) and here; there is no separate `calibrate` step for a retrain |
| `python -m app.ml.training.consolidated_results` | — | Regenerate `docs/paper/results.md` and `results.json` by reading the artifacts as they are — nothing is retyped, so the write-up cannot drift from the cards |
| `python -m app.ml.training.figures` | `--tasks` (comma list, default all: `anemia,diabetes,dyslipidemia,nafld,thyroid_nhanes,thyroid_uci`) | Render ROC / calibration / subgroup / DCA figures into `docs/paper/figures/` from the stored training reports (skips tasks with no artifact) |

Two deviations from the plan's §2.3 file list, both deliberate. There is no
`training/calibrate.py`: calibration is chosen during `train` (isotonic vs Platt by
inner-fold Brier) and stored in the `calibration` slot of `model.joblib`, so a retrain
cannot ship a model and a calibrator that came from different runs;
`training/recalibrate.py` is for refitting that map on a local cohort without retraining.
There are no separate `preprocessor.joblib` / `calibrator.joblib` / `data_manifest_hash.txt`
files either — the bundle keys are `task, version, seed, features, classes, positive,
threshold, calibration, model`, and the provenance hashes live in `training_report.json`
(`artifacts.model_sha256` / `artifacts.data_quality_sha256`,
`dataset.parquet_sha256` / `dataset.source_manifest_sha256`,
`split.test_seqn_sha256` / `split.val_seqn_sha256`, and `environment` for the package
versions), where `evaluate` can check them.

`training/report.py` is a module, not a CLI: `train` uses it to render model cards
from `training_report.json` so a card number cannot diverge from the run.

Order of operations for a full rebuild: fetch → `verify_manifest` →
`build_datasets --task all` → `train --task <head>` → `consolidated_results` →
`figures`.

### 2.3 Legacy benchmark scripts (`backend/app/ml/`)

| Script | Purpose |
|---|---|
| `train_malaria.py` | Reproducible malaria training CLI; writes `malaria_training_report.json` |
| `test_dengue_accuracy.py` | Dengue hold-out / external accuracy sweep |
| `test_external_accuracy.py` | External cohort evaluation for dengue |
| `test_new_datasets_all_versions.py` | Compares model versions on newer cohorts |
| `train_and_evaluate_new_cohort.py` | Trains and evaluates on an added cohort |
| `run_full_comparison_benchmark.py` | End-to-end comparison runner |
| `data/find_datasets.py` | Original dataset-discovery probe (TLS verification disabled; imported by nothing — kept as a record of rejected sources) |
| `data/test_train.py` | Deletes `dengue_model_cache.pkl` and retrains on import; superseded by the lazy registry and `app/ml/training/` |

These are scripts, not pytest modules. They print tables to stdout.

Malaria retraining:

```bash
cd backend
PYTHONPATH=. python -m app.ml.train_malaria
```

The report JSON contains: environment (Python, package versions), random seed,
`data_signature`, per-source counts, detection and severity metrics, external
metrics per cohort, calibration, and the model version.

---

## 3. Root utility scripts

| Script | Purpose |
|---|---|
| `seed_data.py` (in `backend/`) | Creates demo doctor, lab staff, patient users, patients and consents |
| `generate_samples.py` | Builds synthetic lab report PDFs for demos |
| `generate_docx_report.py` | Produces the DOCX project report |
| `ingest_test.py` | Inserts a report + job row directly into the database |
| `test_upload_pipeline.py` | Logs in and uploads a report over HTTP, then polls |
| `test_uploaded_images.py` | Uploads sample images and reports results |
| `test_new_user_images.py` | Same for a freshly registered user |
| `test_model_multimodal.py` | Direct Gemini multimodal extraction probe |
| `test_model_quotas.py` | Iterates the model cascade to observe quota behaviour |
| `extract_two_images.py` | Extracts parameters from two sample images |

Several scripts contain absolute Windows paths (e.g.
`c:\Users\web\OneDrive\Desktop\medreport ai\backend`) and must be edited on
another machine.

---

## 4. Backend E2E

`backend/test_pipeline_e2e.py` — creates a report row pointing at a local file and
runs `process_report_pipeline` synchronously, printing the result. Requires a
seeded DB and a readable file.

`backend/check_reports_api.py` — requests the report list from a running server.

---

## 5. Manual verification checklist

1. Start PostgreSQL, create `medreport_db`.
2. `cd backend && python seed_data.py`
3. `uvicorn app.main:app --reload --port 8001` (the port `frontend/vite.config.ts` proxies to).
4. `cd frontend && npm run dev`
5. Log in as the demo doctor.
6. Upload a PDF/image in the Lab tab.
7. Refresh until status is `COMPLETED`; open the report.
8. Confirm: entities table, risk tier, SHAP bars, Dengue card, Malaria card,
   Gemini narrative.
9. Sign off (currently raises `NameError` — see [04-api-reference.md](04-api-reference.md#post-reportsreport_idsignoff)).
10. Export FHIR and validate the JSON shape.
11. Audit tab: verify chain, view logs.

---

## 6. What is not tested

- Report upload and the background pipeline end-to-end (no file fixtures).
- `POST /reports/{id}/signoff` — the known `NameError` in `reports.py` is still
  uncovered, and would fail immediately if a test exercised the route.
- WebSocket behaviour.
- Gemini failover and fallback.
- OCR on real scans (no fixtures).
- Remaining authorization gaps (consent grant/revoke, trends) beyond the blocks
  covered in the router suite.
- Frontend at all (no test runner configured).
- FHIR schema validity.

Adding a sign-off/upload test and fixtures would close the most visible gaps;
fixing the `datetime` import first is a prerequisite for a green sign-off test.

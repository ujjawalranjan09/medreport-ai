# 13 — Testing & Tooling

---

## 1. Test suites

### `tests/test_pipeline.py` (6 tests)

Pure unit tests, no database, no network, no FastAPI client.

| Test | Asserts |
|---|---|
| `test_phi_deidentification_dpdp` | Aadhaar and phone removed, `180 mg/dL` preserved, vault has ≥ 2 entries |
| `test_aes256_storage_encryption` | Ciphertext ≠ plaintext, round-trip equality |
| `test_clinical_ner_and_terminology` | Hb 8.2 / creatinine 4.6 / FBS 188 extracted with flags and codes |
| `test_hybrid_risk_scoring_and_shap` | Panic rules raise the composite score and produce SHAP rows |
| `test_fhir_r4_export` | Bundle has Patient, Observations and DiagnosticReport |
| `test_cryptographic_audit_hash_chain` | Chain verifies and tamper detection reports the broken entry |

Notes:

- `test_cryptographic_audit_hash_chain` uses `SessionLocal`, so it needs a live,
  seeded PostgreSQL database to pass. The other five run without a DB.
- Imports insert `backend/` into `sys.path`, so run from the repository root.

Run:

```bash
python -m pytest tests/test_pipeline.py -q
```

### `tests/test_malaria_model.py` (10 tests)

| Test | Asserts |
|---|---|
| `test_malaria_datasets_load_with_expected_cohorts` | All six cohorts present with expected row counts |
| `test_external_cohorts_are_held_out` | Training sources disjoint from external sources |
| `test_malaria_model_metrics_and_external_auc` | Hold-out AUC and external AUC above thresholds |
| `test_equivocal_screening_band_is_configured` | `DETECTION_THRESHOLD = 0.50`, `SCREENING_THRESHOLD = 0.45` |
| `test_screening_state_maps_probabilities_to_three_way_decision` | Positive / equivocal / negative mapping, explicit results outrank |
| `test_prediction_reports_input_completeness` | `input_completeness` measured/missing counts |
| `test_external_metrics_report_calibration_and_predictive_values` | Brier/ECE/slope and PPV/NPV present per cohort |
| `test_negative_patient_is_not_malaria` | Normal CBC → grade 0 |
| `test_severe_malaria_case_triggers_grade_3` | WHO severe criteria → grade 3 |
| `test_platelet_warning_promotes_positive_case` | Platelets < 100 k promotion to grade 2 |

Run:

```bash
python -m pytest tests/test_malaria_model.py -q
```

Expected: 10 passed. The suite emits many `joblib`/NumPy `DeprecationWarning`s
from unpickling; they are noise, not failures.

Both suites are excluded from CI by the absence of a CI config; there is no
`pytest.ini`, `pyproject.toml` test section, or GitHub Actions workflow.

---

## 2. ML benchmark scripts (`backend/app/ml/`)

| Script | Purpose |
|---|---|
| `train_malaria.py` | Reproducible malaria training CLI; writes `malaria_training_report.json` |
| `test_dengue_accuracy.py` | Dengue hold-out / external accuracy sweep |
| `test_external_accuracy.py` | External cohort evaluation for dengue |
| `test_new_datasets_all_versions.py` | Compares model versions on newer cohorts |
| `train_and_evaluate_new_cohort.py` | Trains and evaluates on an added cohort |
| `run_full_comparison_benchmark.py` | End-to-end comparison runner |
| `data/find_datasets.py` | Dataset discovery helper |
| `data/test_train.py` | Data-loading scratch test |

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
3. `uvicorn app.main:app --reload --port 8001`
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

- HTTP routers (no `TestClient` tests; the `sign_off` import bug would have been
  caught immediately).
- WebSocket behaviour.
- Gemini failover and fallback.
- OCR on real scans (no fixtures).
- Consent/authorization matrix.
- Frontend at all (no test runner configured).
- FHIR schema validity.

Adding a `TestClient` suite for the routers is the highest-value testing work
available: it would cover the known `NameError` and the authorization gaps.

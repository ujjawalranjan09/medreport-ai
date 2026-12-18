# Regulatory classification (CDSCO MDR 2017)

Framework: **CDSCO Medical Devices Rules 2017 (MDR) / IMDRF SaMD**. Intended
use: clinical decision support for laboratory-result review by a qualified
clinician who independently reviews all inputs and outputs — not autonomous
diagnosis or treatment.

| Component | Classification | Launch mode |
|---|---|---|
| Deterministic critical-value rules (`local-critical-v1`, draft until lab-approved) | Non-Device CDS | active (rules only) |
| `ckd_stage` (KDIGO eGFR) / `ckd_kfre` (KFRE) | Non-Device CDS (published equations) | active |
| `ascvd` (Pooled Cohort Equations) | SaMD Class C | disabled — `pce_unverified` |
| `anemia` / `diabetes` / `nafld` / `dyslipidemia` / `thyroid_nhanes` | SaMD Class B | shadow/advisory until prospective local validation |
| `dengue` / `malaria` | SaMD Class C | shadow/disabled until prospective local validation |
| OCR extraction, DPDP de-identification, FHIR export | Administrative health IT | active (clinician-verifiable) |

Fail-closed gating lives in `backend/app/ml/validation.py` (`_HEAD_POLICIES`
+ `validate_head`): without a local calibration artifact and recorded
acceptance, learned heads cannot surface as actionable probabilities
(`acceptance_missing` / `calibration_missing`). Every `RiskAssessment`
persists an immutable snapshot: `{head: {version, artifact_sha256, mode,
regulatory_class}}` plus the rules table version. Clinician overrides are
separate `ClinicianOverride` rows — the original model output is never
mutated. `GET /ml/regulatory-status` serves this matrix; `GET /ml/drift-summary`
serves per-analyte PSI drift.

Prospective validation: `python -m app.cli.prospective_eval --head <key>
--csv cohort.csv` (labeled local cohort; reports AUC/ECE/Brier). The runner
never auto-promotes a head; promotion requires human acceptance recorded
through the validation gate.

ABDM: `ABDM_MODE=mock` (default) uses a deterministic offline gateway
simulator (M1 ABHA link, M2 HIP DiagnosticReport push, M3 consent artefact).
`ABDM_MODE=sandbox` requires NHA sandbox credentials
(`ABDM_CLIENT_ID`/`ABDM_CLIENT_SECRET`/`ABDM_HIP_ID`) and fails closed with
503 when absent — live push is not silently faked.

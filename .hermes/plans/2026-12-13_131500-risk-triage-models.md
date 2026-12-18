# Risk & Triage Models Implementation Plan

> **For Hermes:** Implement task-by-task with TDD (failing test, minimal code, pass). Do not
> execute this plan in the planning turn. Do not commit or push unless asked.

**Goal:** Replace the import-time synthetic XGBoost in `RiskScoringService` with (1) a
deterministic, versioned critical/panic rule engine over observed values and (2) the registry's
validated disease heads, with explicit abstention, per-head activation policy, and local-cohort
calibration. No synthetic-trained model is trained, loaded, or scored in production.

**Architecture:** Two independent channels — deterministic rules and the MoE/registry heads —
are composed by a pure function. There is no blended model probability anywhere in the serving
path. Rules can always escalate to `critical`; model heads can only use the shared
`routine/soon/urgent` vocabulary, and only after passing validation/calibration gates.

**Tech stack:** Python 3.13, FastAPI, SQLAlchemy, PostgreSQL (SQLite in tests), XGBoost /
LightGBM / CatBoost, SHAP, React/Vite, pytest, `features/units.py`, `features/schema.py`.

**Revision 2:** This replaces the earlier plan after a code-level review. The review found and
fixes the following gaps:

| Gap in revision 1 | Why it matters | Fix in this plan |
|---|---|---|
| NER used strict `<`/`>` while the old risk rules used `<=`/`>=`; NER also compared raw values to thresholds without converting units | The same 6.2 mEq/L potassium could be `NORMAL` in NER and critical in the risk service; a µmol/L creatinine could be misread | One canonical table, one inclusive boundary policy, and one unit-conversion path used by both NER and rules |
| The old non-critical rules (glucose ≥126, creatinine ≥2.0, Hb ≤9.5) and the exact `max()` score-floor semantics were not fully specified | A "severity-weighted count" would silently change every score and tier | Preserve the current rule score exactly: base 10, each hit raises to its floor, cap 100 |
| "Panic panel complete" was implicitly all table analytes | A lipid-only report would be `partial`; alert fatigue and meaningless coverage | Coverage is over the approved **alert-on core panel**, not every table row |
| Legacy dengue/malaria adapters were treated as already safe | They impute missing features, and both can train on a cache miss; malaria has a synthetic fallback | Runtime training is disabled; legacy inputs must be complete or the head abstains; malaria is disabled until its artifact carries a zero-synthetic manifest |
| The model-card gate assumed cards had the required metadata | Current `model_card.json` files have metrics only; a naive gate would disable every head | Update the card generator, backfill cards from `training_report.json`, then enforce the gate |
| Recalibration metrics were fitted and reported on the same rows | Optimistic calibration and threshold estimates | Cross-fitted/held-out metrics, manifest guard, minimum events, and finite/positive-slope validation |
| New `triage_rollup.py` and a new unit map were proposed | Duplicates existing `app/ml/rollup.py` and `features/units.py` | Extend the existing modules |
| DB migration did not address `NOT NULL` on `xgb_score`, `rule_score`, `composite_0_100` | New rows with honest `NULL`s would fail | Explicit PostgreSQL/SQLite migration and backfill |
| FHIR `DiagnosticReport.conclusion`, Gemini prompt, audit details, and several UI screens still consume composite/XGBoost | Synthetic scores would remain visible after the backend fix | Every consumer is in scope, with tests |
| No release gates or safe rollback target | A failed rollout could fall back to the synthetic hybrid | Rules-only/calculators is the rollback target; the synthetic build is never a rollback target |

---

## 1. Regulatory grounding (what the plan may and may not claim)

- CLIA requires the laboratory procedure manual to address imminently life-threatening results
  and the reporting protocol, and requires reporting to the requester/responsible individual
  (42 CFR §493.1251(b)(11), (b)(13), §493.1291(g)). It does **not** prescribe a universal list
  of tests or thresholds; the laboratory director establishes the list with clinical users.
- NABL 112 / ISO 15189:2022 requires the laboratory to establish and make available critical
  limits and to communicate/document critical results (NABL 112A, clauses referencing
  ISO 15189:2022 7.4.1.2 and 7.4.1.3). ICMR GCLP 2021 §11.9 likewise says laboratories should
  maintain a list of tests with critical values.
- Therefore this plan ships a **versioned local default table derived from the current repo**,
  with `approved_by`, `approved_at`, `jurisdiction`, and `source` metadata. It must never claim
  to be "the CLIA values" or "the NABL values." Until the hosting lab approves it, critical
  alerting is disabled with `table_unapproved` rather than guessing.

References:
- https://www.govinfo.gov/content/pkg/CFR-2025-title42-vol5/xhtml/CFR-2025-title42-vol5-part493-subpartK-subjectgroup-id739.html
- https://academic.oup.com/ajcp/article/135/4/505/1760456
- https://nabl-india.org/wp-content/uploads/2026/08/202412180304-NABL-112-A-doc.pdf
- http://ethics.ncdirindia.org/asset/pdf/GCLP_Guidelines_2020_Final.pdf

---

## 2. Requirements trace

| Brief requirement | Plan section | Acceptance evidence |
|---|---|---|
| Mix of rigorous NHANES heads + synthetic `RiskScoringService` (current state) | §3.1, §3.4 | Current synthetic path is named and removed from serving; the target is deterministic rules + validated heads |
| No synthetic-trained models in production | §4.1, §4.4, §6, Tasks 4–6 | Serving-path lint/AST test; import/startup does not train; runtime-training flag defaults off; malaria fallback removed; every active artifact has a zero-synthetic manifest |
| Deterministic panic rules (CLIA/NABL critical values) | §4.2, Tasks 1–3 | One versioned table, canonical units, inclusive boundaries, unknown-unit abstention, NER agreement, lab approval metadata |
| Validated disease heads | §4.4, §4.5, Task 5 | Per-head activation matrix; card/hash/manifest gate; intended-use and performance policy; disabled heads visible |
| Explicit abstention | §4.3, §4.6, Tasks 2, 6, 8 | Rule `insufficient_data`/`partial`, per-head `insufficient_data`, `overall.abstained`, no `Low` when coverage is incomplete |
| Local-cohort calibration | §4.7, Task 7 | `recalibration.json` with manifest, cross-fitted metrics, finite-slope checks, `required` vs `advisory`, no synthetic rows |
| Put all required context in the plan; do not wait for confirmation | This document | Exact files, tests, commands, decisions, release gates, and rollback are below |

---

## 3. Current state (verified in the repo)

### 3.1 The synthetic risk path is live

- `backend/app/services/risk_service.py:1-5` imports numpy, xgboost, and shap.
- `risk_service.py:38-97` generates 1,500 synthetic profiles (`np.random.seed(42)`) and fits an
  `XGBClassifier`; a `TreeExplainer` is built at the same time.
- `risk_service.py:190` fills every missing feature from `NORMAL_DEFAULTS` before scoring.
- `risk_service.py:197-200` computes `composite = max(rule, 0.55*rule + 0.45*100*P_xgb)`.
- `risk_service.py:213-228` writes top-6 synthetic-model SHAP rows.
- `backend/app/services/pipeline_worker.py:26` constructs the singleton at import, so importing
  the app trains the model; `:209` calls `calculate_hybrid_risk`; `:240-271` persists scores,
  SHAP rows, and alerts; the audit details after `:290` include the composite.

### 3.2 The deterministic rules are worth preserving exactly

`risk_service.py:99-172` is the current rule layer. It is not a weighted sum:

- Base score 10.
- Potassium: `>=6.2` → floor 95; `<=2.8` → floor 90.
- Fasting glucose: `<=50` → 92; `>=300` → 88; `>=126` → 60.
- Creatinine: `>=4.0` → 90; `>=2.0` → 65.
- Hemoglobin: `<=7.0` → 85; `<=9.5` → 55.
- Platelets: `<=50,000/µL` → 88.
- `rule_score = max(base, each floor)`, capped at 100. Tiers are Low 0–25, Moderate 26–50,
  High 51–75, Critical 76–100.

These semantics must survive the refactor; a new "weighted count" would change clinical
behavior without evidence.

### 3.3 NER and the risk service disagree

- `backend/app/services/ner_service.py:5-239` has a second threshold table.
- `ner_service.py:300-303` uses strict `<` / `>`; `risk_service.py` uses `<=` / `>=`.
- NER compares the raw printed number to thresholds without converting units.
- NER contains quantitative critical thresholds for 17 analytes, but only five are alert-producing
  in the old risk service: potassium, fasting glucose, creatinine (high), hemoglobin (low), and
  platelets (low). The other twelve are entity flags only.
- Qualitative NS1/dengue IgM/IgG/malaria results are positive/negative signals, not numeric
  panic rules.

### 3.4 Disease heads and legacy behavior

- `backend/app/ml/registry.py:95-108` registers 11 keys: dengue, malaria, anemia, diabetes,
  ckd_stage, ckd_kfre, ascvd, nafld, dyslipidemia, thyroid_nhanes. `thyroid_uci` is deliberately
  absent.
- Five NHANES-trained lab heads have artifacts: anemia, diabetes, nafld, dyslipidemia,
  thyroid_nhanes. Their `model_card.json` files contain metrics but no `training`/`validation`
  blocks; their `training_report.json` files contain the richer evidence.
- `backend/app/ml/adapters.py:12-19` documents that legacy heads receive raw per-cumm values and
  impute missing features internally. `check_inputs` accepts any one CBC/serology item.
- `backend/app/ml/dengue_model.py:338-361` calls `train()` on cache miss; `:491-499` fills missing
  features from `DENGUE_DEFAULTS`; `:515-518` falls back to a hard-coded probability on error.
- `backend/app/ml/malaria_model.py:545-578` trains on cache miss; `:457-460`, `:590-598` use a
  synthetic fallback if real data is unavailable. `malaria_training_report.json` says real
  cohorts but has no explicit `synthetic_rows_in_training` field.
- `backend/app/ml/lab_head.py:35-38` does not median-fill; it passes NaN to XGBoost, whose
  learned missing-value direction is still a model assumption and must be disclosed.
- `backend/app/ml/calculators.py:147-190` keeps ASCVD disabled because PCE coefficients are
  unverified. `labels.COEFFICIENT_VERIFICATION` has `pce_10yr: False` and KFRE true.
- `backend/app/ml/features/units.py` already has unit conversion and `is_known_unit`;
  `features/schema.py` already has canonical names/aliases. Reuse them.
- `backend/app/ml/rollup.py` already implements the shared-vocabulary roll-up and abstention;
  extend it rather than creating a second roll-up.
- `backend/app/ml/recalibration.py` and `training/recalibrate.py` already implement Platt mapping
  and artifact-local `recalibration.json`; `tests/test_ml_recalibration.py` covers identity,
  malformed files, threshold changes, and hot reload.

### 3.5 Persistence, API, FHIR, UI, and tests

- `backend/app/models/entities.py:124-147` has `rule_score`, `xgb_score`, `composite_0_100`,
  `risk_tier`; `xgb_score`, `rule_score`, and `composite_0_100` are `NOT NULL`.
- `backend/app/schemas/schemas.py:108-125` exposes the old fields.
- `backend/app/routers/reports.py:572-581` passes `xgb_score` into FHIR.
- `backend/app/services/fhir_service.py:193` writes a conclusion containing composite and
  XGBoost scores; `:209+` builds per-head RiskAssessments plus an `overall` resource.
- `backend/app/services/gemini_service.py:437` consumes `risk_tier` in the narrative prompt.
- `frontend/src/App.tsx:24,49-54,116-119,726-762,821-835,1350-1382` renders composite/XGBoost
  and defaults non-Critical/High tiers to green, which would make `Unknown` look reassuring.
- `frontend/src/components/DiseaseModelCard.tsx` already renders per-head status/triage and is
  the right place for calibration/validation badges.
- Tests to update include `tests/test_pipeline.py:56-67` (asserts synthetic SHAP), `:69-157`
  (FHIR), `tests/test_phi_compliance.py:231-239` (monkeypatches the old method), and
  `tests/test_api_routers.py:292-294` (old fields).

---

## 4. Target design

### 4.1 Serving-path invariants

1. `RiskScoringService.__init__` does no training and imports neither xgboost nor shap.
2. Importing `app.main`, `pipeline_worker`, or any registry module does not fit a model.
3. `ML_ALLOW_RUNTIME_TRAINING=false` is the default. A missing/stale artifact makes the head
   `disabled`; it never triggers a train.
4. No `np.random` synthetic profile generation, `XGBClassifier.fit`, or `NORMAL_DEFAULTS` fill
   exists in the serving path. Training-only code lives under `app/ml/training/` and is not
   imported by the app.
5. Every active learned artifact has a manifest with `synthetic_rows_in_training: 0`,
   `synthetic_rows_in_validation: 0`, and `synthetic_rows_in_test: 0`.
6. Missing values are never replaced with a "normal" value. Lab-panel heads pass NaN and
   disclose `missing_features`; legacy heads must abstain unless the active expert's full input
   vector is present.
7. Rules and heads do not blend into one probability. `triage_index` is rule-only.
8. A critical rule can never be diluted by a model score.

### 4.2 One critical-value table, canonical units, one boundary policy

Create `backend/app/ml/data/critical_values.json` (data) and
`backend/app/ml/critical_values.py` (loader/validator).

**Table metadata:**

```json
{
  "table_version": "local-critical-v1",
  "status": "draft",
  "jurisdiction": "IN-NABL",
  "source": "Derived from ONTOLOGY_CATALOG and legacy risk_service; lab approval required",
  "approved_by": null,
  "approved_at": null,
  "boundary": "inclusive",
  "entries": {}
}
```

**Entry shape (example):**

```json
{
  "Serum Potassium": {
    "canonical_name": "Serum Potassium",
    "unit": "mEq/L",
    "critical_low": 2.8,
    "critical_high": 6.2,
    "alert_on": ["low", "high"],
    "score_floor_low": 90.0,
    "score_floor_high": 95.0,
    "message_low": "Critical hypokalemia",
    "message_high": "Critical hyperkalemia"
  }
}
```

**Initial entries (derived from current NER/risk behavior, not invented):**

| Analyte | Canonical unit | Low | High | Alert-producing in v1 | Score floors |
|---|---|---:|---:|---|---|
| Hemoglobin | g/dL | 7.0 | 20.0 | low only | low 85 |
| WBC Count | 10^9/L | 2.0 | 30.0 | no (flag only) | — |
| Platelet Count | 10^9/L | 50.0 | 1000.0 | low only | low 88 |
| Fasting Blood Sugar | mg/dL | 50.0 | 300.0 | low + high | low 92, high 88; triage ≥126 → 60 |
| Post Prandial Glucose | mg/dL | 60.0 | 350.0 | no | — |
| HbA1c | % | 3.0 | 12.0 | no | — |
| Serum Creatinine | mg/dL | 0.3 | 4.0 | high only | high 90; triage ≥2.0 → 65 |
| Blood Urea Nitrogen | mg/dL | 3.0 | 80.0 | no | — |
| Total Cholesterol | mg/dL | 70.0 | 400.0 | no | — |
| LDL Cholesterol | mg/dL | 20.0 | 220.0 | no | — |
| HDL Cholesterol | mg/dL | 15.0 | 120.0 | no | — |
| Serum Potassium | mEq/L | 2.8 | 6.2 | low + high | low 90, high 95 |
| Hematocrit | % | 20.0 | 60.0 | no | — |
| ALT (NER key `SGPT`) | U/L | 5.0 | 500.0 | no | — |
| AST (NER key `SGOT`) | U/L | 5.0 | 500.0 | no | — |
| Serum Bilirubin | mg/dL | 0.1 | 15.0 | no | — |
| Parasite Index | % | 0.0 | 5.0 | no; candidate for urgent triage after clinical review | — |

- Qualitative NS1, dengue IgM/IgG, and malaria results are excluded from the numeric panic
  table. Positive results remain disease-head inputs and entity flags.
- Do not add sodium, calcium, magnesium, phosphate, lactate, troponin, or ABG thresholds in v1;
  they are not in the current NER table. Add them only with a cited source and lab approval.
- `alert_on` is deliberately limited to the five analytes that produced `CriticalAlert` rows in
  the old service. The other entries preserve NER `CRITICAL_*` entity flags without creating an
  alert storm. Expanding `alert_on` is a clinical governance change, not a code change.
- Boundaries are inclusive: a value exactly at a critical threshold is critical. This fixes the
  old NER/risk disagreement.

**Units:**

- Reuse `features/schema.py::canonical_name` and `features/units.py::convert/is_known_unit`.
- Extend `units.CONVERSIONS` with identity/known-unit entries needed by the table (for example
  `Serum Potassium`: mEq/L and mmol/L; `Post Prandial Glucose`: mg/dL and mmol/L; ALT/AST U/L;
  BUN mg/dL; Parasite Index %). Keep the conversion manifest in sync.
- A missing unit or an unknown unit is `not_evaluated` for critical rules. Never compare a raw
  value to a canonical threshold. Never guess a unit from magnitude.
- NER reference-range flags use converted canonical values and converted reference bounds, or
  are marked `UNVERIFIED_UNIT`.

### 4.3 Rule engine contract

Create `backend/app/ml/rule_triage.py`.

```python
def evaluate(entities: list[dict], table: dict, *, core_panel: tuple[str, ...]) -> dict:
    """Pure deterministic evaluation. No model, no imputation, no I/O beyond the table."""
```

**Output:**

```json
{
  "schema_version": "1.0",
  "method": "deterministic-critical-rules",
  "table_version": "local-critical-v1",
  "table_status": "approved",
  "status": "critical | no_critical_detected | partial | no_data | table_unapproved | error",
  "rule_score": 95.0,
  "triage_index": 95.0,
  "triggers": [{"rule_id": "potassium_high", "message": "...", "score_floor": 95.0}],
  "flags": [{"parameter": "Serum Potassium", "flag": "CRITICAL_HIGH", "value": 6.4,
             "unit": "mEq/L", "canonical_value": 6.4, "canonical_unit": "mEq/L"}],
  "critical_alerts": [{"rule_id": "potassium_high", "parameter": "Serum Potassium",
                       "severity": "CRITICAL", "message": "...", "details": {}}],
  "coverage": {
    "core_panel": ["Serum Potassium", "Fasting Blood Sugar", "Serum Creatinine",
                   "Hemoglobin", "Platelet Count"],
    "evaluated": ["Serum Potassium"],
    "missing": ["Fasting Blood Sugar", "Serum Creatinine", "Hemoglobin", "Platelet Count"],
    "unknown_unit": [],
    "complete": false
  },
  "abstained": false,
  "reason": null
}
```

**Scoring and status rules:**

- Start at 10 only when at least one rule input is present; with no inputs, `rule_score=None`.
- For each score-affecting hit: `rule_score = max(rule_score, score_floor)`; cap at 100.
- `triage_index = rule_score`. `composite_0_100` mirrors it for one compatibility release.
- `critical` if any `alert_on` rule fires, even if other core analytes are missing. The coverage
  warning is still returned.
- `no_critical_detected` only when every core-panel analyte was evaluated and no alert fired.
- `partial` when no alert fired but any core analyte is missing or has an unknown unit.
- `no_data` when no core analyte is present.
- `table_unapproved` when `status != "approved"`; suppress `critical_alerts` and never claim
  "no critical result". Entity flags may be shown as unapproved screening flags only.
- `error` on an engine failure; the pipeline falls back to NER-only flags, not synthetic scores.

**Coverage default:** the five alert-on analytes (potassium, fasting glucose, creatinine,
hemoglobin, platelets). This is configurable via `RISK_CORE_PANEL`; it is not the 17-row table.

### 4.4 Composition contract (extend `app/ml/rollup.py`)

Add `compose_overall(rule_result, model_rollup, models, policy)` to the existing module.

**Inputs:** `rule_result` from §4.3; `model_rollup` from the existing `rollup(models)`;
per-head activation policy from the validation gate.

**Truth table:**

| Rule status | Model rollup | Overall status | `risk_tier` compatibility |
|---|---|---|---|
| `critical` | any | `critical` | `Critical` |
| `no_critical_detected` | `urgent` | `urgent` | `High` |
| `no_critical_detected` | `soon` | `soon` | `Moderate` |
| `no_critical_detected` | `routine` | `routine` | `Low` |
| `no_critical_detected` | `None` | `partial` (models missing) | `Unknown` |
| `partial` | `urgent` | `urgent` + coverage warning | `High` |
| `partial` | `soon` | `soon` + coverage warning | `Moderate` |
| `partial` | `routine` or `None` | `partial` | `Unknown` |
| `no_data` / `table_unapproved` / `error` | `urgent` or `soon` | model level + rule warning | `High` / `Moderate` |
| `no_data` / `table_unapproved` / `error` | `routine` or `None` | `abstained` | `Unknown` |

Additional rules:

- `critical` is above `urgent` and is only produced by the rule channel.
- `overall` carries `drivers` (rule IDs and model keys), `rule_status`, `model_rollup`,
  `coverage`, `abstained`, `reasons`, `method`, and `schema_version`.
- A head with `policy.advisory_only=true` is excluded from the level roll-up and listed under
  `advisory_models`.
- A head with `policy.max_level` is capped at that level (for example `soon`).
- `triage_index` never includes model output. `risk_tier` is a compatibility label derived from
  the overall status, not from a blended number.

### 4.5 Per-head activation matrix

| Head | Type / evidence | Synthetic evidence | Local calibration path | Default activation |
|---|---|---|---|---|
| `ckd_stage` | CKD-EPI 2021 + KDIGO 2012 | N/A (guideline) | Not applicable | Active, with single-panel/chronicity note |
| `ckd_kfre` | Tangri 2011, coefficients verified | N/A | Not applicable | Active only when `eGFR < 60 or ACR >= 30`; otherwise `not_applicable`, not `low` |
| `ascvd` | PCE 2013 coefficients unverified | N/A | N/A | Disabled (`pce_unverified`) |
| `anemia` | NHANES XGBoost | Manifest required | Platt + local threshold | Shadow until validation + local map |
| `diabetes` | NHANES XGBoost; label is a published rule | Manifest required | Platt + local threshold | Shadow until validation + local map; `max_level=soon`, corroboration not diagnosis |
| `nafld` | NHANES XGBoost | Manifest required | Platt + local threshold | Shadow until validation + local map; `max_level=soon` |
| `dyslipidemia` | NHANES XGBoost | Manifest required | Platt + local threshold | Shadow until validation + local map; `max_level=soon` |
| `thyroid_nhanes` | NHANES XGBoost; test PPV ≈ 0.075 at ≈2.5% prevalence | Manifest required | Platt + local threshold | `advisory_only=true`; cannot drive urgent; reconsider only after local validation |
| `dengue` | Legacy real-cohort ensemble, `synthetic_rows_in_training: 0` | Present in `dengue_model_info.json` | Local validation; Platt alone does not change WHO grade | Shadow until runtime training is removed, strict inputs pass, and local validation completes |
| `malaria` | Legacy real-cohort report, but code has synthetic fallback | **Missing explicit zero-synthetic manifest** | Local validation | **Disabled** until retrained/exported with fallback removed and manifest written |
| `thyroid_uci` | 215-row legacy benchmark | N/A | N/A | Never registered |

`shadow` means the head may run only after the validation gate proves zero synthetic rows; its
output is logged for evaluation and is not shown as a clinical result or included in the roll-up.
`advisory` output is visible with an explicit "not locally calibrated / not for clinical action"
label. Only `active` heads contribute to `overall`.

### 4.6 Validation gate

Create `backend/app/ml/validation.py`.

For learned lab heads, require `model_card.json` to contain:

- `schema_version`, `task`, `version`, `display_name`, `intended_use`, `limitations`,
  `activation_policy` (`advisory_only`, `max_level`, `requires_local_calibration`).
- `training`: `data_source`, `manifest_sha256`, `synthetic_rows_in_training: 0`,
  `synthetic_rows_in_validation: 0`, `synthetic_rows_in_test: 0`, `participant_key`, `cycles`.
- `validation`: `n`, `positives`, `negatives`, `roc_auc`, `pr_auc`, `sensitivity`,
  `specificity`, `ppv`, `npv`, `brier`, `ece`, `calibration` (slope/intercept), `threshold`,
  `bootstrap_ci_95`, `evaluated_at`.
- `acceptance`: per-head minimum sample/event counts and performance criteria, plus the named
  reviewer/approval. A card without an acceptance block is not activation-eligible.
- `artifacts.model_sha256` matching the actual `model.joblib`; a mismatch disables the head.
- `triage_map` and `feature_schema_sha256`.

For calculators: `method="guideline"` and equation verification. `ascvd` is disabled while
`pce_10yr` is false.

For legacy heads: `model_info` must include the zero-synthetic manifest, feature list, data
source, cohorts, and validation report. A `data_source` string alone is not proof.

Behavior:

- Built-in registrations pass `validation_required=True`; test-only registrations default false.
- A validation failure returns a `disabled` block with `reason` and `remediation`, and is visible
  in `/ml/metadata`. It never falls back to a rule or a different model.
- `warm_all()` reports the failure without raising.
- `activation_policy` is enforced by `rollup.compose_overall`, not by convention.

### 4.7 Local-cohort calibration

**Status vocabulary:** `local_recalibrated`, `national_only`, `not_applicable`, `invalid_map`,
`required_missing`.

- `recalibration.load` must reject non-finite slope/intercept, `slope <= 0`, threshold outside
  `[0,1]`, unknown method, and (in `required` mode) missing `fitted_on` provenance.
- In `advisory` mode a malformed map degrades to identity with a visible `invalid_map` status.
  In `required` mode a malformed/missing map disables the head; it must not silently use the
  US prior.
- `training/recalibrate.py` must:
  - require a sidecar cohort manifest: `cohort_id`, `source`, `label_definition`,
    `synthetic_rows: 0`, `consent/ethics`, `collected_at`, `feature_schema_sha256`;
  - reject a CSV/manifest mismatch or any synthetic marker;
  - produce cross-fitted or held-out predictions for the before/after table, then fit the final
    map on all eligible rows;
  - require configurable minimums (default: 200 scored rows, 50 positives, 50 negatives, and
    at least 10 events per fitted parameter) before writing a `required` map;
  - record `evaluation: "cross_fitted"`, fold/group counts, threshold policy, `n`, positives,
    prevalence, cohort ID, date, and code version in `fitted_on`;
  - never write patient identifiers into `recalibration.json`;
  - report AUROC as unchanged by construction; report Brier/ECE/calibration slope, sensitivity,
    specificity, PPV/NPV at the local threshold, with prevalence;
  - leave `model.joblib` untouched.
- For legacy grade-based heads, Platt calibration of a probability does not change the WHO
  grade. `local_recalibrated` requires a local validation study and, if needed, a versioned
  triage-map/threshold change. Until then they remain `national_only`.

### 4.8 Persistence and API contract

New `risk_assessments` fields (additive migration):

- `risk_method` (`deterministic-rules+validated-heads` or `synthetic-xgboost-retired`)
- `risk_version`, `rule_table_version`, `triage_index`, `overall_status`, `abstained`,
  `abstention_reason`, `calibration_status`, `rule_details` JSON, `model_rollup` JSON
- `xgb_score`, `rule_score`, `composite_0_100` become nullable.
- `critical_alerts.details` JSON for rule ID, value, unit, canonical value, table version.

New rows: `xgb_score=NULL`, `composite_0_100=triage_index`, `overall_status` from §4.4,
`risk_method='deterministic-rules+validated-heads'`.

Old rows: `risk_method='synthetic-xgboost-retired'`, `calibration_status='synthetic_retired'`;
their numbers are never presented as current clinical results.

`RiskAssessmentDetail` adds `triage_index`, `overall_status`, `abstained`,
`abstention_reason`, `calibration_status`, `rule_table_version`, `rule_details`,
`model_rollup`; `xgb_score` is deprecated and nullable.

### 4.9 Pipeline contract

`backend/app/services/pipeline_worker.py`:

1. NER extracts entities; NER flags come from the same critical table and unit conversion.
2. `rule_result = risk_service.assess(entities)` (new method; `calculate_hybrid_risk` remains a
   deprecated alias returning the new payload for one release).
3. `disease_ml = disease_ml_service.run_inference(...)`.
4. `overall = rollup.compose_overall(rule_result, disease_ml["rollup"],
   disease_ml["models"], policy)`.
5. Persist `RiskAssessment` with the new fields, `CriticalAlert` rows only from
   `rule_result.critical_alerts`, and no new `SHAPExplanation` rows. Per-head SHAP stays inside
   the disease-ML envelope.
6. Store `overall` and the disease envelope in `gemini_insights` and the new JSON columns.
7. Pass Gemini `overall_status`, rule triggers, abstention/coverage, and calibration status;
   do not pass composite/XGBoost scores.
8. Audit `INFERENCE` with method/version/table version/critical count/abstention, not a
   synthetic score.

Failure behavior:

- Rule engine error: use NER-only critical flags, `rule_status=error`, `abstained=true`,
  pipeline `completed_with_warnings`. Never call a synthetic fallback.
- Disease-ML error: rules still work; model rollup is empty with an error reason; overall is
  `critical` if a rule fired, otherwise `partial`/`abstained`, never `routine`.
- Both fail: no reassuring tier, no fabricated score.

### 4.10 FHIR contract

`backend/app/services/fhir_service.py`:

- Remove `composite_score`/`xgb_score` from `DiagnosticReport.conclusion`.
- Emit `ra-rules` when the rule channel has an evaluable result, with method
  `deterministic-critical-rules`, table version, qualitative result, and `basis` pointing at the
  triggering Observations.
- Keep one `RiskAssessment` per scored head and `ra-overall` for the composition. `ra-overall`
  has `method.text="Composed triage (rules + model heads)"` and no `probabilityDecimal`.
- No `probabilityDecimal` for calculators, abstentions, or the rule channel.
- Old reports export with `synthetic-xgboost-retired` provenance.
- Update `tests/test_pipeline.py` FHIR fixtures and assertions accordingly.

### 4.11 Frontend contract

`frontend/src/App.tsx`:

- `tierColor`: `Unknown`/`Pending` is slate/amber, never green.
- Trend chart (`49-54`): plot `triage_index`, label "Rule index / 100 (not a probability)".
- Comparison cards (`116-119`): show overall status and rule index.
- Patient list (`726-762`), detail (`821-835`), doctor list (`1350-1382`): remove the XGBoost
  card; show overall status, rule index, rule triggers, critical alerts, model rollup,
  calibration status, and an abstention/coverage banner.
- `DiseaseModelCard.tsx`: add validation/calibration badges (`local_recalibrated`,
  `national_only`, `advisory_only`, `disabled`) and the reason.
- No current `xgb_score`, `XGBoost Score`, or `synthetic` label remains.

---

## 5. Implementation tasks (TDD order)

Each task starts with a failing test, then minimal code, then the listed verification. Keep
commits small; do not combine the safety-critical tasks.

### Task 0: Characterization fixtures and baseline

**Objective:** Pin current rule behavior before changing it.

**Files:**
- Create `tests/fixtures/risk_panels.json` (empty, normal core, critical K, critical Hb,
  boundary values, unit variants, lipid-only, qualitative-only).
- Create `tests/test_risk_characterization.py`.

**Tests:** Assert the exact old score floors for K/glucose/creatinine/Hb/platelets, the old
critical alert set, and the fact that missing inputs currently receive defaults (documented as
the behavior being removed). Do not assert the synthetic probability.

**Run:** `python -m pytest tests/test_risk_characterization.py -q`

### Task 1: Critical-value table and loader

**Files:**
- Create `backend/app/ml/data/critical_values.json`
- Create `backend/app/ml/critical_values.py`
- Create `backend/app/ml/data/manifests/critical_values_provenance.md`
- Create `tests/test_critical_values.py`

**Tests:** schema validation; duplicate/missing entries rejected; canonical units; aliases;
metadata required; `status=draft` loads but is not approved; boundary helper is inclusive;
unknown units are `not_evaluated`; every table entry has a source.

**Run:** `python -m pytest tests/test_critical_values.py -q`

### Task 2: Deterministic rule engine

**Files:**
- Create `backend/app/ml/rule_triage.py`
- Create `tests/test_risk_rules.py`

**Tests:** exact old score floors; base 10 only with input; cap 100; no default fill; empty →
`no_data`; missing core → `partial`; unknown unit → `partial`; critical with missing other core
→ `critical` + coverage warning; unapproved table suppresses alerts and never claims
`no_critical_detected`; qualitative positives do not create panic alerts.

**Run:** `python -m pytest tests/test_risk_rules.py -q`

### Task 3: NER consumes the same table and units

**Files:**
- Modify `backend/app/services/ner_service.py`
- Modify `backend/app/ml/features/units.py` and `features/schema.py` as needed
- Create `tests/test_ner_critical_consistency.py`
- Update `tests/test_pipeline.py::test_clinical_ner_and_terminology`

**Tests:** NER and rule engine agree for every table analyte at low/high/exact boundaries;
creatinine µmol/L and glucose mmol/L convert before flagging; unknown/missing units do not
produce a critical flag; qualitative positives remain non-panic; `ONTOLOGY_CATALOG` no longer
carries a second `critical_low`/`critical_high` source of truth.

**Run:** `python -m pytest tests/test_ner_critical_consistency.py tests/test_pipeline.py::test_clinical_ner_and_terminology -q`

### Task 4: Retire the synthetic risk service

**Files:**
- Rewrite `backend/app/services/risk_service.py` as a thin rule-engine facade
- Create `tests/test_no_synthetic_production.py`
- Update `tests/test_pipeline.py::test_hybrid_risk_scoring_and_shap` →
  `test_deterministic_risk_and_critical_alerts`

**Tests:** `risk_service` imports neither xgboost nor shap; instantiation does not call `fit`;
no `NORMAL_DEFAULTS`; `assess` returns rule result; `calculate_hybrid_risk` alias returns the
new payload; serving-path AST/lint finds no synthetic generator, `XGBClassifier.fit`, or
`np.random`; `xgb_score` is absent/None and `shap_explanations` is empty.

**Run:** `python -m pytest tests/test_no_synthetic_production.py tests/test_pipeline.py::test_deterministic_risk_and_critical_alerts -q`

### Task 5: Validation gate and model-card generation

**Files:**
- Create `backend/app/ml/validation.py`
- Modify `backend/app/ml/registry.py`, `backend/app/ml/disease_ml_service.py`,
  `backend/app/routers/ml.py`, `backend/app/ml/training/report.py`,
  `backend/app/ml/training/common.py`
- Regenerate/backfill `backend/app/ml/artifacts/*/v1.0/model_card.json` from existing
  `training_report.json` without retraining
- Create `tests/test_validation_gate.py`

**Tests:** missing card disables; synthetic count >0 disables; hash mismatch disables;
missing acceptance block disables; valid card loads; `ascvd` disabled with `pce_unverified`;
`thyroid_uci` stays unregistered; test-only registrations are exempt; `/ml/metadata` exposes
`validation_status`, `disabled_reason`, `activation_policy`, and `calibration_status`.

**Run:** `python -m pytest tests/test_validation_gate.py tests/test_ml_registry.py tests/test_ml_heads.py -q`

### Task 6: Legacy heads — load-only, no synthetic fallback, strict inputs

**Files:**
- Modify `backend/app/core/config.py` (`ML_ALLOW_RUNTIME_TRAINING=false`,
  `ML_HEAD_MODE=shadow`, `ML_CALIBRATION_MODE=required`)
- Modify `backend/app/ml/dengue_model.py`, `backend/app/ml/malaria_model.py`,
  `backend/app/ml/adapters.py`
- Modify `.env.example`
- Create `tests/test_legacy_head_safety.py`

**Tests:**
- Cache miss with `ML_ALLOW_RUNTIME_TRAINING=false` raises/returns disabled; `train()` is not
  called. Monkeypatch `train`/`fit`/`_synthetic_fallback` to raise.
- `malaria.train()` raises on data-load failure instead of synthesizing; a zero-synthetic
  manifest is required for activation.
- Dengue: full expert requires all 21 features, CBC expert all 19; a missing feature returns
  `insufficient_data` with the exact missing list and no `DENGUE_DEFAULTS` fill.
- Malaria: detection requires all 6 detection features; severity requires all 11; missing
  severity features produce `severity_status=insufficient_data`, not an imputed grade.
- Adapters convert units to the legacy per-cumm scale; unknown units abstain.
- Legacy `panic_alerts`/`clinical_flags` stay head-local and never create global
  `CriticalAlert` rows.

**Run:** `python -m pytest tests/test_legacy_head_safety.py tests/test_ml_registry.py tests/test_disease_ml_service.py -q`

### Task 7: Recalibration hardening and local-cohort protocol

**Files:**
- Modify `backend/app/ml/recalibration.py`, `backend/app/ml/training/recalibrate.py`
- Create `backend/app/ml/data/manifests/local_cohort_protocol.md`
- Update `tests/test_ml_recalibration.py`
- Create `tests/test_recalibrate_cohort_guard.py`

**Tests:** NaN/inf slope or intercept rejected; `slope<=0` rejected; threshold outside [0,1]
rejected; missing `fitted_on` rejected in `required` mode; malformed map disables in `required`
and degrades with visible `invalid_map` in `advisory`; CSV without a zero-synthetic manifest
cannot `--write`; cross-fitted before/after metrics are labelled; minimum event counts enforced;
no patient identifiers in output; model artifact hash unchanged.

**Run:** `python -m pytest tests/test_ml_recalibration.py tests/test_recalibrate_cohort_guard.py -q`

### Task 8: Composition and activation policy

**Files:**
- Modify `backend/app/ml/rollup.py`
- Create `tests/test_triage_composition.py`
- Update `tests/test_ml_rollup.py`

**Tests:** every row of the §4.4 truth table; `critical` outranks `urgent`; `partial` never
becomes `Low`; `advisory_only` heads are excluded from drivers; `max_level` caps a head;
`thyroid_nhanes` cannot drive urgent; KFRE outside its intended population returns
`not_applicable`; unknown status/level never leaks into the roll-up.

**Run:** `python -m pytest tests/test_triage_composition.py tests/test_ml_rollup.py -q`

### Task 9a: Database migration and models

**Files:**
- Create `backend/app/migrations/002_risk_assessment_provenance.sql`
- Create `backend/app/migrations/002_risk_assessment_provenance_sqlite.sql` (or a Python
  migration helper that handles SQLite's table rebuild)
- Modify `backend/app/models/entities.py`
- Create `tests/test_risk_migration.py`

**Tests:** columns exist; `xgb_score`/`rule_score`/`composite_0_100` are nullable; old rows are
backfilled `synthetic-xgboost-retired`; new rows use `xgb_score=NULL`; rollback leaves data
readable; `CriticalAlert.details` round-trips.

**Run:** `python -m pytest tests/test_risk_migration.py -q`

### Task 9b: Pipeline, API, Gemini, and audit

**Files:**
- Modify `backend/app/services/pipeline_worker.py`, `backend/app/services/risk_service.py`,
  `backend/app/schemas/schemas.py`, `backend/app/routers/reports.py`,
  `backend/app/routers/clinical.py`, `backend/app/services/gemini_service.py`
- Update `tests/test_phi_compliance.py:231-239` to patch `assess` and return the new payload
- Update `tests/test_api_routers.py`

**Tests:** pipeline persists new fields; no new SHAP rows; critical alerts come only from the
rule engine; rule-engine failure yields `abstained=true` and NER-only flags; model failure does
not produce `routine`; Gemini receives no composite/XGBoost; audit details carry method/version.

**Run:** `python -m pytest tests/test_pipeline.py tests/test_phi_compliance.py tests/test_api_routers.py -q`

### Task 9c: FHIR export

**Files:**
- Modify `backend/app/services/fhir_service.py`, `backend/app/routers/reports.py`
- Update `tests/test_pipeline.py` FHIR tests

**Tests:** no composite/XGBoost in `DiagnosticReport.conclusion`; `ra-rules` appears when the
rule channel is evaluable; `ra-overall` has no probability; calculators have no
`probabilityDecimal`; old reports are labeled retired; `hasMember` references `ra-overall`.

**Run:** `python -m pytest tests/test_pipeline.py -q -k fhir`

### Task 10: Frontend

**Files:**
- Modify `frontend/src/App.tsx`, `frontend/src/components/DiseaseModelCard.tsx`
- Add/extend frontend tests if the project has them

**Tests:** Unknown tier is not green; no XGBoost/composite label; abstention banner renders;
calibration/disabled badges render; rule index is labeled "not a probability"; trend and
comparison views use `triage_index`.

**Run:** `npm run test` and `npm run build`

### Task 11: Documentation and governance pack

**Files:**
- Add `docs/16-risk-triage.md` and `backend/app/ml/artifacts/rules/v1/model_card.md`
- Update `docs/02-backend-core.md`, `03-data-models.md`, `04-api-reference.md`,
  `05-report-pipeline.md`, `06-clinical-services.md`, `10-disease-service.md`,
  `12-security-compliance.md`, `14-deployment.md`, `15-getting-started.md`,
  `README.md`, `DOCUMENTATION.md`, and `docs/paper/*` where they describe the current system
- Update `.env.example`

**Checks:** `grep -ri "synthetic"` results are classified as historical, test-only, or current;
no current doc says the risk service trains at startup; rule-engine card includes intended use,
thresholds, boundary policy, coverage, abstention, approval metadata, and change control.

### Task 12: Rollout, monitoring, and rollback drill

**Files:**
- Add `docs/17-risk-rollout-runbook.md`
- Add metrics/logging in `pipeline_worker.py`, `rule_triage.py`, `validation.py`, and
  `recalibration.py`

**Checks:** dashboards/alerts for rule-engine errors, unknown-unit rate, critical-alert rate,
abstention rate, disabled heads, calibration status, and p95 latency. Rollback drill proves
`ML_HEAD_MODE=shadow` and `ML_ENABLED_MODELS=ckd_stage,ckd_kfre` work without the synthetic
build.

---

## 6. Release gates

| Gate | Required evidence | If it fails |
|---|---|---|
| G0 — No synthetic production | Serving-path lint/AST; import/startup test; runtime-training test; zero-synthetic manifests | Do not release |
| G1 — Rules are safe | Table approval metadata; boundary/unit tests; NER agreement; coverage tests; alert-on list approved | Rules-only UI may show `partial`; critical alerts stay disabled if table unapproved |
| G2 — Heads are valid | Validation gate passes; intended-use/acceptance sign-off; activation matrix enforced | Head stays shadow/disabled |
| G3 — Calibration is honest | Cross-fitted local report; `recalibration.json` provenance; no synthetic rows; legacy local validation | `ML_HEAD_MODE=shadow`; only rules/calculators active |
| G4 — Integration is honest | Migration/backfill test; API/FHIR tests; UI shows no synthetic score; Unknown is not green | Do not release |
| G5 — Operations ready | Monitoring, alert-ack audit, rollback drill, named owner | Do not enable active heads |

**Rollback target is never the old synthetic hybrid.** It is the rules-only/calculators build
with `ML_HEAD_MODE=shadow` or `ML_ENABLED_MODELS=ckd_stage,ckd_kfre`.

---

## 7. Risks and tradeoffs

- **Over-abstention:** strict legacy inputs and core coverage will reduce scored reports.
  Mitigation: show exactly what is missing; tune the core panel with lab input; never default
  to normal.
- **Alert fatigue:** expanding `alert_on` beyond the old five analytes would create new alerts
  without evidence. Mitigation: flag-only entries and a governance change process.
- **Local cohort size/shift:** a small or single-site cohort can produce a fragile map.
  Mitigation: minimum events, grouped/cross-fitted metrics, `advisory` fallback, and a
  multi-site sensitivity analysis before `required`.
- **Legacy model behavior changes:** strict inputs and unit conversion may change dengue/malaria
  outputs. Mitigation: characterization fixtures, side-by-side offline comparison on real
  cohorts, and shadow mode before activation.
- **Compatibility:** keeping `composite_0_100` for one release preserves confusing semantics.
  Mitigation: it mirrors the rule-only index, is labeled "not a probability", and has a removal
  date.
- **Regulatory overclaim:** the table is a local default, not a universal CLIA/NABL list.
  Mitigation: approval metadata, provenance, and a release blocker until lab sign-off.
- **Unknown units:** refusing to evaluate them may miss a true critical result. Mitigation:
  surface `UNVERIFIED_UNIT` prominently and route to manual review; never guess.

---

## 8. Decisions (blocking-free)

1. **Table source:** derive v1 from current NER/risk thresholds; do not invent new analytes.
   Alert-on is the old five-analyte set; other critical thresholds are flags only until the lab
   approves expansion.
2. **Boundaries:** inclusive at the threshold. NER and rules share the table and unit path.
3. **Coverage:** the default core panel is the five alert-on analytes, configurable by the lab.
   `partial` is common and is not an error; it is never displayed as `Low`.
4. **Rule score:** preserve base 10 and the old `max()` floors exactly. `triage_index =
   rule_score`; `composite_0_100` mirrors it for one release; `xgb_score=NULL` for new rows.
5. **Overall status:** use the §4.4 truth table. `risk_tier` maps critical→Critical,
   urgent→High, soon→Moderate, routine→Low, partial/abstained→Unknown.
6. **Head activation:** `ML_HEAD_MODE=shadow` by default. A head becomes active only after the
   validation gate and local calibration/validation. `advisory` output is explicitly
   non-clinical and never drives the roll-up.
7. **Legacy heads:** runtime training is off; strict complete inputs; no synthetic fallback.
   Dengue may enter shadow after its zero-synthetic manifest and strict-input tests pass.
   Malaria is disabled until its fallback is removed and a zero-synthetic manifest is written.
8. **Calibration:** launch rules/calculators first. `required` mode is mandatory for active
   probability heads; `advisory` is the honest state when no local cohort exists. New heads
   cannot bypass this.
9. **Weak/special heads:** `thyroid_nhanes` is advisory-only and cannot drive urgent;
   diabetes/NAFLD/dyslipidemia are capped at `soon`; KFRE returns `not_applicable` outside its
   intended CKD population; ASCVD stays disabled.
10. **Local cohort:** none exists in the repo. Task 7 is a collection/calibration protocol, not
    a claim that calibration is done. Consent/ethics, minimization, patient-clustered splits,
    label audit, and zero-synthetic manifests are mandatory.
11. **Compatibility:** keep `composite_0_100` for one additive release, then remove it in the
    next API major. Old rows keep `synthetic-xgboost-retired` provenance.
12. **Rollback:** rules-only/calculators, never the synthetic hybrid.

---

## 9. Definition of done

- `pytest -q` passes in the project's Python 3.13 environment; `npm run test` and
  `npm run build` pass.
- Importing the app does not train; `ML_ALLOW_RUNTIME_TRAINING=false` is the default; a cache
  miss disables the head rather than training.
- Serving-path lint/AST finds no synthetic generator, `XGBClassifier.fit`, or `NORMAL_DEFAULTS`;
  malaria has no synthetic fallback.
- Critical table has one source of truth, canonical units, inclusive boundaries, and approval
  metadata; NER and rules agree; unknown/missing units are `not_evaluated`.
- Rule score matches the old floors exactly; empty/missing panels do not produce `Low`.
- Validation gate disables missing/malformed/synthetic cards and hash mismatches; ASCVD is
  disabled; `thyroid_uci` is unregistered; activation policy is enforced in the roll-up.
- Recalibration rejects invalid maps and synthetic manifests; cross-fitted metrics are reported;
  active probability heads have local maps or remain shadow.
- Migration/backfill is verified on PostgreSQL and SQLite test paths; old rows are labeled
  retired; new rows have `xgb_score=NULL`.
- API/FHIR/UI show method/version/abstention/calibration; no current synthetic score; Unknown
  is not green; no blended probability is exported.
- Rule-engine card and critical-value governance pack exist; lab approval is recorded or
  critical alerting remains disabled.
- Monitoring and rollback drill pass; the rollback target is rules-only/calculators.

---

## 10. Key files likely to change

- `backend/app/ml/critical_values.py`, `backend/app/ml/rule_triage.py`,
  `backend/app/ml/validation.py`, `backend/app/ml/rollup.py`,
  `backend/app/ml/recalibration.py`, `backend/app/ml/registry.py`,
  `backend/app/ml/adapters.py`, `backend/app/ml/dengue_model.py`,
  `backend/app/ml/malaria_model.py`, `backend/app/ml/lab_head.py`,
  `backend/app/ml/training/report.py`, `backend/app/ml/training/recalibrate.py`,
  `backend/app/ml/features/units.py`, `backend/app/ml/features/schema.py`
- `backend/app/services/risk_service.py`, `ner_service.py`, `pipeline_worker.py`,
  `fhir_service.py`, `gemini_service.py`
- `backend/app/models/entities.py`, `backend/app/schemas/schemas.py`,
  `backend/app/routers/reports.py`, `backend/app/routers/clinical.py`,
  `backend/app/routers/ml.py`, `backend/app/core/config.py`
- `backend/app/migrations/002_risk_assessment_provenance*.sql`
- `frontend/src/App.tsx`, `frontend/src/components/DiseaseModelCard.tsx`
- `tests/` (new rule/validation/composition/migration/legacy-safety tests plus updates to
  `test_pipeline.py`, `test_phi_compliance.py`, `test_api_routers.py`,
  `test_ml_recalibration.py`, `test_ml_registry.py`, `test_ml_rollup.py`)
- `docs/`, `DOCUMENTATION.md`, `README.md`, `.env.example`
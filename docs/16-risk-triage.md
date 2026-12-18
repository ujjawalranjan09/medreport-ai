# Risk & Triage — deterministic rules + validated heads

Replaces the synthetic `RiskScoringService` XGBoost blend. Two channels,
never blended into one probability:

1. **Deterministic critical rules** (`app.ml.rule_triage`, table
   `app.ml.data.critical_values.json`): observed values only, canonical-unit
   comparison, inclusive boundaries. Statuses: `critical`,
   `no_critical_detected` (complete core panel only), `partial`, `no_data`,
   `table_unapproved`, `error`. The table ships **draft** — flags show,
   alerts stay suppressed until lab sign-off (`status`, `approved_by`,
   `approved_at`; see `data/manifests/critical_values_provenance.md`).
2. **Registry disease heads** (`app.ml.registry`): each gated by
   `app.ml.validation` (complete card, zero synthetic rows, held-out metrics,
   acceptance). Policies: `ckd_stage`/`ckd_kfre` active (guideline, KFRE
   `not_applicable` outside eGFR<60/ACR≥30), `thyroid_nhanes` advisory-only
   (cap `soon`), `diabetes`/`nafld`/`dyslipidemia`/`anemia`/`dengue` shadow,
   `malaria` disabled pending zero-synthetic manifest, `ascvd` disabled
   (PCE unverified), `thyroid_uci` unregistered.

Composition (`app.ml.rollup.compose_overall`): critical rules always win;
model `urgent`/`soon` raise a partial panel; an incomplete panel is
`partial`/`abstained`, never `Low`. `triage_index` stays rule-only.

Calibration: probability heads need a valid local `recalibration.json` in
`ML_CALIBRATION_MODE=required` (default) or they abstain — the US prior is
never silently labelled local. `advisory` mode degrades to identity with a
visible `invalid_map`/`national_only` status (`/ml/metadata`).

Runtime: `ML_ALLOW_RUNTIME_TRAINING=false` (default) — cache misses disable
dengue/malaria instead of training; the malaria synthetic fallback raises.

Rollback: set `ML_HEAD_MODE=shadow` + disable critical alerting via the
table status; never restore the synthetic hybrid. Legacy rows are labelled
`legacy/synthetic-xgboost-retired` at read time.

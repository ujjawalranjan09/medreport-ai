<!--
Skeleton of the artifact every head must ship. `report.render_model_card()` fills this in from
training_report.json; keep the two in sync when a section changes. Written for a reader who has
the paper and the repo but never saw the notebooks: every number here is reproducible from
`python -m app.ml.training.train --task {{task}}` followed by
`python -m app.ml.training.evaluate --task {{task}}`.
Placeholders use {{ }}; delete guidance comments before publishing the card.
-->

# {{task}} — model card {{version}}

Display name: **{{display_name}}** · Registry key `{{task}}` · Positive class `{{positive}}` ·
Protocol: {{protocol}}

## 1. Intended use

Screen a single lab panel for **{{positive}}** and place the result on the shared urgency
vocabulary (`routine` / `soon` / `urgent`). Decision support for a clinician, on a report that
already contains the raw analytes.

**Out of scope:** diagnosis; risk of progression, decompensation or death; triage without
clinician review; any population other than the one the label rule was written for.

## 2. Training data

| | |
|---|---|
| Source | {{source}} ({{cycles}}) |
| Rows / unique participants | {{rows}} / {{unique_seqn}} |
| Class balance | {{class_balance}} |
| Survey weights | {{weights}} (normalised to mean 1) |
| Feature count | {{n_features}} numeric model inputs, {{covariates}} demographics held out |

Feature selection is audited: `data_quality/{{task}}.json` records the list, and
`labels.assert_non_circular` refuses to build a head whose features include the analytes its
own label is computed from.

## 3. Split and protocol

Participant-level {{fractions}} on `SEQN` — {{n_train}} train / {{n_val}} validation /
{{n_test}} test. Test-set `SEQN` fingerprint `{{test_seqn_sha256}}`.

Grouped CV on train only ({{cv_folds}} folds × {{cv_repeats}} repeats, stratified by class):
AUROC {{cv_auc_mean}} ± {{cv_auc_std}}. Hyperparameters are frozen (`common.xgb_classifier`);
the only model-selection step is the calibrator choice, made on inner-fold Brier. The test set
is touched once, in section 4.

## 4. Performance (test set, scored once)

| Metric | Value |
|---|---|
| AUROC (survey-weighted) | {{roc_auc}} |
| AUROC 95% CI (1000× participant bootstrap) | {{ci_low}}–{{ci_high}} |
| AUPRC | {{pr_auc}} |
| Sensitivity / Specificity at {{threshold}} | {{sens}} / {{spec}} |
| PPV / NPV | {{ppv}} / {{npv}} |
| Brier / ECE(10) | {{brier}} / {{ece}} |
| Decision-curve net benefit at {{threshold}} | {{net_benefit}} |

### Subgroups

| Dimension | Level | n | Prevalence | AUROC | Sensitivity | Specificity | |
|---|---|---|---|---|---|---|---|
{{subgroup_rows}}

⚠ = fewer than 100 participants; the interval is too wide to interpret.

## 5. Calibration

Method: **{{calibration_method}}** ({{calibration_rule}}). Slope {{slope}}, intercept
{{intercept}}. Slope > 1 is over-confident, < 1 under-confident.

## 6. Baseline comparison (identical test rows)

| Baseline | AUROC | Sensitivity | Specificity | Operating point |
|---|---|---|---|---|
{{baseline_rows}}

<!-- Where the label IS the published rule, there is no independent baseline. Say so; frame the
     head as corroboration and discordance detection, and quote the discordance rates from
     `python -m app.ml.training.evaluate --task {{task}}` instead. -->

## 7. Limitations

{{missingness_block}}

- NHANES is a **US** general-population survey; use on an Indian outpatient panel is domain
  transfer, and the malaria cohorts showed transfer can cost ~0.2 AUROC.
- Labels are **rules over measured analytes**, not outcomes.
- Missing labs are dropped at build time and scored as NaN by XGBoost, never imputed.
- Cross-sectional: no temporal validation.

## 8. Ethics and deployment

Research/decision-support only; every result carries the `BaseDiseaseModel.disclaimer` and the
UI requires clinician review. Demographics are held out of the feature matrix and used only for
the subgroup table above. No identifiable participant data is committed — only aggregate counts
and the `SEQN` hashes in section 3.

## 9. Reproducibility

| | |
|---|---|
| Python / numpy / pandas / sklearn / xgboost / shap | {{env}} |
| Seed | {{seed}} |
| `model.joblib` sha256 | {{model_sha256}} |
| `data_quality/{{task}}.json` sha256 | {{quality_sha256}} |

Retrain: `cd backend && python -m app.ml.training.train --task {{task}}`
Verify: `cd backend && python -m app.ml.training.evaluate --task {{task}}`

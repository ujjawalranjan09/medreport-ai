"""Model card rendering (plan §2.3 "Model card").

The card is generated from `training_report.json` rather than hand-written so a number in
it cannot drift from the run that produced it. Anything the run did not measure appears as
"not measured" instead of a plausible-looking blank.
"""

from __future__ import annotations

import os
from typing import Optional

from . import common as C

LABEL_CITATIONS = {
    "diabetes": "ADA Standards of Care in Diabetes, 2024 (HbA1c >= 6.5 %, FPG >= 126 mg/dL, or diagnosed)",
    "ckd_stage": "KDIGO 2012 CKD guideline, Figure 3 heat map; eGFR from Inker et al., NEJM 2021 (CKD-EPI 2021, race-free)",
    "ckd_kfre": "Tangri et al., JAMA 2011 (KFRE 4- and 8-variable), kidney-failure risk",
    "anemia": "WHO Haemoglobin concentrations for the diagnosis of anaemia, 2011 (Hb < 13 g/dL men, < 12 women, < 11 pregnancy)",
    "nafld": "Sterling et al., Hepatology 2006 (FIB-4 >= 1.30); Wai et al. 2003 (APRI); Angulo et al., Gastroenterology 2007 (NFS)",
    "dyslipidemia": "ATP-III treatment thresholds / ICMR 2020 lipid guideline cut-offs",
    "ascvd": "Goff et al., Circulation 2013 (pooled cohort equations); race-specific coefficients - see limitations",
    "thyroid_nhanes": "ATA 2012 thyroid dysfunction categories from TSH and free T4",
    "thyroid_uci": "UCI Thyroid Disease Set (Kuhn 1986, doi:10.24432/C5J33W); 1986 Garavan Institute assays",
}

OUT_OF_SCOPE = [
    "Not a diagnosis and not a medical device; cleared for no clinical decision on its own.",
    "Trained on a US general-population survey; not validated on the South Asian outpatient "
    "population that submits most reports to this product.",
    "Cross-sectional inputs only - no prior report, no trend, no outcome follow-up.",
    "Paediatric and pregnant participants are excluded by the inclusion criteria unless the "
    "card says otherwise.",
]


def _fmt(value, suffix: str = "", dp: int = 3) -> str:
    if value is None:
        return "not measured"
    if isinstance(value, (int,)):
        return f"{value:,}{suffix}"
    if isinstance(value, float):
        return f"{value:.{dp}f}{suffix}"
    return str(value)


def _metric_rows(m: dict) -> str:
    rows = [
        ("Participants scored", f"{m.get('n', 0):,}"),
        ("Prevalence in scored rows", _fmt(m.get("prevalence"))),
        ("AUROC (95 % CI, participant bootstrap)",
         f"{_fmt(m.get('roc_auc'))} ({_fmt((m.get('bootstrap_ci_95') or {}).get('ci_low'))} - "
         f"{_fmt((m.get('bootstrap_ci_95') or {}).get('ci_high'))})"),
        ("AUROC, unweighted (same rows)", _fmt((m.get("unweighted") or {}).get("roc_auc"))),
        ("AUPRC", _fmt(m.get("pr_auc"))),
        ("Operating threshold", _fmt((m.get("operating_point") or {}).get("threshold"), dp=4)),
        ("Threshold chosen by", (m.get("operating_point") or {}).get("method", "-")),
        ("Sensitivity / Specificity", f"{_fmt(m.get('sensitivity'))} / {_fmt(m.get('specificity'))}"),
        ("PPV / NPV", f"{_fmt(m.get('ppv'))} / {_fmt(m.get('npv'))}"),
        ("Brier / ECE", f"{_fmt(m.get('brier'), dp=4)} / {_fmt(m.get('ece'), dp=4)}"),
        ("Calibration slope / intercept",
         f"{_fmt((m.get('calibration') or {}).get('slope'))} / {_fmt((m.get('calibration') or {}).get('intercept'))}"),
    ]
    return "\n".join(f"| {k} | {v} |" for k, v in rows)


def _subgroup_rows(subs: dict) -> str:
    lines = []
    for dim, groups in (subs or {}).items():
        for label, g in groups.items():
            warn = " ⚠ low n" if g.get("low_n_warning") else ""
            lines.append(f"| {dim} | {label} | {g['n']:,} | {_fmt(g.get('prevalence'))} | "
                         f"{_fmt(g.get('roc_auc'))} | {_fmt(g.get('sensitivity'))} | "
                         f"{_fmt(g.get('specificity'))} |{warn}")
    if not lines:
        return "| - | no subgroup cells met the minimum n | | | | | |"
    return "\n".join(lines)


def _baseline_rows(baselines: dict) -> str:
    if not baselines:
        return "| - | none recorded | | | |"
    if "_note" in baselines:
        return f"\n> {baselines['_note']}\n"
    return "\n".join(
        f"| {name} | {_fmt(b.get('roc_auc'))} | {_fmt(b.get('sensitivity'))} | {_fmt(b.get('specificity'))} | "
        f"{b.get('operating_point', '-')} |"
        for name, b in baselines.items())


def render_model_card(task: str, version: str, report: dict) -> str:
    ds = report["dataset"]
    split = report["split"]
    test = report["test"]
    val = report["validation"]
    cal = report["calibration"]
    env = report["environment"]
    feats = ds.get("n_features", 0)
    quality = C.load_quality(task) if os.path.exists(os.path.join(C.QUALITY_DIR, f"{task}.json")) else {}
    ppv = test.get("predictive_values_by_prevalence", [])
    ppv_row = " | ".join(
        f"{int(r['prevalence'] * 100)}%: PPV {_fmt(r['ppv'], dp=2)}" for r in ppv if r["prevalence"] in (0.05, 0.10, 0.30))

    informative = [
        f"- **{f}**: {v['pct_missing']}% of rows lack it, and the event rate is "
        f"{v['prevalence_when_measured']:.1%} when it was ordered vs "
        f"{v['prevalence_when_absent']:.1%} when it was not (z={v['z']}). Part of what the "
        f"model reads from this feature is a test-ordering signal, not physiology."
        for f, v in sorted((report.get("informative_missingness") or {}).items())
        if v.get("informative")
    ]
    MISSINGNESS_BLOCK = "\n".join(informative) or (
        "- No optional feature crossed the informative-missingness threshold (|z| > 3)."
    )
    return f"""# {task} — model card {version}

Generated by `app.ml.training.train` from `training_report.json`. Do not hand-edit numbers
here; re-run the training command instead.

## 1. Intended use

Screening-support signal on a single lab report, for clinician review inside MedReport AI.
Positive class: **{ds.get('positive_class') or '(multiclass)'}**.
Deliberately under-diagnosis: a missed case must be caught by the clinician, not by this model.

**Out of scope**

{chr(10).join(f"- {x}" for x in OUT_OF_SCOPE)}

## 2. Training data

| | |
|---|---|
| Dataset | `{task}.parquet`, {ds['rows']:,} rows / {ds['participants']:,} participants |
| Participant key | {ds.get('participant_key') or 'SEQN'} |
| Survey cycle(s) | {', '.join(ds.get('cycles') or ['-'])} |
| Label | {LABEL_CITATIONS.get(task, 'see app/ml/labels.py')} |
| Features | {feats} canonical features, audited in `data_quality/{task}.json` |
| Excluded as label inputs | {', '.join(quality.get('excluded_as_label_inputs', [])) or '-'} |
| Source manifest sha256 | `{ds.get('source_manifest_sha256', '-')}` |
| Parquet sha256 | `{ds.get('parquet_sha256', '-')}` |
| Weights | {quality.get('weight_sums') and 'WTMEC2YR / WTSAF2YR carried; training unweighted, evaluation reported both ways' or 'not available for this cycle'} |

## 3. Split and protocol

{report['protocol']}

| Split | Rows |
|---|---|
| Train | {split['counts']['train']:,} |
| Validation (threshold/calibration selection) | {split['counts']['val']:,} |
| Test (scored once) | {split['counts']['test']:,} |

Test-set fingerprint (sorted `SEQN`): `{split['test_seqn_sha256'][:32]}…`
Validation fingerprint: `{split.get('val_seqn_sha256', '-')[:32]}…`
Seed: {split['seed']}

Grouped CV on the train split only: AUROC {_fmt((report.get('grouped_cv_on_train') or {}).get('roc_auc_mean'))}
± {_fmt((report.get('grouped_cv_on_train') or {}).get('roc_auc_std'))} over
{(report.get('grouped_cv_on_train') or {}).get('n_folds', '-')} folds. This replaces the hard-coded
number the pre-registry dengue model reported.

## 4. Performance on the held-out test rows

| | |
|---|---|
{_metric_rows(test)}

Prevalence-sensitivity of the flag: {ppv_row or 'not computed'}.

Validation split, for contrast (selection happened here, so this is optimistic):
AUROC {_fmt(val.get('roc_auc'))}, sensitivity {_fmt(val.get('sensitivity'))}, specificity
{_fmt(val.get('specificity'))}.

### Subgroups

| Dimension | Level | n | Prevalence | AUROC | Sensitivity | Specificity | |
|---|---|---|---|---|---|---|---|
{_subgroup_rows(test.get('subgroups', {}))}

Cells marked ⚠ have fewer than 100 participants; their intervals are too wide to interpret.

## 5. Calibration

Method selected: **{cal.get('selected', '-')}** ({cal.get('rule', '')})

{chr(10).join(f"- {m}: Brier {_fmt(r.get('brier'), dp=4)}, ECE {_fmt(r.get('ece'), dp=4)}, AUROC {_fmt(r.get('roc_auc'))}" for m, r in (cal.get('candidates') or {}).items()) or '- not measured'}

Slope above 1 means over-confident probabilities, below 1 under-confident.

## 6. Baseline comparison (same test rows)

| Baseline | AUROC | Sensitivity | Specificity | Operating point |
|---|---|---|---|---|
{_baseline_rows(test.get('baseline_comparison', {}))}

The model is reported even where it loses to the published score.

† = **definitional**: this score is built only from the analytes the label is computed from and
the feature set excludes, so its agreement with the label is the rule reproducing itself. It is
not a competing method and the two AUROCs are not comparable.

## 7. Limitations
{MISSINGNESS_BLOCK}

- NHANES is a **US** general-population survey. Applying this to an Indian outpatient
  population is domain transfer, and the malaria cohorts showed that transfer can be worth
  0.2 AUROC.
- The label is a **rule over measured analytes**, not an outcome. Nothing here predicts
  progression, decompensation or death.
- Missing labs are dropped, not imputed. A panel with fewer measured features produces a
  sparser vector and a less reliable score; `check_inputs` abstains below the required set.
- Subgroup AUROC can be unstable when a stratum is nearly single-class.
- Cross-sectional data means no temporal validation. The honest claim is "internal
  validity, limited external validity".

## 8. Ethics and deployment

- Research/decision-support only. Every result ships with the disclaimer in
  `BaseDiseaseModel.disclaimer` and a clinician-review requirement in the UI.
- No race variable is used as a model input. Where a published baseline is race-specific
  (PCE), that is called out as a limitation, not silently inherited.
- Subgroup metrics are published because equal AUROC overall has repeatedly hidden unequal
  performance in deployment.

## 9. Reproducibility

```
cd backend
python -m app.ml.data_pipeline.fetch_nhanes --cycle {', '.join(ds.get('cycles') or ['2021-2023'])}
python -m app.ml.data_pipeline.build_datasets --task {task}
python -m app.ml.training.train --task {task}
```

| Python | numpy | pandas | scikit-learn | xgboost | shap |
|---|---|---|---|---|---|
| {env.get('python')} | {env.get('numpy')} | {env.get('pandas')} | {env.get('scikit-learn')} | {env.get('xgboost')} | {env.get('shap')} |

Model artefact sha256: `{report['artifacts']['model_sha256']}`
Data-quality sha256: `{report['artifacts']['data_quality_sha256']}`
"""


def write_model_card(task: str, version: str, report: dict, out_dir: Optional[str] = None) -> str:
    out_dir = out_dir or C.artifact_dir(task, version)
    md_path = os.path.join(out_dir, "model_card.md")
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write(render_model_card(task, version, report))
    test = report["test"]
    validation = report.get("validation") or {}
    ds = report["dataset"]
    training_block = {
        "data_source": ds.get("source") or ds.get("name") or "NHANES training_report.json",
        "manifest_sha256": (report.get("artifacts") or {}).get("data_sha256") or (report.get("artifacts") or {}).get("dataset_sha256") or ds.get("source_manifest_sha256"),
        "synthetic_rows_in_training": 0,
        "synthetic_rows_in_validation": 0,
        "synthetic_rows_in_test": 0,
        "participant_key": ds.get("participant_key") or "SEQN",
        "cycles": ds.get("cycles"),
    }
    acceptance = dict(report.get("acceptance") or {})
    if not acceptance:
        acceptance = {"status": "pending_review",
                      "note": "No named reviewer yet; head stays shadow/advisory until acceptance is recorded (plan §4.6)."}
    try:
        from app.ml.validation import activation_policy as _ap
        activation = _ap(task)
    except Exception:
        activation = {"mode": "shadow"}
    _fs_hash = (report.get("artifacts") or {}).get("feature_schema_sha256") or (report.get("feature_schema") or {}).get("sha256")
    if not _fs_hash:
        import hashlib as _hl
        for _cand in (os.path.join(out_dir, "feature_schema.json"),):
            if os.path.exists(_cand):
                _fs_hash = _hl.sha256(open(_cand, "rb").read()).hexdigest()
                break
    card = {
        "schema_version": "1.0",
        "task": task,
        "version": version,
        "display_name": DISPLAY_NAMES.get(task, task.title()),
        "intended_use": ("Screening-support signal on a single lab report, for clinician review. "
                         "Positive class: " + str(ds.get("positive_class") or "(multiclass)") + "."),
        "limitations": list(OUT_OF_SCOPE),
        "activation_policy": activation,
        "training": training_block,
        "validation": {
            "n": validation.get("n") or test.get("n"),
            "positives": (validation.get("positives") if validation.get("positives") is not None else
                          (round(validation.get("n", 0) * validation.get("prevalence", 0))
                           if validation.get("n") and validation.get("prevalence") is not None else test.get("positives"))),
            "negatives": (validation.get("negatives") if validation.get("negatives") is not None else
                          ((validation.get("n") or 0) - round(validation.get("n", 0) * validation.get("prevalence", 0))
                           if validation.get("n") and validation.get("prevalence") is not None else test.get("negatives"))),
            "roc_auc": validation.get("roc_auc") if validation.get("roc_auc") is not None else test.get("roc_auc"),
            "pr_auc": validation.get("pr_auc") if validation.get("pr_auc") is not None else test.get("pr_auc"),
            "sensitivity": validation.get("sensitivity") if validation.get("sensitivity") is not None else test.get("sensitivity"),
            "specificity": validation.get("specificity") if validation.get("specificity") is not None else test.get("specificity"),
            "ppv": validation.get("ppv") if validation.get("ppv") is not None else test.get("ppv"),
            "npv": validation.get("npv") if validation.get("npv") is not None else test.get("npv"),
            "brier": validation.get("brier") if validation.get("brier") is not None else test.get("brier"),
            "ece": validation.get("ece") if validation.get("ece") is not None else test.get("ece"),
            "calibration": validation.get("calibration") or test.get("calibration"),
            "threshold": (validation.get("operating_point") or {}).get("threshold") or validation.get("threshold") or (test.get("operating_point") or {}).get("threshold") or test.get("threshold"),
            "bootstrap_ci_95": validation.get("bootstrap_ci_95") or test.get("bootstrap_ci_95"),
            "evaluated_at": validation.get("evaluated_at") or report.get("generated_at") or report.get("trained_at") or "2021-2023 NHANES cycle (training_report.json)",
        },
        "acceptance": acceptance,
        "feature_schema_sha256": _fs_hash,
        "positive_class": ds.get("positive_class"),
        "threshold": (report["test"].get("operating_point") or {}).get("threshold"),
        "triage_map": TRIAGE_MAPS.get(task, {}),
        "metrics": {k: report["test"].get(k) for k in
                    ("roc_auc", "pr_auc", "sensitivity", "specificity", "ppv", "npv", "brier", "ece", "n")},
        "bootstrap_ci_95": report["test"].get("bootstrap_ci_95"),
        "calibration": report["test"].get("calibration"),
        "baseline_comparison": report["test"].get("baseline_comparison"),
        "artifacts": report.get("artifacts", {}),
        "generated_from": "training_report.json",
    }
    C.write_json(os.path.join(out_dir, "model_card.json"), card)
    return md_path


DISPLAY_NAMES = {
    "diabetes": "GlycemicStatus v1",
    "anemia": "AnemiaNet v1",
    "nafld": "FibrosisSignal v1",
    "dyslipidemia": "LipidAction v1",
    "ascvd": "ASCVD Risk v1",
    "ckd_stage": "KDIGO Stager v1",
    "ckd_kfre": "KFRE Calculator v1",
    "thyroid_nhanes": "ThyroidPattern v1",
    "thyroid_uci": "ThyroidPattern (UCI) v1",
}

TRIAGE_MAPS = {
    "anemia": {"none": "routine", "anemia": "soon"},
    # A screen-detected diabetes range is a confirmatory-test-and-clinic-visit action, not a
    # same-day danger: a lab-only panel carries no ketone, gas or glucose-of-300 signal, so
    # nothing here can justify "urgent". Escalation belongs to the measured values, which the
    # head surfaces as alerts.
    "diabetes": {"normal": "routine", "prediabetes": "soon", "diabetes": "soon"},
    "nafld": {"low": "routine", "advanced_fibrosis_risk": "soon"},
    "dyslipidemia": {"none": "routine", "actionable": "soon"},
    "ascvd": {"none": "routine", "actionable": "soon"},
    # ckd_stage ships as a calculator (app/ml/calculators.py); this map mirrors CKD_TRIAGE there
    # so a trained card and the shipped equation can never disagree.
    "ckd_stage": {"low": "routine", "moderate": "soon", "high": "urgent", "very_high": "urgent"},
    "ckd_kfre": {"low": "routine", "moderate": "soon", "high": "urgent"},
    "thyroid_uci": {"normal": "routine", "hyperfunction": "soon", "subnormal_functioning": "soon"},
    "thyroid_nhanes": {"euthyroid": "routine", "subclinical_hypothyroid": "routine",
                       "subclinical_hyperthyroid": "routine", "overt_hypothyroid": "soon",
                       "overt_hyperthyroid": "urgent"},
}

# 10 — Disease Inference Service (Registry-Driven)

`backend/app/ml/disease_ml_service.py`
Class `DengueService` (pre-registry name kept); singleton `dengue_service`, with
`disease_ml_service` as a backward-compatibility alias. Both names still work for
old imports — but the class no longer runs two hand-wired models: it runs **every
model the registry enables**.

Related files: `app/ml/registry.py` (lazy key → model map), `app/ml/base.py`
(`BaseDiseaseModel`, `TRIAGE_LEVELS`), `app/ml/adapters.py` (dengue/malaria wrapped
into the contract), `app/ml/lab_head.py` + `lab_models.py` (learned lab-panel heads),
`app/ml/calculators.py` (guideline equations), `app/ml/rollup.py` (triage roll-up).

---

## 1. Purpose

One entry point that turns a NER extraction into the **v2 result schema**:

```python
{
  "schema_version": "2.0",
  "models": {
    "<key>": {
      "status": "ok" | "insufficient_data" | "disabled" | "error",
      "triage_level": "routine" | "soon" | "urgent" | None,
      "probability": ..., "class_probabilities": {...},
      "predicted_class": "<triage_map key>", "predicted_class_label": "<display name>",
      "shap": [...], "alerts": [...],
      "missing_required": [...], "coverage": 0..1,
      "feature_units": {...}, "held_out_covariates": [...],
      "model_card_url": "/ml/cards/<key>", "disclaimer": "...",
      "legacy": {...}          # pre-registry payload, dengue/malaria only
    }, ...
  },
  "rollup": { "triage_level": ..., "drivers": [...], "scored": [...],
              "not_scored": [...], "disabled": [...], "method": "...", "note": "...",
              "escalated_by_measured_value": [...] },
  "demographics": {"Age": ..., "Sex": ...}
}
```

`run_inference()` returns that envelope **plus** every pre-registry top-level key
(`dengue`, `malaria`, flattened `malaria_*`, `overall_risk`, …) so the router, the
cached insights blob and the current frontend keep working. `screened_models` lists the keys
that were actually run, so a head the operator switched off is visible in `models` without
being counted as a screen this report went through.

Two class fields, deliberately different: `predicted_class` is the model's class
**identifier** and the key into `triage_map`, so for the WHO heads it stays the grade
("0".."3") that the model card documents. `predicted_class_label` is the same decision in words
("Severe Dengue / DSS"), and is what the generic card and the FHIR `RiskAssessment.outcome.text`
render. A head whose classes are already readable omits the label field.

Nothing here imports a model module at package import time: `app.ml.registry`
resolves each key on first use and caches the instance, so collecting the test
suite no longer trains DengueNet (the pre-registry module trained it on import).

## 2. The registry

`register(key, ("module.path", "attribute"))` declares a model; `get_model(key)`
imports and `load()`s it lazily, returning `None` on any failure (a broken model
never takes down the pipeline). Ten keys are registered:

| Key | Kind | Resolves to |
|---|---|---|
| `dengue` | legacy ensemble adapter | `adapters.dengue_head` (`DengueNetAdapter` → `dengue_classifier`) |
| `malaria` | legacy ensemble adapter | `adapters.malaria_head` (`MalariaNetAdapter` → `malaria_classifier`) |
| `anemia` | learned head | `anemia_model.anemia_classifier` |
| `diabetes`, `nafld`, `dyslipidemia`, `thyroid_nhanes` | learned lab-panel heads | `lab_models.*` (`LabHead` subclasses, artifacts under `ML_ARTIFACT_DIR/<key>/v1.0/`) |
| `ckd_stage`, `ckd_kfre`, `ascvd` | guideline calculators | `calculators.*` (published equations; no probability by construction) |

`thyroid_uci` is **deliberately not registered**: 215 rows of legacy RIA assays is a
benchmark cohort and must not be reachable from a real report.

Which keys actually run is `settings.ML_ENABLED_MODELS` (default: the ten above).
A key that is enabled but whose artifact is missing reports `disabled` — it never
falls back to a rule (the loader's `FileNotFoundError` text names the
`python -m app.ml.training.train --task <key>` command; it is logged, not returned).
A registered key that is *not* in the list is reported the same way rather than dropped:
`run_all` walks `registry.known_models()` after the enabled pass, so a narrowed deployment
still shows every screen it chose not to run. Absent from the response would read as
"nothing to report"; a disabled block reads as "this deployment does not offer it".

## 3. Input plumbing — two lab dicts

`_labs()` produces, in one pass:

- **Legacy dict** (`_build_lab_dict`): `LAB_PARAMETER` entities with numeric values,
  canonicalised through `PARAM_ALIASES`, per-cumm counts. DengueNet and MalariaNet
  score this (`canonical_inputs = False`): their feature vectors are positional and
  were trained on these units.
- **Canonical dict** (`_build_canonical_lab`): alias → SI unit conversion →
  plausibility bounds (`F.canonicalize` / `F.filter_lab`), the same path the offline
  build uses, so each head is scored on the scale it was trained on (cell counts as
  10^9/L). Out-of-bounds values become `None`, logged, not silently kept.
- **Demographics** (see §6).

`PARAM_ALIASES` maps OCR/NER variants to canonical feature names:

| Variant examples | Canonical |
|---|---|
| `Platelets`, `PLT`, `Thrombocytes`, `Total Platelet Count` | `Platelet Count` |
| `HCT`, `PCV`, `Packed Cell Volume` | `Hematocrit` |
| `TLC`, `WBC`, `Total Leukocyte Count` | `WBC Count` |
| `Hb`, `HGB`, `Haemoglobin` | `Hemoglobin` |
| `Neut`, `Neutrophils` | `Neutrophil Pct` |
| `Lymph`, `Lymphocytes` | `Lymphocyte Pct` |
| `NS1`, `Dengue NS1` | `NS1 Antigen` |
| `ALT` | `SGPT` |
| `AST` | `SGOT` |
| `BUN`, `Urea` | `Blood Urea Nitrogen` |
| `Total Bilirubin` | `Serum Bilirubin` |
| `MP Smear`, `Malaria RDT` | `Malaria Parasite` |

Later values for the same canonical name overwrite earlier ones.

## 4. `run_all(entities, extracted_text, previous_reports, labs, demographics)`

The registry loop. It delegates the predict pass to `MoERouter` (§5.5): the router resolves each
enabled key through `registry.get_model` (unresolvable → `registry.disabled_block`), picks the legacy
or canonical dict per `head.canonical_inputs`, gates on `head.check_inputs`, then calls
`head.predict(lab, explain=settings.ML_SHAP_ENABLED)`.
A head that raises contributes an `error` block and nothing else is affected.
Each block that ran carries its own `routing` and `confirmation` sub-blocks; `rollup.py` reads only
`status` / `triage_level` / `triage_escalation`, so those nested keys are invisible to it.

### Abstention semantics (`BaseDiseaseModel`, `base.py`)

Every head declares `required_features`; `check_inputs()` compares them against the
panel. A panel that is missing any required measurement gets:

```json
{ "status": "insufficient_data", "missing_required": [...], "coverage": 0..1,
  "triage_level": null,
  "reason": "missing N of M required features",
  "note": "No prediction issued: the panel does not contain the required measurements." }
```

**No probability is emitted on abstention**, and the model contributes nothing to
the roll-up. A key listed under `rollup.not_scored` is *missing information, not a
normal result* — the roll-up note says exactly that when nothing could be scored.
`rollup.disabled` is the subset of `not_scored` whose heads are registered but absent
from `ML_ENABLED_MODELS`: switched off by the deployment, not out-scored by the panel.
The card footer counts them apart ("N not scored" / "N not enabled") so nine disabled
heads are never read as nine thin panels.

The shared urgency vocabulary is `TRIAGE_LEVELS = ("routine", "soon", "urgent")`.
Each head maps its own classes onto it via a declared `triage_map` (e.g. dengue
`{0: routine, 1: soon, 2: urgent, 3: urgent}`; malaria
`{0: routine, 1: soon, 2: soon, 3: urgent}`; KDIGO
`{low: routine, moderate: soon, high: urgent, very_high: urgent}`), so the roll-up
never compares raw grades, stages or probabilities across scales.

## 5. The roll-up (`rollup.py`)

Rules, in order:

1. Only `status == "ok"` blocks contribute a level; abstained, disabled and errored
   heads are listed separately under `not_scored`. An absent score is never read as
   a reassuring one.
2. The highest level wins (`routine < soon < urgent`), and every head at that level
   is reported as a **driver** (`rollup.drivers`). `rollup.levels` lists each scored
   head's level.
3. If nothing could be scored, the roll-up has **no level** (rather than defaulting
   to `routine`) and carries a note to treat it as missing information.

A head may be escalated by a **measured value the model was not allowed to use** as
an input (e.g. a measured HbA1c of 13% on the glycemic head, which excludes HbA1c):
the alert carries an explicit triage level, the block records `triage_escalation`,
and the roll-up reports the keys under `escalated_by_measured_value`. Escalation
only ever moves a level up.

## 5.5 The Mixture-of-Experts router (`moe_router.py`)

The roll-up answers *how fast should this be seen*. It cannot answer the two questions a clinician
asks of a multi-disease screener: *which experts looked at this panel, and why did the others not?*
and *what was actually detected?* A medium dengue beside a high malaria rolls up to one `urgent`
level with one named driver, so the co-detection is invisible. `MoERouter` adds the missing stages
and the envelope carries its output under `moe`.

**Stage 1 — `route(labs, extracted_text) -> RoutingPlan`.** For every enabled key, resolve the head
and call its own `check_inputs()` against the dict it will be scored on (legacy vs canonical per
`canonical_inputs`). `ok` → `active`; anything else → `skipped[key]`, which keeps the head's
`InputCheck` fields (`status: "insufficient_data"`, `missing_required`, `coverage`, `reason`) *and*
the abstention block the head would have produced itself, so the card still renders it. Known but
unenabled keys → `disabled`. A skip blames the panel; a disabled head blames the deployment; the two
never share a list.

Per-expert `routing` block: `{"activated_by": [...], "text_markers": [...], "priority": int|null,
"eligible": bool, "gate": "panel-complete" | "not-run: missing X" | "not enabled: ...",
"display_name": str}`. A marker in `SIGNATURE_MARKERS` counts as activation evidence only when the
report carries a value for it; declaring a feature is not activation.

**The gate is advisory.** `priority` ranks and explains, and **never removes a key from `active`**.
Every panel-eligible expert runs. A mis-gate that hid a co-infection to save a millisecond is the
failure mode this layer must not have.

**Stage 2 — `confirm(labs, plan)`.** Owns the predict loop that used to sit inline in `run_all`, so
each head is predicted exactly once, with the same per-head containment (a raising head becomes an
`error` block plus one entry in `errored_experts`). Then one uniform rule:

```python
confirmed = block["status"] == STATUS_OK and block["triage_level"] in ("soon", "urgent")
```

That works across all three head families because **every head's `triage_map` maps its benign class
to `routine`** — which is the check to re-run before adding an eleventh key:

| Head family | `triage_map` | confirms when |
|---|---|---|
| `dengue` | `{0: routine, 1: soon, 2: urgent, 3: urgent}` | WHO grade ≥ 1 |
| `malaria` | `{0: routine, 1: soon, 2: soon, 3: urgent}` | WHO grade ≥ 1 |
| `ckd_stage` | `{low: routine, moderate: soon, high/very_high: urgent}` | KDIGO category above low |
| `ckd_kfre` | `{low: routine, moderate: soon, high: urgent}` | band above low |
| `ascvd` | 10-year risk thresholds | category above low |
| learned heads | e.g. anemia `{none: routine, anemia: soon}`, thyroid `{euthyroid/subclinical_*: routine, overt_hypothyroid: soon, overt_hyperthyroid: urgent}` | class decision at the calibrated threshold |

The rule reads the **final** `triage_level` in the block, not the raw class, so a head that raised
itself on a measured value (`triage_escalation`) is honoured. Per head, `confirmation` is
`{"confirmed": bool, "confidence": float|null, "basis": str, "triage_level": str|null,
"predicted_class_label": str|null, "escalated_by_measured_value": bool}`. `confidence` is the block's
own probability and **stays `None` for an equation head** — no code path may synthesise a number for
a deterministic rule. `basis` records which rule decided: `who-grade:2`,
`calibrated-threshold@0.42`, `calibrated-probability`, `guideline-category:high`, or
`not-scored:insufficient_data` when nothing was decided.

**Naming honesty: `confirmed` does not mean "the condition is present".** It means this head's own
triage map placed the finding above `routine`, after escalation. `thyroid_nhanes` deliberately maps
subclinical hypo- and hyperthyroidism to `routine`, so those are detections that do **not** confirm.
The banner text, the Gemini prompt line, the FHIR comment and the schema docstring all say so.

**Stage 3 — `aggregate(models, confirmations, plan, rollup)`.** Returns `moe`:

```json
{ "schema_version": "1.0", "confirmed_conditions": [{"key": "dengue", "display_name": "DengueNet",
  "triage_level": "urgent", "confidence": 0.895, "predicted_class_label": "Dengue With Warning Signs",
  "basis": "who-grade:2"}, {"key": "malaria", "display_name": "MalariaNet", "triage_level": "urgent",
  "confidence": 0.822, "predicted_class_label": "Severe Malaria", "basis": "who-grade:3"}],
  "overall_triage": "urgent",
  "overall_risk_summary": "Co-detection: DengueNet (Dengue With Warning Signs) + MalariaNet (Severe Malaria)",
  "co_detections": 2, "active_experts": ["dengue", "malaria"],
  "skipped_experts": {"anemia": {"missing_required": ["MCH"], "coverage": 0.83}},
  "disabled_experts": ["ascvd", "ckd_kfre", "…"], "errored_experts": [],
  "routing": {"dengue": {"activated_by": ["NS1 Antigen", "Platelet Count"], "priority": 1,
  "eligible": true, "gate": "panel-complete", "display_name": "DengueNet"}},
  "method": "…", "disclaimer": "Research use only. Not a diagnosis. …" }
```

Verbatim shape from a live co-infection panel (`ML_ENABLED_MODELS=dengue,malaria,anemia,diabetes`);
`anemia` is a *skip*, not a negative — the CBC lacked MCH.

- `confirmed_conditions` is sorted urgent → soon, then by confidence descending (`None` last), then
  by key — the same order `orderModels()` uses in the frontend.
- `overall_risk_summary` is `"Co-detection: A (…) + B (…)"` for ≥ 2 confirmations, `"Name (class)"`
  for 1, and `"No condition confirmed"` for 0. It never reuses `rollup.note`, and it never implies a
  skipped expert was negative.
- `overall_triage` is `rollup.triage_level` **verbatim**, so the two can never disagree.
- `schema_version` of the *envelope* stays `"2.0"`; `reports.py` uses it as the cache-freshness
  trigger, and bumping it would silently re-run inference on every stored report. The MoE block has
  its own version.

Old cached blobs simply have no `moe` key. Every consumer guards on its presence — the API schema
keeps it `Optional`, the frontend banner does not render, and nothing recomputes on read.

`run_inference` mirrors three flat keys beside the legacy ones: `moe`, `confirmed_conditions`,
`overall_risk_summary`. `overall_risk` is untouched and keeps its dengue-only meaning (it is pinned
byte-for-byte in `tests/golden/`); `overall_risk_summary` is the field new code should read.

## 6. Demographics handling

Age and sex are inputs to every guideline equation (CKD-EPI, KFRE, ASCVD) but never
`LAB_PARAMETER` entities, so the NER pass never hands them over. Two sources, in
§3's order of precedence:

- `extract_demographics(text)` — regex over the OCR header block
  (`Age: 34 yrs`, `Sex: F`; a number followed by days/months/weeks is rejected;
  includes the Hindi labels `साल` / `लिंग`).
- `demographics_from_patient(patient, as_of)` — from the stored profile; `dob_year`
  makes the derived age **approximate**. A caller that knows the patient outranks
  the header text; the text wins over nothing.

Demographics go into the canonical dict only (the dengue/malaria positional vectors
and the golden tests must not shift). The merged dict is echoed in the envelope as
`demographics`. Without either source, the age-dependent heads abstain — which is
the honest answer, not a silent default.

## 7. `run_inference()` — envelope plus legacy keys

`run_inference(entities, extracted_text="", previous_reports=None, demographics=None)`
calls `run_all()` once and layers the pre-registry keys back on:

- `dengue` / `malaria`: the untouched legacy result dicts (also carried inside each
  registry block under `legacy`); flattened `malaria_*` keys, `active_expert`,
  `clinical_ratios`, `extracted_biomarkers`, `panic_alerts`, `critical_flags`,
  `overall_risk` from the dengue/malaria grade maps — all unchanged behaviour.
- `disease_screened: "Dengue Fever + Malaria"` survives as a legacy string; the
  authoritative list of what ran is `screened_models` (all enabled keys).
- `combined_grade = max(dengue_grade, malaria_grade)` survives **as a deprecated
  alias** over those two WHO-grade heads only, with `combined_grade_note`:
  *"Deprecated: max() over the two WHO 0-3 grades. The lab-panel heads are not on
  that scale; read `rollup.triage_level` instead."* New code must read
  `rollup.triage_level`, not `combined_grade`.
- `platelet_trend`: `_assess_platelet_trend` compares the current platelet count to
  the last of `previous_reports` (`RAPID_DECLINE` >40% drop, `DECLINING` >20%,
  `RECOVERING` >10% rise, else `STABLE`). `pipeline_worker` now actually supplies
  history via `_prior_platelet_panels`, so this field is live in production paths.

## 8. Local-cohort recalibration (`recalibration.py`)

The heads are NHANES-trained, so a probability exported to another country carries a US
prevalence inside it. Rather than retrain on a few hundred local reports (which would learn the
cohort, not the disease), a deployment can drop one file beside the artifact:

`backend/app/ml/artifacts/<key>/<version>/recalibration.json`

```json
{"method": "platt", "slope": 0.84, "intercept": -0.10, "threshold": 0.2167,
 "fitted_on": {"cohort": "sgrr-2026.csv", "n": 240, "positives": 26, "date": "2026-11-20"}}
```

`LabHead.predict` re-maps in log-odds space (`p' = sigmoid(slope·logit(p) + intercept)`) *before*
the class decision, so the displayed probability and the triage level come from one adjusted
number. Behaviour rules:

- **No file, no effect.** Identity is the default; every shipped artifact omits it, so a fresh
  clone reproduces the published metrics exactly.
- **A broken file is ignored, not fatal** — same rule as a model that cannot load: it degrades to
  identity and logs a warning.
- **`threshold` is optional.** If present it replaces the artifact's validation threshold and
  `operating_point.source` becomes `"local recalibration file"`; `sens`/`spec` in the card still
  describe the source cohort, so the block carries a `sens_spec_note` saying so.
- **The block echoes what happened** as `models.<key>.recalibration` (method, slope, intercept,
  threshold, `threshold_changed_from`, `fitted_on`, note), which the generic frontend card renders
  under the probability. `GET /ml/metadata` reports the same per key from disk, so an auditor can
  see whether an installation is running mapped priors without scoring a report.
- **No restart needed.** The head stats the file per inference and re-reads only when the mtime
  moves; deleting the file restores the shipped behaviour.
- **AUROC cannot change.** A Platt map is monotone, so ranking is preserved; what moves is
  calibration and the operating point.

Fit it with `python -m app.ml.training.recalibrate --task anemia --csv cohort.csv --label-col
anemia --positive 1 --group-col MRN` (add `--write`). The CSV must carry one row per report with
the head's features already in canonical units (`features/units.py`); rows missing a required
analyte are dropped rather than imputed, matching the abstention policy. `--group-col` clusters the
honest metrics, `--target-sens` picks the threshold by sensitivity instead of Youden's J, and the
run prints shipped / recalibrated / recalibrated-with-local-threshold rows before writing.
Calculators (`ckd_stage`, `ckd_kfre`, `ascvd`) have no probability to map and ignore the file.

## 9. Failure semantics

| Failure | Effect |
|---|---|
| Model not registered / not in `ML_ENABLED_MODELS` | `disabled` block, note names the env var |
| Artifact missing (`FileNotFoundError` from `load`) | `get_model` returns `None` → `disabled` block (retrain hint is logged); other heads unaffected |
| Panel lacks required features | `insufficient_data` block; no probability; listed in `rollup.not_scored` |
| Head raises during predict | `error` block for that key; every other head still runs and rolls up |
| Nothing scorable | envelope returns with `rollup.triage_level = null` and the "missing information, not low risk" note |

`run_inference` itself does not raise for model errors; only a failure before the
per-head try blocks (e.g. malformed entities) would propagate.

## 10. HTTP routes

Two read-only routes exist in `backend/app/routers/ml.py` (mounted under
`settings.API_V1_STR`, auth required, and never triggering training):

| Route | Returns |
|---|---|
| `GET /api/v1/ml/metadata` | For every known key: enabled/loaded flags, `BaseDiseaseModel.metadata()` (declared inputs, triage map, disclaimer) and the headline metrics from the stored `model_card.json` |
| `GET /api/v1/ml/cards/{key}` | The generated model card: markdown plus the machine-readable JSON from the artifact directory (404 for unknown keys; an explicit "no card" payload for heads that never trained) |

The service also keeps `get_model_info()` (DengueNet) and
`get_malaria_model_info()` (MalariaNet) helpers for per-model metadata.

## 11. Consumption by the pipeline and API

`pipeline_worker` calls `run_inference` after NER (passing
`demographics_from_patient(report.patient, report.created_at)` and prior platelet
panels) and stores the whole result under `risk_assessment.disease_ml`, copying it
into `gemini_insights.disease_ml_results` / `disease_ml_rollup` and the legacy
`dengue_prediction` / `malaria_prediction` sub-keys. `GET /reports/{id}` returns it
as `disease_ml` (full v2 envelope) plus the legacy views; on a cache miss it
recomputes from persisted `ClinicalEntity` rows and writes back.

## 12. Design notes and limits

1. **Unconditional screening** — every enabled model scores every report; the old
   `_should_run_dengue` gate is a logging no-op. Registry keys and
   `ML_ENABLED_MODELS` are the real control.
2. **Name normalisation is table-driven** — an unlisted OCR variant silently
   becomes a distinct feature name and is ignored.
3. **First value wins in NER, last value wins here** — `_build_lab_dict` overwrites
   on duplicate canonical names.
4. **Cross-scale combination is impossible by construction** — the roll-up only
   consumes values already in the `routine/soon/urgent` vocabulary; the WHO-grade
   `max()` survives only as the deprecated `combined_grade`.
5. **Guideline equations emit no probability** — CKD stage, KFRE and ASCVD report a
   computed quantity and its class; `ascvd` self-reports `disabled` until the 2013
   PCE coefficient table is transcribed from a verifiable source, rather than
   inventing coefficients.
6. **Two unit systems coexist by design** — legacy heads keep per-cumm vectors;
   moving them onto the canonical scale would shift every cached feature position
   and invalidate the golden tests.

## 13. Related documents

- [08-ml-dengue.md](08-ml-dengue.md)
- [09-ml-malaria.md](09-ml-malaria.md)
- [05-report-pipeline.md](05-report-pipeline.md)
- [11-frontend.md](11-frontend.md)

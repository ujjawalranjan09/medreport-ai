# Limitations

Every number below is read from an artifact in this repository: `training_report.json` /
`model_card.json` under `backend/app/ml/artifacts/<key>/v1.0/`, `dengue_classifier.model_info`,
or `malaria_classifier.metrics`. Regenerate the tables with
`python -m app.ml.training.consolidated_results` and the figures with
`python -m app.ml.training.figures`.

**None of these models is a diagnostic device.** They are estimates trained on reference
populations, reported with the population they came from, and they must not be used to make or
exclude a diagnosis without a clinician and, for infections, a parasitological or serological test.

## 1. Domain shift: the reference populations are not the deployment population

The learned heads train on NHANES (United States, 2007-2023). The product reads Indian hospital
reports. Nothing in this repository validates a US-trained head on an Indian cohort, so every
AUROC in `results.md` §1 is an optimistic bound for this deployment, not an estimate of it.

The one place we do have a genuine cross-population test is MalariaNet, and it shows the size of
the problem: cohorts never used for training score **0.8693** AUROC (Mumbai), **0.6902**
(Ghana-Ashanti), **0.6365** (Burkina Faso), while Hong Kong has too few events for an AUROC at
all. A model that moves 0.23 of AUROC between populations of similar disease is not portable, and
the dengue/malaria numbers in §3 carry the same risk unmeasured.

Mitigation available today: `ML_ENABLED_MODELS` can disable any head, and `registry.py` will not
serve a model whose artifact is missing. Also available: a local-cohort recalibration hook
(`backend/app/ml/recalibration.py`, fitted by `python -m app.ml.training.recalibrate`), which
re-maps a head's probability in log-odds space and takes a locally chosen threshold. What is
*not* available is the cohort to fit it with — no `recalibration.json` ships for any head, so
every number in this appendix is the unmapped NHANES prior.

## 2. Cross-sectional labels: risk models predict a state, not an outcome

NHANES is a survey, not a cohort study. There is no follow-up, so:

- **CKD progression cannot be labelled.** `ckd_kfre` therefore ships as the published Tangri 2011
  4-variable equation applied to measured inputs, not as a trained model. Quoting it as a
  progression *prediction* validated on Indian patients would be false; it is a guideline
  calculator imported from a Dutch/UK derivation cohort.
- `ckd_stage` and `ascvd` are the same kind of deliverable: KDIGO staging and the PCE equation.
  They are in `results.md` §2 with no AUROC, because there is no probability to have an AUROC about.
- Every NHANES head's label is a **single-visit** classification. Anemia, glycemic status and
  fibrosis risk are all "at the time of the exam", so nothing here speaks to incident disease.

## 3. Surrogate labels

`nafld` is trained against FIB-4 ≥ 1.30 / NFS ≤ -1.455. There is no biopsy and no elastography in
open NHANES, so the fibrosis head is learning a *score*, not liver histology. The consequence is
visible in its own report: the FIB-4 baseline reaches AUROC **0.9558** on the same 811 test rows
while the head reaches **0.8322**. The head loses to the label it was trained on, which is exactly
what a surrogate label produces, and FIB-4/APRI/NFS are marked `definitional` in the card because
their agreement with the label is the label reproducing itself, not evidence of skill. (`ascvd`
never had this problem to begin with: it ships as the PCE equation itself, so it is reported as an
imported guideline calculator rather than as a model that was compared against one.)

## 4. Missing assays that the medicine actually needs

- **No vitamin B12** in open NHANES, so the macrocytic branch of the anemia head rests on MCV/RDW
  morphology alone. B12 deficiency and folate deficiency are indistinguishable in this feature set.
- **No OGTT**: the diabetes head uses HbA1c and fasting glucose (which are the label inputs and are
  therefore excluded from its features), so it cannot see dysglycemia dynamics.
- **No thyroid panel in the 2021-2023 cycle**, which is why `thyroid_nhanes` trains on older cycles.

## 5. Thyroid data age, and the UCI head

`thyroid_nhanes` uses THYROD_E (2007-2008) and THYROD_G (2011-2012) — assays and reference ranges
that are 13-19 years old. Its test block reports n=1237, prevalence **2.43%**, AUROC **0.7867**
(0.7367 unweighted), calibration slope 0.841 and PPV **0.075** at the chosen threshold: with a
2% positive class, a screening pattern with 0.50 sensitivity is not a diagnosis and the card says
so. It has only **3** model features.

`thyroid_uci` (1986 Garavan Institute data) scores AUROC 0.9931 on **34** test rows with a
calibration slope of 2.80. That is a small-sample artifact, not a result, and it is the reason
this head is **deliberately not registered** in `registry.py`: a report cannot reach its feature
set, and the product must not be able to serve it.

## 6. Abstention on real panels, driven by features Indian reports often lack

Required-feature sets, read from the registry:

| Head | Required at inference | Consequence on a CBC-only Indian panel |
|---|---|---|
| `anemia` | Hematocrit, Platelet Count, WBC Count, MCV, MCH, RDW | usually scoreable |
| `diabetes` | Age, **BMI**, Serum Creatinine, Hemoglobin, Total Cholesterol | abstains without BMI |
| `dyslipidemia` | Total Cholesterol, Age, **BMI** | abstains without BMI |
| `nafld` | **GGT**, Alkaline Phosphatase, Serum Bilirubin, Hemoglobin, Hematocrit | abstains without GGT |
| `thyroid_nhanes` | Total T4, Age | scoreable only when thyroid hormones were sent |

Abstention is the correct behaviour — the envelope reports `status: "insufficient_data"` with
`missing_required` and a `coverage` fraction, and no probability is emitted — but it means the
practical coverage of the panel-based heads on ordinary CBC submissions is low, and the paper must
report coverage, not only AUROC. Note also that an unknown unit spelling drops the value rather
than guessing it (`features/plausibility.py`, `features/units.py`), which lowers coverage further.

## 7. Missingness is itself predictive

Four of the five NHANES heads record the same warning in `training_report.json`:

> Missingness of Ferritin is itself predictive (|z|>3): part of the model's skill is predicting who
> was ordered that test, and the feature should not be read as a causal contributor in those rows.

A share of the measured discrimination is therefore *ordering behaviour*, not physiology. Do not
read the ferritin term in a SHAP explanation as "ferritin caused this".

## 8. Weighted vs unweighted, and prevalence

Heads train unweighted and are scored both ways; the two differ (diabetes 0.8868 weighted vs 0.8701
unweighted; dyslipidemia 0.8563 vs 0.8264; thyroid 0.7867 vs 0.7367), so quote both or neither.
Each report's `notes` field also warns that **retained-row prevalence is not population prevalence**
— PPV numbers in `results.md` §1 are computed at the retained-row prevalence and will move if the
true prevalence differs. NHANES 2021-2023 response rates (34.6% / 25.7%) are well below earlier
cycles, and the fieldwork window was 15 months, so the reference distribution is itself selected.

## 9. Calibration is imperfect and not yet repaired

Test-split calibration slopes: anemia **0.845**, thyroid_nhanes 0.841, nafld 0.950,
diabetes 1.020, dyslipidemia **1.407**. A slope above 1 means the probabilities are too extreme
(dyslipidemia is under-confident at the tails); a slope below 1 means over-confident. Only diabetes
is near ideal. A recalibration hook now exists (`app.ml.recalibration`, applied by
`LabHead.predict` when `recalibration.json` sits beside the artifact and fitted by
`python -m app.ml.training.recalibrate`), but no head ships one: fitting it needs a labelled
local cohort, which this project does not have yet. Until someone runs the fitter, treat the
probabilities as ranked scores with a documented operating point rather than as calibrated risks.
The mechanism is verifiable in the meantime — refitting anemia on its own held-out split returns
slope **0.8446** / intercept -0.0991, i.e. it reproduces the harness's own calibration slope.

## 10. Dengue-specific defects that remain after v5.1

Fixed in v5.1: the label-derived fabrication of NS1/IgM/SGPT/SGOT/BUN/bilirubin in
`_load_dataset1`, the hard-coded `cv_auc_mean: 0.9941`, the unsplit "validation", the synthetic
rows counted as training data, and the partly invented `class_probabilities`.

Still true, and load-bearing for how the numbers should be read:

- **Serum transaminases are constant across all four training cohorts** (they are only ever measured
  in the held-out cohort), so `SGOT`, `SGPT` and the De Ritis ratio never vary during training. The
  model cannot have learned anything hepatic from these files.
- `jamalpur_cbc_2086` scores **0.5216** leave-cohort-out. That is the honest measurement of a CBC-only
  cohort once the leak is gone, and it is the reason the CBC-only expert's aggregate 0.9338 must be
  reported with the cohort breakdown next to it.
- `serology_cbc_1000` scores **0.9999** because NS1/IgM are simultaneously features and part of the
  label definition. It is not external validation and must not be cited as such.
- Provenance for `external_dengue_1000_serology.csv` is a *candidate* match and
  `external_dengue_301_cbc.csv` is unverified (`data/manifests/provenance.md` §3). Until confirmed,
  those two cohorts cannot appear as citations in the paper.

## 11. Reproducibility limits

`data/raw/`, `data/processed/*.parquet`, the legacy dengue/malaria cohort CSVs and `artifacts/` are
all gitignored, so a clean clone reproduces the numbers only after the fetch and train steps
succeed; if a source URL is unreachable the fetcher reports it rather than substituting synthetic
rows. Determinism is a property of the pipeline, not of the repository: `build_datasets` sorts by
`SEQN` with fixed dtypes, `verify_manifest` hashes every download, and
`training_report.json.split.test_seqn_sha256` pins the exact test participants, so a retrain is
comparable to the recorded card rather than merely similar. The two legacy dengue cohorts with
unverified provenance (§10) are also the two that cannot be re-downloaded from a documented URL,
which is why they are documented in `data/manifests/provenance.md` instead of being reproducible.

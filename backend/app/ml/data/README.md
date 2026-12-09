# `backend/app/ml/data` — every dataset the ML layer reads

This directory holds three different kinds of thing, and conflating them is how a
project ends up training on data nobody can trace:

1. **Tier-1 lab-panel datasets** built from NHANES/UCI by `app/ml/data_pipeline/`
   (§2-§4) — reproducible, hashed, licence-clean.
2. **Legacy dengue and malaria cohorts** (§6-§7) downloaded before the pipeline existed
   — some of them still feed production models, and some of them still have unrecorded
   provenance.
3. **Two loose scripts** (§8) from the original cohort hunt.

`manifests/provenance.md` is the ledger of where each file came from and what it may be
used for; this README is the inventory and the quality report. Read both before quoting a
number from any model.

## 1. Rebuild everything from scratch

```bash
cd backend
python -m app.ml.data_pipeline.fetch_nhanes --cycle 2021-2023     # also 2017-2018, 2017-2020P, 2007-2008, 2011-2012
python -m app.ml.data_pipeline.fetch_uci --dataset thyroid
python -m app.ml.data_pipeline.verify_manifest                    # exit 1 on any hash mismatch
python -m app.ml.data_pipeline.build_datasets --task all          # 10 parquet + 10 quality reports
pytest ../tests/test_labels.py ../tests/test_feature_layer.py
```

Nothing here needs a credential. Everything here is reproducible from the URLs in
`manifests/datasets.json`, given the pinned environment in the repo-root
`requirements-ml.lock`.

## 2. Processed datasets (`processed/*.parquet`, `data_quality/*.json`)

One row per participant (`SEQN`), sorted by `SEQN`, dtypes pinned, columns in a fixed
order, no wall-clock reads — two consecutive builds produce byte-identical parquet. Each
`data_quality/<task>.json` records the parquet sha256, the source-manifest sha256, row
count, unique `SEQN`, duplicate rows, class balance, per-variable missingness,
plausibility drops, weight sums, the audited `feature_columns` and the
`excluded_as_label_inputs` list.

| Dataset | Cycle | Rows | Classes (counts) | Label definition | Status |
|---|---|---|---|---|---|
| `diabetes` | 2021-2023 | 5,767 | normal 2,639 / prediabetes 2,076 / diabetes 1,052 | ADA Standards of Care 2024 via `labels.ada_glycemic` (HbA1c + FPG + `DIQ010`) | trainable |
| `ckd_stage` | 2021-2023 | 5,343 | low 5,097 / moderate 156 / high 65 / very_high 25 | KDIGO 2012 Figure-3 heat map from CKD-EPI 2021 eGFR + ACR, via `labels.renal_function_panel` | **equation baseline** (whitelisted staging head, not a prediction task) |
| `ckd_kfre` | 2021-2023 | 4,890 | low 4,844 / moderate 46 | same composite, filtered to baseline eGFR ≥ 60 | **equation baseline** — 46 positives is too few to train (§9.3) |
| `anemia` | 2021-2023 | 6,004 | none 5,359 / anemia 645 (10.7 %) | WHO 2011 Hb threshold via `labels.who_anemia`, plus `red_cell_morphology` and `iron_status` heads | trainable |
| `nafld` | 2021-2023 | 5,404 | low 4,356 / advanced_fibrosis_risk 1,048 (19.4 %) | FIB-4 ≥ 1.30 / indeterminate via `labels.fib4`; APRI and NFS stored as `baseline_*` | trainable, **surrogate label** |
| `dyslipidemia` | 2021-2023 | 3,041 | none 2,119 / actionable 922 (30.3 %) | Guideline thresholds on the lipid panel via `labels.lipid_actionability` | trainable, rule-derived |
| `ascvd` | 2017-2018 | 2,972 | none 1,974 / actionable 998 (33.6 %) | `lipid_actionability` as a placeholder **until the PCE coefficients are transcribed** (`baseline_pce_10y` is 100 % null) | blocked on PCE |
| `thyroid_nhanes` | 2007-2008 + 2011-2012 | 8,234 | euthyroid 7,536 / overt_hypo 205 / subclinical_hypo 163 / subclinical_hyper 193 / overt_hyper 137 | ATA 2012 categories via `labels.ata_thyroid`, also the rule baseline | trainable, 6 features only |
| `thyroid_uci` | UCI 1986 | 215 | normal 150 / hyperfunction 35 / subnormal_functioning 30 | UCI class labels mapped to ATA categories | benchmark only (n too small) |
| `thyroid_uci_ann` | UCI 1986 | 7,200 | subnormal_functioning 6,666 / hyperfunction 368 / normal 166 | same | **benchmark only** — attribute identities undocumented (§9.4) |

Sizes: 3.24 MB total, largest single file 505 KB — well inside the plan's 30 MB / 5 MB
budgets. Raw inputs occupy 58.5 MB (budget 400 MB) and legacy cohorts 8.2 MB.

## 3. How the row counts relate to the plan's estimates

Plan §1.4 estimated every head against *MEC-examined participants* (~8,860 of 11,933 in
2021-2023). The binding constraint turns out to be **whether the specific analyte was
measured on that person**, which the estimate did not model. The full funnel, measured:

| Task | Participants in cycle | After age filter | After required-analyte completeness | After plausibility + labelling | Plan estimate | Delta |
|---|---|---|---|---|---|---|
| diabetes | 11,933 | 7,809 (≥ 20 y) | 5,767 (HbA1c) | 5,767 | ~5,500 | **+4.9 %** ✓ |
| ckd_stage | 11,933 | 7,809 | 5,343 (creatinine + ACR) | 5,343 | ~9,000 | **−40.6 %** ✗ |
| ckd_kfre | 11,933 | 7,809 | 5,343 | 4,890 (eGFR ≥ 60) | ~7,500 | **−34.8 %** ✗ |
| anemia | 11,933 | 8,153 (≥ 18 y) | 6,004 (Hb + MCV) | 6,004 | ~9,500 | **−36.8 %** ✗ |
| nafld | 11,933 | 7,809 | 5,404 (AST + ALT + plt) | 5,404 | ~8,500 | **−36.4 %** ✗ |
| dyslipidemia | 11,933 | 7,809 | 3,042 (LDL + TG + HDL) | 3,041 | ~4,500 | **−32.4 %** ✗ |
| ascvd | 9,254 (2017-2018) | 3,455 (40-79 y) | 2,972 (TC + HDL + SBP) | 2,972 | ~4,500 | **−33.9 %** ✗ |
| thyroid_nhanes | 19,905 (two panels) | 19,905 (no age filter) | 8,234 (TSH + FT4) | 8,234 | ~1,400 | **+488 %** ✗ |

Seven of eight land outside the plan's ±10 % band. The pattern is one-sided and
mechanical: NHANES lab components are **subsamples of the examined group**, and the
fasting subsample (`WTSAF2YR > 0`) is roughly 44 % of every adult cohort here — visible
as the ~44 % missingness on Fasting Blood Sugar / Triglycerides / LDL in every quality
report. The estimate assumed the examined n; the build requires the measured n.

Thyroid is the opposite sign because ~1,400 described **one** panel; two panels
(2007-2008 `THYROD_E` + 2011-2012 `THYROD_G`) were concatenated per the plan's own
exception for thyroid.

Two consequences accepted rather than papered over:

- **Nothing was relaxed to hit the estimate.** No imputation to fill a required analyte,
  no cycle pooling to inflate n. Each head is complete-case on exactly the variables its
  label definition needs, and the number reported is the number that survives.
- **Class balances moved too.** Anemia prevalence came out 10.7 % against a ~8 %
  expectation, and NAFLD "high/indeterminate" FIB-4 19.4 % against ~12 %. Both are
  plausible for a US general-population sample with these ages; both are the actual
  figures the models will be evaluated against, and the weighted/unweighted comparison
  against published NCHS estimates belongs in each model card (§2.3 of the plan).

## 4. Raw inputs (`raw/`, gitignored)

```
raw/nhanes/2021-2023/  ALB_CR_L BIOPRO_L BMX_L CBC_L DEMO_L DIQ_L FERTIN_L GHB_L GLU_L
                       HDL_L HSCRP_L INS_L SMQ_L TCHOL_L TRIGLY_L
raw/nhanes/2017-2018/  ALB_CR_J BIOPRO_J BMX_J BPQ_J BPX_J CBC_J DEMO_J DIQ_J GHB_J GLU_J
                       HDL_J HSCRP_J SMQ_J TCHOL_J TRIGLY_J
raw/nhanes/2017-2020P/ P_ALB_CR P_BIOPRO P_BMX P_CBC P_DEMO P_DIQ P_FERTIN P_GHB P_GLU
                       P_HDL P_INS P_SMQ P_TCHOL P_TFR P_TRIGLY
raw/nhanes/2007-2008/  DEMO_E THYROD_E
raw/nhanes/2011-2012/  DEMO_G THYROD_G
raw/uci/thyroid/       thyroid+disease.zip uci_thyroid_new.parquet uci_thyroid_ann.parquet
raw/uci/ckd/           uci_ckd.parquet
raw/uci/pima/          (never fetched — see below)
```

Plan §1.1 reserved a `pima/` directory. UCI Pima Indians Diabetes (id 20) was considered
and dropped before download: 768 rows, 8 columns, no lab panel beyond glucose and BMI, and
a single binary label. It cannot support a Tier-1 lab-panel head and would have been a
second, incomparable diabetes label definition alongside the ADA one.

2021-2023 is the primary cycle. 2017-2018 is used **only** for `ascvd`, because it is the
latest cycle with blood pressure. 2017-2020P was pulled for `P_FERTIN`/`P_TFR` per plan
§1.3, but **no task selects that cycle**, so it currently contributes zero rows to any
head; `P_TFR` is not even in `CYCLE_COMPONENTS["2017-2020P"]`. The files stay in `raw/` so
that decision is re-checkable rather than lost. No cycles are pooled for training except
thyroid, and there the `cycle` column travels with the row so leave-one-cycle-out is
possible.

`read_xpt()` uses `pandas.read_sas` rather than `pyreadstat`: the latter raises
`UnicodeDecodeError` on variable labels containing a raw 0xB5 micro sign, which the
2017-2018 files have. `fetch_nhanes.py` still prefers `pyreadstat` when reading, with the
same fallback.

## 5. Manifests (`manifests/`)

| File | Purpose |
|---|---|
| `datasets.json` | 62 rows: 49 downloaded NHANES files (sha256, bytes, retrieved_at, licence, citation, URL), 11 `status: not_available` probes, 2 UCI entries with parsed row counts and column lists. Consumed by `verify_manifest.py`. |
| `unit_conversions.json` | Machine-readable mirror of `features/units.py` — 26 features, the IFCC→NGSP note, and the "no value-based unit guessing" policy. Kept in sync by `tests/test_feature_layer.py`. |
| `provenance.md` | The ledger: sources, licences, hashes for the cohorts *not* in `datasets.json`, known NHANES gaps, and the four dengue files whose DOI was never recorded. |

## 6. Legacy dengue cohorts (root CSVs)

Loaded by `app/ml/data_loader.py` (`DS1`…`DS4`, `TEST_DS`) for DengueNet v5.1. All seven are
gitignored; hashes and provenance confidence are in `manifests/provenance.md` §3.

| File | Rows | Used as | Measured columns that reach the model |
|---|---|---|---|
| `dengue_hematological_2086.csv` | 1,523 | DS1 `jamalpur_cbc_2086` | platelets, HCT, WBC, Hb, neut %, lymph %, MPV, PDW. No id column: one row per participant. |
| `dengue_clinical_1523.csv` | 1,018 | DS2 `munshiganj_triage_1523` | platelets, WBC only, plus `Id` (participant key) and `Outcome` (697/321) |
| `external_dengue_1000_serology.csv` | 1,000 | DS3 `serology_cbc_1000` | NS1, IgG, IgM, platelets, WBC; `Outcome` 533/467. No id column. |
| `external_dengue_301_cbc.csv` | 301 | DS4 `hospital_differentials_301` | Hb, neut %, lymph %, platelets, WBC, plus `Serial` (participant key); `Result` 198/103 |
| `dengue_hematology_1329_bd.csv` | 1,329 | `TEST_DS` — held-out Bangladesh cohort, NS1 972/357, `SN` as participant key | NS1, PLT, WBC, HCT, Hb(?), lymph %, neut %, ALT, AST |
| `india_hospital_dengue_2455.csv` | 2,455 | unused candidate external cohort (Hb, platelets, HCT + dates) | — |
| `vietnam_dengue_2340_elife.csv` | 14,162 rows / 2,340 enrolments | unused candidate; longitudinal per-day format with `Serotype`, `vir`, `Severe_dengue`, `doi_severe`, `Leakage`, `doi_leakage` | — |

**The DS1 fabrication is fixed (plan §2.4 item 3).** `_load_dataset1` used to synthesise
NS1, IgM, SGPT, SGOT, BUN and bilirubin from the label — a label-dependent Bernoulli for
the two serology columns and label-scaled uniforms for the rest. Two of those are model
inputs, so the reported AUC partly measured the generator. The loader now fills those six
columns with the documented missing-value default, exactly as the other three cohorts do,
and `_generate_synthetic_severe` rows are excluded from the reported training set
(`load_combined_dataset(include_synthetic=False)`); they remain available for the extreme-
panel stress check. Consequences worth stating plainly:

- Transaminases are constant across **every** training cohort. The De Ritis ratio in the
  dengue card is therefore an input the model never observed varying, and Expert A has no
  liver signal. The severe-dengue rule (`SGOT > 500`) still fires on real reports.
- DengueNet v5.1 metrics come from the training run, not from constants. Participant-grouped
  `StratifiedGroupKFold(5)` gives AUROC **0.9354 ± 0.0072** (Expert A, full workup) and
  **0.9338 ± 0.0066** (Expert B, CBC only) at the shipped thresholds, sensitivity 0.978 /
  specificity 0.730, and a logit calibration slope of 1.01. The 0.9941 that used to be
  written into every cache file was a row-level split with these cohorts' duplicate patients
  on both sides.
- Leave-one-cohort-out is the number to quote for a new hospital: 0.9185 (DS4), 0.9922 (DS2),
  0.9999 (DS3), **0.5216 (DS1)**. DS3's near-1.0 is not generalisation — that cohort's
  `Outcome` is the serology result, and NS1/IgM are inputs. DS1 at chance is the honest
  floor: platelets, HCT and WBC alone do not separate febrile dengue from other febrile
  illness in that dataset.
- The filename row counts (`2086`, `1523`) are the collection sizes in the source
  publications; the usable rows after the loader's column mapping are the ones in the table.

Retrain and reproduce every number above with:

```bash
cd backend && python -c "from app.ml.dengue_model import dengue_classifier as d; \
d.ensure_ready(); print(d.model_info['cv_full'], d.model_info['leave_cohort_out'])"
```

## 7. Legacy malaria cohorts (`malaria/`)

Six cohorts plus two data dictionaries, fully documented — with per-file DOI, licence,
unit harmonization, held-out design, measured external AUC/sensitivity/specificity,
calibration (Brier/ECE/slope) and rejected imputation strategies — in
**`malaria/README.md`**, which is the better-written of the two cohort documents and the
template the new model cards follow. Two terms worth repeating here because they bind the
whole project:

- `hongkong_malaria_70.xlsx` is **CC BY-NC 3.0** — evaluation in a thesis yes, commercial
  use no.
- The Sierra Leone cohort is **absent** (Dryad `10.5061/dryad.5hqbzkh9s` needs an
  authenticated token). It was reported as unavailable rather than filled with synthetic
  rows.

## 8. Loose scripts

`find_datasets.py` — the original GitHub/Mendeley probe that located §6. Disables TLS
verification (`check_hostname=False`, `CERT_NONE`) and is imported by nothing; kept
because it records which candidate sources were rejected.
`test_train.py` — deletes `dengue_model_cache.pkl` and retrains on import; superseded by
the lazy registry and `app/ml/training/`. Neither is part of the application, and both
should be deleted or moved to `scripts/` when P5 touches this directory.

## 9. Limitations that must travel with any number from these tables

1. **Cross-sectional, US only.** NHANES has no follow-up, so no progression outcome exists
   anywhere here. Nothing may be described as predicting kidney failure, fibrosis
   progression or cardiovascular events; the best available claim is that a panel
   reproduces or improves on a published risk score.
2. **`ckd_kfre` has 46 positives.** With the corrected Tangri coefficients (verified
   against the CRAN `kfre` package and the MDCalc review), and with the head legitimately
   restricted to baseline eGFR ≥ 60, the KDIGO heat map cannot reach the high/very-high
   cells. It ships as a calculator, not a trained model. The earlier draft of this file
   claimed ~10 % positives; that number came from the buggy sign convention.
3. **`ascvd` has no PCE label yet.** The four PCE coefficient tables were not transcribed
   from a source I could verify, so `labels.pce_10yr` raises `NotImplementedError` rather
   than guessing, and the head carries the lipid-rule label with a null
   `baseline_pce_10y` column.
4. **UCI `ann-*` attributes are anonymous.** The donor's own readme states it does not
   know what the variables are. 7,200 rows of unlabeled-by-name features are a benchmark,
   never a clinical feature set.
5. **Ferritin is its own subsample and barely overlaps the fasting one.** Measured for
   1,334 of 6,004 anemia rows (22 %), 1,225/5,767 diabetes, 1,176/5,343 ckd_stage,
   1,181/5,404 nafld, 670/3,041 dyslipidemia. Of those 1,334 anemia rows only 750 also
   carry fasting labs, so an iron-plus-glycemic model would run on ~12 % of the cohort.
   The iron-analysis head therefore reports its own n, and ferritin being an acute-phase
   reactant is why `labels.iron_status` takes hsCRP alongside it.
6. **No B12, no OGTT, no thyroid panel after 2012, no BP for 2021-2023, no procalcitonin
   or lactate** in public-use NHANES. Each gap constrains a specific head and is listed in
   `manifests/provenance.md` §5.
7. **Four of the seven dengue files have no recorded DOI.** Until that is repaired, the
   dengue training set is not independently reproducible.
8. **Survey weights are stored, not applied.** `WTMEC2YR`, `WTSAF2YR`, `WTPH2YR`,
   `WTINT2YR` and the SDMV strata/PSU columns travel with every row. Training is
   unweighted; prevalence and evaluation are reported both ways, per plan §1.3.
9. **`processed/*.parquet` are gitignored**, contrary to the plan's §1.1 line. The
   per-participant lab tables are individual-level clinical data under the DPDP Act, and
   `data_quality/*.json` carries the hashes needed to verify a local rebuild instead.

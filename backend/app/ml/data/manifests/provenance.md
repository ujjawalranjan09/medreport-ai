# Data provenance ledger

Every file the ML layer reads, how it got here, and what it is allowed to be used for.
This document exists because the datasets are the part of this project a reviewer
cannot regenerate from source code alone, and because two of them carry licence terms
that change what a downstream product may do.

`manifests/datasets.json` is the machine-readable half (hash + licence + citation per
downloaded file, checked by `verify_manifest.py`). This file is the human-readable half
and covers the cohorts that predate the manifest.

Last reconciled: 2026-12-05 against the files present in `data/` and
`data_quality/*.json`.

---

## 1. NHANES (public-use, CDC/NCHS)

**Fetched by** `app/ml/data_pipeline/fetch_nhanes.py`, one `.xpt` at a time, into
`raw/nhanes/<cycle>/`. Downloads go to `<file>.part`, are resumed with HTTP range
requests, then renamed atomically; a file whose sha256 already matches the manifest is
skipped, so the fetch is idempotent.

**Licence / attribution.** NHANES public-use files are unrestricted US Government
work with an attribution requirement. The required citation string is stored per row in
`datasets.json` and repeated in each model card.

**URL pattern** (verified, not assumed):
`https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/<year>/DataFiles/<FILE>.xpt`
with cycle suffix `_E` (2007-2008), `_G` (2011-2012), `_J` (2017-2018), `P_` prefix
(2017-Mar 2020), `_L` (2021-2023).

**49 manifest rows carry a sha256, byte count, retrieved_at and citation.** A further 11
rows are recorded with `status: not_available` and no hash: they are the blood-pressure
and hydration files probed for the ASCVD and dehydration features that the 2021-2023
cycle does not publish (see §5). `verify_manifest.py` reports those as warnings, not
errors, so the gap is visible in CI instead of being silently absent.

**Merge key** is `SEQN`, asserted one row per participant per file
(`build_datasets.load_cycle` raises on a duplicate).

## 2. UCI Machine Learning Repository

| Entry | uci_id | DOI | Rows kept | Notes |
|---|---|---|---|---|
| `raw/uci/thyroid/` | 102 | `10.24432/C5J33W` (Kuhn, 1986) | 215 (`uci_thyroid_new.parquet`), 7,200 (`uci_thyroid_ann.parquet`) | Fetched as `thyroid+disease.zip`. The `ann-*` attribute semantics are **undocumented in the source itself** - its readme says *"I don't know any more details"* - so the ann table is a benchmark only and is never merged with the clinical table. |
| `raw/uci/ckd/` | 336 | `10.24432/C5MK75` (Rojkar, 2017) | 400 | Downloaded and hashed, then **dropped**: 400 rows with urinalysis cast columns cannot support a staged model, and it would have been a second label definition alongside KDIGO. |

**UCI thyroid is never pooled with NHANES thyroid.** Different eras, different assays,
different units. Each is a separate head with its own baseline comparison.

## 3. Legacy dengue cohorts (pre-registry, downloaded manually)

These files are **not** in `datasets.json` because they were obtained before the fetcher
existed. Their file mtimes are all 2026-11-19, the single session they were downloaded
in. They are gitignored (`data/**/*.csv`) so the repository carries no third-party
clinical rows; the hashes below are the local fingerprints to check them against.

| File | Rows | sha256 | Provenance | Status |
|---|---|---|---|---|
| `dengue_hematological_2086.csv` | 1,523 | `7fe3ca60e1adfe0a…88bb4f44` | Mendeley Data, DOI suffix `6fsrsk3mb8`, CC BY 4.0 | Used as DS1 by `data_loader.py`. **The label-derived columns described in §6 are gone as of DengueNet v5.1**: the six unmeasured analytes now carry the missing-value default, which is why leave-one-cohort-out on this file sits at chance (AUROC 0.5216). |
| `dengue_clinical_1523.csv` | 1,018 | `6df25054dce98e9a…da3c25e8` | Mendeley Data, DOI suffix `673swz9tb4`, CC BY 4.0 | Documented; DS2 (symptoms + outcome, no CBC beyond platelets/WBC). |
| `dengue_hematology_1329_bd.csv` | 1,329 | `c20adaf84bb638e8…b87d4184` | Bangladesh haematology cohort; **DOI not recorded at download time** | `TEST_DS_PATH` (`data_loader.py:29`, loaded at `:225`) - the cohort DengueNet is scored against. NS1 Positive 972 / Negative 357. |
| `external_dengue_1000_serology.csv` | 1,000 | `d7280066e221430f…e1e64b152` | **Candidate source found, not yet confirmed**: Mendeley Data "A Comprehensive Dengue Dataset of Bangladesh" (`zdtc3n6xv2`), 1,000 anonymised individuals, and the study that published it reports 1,000 febrile patients with 533 dengue - the same `Outcome` split as this file. | DS3: serology + CBC, `Outcome` 533/467, `NS1` 519/481. Confirm the DOI and licence before citing; until then treat as unverified. |
| `external_dengue_301_cbc.csv` | 301 | `373614b3cd912e3d…00423c6e` | **Provenance unverified** - no candidate located. Columns (`Serial`, `Date`, ESR, differential counts) suggest a hospital register, not any of the four cohorts above. | DS4: CBC + `Result` Positive 198 / Negative 103. |
| `india_hospital_dengue_2455.csv` | 2,455 | `4f0b497a8e4e9a8b…0a3c33ee` | **Provenance unverified** | Not referenced by any loader. Kept as a candidate external cohort. |
| `vietnam_dengue_2340_elife.csv` | 14,162 rows (2,340 enrolments) | `f25c88ab603c0e16…f4d13494` | Filename asserts an eLife source; **DOI not recorded** | Not referenced by any loader. Long format: one row per enrolment-day with `Serotype`, `vir`, `Severe_dengue`, `doi_severe`, `Leakage`, `doi_leakage`. |

**Participant keys and how the model is validated.** `data_loader._stamp` writes a
`cohort` and a `participant` column on every row: DS2 uses `Id`, DS4 uses `Serial`, and the
cohorts with no identifier (DS1, DS3) are treated as one measurement per participant, which
is what their collection protocols describe. Cross-validation is
`StratifiedGroupKFold(5)` on that key, so no patient's rows sit in both train and test -
the previous row-level split let them, and reported AUROC 0.9941 against 0.9354 measured now.

**DS3 must not be cited as external validation.** Its `Outcome` is the serology result and
NS1/IgM are model inputs, so leave-one-cohort-out on DS3 returns 0.9999 by construction.
DS1 (0.5216) is the honest floor for a CBC-only febrile presentation.


**Action required before the paper cites the unverified files**: recover the
download source and record DOI + licence here. Two of them feed the current DengueNet
training set, so this is a real gap in the reproducibility claim, not a formatting one.

### `find_datasets.py` and `test_train.py`

Two ad-hoc scripts sit in `data/` from the original cohort hunt (2026-11-19).
`find_datasets.py` probes GitHub CSVs and the Mendeley API with `check_hostname=False`
and `verify_mode=CERT_NONE` - it is discovery scaffolding, not part of the pipeline, and
is tracked in git only because it records which candidate sources were considered.
`test_train.py` deletes `dengue_model_cache.pkl` and retrains; superseded by
`app/ml/training/`. Neither is imported by the application.

## 4. Malaria cohorts

Enumerated, hashed and licence-documented in `data/malaria/README.md`; six cohorts plus
two data dictionaries. Two constraints from that file that bind the whole project:

- `hongkong_malaria_70.xlsx` is **CC BY-NC 3.0** - non-commercial. Its rows may be used
  for held-out evaluation in a thesis, not in a commercial product.
- `sierra_leone_*` is **absent**: the Dryad record `10.5061/dryad.5hqbzkh9s` needs an
  authenticated API token. It was not substituted with synthetic data.

## 5. Known NHANES 2021-2023 gaps (recorded, not worked around)

| Gap | Consequence |
|---|---|
| No blood-pressure file for 2021-2023 (`BPXSY1_L`, `BPXSY6_L` probed: not published) | The ASCVD head is built on **2017-2018**, the last cycle with both BP and the full lipid panel. Cross-cycle pooling is avoided; the cycle is reported. |
| No thyroid panel after 2012 | Thyroid NHANES head uses 2007-2008 + 2011-2012 with a `cycle` covariate. Panels are 13+ years old. |
| No Vitamin B12 in public-use files | The macrocytic anaemia head uses MCV/RDW only and says so in the label. |
| No OGTT | Diabetes labels come from HbA1c + FPG + `DIQ010` self-report, never a 2-hour glucose. |
| No procalcitonin / lactate | Dengue and malaria severity cannot use the WHO markers that would strengthen them. |
| No TIBC in 2021-2023 (`P_TFR`/`P_FERTIN` exist only in the 2017-2020 pre-pandemic release) | Iron indices are a subsample, and ferritin is 76-79 % missing wherever it is requested. |
| Lower response rates (34.6 % / 25.7 % vs 51.0 % / 46.9 %), no race/income oversampling, 15-month fieldwork gap | Prevalence is reported weighted and unweighted against published NCHS estimates; external validity to non-US populations is explicitly out of scope. |

## 6. Deliberate non-guarantees

- **Cross-sectional design.** NHANES has no follow-up, so **no progression label exists
  anywhere in this dataset set**. The CKD head therefore ships KFRE as a published
  calculator plus a residual task, not a trained progression model.
- **Surrogate labels.** NAFLD uses FIB-4/NFS thresholds (no biopsy or elastography
  exists in NHANES); ASCVD uses the PCE as a calibration target. A model that reproduces
  FIB-4 has learned FIB-4, not fibrosis - the research question is whether a wider panel
  adds anything, and that is reported as such.
- **Label-input exclusion is enforced in code**, not by convention:
  `labels.LABEL_INPUTS[task]` is intersected with the feature list by
  `labels.assert_non_circular`, and the surviving `feature_columns` are written into
  `data_quality/<task>.json` for the trainer to read. `ckd_stage` is the only whitelisted
  exception because it *is* a staging, not a prediction.
- **Dengue DS1 fabricates serology.** `_load_dataset1` fills NS1/IgM/SGPT/SGOT/BUN/
  bilirubin from the label column, which is circular by construction. Flagged for P5
  (`labels.py` has no such path); until it is fixed, DengueNet's reported AUC on that
  cohort is not a measurement.

## 7. What is committed and what is not

Tracked: `README.md`, `manifests/*`, `data_quality/*.json`, and the two §3 scripts.
Ignored: `data/**/*.csv`, `**/*.xlsx`, `**/*.parquet`, `data/raw/`, `*_cache.pkl`.

The plan asked for `processed/*.parquet` to be committed (< 5 MB each, 3.2 MB total).
They are **not**, and the reason is the DPDP Act constraint that governs this repository:
a per-participant lab table is individual-level clinical data even when its source is a
public-use file, and the pipeline plus the hashes in `data_quality/` already let anyone
regenerate and verify them byte-for-byte. `data_quality/<task>.json` therefore carries
`parquet_sha256`, `source_manifest_sha256`, row counts, class balance and per-variable
missingness - the fingerprint, without the rows. If a reviewer needs the tables, they are
one deterministic command away:

```
cd backend && python -m app.ml.data_pipeline.fetch_nhanes --cycle 2021-2023
cd backend && python -m app.ml.data_pipeline.build_datasets --task all
```

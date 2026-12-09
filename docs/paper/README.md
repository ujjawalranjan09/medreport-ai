# Paper artefacts

Generated content for the write-up. Do not hand-edit the tables or figures; edit the generators.

| File | What it is | Regenerate with |
|---|---|---|
| `results.md` | Consolidated performance: learned heads with bootstrap CIs, guideline equations, and the two legacy ensembles | `cd backend && python -m app.ml.training.consolidated_results` |
| `results.json` | The same numbers in machine-readable form, for scripts and for the thesis tables | as above |
| `figures/<task>_roc.png` | ROC polyline with the AUROC, its participant-clustered CI, and each published baseline's AUROC | `cd backend && python -m app.ml.training.figures` |
| `figures/<task>_calibration.png` | Reliability diagram (marker area = bin size) with calibration slope, ECE and Brier | as above |
| `figures/<task>_subgroups.png` | AUROC per sex/age/BMI/race subgroup, grey where n < 100 | as above |
| `figures/<task>_dca.png` | Decision-curve net benefit against treat-all and treat-none | as above |
| `figures/calibration_all.png` | All learned heads side by side | as above |
| `figures/figures.json` | Manifest of what was rendered and from which tasks | as above |
| `limitations.md` | Prose limitations, each claim tied to the artifact that shows it | written, not generated |

## Where the numbers come from

- Learned heads: `backend/app/ml/artifacts/<key>/v1.0/training_report.json` (test split, weighted;
  the unweighted pass is nested under `test.unweighted`) and `model_card.json`.
- Guideline equations (`ckd_stage`, `ckd_kfre`, `ascvd`): `BaseDiseaseModel.metadata()` in
  `backend/app/ml/calculators.py` — they emit no probability, so they have no AUROC by construction.
- DengueNet v5.1: `dengue_classifier.model_info`, computed at training time (grouped
  `StratifiedGroupKFold` on participant keys, leave-cohort-out, calibration slope).
- MalariaNet: `malaria_classifier.metrics`, including the external cohorts it never trained on.

## One command from a clean clone

```bash
cd backend
python -W ignore -m app.ml.data_pipeline.fetch_nhanes --cycle 2021-2023   # plus the cycles in manifests/datasets.json
python -W ignore -m app.ml.data_pipeline.verify_manifest
python -W ignore -m app.ml.data_pipeline.build_datasets --task all
python -W ignore -m app.ml.training.train --task anemia                   # and diabetes, dyslipidemia, nafld, thyroid_nhanes, thyroid_uci
python -W ignore -c "from app.ml.dengue_model import dengue_classifier as d; d.ensure_ready()"
python -W ignore -m app.ml.training.figures
python -W ignore -m app.ml.training.consolidated_results
cd .. && python -m pytest tests -q
```

`data/raw/`, `data/processed/*.parquet`, the dengue/malaria cohort CSVs and `artifacts/` are all
gitignored (`.gitignore:25-38`), so a clean clone contains the code, the manifests and the quality
reports — and nothing else. Every number here is therefore re-derived, not shipped: fetch → verify →
build → train → figures. The fetch step is mandatory; if a source URL is unreachable the fetcher
reports it rather than substituting synthetic rows. Determinism comes from the pipeline itself:
`build_datasets` sorts by `SEQN` with fixed dtypes, `verify_manifest` hashes every download, and
`training_report.json.split.test_seqn_sha256` pins the exact test participants, so a retrain is
comparable to the recorded card rather than merely similar.

## Citation caution

Two dengue cohorts still have unverified provenance (`backend/app/ml/data/manifests/provenance.md`
§3) and `serology_cbc_1000`'s near-perfect leave-cohort-out score is a label artifact rather than
external validation. Do not cite either as independent validation; `limitations.md` §10 explains
what can be said instead.

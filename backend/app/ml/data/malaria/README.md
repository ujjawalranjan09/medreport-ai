# Malaria ML Datasets

This directory contains the real-world cohorts used to train and validate
**MalariaNet v2.2**, the malaria detection and severity classifier in
`backend/app/ml/malaria_model.py`.

All files were downloaded from their public repositories; raw files are kept
byte-for-byte as published. Harmonization is performed at load time by
`backend/app/ml/malaria_data_loader.py`.

## Included Cohorts

| File | Source | Records | Labels | Key fields used | License |
|---|---|---|---|---|---|
| `bangladesh_malaria_2191.csv` | Mendeley Data, DOI `10.17632/t8n3z7s89h.4` | 2,190 | Malaria positive / negative | Hb, WBC, neutrophils %, lymphocytes %, HCT, platelets | CC BY 4.0 |
| `ghana_bmc_hematology.xlsx` (sheet *Table S2 Hematological Raw Data*) | BMC Medicine 2020, DOI `10.1186/s12916-020-01823-3`, Additional file 2 | 2,207 | Non-malaria infection / Uncomplicated malaria / Severe malaria | Hb, WBC, platelets, neutrophils %, lymphocytes %, HCT, parasite density, RBC | CC BY 4.0 (open-access article) |
| `burkina_faso_vector_borne_300.csv` | Mendeley Data, DOI `10.17632/cf49v47z4c.2` | 300 | Malaria diagnosis (1/0) plus dengue/yellow fever/typhoid | WBC, platelets, neutrophils, lymphocytes, HCT (heterogeneous units) | CC BY 4.0 |
| `hongkong_malaria_70.xlsx` (sheet *Malaria_Study_Data_Entry2020-07*) | Mendeley Data, DOI `10.17632/4y7zjr3n2x.1` | 70 | All malaria positive; complications flag | Hb, WBC, platelets, bilirubin, ALT, creatinine, urea, parasitaemia % | **CC BY-NC 3.0** (non-commercial) |
| `ghana_ashanti_external.xlsx` (sheet *Combined Data*) | Harvard Dataverse, DOI `10.7910/DVN/NGBMZM` | 601 (582 cleaned) | Parasite density positive / negative | Hb, WBC, platelets, neutrophils %, lymphocytes %, HCT, parasite density | CC BY 4.0 |
| `mumbai_malaria_1235.xlsx` (sheet *Raw Cleaned*) | BMC Infectious Diseases 2021, DOI `10.1186/s12879-021-06704-5`, Additional file 2 | 1,234 (1,230 cleaned) | Malaria (PV/PF/PV+PF), dengue (D), negative (N) | WBC, platelets, lymphocyte %, parasitaemia %, CRP | CC BY 4.0 (open-access article) |

Auxiliary files:

- `burkina_faso_data_dictionary.xlsx` — original 109-variable data dictionary.
- `ghana_ashanti_data_dictionary.xlsx` — variable definitions for the external Ashanti cohort.
- `sierra_leone_*` — **not included**; the Dryad record `10.5061/dryad.5hqbzkh9s` requires an authenticated API token at download time.

## How the Cohorts Are Used

**Malaria detection (binary)** — `load_detection_dataset()`

- **Training:** Bangladesh + Ghana BMC (4,397 patients).
- **Held out:** Burkina Faso, Hong Kong, Ghana Ashanti and Mumbai are never used
  for detection fitting.
- Features: Hemoglobin, WBC Count, Platelet Count, Neutrophil %, Lymphocyte %, Hematocrit.
- Outcome: malaria vs. non-malaria.
- `Malaria Parasite` is deliberately **excluded** from detection features to avoid label leakage; a positive RDT/microscopy result is handled by an inference-time rule.

**Severity staging** — `load_severity_dataset()`

- **Training:** Ghana positives only (703 uncomplicated, 526 severe).
- **Held out:** Hong Kong positives (62 uncomplicated, 6 with complications)
  via `load_severity_external()`.
- Features: the six CBC features above plus Parasite Index, Serum Bilirubin,
  Serum Creatinine, Blood Urea Nitrogen and SGPT.
- Classes: `1 = uncomplicated`, `3 = severe`. WHO warning-sign grade `2` is
  assigned at inference time when a positive case meets warning criteria
  (currently platelets < 100,000/µL) but not severe criteria.

**External validation** — `load_external_validation()`

- Burkina Faso, Hong Kong, Ghana Ashanti and Mumbai are exposed as held-out
  external detection cohorts.
- Hong Kong contains only malaria-positive patients, so it measures sensitivity
  but not specificity. Mumbai contributes both malaria and non-malaria cases.

**Measured external detection performance** (threshold 0.50; v2.1 blend):

| Cohort | n | AUC | Sensitivity | Specificity |
|---|---|---|---|---|
| Mumbai | 1,230 | 0.869 | 0.889 | 0.721 |
| Ghana Ashanti | 582 | 0.690 | 0.591 | 0.697 |
| Burkina Faso | 252 | 0.637 | 0.429 | 0.692 |
| Hong Kong | 68 | — | 0.941 | — |

A second, lower 0.45 threshold flags equivocal screens for RDT/microscopy
confirmation. At that operating point Mumbai sensitivity is 0.943
(specificity 0.593) and Ashanti sensitivity is 0.645 (specificity 0.632);
those cases are reported as negative but explicitly marked for confirmation.

**Probability calibration (v2.2).** Sensitivities and specificities hide how
badly the probabilities themselves transfer. The internal hold-out is
well calibrated; the external cohorts are not:

| Cohort | Brier | ECE | Calibration slope | Brier after local Platt |
|---|---|---|---|---|
| Mumbai | 0.188 | 0.262 | 2.36 | 0.114 |
| Ghana Ashanti | 0.201 | 0.247 | 0.64 | 0.126 |
| Burkina Faso | 0.359 | 0.466 | 0.39 | 0.083 |
| Hong Kong | 0.112 | 0.323 | — | 0.112 |

A slope above 1 means over-confidence, below 1 means under-confidence. Local
Platt recalibration (reported as `platt_recalibrated`) is the recommended
deployment path and requires a small labelled local sample. PPV/NPV across
prevalences 1–50 % are stored with every cohort metric: at 5 % prevalence the
0.50 operating point on Mumbai gives a PPV near 0.14, which is the number a
screening programme actually feels.

**Missing values.** Unmeasured labs are kept as `NaN` and filled inside each
estimator pipeline with clinically neutral reference values; every prediction
reports which features were measured and sets `reduced_cbc` when three or more
CBC features are absent. Two alternatives were measured and rejected:
median fill from the (malaria-enriched) training cohorts moved a whole cohort
to positive (Mumbai specificity 0.72 → 0.31), and explicit missingness
indicators cut Mumbai specificity to 0.40 by presenting an unseen
"three-features-missing" pattern.

**Domain adaptation.** Covariate-shift importance weighting was tested on the
weak cohorts and made no material difference (Ashanti AUC 0.686 → 0.687,
Burkina 0.637 → 0.638, Mumbai 0.869 → 0.868); it is not used. The gap tracks
parasite density and case mix, not feature-distribution shift alone.

## Unit Normalization

| Field | Canonical unit | Conversions applied |
|---|---|---|
| Hemoglobin | g/dL | — |
| WBC Count | cells/µL | Ghana/HK ×10³ → ×1,000; Burkina auto-detected |
| Platelet Count | cells/µL | Ghana/HK ×10³ → ×1,000; Burkina auto-detected |
| Neutrophil / Lymphocyte | % | — |
| Hematocrit | % | — |
| Parasite Index | % of RBCs | Ghana/Ashanti: parasites/µL ÷ (RBC ×10⁶/µL) × 100; HK/Mumbai: reported % |
| Serum Bilirubin | mg/dL | HK µmol/L ÷ 17.1 |
| Serum Creatinine | mg/dL | HK µmol/L ÷ 88.4 |
| Blood Urea Nitrogen | mg/dL | HK urea mmol/L × 2.8 |
| SGPT | U/L | HK ALT as-is |

Mumbai publishes no Hb, HCT or neutrophil values, so those fields are imputed
with reference defaults for the external test; its evaluation is therefore a
conservative, partial-CBC stress test.

## Citations

1. Siam MS, Rima T, Islam MR, Syeid S, Momin M. *Malaria-Associated Clinical
   Data from Bangladesh: A Multivariate Dataset for Epidemiological and
   Clinical Research.* Mendeley Data, v4, 2025.
   <https://doi.org/10.17632/t8n3z7s89h.4>
2. Morang'a CM, Amenga-Etego L, Bah SY, Appiah V, Amuzu DSY, Amoako N,
   Abugri J, Oduro AR, Cunnington AJ, Awandare GA, Otto TD. *Machine learning
   approaches classify clinical malaria outcomes based on haematological
   parameters.* BMC Medicine 18, 375 (2020).
   <https://doi.org/10.1186/s12916-020-01823-3>
3. Ouedraogo I, Some B, Ouedraogo I. *Tabular dataset for AI-based
   vector-borne disease prediction.* Mendeley Data, v2, 2025.
   <https://doi.org/10.17632/cf49v47z4c.2>
4. Yeung SCY, Kwong WY, Yang M. *Clinical and laboratory features of patients
   with malaria attending emergency department in Hong Kong.* Mendeley Data,
   v1, 2021. <https://doi.org/10.17632/4y7zjr3n2x.1>
5. Appiah V, et al. *Replication Data for: Impact of malaria on haematological
   parameters of urban, peri-urban and rural patients in the Ashanti region of
   Ghana.* Harvard Dataverse, 2020. <https://doi.org/10.7910/DVN/NGBMZM>
6. Bhardwaj N, et al. *The utility of basic blood counts, WBC histogram and
   C-reactive protein in detecting malaria.* BMC Infectious Diseases 21, 986
   (2021). <https://doi.org/10.1186/s12879-021-06704-5>

## Important Limitations

- These are retrospective, observational cohorts from different health systems.
  Case mix, assay methods and missingness differ substantially.
- The Hong Kong cohort is **non-commercial (CC BY-NC 3.0)**. Do not use its rows
  in a commercial product without permission.
- External transfer is uneven: CBC-only detection performs acceptably in Mumbai
  (AUC 0.869) but less well in the low-density Ashanti (AUC 0.690) and Burkina
  Faso (AUC 0.637) cohorts. A negative CBC screen must not be treated as
  rule-out.
- Burkina Faso lab columns mix units and entry styles; the loader applies
  conservative plausibility filters and drops unusable values.
- The severity model relies on CBC values that are commonly available; bilirubin,
  creatinine, urea and ALT are only present for the Hong Kong cohort (and are
  imputed with reference defaults at inference when missing).
- This model is a research/decision-support prototype. It is **not** a
  validated diagnostic device and must not replace microscopy, RDT or clinical
  judgement.

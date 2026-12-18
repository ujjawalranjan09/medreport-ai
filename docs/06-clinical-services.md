# 06 — Clinical Services

Covers:

| Service | File |
|---|---|
| OCR | `services/ocr_service.py` |
| De-identification | `services/deid_service.py` |
| Clinical NER | `services/ner_service.py` |
| Hybrid risk scoring | `services/risk_service.py` |
| Audit hash chain | `services/audit_service.py` |
| Alert WebSocket hub | `services/alert_service.py` |
| FHIR R4 export | `services/fhir_service.py` |
| Patient summary PDF | `services/pdf_service.py` (reportlab, called from `GET /reports/{id}/summary-pdf`) |
| Guideline label equations | `ml/labels.py` (see §8) |
| Shared ML feature layer | `ml/features/` (see §9) |

Gemini lives in [07-gemini-integration.md](07-gemini-integration.md).

---

## 1. OCR — `ocr_service.py`

Class `OCRService`, instantiated once at module import in `pipeline_worker.py`.

### Configuration

- If `settings.TESSERACT_CMD` exists, it is assigned to
  `pytesseract.pytesseract.tesseract_cmd`.
- `tessdata_dir` is used only when the directory exists; otherwise Tesseract's
  default data path is used.
- Tesseract config: `--oem 1 --psm 3` (+ `--tessdata-dir` when available).

### `preprocess_image(img_np) -> ndarray`

1. Grayscale (`cv2.cvtColor` when 3 channels).
2. Gaussian blur `(3, 3)`.
3. CLAHE contrast normalisation, `clipLimit=2.0`, `tileGridSize=(8, 8)`.
4. Adaptive Gaussian threshold, block `11`, constant `2`.
5. Deskew: computes `cv2.minAreaRect` over dark pixels when more than 100 exist;
   normalises the angle, and rotates the *contrast* image when
   `0.5° < |angle| < 45°`.

Returns the deskewed contrast image, or the thresholded image when no rotation is
needed. Note the rotation is applied to `contrast`, not `thresh`.

### `extract_text_from_file(path, lang, original_filename) -> dict`

Returns:

```python
{"text": str, "confidence": float, "page_count": int,
 "is_flagged": bool, "qc_reason": str | None}
```

Dispatch by extension of `original_filename` (falling back to `path`):

| Extension | Path | Confidence |
|---|---|---|
| `.txt .csv .json .tsv .md` | read UTF-8, `errors="ignore"` | 99.0 |
| `.docx` | python-docx paragraphs + table rows joined with ` | ` | 98.0 |
| `.xlsx .xls` | openpyxl, every sheet, rows joined with ` | ` | 98.0 |
| `.pdf` | `pdf2image.convert_from_path(dpi=200)`; on failure PyMuPDF text; then pypdf text | 94.0 / 92.0 for the fallbacks |
| anything else | opened as a single image | Tesseract |

For image/PDF-raster paths, every page is preprocessed and run twice:
`image_to_data` (for confidences) and `image_to_string` (for text). Pages are
joined with `\n\n--- Page Break ---\n\n`.

Confidence is the mean of per-page mean word confidences, where a word confidence
is used only if it parses as a non-negative integer. If a page raises, it retries
English-only OCR and assigns confidence 80.0.

QC: `confidence < 75.0` sets `is_flagged=True` and a reason string.

### Behaviour notes

- `.doc` (legacy binary Word) is not supported and falls through to the image
  path, which will fail to open it as an image.
- Spreadsheet and document parsers succeed with fixed confidence values, so they
  never trigger QC.
- The `except Exception as e: pass` blocks for text/docx/xlsx swallow errors and
  fall through to the image path.

---

## 2. De-identification — `deid_service.py`

Class `DeIdentificationService`. Span-based regex redaction; the reversible token map is
persisted encrypted in `phi_token_vault` by `PHIVaultService` (see 12-security-compliance).

### Patterns

| Category | Pattern(s) |
|---|---|
| `AADHAAR` | `\b[2-9]\d{3}\s\d{4}\s\d{4}\b`, `\b[2-9]\d{11}\b` |
| `ABHA` | `\b\d{2}-\d{4}-\d{4}-\d{4}\b`, `\b[\w.\-]{4,30}@abdm\b` |
| `PHONE` | `(\+91[\-\s]?)?[6-9]\d{9}\b`, `\b0\d{2,4}[-\s]?\d{6,8}\b` |
| `DOB` | labelled date, generic `d/m/Y` |
| `PINCODE` | labelled `PIN:`/`Postal Code:` only (bare six-digit lab values preserved) |
| `PATIENT_NAME` | `Patient Name:` / `Name:` (incl. end-of-line) / Hindi labels, and `Mr./Mrs./Ms./Shri/Smt.` forms |
| `EMAIL`, `MRN`, `DOCTOR_NAME`, `ADDRESS`, `AGE`, `SEX` | labelled values only |

### `deidentify(text) -> (sanitized, token_vault)`

Span-based: all rules match first, overlaps resolve by rule priority, then spans are
replaced once. Tokens look like `[PHI_PATIENT_NAME_<32 hex>]`.
`residual_categories(text)` returns detectable-but-unredacted categories (values never
returned) and backs the external-LLM gate in `phi_gateway.py`.

### `reidentify(text, token_map) -> str`

Plain replacement of each token with its original value.

### Important limits (verified in code)

1. DOB/DATE rules are applied; bare six-digit lab values are preserved.
2. The token map is persisted encrypted (`PHIVaultService.store`) before NER/external
   calls; re-identification is audited (`PHI_REIDENTIFY`, token count + purpose code only).
3. Doctor names, labelled email/MRN/address/age/sex are targeted. Unlabelled free-form
   names, unusual addresses, and OCR errors can still survive — regex redaction is not
   proof of anonymity. Strict zero-egress deployments keep `EXTERNAL_LLM_MODE=disabled`.

---

## 3. Clinical NER — `ner_service.py`

Class `ClinicalNERService`, driven by `ONTOLOGY_CATALOG` (21 lab parameters) plus
`COMMON_DIAGNOSES` and `COMMON_MEDICATIONS`.

Despite the docstring, this is a **deterministic regex + ontology engine**, not a
BioClinicalBERT model. No transformer weights ship with the repo.

### Catalog entry shape

```python
"Hemoglobin": {
  "snomed": "718-7",            # LOINC-style concept code
  "unit": "g/dL",
  "ref_low": 12.0, "ref_high": 17.5,
  "critical_low": 7.0, "critical_high": 20.0,
  "icd10_abnormal": "D64.9",
  "snomed_finding": "271737000",
  "aliases": ["hemoglobin", "hb", "haemoglobin", "hgb", "एचबी", "हीमोग्लोबिन"],
}
```

Aliases include Hindi labels, which is why OCR runs `eng+hin`.

### `extract_entities(text) -> list[dict]`

**a. Lab parameters.** For each catalog entry, builds
`(aliases)[:\s\-]*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z/%]+)?`.

Flag logic:

```
value < critical_low  → CRITICAL_LOW
value > critical_high → CRITICAL_HIGH
value < ref_low       → LOW
value > ref_high      → HIGH
else                  → NORMAL
```

`icd10_code` is set only when the flag is not `NORMAL`; `snomed_rxnorm` is the
abnormal SNOMED finding or the base concept code. Offsets are character offsets of
the whole match. Confidence 0.96.

**b. Qualitative tests.** `NS1 Antigen`, `Dengue IgM`, `Dengue IgG`,
`Malaria Parasite`, matched against `Positive|Negative|Pos|Neg|+|−` and stored as
`1.0` / `0.0`, unit `Positive/Negative`, confidence 0.97. Positive sets
`flag="HIGH"` and an ICD code (`A90`, `B54`).

**c. Diagnoses.** Substring match against `COMMON_DIAGNOSES`; emits
`entity_type="DIAGNOSIS"` with ICD-10 and SNOMED, confidence 0.94.

**d. Medications.** Substring match against `COMMON_MEDICATIONS`; emits
`entity_type="MEDICATION"` with `snomed_rxnorm="RxNorm:<code>"`, confidence 0.95.

### Known behaviour issues

- The unit group accepts letters only, so units like `/cumm`, `/µL`, `10^3/µL`
  are not captured; the catalog default is used instead.
- Alias list ordering matters: shorter aliases such as `hb` can match inside
  words (e.g. `HbA1c`), producing duplicate or wrong entities.
- Qualitative patterns require the test name and result adjacent; a table layout
  where the value sits several columns away will not match.
- Diagnoses and medications are substring matches with no word boundaries.

---

## 4. Hybrid risk scoring — `risk_service.py`

Class `RiskScoringService`. Instantiated at import; `__init__` trains the model.

### Retired synthetic model — now deterministic rules

The former XGBoost service (1,500 synthetic profiles, `NORMAL_DEFAULTS` fill,
SHAP `TreeExplainer`) is **retired** and must not be described as current.
`RiskScoringService` is now a thin facade over `app.ml.rule_triage` +
`app.ml.critical_values` (`local-critical-v1`, draft until lab approval).

Preserved exactly: base 10 (only when ≥1 value is evaluated), `max()` floors
(K 90/95, glucose 92/88/60, creatinine 90/65, Hb 85, platelets 88), cap 100.
Missing/unknown-unit values are `not_evaluated` — never filled, never called
normal. `triage_index` is rule-only; heads compose separately (§4.4 truth
table in the plan / `docs/16-risk-triage.md`). `calculate_hybrid_risk` remains
as a deprecated alias returning `xgb_score=None`, `shap_explanations=[]`.

Note: the hemoglobin ≤9.5 / score-55 row from the old service is not carried
into v1 (only the ≤7.0 critical floor is in the table).

---|---|---|---|
| Serum Potassium | ≥ 6.2 | 95 | CRITICAL hyperkalemia |
| Serum Potassium | ≤ 2.8 | 90 | CRITICAL hypokalemia |
| Fasting Blood Sugar | ≤ 50 | 92 | CRITICAL hypoglycemia |
| Fasting Blood Sugar | ≥ 300 | 88 | CRITICAL hyperglycemia / DKA |
| Fasting Blood Sugar | ≥ 126 | 60 | diabetes indicator (no alert) |
| Serum Creatinine | ≥ 4.0 | 90 | CRITICAL renal failure |
| Serum Creatinine | ≥ 2.0 | 65 | marked impairment (no alert) |
| Hemoglobin | ≤ 7.0 | 85 | CRITICAL severe anemia |
| Hemoglobin | ≤ 9.5 | 55 | moderate anemia (no alert) |
| Platelet Count | ≤ 50,000 | 88 | CRITICAL thrombocytopenia |

Note on the two hemoglobin rows: these are **panic-value rules** in the
deterministic rule engine, i.e. fixed thresholds that score any report. They are
not the AnemiaNet model — the registry's `anemia` head (`ml/anemia_model.py`) is
a separate learned classifier that scores the WHO-2011 anaemia label from a
feature panel and contributes its own block to the v2 envelope and triage
roll-up.

### `calculate_hybrid_risk(entities) -> dict`

```python
S = min(100, max(R_rule, α·R_rule + (1−α)·(100·P_xgb)))   # α = 0.55
```

This blend formula is **retired** — it must not be implemented or quoted as
current behavior. Current behavior (see the retired-model note above): the
deterministic rules table produces `triage_index`; learned heads compose
separately via `compose_overall` with abstention on incomplete panels. Every
assessment now also persists an immutable `model_versions` snapshot.

Returns:

```python
{"rule_score": float, "xgb_score": float, "composite_score": float,
 "risk_tier": str, "rule_triggers": [str], "critical_alerts": [dict],
 "shap_explanations": [{feature_name, feature_value, shap_value, rank_order}]}
```

SHAP: `TreeExplainer` on the XGBoost model, sorted by `|value|`, top 6.

### Constraints

- Only `LAB_PARAMETER` entities with numeric values feed the model.
- Rules cover 5 parameters; the other 7 features are model-only.
- A panic rule can never be diluted by a low model probability because of the
  `max(R_rule, …)` term.

---

## 5. Audit hash chain — `audit_service.py`

`AuditLogService.log_event(db, action_type, resource_ref, actor_id=None, details=None)`

1. Fetch the latest row by `(timestamp desc, log_id desc)`; `prev_hash` is its
   `record_hash`, or 64 zeros for the first entry.
2. Build the payload:

```python
{"actor_id": str(actor_id) or "SYSTEM",
 "action_type": ..., "resource_ref": ..., "details": ...,
 "timestamp": "%Y-%m-%dT%H:%M:%S.%fZ"}
```

3. `record_hash = SHA256(prev_hash + json.dumps(payload, sort_keys=True, default=str))`.
4. Store `details = {"raw_payload": payload, "meta": details}` and commit.

`verify_integrity(db)` walks rows in `(timestamp asc, log_id asc)` order,
checks `prev_hash` linkage, recomputes each hash from `raw_payload` (falling back
to synthesizing a payload from columns for legacy rows), and returns:

```python
{"total_records": n, "is_valid": bool,
 "tampered_entries": [{"log_id", "reason", "index", ...}],
 "latest_hash": str}
```

Design notes:

- The chain is only as strong as the database: a writer with DB access can
  recompute the whole chain. It provides tamper *evidence* against casual edits,
  not tamper *proof*.
- Ordering by `timestamp` can reorder entries if two writes share a timestamp and
  a `log_id` sorts differently from insertion; `log_id` is a random UUID, so this
  is a real (if unlikely) hazard.
- Every `log_event` commits the caller's session, which can commit unrelated
  pending changes.

---

## 6. Alert WebSocket hub — `alert_service.py`

```python
class AlertWebSocketHub:
    active_connections: Dict[str, List[WebSocket]]
    async connect(ws, doctor_id)
    def disconnect(ws, doctor_id)
    async broadcast_to_doctor(doctor_id, message)
    async broadcast_to_all_doctors(message)
```

`alert_hub` is a module-level singleton used by `main.py`.

State:

- Connections are keyed by an arbitrary `doctor_id` path segment, with **no
  authentication**.
- Broadcast failures are swallowed per connection; dead sockets are not removed
  on send failure.
- Nothing in the pipeline calls the broadcast methods, so the hub is currently
  write-only at the API boundary (clients can connect, but receive nothing).

---

## 7. FHIR R4 export — `fhir_service.py`

`FHIRExportService.generate_diagnostic_report_bundle(...) -> dict`

Builds a `Bundle` with `type: "collection"`:

| Entry | Content |
|---|---|
| `Patient` | NDHM profile, `name[0].text`, `gender`, `birthDate` from `dob_year-01-01` |
| `Observation` per lab parameter | status `final`, category `laboratory`, `code` (LOINC via the shared feature schema, see below), subject reference, `effectiveDateTime`, `valueQuantity` (UCUM), `referenceRange`, `interpretation` (`N`/`H`/`L`) |
| `DiagnosticReport` | status `final`, category `LAB`, code LOINC `11502-2`, `result` references, `conclusion` string with the composite/rule/xgb scores |

Interpretation mapping: `NORMAL → N`, flag containing `HIGH → H`, otherwise `L`
(so `CRITICAL_LOW` and plain `LOW` both map to `L`).

**Previously a known defect, now fixed.** The pre-registry serializer wrote
`entity["snomed_rxnorm"]` into a coding whose system claimed
`http://loinc.org`. `_observation_code` now resolves the code through
`app/ml/features/schema.py::loinc_for` (the canonical feature registry), and an
analyte with no unambiguous LOINC code gets a text-only coding under
`urn:medreport:unmapped-analyte` rather than a guessed one.

Other notes:

- `birthDate` is fabricated as January 1 of the recorded year.
- No `Bundle.timestamp`; only `meta.lastUpdated`.
- No validation against the NDHM structure definitions; the bundle is hand-built
  and could be rejected by a strict validator.

---

## 8. Guideline label equations — `ml/labels.py`

Every function here turns *measured lab values* into a published guideline
category (a label), never into a model prediction. Citations in the docstrings
are load-bearing: `tests/test_labels.py` asserts published worked examples
(`gold_standard_check()`), so a transcription error cannot pass silently. All
inputs are in conventional US clinical units; convert first with
`ml/features/units.py`.

| Function | Guideline equation (citation as written in the docstrings) |
|---|---|
| `egfr_ckdepi2021` | CKD-EPI 2021 creatinine equation, race-free — Inker LA et al., NEJM 2021;385:1737. `eGFR = 142 × min(Scr/k,1)^a × max(Scr/k,1)^−1.200 × 0.9938^age × 1.012 (if female)`, k = 0.7 F / 0.9 M, a = −0.241 F / −0.302 M |
| `kdigo_gstage` | KDIGO 2012 GFR category — Kidney Int Suppl 2013;3:1. G1 ≥90 … G5 <15 |
| `kdigo_astage` | KDIGO 2012 albuminuria category from ACR (mg/g): A1 <30, A2 30–300, A3 >300 |
| `kdigo_risk_matrix` | KDIGO 2012 Figure 3 heat map (G × A stage) → progression risk `low / moderate / high / very_high` |
| `ckd_definition` | CKD present per KDIGO: eGFR <60 (≥90 days — chronicity must be confirmed across reports), or eGFR ≥60 with ACR ≥30 |
| `kfre` / `kfre_4var` | Kidney Failure Risk Equation — Tangri N et al., JAMA 2011;305:1553 (development, 4/8-variable) and Tangri N et al., JAMA 2016;315:164 (multinational regional refit). `risk(t) = 1 − S0(t)^exp(LP)`; 8-variable used when albumin/phosphorus/bicarbonate/calcium all present, else 4-variable; separate baseline survivals for North America vs other regions. Age's coefficient is deliberately **negative** (older adults more often die before reaching dialysis) — do not "fix" it |
| `ada_glycemic` | ADA 2024 Standards of Care, Section 2 — diabetes: A1C ≥6.5 % or FPG ≥126 mg/dL (or diagnosis / glucose-lowering meds); prediabetes: A1C 5.7–6.4 % or FPG 100–125 mg/dL; highest-severity rule wins |
| `ngsp_to_ifcc` / `ifcc_to_ngsp` | ADA master equation: IFCC = (NGSP − 2.15) × 10.929 |
| `who_anemia` / `who_anemia_threshold` | WHO Haemoglobin concentrations for the diagnosis of anaemia and assessment of severity, WHO 2011 — cut-offs 11.0 (6 m–5 y), 11.5 (5–11 y), 12.0 (12–14 y), 12.0 non-pregnant women, 11.0 pregnancy (10.5 second trimester), 13.0 men; unknown sex abstains rather than defaulting to male. Severity bands: Hb <8 severe, <11 moderate, else mild |
| `red_cell_morphology` | MCV-based class (<80 fL microcytic, ≤100 normocytic, >100 macrocytic) with hypochromia (MCH <27 pg) and anisocytosis (RDW >14.5 %) flags |
| `iron_status` | WHO/COMMON ferritin criteria (<15 µg/L deficient; <30 with CRP >0.5 mg/dL indeterminate — ferritin is an acute-phase reactant; >300 overload range; TSAT <20 % forces deficient) |
| `fib4` | FIB-4 = (age × AST) / (plt[10⁹/L] × √ALT) — Sterling H 2006;43:1317. <1.30 (<2.00 if age ≥65) low, >2.67 high |
| `apri` | APRI = (AST / AST_ULN) / plt[10⁹/L] × 100 — Wai R 2003;37:528. ≥1.0 significant fibrosis, ≥2.0 cirrhosis suggestive; `AST_ULN_DEFAULT = 35 U/L` when the lab gives no range |
| `nfs` | NAFLD Fibrosis Score — Angulo P et al., Hepatology 2007;45:846; coefficients transcribed 2026-12-04 from Table 4 of Lee YH et al., Diabetes Metab J 2019;43:31. < −1.455 excludes, > 0.676 rules in advanced fibrosis; missing albumin yields `partial=True`, never a silently dropped term |
| `ata_thyroid` | ATA 2012 thyroid dysfunction categories — Garber JR et al., Eur J Endocrinol 2012;167:455 / Thyroid 2012;22:1200. overt/subclinical hypo- and hyperthyroid from TSH × FT4 (± T3); lab reference limits override the population defaults (TSH 0.4–4.5, FT4 0.8–1.8, T3 high 180 ng/dL) |
| `non_hdl` / `corrected_calcium` | Non-HDL = TC − HDL; corrected Ca = Ca + 0.8 × (4.0 − albumin) |
| `pce_10yr` | Pooled Cohort Equations — Goff DC et al., Circulation 2013;132:S31 — **NOT IMPLEMENTED**: raises `NotImplementedError` until the per race-sex-group coefficient table is transcribed from the primary source and verified (`COEFFICIENT_VERIFICATION["pce_10yr"] = False`) |
| `lipid_actionability` | ATP-III / ESC-style actionable dyslipidaemia flags (LDL ≥160, TG ≥500, sex-specific low HDL) — used as the ASCVD task's label because it needs no unverifiable coefficient table |

**Non-circularity contract.** `LABEL_INPUTS[task]` records, per task, the
canonical features that *define* its label. `assert_non_circular` (called by
`data_pipeline.build_datasets` at build time) fails if a learned head is given
any of them — a model may never be a restatement of the equation that produced
its target. Only the equation baselines themselves
(`EQUATION_BASELINE_TASKS = ("ckd_stage", "ckd_kfre", "ascvd")`) are whitelisted,
because their deliverable *is* the published calculator.

---

## 9. HITL OCR QC rescore — `qc_service.py`

`PATCH /reports/{id}/qc/entities` (see [04 §2](04-api-reference.md)). Each edited
cell keeps `original_raw_value`, gets `qc_verified`/`qc_edited_by`, and its `flag`
is recomputed via `ClinicalNERService._flag_for`. The report is then re-scored on
the corrected panel: rules + registry heads + roll-up recomputed, assessment and
alerts replaced atomically (Gemini insights preserved), `model_versions` snapshot
refreshed. All-cells-verified clears `qc_flagged` and moves `MANUAL_REVIEW` →
`COMPLETED`. Audit: `HITL_OCR_QC`.

## 10. Clinician overrides

`POST /reports/{id}/override` (doctor only) creates a `ClinicianOverride` row —
the original assessment is never mutated. Carries original/overridden tier +
level, `reason_code`, `rationale`, and a `model_versions_snapshot` copy. Audit:
`CLINICIAN_OVERRIDE`.

## 11. ABDM gateway — `abdm_service.py`

`ABDMGatewayClient` with `mode` from `ABDM_MODE` (`mock` default — deterministic,
no network; `sandbox` requires client id + HIP id and fails closed). `verify_abha`
(M1), `push_report` (M2; consumes the FHIR bundle from `fhir_service`), and
`consent_artefact` (M3). Endpoints in `routers/abdm.py`; classifications and the
sandbox caveat in [18](18-regulatory-cdsco.md).

## 12. Shared feature layer — `ml/features/`

One implementation of "what a parameter is", imported by the offline data
pipeline and by every online head, so the two cannot disagree.

- **`schema.py` — canonical feature specs.** `FeatureSpec(name, unit, loinc,
  loinc_display, datatype, aliases, tasks)` per analyte, with a real LOINC code
  where unambiguous (`None` where not — never a guessed one, and never SNOMED;
  this table is what `fhir_service` now codes Observations from).
  `LAB_PANEL_ALIASES` holds the new lab-panel spellings and is **merged with the
  old `disease_ml_service.PARAM_ALIASES`** at lookup time via `aliases()`, so
  OCR spelling variants resolve to one canonical name.
- **`units.py` — unit conversion.** Declared once as
  `CONVERSIONS[feature][source_unit] = multiply-by` and mirrored in
  `app/ml/data/manifests/unit_conversions.json` so the pipeline and runtime
  cannot drift. Key factors: creatinine µmol/L → mg/dL (÷ 88.4), glucose mmol/L
  → mg/dL (× 18.018), Hb g/L → g/dL (÷ 10), total cholesterol mmol/L → mg/dL
  (× 38.67). HbA1c mmol/mol uses the IFCC→NGSP master equation, not a linear
  factor. Detection is **unit-string driven, never value driven** — value-based
  magnitude guessing is prohibited; unknown units pass through unconverted and
  are caught by plausibility instead.
- **`plausibility.py` — hard bounds, drop-don't-clip.** `(lo, hi)` ranges
  "compatible with life and with the assay" per canonical feature. Values
  outside bounds are **dropped (treated as missing), never clipped**: clipping
  would turn an OCR error into a fabricated physiologic value, while dropping
  leaves the head to abstain (`insufficient_data`) — the same policy the malaria
  loader already applies and its card documents. `filter_lab` returns a
  `PlausibilityReport(kept, dropped)` so the drops are reportable.
- **`clinical_ratios.py` — one ratio implementation.** `compute_ratios` is now
  the single source of the seven engineered ratios previously duplicated
  between `data_loader.compute_clinical_ratios` and
  `DengueClassifier._enrich_lab_dict` — PLI, NLR, TLP, SII, De_Ritis_Ratio, PCT,
  LHI — shared by the dengue loader and the lab heads, plus lab-panel ratios
  (AST_PLT, TG_HDL, NON_HDL, CORRECTED_CALC). The `+ 1e-5` division guards are
  preserved byte-for-byte so cached dengue feature vectors and their signature
  do not change; `legacy_defaults=True` reproduces the dengue cohort means for
  absent assays, while new heads pass `legacy_defaults=False` so a missing
  assay stays missing instead of becoming a fabricated denominator.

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

Class `DeIdentificationService`. Regex-based, with an in-memory token vault.

### Patterns

| Category | Pattern(s) |
|---|---|
| `AADHAAR` | `\b[2-9]\d{3}\s\d{4}\s\d{4}\b`, `\b[2-9]\d{11}\b` |
| `ABHA` | `\b\d{2}-\d{4}-\d{4}-\d{4}\b`, `\b[\w.\-]{4,30}@abdm\b` |
| `PHONE` | `(\+91[\-\s]?)?[6-9]\d{9}\b`, `\b0\d{2,4}[-\s]?\d{6,8}\b` |
| `DOB` | labelled date, generic `d/m/Y` |
| `PINCODE` | `\b[1-9]\d{5}\b` |
| `PATIENT_NAME` | `Patient Name:` / `Name:` / Hindi labels, and `Mr./Mrs./Ms./Shri/Smt.` forms |

### `deidentify(text) -> (sanitized, token_vault)`

Applied in this order: patient name, Aadhaar, ABHA, phone, PIN code.
Tokens look like `[PATIENT_NAME_TOKEN_AB12CD34]`. Name redaction works
right-to-left over matches so earlier spans stay valid.

### `reidentify(text, token_map) -> str`

Plain replacement of each token with its original value.

### Important limits (verified in code)

1. **DOB is defined but never applied.** `PATTERNS["DOB"]` is not iterated in
   `deidentify()`, so dates of birth survive redaction.
2. **The PIN-code rule is broad.** `\b[1-9]\d{5}\b` matches any bare six-digit
   number, including lab values such as `250000`. Values with separators
   (`2,50,000`) are unaffected.
3. **The vault is in memory only.** It is returned to the pipeline and then
   discarded; the pipeline persists only `tokens_count`. Re-identification after a
   restart is impossible.
4. Only the patient name is targeted; doctor names, hospital names and addresses
   beyond PIN codes are not.
5. The `PATIENT_NAME` label pattern requires a lookahead of two spaces or a known
   next label, so free-form `Name: X` at end-of-line can be missed.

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

### Feature set (12)

`Hemoglobin`, `WBC Count`, `Platelet Count`, `Fasting Blood Sugar`,
`Post Prandial Glucose`, `HbA1c`, `Serum Creatinine`, `Blood Urea Nitrogen`,
`Total Cholesterol`, `LDL Cholesterol`, `HDL Cholesterol`, `Serum Potassium`.

Missing values are filled from `NORMAL_DEFAULTS` (physiological medians).

### Model

`XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.1, random_state=42)`
trained on **1,500 synthetic profiles** generated with `np.random.seed(42)`:

- 15 % "critical" (values ×0.4 or ×2.5 with probability 0.4, else ±20 %),
- 25 % "high" (×1.3–1.8 with probability 0.4, else ±10 %),
- 60 % normal (±10 %).

Label = 1 for critical or high, else 0.

⚠ This is a demonstration model trained on synthetic data. It has no clinical
validity and should not be described as trained on patient records.

### Deterministic rules (`evaluate_rules`)

Base score 10.0; each trigger takes the max.

| Parameter | Condition | Rule score | Alert |
|---|---|---|---|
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

### `calculate_hybrid_risk(entities) -> dict`

```python
S = min(100, max(R_rule, α·R_rule + (1−α)·(100·P_xgb)))   # α = 0.55
```

⚠ The class docstring says α = 0.5; the code uses `alpha = 0.55`. The
implementation is authoritative.

Tiers: `≥76 Critical`, `≥51 High`, `≥26 Moderate`, else `Low`.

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
| `Observation` per lab parameter | status `final`, category `laboratory`, `code` (see defect), subject reference, `effectiveDateTime`, `valueQuantity` (UCUM), `referenceRange`, `interpretation` (`N`/`H`/`L`) |
| `DiagnosticReport` | status `final`, category `LAB`, code LOINC `11502-2`, `result` references, `conclusion` string with the composite/rule/xgb scores |

Interpretation mapping: `NORMAL → N`, flag containing `HIGH → H`, otherwise `L`
(so `CRITICAL_LOW` and plain `LOW` both map to `L`).

⚠ **Known defect.** `Observation.code.coding[0].system` is `http://loinc.org`
while `code` is taken from `entity["snomed_rxnorm"]`, which holds SNOMED codes and
`RxNorm:...` strings for medications. Observations therefore carry
LOINC-labelled non-LOINC codes.

Other notes:

- `birthDate` is fabricated as January 1 of the recorded year.
- No `Bundle.timestamp`; only `meta.lastUpdated`.
- No validation against the NDHM structure definitions; the bundle is hand-built
  and could be rejected by a strict validator.

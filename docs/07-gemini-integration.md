# 07 — Gemini Integration

`backend/app/services/gemini_service.py` · singleton `gemini_service`

---

## 1. Role in the system

Gemini does two distinct jobs:

| Job | Method | Consumer |
|---|---|---|
| Text-only lab extraction | `extract_lab_parameters_from_document` | pipeline step 2.5 |
| Clinical narrative + patient explanation | `generate_clinical_insights` | pipeline step 8 and `POST /reports/{id}/analyze-gemini` |

Neither job is required for the pipeline to succeed.

---

## 2. Client and model cascade

```python
genai.Client(api_key=settings.GEMINI_API_KEY,
             http_options={"api_version": "v1beta"})
```

`v1beta` is used for structured JSON output. **Text-only**: no raw files/bytes are ever attached.

Cascade order (primary from `GEMINI_MODEL`, then the static list, deduplicated):

1. `GEMINI_MODEL` (default `gemini-2.5-flash`)
2. `gemini-2.5-flash-lite`
3. `gemini-3.6-flash`
4. `gemini-3.5-flash-lite`
5. `gemini-3.1-flash-lite`
6. `gemini-flash-latest`
7. `gemini-flash-lite-latest`

`_generate_with_failover(contents, config)` loops the cascade and returns
`(text, model_name)` from the first success. It classifies errors only for
logging:

- `429` / `RESOURCE_EXHAUSTED` / `quota` → quota exhausted
- `503` / `UNAVAILABLE` → unavailable
- anything else → generic error, **still fails over**

If every model fails it raises the last error. `active_model` is updated on each
success and is exposed for diagnostics.

The client is created lazily on first call and cached.

---

## 3. Text-only lab extraction

```python
extract_lab_parameters_from_document(file_path=None, mime_type=None, ocr_text="") -> list[dict]
```

### Content assembly

1. A long prompt defining canonical parameter names and the JSON schema.
2. The document bytes as `types.Part.from_bytes`, only when the resolved MIME type
   starts with `image/` or is `application/pdf`. MIME is inferred from the file
   extension when not supplied; unknown extensions become
   `application/octet-stream` and are **not** attached.
3. Up to 4,000 characters of OCR text appended as a text part.

### Canonical names requested

`Platelet Count`, `Hematocrit`, `WBC Count`, `Hemoglobin`, `Neutrophil Pct`,
`Lymphocyte Pct`, `NS1 Antigen`, `Dengue IgM`, `SGPT`, `SGOT`,
`Blood Urea Nitrogen`, `Serum Bilirubin`, `MPV`, `PDW`, plus any other parameter
found.

### Response handling

- `temperature=0.1`, `response_mime_type="application/json"`.
- `json.loads` the text, take `parameters`.
- Coerce `numeric_value`; if absent, parse `raw_value` with commas stripped.
- Emit pipeline entities with `entity_type="LAB_PARAMETER"`, `confidence=0.98`,
  offsets 0, and optional ICD/SNOMED codes.
- Any exception (network, JSON parse, schema) logs and returns `[]`.

### Consequences

- A malformed JSON response silently degrades to NER-only extraction.
- Because the document bytes are sent, this step happens **before**
  de-identification; the document may contain names, Aadhaar, phone numbers, etc.
- PDFs that `pdf2image` cannot render are still sent as raw PDF bytes; Gemini may
  read them, but if it cannot, the OCR text is the only fallback.

---

## 4. Clinical narratives

```python
generate_clinical_insights(extracted_text, entities, risk_summary) -> dict
```

Prompt inputs:

- parameter table built from entities (value, unit, reference range, flag),
- first 3,000 characters of de-identified text,
- composite score, risk tier, triggered rules,
- a **MODEL OUTPUTS ON THIS PANEL** block built by `_model_output_block` from
  `risk_summary["disease_ml"]["models"]`: one line per registry head — for
  scored heads the label, predicted class, probability (or "(equation, no
  probability)" for the guideline calculators), triage level and alerts; for
  unscored heads the status and the missing required features — plus a final
  line with the roll-up's `triage_level` and its drivers. Whichever models
  actually scored is what the prompt lists; a block that abstained is named as
  abstained, never as normal.

The prompt tells Gemini to treat each listed label, probability and triage level
as given (explain the physiology, do not re-derive or rename the diagnosis), to
say which measurement is missing where a head abstained
(`insufficient_data`), and to mark anything no head covers as
`clinical_reasoning`. It is no longer dengue/malaria-specific: dengue and
malaria are just two of the registry heads whose blocks can appear.

`temperature=0.2`, JSON response mode.

Success shape:

```json
{
  "success": true,
  "analysis": {
    "clinical_summary": "...",
    "key_abnormalities": ["..."],
    "disease_probabilities": [
      {"disease_name": "...", "model_key": "registry key of the head this came from, or clinical_reasoning",
       "probability_percentage": 85,
       "is_critical": true, "severity": "High",
       "clinical_rationale": "..."}
    ],
    "potential_conditions": ["..."],
    "patient_friendly_explanation": "...",
    "recommended_next_steps": ["..."],
    "urgency_level": "Routine | Needs Attention | Urgent | Critical"
  },
  "model": "gemini-2.5-flash"
}
```

### Deterministic fallback

If every model fails, `_build_deterministic_insights(entities, risk_summary)`
builds the same shape from rules:

- Collects abnormalities from `flag in {LOW, HIGH, CRITICAL_LOW, CRITICAL_HIGH, POSITIVE}`.
- Keeps the dengue grade-specific wording from `risk_summary["dengue_prediction"]`
  — dengue is the one head whose WHO grade maps onto an admission decision:

| Grade | Urgency | Message |
|---|---|---|
| 3 | Critical | Severe dengue / DSS, ICU admission |
| 2 | Urgent | Warning signs, hemodynamic monitoring |
| 1 | Needs Attention | Non-severe dengue, ambulatory monitoring |
| 0 | Routine | No active dengue signature |

- **Iterates every block in `risk_summary["disease_ml"]["models"]` (all heads
  except the dengue narrative handled above), not just `dengue_prediction`:**
  each `status == "ok"` head whose `triage_level` is `soon`/`urgent` contributes
  a finding carrying its `model_key`, label, probability as a percentage (or a
  note that a deterministic guideline equation has no probability) and its first
  alert or a pointer to the head's model card.
- Takes urgency from the **roll-up**: `rollup.triage_level == "urgent"` or
  dengue grade ≥ 2 → Urgent/Critical; `"soon"` or grade 1 → Needs Attention.
  The payload also surfaces `triage_level`, `triage_drivers` and `not_scored`
  from the roll-up, and adds "no model reached its review threshold" guidance
  when nothing flagged.
- Returns `model: "Clinical Rules Fallback Engine"` and `success: true`.

The fallback is no longer dengue-only: other registry heads contribute findings
(not narrative sentences — the explanation of a CKD stage or lipid flag belongs
to the model card the UI links to), and the roll-up drives the urgency.

---

## 5. Configuration

| Setting | Effect |
|---|---|
| `GEMINI_API_KEY` | Required for any call; empty key raises on client creation |
| `GEMINI_MODEL` | Primary model, first in the cascade |

No timeout, retry count, or backoff is configured. Failover happens immediately
per model, so a transient network stall on all seven models is the only retry
mechanism.

No usage/quota accounting exists; quota exhaustion is discovered by failing.

---

## 6. Failure modes

| Failure | Effect |
|---|---|
| Missing/empty key | `ValueError` on client creation, caught by both public methods → `[]` / fallback |
| 429 on all models | fallback narrative, `[]` parameters |
| 503 on all models | same |
| Invalid JSON | same |
| Unsupported file type | attachment skipped, OCR text still sent |

---

## 7. Privacy considerations

- Both calls are **text-only** and pass the residual-PHI gate (`phi_gateway.py`)
  immediately before any network request; non-text payloads are rejected fail-closed.
- `EXTERNAL_LLM_MODE=disabled` (default) makes **no** external call — local
  OCR/NER/risk/ML still complete the pipeline. `redacted_text` is an explicit opt-in.
- `generate_clinical_insights` sends structured parameters + risk summary only;
  free-text OCR snippets are never sent.
- This API-key Developer-API integration is **not** represented as a BAA/enterprise
  zero-retention endpoint. A contractual zero-retention route (e.g. Vertex AI) must be
  verified separately; until then `disabled` is the strict zero-egress mode.

---

## 8. Related documents

- Where the calls sit in the pipeline: [05-report-pipeline.md](05-report-pipeline.md)
- Prompt/response fields surfaced in the UI: [11-frontend.md](11-frontend.md)

# PHI & Compliance Implementation Plan

**Date:** 2026-12-13  
**Status:** Awaiting implementation confirmation — do not execute until approved  
**Scope:** Zero-PHI external-LLM boundary, durable encrypted token vault, KMS/key rotation

## Goal

Ensure no raw report file or detected PHI leaves the host for Gemini, persist the de-identified text and reversible token map in an encrypted database vault, and support audited re-identification plus envelope-key rotation through local versioned keys or AWS KMS.

## Current context / assumptions

Verified in this repository:

- `backend/app/services/pipeline_worker.py` now de-identifies text before the text-only Gemini call, but `_multimodal_needed()` still passes `temp_path` — the decrypted original PDF/image — to `gemini_service.extract_lab_parameters_from_document()` for low-confidence visual documents.
- `backend/app/services/gemini_service.py` contains the raw-byte egress paths: `types.Part.from_bytes(...)`, `client.files.upload(...)`, and `types.Part.from_uri(...)`.
- `backend/app/services/deid_service.py` has real defects:
  - `PATTERNS["DOB"]` is never applied.
  - The bare six-digit PIN rule can redact lab values such as `Platelet Count 250000`.
  - Doctor names, email, MRN/UHID, labelled addresses, age/sex, and end-of-line names are not covered.
  - `self.vault` and the returned token map are process-local; `pipeline_worker.py` persists only `tokens_count`, then discards the map.
- `backend/app/core/encryption.py` uses one static `AES_STORAGE_KEY` for report files. It has no key ID, envelope, or rotation metadata.
- `backend/app/models/entities.py` has no PHI-vault table. `backend/app/main.py` uses `Base.metadata.create_all()`; there is no Alembic setup.
- There is no public re-identification endpoint and no production caller of `reidentify()`.
- The current Gemini integration uses an API-key Developer API client. **Do not describe it as BAA-covered, enterprise, or zero-retention.** A contractual BAA and a Vertex AI/enterprise transport must be verified separately.
- Baseline before this plan: `338 passed` with:
  `C:/Users/web/AppData/Local/Programs/Python/Python313/python.exe -m pytest tests -q`.
- The worktree also contains unrelated/uncommitted work. Preserve it. In particular, re-read `backend/app/core/config.py`, `backend/app/services/ocr_service.py`, `backend/app/services/gemini_service.py`, and `tests/test_document_extraction.py` before editing; do not reset or overwrite them.

Assumptions made for this plan:

1. Raw PDF/image transmission to Gemini is removed, not hidden behind an environment flag. This trades some OCR-extraction quality for a hard privacy boundary.
2. `EXTERNAL_LLM_MODE=disabled` is the code default. `redacted_text` is an explicit opt-in for deployments that accept regex/local-NER de-identification.
3. AWS KMS is the production KMS implementation. A versioned local AES keyring is provided for development/tests and air-gapped deployments.
4. The vault stores one encrypted JSON payload per report: `{version, deidentified_text, tokens}`. This makes re-identification useful after restart without exposing either the de-identified document or token map as plaintext columns.
5. No public re-identification API is added. Re-identification is an internal, audited service operation for a future authorized clinical use case.

## Architecture / proposed approach

Use a two-boundary design. **Boundary 1 (external LLM):** OCR, clinical NER, and PHI redaction happen locally; Gemini receives only guarded text in `redacted_text` mode and nothing in default `disabled` mode. **Boundary 2 (vault):** a random per-report data-encryption key encrypts the de-identified text and token map with AES-256-GCM, while a versioned local KEK or AWS KMS wraps that data key; rotation re-wraps only the small data key, leaving report ciphertext untouched.

The pipeline must persist the vault before any external call. If redaction, vault encryption, or key access fails, the pipeline stops and no external request is made. External calls must also pass a final residual-PHI check immediately before the network request.

## Security invariants the implementation must preserve

1. `gemini_service.py` contains no `Part.from_bytes`, `Part.from_uri`, `files.upload`, or raw-file parameter.
2. `pipeline_worker.py` never passes `file_path`, `temp_path`, bytes, or base64 document content to Gemini.
3. External mode defaults to `disabled`; only `disabled` and `redacted_text` are accepted values.
4. Any non-string content or detected residual direct identifier blocks the external request.
5. No plaintext PHI is written to `phi_token_vault`, audit details, application logs, or exceptions.
6. Vault encryption keys are not the report-file `AES_STORAGE_KEY` and have no silent all-zero default.
7. Every vault row records `key_provider`, `kek_id`, `wrapped_dek`, and timestamps. Rotation never rewrites the report ciphertext.
8. Re-identification is audited with token count and purpose only.

## File map

| File | Change |
|---|---|
| `backend/app/core/config.py` | Add external-LLM and vault settings |
| `backend/app/core/key_management.py` | New: local/AWS KMS envelope-key providers |
| `backend/app/services/deid_service.py` | Rewrite span-based redaction; add residual detection |
| `backend/app/services/phi_gateway.py` | New: mode enforcement and residual-PHI gate |
| `backend/app/services/gemini_service.py` | Remove raw multimodal egress; guard final text payload |
| `backend/app/services/phi_vault_service.py` | New: encrypted DB vault and audited re-identification |
| `backend/app/services/phi_key_rotation.py` | New: batch DEK re-wrap service |
| `backend/app/cli/__init__.py` | New package |
| `backend/app/cli/rotate_phi_vault.py` | New rotation command |
| `backend/app/models/entities.py` | Add `PHITokenVault` and `LabReport.phi_vault` |
| `backend/app/services/pipeline_worker.py` | Persist vault before external calls; remove multimodal path |
| `backend/app/main.py` | Validate security config at startup |
| `tests/conftest.py` | Deterministic test vault keys and disabled external mode |
| `tests/test_phi_compliance.py` | New: de-id, guard, and egress tests |
| `tests/test_phi_key_management.py` | New: envelope/KMS tests |
| `tests/test_phi_vault.py` | New: DB vault, re-id audit, rotation tests |
| `tests/test_pipeline.py` | Update de-id assertions |
| `tests/test_document_extraction.py` | Remove multimodal expectations; test raw-path rejection |
| `requirements.txt` | Add `boto3>=1.34.0` |
| `.env.example` | Document external mode and vault keys |
| `backend/app/migrations/001_phi_token_vault.sql` | Idempotent PostgreSQL DDL |
| `docs/01-system-overview.md`, `docs/03-data-models.md`, `docs/05-report-pipeline.md`, `docs/06-clinical-services.md`, `docs/07-gemini-integration.md`, `docs/12-security-compliance.md`, `docs/14-deployment.md`, `DOCUMENTATION.md` | Replace stale privacy claims |

## Step-by-step tasks

Use the project interpreter for every command below:

```bash
PY=C:/Users/web/AppData/Local/Programs/Python/Python313/python.exe
```

Run `$PY -m pytest ...`. The default `pytest` on PATH belongs to the Hermes environment and cannot import this project's dependencies.

---

### Task 1: Add configuration, dependency, and isolated test keys

**Files:** `backend/app/core/config.py`, `requirements.txt`, `tests/conftest.py`, `.env.example`

1. Re-read `backend/app/core/config.py` and add these settings without changing the existing ML settings:

```python
    # External LLM privacy boundary. "disabled" is the safe default; the only
    # other supported value is "redacted_text" (no raw files in either mode).
    EXTERNAL_LLM_MODE: str = os.getenv("EXTERNAL_LLM_MODE", "disabled")

    # PHI vault envelope encryption. Provider: "local" or "aws_kms".
    PHI_VAULT_PROVIDER: str = os.getenv("PHI_VAULT_PROVIDER", "local")
    PHI_VAULT_ACTIVE_KEY_ID: str = os.getenv("PHI_VAULT_ACTIVE_KEY_ID", "")
    # JSON object: {"v1": "<64 hex chars>", "v2": "<64 hex chars>"}
    PHI_VAULT_LOCAL_KEYS: str = os.getenv("PHI_VAULT_LOCAL_KEYS", "")
    PHI_VAULT_KMS_KEY_ID: str = os.getenv("PHI_VAULT_KMS_KEY_ID", "")
    PHI_VAULT_KMS_REGION: str = os.getenv("PHI_VAULT_KMS_REGION", "")
    PHI_VAULT_KMS_ENDPOINT_URL: str = os.getenv("PHI_VAULT_KMS_ENDPOINT_URL", "")
```

2. Add `boto3>=1.34.0` to `requirements.txt` near `google-genai`.

3. In `tests/conftest.py`, import `json` and add **before any `app.*` import**. Use assignment, not `setdefault`, so a developer's real KMS/LLM environment can never leak into tests:

```python
os.environ["EXTERNAL_LLM_MODE"] = "disabled"
os.environ["PHI_VAULT_PROVIDER"] = "local"
os.environ["PHI_VAULT_ACTIVE_KEY_ID"] = "test-v1"
os.environ["PHI_VAULT_LOCAL_KEYS"] = json.dumps(
    {"test-v1": "11" * 32, "test-v2": "22" * 32}
)
```

4. Extend `.env.example`:

```dotenv
# External LLM: disabled | redacted_text
# redacted_text still sends no raw files; disabled is required for strict zero-egress deployments.
EXTERNAL_LLM_MODE=disabled

# PHI vault: local versioned keys (development) or aws_kms (production)
PHI_VAULT_PROVIDER=local
PHI_VAULT_ACTIVE_KEY_ID=v1
# Generate each value with: python -c "import secrets; print(secrets.token_hex(32))"
PHI_VAULT_LOCAL_KEYS='{"v1":"REPLACE_WITH_64_HEX_CHARS"}'

# Production AWS KMS alternative:
# PHI_VAULT_PROVIDER=aws_kms
# PHI_VAULT_KMS_KEY_ID=arn:aws:kms:ap-south-1:123456789012:key/...
# PHI_VAULT_KMS_REGION=ap-south-1
# PHI_VAULT_KMS_ENDPOINT_URL=   # optional LocalStack/private test endpoint
# AWS credentials come from the standard SDK chain (instance/task role), never this file.
```

5. Update the local `.env` with real values before starting the app (never commit it). Tests do not need this because `tests/conftest.py` injects isolated keys.

6. Verify configuration imports:

```bash
$PY -c "from app.core.config import settings; print(settings.EXTERNAL_LLM_MODE, settings.PHI_VAULT_PROVIDER)"
```

Run from `backend/` with `PYTHONPATH=.` if needed. Expected: `disabled local`.

**Commit:** `chore(phi): add external-LLM and vault configuration`

---

### Task 2: Repair de-identification before any LLM call

**Files:** `tests/test_phi_compliance.py`, `backend/app/services/deid_service.py`, `tests/test_pipeline.py`

#### RED — write failing tests

Create `tests/test_phi_compliance.py` with these tests:

```python
import pytest

from app.services.deid_service import DeIdentificationService


@pytest.fixture
def deid():
    return DeIdentificationService()


def test_redacts_direct_identifiers_but_preserves_lab_values(deid):
    text = (
        "Patient Name: Ramesh Kumar Sharma\n"
        "DOB: 14/05/1968\n"
        "Phone: +91 98765 43210\n"
        "Email: ramesh@example.com\n"
        "MRN: HSP/2026/00123\n"
        "Address: 12 MG Road\nPIN: 560001\n"
        "Platelet Count: 250000 /uL\n"
        "Hemoglobin: 13.5 g/dL"
    )
    clean, vault = deid.deidentify(text)

    for leaked in (
        "Ramesh Kumar Sharma", "14/05/1968", "98765 43210",
        "ramesh@example.com", "HSP/2026/00123", "12 MG Road",
        "560001",
    ):
        assert leaked not in clean
    assert "250000 /uL" in clean
    assert "13.5 g/dL" in clean
    assert len(vault) >= 6
    assert all(token.startswith("[PHI_") for token in vault)


def test_name_at_end_of_line_is_redacted(deid):
    clean, _ = deid.deidentify("Name: Sita Devi\nHemoglobin 12.1 g/dL")
    assert "Sita Devi" not in clean
    assert "Hemoglobin 12.1 g/dL" in clean


def test_bare_six_digit_lab_value_is_not_a_pincode(deid):
    clean, vault = deid.deidentify("Platelet Count 250000 /uL")
    assert "250000" in clean
    assert vault == {}


def test_labelled_pincode_is_redacted(deid):
    clean, _ = deid.deidentify("Address: 12 MG Road\nPIN: 560001")
    assert "560001" not in clean
    assert "12 MG Road" not in clean


def test_residual_categories_detects_unredacted_phi(deid):
    assert deid.residual_categories("Patient Name: Ramesh Kumar") == ["PATIENT_NAME"]
    assert deid.residual_categories("Hemoglobin 13.5 g/dL") == []


def test_reidentify_uses_vault_tokens(deid):
    clean, vault = deid.deidentify("Patient Name: Ramesh Kumar")
    assert deid.reidentify(clean, vault) == "Patient Name: Ramesh Kumar"
```

Update `tests/test_pipeline.py::test_phi_deidentification_dpdp` so it additionally asserts:

```python
assert "14/05/1968" not in sanitized
assert "Ramesh Kumar Sharma" not in sanitized
```

Run:

```bash
$PY -m pytest tests/test_phi_compliance.py -q
```

Expected RED: tests fail because DOB/email/address/PIN/end-of-line behavior is missing and `residual_categories` does not exist.

#### GREEN — replace `backend/app/services/deid_service.py`

Use span-based replacement rather than sequential `str.replace()` so overlapping matches cannot corrupt each other.

```python
import re
import uuid
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class _Rule:
    category: str
    pattern: str


@dataclass(frozen=True)
class _Detection:
    start: int
    end: int
    category: str
    value: str
    priority: int


class DeIdentificationService:
    """Local, deterministic PHI tokenisation.

    This is a defence-in-depth control, not a guarantee that arbitrary
    unstructured prose is anonymous. Strict zero-egress deployments must keep
    EXTERNAL_LLM_MODE=disabled.
    """

    RULES = (
        _Rule("ABHA", r"(?<!\d)(?P<value>\d{2}-\d{4}-\d{4}-\d{4})(?!\d)"),
        _Rule("ABHA_ADDRESS", r"\b(?P<value>[A-Za-z0-9._-]{4,30}@abdm)\b"),
        _Rule("AADHAAR", r"(?<!\d)(?P<value>[2-9]\d{3}[ -]?\d{4}[ -]?\d{4})(?!\d)"),
        _Rule("EMAIL", r"\b(?P<value>[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b"),
        _Rule("MRN", r"\b(?:MRN|UHID|Patient\s*ID|IPD\s*No|OPD\s*No|Accession\s*No|Lab\s*No|Invoice\s*No)\s*[:#\-]?\s*(?P<value>[A-Za-z0-9/-]{3,40})"),
        _Rule("DOB", r"\b(?:DOB|D\.O\.B\.?|Date\s+of\s+Birth|जन्म\s+तिथि)\s*[:\-]?\s*(?P<value>\d{1,2}[/.-]\d{1,2}[/.-](?:19|20)?\d{2})"),
        _Rule("DATE", r"(?<!\d)(?P<value>\d{1,2}[/.-]\d{1,2}[/.-](?:19|20)\d{2})(?!\d)"),
        _Rule("PATIENT_NAME", r"\b(?:patient\s*name|name|मरीज\s+का\s+नाम|रोगी\s+का\s+नाम)\s*[:\-]\s*(?P<value>[A-Za-z\u0900-\u097F .'\-]{2,80}?)(?=\s*(?:,|;|\||\n|\bAge\b|\bDOB\b|\bSex\b|\bGender\b|\bMRN\b|$))"),
        _Rule("PATIENT_NAME", r"\b(?:Mr|Mrs|Ms|Shri|Smt)\.?\s+(?P<value>[A-Za-z\u0900-\u097F]+(?:\s+[A-Za-z\u0900-\u097F]+){0,3})"),
        _Rule("DOCTOR_NAME", r"\b(?:Dr|Doctor)\.?\s+(?P<value>[A-Za-z\u0900-\u097F]+(?:\s+[A-Za-z\u0900-\u097F]+){0,3})"),
        _Rule("PHONE", r"(?<!\d)(?P<value>(?:\+91[-\s]?)?[6-9]\d{4}[-\s]?\d{5})(?!\d)"),
        _Rule("PHONE", r"(?<!\d)(?P<value>0\d{2,4}[-\s]?\d{6,8})(?!\d)"),
        _Rule("AGE", r"\b(?:Age|उम्र|आयु)\s*[:\-]?\s*(?P<value>\d{1,3})\s*(?:years?|yrs?|Y)?\b"),
        _Rule("SEX", r"\b(?:Sex|Gender|लिंग)\s*[:\-]?\s*(?P<value>Male|Female|Other|M|F|O|पुरुष|महिला)\b"),
        _Rule("ADDRESS", r"\b(?:Address|Addr|पता)\s*[:\-]\s*(?P<value>[^\n|]{3,160})"),
        _Rule("PINCODE", r"\b(?:PIN(?:\s*Code)?|Postal\s*Code|पिन(?:\s*कोड)?)\s*[:\-]?\s*(?P<value>[1-9]\d{5})\b"),
    )

    def _find_detections(self, text: str) -> List[_Detection]:
        found: List[_Detection] = []
        for priority, rule in enumerate(self.RULES):
            for match in re.finditer(rule.pattern, text, re.IGNORECASE):
                value = match.group("value")
                if value is None:
                    continue
                value = value.strip()
                if not value:
                    continue
                start, end = match.span("value")
                raw = match.group("value")
                leading = len(raw) - len(raw.lstrip())
                start += leading
                end = start + len(value)
                found.append(_Detection(start, end, rule.category, value, priority))

        # Earlier rule wins an exact overlap (DOB beats generic DATE; ABHA
        # beats email for *@abdm). Non-overlapping spans are all retained.
        found.sort(key=lambda d: (d.start, d.priority, -(d.end - d.start)))
        accepted: List[_Detection] = []
        last_end = -1
        for detection in found:
            if detection.start < last_end:
                continue
            accepted.append(detection)
            last_end = detection.end
        return accepted

    def residual_categories(self, text: str) -> List[str]:
        """Categories still detectable after redaction; values are never returned."""
        return sorted({d.category for d in self._find_detections(text)})

    def deidentify(self, text: str) -> Tuple[str, Dict[str, str]]:
        detections = self._find_detections(text)
        output: List[str] = []
        token_map: Dict[str, str] = {}
        cursor = 0
        for detection in detections:
            output.append(text[cursor:detection.start])
            token = f"[PHI_{detection.category}_{uuid.uuid4().hex.upper()}]"
            token_map[token] = detection.value
            output.append(token)
            cursor = detection.end
        output.append(text[cursor:])
        return "".join(output), token_map

    def reidentify(self, text: str, token_map: Dict[str, str]) -> str:
        restored = text
        for token, original in token_map.items():
            restored = restored.replace(token, original)
        return restored
```

Run:

```bash
$PY -m pytest tests/test_phi_compliance.py tests/test_pipeline.py::test_phi_deidentification_dpdp -q
```

Expected GREEN: all selected tests pass.

**Commit:** `fix(phi): apply DOB redaction and stop corrupting lab values`

---

### Task 3: Add a fail-closed external-LLM policy gate

**Files:** `backend/app/services/phi_gateway.py`, `tests/test_phi_compliance.py`

#### RED

Append:

```python
def test_external_llm_disabled_by_default(monkeypatch):
    from app.core.config import settings
    from app.services.phi_gateway import ExternalLLMBlocked, require_external_text_allowed

    monkeypatch.setattr(settings, "EXTERNAL_LLM_MODE", "disabled")
    with pytest.raises(ExternalLLMBlocked):
        require_external_text_allowed("Hemoglobin 13.5 g/dL")


def test_redacted_mode_allows_clean_text_and_blocks_residual_phi(monkeypatch):
    from app.core.config import settings
    from app.services.phi_gateway import ExternalLLMBlocked, require_external_text_allowed

    monkeypatch.setattr(settings, "EXTERNAL_LLM_MODE", "redacted_text")
    assert require_external_text_allowed("Hemoglobin 13.5 g/dL") == "Hemoglobin 13.5 g/dL"
    with pytest.raises(ExternalLLMBlocked) as exc:
        require_external_text_allowed("Patient Name: Ramesh Kumar")
    assert "Ramesh" not in str(exc.value)
    assert "PATIENT_NAME" in str(exc.value)


def test_unknown_external_mode_fails_closed(monkeypatch):
    from app.core.config import settings
    from app.services.phi_gateway import ExternalLLMBlocked, require_external_text_allowed

    monkeypatch.setattr(settings, "EXTERNAL_LLM_MODE", "send_everything")
    with pytest.raises(ExternalLLMBlocked):
        require_external_text_allowed("Hemoglobin 13.5")
```

Run and confirm RED (module does not exist).

#### GREEN — create `backend/app/services/phi_gateway.py`

```python
from app.core.config import settings
from app.services.deid_service import DeIdentificationService


VALID_EXTERNAL_LLM_MODES = {"disabled", "redacted_text"}


class ExternalLLMBlocked(RuntimeError):
    """Raised before any external request when policy or PHI checks fail."""


_deid = DeIdentificationService()


def external_llm_mode() -> str:
    mode = (settings.EXTERNAL_LLM_MODE or "disabled").strip().lower()
    if mode not in VALID_EXTERNAL_LLM_MODES:
        raise ExternalLLMBlocked("Invalid EXTERNAL_LLM_MODE; external request blocked.")
    return mode


def require_external_text_allowed(text: str) -> str:
    """Fail closed unless mode permits text and no direct identifier is detected.

    The exception contains categories only, never the matching PHI values.
    """
    mode = external_llm_mode()
    if mode == "disabled":
        raise ExternalLLMBlocked("External LLM is disabled by EXTERNAL_LLM_MODE.")
    if not isinstance(text, str):
        raise ExternalLLMBlocked("External LLM accepts text only.")
    categories = _deid.residual_categories(text)
    if categories:
        raise ExternalLLMBlocked(
            "Residual PHI detected; external request blocked: " + ", ".join(categories)
        )
    return text
```

Run:

```bash
$PY -m pytest tests/test_phi_compliance.py -q
```

Expected GREEN.

**Commit:** `feat(phi): add fail-closed external LLM policy gate`

---

### Task 4: Remove raw-document egress from Gemini and guard the final payload

**Files:** `backend/app/services/gemini_service.py`, `tests/test_document_extraction.py`, `tests/test_phi_compliance.py`

#### RED

In `tests/test_phi_compliance.py`, add:

```python
def test_gemini_source_has_no_raw_multimodal_transport():
    from pathlib import Path

    source = Path("backend/app/services/gemini_service.py").read_text(encoding="utf-8")
    assert "Part.from_bytes" not in source
    assert "Part.from_uri" not in source
    assert "files.upload" not in source
    assert "_attach_multimodal" not in source


def test_gemini_rejects_raw_file_path(tmp_path):
    from app.services.gemini_service import GeminiService

    path = tmp_path / "report.pdf"
    path.write_bytes(b"%PDF-1.7 secret")
    with pytest.raises(ValueError, match="Raw document"):
        GeminiService().extract_lab_parameters_from_document(
            file_path=str(path), ocr_text="Hemoglobin 13.5"
        )


def test_disabled_mode_never_calls_gemini(monkeypatch):
    from app.core.config import settings
    from app.services.gemini_service import GeminiService

    monkeypatch.setattr(settings, "EXTERNAL_LLM_MODE", "disabled")
    service = GeminiService()

    class ExplodingClient:
        class models:
            @staticmethod
            def generate_content(**kwargs):
                raise AssertionError("external call attempted")

    service._client = ExplodingClient()
    assert service.extract_lab_parameters_from_document(ocr_text="Hemoglobin 13.5") == []
    result = service.generate_clinical_insights(
        extracted_text="Hemoglobin 13.5", entities=[], risk_summary={}
    )
    assert result["model"] == "Clinical Rules Fallback Engine"


def test_clinical_insights_do_not_send_deidentified_free_text(monkeypatch):
    from app.core.config import settings
    from app.services.gemini_service import GeminiService

    monkeypatch.setattr(settings, "EXTERNAL_LLM_MODE", "redacted_text")
    service = GeminiService()

    class FakeResponse:
        text = '{"clinical_summary":"ok","key_abnormalities":[],"disease_probabilities":[],"potential_conditions":[],"patient_friendly_explanation":"ok","recommended_next_steps":[],"urgency_level":"Routine"}'

    class FakeModels:
        def __init__(self):
            self.calls = []

        def generate_content(self, **kwargs):
            self.calls.append(kwargs)
            return FakeResponse()

    class FakeClient:
        def __init__(self):
            self.models = FakeModels()

    fake = FakeClient()
    service._client = fake
    service.generate_clinical_insights(
        extracted_text="Patient Name: Ramesh Kumar",
        entities=[{"parameter_name": "Hemoglobin", "numeric_value": 13.5, "unit": "g/dL", "flag": "NORMAL"}],
        risk_summary={"composite_score": 10, "risk_tier": "Low"},
    )
    prompt = fake.models.calls[0]["contents"][0]
    assert "Ramesh" not in prompt
```

Run: expected RED (raw transport exists, raw path is accepted, free-text snippet is in the prompt).

#### GREEN

Edit `backend/app/services/gemini_service.py`:

1. Delete `_mime_for`, `_attach_multimodal`, and `_delete_uploads`. Delete the now-unused `io` import.
2. At the start of `extract_lab_parameters_from_document`, before the `try` block, add:

```python
        if file_path:
            raise ValueError(
                "Raw document transfer to an external LLM is disabled; pass redacted text only."
            )
```

Keep the `file_path` parameter only so the old call shape fails explicitly. Do not read or attach it.

3. Replace the multimodal attachment block and `finally` cleanup with text-only handling:

```python
            contents = [prompt]
            if ocr_text:
                contents.append(f"--- REDACTED REPORT TEXT ---\n{ocr_text[:24000]}")

            raw_text, used_model = self._generate_with_failover(
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                    response_schema=ExtractedReportSchema,
                ),
            )
```

Remove `uploaded_files` and the `finally` block. Log only `type(e).__name__`, not `e` (HTTP exceptions can contain request data).

4. In `_generate_with_failover`, before obtaining a client or entering the model loop, add:

```python
        from app.services.phi_gateway import ExternalLLMBlocked, require_external_text_allowed

        if any(not isinstance(part, str) for part in contents):
            raise ExternalLLMBlocked("Non-text Gemini payloads are disabled.")
        require_external_text_allowed("\n".join(contents))
```

Remove exception-message interpolation from failover logs; log only model name and `type(e).__name__`.

5. In `generate_clinical_insights`:
   - Keep the `extracted_text` parameter for caller compatibility, but remove the `--- REPORT RAW TEXT SNIPPET ---` section from the prompt. Do not send arbitrary OCR prose.
   - Keep the structured parameter summary and model-output block.
   - Log only the exception type in the fallback warning.

6. In `tests/test_document_extraction.py`:
   - Delete `test_gemini_large_file_uses_files_upload_and_deletes`, `test_gemini_small_pdf_attached_inline`, `test_gemini_tiff_converted_to_png_bytes`, and `test_multimodal_gate_only_for_low_confidence_visuals`.
   - Delete `_multimodal_needed` references.
   - Add a fixture that sets `settings.EXTERNAL_LLM_MODE = "redacted_text"` for the remaining Gemini tests that expect a call.
   - Keep the structured-schema and >4,000-character text-retention tests, now text-only.

Run:

```bash
$PY -m pytest tests/test_phi_compliance.py tests/test_document_extraction.py -q
```

Expected GREEN.

**Commit:** `feat(phi): remove raw-document egress from Gemini`

---

### Task 5: Implement envelope-key providers (local versioned keys + AWS KMS)

**Files:** `tests/test_phi_key_management.py`, `backend/app/core/key_management.py`

#### RED

Create `tests/test_phi_key_management.py`:

```python
import pytest
from cryptography.exceptions import InvalidTag

from app.core.key_management import (
    AWSKMSVaultKeyProvider,
    LocalVaultKeyProvider,
)


def test_local_envelope_roundtrip():
    provider = LocalVaultKeyProvider({"v1": "11" * 32}, "v1")
    material = provider.generate_data_key()
    assert len(material.plaintext) == 32
    assert material.key_id == "v1"
    assert material.plaintext not in material.wrapped
    assert provider.unwrap_data_key(material.wrapped, "v1") == material.plaintext


def test_local_key_rotation_rewraps_same_dek():
    keys = {"v1": "11" * 32, "v2": "22" * 32}
    old = LocalVaultKeyProvider(keys, "v1").generate_data_key()
    rotated = LocalVaultKeyProvider(keys, "v2").rewrap_data_key(old.wrapped, "v1")
    assert rotated.plaintext == old.plaintext
    assert rotated.key_id == "v2"
    assert rotated.wrapped != old.wrapped
    assert LocalVaultKeyProvider(keys, "v2").unwrap_data_key(rotated.wrapped, "v2") == old.plaintext


def test_unknown_local_key_fails_closed():
    provider = LocalVaultKeyProvider({"v1": "11" * 32}, "v1")
    with pytest.raises(KeyError):
        provider.unwrap_data_key(b"x" * 60, "missing")


def test_tampered_wrapped_dek_fails_authentication():
    provider = LocalVaultKeyProvider({"v1": "11" * 32}, "v1")
    material = provider.generate_data_key()
    tampered = material.wrapped[:-1] + bytes([material.wrapped[-1] ^ 1])
    with pytest.raises(InvalidTag):
        provider.unwrap_data_key(tampered, "v1")


def test_aws_kms_generate_and_rewrap_use_encryption_context(monkeypatch):
    calls = []

    class FakeKMS:
        def describe_key(self, **kwargs):
            calls.append(("describe", kwargs))
            return {"KeyMetadata": {"Arn": "arn:new"}}

        def generate_data_key(self, **kwargs):
            calls.append(("generate", kwargs))
            return {"Plaintext": b"k" * 32, "CiphertextBlob": b"wrapped-old", "KeyId": "arn:new"}

        def re_encrypt(self, **kwargs):
            calls.append(("rewrap", kwargs))
            return {"CiphertextBlob": b"wrapped-new", "KeyId": "arn:new"}

    monkeypatch.setattr("boto3.client", lambda *a, **k: FakeKMS())
    provider = AWSKMSVaultKeyProvider("alias/medreport-phi", "ap-south-1")
    assert provider.active_key_id == "arn:new"
    material = provider.generate_data_key()
    assert material.key_id == "arn:new"
    rotated = provider.rewrap_data_key(b"wrapped-old", "arn:old")
    assert rotated.key_id == "arn:new"
    assert rotated.plaintext is None
    assert calls[1][1]["EncryptionContext"] == AWSKMSVaultKeyProvider.CONTEXT
    assert calls[2][1]["SourceEncryptionContext"] == AWSKMSVaultKeyProvider.CONTEXT
    assert calls[2][1]["DestinationEncryptionContext"] == AWSKMSVaultKeyProvider.CONTEXT
```

Run: RED because the module is absent.

#### GREEN — create `backend/app/core/key_management.py`

```python
import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Optional

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from app.core.config import settings


@dataclass(frozen=True)
class DataKeyMaterial:
    plaintext: Optional[bytes]
    wrapped: bytes
    key_id: str


class VaultKeyProvider(ABC):
    name: str
    active_key_id: str

    @abstractmethod
    def generate_data_key(self) -> DataKeyMaterial:
        ...

    @abstractmethod
    def unwrap_data_key(self, wrapped: bytes, key_id: str) -> bytes:
        ...

    @abstractmethod
    def rewrap_data_key(self, wrapped: bytes, source_key_id: str) -> DataKeyMaterial:
        ...


class LocalVaultKeyProvider(VaultKeyProvider):
    """Versioned AES-256 KEKs for development/air-gapped installs.

    wrapped_dek = nonce(12) || AES-256-GCM(KEK, DEK, aad=key_id)
    """

    name = "local"

    def __init__(self, keys: Dict[str, str], active_key_id: str):
        if not keys:
            raise ValueError("PHI_VAULT_LOCAL_KEYS is empty.")
        if active_key_id not in keys:
            raise ValueError("PHI_VAULT_ACTIVE_KEY_ID is absent from PHI_VAULT_LOCAL_KEYS.")
        self.active_key_id = active_key_id
        self._keys: Dict[str, bytes] = {}
        for key_id, hex_key in keys.items():
            try:
                key = bytes.fromhex(hex_key)
            except ValueError as exc:
                raise ValueError(f"PHI vault key {key_id!r} is not valid hex.") from exc
            if len(key) != 32:
                raise ValueError(f"PHI vault key {key_id!r} must be 32 bytes.")
            self._keys[key_id] = key

    @staticmethod
    def _aad(key_id: str) -> bytes:
        return f"medreport-ai/phi-vault/kek/{key_id}".encode("utf-8")

    def _wrap(self, key_id: str, dek: bytes) -> bytes:
        nonce = os.urandom(12)
        return nonce + AESGCM(self._keys[key_id]).encrypt(nonce, dek, self._aad(key_id))

    def generate_data_key(self) -> DataKeyMaterial:
        dek = os.urandom(32)
        return DataKeyMaterial(dek, self._wrap(self.active_key_id, dek), self.active_key_id)

    def unwrap_data_key(self, wrapped: bytes, key_id: str) -> bytes:
        if key_id not in self._keys:
            raise KeyError(f"No local PHI vault key configured for {key_id!r}.")
        if len(wrapped) < 29:
            raise ValueError("Wrapped PHI vault data key is truncated.")
        return AESGCM(self._keys[key_id]).decrypt(wrapped[:12], wrapped[12:], self._aad(key_id))

    def rewrap_data_key(self, wrapped: bytes, source_key_id: str) -> DataKeyMaterial:
        dek = self.unwrap_data_key(wrapped, source_key_id)
        return DataKeyMaterial(dek, self._wrap(self.active_key_id, dek), self.active_key_id)


class AWSKMSVaultKeyProvider(VaultKeyProvider):
    """AWS KMS envelope encryption; no PHI is sent to KMS, only data keys."""

    name = "aws_kms"
    CONTEXT = {"app": "medreport-ai", "purpose": "phi-token-vault"}

    def __init__(self, key_id: str, region: str, endpoint_url: str = ""):
        import boto3

        if not key_id or not region:
            raise ValueError("PHI_VAULT_KMS_KEY_ID and PHI_VAULT_KMS_REGION are required.")
        kwargs = {"region_name": region}
        if endpoint_url:
            kwargs["endpoint_url"] = endpoint_url
        self._kms = boto3.client("kms", **kwargs)
        # Store the resolved ARN, not a mutable alias, so decrypt/rotation keeps
        # using the exact key that wrapped the DEK even if the alias moves.
        self.active_key_id = self._kms.describe_key(KeyId=key_id)["KeyMetadata"]["Arn"]

    def generate_data_key(self) -> DataKeyMaterial:
        response = self._kms.generate_data_key(
            KeyId=self.active_key_id,
            KeySpec="AES_256",
            EncryptionContext=self.CONTEXT,
        )
        return DataKeyMaterial(
            response["Plaintext"],
            bytes(response["CiphertextBlob"]),
            self.active_key_id,
        )

    def unwrap_data_key(self, wrapped: bytes, key_id: str) -> bytes:
        response = self._kms.decrypt(
            CiphertextBlob=wrapped,
            KeyId=key_id,
            EncryptionContext=self.CONTEXT,
        )
        return response["Plaintext"]

    def rewrap_data_key(self, wrapped: bytes, source_key_id: str) -> DataKeyMaterial:
        response = self._kms.re_encrypt(
            CiphertextBlob=wrapped,
            SourceKeyId=source_key_id,
            DestinationKeyId=self.active_key_id,
            SourceEncryptionContext=self.CONTEXT,
            DestinationEncryptionContext=self.CONTEXT,
        )
        return DataKeyMaterial(
            None,
            bytes(response["CiphertextBlob"]),
            self.active_key_id,
        )


@lru_cache(maxsize=1)
def get_key_provider() -> VaultKeyProvider:
    provider = (settings.PHI_VAULT_PROVIDER or "local").strip().lower()
    if provider == "local":
        if not settings.PHI_VAULT_LOCAL_KEYS:
            raise RuntimeError("PHI_VAULT_LOCAL_KEYS must be configured for the local vault provider.")
        try:
            keys = json.loads(settings.PHI_VAULT_LOCAL_KEYS)
        except json.JSONDecodeError as exc:
            raise RuntimeError("PHI_VAULT_LOCAL_KEYS is not valid JSON.") from exc
        return LocalVaultKeyProvider(keys, settings.PHI_VAULT_ACTIVE_KEY_ID)
    if provider == "aws_kms":
        return AWSKMSVaultKeyProvider(
            settings.PHI_VAULT_KMS_KEY_ID,
            settings.PHI_VAULT_KMS_REGION,
            settings.PHI_VAULT_KMS_ENDPOINT_URL,
        )
    raise RuntimeError(f"Unsupported PHI_VAULT_PROVIDER: {provider!r}")
```

Run:

```bash
$PY -m pytest tests/test_phi_key_management.py -q
```

Expected GREEN.

**Commit:** `feat(phi): add envelope key providers for vault encryption`

---

### Task 6: Add the encrypted database vault and audited re-identification

**Files:** `backend/app/models/entities.py`, `backend/app/migrations/001_phi_token_vault.sql`, `backend/app/services/phi_vault_service.py`, `tests/test_phi_vault.py`

#### RED

Create `tests/test_phi_vault.py`:

```python
import json
import uuid

import pytest
from sqlalchemy import inspect

from app.core.database import SessionLocal
from app.core.key_management import LocalVaultKeyProvider
from app.models.entities import AuditLog, LabReport, Patient, PHITokenVault, User
from app.services.phi_vault_service import PHIVaultService


@pytest.fixture
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def make_report(db):
    suffix = uuid.uuid4().hex[:10]
    user = User(
        full_name="Vault Tester",
        email=f"vault-{suffix}@example.test",
        password_hash="x",
        role="doctor",
    )
    db.add(user)
    db.flush()
    patient = Patient(user_id=user.user_id, hospital_mrn=f"MRN-{suffix}", sex="F")
    db.add(patient)
    db.flush()
    report = LabReport(
        patient_id=patient.patient_id,
        uploaded_by=user.user_id,
        file_uri=f"/tmp/{suffix}.enc",
        original_filename="report.txt",
        status="QUEUED",
    )
    db.add(report)
    db.commit()
    return report, user


def test_vault_table_has_no_plaintext_columns():
    columns = set(inspect(PHITokenVault).columns.keys())
    assert {"ciphertext", "wrapped_dek", "kek_id", "key_provider"} <= columns
    assert "plaintext" not in columns
    assert "token_map" not in columns
    assert "deidentified_text" not in columns


def test_roundtrip_ciphertext_and_reidentification_are_safe(db):
    report, user = make_report(db)
    provider = LocalVaultKeyProvider({"test-v1": "11" * 32}, "test-v1")
    service = PHIVaultService(provider=provider)
    token_map = {"[PHI_PATIENT_NAME_ABCDEF0123456789ABCDEF0123456789]": "Ramesh Kumar"}
    clean = "Patient Name: [PHI_PATIENT_NAME_ABCDEF0123456789ABCDEF0123456789]"

    service.store(db, report.report_id, clean, token_map)
    db.commit()

    row = db.query(PHITokenVault).filter_by(report_id=report.report_id).one()
    assert row.token_count == 1
    assert row.key_provider == "local"
    assert row.kek_id == "test-v1"
    assert b"Ramesh Kumar" not in row.ciphertext
    assert b"Patient Name" not in row.ciphertext

    restored = service.reidentify_report(
        db, report.report_id, actor_id=user.user_id, purpose="treatment-review"
    )
    assert restored == "Patient Name: Ramesh Kumar"

    audit = db.query(AuditLog).filter_by(action_type="PHI_REIDENTIFY").order_by(
        AuditLog.timestamp.desc()
    ).first()
    assert audit is not None
    serialized = json.dumps(audit.details)
    assert "Ramesh" not in serialized
    assert "treatment-review" in serialized


def test_reidentify_arbitrary_text_uses_persisted_tokens(db):
    report, user = make_report(db)
    service = PHIVaultService(LocalVaultKeyProvider({"test-v1": "11" * 32}, "test-v1"))
    token = "[PHI_PHONE_ABCDEF0123456789ABCDEF0123456789]"
    service.store(db, report.report_id, f"Phone: {token}", {token: "9876543210"})
    db.commit()
    result = service.reidentify_text(
        db, report.report_id, f"Call {token}", actor_id=user.user_id, purpose="callback"
    )
    assert result == "Call 9876543210"


def test_reidentify_rejects_free_text_purpose(db):
    report, user = make_report(db)
    service = PHIVaultService(LocalVaultKeyProvider({"test-v1": "11" * 32}, "test-v1"))
    service.store(db, report.report_id, "Hemoglobin 13.5", {})
    db.commit()
    with pytest.raises(ValueError, match="short audit code"):
        service.reidentify_report(
            db, report.report_id, actor_id=user.user_id, purpose="Ramesh Kumar"
        )


def test_rotation_changes_only_wrapped_dek(db):
    from app.services.phi_key_rotation import rotate_phi_vault_keys

    report, user = make_report(db)
    keys = {"test-v1": "11" * 32, "test-v2": "22" * 32}
    service_v1 = PHIVaultService(LocalVaultKeyProvider(keys, "test-v1"))
    token = "[PHI_PATIENT_NAME_ABCDEF0123456789ABCDEF0123456789]"
    service_v1.store(db, report.report_id, f"Name: {token}", {token: "Sita Devi"})
    db.commit()

    row = db.query(PHITokenVault).filter_by(report_id=report.report_id).one()
    original_ciphertext = bytes(row.ciphertext)
    assert row.kek_id == "test-v1"

    rotated = rotate_phi_vault_keys(db, LocalVaultKeyProvider(keys, "test-v2"))
    assert rotated == 1
    db.refresh(row)
    assert row.kek_id == "test-v2"
    assert row.rotated_at is not None
    assert bytes(row.ciphertext) == original_ciphertext

    service_v2 = PHIVaultService(LocalVaultKeyProvider(keys, "test-v2"))
    assert service_v2.reidentify_report(
        db, report.report_id, actor_id=user.user_id, purpose="rotation-verification"
    ) == "Name: Sita Devi"


def test_missing_key_fails_closed(db):
    report, _ = make_report(db)
    service = PHIVaultService(LocalVaultKeyProvider({"test-v1": "11" * 32}, "test-v1"))
    service.store(db, report.report_id, "Hemoglobin 13.5", {})
    db.commit()
    row = db.query(PHITokenVault).filter_by(report_id=report.report_id).one()
    row.kek_id = "removed-key"
    db.commit()
    with pytest.raises(KeyError):
        service.reidentify_report(db, report.report_id, actor_id="test", purpose="test")
```

Run: RED because model/service/rotation module do not exist.

#### GREEN — model and DDL

In `backend/app/models/entities.py`, import `LargeBinary` and add:

```python
class PHITokenVault(Base):
    """Encrypted per-report de-identified text and reversible token map.

    ciphertext = nonce(12) || AES-256-GCM(DEK, JSON payload, aad=report_id).
    The DEK is wrapped by the configured local KEK or AWS KMS key. No plaintext
    PHI, token map, or de-identified document is stored in a queryable column.
    """

    __tablename__ = "phi_token_vault"

    vault_id = Column(String(36), primary_key=True, default=gen_uuid)
    report_id = Column(
        String(36),
        ForeignKey("lab_reports.report_id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    ciphertext = Column(LargeBinary, nullable=False)
    wrapped_dek = Column(LargeBinary, nullable=False)
    key_provider = Column(String(32), nullable=False)
    kek_id = Column(String(255), nullable=False, index=True)
    token_count = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime(timezone=True), default=utc_now)
    rotated_at = Column(DateTime(timezone=True), nullable=True)

    report = relationship("LabReport", back_populates="phi_vault", uselist=False)
```

Add to `LabReport`:

```python
    phi_vault = relationship(
        "PHITokenVault",
        back_populates="report",
        uselist=False,
        cascade="all, delete-orphan",
    )
```

Create `backend/app/migrations/001_phi_token_vault.sql`:

```sql
CREATE TABLE IF NOT EXISTS phi_token_vault (
    vault_id VARCHAR(36) PRIMARY KEY,
    report_id VARCHAR(36) NOT NULL UNIQUE REFERENCES lab_reports(report_id) ON DELETE CASCADE,
    ciphertext BYTEA NOT NULL,
    wrapped_dek BYTEA NOT NULL,
    key_provider VARCHAR(32) NOT NULL,
    kek_id VARCHAR(255) NOT NULL,
    token_count INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    rotated_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS ix_phi_token_vault_report_id ON phi_token_vault(report_id);
CREATE INDEX IF NOT EXISTS ix_phi_token_vault_kek_id ON phi_token_vault(kek_id);
```

#### GREEN — vault service

Create `backend/app/services/phi_vault_service.py`:

```python
import json
import os
import re
from typing import Dict, Optional

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from sqlalchemy.orm import Session

from app.core.key_management import VaultKeyProvider, get_key_provider
from app.models.entities import PHITokenVault
from app.services.audit_service import AuditLogService


_PURPOSE_CODE = re.compile(r"[a-z0-9][a-z0-9_-]{2,63}")


class PHIVaultService:
    """Envelope-encrypted, database-backed de-identification vault."""

    PAYLOAD_VERSION = 1

    def __init__(self, provider: Optional[VaultKeyProvider] = None):
        self._provider = provider

    @property
    def provider(self) -> VaultKeyProvider:
        if self._provider is None:
            self._provider = get_key_provider()
        return self._provider

    @staticmethod
    def _aad(report_id: str) -> bytes:
        return f"medreport-ai/phi-vault/v1/report/{report_id}".encode("utf-8")

    def store(
        self,
        db: Session,
        report_id: str,
        deidentified_text: str,
        token_map: Dict[str, str],
    ) -> PHITokenVault:
        payload = json.dumps(
            {
                "version": self.PAYLOAD_VERSION,
                "deidentified_text": deidentified_text,
                "tokens": token_map,
            },
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")

        material = self.provider.generate_data_key()
        nonce = os.urandom(12)
        ciphertext = nonce + AESGCM(material.plaintext).encrypt(
            nonce, payload, self._aad(report_id)
        )

        row = db.query(PHITokenVault).filter_by(report_id=report_id).one_or_none()
        if row is None:
            row = PHITokenVault(report_id=report_id)
            db.add(row)
        row.ciphertext = ciphertext
        row.wrapped_dek = material.wrapped
        row.key_provider = self.provider.name
        row.kek_id = material.key_id
        row.token_count = len(token_map)
        row.rotated_at = None
        db.flush()
        return row

    def _load_payload(self, db: Session, report_id: str) -> dict:
        row = db.query(PHITokenVault).filter_by(report_id=report_id).one_or_none()
        if row is None:
            raise KeyError("No PHI vault exists for this report.")
        if row.key_provider != self.provider.name:
            raise ValueError("PHI vault provider does not match current configuration.")
        dek = self.provider.unwrap_data_key(row.wrapped_dek, row.kek_id)
        blob = bytes(row.ciphertext)
        if len(blob) < 29:
            raise ValueError("PHI vault ciphertext is truncated.")
        plaintext = AESGCM(dek).decrypt(blob[:12], blob[12:], self._aad(report_id))
        payload = json.loads(plaintext.decode("utf-8"))
        if payload.get("version") != self.PAYLOAD_VERSION:
            raise ValueError("Unsupported PHI vault payload version.")
        return payload

    @staticmethod
    def _restore(text: str, token_map: Dict[str, str]) -> str:
        restored = text
        for token, original in token_map.items():
            restored = restored.replace(token, original)
        return restored

    @staticmethod
    def _purpose_code(purpose: str) -> str:
        if not isinstance(purpose, str) or not _PURPOSE_CODE.fullmatch(purpose):
            raise ValueError("purpose must be a short audit code, not free text.")
        return purpose

    def reidentify_text(
        self,
        db: Session,
        report_id: str,
        text: str,
        *,
        actor_id: str,
        purpose: str,
    ) -> str:
        purpose = self._purpose_code(purpose)
        payload = self._load_payload(db, report_id)
        token_map = payload["tokens"]
        restored = self._restore(text, token_map)
        AuditLogService.log_event(
            db,
            action_type="PHI_REIDENTIFY",
            resource_ref=f"report:{report_id}",
            actor_id=actor_id,
            details={"tokens_count": len(token_map), "purpose": purpose},
        )
        return restored

    def reidentify_report(
        self,
        db: Session,
        report_id: str,
        *,
        actor_id: str,
        purpose: str,
    ) -> str:
        purpose = self._purpose_code(purpose)
        payload = self._load_payload(db, report_id)
        restored = self._restore(payload["deidentified_text"], payload["tokens"])
        AuditLogService.log_event(
            db,
            action_type="PHI_REIDENTIFY",
            resource_ref=f"report:{report_id}",
            actor_id=actor_id,
            details={"tokens_count": len(payload["tokens"]), "purpose": purpose},
        )
        return restored
```

`backend/app/services/phi_key_rotation.py` is added in Task 8; the rotation test will remain RED until then. To keep this task independently green, create the module now with the implementation shown in Task 8, or run the vault tests excluding `test_rotation_changes_only_wrapped_dek` and finish it in Task 8.

Run:

```bash
$PY -m pytest tests/test_phi_vault.py -q -k "not rotation"
```

Expected GREEN.

**Commit:** `feat(phi): persist encrypted de-identified text and tokens`

---

### Task 7: Wire the vault and text-only boundary into the pipeline

**Files:** `backend/app/services/pipeline_worker.py`, `tests/test_phi_compliance.py`, `tests/test_document_extraction.py`

#### RED

Add `import os` and `import uuid` at the top of `tests/test_phi_compliance.py`, then add this helper and these two tests:

```python
def _seed_pipeline_report(db, tmp_path):
    from app.core.encryption import encrypt_file_data
    from app.models.entities import AnalysisJob, LabReport, Patient, User

    suffix = uuid.uuid4().hex[:10]
    report_id = f"phi-{suffix}"
    user = User(
        full_name="Pipeline Tester",
        email=f"pipeline-{suffix}@example.test",
        password_hash="x",
        role="doctor",
    )
    db.add(user)
    db.flush()
    patient = Patient(user_id=user.user_id, hospital_mrn=f"MRN-PIPE-{suffix}", sex="F")
    db.add(patient)
    db.flush()
    enc_path = tmp_path / f"{report_id}.enc"
    enc_path.write_bytes(
        encrypt_file_data(b"Patient Name: Ramesh Kumar\nHemoglobin 13.5 g/dL")
    )
    report = LabReport(
        report_id=report_id,
        patient_id=patient.patient_id,
        uploaded_by=user.user_id,
        file_uri=str(enc_path),
        original_filename="report.txt",
        ocr_lang="eng",
        status="QUEUED",
    )
    db.add(report)
    db.add(AnalysisJob(report_id=report_id))
    db.commit()
    return report_id, str(enc_path)


def _patch_pipeline_for_phi_test(monkeypatch, worker):
    monkeypatch.setattr(worker.ocr_service, "extract_text_from_file", lambda *a, **k: {
        "text": "Patient Name: Ramesh Kumar\nHemoglobin 13.5 g/dL",
        "confidence": 96.0,
        "page_count": 1,
        "page_confidences": [96.0],
        "extractor_mode": "plain_text",
        "is_flagged": False,
        "qc_reason": None,
    })
    monkeypatch.setattr(worker.ner_service, "extract_entities", lambda text: [{
        "entity_type": "LAB_PARAMETER",
        "parameter_name": "Hemoglobin",
        "raw_value": "13.5",
        "numeric_value": 13.5,
        "unit": "g/dL",
        "reference_low": 12.0,
        "reference_high": 17.5,
        "flag": "NORMAL",
        "confidence": 0.96,
        "char_offset_start": 0,
        "char_offset_end": 10,
        "icd10_code": None,
        "snomed_rxnorm": "718-7",
    }])
    monkeypatch.setattr(worker.risk_service, "calculate_hybrid_risk", lambda entities: {
        "rule_score": 5.0,
        "xgb_score": 5.0,
        "composite_score": 5.0,
        "risk_tier": "Low",
        "rule_triggers": [],
        "shap_explanations": [],
        "critical_alerts": [],
    })
    monkeypatch.setattr(worker.disease_ml_service, "run_inference", lambda **kwargs: {
        "schema_version": "2.0",
        "models": {},
        "rollup": {"triage_level": "routine", "drivers": []},
        "dengue": None,
        "malaria": None,
    })
    monkeypatch.setattr(
        worker.gemini_service,
        "generate_clinical_insights",
        lambda **kwargs: {"success": False},
    )


def test_pipeline_persists_vault_before_text_only_gemini(monkeypatch, tmp_path):
    import app.services.pipeline_worker as worker
    from app.core.database import SessionLocal
    from app.models.entities import PHITokenVault

    db = SessionLocal()
    try:
        report_id, enc_path = _seed_pipeline_report(db, tmp_path)
    finally:
        db.close()

    events = []
    real_store = worker.phi_vault_service.store

    def recording_store(*args, **kwargs):
        events.append("vault")
        return real_store(*args, **kwargs)

    monkeypatch.setattr(worker.phi_vault_service, "store", recording_store)
    _patch_pipeline_for_phi_test(monkeypatch, worker)

    def fake_extract(**kwargs):
        events.append("gemini")
        assert "file_path" not in kwargs or kwargs["file_path"] is None
        assert "Ramesh Kumar" not in kwargs["ocr_text"]
        assert "[PHI_PATIENT_NAME_" in kwargs["ocr_text"]
        return []

    monkeypatch.setattr(
        worker.gemini_service, "extract_lab_parameters_from_document", fake_extract
    )

    result = worker.process_report_pipeline(report_id)
    assert result["success"] is True, result
    assert events[:2] == ["vault", "gemini"]

    db = SessionLocal()
    try:
        row = db.query(PHITokenVault).filter_by(report_id=report_id).one()
        assert row.token_count >= 1
        assert b"Ramesh Kumar" not in bytes(row.ciphertext)
    finally:
        db.close()
    assert not os.path.exists(f"{enc_path}.txt")


def test_pipeline_vault_failure_blocks_external_llm(monkeypatch, tmp_path):
    import app.services.pipeline_worker as worker
    from app.core.database import SessionLocal

    db = SessionLocal()
    try:
        report_id, enc_path = _seed_pipeline_report(db, tmp_path)
    finally:
        db.close()

    _patch_pipeline_for_phi_test(monkeypatch, worker)

    def fail_store(*args, **kwargs):
        raise RuntimeError("vault down")

    monkeypatch.setattr(worker.phi_vault_service, "store", fail_store)
    called = []
    monkeypatch.setattr(
        worker.gemini_service,
        "extract_lab_parameters_from_document",
        lambda **kwargs: called.append(kwargs),
    )

    result = worker.process_report_pipeline(report_id)
    assert result["success"] is False
    assert "vault down" in result["error"]
    assert called == []
    assert not os.path.exists(f"{enc_path}.txt")
```

Run: RED because the pipeline still passes `temp_path` in the multimodal path and never stores a vault.

#### GREEN

Edit `backend/app/services/pipeline_worker.py`:

1. Import `PHIVaultService`; instantiate `phi_vault_service = PHIVaultService()`.
2. Delete `_multimodal_needed()`.
3. Immediately after `deid_text, token_vault = deid_service.deidentify(...)`, persist the vault **before** NER and Gemini:

```python
            phi_vault_service.store(
                db,
                report_id=report_id,
                deidentified_text=deid_text,
                token_map=token_vault,
            )
```

4. Replace the Gemini extraction call with:

```python
                    gemini_entities = gemini_service.extract_lab_parameters_from_document(
                        ocr_text=deid_text
                    )
```

There must be no `file_path` argument.

5. Change the Gemini exception print to `print(f"Gemini document lab extraction failed ({type(ge).__name__})")`.
6. Ensure vault errors propagate to the outer `except` (which marks the report `FAILED`) rather than being swallowed by the Gemini `try/except`. The vault write belongs outside the Gemini `try` block.

Run:

```bash
$PY -m pytest tests/test_phi_compliance.py tests/test_document_extraction.py tests/test_phi_vault.py -q -k "not rotation"
```

Expected GREEN.

**Commit:** `feat(phi): persist vault before text-only LLM processing`

---

### Task 8: Add key rotation service and operator command

**Files:** `backend/app/services/phi_key_rotation.py`, `backend/app/cli/__init__.py`, `backend/app/cli/rotate_phi_vault.py`, `tests/test_phi_vault.py`

#### RED

`test_rotation_changes_only_wrapped_dek` from Task 6 is the failing test. Add:

```python
def test_rotation_ignores_rows_already_on_active_key(db):
    from app.services.phi_key_rotation import rotate_phi_vault_keys
    report, _ = make_report(db)
    provider = LocalVaultKeyProvider({"test-v1": "11" * 32}, "test-v1")
    PHIVaultService(provider).store(db, report.report_id, "Hemoglobin 13.5", {})
    db.commit()
    assert rotate_phi_vault_keys(db, provider) == 0
```

Run and confirm RED.

#### GREEN

Create `backend/app/services/phi_key_rotation.py`:

```python
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy.orm import Session

from app.core.key_management import VaultKeyProvider, get_key_provider
from app.models.entities import PHITokenVault


def rotate_phi_vault_keys(
    db: Session,
    provider: Optional[VaultKeyProvider] = None,
    batch_size: int = 100,
) -> int:
    """Re-wrap vault DEKs to the active KEK/KMS key without touching ciphertext."""
    provider = provider or get_key_provider()
    rotated_count = 0

    while True:
        rows = (
            db.query(PHITokenVault)
            .filter(
                PHITokenVault.key_provider == provider.name,
                PHITokenVault.kek_id != provider.active_key_id,
            )
            .limit(batch_size)
            .all()
        )
        if not rows:
            break
        for row in rows:
            material = provider.rewrap_data_key(bytes(row.wrapped_dek), row.kek_id)
            row.wrapped_dek = material.wrapped
            row.kek_id = material.key_id
            row.rotated_at = datetime.now(timezone.utc)
        db.commit()
        rotated_count += len(rows)

    return rotated_count
```

Create `backend/app/cli/__init__.py` (empty), then `backend/app/cli/rotate_phi_vault.py`:

```python
from app.core.database import SessionLocal
from app.services.phi_key_rotation import rotate_phi_vault_keys


def main() -> None:
    db = SessionLocal()
    try:
        count = rotate_phi_vault_keys(db)
        print(f"Re-wrapped {count} PHI vault data key(s) to the active key.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
```

Run:

```bash
$PY -m pytest tests/test_phi_vault.py -q
```

Expected GREEN, including rotation tests.

Operator procedure (run from `backend/` with the app environment loaded):

```bash
# 1. Add the new key while retaining old keys in PHI_VAULT_LOCAL_KEYS (or point
#    PHI_VAULT_KMS_KEY_ID at the new KMS key), then set it active.
$PY -m app.cli.rotate_phi_vault
# Expected: Re-wrapped N PHI vault data key(s) to the active key.

# 2. Verify only the active key remains (read-only SQL):
# SELECT key_provider, kek_id, COUNT(*) FROM phi_token_vault GROUP BY 1, 2;
```

For AWS KMS, keep the old KMS key enabled until every row is re-wrapped and verified. AWS automatic rotation of one KMS key is transparent and does not require this command; this command is for explicit rotation to a new key ID/ARN. IAM needs only `kms:GenerateDataKey`, `kms:Decrypt`, `kms:ReEncrypt*`, and `kms:DescribeKey` on the approved keys.

**Commit:** `feat(phi): add KMS-backed vault key rotation`

---

### Task 9: Validate startup configuration and update documentation

**Files:** `backend/app/main.py`, `.env.example`, `docs/*.md`, `DOCUMENTATION.md`

1. In `backend/app/main.py` lifespan, fail fast on invalid security settings before serving:

```python
    from app.core.key_management import get_key_provider
    from app.services.phi_gateway import external_llm_mode

    get_key_provider()
    external_llm_mode()
```

Do not log key material. A missing/malformed vault key must stop startup.

2. Update `docs/12-security-compliance.md`:
   - Mark raw-document multimodal egress removed.
   - Mark DOB applied and bare six-digit lab values preserved.
   - Mark the vault encrypted/DB-backed with KMS/local envelope encryption and rotation.
   - Keep the explicit residual limitation: regex/local NER cannot prove arbitrary free-text anonymity; `disabled` is the strict zero-egress mode.
   - Remove the old "vault is in-memory" and "multimodal before de-identification" claims.

3. Update `docs/07-gemini-integration.md`:
   - Both Gemini operations are text-only.
   - `redacted_text` is opt-in and guarded; `disabled` is the safe default.
   - This API-key integration is not represented as a BAA/enterprise zero-retention endpoint.

4. Update `docs/06-clinical-services.md`, `docs/05-report-pipeline.md`, and `DOCUMENTATION.md` with the order:

```text
encrypted upload -> local OCR -> local de-identification -> encrypted vault write
-> local clinical NER -> residual-PHI gate -> optional text-only Gemini
-> risk/ML -> audit
```

5. Update `docs/03-data-models.md` with `phi_token_vault` and change the table count from 11 to 12; update `docs/01-system-overview.md` and `docs/14-deployment.md` with `EXTERNAL_LLM_MODE`, `PHI_VAULT_*`, the rotation command, and AWS IAM requirements.

6. Search for stale claims and ensure none remain:

```bash
grep -RniE "vault is in-memory|in-memory only|before de-identification|raw decrypted document|PATTERNS\[\"DOB\"\] is never applied" docs DOCUMENTATION.md || true
```

Expected: no matches (or only a clearly marked historical changelog entry).

**Commit:** `docs(phi): document zero-egress boundary and encrypted vault`

---

### Task 10: Full verification and security regression checks

1. Run the complete suite:

```bash
$PY -m pytest tests -q
```

Expected: all tests pass, `0 failed`.

2. Confirm the raw multimodal transport is gone:

```bash
grep -RniE "Part\.from_bytes|Part\.from_uri|files\.upload|_multimodal_needed|file_path=temp_path" backend/app || true
```

Expected: no matches.

3. Confirm no plaintext vault fields are declared:

```bash
$PY - <<'PY'
from app.models.entities import PHITokenVault
cols = set(PHITokenVault.__table__.columns.keys())
assert "ciphertext" in cols and "wrapped_dek" in cols
assert not {"plaintext", "token_map", "deidentified_text", "original_value"} & cols
print("vault schema ok")
PY
```

Expected: `vault schema ok`.

4. Run a focused end-to-end test of a text report with `EXTERNAL_LLM_MODE=disabled` and assert:
   - local OCR/NER still yields entities;
   - no network client is invoked;
   - the report reaches `COMPLETED` or `MANUAL_REVIEW`, not `FAILED`;
   - vault row exists and can be re-identified through the service.

5. Run the same path with `EXTERNAL_LLM_MODE=redacted_text`, fake Gemini transport, and a report containing `Patient Name: Ramesh Kumar`, DOB, phone, Aadhaar, address, and `Platelet Count 250000`. Assert:
   - outbound text contains none of the direct identifiers;
   - `250000` survives redaction;
   - residual-PHI guard blocks a deliberately unredacted payload;
   - no raw file argument exists anywhere in the call.

6. `git diff --check` and `git status --short` before each commit. Never commit `.env`, local key material, `storage/`, or generated vault data.

## Tests / validation matrix

| Requirement | Test |
|---|---|
| DOB, names, phone, email, MRN, address, PIN redacted | `tests/test_phi_compliance.py::test_redacts_direct_identifiers_but_preserves_lab_values` |
| Six-digit lab values survive | `...::test_bare_six_digit_lab_value_is_not_a_pincode` |
| Default zero-egress and fail-closed modes | `...::test_external_llm_disabled_by_default`, `...::test_unknown_external_mode_fails_closed` |
| No raw multimodal transport in source | `...::test_gemini_source_has_no_raw_multimodal_transport` |
| Raw file argument rejected | `...::test_gemini_rejects_raw_file_path` |
| Disabled mode makes no external call | `...::test_disabled_mode_never_calls_gemini` |
| Free-text snippet not sent for clinical insights | `...::test_clinical_insights_do_not_send_deidentified_free_text` |
| Vault has no plaintext columns | `tests/test_phi_vault.py::test_vault_table_has_no_plaintext_columns` |
| Encrypted roundtrip and audited re-identification | `...::test_roundtrip_ciphertext_and_reidentification_are_safe` |
| Rotation changes DEK wrapping, not ciphertext | `...::test_rotation_changes_only_wrapped_dek` |
| Missing key fails closed | `...::test_missing_key_fails_closed` |
| Local + AWS KMS envelope behavior | `tests/test_phi_key_management.py` |
| Existing pipeline/API behavior | `tests/test_pipeline.py`, `tests/test_api_routers.py` |
| Existing extraction hardening | `tests/test_document_extraction.py` |

## Risks, tradeoffs, and open questions

1. **Regex redaction is not proof of anonymity.** Free-form names without labels, unusual addresses, handwritten OCR errors, and quasi-identifiers can survive. `redacted_text` is a best-effort de-identified mode; strict zero-egress deployments must use `disabled`. If the product requires external LLM quality and a contractual zero-retention route, implement and verify a Vertex AI/enterprise transport separately rather than claiming the API-key endpoint is covered.
2. **No multimodal extraction quality.** Removing raw PDF/image input means low-confidence scans rely on local Tesseract plus de-identified text. Expect more `MANUAL_REVIEW` outcomes. Do not re-enable raw bytes with a boolean flag.
3. **KMS cost/latency.** One `GenerateDataKey` call is made per report, not per token, which keeps cost bounded. Rotation also operates per report vault row.
4. **Provider migration.** Rotation is within one provider. Moving local → AWS KMS requires a deliberate migration that decrypts with the old provider and stores under AWS KMS; do not flip `PHI_VAULT_PROVIDER` in place.
5. **Key loss is data loss.** Losing all old KEKs/KMS keys makes re-identification impossible while leaving the rest of the report readable. Back up local keys in a secret manager and restrict KMS `DisableKey`/`ScheduleKeyDeletion`.
6. **Database migration.** `create_all()` creates the new table on startup, but production should apply `backend/app/migrations/001_phi_token_vault.sql` through the deployment process with a backup. No existing table is altered.
7. **Vault persistence changes failure semantics.** If the vault cannot be written, the report fails rather than continuing with an unreconstructable token map. This is intentional fail-closed behavior.
8. **Audit/re-identification authorization.** No public endpoint is added. Any future endpoint must require `doctor`/`compliance`, enforce patient/purpose authorization, and call `PHIVaultService.reidentify_*`; it must never query the encrypted table directly.
9. **Existing report-file encryption remains unchanged.** `AES_STORAGE_KEY` still protects uploaded files and is outside this vault-rotation scope. Its hard-coded development default remains a separate production-hardening item documented in `docs/12-security-compliance.md`.

## Rollback

- Set `EXTERNAL_LLM_MODE=disabled` immediately to stop external calls without a deploy.
- Revert the pipeline/Gemini commits to restore prior behavior only if privacy requirements allow it; do not re-enable raw multimodal egress as a rollback shortcut.
- Vault rows are additive. Rolling back application code leaves the table intact; do not drop it until a backup and re-identification review are complete.

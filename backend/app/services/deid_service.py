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
        """
        Reversible lookup from isolated vault when authorized clinician views the summary.
        """
        restored = text
        for token, original in token_map.items():
            restored = restored.replace(token, original)
        return restored

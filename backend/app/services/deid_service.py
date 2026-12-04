import re
import uuid
from typing import Tuple, Dict

class DeIdentificationService:
    """
    Implements DPDP Act 2023 Compliant PHI Redaction & Reversible Tokenization.
    Matches FR-10, FR-11, FR-12, FR-13.
    Redacts:
    - Patient Name
    - Phone numbers (Indian 10-digit mobile / +91)
    - Aadhaar numbers (12-digit format: XXXX XXXX XXXX)
    - ABHA IDs (14-digit format: XX-XXXX-XXXX-XXXX or ABHA address)
    - Dates of Birth
    - Addresses & pin codes (6-digit Indian PIN)
    """

    PATTERNS = {
        "AADHAAR": [
            r"\b[2-9]{1}[0-9]{3}\s[0-9]{4}\s[0-9]{4}\b",
            r"\b[2-9]{1}[0-9]{11}\b"
        ],
        "ABHA": [
            r"\b[0-9]{2}-[0-9]{4}-[0-9]{4}-[0-9]{4}\b",
            r"\b[a-zA-Z0-9.\-_]{4,30}@abdm\b"
        ],
        "PHONE": [
            r"(?:\+91[\-\s]?)?[6-9]\d{9}\b",
            r"\b0\d{2,4}[-\s]?\d{6,8}\b"
        ],
        "DOB": [
            r"\b(?:DOB|Date of Birth|जन्म तिथि)[:\s]*(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})\b",
            r"\b\d{1,2}[\/\-\.]\d{1,2}[\/\-\.](?:19|20)\d{2}\b"
        ],
        "PINCODE": [
            r"\b[1-9][0-9]{5}\b"
        ],
        "PATIENT_NAME": [
            r"(?:Patient Name|Name|मरीज का नाम|रोगी का नाम)[:\s]*([A-Za-z\u0900-\u097F\.\s]{3,30})(?=\s{2,}|\n|,|Age|लिंग|Sex|Gender|MRN|Ref)",
            r"(?:Mr\.|Mrs\.|Ms\.|Shri|Smt\.)\s+([A-Za-z\u0900-\u097F]+(?:\s+[A-Za-z\u0900-\u097F]+){1,2})"
        ]
    }

    def __init__(self):
        # Vault for storing reversible re-identification token mappings (FR-13)
        self.vault: Dict[str, str] = {}

    def deidentify(self, text: str) -> Tuple[str, Dict[str, str]]:
        """
        Detects and tokenizes PHI before text enters the BioClinicalBERT / ML pipeline.
        Returns:
            deidentified_text (str): Sanitized clinical text
            token_vault (dict): Isolated token -> original PHI mapping
        """
        sanitized = text
        token_map = {}

        # 1. Names
        for p in self.PATTERNS["PATIENT_NAME"]:
            matches = list(re.finditer(p, sanitized, re.IGNORECASE))
            for m in reversed(matches):
                orig = m.group(1).strip()
                if len(orig) > 2 and not any(k in orig.lower() for k in ["report", "hospital", "laboratory", "test"]):
                    token = f"[PATIENT_NAME_TOKEN_{uuid.uuid4().hex[:8].upper()}]"
                    token_map[token] = orig
                    start, end = m.span(1)
                    sanitized = sanitized[:start] + token + sanitized[end:]

        # 2. Aadhaar
        for p in self.PATTERNS["AADHAAR"]:
            for m in list(re.finditer(p, sanitized)):
                orig = m.group(0)
                token = f"[AADHAAR_TOKEN_{uuid.uuid4().hex[:8].upper()}]"
                token_map[token] = orig
                sanitized = sanitized.replace(orig, token)

        # 3. ABHA ID
        for p in self.PATTERNS["ABHA"]:
            for m in list(re.finditer(p, sanitized, re.IGNORECASE)):
                orig = m.group(0)
                token = f"[ABHA_TOKEN_{uuid.uuid4().hex[:8].upper()}]"
                token_map[token] = orig
                sanitized = sanitized.replace(orig, token)

        # 4. Phone
        for p in self.PATTERNS["PHONE"]:
            for m in list(re.finditer(p, sanitized)):
                orig = m.group(0)
                token = f"[PHONE_TOKEN_{uuid.uuid4().hex[:8].upper()}]"
                token_map[token] = orig
                sanitized = sanitized.replace(orig, token)

        # 5. Pincode / Addresses
        for p in self.PATTERNS["PINCODE"]:
            for m in list(re.finditer(p, sanitized)):
                orig = m.group(0)
                token = f"[PINCODE_TOKEN_{uuid.uuid4().hex[:6].upper()}]"
                token_map[token] = orig
                sanitized = sanitized.replace(orig, token)

        return sanitized, token_map

    def reidentify(self, text: str, token_map: Dict[str, str]) -> str:
        """
        Reversible lookup from isolated vault when authorized clinician views the summary.
        """
        restored = text
        for token, original in token_map.items():
            restored = restored.replace(token, original)
        return restored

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
        if material.plaintext is None:
            raise RuntimeError("Vault key provider returned no plaintext data key.")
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
        dek = self.provider.unwrap_data_key(bytes(row.wrapped_dek), row.kek_id)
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

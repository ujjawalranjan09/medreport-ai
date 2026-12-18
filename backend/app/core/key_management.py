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

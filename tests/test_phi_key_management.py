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

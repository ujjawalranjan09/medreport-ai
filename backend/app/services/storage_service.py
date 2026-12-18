"""Pluggable object storage for encrypted report blobs.

Two backends behind one tiny interface: local disk (dev/pytest default,
byte-compatible with the legacy ``UPLOAD_DIR`` layout) and S3/MinIO
(``boto3``; identical API locally via MinIO, on AWS in production).
``get_bytes`` dispatches on the URI scheme so legacy local paths already
stored in ``lab_reports.file_uri`` keep working after STORAGE_BACKEND flips.
"""
from __future__ import annotations

import os
from typing import Protocol

from app.core.config import settings


class StorageBackend(Protocol):
    def put_bytes(self, object_key: str, data: bytes, content_type: str = "application/octet-stream") -> str: ...
    def get_bytes(self, uri: str) -> bytes: ...
    def delete(self, uri: str) -> None: ...
    def exists(self, uri: str) -> bool: ...


def _is_s3_uri(uri: str) -> bool:
    return isinstance(uri, str) and uri.startswith("s3://")


class LocalStorageBackend:
    """Stores under ``base_dir``; returns absolute paths (legacy-compatible)."""

    def __init__(self, base_dir: str | None = None):
        self.base_dir = os.path.abspath(base_dir or settings.UPLOAD_DIR)
        os.makedirs(self.base_dir, exist_ok=True)

    def _resolve(self, uri_or_key: str) -> str:
        rel = uri_or_key[len("local://"):] if uri_or_key.startswith("local://") else uri_or_key
        if os.path.isabs(rel):
            return rel
        path = os.path.normpath(os.path.join(self.base_dir, rel))
        if os.path.commonpath([path, self.base_dir]) != self.base_dir:
            raise ValueError(f"storage key escapes base dir: {uri_or_key!r}")
        return path

    def put_bytes(self, object_key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        path = self._resolve(object_key)
        os.makedirs(os.path.dirname(path) or self.base_dir, exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def get_bytes(self, uri: str) -> bytes:
        path = self._resolve(uri)
        with open(path, "rb") as f:  # FileNotFoundError propagates (permanent)
            return f.read()

    def delete(self, uri: str) -> None:
        try:
            os.remove(self._resolve(uri))
        except FileNotFoundError:
            pass

    def exists(self, uri: str) -> bool:
        return os.path.exists(self._resolve(uri))


class S3StorageBackend:
    """S3-compatible backend (MinIO locally, AWS S3 in production)."""

    def __init__(self, client=None, bucket: str | None = None, prefix: str | None = None):
        import boto3

        self.bucket = bucket or settings.S3_BUCKET
        self.prefix = (prefix if prefix is not None else settings.S3_PREFIX).strip("/")
        self.region = settings.S3_REGION or "us-east-1"
        if client is None:
            from botocore.client import Config

            client = boto3.client(
                "s3",
                endpoint_url=settings.S3_ENDPOINT_URL or None,
                region_name=self.region,
                aws_access_key_id=settings.S3_ACCESS_KEY or None,
                aws_secret_access_key=settings.S3_SECRET_KEY or None,
                config=Config(retries={"max_attempts": 3, "mode": "standard"}),
            )
        self.client = client
        self._bucket_ensured = False

    def _full_key(self, object_key: str) -> str:
        return f"{self.prefix}/{object_key.lstrip('/')}" if self.prefix else object_key.lstrip("/")

    @staticmethod
    def _parse_s3_uri(uri: str) -> tuple[str, str]:
        rest = uri[len("s3://"):]
        bucket, _, key = rest.partition("/")
        if not bucket or not key:
            raise ValueError(f"malformed s3 uri: {uri!r}")
        return bucket, key

    def _ensure_bucket(self) -> None:
        if self._bucket_ensured:
            return
        from botocore.exceptions import ClientError

        try:
            self.client.head_bucket(Bucket=self.bucket)
        except ClientError as e:
            code = str(e.response.get("Error", {}).get("Code", ""))
            if code not in ("404", "NoSuchBucket", "NotFound", ""):
                raise
            kwargs = {"Bucket": self.bucket}
            if self.region != "us-east-1":
                kwargs["CreateBucketConfiguration"] = {"LocationConstraint": self.region}
            self.client.create_bucket(**kwargs)
        self._bucket_ensured = True

    def put_bytes(self, object_key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        self._ensure_bucket()
        full_key = self._full_key(object_key)
        self.client.put_object(Bucket=self.bucket, Key=full_key, Body=data,
                               ContentType=content_type,
                               Metadata={"content-encryption": "aes-256-gcm"})
        return f"s3://{self.bucket}/{full_key}"

    def get_bytes(self, uri: str) -> bytes:
        bucket, key = self._parse_s3_uri(uri)
        from botocore.exceptions import ClientError

        try:
            resp = self.client.get_object(Bucket=bucket, Key=key)
        except ClientError as e:
            code = str(e.response.get("Error", {}).get("Code", ""))
            if code in ("NoSuchKey", "404", "NotFound"):
                raise FileNotFoundError(f"s3 object not found: {uri}") from e
            raise
        return resp["Body"].read()

    def delete(self, uri: str) -> None:
        bucket, key = self._parse_s3_uri(uri)
        self.client.delete_object(Bucket=bucket, Key=key)

    def exists(self, uri: str) -> bool:
        bucket, key = self._parse_s3_uri(uri)
        from botocore.exceptions import ClientError

        try:
            self.client.head_object(Bucket=bucket, Key=key)
            return True
        except ClientError as e:
            code = str(e.response.get("Error", {}).get("Code", ""))
            if code in ("404", "NoSuchKey", "NotFound"):
                return False
            raise


_cached_backend: StorageBackend | None = None


def get_storage_backend() -> StorageBackend:
    global _cached_backend
    if _cached_backend is None:
        _cached_backend = S3StorageBackend() if settings.STORAGE_BACKEND == "s3" else LocalStorageBackend()
    return _cached_backend


def reset_storage_backend() -> None:
    global _cached_backend
    _cached_backend = None


def get_bytes(uri: str) -> bytes:
    """Read via whichever backend owns the URI (s3:// → S3, else local path)."""
    if _is_s3_uri(uri):
        backend: StorageBackend = S3StorageBackend() if settings.STORAGE_BACKEND != "s3" else get_storage_backend()
        return backend.get_bytes(uri)
    return LocalStorageBackend().get_bytes(uri)

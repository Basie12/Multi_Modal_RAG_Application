# -*- coding: utf-8 -*-
"""
src/repositories/object_store.py

S3-compatible object storage — the shared filesystem that Fargate does
not give you.

This exists because of one hard constraint: the API and the workers run
as separate ECS tasks on separate hosts. A file the API writes to local
disk is invisible to the worker. In docker compose a shared volume papers
over that; in AWS there is no such volume, so the bytes have to live
somewhere both can reach.

Keys are content-addressed:

    {tenant_id}/originals/{sha256}.pdf

which gives deduplication for free — re-uploading an identical label
resolves to a key that already exists, and costs one hash instead of a
full parse and re-embed.

The same code talks to MinIO locally and S3 in AWS; only the endpoint
and credential source differ, and boto3's default chain resolves an ECS
task role exactly as it resolves a local profile.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Optional

try:  # allow standalone testing without the project's logger
    from logger.custom_logger import CustomLogger

    logger = CustomLogger().get_logger(__name__)
except Exception:  # pragma: no cover
    import logging

    logging.basicConfig(level=logging.INFO)
    _base = logging.getLogger(__name__)

    class _Shim:
        @staticmethod
        def _fmt(msg, **kw):
            return msg + (" " + " ".join(f"{k}={v}" for k, v in kw.items()) if kw else "")

        def info(self, m, **k):
            _base.info(self._fmt(m, **k))

        def warning(self, m, **k):
            _base.warning(self._fmt(m, **k))

        def exception(self, m, **k):
            _base.error(self._fmt(m, **k))

    logger = _Shim()


CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True)
class StoredObject:
    """Where an uploaded document landed."""

    bucket: str
    key: str
    sha256: str
    size_bytes: int

    @property
    def uri(self) -> str:
        """s3:// URI, which is what the worker's _resolve_source expects."""
        return f"s3://{self.bucket}/{self.key}"


@dataclass(frozen=True)
class PresignedUpload:
    """A URL the client PUTs to directly, bypassing the API entirely."""

    url: str
    key: str
    bucket: str
    expires_in: int

    @property
    def uri(self) -> str:
        return f"s3://{self.bucket}/{self.key}"


class ObjectStore:
    """Document bytes in S3 or MinIO."""

    def __init__(
        self,
        bucket: Optional[str] = None,
        endpoint_url: Optional[str] = None,
        region: Optional[str] = None,
        client=None,
    ):
        import boto3
        from botocore.config import Config

        self.bucket = bucket or os.getenv("S3_BUCKET", "rag-docs")
        self.endpoint_url = endpoint_url or os.getenv("S3_ENDPOINT_URL") or None
        self.region = region or os.getenv("AWS_REGION", "us-east-1")

        # S3 credentials are read separately from the default chain.
        # Locally these are MinIO's; the chain itself must stay free for
        # Bedrock, which needs real AWS credentials. Passing None falls
        # back to the chain, which is what happens in AWS where the task
        # role serves both.
        self._client = client or boto3.client(
            "s3",
            endpoint_url=self.endpoint_url,
            region_name=self.region,
            aws_access_key_id=os.getenv("S3_ACCESS_KEY_ID") or None,
            aws_secret_access_key=os.getenv("S3_SECRET_ACCESS_KEY") or None,
            config=Config(
                signature_version="s3v4",
                retries={"max_attempts": 3, "mode": "adaptive"},
            ),
        )

    # ------------------------------------------------------------
    # Keys
    # ------------------------------------------------------------

    @staticmethod
    def original_key(tenant_id: str, sha256: str, suffix: str = ".pdf") -> str:
        """Content-addressed key. Identical bytes always land on the same key."""
        return f"{tenant_id}/originals/{sha256}{suffix}"

    @staticmethod
    def artifact_key(tenant_id: str, version_id: str, name: str) -> str:
        """Derived artifacts — page renders, extracted images, tables."""
        return f"{tenant_id}/versions/{version_id}/{name}"

    # ------------------------------------------------------------
    # Bucket
    # ------------------------------------------------------------

    def ensure_bucket(self) -> None:
        """Create the bucket if absent. Local development convenience —
        in AWS the bucket is Terraform's job, not the application's."""
        from botocore.exceptions import ClientError

        try:
            self._client.head_bucket(Bucket=self.bucket)
            return
        except ClientError as exc:
            if exc.response["Error"]["Code"] not in ("404", "NoSuchBucket", "403"):
                raise

        try:
            # us-east-1 rejects an explicit LocationConstraint; every other
            # region requires one.
            if self.region == "us-east-1":
                self._client.create_bucket(Bucket=self.bucket)
            else:
                self._client.create_bucket(
                    Bucket=self.bucket,
                    CreateBucketConfiguration={"LocationConstraint": self.region},
                )
            logger.info("bucket_created", bucket=self.bucket)
        except ClientError as exc:
            if exc.response["Error"]["Code"] not in (
                "BucketAlreadyOwnedByYou",
                "BucketAlreadyExists",
            ):
                raise

    # ------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------

    def put_stream(
        self,
        stream: BinaryIO,
        tenant_id: str,
        suffix: str = ".pdf",
        content_type: str = "application/pdf",
        max_bytes: Optional[int] = None,
    ) -> StoredObject:
        """Upload a stream, hashing as it is read.

        The hash is only known after the whole stream has been consumed,
        but the key depends on it — so this buffers to a temp file, then
        copies to the content-addressed key. For documents (tens of MB)
        that is fine; a multi-GB upload would want multipart with a
        random key and a later rename.
        """
        import tempfile

        digest = hashlib.sha256()
        size = 0

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            temp_path = Path(tmp.name)
            while chunk := stream.read(CHUNK_BYTES):
                size += len(chunk)
                if max_bytes is not None and size > max_bytes:
                    temp_path.unlink(missing_ok=True)
                    raise ValueError(f"upload exceeds {max_bytes} bytes")
                digest.update(chunk)
                tmp.write(chunk)

        sha256 = digest.hexdigest()
        key = self.original_key(tenant_id, sha256, suffix)

        try:
            # Already present means identical content — skip the transfer.
            if self.exists(key):
                logger.info(
                    "object_already_present", key=key, bytes=size, deduplicated=True
                )
            else:
                self._client.upload_file(
                    str(temp_path),
                    self.bucket,
                    key,
                    ExtraArgs={"ContentType": content_type},
                )
                logger.info("object_uploaded", key=key, bytes=size)
        finally:
            temp_path.unlink(missing_ok=True)

        return StoredObject(
            bucket=self.bucket, key=key, sha256=sha256, size_bytes=size
        )

    def put_file(
        self, path: str | Path, tenant_id: str, content_type: str = "application/pdf"
    ) -> StoredObject:
        path = Path(path)
        with open(path, "rb") as handle:
            return self.put_stream(
                handle, tenant_id, suffix=path.suffix or ".pdf", content_type=content_type
            )

    def put_file_at(self, path: str | Path, key: str, content_type: str) -> str:
        """Upload a file to a known key (a derived artifact); returns its s3:// URI."""
        self._client.upload_file(
            str(path), self.bucket, key, ExtraArgs={"ContentType": content_type}
        )
        return f"s3://{self.bucket}/{key}"

    def get_bytes(self, key: str) -> bytes:
        return self._client.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    # ------------------------------------------------------------
    # Presigned access
    # ------------------------------------------------------------

    def presign_upload(
        self,
        tenant_id: str,
        key_hint: str,
        expires_in: int = 900,
        content_type: str = "application/pdf",
    ) -> PresignedUpload:
        """A URL the client uploads to directly.

        The bytes never transit the API pods, which is what keeps a
        500MB upload from occupying an API task for minutes. The
        tradeoff is that the content hash is not known in advance, so
        the key uses a caller-supplied id and deduplication moves to the
        commit step.
        """
        key = f"{tenant_id}/uploads/{key_hint}"
        url = self._client.generate_presigned_url(
            "put_object",
            Params={
                "Bucket": self.bucket,
                "Key": key,
                "ContentType": content_type,
            },
            ExpiresIn=expires_in,
        )
        logger.info("upload_presigned", key=key, expires_in=expires_in)
        return PresignedUpload(
            url=url, key=key, bucket=self.bucket, expires_in=expires_in
        )

    def presign_download(self, key: str, expires_in: int = 300) -> str:
        """Short-lived read URL.

        Used to serve page renders and extracted images to the UI without
        making the bucket public. TTL is deliberately short: these URLs
        are bearer credentials for that object.
        """
        return self._client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": key},
            ExpiresIn=expires_in,
        )

    # ------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            self._client.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError as exc:
            if exc.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
                return False
            raise

    def download(self, key: str, destination: str | Path) -> Path:
        """Fetch an object to local scratch. This is what the worker calls."""
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self._client.download_file(self.bucket, key, str(destination))
        logger.info(
            "object_downloaded", key=key, bytes=destination.stat().st_size
        )
        return destination

    def delete(self, key: str) -> None:
        self._client.delete_object(Bucket=self.bucket, Key=key)
        logger.info("object_deleted", key=key)

    def delete_prefix(self, prefix: str) -> int:
        """Delete everything under a prefix. Used when a tenant's document
        is purged — the vector rows go from Qdrant, the bytes go here."""
        paginator = self._client.get_paginator("list_objects_v2")
        deleted = 0
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            objects = [{"Key": o["Key"]} for o in page.get("Contents", [])]
            if objects:
                self._client.delete_objects(
                    Bucket=self.bucket, Delete={"Objects": objects}
                )
                deleted += len(objects)
        logger.info("prefix_deleted", prefix=prefix, objects=deleted)
        return deleted

    # ------------------------------------------------------------
    # URI helpers
    # ------------------------------------------------------------

    @staticmethod
    def parse_uri(uri: str) -> tuple[str, str]:
        """s3://bucket/key -> (bucket, key)"""
        if not uri.startswith("s3://"):
            raise ValueError(f"not an s3 uri: {uri}")
        bucket, _, key = uri[5:].partition("/")
        if not bucket or not key:
            raise ValueError(f"malformed s3 uri: {uri}")
        return bucket, key


_store: Optional[ObjectStore] = None


def get_object_store() -> ObjectStore:
    """Process-wide singleton. boto3 clients are expensive to construct."""
    global _store
    if _store is None:
        _store = ObjectStore()
    return _store


def read_artifact(uri: str) -> bytes:
    """Bytes of a derived artifact: an s3:// URI (the worker uploaded it) or a
    local path (a run without object storage, e.g. the eval)."""
    if uri.startswith("s3://"):
        bucket, key = ObjectStore.parse_uri(uri)
        store = get_object_store()
        if bucket != store.bucket:
            raise ValueError(f"artifact outside the configured bucket: {uri}")
        return store.get_bytes(key)
    return Path(uri).read_bytes()

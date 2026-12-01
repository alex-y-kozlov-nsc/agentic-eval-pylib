"""A backend on an S3 bucket (or any S3-compatible server: ``moto``, SeaweedFS, MinIO). Needs the ``s3`` extra.

Every object is written with the retention tag that the bucket's lifecycle rule expires, and, when ``sse`` is set, with
server-side encryption. SeaweedFS rejects ``ServerSideEncryption`` (checked on 2026-11-30), so pass ``sse=None`` there.
Write-once uses a conditional write (``If-None-Match: *``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from .backend import AlreadyExists, NotFound, StoreError, check_key

RETENTION_TAG: str = "hr-eval-retention=90d"
_DELETE_BATCH: int = 1000


class S3Backend:
    def __init__(
        self,
        bucket: str,
        *,
        prefix: str = "",
        client: Any | None = None,
        endpoint_url: str | None = None,
        region: str | None = None,
        sse: str | None = "AES256",
        retention_tag: str | None = RETENTION_TAG,
    ) -> None:
        self._bucket: str = bucket
        self._prefix: str = prefix if not prefix or prefix.endswith("/") else prefix + "/"
        self._sse: str | None = sse
        self._tag: str | None = retention_tag
        self._client: Any = client or boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            region_name=region,
            config=Config(s3={"addressing_style": "path"}) if endpoint_url else None,
        )

    def _key(self, key: str) -> str:
        return self._prefix + check_key(key)

    def put(self, key: str, data: bytes, *, overwrite: bool = True) -> None:
        args: dict[str, Any] = {"Bucket": self._bucket, "Key": self._key(key), "Body": data}
        if self._tag:
            args["Tagging"] = self._tag
        if self._sse:
            args["ServerSideEncryption"] = self._sse
        if not overwrite:
            args["IfNoneMatch"] = "*"
        try:
            self._client.put_object(**args)
        except ClientError as exc:
            code: str = exc.response.get("Error", {}).get("Code", "")
            if code in ("PreconditionFailed", "412"):
                raise AlreadyExists(key) from None
            raise StoreError(f"could not write {key}: {code or 'unknown error'}") from None

    def get(self, key: str) -> bytes:
        try:
            body: Any = self._client.get_object(Bucket=self._bucket, Key=self._key(key))["Body"]
            data: bytes = body.read()
            return data
        except ClientError as exc:
            code: str = exc.response.get("Error", {}).get("Code", "")
            if code in ("NoSuchKey", "404"):
                raise NotFound(key) from None
            raise StoreError(f"could not read {key}: {code or 'unknown error'}") from None

    def exists(self, key: str) -> bool:
        try:
            self._client.head_object(Bucket=self._bucket, Key=self._key(key))
            return True
        except ClientError as exc:
            code: str = exc.response.get("Error", {}).get("Code", "")
            if code in ("404", "NoSuchKey", "NotFound"):
                return False
            raise StoreError(f"could not check {key}: {code or 'unknown error'}") from None

    def list_keys(self, prefix: str = "") -> list[str]:
        keys: list[str] = []
        pages: Any = self._client.get_paginator("list_objects_v2").paginate(
            Bucket=self._bucket, Prefix=self._prefix + prefix
        )
        for page in pages:
            keys.extend(item["Key"][len(self._prefix) :] for item in page.get("Contents", []))
        return sorted(keys)

    def list_prefixes(self, prefix: str = "") -> list[str]:
        found: list[str] = []
        pages: Any = self._client.get_paginator("list_objects_v2").paginate(
            Bucket=self._bucket, Prefix=self._prefix + prefix, Delimiter="/"
        )
        for page in pages:
            found.extend(item["Prefix"][len(self._prefix) :] for item in page.get("CommonPrefixes", []))
        return sorted(found)

    def delete_many(self, keys: Sequence[str]) -> None:
        for start in range(0, len(keys), _DELETE_BATCH):
            batch: list[dict[str, str]] = [{"Key": self._key(k)} for k in keys[start : start + _DELETE_BATCH]]
            response: dict[str, Any] = self._client.delete_objects(
                Bucket=self._bucket, Delete={"Objects": batch, "Quiet": True}
            )
            if response.get("Errors"):
                raise StoreError(f"could not delete {len(response['Errors'])} object(s)")

    # --- diagnostics, used by tests and by the smoke script

    def tags(self, key: str) -> dict[str, str]:
        """The tags of an object."""

        tag_set: list[dict[str, str]] = self._client.get_object_tagging(
            Bucket=self._bucket, Key=self._key(key)
        )["TagSet"]
        return {t["Key"]: t["Value"] for t in tag_set}

    def encryption(self, key: str) -> str | None:
        """The server-side encryption the server reports for an object, or None."""

        head: dict[str, Any] = self._client.head_object(Bucket=self._bucket, Key=self._key(key))
        value: str | None = head.get("ServerSideEncryption")
        return value

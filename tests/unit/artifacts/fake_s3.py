"""Offline double for the S3 request behaviour `S3RegionStore` relies on. No network, no SDK.

Modelled: conditional create (`IfNoneMatch="*"`: 412 `PreconditionFailed` when the key exists, and an
optional 409 `ConditionalRequestConflict` for a concurrent conditional write), `ChecksumSHA256`
validation (400 `BadDigest`), `NoSuchKey`, paginated `ListObjectsV2`, `GetBucketLocation` (None for
us-east-1, as S3 reports it), and injectable outages. Every request is logged.
"""

import base64
import hashlib
import io
import threading
import time
from datetime import UTC, datetime


class FakeClientError(Exception):
    """Shaped like botocore's ClientError: `.response["Error"]["Code"]`."""

    def __init__(self, code: str, operation: str) -> None:
        super().__init__(f"An error occurred ({code}) when calling the {operation} operation")
        self.response = {"Error": {"Code": code, "Message": code}}


class FakeS3:
    def __init__(self, clock=time.time, page_size: int = 1000) -> None:
        self.clock, self.page_size = clock, page_size
        self.buckets: dict[str, str | None] = {}
        self.objects: dict[tuple[str, str], tuple[bytes, float]] = {}
        self.requests: list[tuple[str, str, str]] = []
        self.down: set[str] = set()  # buckets answering 503
        self.conflicts: int = 0  # the next N conditional puts get 409
        self.lock = threading.Lock()

    def create_bucket(self, name: str, region: str) -> None:
        self.buckets[name] = None if region == "us-east-1" else region

    def _enter(self, operation: str, bucket: str, key: str = "") -> None:
        self.requests.append((operation, bucket, key))
        if bucket not in self.buckets:
            raise FakeClientError("NoSuchBucket", operation)
        if bucket in self.down:
            raise FakeClientError("ServiceUnavailable", operation)

    def get_bucket_location(self, Bucket: str) -> dict:
        self._enter("GetBucketLocation", Bucket)
        return {"LocationConstraint": self.buckets[Bucket]}

    def put_object(self, Bucket: str, Key: str, Body: bytes, IfNoneMatch: str | None = None, ChecksumSHA256: str | None = None) -> dict:
        self._enter("PutObject", Bucket, Key)
        if ChecksumSHA256 is not None and base64.b64encode(hashlib.sha256(Body).digest()).decode() != ChecksumSHA256:
            raise FakeClientError("BadDigest", "PutObject")
        with self.lock:
            if IfNoneMatch == "*" and self.conflicts:
                self.conflicts -= 1
                raise FakeClientError("ConditionalRequestConflict", "PutObject")
            if IfNoneMatch == "*" and (Bucket, Key) in self.objects:
                raise FakeClientError("PreconditionFailed", "PutObject")
            self.objects[Bucket, Key] = (bytes(Body), self.clock())
        return {"ETag": hashlib.md5(Body, usedforsecurity=False).hexdigest()}

    def get_object(self, Bucket: str, Key: str) -> dict:
        self._enter("GetObject", Bucket, Key)
        with self.lock:
            if (Bucket, Key) not in self.objects:
                raise FakeClientError("NoSuchKey", "GetObject")
            data, _ = self.objects[Bucket, Key]
        return {"Body": io.BytesIO(data)}

    def list_objects_v2(self, Bucket: str, Prefix: str = "", ContinuationToken: str | None = None) -> dict:
        self._enter("ListObjectsV2", Bucket, Prefix)
        with self.lock:
            keys = sorted(key for bucket, key in self.objects if bucket == Bucket and key.startswith(Prefix))
            start = int(ContinuationToken or 0)
            page = keys[start : start + self.page_size]
            contents = [{"Key": key, "LastModified": datetime.fromtimestamp(self.objects[Bucket, key][1], UTC)} for key in page]
        truncated = start + self.page_size < len(keys)
        return {"Contents": contents, "IsTruncated": truncated, **({"NextContinuationToken": str(start + self.page_size)} if truncated else {})}

    def delete_object(self, Bucket: str, Key: str) -> dict:
        self._enter("DeleteObject", Bucket, Key)
        with self.lock:
            self.objects.pop((Bucket, Key), None)
        return {}

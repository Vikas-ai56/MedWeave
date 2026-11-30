"""S3 backend for one hospital region.

The client is injected and only needs boto3's S3 client methods used here (`put_object`, `get_object`,
`list_objects_v2`, `delete_object`, `get_bucket_location`); production passes
`boto3.client("s3", region_name=...)` and `botocore.exceptions.ClientError`. boto3 becomes a
dependency with the AWS platform tasks; until then the backend runs against an offline test double.

- Create-if-absent is `PutObject` with `If-None-Match: *` (412 `PreconditionFailed` when the key exists;
  409 `ConditionalRequestConflict` while a concurrent conditional write is in flight, retried) and a
  `ChecksumSHA256`, so S3 itself rejects bytes that do not match what was hashed.
- `location()` is the bucket and the region S3 reports for it, read from S3, not from configuration.
"""

import base64
import hashlib
import time
from collections.abc import Callable
from typing import Any

from coordinator.artifacts.regions import ObjectInfo

CONFLICT_RETRIES = 5


class S3RegionStore:
    def __init__(self, client: Any, bucket: str, hospital: str, client_error: type[Exception], sleep: Callable[[float], None] = time.sleep) -> None:
        self.client, self.bucket, self.hospital = client, bucket, hospital
        self._error, self._sleep = client_error, sleep
        self._location: str | None = None

    def _code(self, error: Exception) -> str:
        return str(getattr(error, "response", {}).get("Error", {}).get("Code", ""))

    def location(self) -> str:
        if self._location is None:
            region = self.client.get_bucket_location(Bucket=self.bucket).get("LocationConstraint") or "us-east-1"
            self._location = f"s3://{self.bucket}@{region}"
        return self._location

    def put_if_absent(self, key: str, data: bytes) -> bool:
        checksum = base64.b64encode(hashlib.sha256(data).digest()).decode()
        for attempt in range(CONFLICT_RETRIES):
            try:
                self.client.put_object(Bucket=self.bucket, Key=key, Body=data, IfNoneMatch="*", ChecksumSHA256=checksum)
                return True
            except self._error as error:
                code = self._code(error)
                if code == "PreconditionFailed":
                    return False
                if code != "ConditionalRequestConflict" or attempt == CONFLICT_RETRIES - 1:
                    raise
                self._sleep(0.05 * (attempt + 1))
        raise AssertionError("unreachable")

    def get(self, key: str) -> bytes | None:
        try:
            return self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except self._error as error:
            if self._code(error) in ("NoSuchKey", "404"):
                return None
            raise

    def list(self, prefix: str) -> list[ObjectInfo]:
        found, token = [], None
        while True:
            page = self.client.list_objects_v2(Bucket=self.bucket, Prefix=prefix, **({"ContinuationToken": token} if token else {}))
            found += [ObjectInfo(item["Key"], item["LastModified"].timestamp()) for item in page.get("Contents", [])]
            if not page.get("IsTruncated"):
                return sorted(found, key=lambda info: info.key)
            token = page["NextContinuationToken"]

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=key)

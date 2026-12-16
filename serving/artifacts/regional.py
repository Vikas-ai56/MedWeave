"""Publish one verified release into existing regional shared/private S3 buckets.

Each region's shared bucket holds the release index and common Backbone files. A hospital's
private bucket holds only that site's Head and Tail files. A node downloads only shared files;
the hospital client joins those with its own private plug files.
"""

import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote

from serving.artifacts.registry import (
    INDEX_NAME,
    ArtifactRegistryError,
    collect_artifacts,
    read_release,
    safe_relative,
    validate_index,
    verify_part_files,
)


@dataclass(frozen=True)
class Bucket:
    name: str
    region: str
    kms_key_id: str | None = None


class RegionalArtifactStore:
    """Replicate shared artifacts to regional buckets and plugs to site-private buckets."""

    def __init__(
        self,
        shared_buckets: dict[str, Bucket],
        site_buckets: dict[str, Bucket],
        prefix: str = "medweave/inference",
        client_factory: Any | None = None,
    ) -> None:
        if not shared_buckets:
            raise ValueError("at least one regional shared bucket is required")
        self.shared_buckets = shared_buckets
        self.site_buckets = site_buckets
        self.prefix = prefix.strip("/")
        self.client_factory = client_factory or self._boto_client
        self.clients: dict[tuple[str, str], Any] = {}

    @classmethod
    def from_layout_file(cls, path: Path, client_factory: Any | None = None) -> "RegionalArtifactStore":
        try:
            layout = json.loads(path.read_text(encoding="utf-8"))
            entries = layout["regions"]
            shared = {
                region: Bucket(
                    value["shared_bucket"], value.get("aws_region", region), value.get("shared_kms_key_id")
                )
                for region, value in entries.items()
            }
            sites = {
                value["site_id"]: Bucket(
                    value["private_bucket"], value.get("aws_region", region), value.get("private_kms_key_id")
                )
                for region, value in entries.items()
            }
            prefix = layout.get("prefix", "medweave/inference")
        except (OSError, TypeError, ValueError, KeyError) as error:
            raise ValueError("regional artifact layout is invalid") from error
        return cls(shared, sites, prefix=prefix, client_factory=client_factory)

    @staticmethod
    def _boto_client(region: str) -> Any:
        import boto3

        return boto3.client("s3", region_name=region)

    def _client(self, bucket: Bucket) -> Any:
        key = (bucket.name, bucket.region)
        if key not in self.clients:
            self.clients[key] = self.client_factory(bucket.region)
        return self.clients[key]

    def publish(self, release_folder: Path) -> dict[str, Any]:
        manifest = read_release(release_folder)
        shared, sites = collect_artifacts(release_folder, manifest)
        base = self.release_prefix(manifest.model.model_name, manifest.release_id)
        index = {
            "schema_version": 1,
            "model_name": manifest.model.model_name,
            "release_id": manifest.release_id,
            "shared": [entry.__dict__ for entry in shared],
            "sites": {site: [entry.__dict__ for entry in entries] for site, entries in sorted(sites.items())},
        }
        encoded = (json.dumps(index, sort_keys=True, separators=(",", ":")) + "\n").encode()

        for region, bucket in self.shared_buckets.items():
            existing = self._get_optional(bucket, f"{base}/{INDEX_NAME}")
            if existing is not None and existing != encoded:
                raise ArtifactRegistryError(f"release {manifest.release_id} already differs in shared bucket for {region}")
        for site_id in sites:
            if site_id not in self.site_buckets:
                raise ArtifactRegistryError(f"no private bucket configured for site {site_id}")

        # Write all release data first. Publish the index in every region last as the complete marker.
        for bucket in self.shared_buckets.values():
            for entry in shared:
                self._upload(bucket, release_folder / entry.path, f"{base}/shared/{entry.path}", entry.sha256)
        for site_id, entries in sites.items():
            bucket = self.site_buckets[site_id]
            for entry in entries:
                relative = PurePosixPath(entry.path).relative_to(PurePosixPath("plugs") / site_id).as_posix()
                self._upload(bucket, release_folder / entry.path,
                             f"{base}/sites/{quote(site_id, safe='')}/{relative}", entry.sha256)
        for bucket in self.shared_buckets.values():
            self._put(bucket, f"{base}/{INDEX_NAME}", encoded)
        return index

    def install(
        self,
        model_name: str,
        release_id: str,
        region: str,
        store_root: Path,
        site_id: str | None = None,
    ) -> Path:
        if region not in self.shared_buckets:
            raise ValueError(f"no shared bucket configured for region {region}")
        if site_id is not None and site_id not in self.site_buckets:
            raise ValueError(f"no private bucket configured for site {site_id}")
        base = self.release_prefix(model_name, release_id)
        shared_bucket = self.shared_buckets[region]
        try:
            index = json.loads(self._get(shared_bucket, f"{base}/{INDEX_NAME}"))
            validate_index(index, model_name, release_id, site_id or next(iter(index.get("sites", {}))))
        except (TypeError, ValueError, KeyError, StopIteration) as error:
            raise ArtifactRegistryError("release artifact index is invalid") from error

        store_root.mkdir(parents=True, exist_ok=True)
        target = store_root / release_id
        staging = Path(tempfile.mkdtemp(prefix=f".{release_id}.", dir=store_root))
        backup = store_root / f".{release_id}.previous"
        try:
            for entry in index["shared"]:
                relative = safe_relative(entry["path"])
                self._download_verified(shared_bucket, f"{base}/shared/{relative.as_posix()}", staging / Path(*relative.parts), entry)
            if site_id is not None:
                site_bucket = self.site_buckets[site_id]
                for entry in index["sites"][site_id]:
                    relative = safe_relative(entry["path"])
                    expected = ("plugs", site_id)
                    if relative.parts[:2] != expected:
                        raise ArtifactRegistryError("site artifact path escapes its private plug directory")
                    suffix = PurePosixPath(*relative.parts).relative_to(PurePosixPath(*expected)).as_posix()
                    self._download_verified(
                        site_bucket,
                        f"{base}/sites/{quote(site_id, safe='')}/{suffix}",
                        staging / Path(*relative.parts),
                        entry,
                    )

            installed = read_release(staging)
            if installed.model.model_name != model_name or installed.release_id != release_id:
                raise ArtifactRegistryError("downloaded release does not match the requested model and release")
            if site_id is not None:
                if not any(card.site_id == site_id for card in (*installed.heads, *installed.tails)):
                    raise ArtifactRegistryError(f"release has no plugs for site {site_id}")
                verify_part_files(staging, installed, site_id)
            else:
                from serving.artifacts.registry import verify_sha
                from serving.contract import part_file_name

                verify_sha(staging / part_file_name("backbone", installed.backbone.file_format), installed.backbone.file_sha256)
            if backup.exists():
                shutil.rmtree(backup)
            if target.exists():
                target.rename(backup)
            try:
                staging.rename(target)
            except Exception:
                if backup.exists() and not target.exists():
                    backup.rename(target)
                raise
            if backup.exists():
                shutil.rmtree(backup)
            return target
        finally:
            if staging.exists():
                shutil.rmtree(staging)

    def release_prefix(self, model_name: str, release_id: str) -> str:
        if len(release_id) != 64 or any(character not in "0123456789abcdef" for character in release_id):
            raise ValueError("release id must be a 64-character SHA-256 hex digest")
        model_component = quote(model_name, safe="")
        if not model_component or model_component in {".", ".."}:
            raise ValueError("model name is invalid")
        return "/".join(part for part in (self.prefix, "models", model_component, release_id) if part)

    def _get(self, bucket: Bucket, key: str) -> bytes:
        try:
            response = self._client(bucket).get_object(Bucket=bucket.name, Key=key)
        except Exception as error:
            code = getattr(error, "response", {}).get("Error", {}).get("Code")
            if code in {"NoSuchKey", "404", "NotFound"}:
                raise ArtifactRegistryError(f"release artifact is missing: s3://{bucket.name}/{key}") from error
            raise
        return response["Body"].read()

    def _get_optional(self, bucket: Bucket, key: str) -> bytes | None:
        try:
            return self._get(bucket, key)
        except ArtifactRegistryError as error:
            if "is missing" in str(error):
                return None
            raise

    def _put(self, bucket: Bucket, key: str, body: bytes) -> None:
        args: dict[str, Any] = {
            "Bucket": bucket.name,
            "Key": key,
            "Body": body,
            "ContentType": "application/json",
        }
        args.update(self._encryption(bucket))
        self._client(bucket).put_object(**args)

    def _upload(self, bucket: Bucket, path: Path, key: str, digest: str) -> None:
        extra: dict[str, Any] = {"Metadata": {"sha256": digest}}
        extra.update(self._encryption(bucket))
        self._client(bucket).upload_file(
            str(path), bucket.name, key, ExtraArgs=extra,
        )

    @staticmethod
    def _encryption(bucket: Bucket) -> dict[str, str]:
        if bucket.kms_key_id:
            return {"ServerSideEncryption": "aws:kms", "SSEKMSKeyId": bucket.kms_key_id}
        # Let each existing bucket's default encryption policy apply when no per-bucket CMK is configured.
        return {}

    def _download_verified(self, bucket: Bucket, key: str, destination: Path, entry: dict[str, Any]) -> None:
        payload = self._get(bucket, key)
        if hashlib.sha256(payload).hexdigest() != entry.get("sha256") or len(payload) != entry.get("size"):
            raise ArtifactRegistryError(f"artifact integrity check failed for {entry.get('path')}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)

"""Immutable S3 storage and site-scoped installation of model release artifacts.

The registry stores shared release files separately from each site's private plugs. S3 credentials and
bucket policies decide who can read each prefix; this module never downloads another site's plug files.
Artifact paths and tensor names come from the release cards, so the code does not assume a dataset or model.
"""

import hashlib
import json
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote

from serving.artifacts.release_folder import read_release
from serving.contract import HeadCard, ReleaseManifest, part_file_name

INDEX_NAME = "artifact-index.json"
SITE_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
ALLOWED_ARTIFACT_SUFFIXES = {".json", ".onnx", ".pt2", ".engine"}
CARD_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class ArtifactRegistryError(ValueError):
    """A release is incomplete, unsafe, or inconsistent with its artifact index."""


@dataclass(frozen=True)
class ArtifactFile:
    path: str
    sha256: str
    size: int


class S3ArtifactStore:
    """Store release files under ``<prefix>/models/<model>/<release-id>/`` in S3.

    Common metadata and the Backbone use the ``shared/`` prefix. Plug weights are stored under
    ``sites/<site-id>/`` and are only fetched for the requested site. ``artifact-index.json`` is written
    last, serving as the commit marker for a complete immutable release.
    """

    def __init__(
        self,
        bucket: str,
        prefix: str = "medweave/inference",
        region: str | None = None,
        client: Any | None = None,
        kms_key_id: str | None = None,
    ) -> None:
        if not bucket:
            raise ValueError("an S3 bucket is required")
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.kms_key_id = kms_key_id
        if client is None:
            import boto3

            client = boto3.client("s3", region_name=region)
        self.client = client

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
        encoded_index = (json.dumps(index, sort_keys=True, separators=(",", ":")) + "\n").encode()
        index_key = f"{base}/{INDEX_NAME}"
        existing = self._get_if_present(index_key)
        if existing is not None:
            if existing != encoded_index:
                raise ArtifactRegistryError(f"release {manifest.release_id} already exists with different artifacts")
            return index

        for entry in shared:
            self._upload(release_folder / entry.path, f"{base}/shared/{entry.path}", entry.sha256)
        for site_id, entries in sites.items():
            encoded_site = quote(site_id, safe="")
            for entry in entries:
                relative = PurePosixPath(entry.path).relative_to(PurePosixPath("plugs") / site_id).as_posix()
                self._upload(release_folder / entry.path, f"{base}/sites/{encoded_site}/{relative}", entry.sha256)
        self._put(index_key, encoded_index, "application/json")
        return index

    def install(self, model_name: str, release_id: str, site_id: str, store_root: Path) -> Path:
        if not SITE_RE.fullmatch(site_id):
            raise ValueError("site id must be lower-case letters, digits, and hyphens")
        base = self.release_prefix(model_name, release_id)
        index_bytes = self._get(f"{base}/{INDEX_NAME}")
        try:
            index = json.loads(index_bytes)
            validate_index(index, model_name, release_id, site_id)
        except (TypeError, ValueError, KeyError) as error:
            raise ArtifactRegistryError("release artifact index is invalid") from error

        store_root.mkdir(parents=True, exist_ok=True)
        target = store_root / release_id
        staging = Path(tempfile.mkdtemp(prefix=f".{release_id}.", dir=store_root))
        backup = store_root / f".{release_id}.previous"
        try:
            for entry in index["shared"]:
                relative = safe_relative(entry["path"])
                key = f"{base}/shared/{relative.as_posix()}"
                self._download_verified(key, staging / Path(*relative.parts), entry)
            for entry in index["sites"][site_id]:
                relative = safe_relative(entry["path"])
                expected_root = PurePosixPath("plugs") / site_id
                if PurePosixPath(*relative.parts).parts[:2] != expected_root.parts:
                    raise ArtifactRegistryError("site artifact path escapes its private plug directory")
                suffix = PurePosixPath(*relative.parts).relative_to(expected_root).as_posix()
                key = f"{base}/sites/{quote(site_id, safe='')}/{suffix}"
                self._download_verified(key, staging / Path(*relative.parts), entry)

            installed = read_release(staging)
            if installed.model.model_name != model_name or installed.release_id != release_id:
                raise ArtifactRegistryError("downloaded release does not match the requested model and release")
            if not any(card.site_id == site_id for card in (*installed.heads, *installed.tails)):
                raise ArtifactRegistryError(f"release has no plugs for site {site_id}")
            verify_part_files(staging, installed, site_id)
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
        if not re.fullmatch(r"[a-f0-9]{64}", release_id):
            raise ValueError("release id must be a 64-character SHA-256 hex digest")
        model_component = quote(model_name, safe="")
        if not model_component or model_component in {".", ".."}:
            raise ValueError("model name is invalid")
        parts = [part for part in (self.prefix, "models", model_component, release_id) if part]
        return "/".join(parts)

    def _upload(self, path: Path, key: str, sha256: str) -> None:
        extra: dict[str, Any] = {"Metadata": {"sha256": sha256}}
        extra.update(self._encryption())
        self.client.upload_file(str(path), self.bucket, key, ExtraArgs=extra)

    def _put(self, key: str, body: bytes, content_type: str) -> None:
        args: dict[str, Any] = {
            "Bucket": self.bucket,
            "Key": key,
            "Body": body,
            "ContentType": content_type,
        }
        args.update(self._encryption())
        self.client.put_object(**args)

    def _encryption(self) -> dict[str, str]:
        if self.kms_key_id:
            return {"ServerSideEncryption": "aws:kms", "SSEKMSKeyId": self.kms_key_id}
        return {"ServerSideEncryption": "AES256"}

    def _get(self, key: str) -> bytes:
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=key)
        except Exception as error:
            code = getattr(error, "response", {}).get("Error", {}).get("Code")
            if code in {"NoSuchKey", "404", "NotFound"}:
                raise ArtifactRegistryError(f"release artifact is missing: s3://{self.bucket}/{key}") from error
            raise
        return response["Body"].read()

    def _get_if_present(self, key: str) -> bytes | None:
        try:
            return self._get(key)
        except ArtifactRegistryError as error:
            if "is missing" in str(error):
                return None
            raise

    def _download_verified(self, key: str, destination: Path, entry: dict[str, Any]) -> None:
        payload = self._get(key)
        actual = hashlib.sha256(payload).hexdigest()
        if actual != entry.get("sha256") or len(payload) != entry.get("size"):
            raise ArtifactRegistryError(f"artifact integrity check failed for {entry.get('path')}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)


def collect_artifacts(release_folder: Path, manifest: ReleaseManifest) -> tuple[list[ArtifactFile], dict[str, list[ArtifactFile]]]:
    release_folder = release_folder.resolve()
    common_paths = [
        Path("release.json"),
        Path("contract.json"),
        Path("backbone.json"),
        Path("backbone-parity.json"),
        Path("smoke.npz"),
        Path(part_file_name("backbone", manifest.backbone.file_format)),
    ]
    shared = [artifact_file(release_folder, path) for path in common_paths if (release_folder / path).is_file()]
    required_shared = {
        "release.json",
        "contract.json",
        "backbone.json",
        "backbone-parity.json",
        part_file_name("backbone", manifest.backbone.file_format),
    }
    if not required_shared.issubset({entry.path for entry in shared}):
        raise ArtifactRegistryError("release is missing release metadata or its Backbone file")
    verify_sha(release_folder / part_file_name("backbone", manifest.backbone.file_format), manifest.backbone.file_sha256)

    sites: dict[str, list[ArtifactFile]] = {}
    site_ids = sorted({card.site_id for card in (*manifest.heads, *manifest.tails)})
    for site_id in site_ids:
        if not SITE_RE.fullmatch(site_id):
            raise ArtifactRegistryError(f"site id {site_id!r} is not safe as a model-store path")
        site_folder = release_folder / "plugs" / site_id
        files = [
            artifact_file(release_folder, path)
            for path in sorted(site_folder.rglob("*"))
            if path.is_file() and path.suffix in ALLOWED_ARTIFACT_SUFFIXES
        ]
        if not files:
            raise ArtifactRegistryError(f"release has no plug artifacts for site {site_id}")
        for card in (*manifest.heads, *manifest.tails):
            if card.site_id == site_id:
                if not CARD_NAME_RE.fullmatch(card.name) or card.name in {".", ".."}:
                    raise ArtifactRegistryError(f"card name {card.name!r} is not safe as a release path")
                role = "heads" if isinstance(card, HeadCard) else "tails"
                path = site_folder / role / part_file_name(card.name, card.file_format)
                verify_sha(path, card.file_sha256)
                card_path = path.with_suffix(".json")
                if not card_path.is_file():
                    raise ArtifactRegistryError(f"release is missing the {card.name} card for site {site_id}")
                if type(card).model_validate_json(card_path.read_text()) != card:
                    raise ArtifactRegistryError(f"card file for {card.name} does not match release.json")
        sites[site_id] = files
    return shared, sites


def artifact_file(root: Path, path: Path) -> ArtifactFile:
    relative = path.relative_to(root) if path.is_relative_to(root) else path
    full_path = root / relative
    return ArtifactFile(relative.as_posix(), sha256_file(full_path), full_path.stat().st_size)


def verify_sha(path: Path, expected: str) -> None:
    if not path.is_file() or sha256_file(path) != expected:
        raise ArtifactRegistryError(f"release artifact does not match its card: {path}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_relative(value: Any) -> PurePosixPath:
    if not isinstance(value, str):
        raise ArtifactRegistryError("artifact path must be text")
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise ArtifactRegistryError("artifact path is unsafe")
    return path


def validate_index(index: Any, model_name: str, release_id: str, site_id: str) -> None:
    if not isinstance(index, dict) or index.get("schema_version") != 1:
        raise ArtifactRegistryError("unsupported artifact index")
    if index.get("model_name") != model_name or index.get("release_id") != release_id:
        raise ArtifactRegistryError("artifact index names another model release")
    shared, sites = index.get("shared"), index.get("sites")
    if not isinstance(shared, list) or not isinstance(sites, dict) or site_id not in sites:
        raise ArtifactRegistryError("artifact index has no shared files or requested site")
    for entry in [*shared, *sites[site_id]]:
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256", "size"}:
            raise ArtifactRegistryError("artifact index entry is invalid")
        safe_relative(entry["path"])
        if not isinstance(entry["sha256"], str) or not re.fullmatch(r"[a-f0-9]{64}", entry["sha256"]):
            raise ArtifactRegistryError("artifact index has an invalid checksum")
        if not isinstance(entry["size"], int) or entry["size"] < 0:
            raise ArtifactRegistryError("artifact index has an invalid size")
    if any(safe_relative(entry["path"]).parts[0] == "plugs" for entry in shared):
        raise ArtifactRegistryError("shared artifacts cannot contain site plugs")
    expected_plug_root = ("plugs", site_id)
    if any(safe_relative(entry["path"]).parts[:2] != expected_plug_root for entry in sites[site_id]):
        raise ArtifactRegistryError("site artifact index contains a different site's files")


def verify_part_files(folder: Path, manifest: ReleaseManifest, site_id: str) -> None:
    for card, role in [(manifest.backbone, "backbone")]:
        verify_sha(folder / part_file_name(role, card.file_format), card.file_sha256)
    for card in (*manifest.heads, *manifest.tails):
        if card.site_id != site_id:
            continue
        role = "heads" if isinstance(card, HeadCard) else "tails"
        path = folder / "plugs" / site_id / role / part_file_name(card.name, card.file_format)
        verify_sha(path, card.file_sha256)

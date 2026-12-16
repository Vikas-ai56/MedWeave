"""The S3 model store publishes immutable, checksummed, site-scoped release artifacts."""

import hashlib
import io
import json
from pathlib import Path

import pytest

from serving.artifacts.regional import Bucket, RegionalArtifactStore
from serving.artifacts.registry import (
    ArtifactRegistryError,
    S3ArtifactStore,
    validate_index,
)
from serving.artifacts.release_folder import read_release
from serving.contract import release_id as compute_release_id


class MissingObject(Exception):
    def __init__(self, key: str) -> None:
        super().__init__(key)
        self.response = {"Error": {"Code": "NoSuchKey"}}


class MemoryS3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.gets: list[str] = []

    def upload_file(self, filename, bucket, key, ExtraArgs=None):
        self.objects[(bucket, key)] = Path(filename).read_bytes()

    def put_object(self, Bucket, Key, Body, **kwargs):
        self.objects[(Bucket, Key)] = Body

    def get_object(self, Bucket, Key):
        self.gets.append(Key)
        try:
            return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}
        except KeyError as error:
            raise MissingObject(Key) from error


def make_release(folder: Path, manifest) -> Path:
    folder.mkdir()
    (folder / "release.json").write_text(manifest.model_dump_json())
    (folder / "contract.json").write_text(manifest.contract.model_dump_json())
    (folder / "backbone.json").write_text(manifest.backbone.model_dump_json())
    (folder / "backbone-parity.json").write_text("{}")
    (folder / "backbone.onnx").write_bytes(b"backbone")
    for card in manifest.heads:
        path = folder / "plugs" / card.site_id / "heads" / f"{card.name}.onnx"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"{card.site_id}/head".encode())
        path.with_suffix(".json").write_text(card.model_dump_json())
    for card in manifest.tails:
        path = folder / "plugs" / card.site_id / "tails" / f"{card.name}.onnx"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"{card.site_id}/tail".encode())
        path.with_suffix(".json").write_text(card.model_dump_json())
    return folder


def test_release_round_trips_from_central_s3_store_without_other_sites_plugs(tmp_path, release):
    source = make_release(tmp_path / "source", release)
    s3 = MemoryS3()
    store = S3ArtifactStore("model-bucket", "models", client=s3)

    index = store.publish(source)
    installed = store.install(release.model.model_name, release.release_id, "inst-1", tmp_path / "cache")

    assert index["release_id"] == release.release_id
    assert read_release(installed).release_id == release.release_id
    assert (installed / "backbone.onnx").read_bytes() == b"backbone"
    assert (installed / "plugs/inst-1/heads/tile.onnx").is_file()
    assert not (installed / "plugs/inst-2").exists()
    assert not any("sites/inst-2/" in key for key in s3.gets)


def test_release_upload_is_idempotent_and_refuses_a_changed_release(tmp_path, release):
    source = make_release(tmp_path / "source", release)
    store = S3ArtifactStore("model-bucket", client=MemoryS3())
    first = store.publish(source)
    assert store.publish(source) == first

    (source / "smoke.npz").write_bytes(b"different smoke cases")
    with pytest.raises(ArtifactRegistryError, match="does not match its card|different artifacts"):
        store.publish(source)


def test_registry_paths_are_derived_from_generic_model_cards_not_a_dataset_name(tmp_path, release):
    model = release.model.model_copy(update={"model_name": "generic-sequence-model"})
    backbone = release.backbone.model_copy(update={"model_name": "generic-sequence-model"})
    digest = compute_release_id(model, release.contract, backbone, release.heads, release.tails)
    generic = release.model_copy(update={"release_id": digest, "model": model, "backbone": backbone})
    source = make_release(tmp_path / "source", generic)
    store = S3ArtifactStore("model-bucket", client=MemoryS3())

    store.publish(source)
    installed = store.install(model.model_name, digest, "inst-1", tmp_path / "cache")

    assert read_release(installed).model.model_name == "generic-sequence-model"


def test_downloaded_artifact_corruption_never_activates_a_partial_release(tmp_path, release):
    source = make_release(tmp_path / "source", release)
    s3 = MemoryS3()
    store = S3ArtifactStore("model-bucket", client=s3)
    store.publish(source)
    index = json.loads(s3.objects[("model-bucket", f"medweave/inference/models/{release.model.model_name}/{release.release_id}/artifact-index.json")])
    backbone_path = next(entry["path"] for entry in index["shared"] if entry["path"] == "backbone.onnx")
    key = f"medweave/inference/models/{release.model.model_name}/{release.release_id}/shared/{backbone_path}"
    s3.objects[("model-bucket", key)] = b"corrupted"

    target_root = tmp_path / "installed"
    with pytest.raises(ArtifactRegistryError, match="integrity check failed"):
        store.install(release.model.model_name, release.release_id, "inst-1", target_root)
    assert not (target_root / release.release_id).exists()


def test_artifact_index_cannot_route_site_plugs_into_the_shared_prefix():
    digest = hashlib.sha256(b"x").hexdigest()
    index = {
        "schema_version": 1,
        "model_name": "generic-model",
        "release_id": "a" * 64,
        "shared": [{"path": "plugs/site-b/heads/private.onnx", "sha256": digest, "size": 1}],
        "sites": {"site-a": []},
    }
    with pytest.raises(ArtifactRegistryError, match="shared artifacts"):
        validate_index(index, "generic-model", "a" * 64, "site-a")


def test_regional_layout_reuses_shared_and_private_buckets_without_mixing_plug_weights(tmp_path, release):
    source = make_release(tmp_path / "source", release)
    s3 = MemoryS3()
    shared = {
        "ap-south-1": Bucket("mumbai-shared", "ap-south-1"),
        "ap-southeast-1": Bucket("singapore-shared", "ap-southeast-1"),
    }
    private = {
        "inst-1": Bucket("mumbai-private", "ap-south-1"),
        "inst-2": Bucket("singapore-private", "ap-southeast-1"),
    }
    store = RegionalArtifactStore(shared, private, "models", client_factory=lambda _region: s3)
    store.publish(source)

    base = f"models/models/{release.model.model_name}/{release.release_id}"
    assert ("mumbai-shared", f"{base}/artifact-index.json") in s3.objects
    assert ("singapore-shared", f"{base}/shared/backbone.onnx") in s3.objects
    assert ("mumbai-private", f"{base}/sites/inst-1/heads/tile.onnx") in s3.objects
    assert ("singapore-private", f"{base}/sites/inst-2/heads/tile.onnx") in s3.objects
    assert not any(bucket.endswith("-shared") and "/sites/" in key for bucket, key in s3.objects)

    installed = store.install(release.model.model_name, release.release_id, "ap-south-1", tmp_path / "cache", "inst-1")
    assert read_release(installed).release_id == release.release_id
    assert (installed / "plugs/inst-1/heads/tile.onnx").is_file()
    assert not (installed / "plugs/inst-2").exists()


def test_regional_backbone_install_never_reads_site_private_buckets(tmp_path, release):
    source = make_release(tmp_path / "source", release)
    s3 = MemoryS3()
    store = RegionalArtifactStore(
        {"ap-south-1": Bucket("mumbai-shared", "ap-south-1")},
        {
            "inst-1": Bucket("mumbai-private", "ap-south-1"),
            "inst-2": Bucket("singapore-private", "ap-southeast-1"),
        },
        client_factory=lambda _region: s3,
    )
    store.publish(source)
    s3.gets.clear()

    installed = store.install(release.model.model_name, release.release_id, "ap-south-1", tmp_path / "worker-cache")

    assert (installed / "backbone.onnx").read_bytes() == b"backbone"
    assert all("/sites/" not in key for key in s3.gets)


def test_regional_publish_accepts_relative_release_folder(tmp_path, monkeypatch, release):
    make_release(tmp_path / "rel", release)
    monkeypatch.chdir(tmp_path)
    s3 = MemoryS3()
    store = RegionalArtifactStore(
        {"ap-south-1": Bucket("mumbai-shared", "ap-south-1")},
        {
            "inst-1": Bucket("mumbai-private", "ap-south-1"),
            "inst-2": Bucket("singapore-private", "ap-southeast-1"),
        },
        client_factory=lambda _region: s3,
    )
    index = store.publish(Path("rel"))
    assert index["release_id"] == release.release_id
    assert any(entry["path"] == "plugs/inst-1/heads/tile.onnx" for entry in index["sites"]["inst-1"])

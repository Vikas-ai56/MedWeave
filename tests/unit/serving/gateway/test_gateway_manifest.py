import pytest

from serving.contract import DType, TensorSpec
from serving.gateway.manifest import FileSource, ManifestLoadError
from serving.node.catalog import Catalog


class MutableSource:
    def __init__(self, manifest):
        self.value = manifest
        self.reads = 0

    def load(self):
        self.reads += 1
        if isinstance(self.value, ManifestLoadError):
            raise self.value
        return self.value


def test_catalog_polls_manifest_and_keeps_last_good_copy_on_read_error(tmp_path, serving_manifest):
    clock = [0.0]
    source = MutableSource(serving_manifest)
    catalog = Catalog(source=source, poll_seconds=30, clock=lambda: clock[0])
    assert source.reads == 1

    newer = serving_manifest.model_copy(update={"version": 2})
    source.value = newer
    clock[0] = 29.0
    catalog.find(serving_manifest.models[0].latest.release_id)
    assert catalog.manifest.version == 1
    clock[0] = 30.0
    catalog.find(serving_manifest.models[0].latest.release_id)
    assert catalog.manifest.version == 2

    source.value = ManifestLoadError("SSM unavailable")
    clock[0] = 60.0
    assert catalog.find(serving_manifest.models[0].latest.release_id) is not None
    assert catalog.manifest.version == 2


def test_file_source_reads_a_validated_serving_manifest(tmp_path, serving_manifest):
    path = tmp_path / "serving.json"
    path.write_text(serving_manifest.model_dump_json())
    assert FileSource(path).load() == serving_manifest


def test_an_oversized_release_is_rejected_and_does_not_replace_the_last_good_manifest(serving_manifest):
    release = serving_manifest.models[0].latest
    too_large_contract = release.contract.model_copy(
        update={"inputs": (TensorSpec(name="huge", dtype=DType.FLOAT32, shape=(1, 3_000_000)),)}
    )
    too_large_release = release.model_copy(update={"release_id": "f" * 64, "contract": too_large_contract})
    too_large_model = serving_manifest.models[0].model_copy(update={"latest": too_large_release})
    oversized = serving_manifest.model_copy(update={"version": 2, "models": (too_large_model,)})
    source, clock = MutableSource(serving_manifest), [0.0]
    catalog = Catalog(source=source, poll_seconds=30, clock=lambda: clock[0])

    source.value = oversized
    clock[0] = 30.0
    assert catalog.manifest.version == 1
    assert catalog.find(release.release_id) is not None
    assert catalog.find(too_large_release.release_id) is None

    with pytest.raises(ValueError, match="exceeds the node receive limit"):
        Catalog(oversized)

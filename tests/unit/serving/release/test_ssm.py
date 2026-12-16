from datetime import UTC, datetime
from types import SimpleNamespace

from serving.release.ssm import SsmManifestStore


class FakeSsm:
    def __init__(self, manifest):
        self.manifest = manifest

    def get_parameter(self, **_):
        return {"Parameter": {"Value": self.manifest.model_dump_json()}}

    def put_parameter(self, **parameters):
        self.manifest = self.manifest.model_validate_json(parameters["Value"])
        return {"Version": self.manifest.version}

    def get_parameter_history(self, **_):
        return {
            "Parameters": [
                {"Version": 2, "LastModifiedDate": datetime(2026, 12, 16, tzinfo=UTC), "LastModifiedUser": "operator"}
            ]
        }


def test_ssm_manifest_store_reads_writes_and_reports_versions(monkeypatch, serving_manifest):
    fake = FakeSsm(serving_manifest)
    monkeypatch.setitem(__import__("sys").modules, "boto3", SimpleNamespace(client=lambda *_args, **_kwargs: fake))
    store = SsmManifestStore(region="ap-south-1")

    assert store.load() == serving_manifest
    updated = serving_manifest.model_copy(update={"version": 2})
    assert store.save(updated) == 2
    assert store.load().version == 2
    assert store.history() == [{"version": 2, "last_modified": "2026-12-16T00:00:00+00:00", "modified_by": "operator"}]

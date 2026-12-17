"""A hospital client discovers and downloads only a release the serving node advertises for its site."""

import shutil
from types import SimpleNamespace

from serving.client import Credentials, distribution
from serving.wire import inference_pb2 as pb


def test_bootstrap_installs_the_latest_authorized_release_from_s3(monkeypatch, tmp_path, release):
    source = tmp_path / "source"
    source.mkdir()
    (source / "release.json").write_text(release.model_dump_json())
    release_folder = SimpleNamespace(folder=source, manifest=release)
    manifest = release
    status = pb.StatusReply(
        releases=[
            pb.ReleaseStatus(model_name=manifest.model.model_name, release_id=manifest.release_id, latest=True)
        ]
    )

    class Channel:
        def close(self):
            pass

    class Stub:
        def __init__(self, _channel):
            pass

        def Status(self, _request, timeout):
            assert timeout > 0
            return status

    class Store:
        def __init__(self, bucket, prefix, region):
            assert (bucket, prefix, region) == ("model-store", "prefix", "ap-south-1")

        def install(self, model_name, release_id, site_id, root):
            assert model_name == manifest.model.model_name
            assert release_id == manifest.release_id
            assert site_id == "inst-1"
            target = root / release_id
            shutil.copytree(release_folder.folder, target)
            return target

    monkeypatch.setattr(distribution.grpc, "secure_channel", lambda *_args: Channel())
    monkeypatch.setattr(distribution.rpc, "InferenceStub", Stub)
    monkeypatch.setattr(distribution, "S3ArtifactStore", Store)
    credentials = Credentials(tmp_path / "ca.crt", tmp_path / "device.crt", tmp_path / "device.key")
    for path in (credentials.authority, credentials.certificate, credentials.key):
        path.write_bytes(b"test")

    installed = distribution.install_latest_release(
        manifest.model.model_name,
        "inst-1",
        ("gateway:443",),
        credentials,
        "model-store",
        tmp_path / "plugs",
        region="ap-south-1",
        prefix="prefix",
    )

    assert installed.name == manifest.release_id

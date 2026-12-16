"""Bootstrap a hospital's generic plug bundle from the authorized release advertised by a node."""

import time
from pathlib import Path

import grpc

from serving.artifacts import read_release
from serving.artifacts.regional import Bucket, RegionalArtifactStore
from serving.artifacts.registry import S3ArtifactStore
from serving.client.client import TRY_ANOTHER_NODE, Credentials, MissingReleasePlugs
from serving.wire import inference_pb2 as pb
from serving.wire import inference_pb2_grpc as rpc


def install_latest_release(
    model_name: str,
    site_id: str,
    nodes: tuple[str, ...],
    credentials: Credentials,
    bucket: str,
    plug_store: Path,
    private_bucket: str | None = None,
    region: str | None = None,
    prefix: str = "medweave/inference",
    timeout: float = 5.0,
) -> Path:
    """Ask a serving node which release this site may use, then install only this site's S3 plug bundle."""
    channel_credentials = grpc.ssl_channel_credentials(
        root_certificates=credentials.authority.read_bytes(),
        private_key=credentials.key.read_bytes(),
        certificate_chain=credentials.certificate.read_bytes(),
    )
    request_started = time.monotonic()
    status = None
    failures = []
    for address in nodes:
        remaining = timeout - (time.monotonic() - request_started)
        if remaining <= 0:
            break
        channel = grpc.secure_channel(address, channel_credentials)
        try:
            status = rpc.InferenceStub(channel).Status(pb.StatusRequest(), timeout=remaining)
            break
        except grpc.RpcError as error:
            failures.append(f"{address}: {error.code().name}")
            if error.code() not in TRY_ANOTHER_NODE:
                raise
        finally:
            channel.close()
    if status is None:
        raise MissingReleasePlugs(f"no serving node returned release status ({'; '.join(failures)})")
    releases = [release for release in status.releases if release.model_name == model_name]
    releases.sort(key=lambda release: not release.latest)
    if not releases:
        raise MissingReleasePlugs(f"no release of {model_name} is currently served to {site_id}")
    if private_bucket is None:
        store = S3ArtifactStore(bucket, prefix=prefix, region=region)
        install = lambda release_id: store.install(model_name, release_id, site_id, plug_store)
    else:
        if region is None:
            raise ValueError("AWS region is required when shared and private buckets are separate")
        store = RegionalArtifactStore(
            {region: Bucket(bucket, region)},
            {site_id: Bucket(private_bucket, region)},
            prefix=prefix,
        )
        install = lambda release_id: store.install(model_name, release_id, region, plug_store, site_id)
    install_errors = []
    for served in releases:
        try:
            installed = install(served.release_id)
            manifest = read_release(installed)
            if manifest.model.model_name != model_name or manifest.release_id != served.release_id:
                raise MissingReleasePlugs("installed artifacts do not match the release advertised by the node")
            return installed
        except (OSError, ValueError) as error:
            install_errors.append(f"{served.release_id[:12]}: {type(error).__name__}")
    raise MissingReleasePlugs(f"no served release could be installed from the model store ({'; '.join(install_errors)})")

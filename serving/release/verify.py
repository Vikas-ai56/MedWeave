"""Smoke-check a running worker against the synthetic reference tensors packaged with a release."""

from pathlib import Path

import httpx
import numpy as np

from serving.artifacts import read_release
from serving.wire import inference_pb2 as pb
from serving.wire.messages import make_request, reply_matches
from serving.wire.tensor_bytes import from_bytes, to_bytes

SMOKE_CASES = 16
SMOKE_ATOL = 1e-3


class ReleaseVerificationError(RuntimeError):
    """The remote worker did not match the release's local parity reference."""


def verify_worker(
    release_folder: Path,
    worker_url: str,
    *,
    worker_key: str | None = None,
    proxy_token: str | None = None,
    timeout: float = 5.0,
) -> None:
    manifest = read_release(release_folder)
    smoke_file = release_folder / "smoke.npz"
    if not smoke_file.is_file():
        raise ReleaseVerificationError("release has no packaged smoke reference")
    headers = {}
    if worker_key:
        headers["X-MedWeave-Worker-Key"] = worker_key
    if proxy_token:
        headers["Authorization"] = f"Bearer {proxy_token}"
    try:
        with httpx.Client(base_url=worker_url, headers=headers, timeout=timeout) as client:
            health = client.get("/healthz")
            health.raise_for_status()
            health_payload = health.json()
            loaded = health_payload.get("release_id") == manifest.release_id or manifest.release_id in health_payload.get(
                "release_ids", []
            )
            if not loaded:
                raise ReleaseVerificationError("worker health reports another release")
            with np.load(smoke_file, allow_pickle=False) as reference:
                for index in range(SMOKE_CASES):
                    inputs = {
                        spec.name: reference[f"input_{index}_{spec.name}"] for spec in manifest.contract.inputs
                    }
                    request = make_request(manifest.release_id, to_bytes(inputs, manifest.contract.inputs))
                    response = client.post(
                        "/v1/forward",
                        content=request.SerializeToString(),
                        headers={"content-type": "application/x-protobuf"},
                    )
                    response.raise_for_status()
                    reply = pb.ForwardReply()
                    reply.ParseFromString(response.content)
                    if not reply_matches(request, reply):
                        raise ReleaseVerificationError("worker reply ids do not match the smoke request")
                    actual = from_bytes(reply.tensors, manifest.contract.outputs)
                    for spec in manifest.contract.outputs:
                        expected = reference[f"output_{index}_{spec.name}"]
                        if not np.allclose(actual[spec.name], expected, atol=SMOKE_ATOL, rtol=SMOKE_ATOL):
                            raise ReleaseVerificationError("worker output failed the smoke tolerance")
    except ReleaseVerificationError:
        raise
    except (httpx.HTTPError, ValueError, KeyError, OSError) as error:
        raise ReleaseVerificationError(f"worker smoke check failed: {type(error).__name__}") from error

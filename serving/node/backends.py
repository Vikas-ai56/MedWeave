"""Where a node sends the Backbone work: the `Backend` it calls and the `Placement` that picks backends.

`Placement` is the one decision the node makes after its checks: which backends may run this release, in
order of preference. The node tries them in that order and falls through on `Unavailable`. This build has
one choice, the release's own worker; a scheduler, neighbouring regions and Modal replace `Placement`
without touching the checks or the service.
"""

from collections.abc import Sequence
from typing import Protocol

import httpx

from serving.contract import ServedRelease
from serving.wire import inference_pb2 as pb

PROTOBUF = "application/x-protobuf"


class Unavailable(Exception):
    """The backend could not answer this request; another backend may."""


class Backend(Protocol):
    name: str

    def forward(self, request: pb.ForwardRequest, timeout: float) -> pb.ForwardReply: ...


class Placement(Protocol):
    def backends(self, release: ServedRelease) -> Sequence[Backend]: ...


class HttpBackend:
    def __init__(self, base_url: str, client: httpx.Client | None = None) -> None:
        self.name = base_url
        self.client = client or httpx.Client(base_url=base_url, limits=httpx.Limits(max_connections=64))

    def forward(self, request: pb.ForwardRequest, timeout: float) -> pb.ForwardReply:
        try:
            response = self.client.post(
                "/v1/forward",
                content=request.SerializeToString(),
                headers={"content-type": PROTOBUF},
                timeout=timeout,
            )
        except httpx.HTTPError as error:
            raise Unavailable(f"worker unreachable: {type(error).__name__}") from error
        if response.status_code != 200:
            raise Unavailable(f"worker answered {response.status_code}")
        reply = pb.ForwardReply()
        try:
            reply.ParseFromString(response.content)
        except Exception as error:  # protobuf raises DecodeError; any parse failure means a bad worker
            raise Unavailable("worker sent bytes that are not a ForwardReply") from error
        return reply

    def close(self) -> None:
        self.client.close()


class OwnWorkers:
    """The first placement: each release is served by the one worker at its `worker_url`."""

    def __init__(self) -> None:
        self.cache: dict[str, HttpBackend] = {}

    def backends(self, release: ServedRelease) -> Sequence[Backend]:
        url = str(release.worker_url)
        if url not in self.cache:
            self.cache[url] = HttpBackend(url)
        return [self.cache[url]]

    def close(self) -> None:
        for backend in self.cache.values():
            backend.close()

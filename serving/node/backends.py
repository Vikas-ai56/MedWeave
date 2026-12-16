"""Where a node sends the Backbone work: the `Backend` it calls and the `Placement` that picks backends.

`Placement` is the one decision the node makes after its checks: which backends may run this release, in
order of preference. The node tries them in that order and falls through on `Unavailable`. This build has
one choice, the release's own worker; a scheduler, neighbouring regions and Modal replace `Placement`
without touching the checks or the service.
"""

import os
import time
from collections.abc import Sequence
from typing import Protocol

import httpx

from serving.contract import ServedRelease
from serving.wire import inference_pb2 as pb

PROTOBUF = "application/x-protobuf"
WORKER_RESERVE = 0.15


class Unavailable(Exception):
    """The backend could not answer this request; another backend may."""


class Backend(Protocol):
    name: str

    def forward(self, request: pb.ForwardRequest, timeout: float) -> pb.ForwardReply: ...


class Placement(Protocol):
    def backends(self, release: ServedRelease) -> Sequence[Backend]: ...


class HttpBackend:
    def __init__(
        self,
        base_url: str,
        client: httpx.Client | None = None,
        worker_key: str | None = None,
        proxy_token: str | None = None,
    ) -> None:
        self.name = base_url
        self.client = client or httpx.Client(base_url=base_url, limits=httpx.Limits(max_connections=64))
        self.worker_key = worker_key
        self.proxy_token = proxy_token

    def forward(self, request: pb.ForwardRequest, timeout: float) -> pb.ForwardReply:
        deadline = time.monotonic() + timeout
        delay = 0.025
        headers = {"content-type": PROTOBUF}
        if self.worker_key:
            headers["X-MedWeave-Worker-Key"] = self.worker_key
        if self.proxy_token:
            headers["Authorization"] = f"Bearer {self.proxy_token}"
        while True:
            remaining = deadline - time.monotonic() - WORKER_RESERVE
            if remaining <= 0:
                raise Unavailable("worker did not answer before the deadline margin")
            try:
                response = self.client.post(
                    "/v1/forward",
                    content=request.SerializeToString(),
                    headers=headers,
                    timeout=remaining,
                )
            except httpx.HTTPError as error:
                if deadline - time.monotonic() <= WORKER_RESERVE:
                    raise Unavailable(f"worker unreachable: {type(error).__name__}") from error
                time.sleep(min(delay, max(0.0, deadline - time.monotonic() - WORKER_RESERVE)))
                delay = min(delay * 2, 0.2)
                continue
            if response.status_code in (429, 503):
                if deadline - time.monotonic() <= WORKER_RESERVE:
                    raise Unavailable(f"worker answered {response.status_code} through the deadline margin")
                time.sleep(min(delay, max(0.0, deadline - time.monotonic() - WORKER_RESERVE)))
                delay = min(delay * 2, 0.2)
                continue
            if response.status_code != 200:
                raise Unavailable(f"worker answered {response.status_code}")
            break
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

    def __init__(self, worker_key: str | None = None, proxy_token: str | None = None) -> None:
        self.cache: dict[str, HttpBackend] = {}
        self.worker_key = worker_key if worker_key is not None else os.environ.get("MEDWEAVE_WORKER_KEY")
        self.proxy_token = proxy_token if proxy_token is not None else os.environ.get("MEDWEAVE_MODAL_PROXY_TOKEN")

    def backends(self, release: ServedRelease) -> Sequence[Backend]:
        url = str(release.worker_url)
        if url not in self.cache:
            self.cache[url] = HttpBackend(url, worker_key=self.worker_key, proxy_token=self.proxy_token)
        return [self.cache[url]]

    def close(self) -> None:
        for backend in self.cache.values():
            backend.close()

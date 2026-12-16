"""The hospital PC's client: run the private Head, send only the cut tensors, run the private Tail.

On start it loads this site's Head and Tail from the release folder and checks that both were made for the
release's Backbone and contract. A request carries one request id and one deadline across every attempt.
Nodes are tried in the order given; a node that is unreachable, busy, slow, or answers with the wrong ids or
sizes is skipped and the next is tried with what is left of the deadline, under the same request id. A
node that is busy says so with a retry-after and the next node is tried; one that refuses the request (not
allowed, wrong sizes) ends the call at once, because another node would
refuse it too. If no node answers in time the call raises `NotAnswered`; the durable queue (durable.py)
turns that into a request that finishes later, under the same request id. The input and the prediction
never leave this process.
"""

import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import grpc
import numpy as np

from serving.artifacts import ModelFileError, read_plugs, read_release
from serving.contract import RequestClass
from serving.node.service import (
    CLASS_HEADER,
    FORWARD_MS_HEADER,
    NODE_HEADER,
    RETRY_AFTER_HEADER,
    SERVED_BY_HEADER,
)
from serving.wire import inference_pb2 as pb
from serving.wire import inference_pb2_grpc as rpc
from serving.wire.messages import make_request, reply_matches
from serving.wire.tensor_bytes import TensorSizeError, from_bytes, to_bytes

TRY_ANOTHER_NODE = {
    grpc.StatusCode.UNAVAILABLE,
    grpc.StatusCode.DEADLINE_EXCEEDED,
    grpc.StatusCode.RESOURCE_EXHAUSTED,
}
DEFAULT_DEADLINE = 5.0
# gRPC waits up to two minutes between reconnects by default, so a node that comes back would go unused.
# Leave grpc.min_reconnect_backoff_ms at its 20 s default: gRPC C-core reuses it as the connect/TLS
# handshake timeout, so setting it to 200 ms breaks WAN handshakes with >200 ms RTT.
RECONNECT = (
    ("grpc.initial_reconnect_backoff_ms", 200),
    ("grpc.max_reconnect_backoff_ms", 2000),
)


@dataclass(frozen=True)
class Credentials:
    authority: Path
    certificate: Path
    key: Path


@dataclass(frozen=True)
class Prediction:
    outputs: dict[str, np.ndarray]
    labels: dict[str, tuple[str, ...]]
    release_id: str
    node: str
    attempts: int
    served_class: str | None = None
    queued_for: float = 0.0
    served_by: str | None = None
    forward_ms: int | None = None

    @property
    def forwarded(self) -> bool:
        """True when the node that answered handed the request to a neighbour's workers."""
        return self.served_by is not None and self.served_by != self.node


class Rejected(Exception):
    def __init__(self, node: str, code: grpc.StatusCode, details: str) -> None:
        super().__init__(f"{node} refused the request: {code.name}: {details}")
        self.node, self.code, self.details = node, code, details


class InvalidOutput(ValueError):
    """A Tail produced a non-finite prediction, which must never be shown to a caller."""


class MissingReleasePlugs(FileNotFoundError):
    """No installed plug bundle matches any release currently served to this site."""


class NotAnswered(Exception):
    def __init__(self, attempts: list[str], retry_after: float | None = None) -> None:
        super().__init__(f"no node answered in time; tried {attempts or 'none'}")
        self.attempts = attempts
        self.retry_after = retry_after


@dataclass
class InferenceClient:
    release_folder: Path
    site_id: str
    head: str
    tail: str
    nodes: Sequence[str]
    credentials: Credentials
    artifact_bucket: str | None = None
    artifact_private_bucket: str | None = None
    artifact_prefix: str = "medweave/inference"
    aws_region: str | None = None
    channels: dict[str, grpc.Channel] = field(default_factory=dict, init=False)
    channels_lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    status_cache: pb.StatusReply | None = field(default=None, init=False)
    status_cached_at: float = field(default=0.0, init=False)
    status_lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def __post_init__(self) -> None:
        self.manifest = read_release(self.release_folder)
        self.plugs = read_plugs(self.release_folder, self.manifest, self.site_id, self.head, self.tail)
        key = self.credentials.key.read_bytes()
        self.channel_credentials = grpc.ssl_channel_credentials(
            root_certificates=self.credentials.authority.read_bytes(),
            private_key=key,
            certificate_chain=self.credentials.certificate.read_bytes(),
        )

    @property
    def release_id(self) -> str:
        return self.manifest.release_id

    @property
    def model_name(self) -> str:
        return self.manifest.model.model_name

    def predict(
        self,
        inputs: Mapping[str, np.ndarray],
        deadline: float = DEFAULT_DEADLINE,
        request_class: RequestClass = RequestClass.ROUTINE,
        request_id: str | None = None,
    ) -> Prediction:
        started = time.monotonic()
        cut = self.plugs.head.run(inputs)
        request = make_request(self.release_id, to_bytes(cut, self.manifest.contract.inputs), request_class, request_id)
        tried: list[str] = []
        busy: list[float] = []
        for node in self.nodes:
            remaining = deadline - (time.monotonic() - started)
            if remaining <= 0:
                break
            tried.append(node)
            answered = self.ask(node, request, remaining, busy)
            if answered is None:
                continue
            reply, name, trailing = answered
            features = from_bytes(reply.tensors, self.manifest.contract.outputs)
            outputs = self.plugs.tail.run(features)
            if any(not np.isfinite(output).all() for output in outputs.values()):
                raise InvalidOutput("invalid output")
            return Prediction(
                outputs=outputs,
                labels=self.plugs.tail_card.labels,
                release_id=reply.release_id,
                node=name,
                attempts=len(tried),
                served_class=trailing.get(CLASS_HEADER),
                served_by=trailing.get(SERVED_BY_HEADER),
                forward_ms=int(trailing[FORWARD_MS_HEADER]) if FORWARD_MS_HEADER in trailing else None,
            )
        raise NotAnswered(tried, min(busy) if busy else None)

    def status(self, timeout: float = DEFAULT_DEADLINE) -> pb.StatusReply:
        """Return the releases this certificate's site may use from the first available node."""
        with self.status_lock:
            if self.status_cache is not None and time.monotonic() - self.status_cached_at < 30:
                return self.status_cache
        request = pb.StatusRequest()
        tried = []
        started = time.monotonic()
        for node in self.nodes:
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                break
            tried.append(node)
            try:
                response = rpc.InferenceStub(self.channel(node)).Status(request, timeout=remaining)
                with self.status_lock:
                    self.status_cache = response
                    self.status_cached_at = time.monotonic()
                return response
            except grpc.RpcError as error:
                if error.code() in TRY_ANOTHER_NODE:
                    continue
                raise Rejected(node, error.code(), error.details() or "") from error
        raise NotAnswered(tried)

    def refresh_release(
        self,
        plug_store: Path,
        head: str | None = None,
        tail: str | None = None,
        timeout: float = DEFAULT_DEADLINE,
    ) -> "InferenceClient":
        """Select the latest installed release, falling back to an installed outgoing release."""
        available = [release for release in self.status(timeout).releases if release.model_name == self.model_name]
        available.sort(key=lambda release: not release.latest)
        for served in available:
            folder = plug_store / served.release_id
            if not (folder / "release.json").is_file() and self.artifact_bucket is not None:
                try:
                    if self.artifact_private_bucket is not None and self.aws_region is not None:
                        from serving.artifacts.regional import (
                            Bucket,
                            RegionalArtifactStore,
                        )

                        RegionalArtifactStore(
                            {self.aws_region: Bucket(self.artifact_bucket, self.aws_region)},
                            {self.site_id: Bucket(self.artifact_private_bucket, self.aws_region)},
                            prefix=self.artifact_prefix,
                        ).install(self.model_name, served.release_id, self.aws_region, plug_store, self.site_id)
                    else:
                        from serving.artifacts.registry import S3ArtifactStore

                        S3ArtifactStore(
                            self.artifact_bucket,
                            prefix=self.artifact_prefix,
                            region=self.aws_region,
                        ).install(self.model_name, served.release_id, self.site_id, plug_store)
                except (OSError, ValueError):
                    continue
            try:
                manifest = read_release(folder)
            except (OSError, ValueError, ModelFileError):
                continue
            if manifest.release_id != served.release_id or manifest.model.model_name != self.model_name:
                continue
            site_heads = [card.name for card in manifest.heads if card.site_id == self.site_id]
            site_tails = [card.name for card in manifest.tails if card.site_id == self.site_id]
            chosen_head = head if head in site_heads else (self.head if self.head in site_heads else next(iter(site_heads), None))
            chosen_tail = tail if tail in site_tails else (self.tail if self.tail in site_tails else next(iter(site_tails), None))
            if chosen_head is None or chosen_tail is None:
                continue
            if served.release_id == self.release_id and chosen_head == self.head and chosen_tail == self.tail:
                return self
            return InferenceClient(
                folder,
                self.site_id,
                chosen_head,
                chosen_tail,
                self.nodes,
                self.credentials,
                artifact_bucket=self.artifact_bucket,
                artifact_private_bucket=self.artifact_private_bucket,
                artifact_prefix=self.artifact_prefix,
                aws_region=self.aws_region,
            )
        raise MissingReleasePlugs(f"plugs for a served release of {self.model_name} are not installed on this PC")

    def ask(
        self, node: str, request: pb.ForwardRequest, timeout: float, busy: list[float]
    ) -> tuple[pb.ForwardReply, str, dict[str, str]] | None:
        stub = rpc.InferenceStub(self.channel(node))
        try:
            reply, call = stub.Forward.with_call(request, timeout=timeout)
        except grpc.RpcError as error:
            if error.code() in TRY_ANOTHER_NODE:
                retry = dict(error.trailing_metadata() or ()).get(RETRY_AFTER_HEADER)
                if error.code() == grpc.StatusCode.RESOURCE_EXHAUSTED and retry is not None:
                    busy.append(int(retry) / 1000)
                return None
            raise Rejected(node, error.code(), error.details() or "") from error
        if not reply_matches(request, reply):
            return None
        try:
            from_bytes(reply.tensors, self.manifest.contract.outputs)
        except TensorSizeError:
            return None
        trailing = dict(call.trailing_metadata())
        return reply, trailing.get(NODE_HEADER, node), trailing

    def channel(self, node: str) -> grpc.Channel:
        with self.channels_lock:
            if node not in self.channels:
                self.channels[node] = grpc.secure_channel(node, self.channel_credentials, options=RECONNECT)
            return self.channels[node]

    def close(self) -> None:
        with self.channels_lock:
            for channel in self.channels.values():
                channel.close()
            self.channels.clear()

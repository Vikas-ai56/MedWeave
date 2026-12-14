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

from serving.artifacts import read_plugs, read_release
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
RECONNECT = (
    ("grpc.initial_reconnect_backoff_ms", 200),
    ("grpc.min_reconnect_backoff_ms", 200),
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
    channels: dict[str, grpc.Channel] = field(default_factory=dict, init=False)
    channels_lock: threading.Lock = field(default_factory=threading.Lock, init=False)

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
            return Prediction(
                outputs=self.plugs.tail.run(features),
                labels=self.plugs.tail_card.labels,
                release_id=reply.release_id,
                node=name,
                attempts=len(tried),
                served_class=trailing.get(CLASS_HEADER),
                served_by=trailing.get(SERVED_BY_HEADER),
                forward_ms=int(trailing[FORWARD_MS_HEADER]) if FORWARD_MS_HEADER in trailing else None,
            )
        raise NotAnswered(tried, min(busy) if busy else None)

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

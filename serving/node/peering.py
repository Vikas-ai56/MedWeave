"""A node's neighbours: who they are, how loaded they are, and handing a request to one of them.

Every node polls its neighbours' reports (load, and which releases their workers can serve now) and keeps
the last answer with the measured round trip. When this node cannot serve a request in time it asks
`candidates` which neighbours could, nearest-in-time first, and `relay`s the request to the first that
accepts. Nothing here decides *whether* to forward; the service does (`docs/inference/08-neighbour-placement.md`).

A neighbour is a candidate only if its report is fresh, it can serve the release, it was not recently
unreachable, and the time to reach it plus its expected wait plus its service time still fits in the time
left. For "a neighbour would be faster" the neighbour must also beat the local wait by a margin.
"""

import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import grpc

from serving.contract import RequestClass
from serving.node.tls import Tls
from serving.wire import inference_pb2 as pb
from serving.wire import inference_pb2_grpc as rpc

MAX_MESSAGE_BYTES = 8 * 1024 * 1024
STALE_AFTER = 3.0
SMOOTHING = 0.3


class PeerRefused(Exception):
    def __init__(self, peer: str, code: grpc.StatusCode, details: str = "") -> None:
        super().__init__(f"{peer} refused: {code.name} {details}".strip())
        self.peer, self.code = peer, code


@dataclass(frozen=True)
class PeerSpec:
    name: str
    address: str


@dataclass(frozen=True)
class Candidate:
    peer: PeerSpec
    wait: float
    rtt: float

    @property
    def cost(self) -> float:
        return self.wait + self.rtt


@dataclass
class Seen:
    report: pb.PeerReport
    rtt: float
    at: float


@dataclass
class Counts:
    sent: int = 0
    answered: int = 0
    refused: int = 0


def parse_peer(text: str) -> PeerSpec:
    name, _, address = text.partition("=")
    if not name or not address:
        raise ValueError(f"{text!r} must look like name=host:port")
    return PeerSpec(name, address)


def expected_wait(report: pb.PeerReport, effective: RequestClass) -> float:
    """The scheduler's own estimate of the wait, computed from what a neighbour reports."""
    load = report.load
    capacity = max(1, load.capacity)
    ahead = load.queued_urgent
    if effective is not RequestClass.URGENT:
        ahead += load.queued_routine
    if effective is RequestClass.BATCH:
        ahead += load.queued_batch
    full = load.running >= capacity
    if not full and not ahead:
        return 0.0
    return (ahead * load.service_seconds + (load.service_seconds if full else 0.0)) / capacity


@dataclass
class Peers:
    specs: Sequence[PeerSpec]
    tls: Tls
    interval: float = 1.0
    margin: float = 0.02
    cooldown: float = 2.0
    max_in_flight: int = 8
    clock: Callable[[], float] = time.monotonic
    poll: bool = True
    seen: dict[str, Seen] = field(default_factory=dict, init=False)
    cooling: dict[str, float] = field(default_factory=dict, init=False)
    counts: dict[str, Counts] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.slots = threading.BoundedSemaphore(self.max_in_flight)
        credentials = grpc.ssl_channel_credentials(
            root_certificates=self.tls.authority.read_bytes(),
            private_key=self.tls.key.read_bytes(),
            certificate_chain=self.tls.certificate.read_bytes(),
        )
        options = [
            ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
            ("grpc.initial_reconnect_backoff_ms", 200),
            # Do not lower grpc.min_reconnect_backoff_ms: gRPC C-core uses it as the TLS handshake timeout too.
            ("grpc.max_reconnect_backoff_ms", 2000),  # the default is two minutes: a neighbour that came back would stay unused
        ]
        self.channels = {spec.name: grpc.secure_channel(spec.address, credentials, options=options) for spec in self.specs}
        self.counts = {spec.name: Counts() for spec in self.specs}
        self.thread = threading.Thread(target=self.loop, daemon=True, name="peer-reports")
        if self.poll and self.specs:
            self.thread.start()

    @property
    def names(self) -> frozenset[str]:
        return frozenset(spec.name for spec in self.specs)

    def loop(self) -> None:
        while True:
            self.refresh()
            if self.stop.wait(self.interval):
                return

    def refresh(self) -> None:
        for spec in self.specs:
            started = time.monotonic()
            try:
                report = rpc.PeeringStub(self.channels[spec.name]).Report(pb.ReportRequest(), timeout=self.interval)
            except grpc.RpcError:
                with self.lock:
                    self.seen.pop(spec.name, None)
                continue
            self.record(spec.name, report, time.monotonic() - started)

    def record(self, name: str, report: pb.PeerReport, rtt: float) -> None:
        with self.lock:
            earlier = self.seen.get(name)
            smoothed = rtt if earlier is None else (1 - SMOOTHING) * earlier.rtt + SMOOTHING * rtt
            self.seen[name] = Seen(report, smoothed, self.clock())

    def candidates(
        self, key: str, effective: RequestClass, remaining: float, beat: float | None = None
    ) -> list[Candidate]:
        """Neighbours that could serve this release in the time left; with `beat`, only those faster than it."""
        now = self.clock()
        found = []
        with self.lock:
            for spec in self.specs:
                state = self.seen.get(spec.name)
                if state is None or now - state.at > STALE_AFTER * self.interval or now < self.cooling.get(spec.name, 0.0):
                    continue
                if key not in state.report.serving:
                    continue
                wait = expected_wait(state.report, effective)
                if wait + state.rtt + state.report.load.service_seconds > remaining:
                    continue
                if beat is not None and wait + state.rtt + self.margin >= beat:
                    continue
                found.append(Candidate(spec, wait, state.rtt))
        return sorted(found, key=lambda candidate: candidate.cost)

    def relay(
        self, peer: PeerSpec, request: pb.ForwardRequest, site: str, timeout: float
    ) -> tuple[pb.ForwardReply, dict[str, str]]:
        if not self.slots.acquire(blocking=False):
            raise PeerRefused(peer.name, grpc.StatusCode.RESOURCE_EXHAUSTED, "too many forwards in flight")
        counts = self.counts[peer.name]
        counts.sent += 1
        try:
            reply, call = rpc.PeeringStub(self.channels[peer.name]).Relay.with_call(
                pb.RelayRequest(request=request, site_id=site), timeout=timeout
            )
        except grpc.RpcError as error:
            counts.refused += 1
            if error.code() in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED):
                with self.lock:
                    self.cooling[peer.name] = self.clock() + self.cooldown
                    self.seen.pop(peer.name, None)
            raise PeerRefused(peer.name, error.code(), error.details() or "") from error
        finally:
            self.slots.release()
        counts.answered += 1
        return reply, dict(call.trailing_metadata())

    def close(self) -> None:
        self.stop.set()
        if self.thread.is_alive():
            self.thread.join(timeout=2)
        for channel in self.channels.values():
            channel.close()

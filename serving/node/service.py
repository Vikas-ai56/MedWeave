"""The node's gRPC services: check the caller and the bytes, schedule the work, place it, check the reply.

`Forward` (hospitals) checks in this order and each check refuses before any worker is called: who is
calling (the site id in the device certificate), whether that site may use this release, whether the tensors
are the contract's count and sizes. The request's class is then limited to the lowest of what it asked for,
what its site may ask for and what its model allows, and the scheduler grants a slot or refuses:
`RESOURCE_EXHAUSTED` with a retry-after ("busy, try another node") or `DEADLINE_EXCEEDED`. The reply is
checked too (same ids, contract sizes) and stamped with this node's name, the node whose workers ran it and
the class it was served in, in trailing metadata. A worker that cannot answer gives `UNAVAILABLE`, which tells
the client to try another node. Nothing here stores or logs a tensor. Design: docs/inference/04-gateway-protection.md.

Neighbours (docs/inference/08-neighbour-placement.md). With neighbours configured, a node that cannot serve a
request itself hands it to one and returns that neighbour's answer to the hospital, so the hospital sees a
slower answer instead of a refusal. It does so when its workers are down (checked before and after trying them),
when it is busy, and, for urgent requests only, when a neighbour's expected wait is clearly shorter than its
own. A node never forwards a request it received from a neighbour, so the work moves at most one hop.
`PeeringService` is the neighbour-facing side: `Relay` accepts forwarded work and `Report` says how loaded
this node is. Only a certificate from a configured neighbour opens it.
"""

import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass

import grpc
from cryptography import x509
from cryptography.x509.oid import NameOID

from serving.contract import RequestClass, ServedRelease, lowest, model_ceiling
from serving.node.backends import Placement, Unavailable
from serving.node.catalog import Catalog, Offer
from serving.node.deny import DenyList
from serving.node.health import Health
from serving.node.peering import PeerRefused, Peers
from serving.node.scheduler import Busy, Cancelled, Expired, Granted, Scheduler
from serving.wire import inference_pb2 as pb
from serving.wire import inference_pb2_grpc as rpc
from serving.wire.classes import from_wire
from serving.wire.messages import reply_matches
from serving.wire.tensor_bytes import TensorSizeError, from_bytes

NODE_HEADER = "x-medweave-node"
CLASS_HEADER = "x-medweave-class"
RETRY_AFTER_HEADER = "x-medweave-retry-after-ms"
SERVED_BY_HEADER = "x-medweave-served-by"
FORWARD_MS_HEADER = "x-medweave-forward-ms"
DEFAULT_TIMEOUT = 5.0
RESERVE = 0.05
PEER_UNIT = "peer"
CRITICALITY = {"critical": pb.CRITICAL, "routine": pb.ROUTINE}


def caller_site(context: grpc.ServicerContext) -> str | None:
    certificates = context.auth_context().get("x509_pem_cert")
    if not certificates or len(certificates) != 1:
        return None
    certificate = x509.load_pem_x509_certificate(certificates[0])
    units = certificate.subject.get_attributes_for_oid(NameOID.ORGANIZATIONAL_UNIT_NAME)
    if [unit.value for unit in units] != ["device"]:
        return None
    try:
        names = certificate.extensions.get_extension_for_class(x509.SubjectAlternativeName).value.get_values_for_type(
            x509.DNSName
        )
    except x509.ExtensionNotFound:
        return None
    return names[0] if len(names) == 1 else None


def caller_peer(context: grpc.ServicerContext, known: frozenset[str]) -> str | None:
    """The neighbour's name if the certificate is a peer certificate for a configured neighbour."""
    pems = context.auth_context().get("x509_pem_cert")
    if not pems or len(pems) != 1:
        return None
    certificate = x509.load_pem_x509_certificate(pems[0])
    names = certificate.subject.get_attributes_for_oid(NameOID.COMMON_NAME)
    units = certificate.subject.get_attributes_for_oid(NameOID.ORGANIZATIONAL_UNIT_NAME)
    name = names[0].value if len(names) == 1 else None
    return name if name in known and [unit.value for unit in units] == [PEER_UNIT] else None


def gone(context: grpc.ServicerContext) -> Callable[[], bool]:
    """True once the caller has cancelled or its deadline has passed, so queued work for it can be dropped."""
    return lambda: not context.is_active()


class NoWorker(Exception):
    """None of this node's workers could answer the request."""


class Limiter:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.taken = 0
        self.lock = threading.Lock()

    def take(self) -> bool:
        with self.lock:
            if self.taken >= self.limit:
                return False
            self.taken += 1
            return True

    def give(self) -> None:
        with self.lock:
            self.taken -= 1


@dataclass(frozen=True)
class Relayed:
    reply: pb.ForwardReply
    served_by: str
    tier: str | None
    seconds: float


@dataclass(frozen=True)
class Failure:
    code: grpc.StatusCode
    message: str
    retry_after: float | None = None


class InferenceService(rpc.InferenceServicer):
    def __init__(
        self,
        node_name: str,
        catalog: Catalog,
        placement: Placement,
        scheduler: Scheduler,
        peers: Peers | None = None,
        health: Health | None = None,
        foreign_limit: int | None = None,
        deny_list: DenyList | None = None,
    ) -> None:
        self.node_name = node_name
        self.catalog = catalog
        self.placement = placement
        self.scheduler = scheduler
        self.peers = peers
        self.health = health or Health()
        self.foreign = Limiter(foreign_limit if foreign_limit is not None else max(1, scheduler.policy.capacity // 2))
        self.deny_list = deny_list or DenyList()

    def Forward(self, request: pb.ForwardRequest, context: grpc.ServicerContext) -> pb.ForwardReply:
        certificates = context.auth_context().get("x509_pem_cert", ())
        if certificates and self.deny_list.denies(certificates[0]):
            context.abort(grpc.StatusCode.PERMISSION_DENIED, "device certificate is denied")
        site = caller_site(context)
        if site is None:
            context.abort(grpc.StatusCode.UNAUTHENTICATED, "no site identity in the certificate")
        offer, effective, deadline_at = self.admit(request, site, context)
        release = offer.release
        key = release.release_id
        tried_neighbours = False
        if self.peers is not None:
            beat = None
            if self.health.is_down(key):
                tried_neighbours = True
            elif effective is RequestClass.URGENT:
                beat, tried_neighbours = self.scheduler.quote(effective, key), True
            if tried_neighbours:
                relayed = self.neighbours(request, site, release, effective, deadline_at, beat)
                if relayed is not None:
                    return self.answer(context, relayed)
                tried_neighbours = beat is None
        failure: Failure | None = None
        try:
            with self.scheduler.slot(
                site=site, key=key, effective=effective, deadline_at=deadline_at, cancelled=gone(context)
            ) as granted:
                reply = self.place(request, release, deadline_at, gone(context))
        except Cancelled:
            context.abort(grpc.StatusCode.CANCELLED, "the caller gave up")
        except Busy as busy:
            failure = Failure(grpc.StatusCode.RESOURCE_EXHAUSTED, f"busy: {busy.reason}", busy.retry_after)
        except NoWorker:
            failure = Failure(grpc.StatusCode.UNAVAILABLE, "no worker could answer in time")
        except Expired:
            context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "the deadline passed while waiting for a slot")
        if failure is None:
            return self.answer(context, Relayed(reply, self.node_name, granted.tier.value, 0.0))
        if self.peers is not None and not tried_neighbours:
            relayed = self.neighbours(request, site, release, effective, deadline_at, None)
            if relayed is not None:
                return self.answer(context, relayed)
        self.refuse(context, failure)

    def admit(
        self, request: pb.ForwardRequest, site: str, context: grpc.ServicerContext
    ) -> tuple[Offer, RequestClass, float]:
        """The checks every request passes, hospital's or neighbour's: entitlement, sizes, class, deadline."""
        offer = self.catalog.find(request.release_id)
        if offer is None or site not in offer.release.site_ids:
            context.abort(grpc.StatusCode.PERMISSION_DENIED, "this release is not available to this site")
        try:
            if str(uuid.UUID(request.request_id)) != request.request_id:
                raise ValueError("not a canonical UUID")
        except ValueError:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "request_id must be a UUID")
        try:
            from_bytes(request.tensors, offer.release.contract.inputs)
        except TensorSizeError as error:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
        effective = lowest(
            from_wire(request.request_class), self.catalog.ceiling(site), model_ceiling(offer.criticality)
        )
        remaining = context.time_remaining()
        allowed = min(DEFAULT_TIMEOUT if remaining is None else remaining, self.scheduler.policy.deadline_caps[effective])
        return offer, effective, self.scheduler.clock() + allowed

    def answer(self, context: grpc.ServicerContext, relayed: Relayed) -> pb.ForwardReply:
        metadata = [(NODE_HEADER, self.node_name), (SERVED_BY_HEADER, relayed.served_by)]
        if relayed.tier is not None:
            metadata.append((CLASS_HEADER, relayed.tier))
        if relayed.served_by != self.node_name:
            metadata.append((FORWARD_MS_HEADER, str(round(relayed.seconds * 1000))))
        context.set_trailing_metadata(tuple(metadata))
        return relayed.reply

    def refuse(self, context: grpc.ServicerContext, failure: Failure) -> None:
        metadata = [(NODE_HEADER, self.node_name)]
        if failure.retry_after is not None:
            metadata.append((RETRY_AFTER_HEADER, str(round(failure.retry_after * 1000))))
        context.set_trailing_metadata(tuple(metadata))
        context.abort(failure.code, failure.message)

    def neighbours(
        self,
        request: pb.ForwardRequest,
        site: str,
        release: ServedRelease,
        effective: RequestClass,
        deadline_at: float,
        beat: float | None,
    ) -> Relayed | None:
        """Hand the request to the first neighbour that accepts it, with only the time that is left."""
        assert self.peers is not None
        remaining = deadline_at - self.scheduler.clock() - RESERVE
        for candidate in self.peers.candidates(release.release_id, effective, remaining, beat):
            budget = deadline_at - self.scheduler.clock() - RESERVE
            if budget <= 0:
                break
            started = time.monotonic()
            try:
                reply, trailing = self.peers.relay(candidate.peer, request, site, budget)
                from_bytes(reply.tensors, release.contract.outputs)
            except (PeerRefused, TensorSizeError):
                continue
            if reply_matches(request, reply):
                return Relayed(
                    reply, trailing.get(NODE_HEADER, candidate.peer.name), trailing.get(CLASS_HEADER), time.monotonic() - started
                )
        return None

    def place(
        self,
        request: pb.ForwardRequest,
        release: ServedRelease,
        deadline_at: float,
        cancelled: Callable[[], bool] = lambda: False,
    ) -> pb.ForwardReply:
        tried = False
        for backend in self.placement.backends(release):
            if cancelled():
                raise Cancelled
            budget = deadline_at - self.scheduler.clock() - RESERVE
            if budget <= 0:
                break
            tried = True
            try:
                reply = backend.forward(request, timeout=budget)
                from_bytes(reply.tensors, release.contract.outputs)
            except (Unavailable, TensorSizeError):
                continue
            if reply_matches(request, reply):
                self.health.worked(release.release_id)
                return reply
        if tried:
            self.health.failed(release.release_id)
        raise NoWorker

    def Status(self, request: pb.StatusRequest, context: grpc.ServicerContext) -> pb.StatusReply:
        site = caller_site(context)
        if site is None:
            context.abort(grpc.StatusCode.UNAUTHENTICATED, "no site identity in the certificate")
        context.set_trailing_metadata(((NODE_HEADER, self.node_name),))
        return pb.StatusReply(
            releases=[
                pb.ReleaseStatus(
                    model_name=offer.model_name,
                    release_id=offer.release.release_id,
                    latest=offer.latest,
                    criticality=CRITICALITY[offer.criticality.value],
                )
                for offer in self.catalog.offers_for(site)
            ],
            load=self.node_load(),
        )

    def node_load(self) -> pb.NodeLoad:
        load = self.scheduler.load()
        return pb.NodeLoad(
            running=load.running,
            capacity=load.capacity,
            queued_urgent=load.queued[RequestClass.URGENT],
            queued_routine=load.queued[RequestClass.ROUTINE],
            queued_batch=load.queued[RequestClass.BATCH],
            service_seconds=load.service,
        )


class PeeringService(rpc.PeeringServicer):
    """What neighbours may ask of this node. Forwarded work gets the same checks and the same scheduler as a
    hospital's own, under the hospital's name, so fair share still counts it; it is capped so a neighbour in
    trouble cannot take over this node, and it is never forwarded again."""

    def __init__(self, inference: InferenceService, known: frozenset[str]) -> None:
        self.inference = inference
        self.known = known

    def Relay(self, request: pb.RelayRequest, context: grpc.ServicerContext) -> pb.ForwardReply:
        inference = self.inference
        if caller_peer(context, self.known) is None:
            context.abort(grpc.StatusCode.PERMISSION_DENIED, "only a configured neighbour may relay work")
        site, inner = request.site_id, request.request
        offer, effective, deadline_at = inference.admit(inner, site, context)
        key = offer.release.release_id
        if inference.health.is_down(key):
            inference.refuse(context, Failure(grpc.StatusCode.UNAVAILABLE, "this node's workers are down"))
        if not inference.foreign.take():
            inference.refuse(context, Failure(grpc.StatusCode.RESOURCE_EXHAUSTED, "too much forwarded work", 0.1))
        try:
            with inference.scheduler.slot(
                site=site, key=key, effective=effective, deadline_at=deadline_at, cancelled=gone(context)
            ) as granted:
                reply = inference.place(inner, offer.release, deadline_at, gone(context))
        except Cancelled:
            context.abort(grpc.StatusCode.CANCELLED, "the caller gave up")
        except Busy as busy:
            inference.refuse(context, Failure(grpc.StatusCode.RESOURCE_EXHAUSTED, f"busy: {busy.reason}", busy.retry_after))
        except NoWorker:
            inference.refuse(context, Failure(grpc.StatusCode.UNAVAILABLE, "no worker could answer in time"))
        except Expired:
            context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "the deadline passed while waiting for a slot")
        finally:
            inference.foreign.give()
        self.stamp(context, granted)
        return reply

    def stamp(self, context: grpc.ServicerContext, granted: Granted) -> None:
        context.set_trailing_metadata(((NODE_HEADER, self.inference.node_name), (CLASS_HEADER, granted.tier.value)))

    def Report(self, request: pb.ReportRequest, context: grpc.ServicerContext) -> pb.PeerReport:
        if caller_peer(context, self.known) is None:
            context.abort(grpc.StatusCode.PERMISSION_DENIED, "only a configured neighbour may read this node's load")
        inference = self.inference
        serving = [
            offer.release.release_id
            for offer in inference.catalog.offers()
            if not inference.health.is_down(offer.release.release_id)
        ]
        return pb.PeerReport(load=inference.node_load(), serving=serving)

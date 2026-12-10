"""The node's gRPC service: check the caller and the bytes, schedule the work, place it, check the reply.

Checks run in this order and each refuses before any worker is called: who is calling (the site id in
the device certificate), whether that site may use this release, whether the tensors are the contract's
count and sizes. The request's class is then limited to the lowest of what it asked for, what its site may
ask for and what its model allows, and the scheduler grants a slot or refuses: `RESOURCE_EXHAUSTED` with a
retry-after ("busy, try another node") or `DEADLINE_EXCEEDED`. The reply is checked too (same ids, contract
sizes) and stamped with this node's name and the class it was served in, in trailing metadata. A worker that
cannot answer gives `UNAVAILABLE`, which tells the client to try another node. Nothing here stores or logs a
tensor. Design: docs/inference/04-gateway-protection.md.
"""


import grpc

from serving.contract import RequestClass, ServedRelease, lowest, model_ceiling
from serving.node.backends import Placement, Unavailable
from serving.node.catalog import Catalog
from serving.node.scheduler import Busy, Expired, Scheduler
from serving.wire import inference_pb2 as pb
from serving.wire import inference_pb2_grpc as rpc
from serving.wire.classes import from_wire
from serving.wire.messages import reply_matches
from serving.wire.tensor_bytes import TensorSizeError, from_bytes

NODE_HEADER = "x-medweave-node"
CLASS_HEADER = "x-medweave-class"
RETRY_AFTER_HEADER = "x-medweave-retry-after-ms"
DEFAULT_TIMEOUT = 5.0
RESERVE = 0.05
CRITICALITY = {"critical": pb.CRITICAL, "routine": pb.ROUTINE}


def caller_site(context: grpc.ServicerContext) -> str | None:
    names = context.auth_context().get("x509_common_name")
    if not names or len(names) != 1:
        return None
    return names[0].decode()


class InferenceService(rpc.InferenceServicer):
    def __init__(self, node_name: str, catalog: Catalog, placement: Placement, scheduler: Scheduler) -> None:
        self.node_name = node_name
        self.catalog = catalog
        self.placement = placement
        self.scheduler = scheduler

    def Forward(self, request: pb.ForwardRequest, context: grpc.ServicerContext) -> pb.ForwardReply:
        site = caller_site(context)
        if site is None:
            context.abort(grpc.StatusCode.UNAUTHENTICATED, "no site identity in the certificate")
        offer = self.catalog.find(request.release_id)
        if offer is None or site not in offer.release.site_ids:
            context.abort(grpc.StatusCode.PERMISSION_DENIED, "this release is not available to this site")
        try:
            from_bytes(request.tensors, offer.release.contract.inputs)
        except TensorSizeError as error:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
        effective = lowest(
            from_wire(request.request_class), self.catalog.ceiling(site), model_ceiling(offer.criticality)
        )
        remaining = context.time_remaining()
        allowed = min(DEFAULT_TIMEOUT if remaining is None else remaining, self.scheduler.policy.deadline_caps[effective])
        deadline_at = self.scheduler.clock() + allowed
        try:
            with self.scheduler.slot(
                site=site, key=offer.release.release_id, effective=effective, deadline_at=deadline_at
            ) as granted:
                reply = self.place(request, offer.release, context, deadline_at)
        except Busy as busy:
            context.set_trailing_metadata(
                ((NODE_HEADER, self.node_name), (RETRY_AFTER_HEADER, str(round(busy.retry_after * 1000))))
            )
            context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, f"busy: {busy.reason}")
        except Expired:
            context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "the deadline passed while waiting for a slot")
        context.set_trailing_metadata(((NODE_HEADER, self.node_name), (CLASS_HEADER, granted.tier.value)))
        return reply

    def place(
        self, request: pb.ForwardRequest, release: ServedRelease, context: grpc.ServicerContext, deadline_at: float
    ) -> pb.ForwardReply:
        for backend in self.placement.backends(release):
            budget = deadline_at - self.scheduler.clock() - RESERVE
            if budget <= 0:
                break
            try:
                reply = backend.forward(request, timeout=budget)
                from_bytes(reply.tensors, release.contract.outputs)
            except (Unavailable, TensorSizeError):
                continue
            if reply_matches(request, reply):
                return reply
        context.abort(grpc.StatusCode.UNAVAILABLE, "no worker could answer in time")

    def Status(self, request: pb.StatusRequest, context: grpc.ServicerContext) -> pb.StatusReply:
        site = caller_site(context)
        if site is None:
            context.abort(grpc.StatusCode.UNAUTHENTICATED, "no site identity in the certificate")
        context.set_trailing_metadata(((NODE_HEADER, self.node_name),))
        load = self.scheduler.load()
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
            load=pb.NodeLoad(
                running=load.running,
                capacity=load.capacity,
                queued_urgent=load.queued[RequestClass.URGENT],
                queued_routine=load.queued[RequestClass.ROUTINE],
                queued_batch=load.queued[RequestClass.BATCH],
                service_seconds=load.service,
            ),
        )

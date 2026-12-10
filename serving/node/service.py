"""The node's gRPC service: check the caller and the bytes, place the work, check the reply.

Checks run in this order and each refuses before any worker is called: who is calling (the site id in
the device certificate), whether that site may use this release, and whether the tensors are the
contract's count and sizes. The reply is checked too (same ids, contract sizes) and stamped with this
node's name in trailing metadata. Nothing here stores or logs a tensor. A worker that cannot answer gives
`UNAVAILABLE`, which tells the client to try another node. A request class and its ceiling are not in the
wire yet; the scheduler adds them. Design: docs/inference/04-gateway-protection.md.
"""

import time

import grpc

from serving.contract import ServedRelease
from serving.node.backends import Placement, Unavailable
from serving.node.catalog import Catalog
from serving.wire import inference_pb2 as pb
from serving.wire import inference_pb2_grpc as rpc
from serving.wire.messages import reply_matches
from serving.wire.tensor_bytes import TensorSizeError, from_bytes

NODE_HEADER = "x-medweave-node"
DEFAULT_TIMEOUT = 5.0
RESERVE = 0.05
CRITICALITY = {"critical": pb.CRITICAL, "routine": pb.ROUTINE}


def caller_site(context: grpc.ServicerContext) -> str | None:
    names = context.auth_context().get("x509_common_name")
    if not names or len(names) != 1:
        return None
    return names[0].decode()


class InferenceService(rpc.InferenceServicer):
    def __init__(self, node_name: str, catalog: Catalog, placement: Placement) -> None:
        self.node_name = node_name
        self.catalog = catalog
        self.placement = placement

    def Forward(self, request: pb.ForwardRequest, context: grpc.ServicerContext) -> pb.ForwardReply:
        site = caller_site(context)
        if site is None:
            context.abort(grpc.StatusCode.UNAUTHENTICATED, "no site identity in the certificate")
        offer = self.catalog.find(request.release_id)
        if offer is None or site not in offer.release.site_ids:
            context.abort(grpc.StatusCode.PERMISSION_DENIED, "this release is not available to this site")
        contract = offer.release.contract
        try:
            from_bytes(request.tensors, contract.inputs)
        except TensorSizeError as error:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
        reply = self.place(request, offer.release, context)
        context.set_trailing_metadata(((NODE_HEADER, self.node_name),))
        return reply

    def place(self, request: pb.ForwardRequest, release: ServedRelease, context: grpc.ServicerContext) -> pb.ForwardReply:
        remaining = context.time_remaining()
        deadline = time.monotonic() + (DEFAULT_TIMEOUT if remaining is None else remaining)
        for backend in self.placement.backends(release):
            budget = deadline - time.monotonic() - RESERVE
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
        return pb.StatusReply(
            releases=[
                pb.ReleaseStatus(
                    model_name=offer.model_name,
                    release_id=offer.release.release_id,
                    latest=offer.latest,
                    criticality=CRITICALITY[offer.criticality.value],
                )
                for offer in self.catalog.offers_for(site)
            ]
        )

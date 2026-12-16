"""Forward request and reply. A reply echoes its request's ids so callers can match the two."""

import uuid
from collections.abc import Iterable

from serving.contract import RequestClass
from serving.wire import inference_pb2 as pb
from serving.wire.classes import to_wire


def make_request(
    release_id: str,
    payloads: Iterable[bytes],
    request_class: RequestClass = RequestClass.ROUTINE,
    request_id: str | None = None,
) -> pb.ForwardRequest:
    return pb.ForwardRequest(
        request_id=request_id or str(uuid.uuid4()),
        release_id=release_id,
        tensors=payloads,
        request_class=to_wire(request_class),
    )


def make_reply(request: pb.ForwardRequest, payloads: Iterable[bytes]) -> pb.ForwardReply:
    return pb.ForwardReply(request_id=request.request_id, release_id=request.release_id, tensors=payloads)


def reply_matches(request: pb.ForwardRequest, reply: pb.ForwardReply) -> bool:
    return reply.request_id == request.request_id and reply.release_id == request.release_id

"""Forward request and reply. A reply echoes its request's ids so callers can match the two."""

import uuid
from collections.abc import Iterable

from serving.wire import inference_pb2 as pb


def make_request(release_id: str, payloads: Iterable[bytes]) -> pb.ForwardRequest:
    return pb.ForwardRequest(request_id=str(uuid.uuid4()), release_id=release_id, tensors=payloads)


def make_reply(request: pb.ForwardRequest, payloads: Iterable[bytes]) -> pb.ForwardReply:
    return pb.ForwardReply(request_id=request.request_id, release_id=request.release_id, tensors=payloads)


def reply_matches(request: pb.ForwardRequest, reply: pb.ForwardReply) -> bool:
    return reply.request_id == request.request_id and reply.release_id == request.release_id

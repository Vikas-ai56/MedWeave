"""Requests get fresh ids; a reply echoes them and matches only its own request."""

import uuid

from serving.wire import inference_pb2 as pb
from serving.wire import make_reply, make_request, reply_matches


def test_each_request_gets_a_fresh_uuid():
    first, second = make_request("release-a", [b"\x00"]), make_request("release-a", [b"\x00"])
    assert str(uuid.UUID(first.request_id)) == first.request_id
    assert first.request_id != second.request_id


def test_a_reply_matches_only_its_own_request():
    request = make_request("release-a", [b"\x01"])
    assert reply_matches(request, make_reply(request, [b"\x02"]))
    assert not reply_matches(request, pb.ForwardReply(request_id=str(uuid.uuid4()), release_id="release-a"))
    assert not reply_matches(request, pb.ForwardReply(request_id=request.request_id, release_id="release-b"))

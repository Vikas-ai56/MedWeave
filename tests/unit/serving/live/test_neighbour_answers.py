"""A neighbour's answer is checked like a worker's before it is passed on: same ids, contract sizes."""

import grpc

from serving.contract import RequestClass
from serving.node import PeerRefused, PeerSpec, Scheduler
from serving.node.peering import Candidate
from serving.node.service import InferenceService
from serving.wire import inference_pb2 as pb
from serving.wire.messages import make_reply, make_request


class FakePeers:
    def __init__(self, replies):
        self.replies = replies
        self.asked = []

    def candidates(self, key, effective, remaining, beat=None):
        return [Candidate(PeerSpec(name, "x:1"), 0.0, 0.001) for name in self.replies]

    def relay(self, peer, request, site, timeout):
        self.asked.append(peer.name)
        answer = self.replies[peer.name](request)
        if answer is None:
            raise PeerRefused(peer.name, grpc.StatusCode.UNAVAILABLE)
        return answer, {"x-medweave-node": peer.name, "x-medweave-class": "routine"}


def setup(stack, replies):
    peers = FakePeers(replies)
    service = InferenceService("node-a", stack.catalog, placement=None, scheduler=Scheduler(), peers=peers)
    release = stack.catalog.manifest.models[0].latest
    request = make_request(release.release_id, [b""], RequestClass.ROUTINE, "ticket-1")
    sizes = [bytes(spec.nbytes) for spec in release.contract.outputs]
    return service, peers, release, request, sizes


def ask(service, release, request):
    return service.neighbours(request, "inst-1", release, RequestClass.ROUTINE, service.scheduler.clock() + 5, None)


def test_an_answer_with_another_request_id_is_discarded_and_the_next_neighbour_is_asked(stack):
    service, peers, release, request, sizes = setup(stack, {})
    peers.replies = {
        "liar": lambda r: pb.ForwardReply(request_id="someone-else", release_id=r.release_id, tensors=sizes),
        "honest": lambda r: make_reply(r, sizes),
    }
    relayed = ask(service, release, request)
    assert peers.asked == ["liar", "honest"]
    assert relayed is not None
    assert relayed.served_by == "honest"


def test_an_answer_of_the_wrong_size_is_discarded(stack):
    service, peers, release, request, _ = setup(stack, {})
    peers.replies = {"short": lambda r: make_reply(r, [b"\x00" * 7])}
    assert ask(service, release, request) is None


def test_a_neighbour_that_refuses_is_skipped(stack):
    service, peers, release, request, sizes = setup(stack, {})
    peers.replies = {"down": lambda r: None, "up": lambda r: make_reply(r, sizes)}
    assert ask(service, release, request).served_by == "up"

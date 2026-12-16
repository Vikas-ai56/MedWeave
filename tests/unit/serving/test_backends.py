import httpx

from serving.node.backends import HttpBackend
from serving.wire import inference_pb2 as pb


def test_http_worker_retries_modal_cold_start_and_sends_both_credentials():
    request = pb.ForwardRequest(request_id="ticket", release_id="release")
    reply = pb.ForwardReply(request_id="ticket", release_id="release").SerializeToString()
    seen = []

    def respond(request):
        seen.append(request)
        if len(seen) == 1:
            return httpx.Response(503, request=request)
        return httpx.Response(200, content=reply, request=request)

    client = httpx.Client(base_url="https://worker", transport=httpx.MockTransport(respond))
    backend = HttpBackend("https://worker", client=client, worker_key="worker-secret", proxy_token="wk-id.ws-secret")
    try:
        assert backend.forward(request, timeout=2) == pb.ForwardReply.FromString(reply)
    finally:
        backend.close()

    assert len(seen) == 2
    assert all(item.headers["X-MedWeave-Worker-Key"] == "worker-secret" for item in seen)
    assert all(item.headers["Authorization"] == "Bearer wk-id.ws-secret" for item in seen)

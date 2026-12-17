"""The login gate in front of the dashboard: default deny, with a small list of open paths."""

import pytest
from fastapi import FastAPI, WebSocket
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from console.auth import Throttle, hash_password
from console.config import GateConfig
from console.gate import COOKIE, Gate

PASSWORD = "a long enough password"
CONFIG = GateConfig(hash_password(PASSWORD), b"k" * 32)


def stub() -> FastAPI:
    app = FastAPI()
    calls: list[str] = []
    app.state.calls = calls

    @app.get("/api/healthz")
    def healthz():
        return {"ok": True}

    @app.post("/api/ec2/power")
    def power():
        calls.append("power")
        return {"done": True}

    @app.get("/")
    def page():
        return {"page": "dashboard"}

    @app.websocket("/ws")
    async def ws(socket: WebSocket):
        await socket.accept()
        await socket.send_json({"type": "init"})
        await socket.close()

    return app


@pytest.fixture
def app() -> FastAPI:
    return stub()


@pytest.fixture
def client(app) -> TestClient:
    return TestClient(Gate(app, CONFIG, Throttle(limit=3)), base_url="https://dash.test")


def sign_in(client: TestClient) -> None:
    assert client.post("/gate/login", json={"password": PASSWORD}).status_code == 200


def test_health_checks_are_open_and_nothing_else_is(client):
    assert client.get("/api/healthz").json() == {"ok": True}
    assert client.get("/healthz").status_code == 404  # open, so it reaches the app, which has no such route


@pytest.mark.parametrize("method,path", [("post", "/api/ec2/power"), ("get", "/api/anything"), ("post", "/api/security/issue"),
                                          ("get", "/api/export"), ("post", "//api/ec2/power"), ("post", "/api/ec2/power/")])  # fmt: skip
def test_api_without_a_session_is_refused_and_never_reaches_the_app(client, app, method, path):
    assert getattr(client, method)(path).status_code == 401
    assert app.state.calls == []


def test_a_page_request_gets_the_login_page(client):
    response = client.get("/")
    assert response.status_code == 200 and "MedWeave control plane" in response.text and "dashboard" not in response.text.lower().replace("control plane", "")


def test_signed_in_requests_reach_the_app(client, app):
    sign_in(client)
    assert client.get("/").json() == {"page": "dashboard"}
    assert client.post("/api/ec2/power").json() == {"done": True}
    assert app.state.calls == ["power"]


def test_cookie_flags_and_response_hardening(client):
    response = client.post("/gate/login", json={"password": PASSWORD})
    header = response.headers["set-cookie"].lower()
    assert all(flag in header for flag in ("httponly", "secure", "samesite=strict"))
    assert response.headers["x-frame-options"] == "DENY" and response.headers["cache-control"] == "no-store"
    assert client.get("/api/healthz").headers["x-frame-options"] == "DENY"  # added to the app's own responses too


def test_wrong_and_malformed_logins_set_no_cookie(client):
    assert client.post("/gate/login", json={"password": "wrong password!!"}).status_code == 401
    assert client.post("/gate/login", content=b"not json").status_code == 400
    assert client.post("/gate/login", json={"password": 5}).status_code == 400
    assert client.post("/gate/login", content=b"x" * 5000).status_code == 400
    assert COOKIE not in client.cookies


def test_failures_are_throttled_even_for_the_right_password(client):
    for _ in range(3):
        assert client.post("/gate/login", json={"password": "nope nope nope"}).status_code == 401
    assert client.post("/gate/login", json={"password": PASSWORD}).status_code == 429


def test_session_and_logout(client):
    assert client.get("/gate/session").json() == {"authenticated": False}
    sign_in(client)
    assert client.get("/gate/session").json() == {"authenticated": True}
    client.post("/gate/logout")
    assert client.get("/gate/session").json() == {"authenticated": False}


def test_an_expired_session_is_refused():
    now = [1000.0]
    app = stub()
    client = TestClient(Gate(app, GateConfig(hash_password(PASSWORD), b"k" * 32, session_seconds=60), clock=lambda: now[0]), base_url="https://dash.test")
    sign_in(client)
    assert client.post("/api/ec2/power").status_code == 200
    now[0] += 61
    assert client.post("/api/ec2/power").status_code == 401


def test_websocket_needs_the_session(client):
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/ws"):
        pass
    sign_in(client)
    cookie = {"cookie": f"{COOKIE}={client.cookies[COOKIE]}"}  # the test client opens ws://, which a Secure cookie is not sent to
    with client.websocket_connect("/ws", headers=cookie) as socket:
        assert socket.receive_json() == {"type": "init"}


def test_the_real_dashboard_is_unreachable_without_a_session(monkeypatch):
    from control_plane import aws_ops
    from control_plane.app import app as dashboard

    def forbidden(*args, **kwargs):
        raise AssertionError("an unauthenticated request reached AWS operations")

    monkeypatch.setattr(aws_ops, "set_ec2_power", forbidden)
    monkeypatch.setattr(aws_ops, "inject_fault", forbidden)
    client = TestClient(Gate(dashboard, CONFIG), base_url="https://dash.test")
    assert client.post("/api/ec2/power", json={"node": "mumbai", "action": "stop"}).status_code == 401
    assert client.post("/api/chaos/inject", json={"node": "mumbai", "target": "worker", "action": "stop"}).status_code == 401
    assert client.post("/api/security/issue", json={}).status_code == 401
    assert client.get("/api/overview").status_code == 401
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/ws"):
        pass

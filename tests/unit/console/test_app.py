"""The console's HTTP surface: who may call what."""

import pytest
from fastapi.testclient import TestClient

from console.app import COOKIE, create_app
from console.auth import Throttle, hash_password
from console.config import ConfigError, ConsoleConfig
from console.runs import Busy, Unavailable

PASSWORD = "a long enough password"


class FakeLauncher:
    def __init__(self) -> None:
        self.started = 0
        self.busy = False
        self.unavailable = False

    def start(self) -> str:
        if self.unavailable:
            raise Unavailable("the coordinator for this deployment runs on inst-3; this console is on inst-1")
        if self.busy:
            raise Busy("a run is already in progress")
        self.started += 1
        return "20261217T100000"

    def stop(self) -> None:
        if not self.busy:
            raise RuntimeError("no run is in progress")

    def status(self) -> dict:
        return {"state": "idle", "events": []}


@pytest.fixture
def config(tmp_path) -> ConsoleConfig:
    return ConsoleConfig(tmp_path / "d.json", tmp_path / "h.json", tmp_path, hash_password(PASSWORD), b"k" * 32)


@pytest.fixture
def launcher() -> FakeLauncher:
    return FakeLauncher()


@pytest.fixture
def client(config, launcher) -> TestClient:
    app = create_app(config, lambda: {"sites": [], "control": {"reachable": True}}, launcher, Throttle(limit=3))
    return TestClient(app, base_url="https://console.test")


def sign_in(client: TestClient) -> None:
    assert client.post("/api/login", json={"password": PASSWORD}).status_code == 200


def test_health_check_and_page_need_no_login(client):
    assert client.get("/healthz").json() == {"ok": True}
    assert "MedWeave console" in client.get("/").text


@pytest.mark.parametrize("method,path", [("get", "/api/fleet"), ("get", "/api/run"), ("post", "/api/run/start"), ("post", "/api/run/stop")])
def test_api_refuses_without_a_session(client, method, path):
    kwargs = {"json": {"confirm": True}} if path.endswith("start") else {}
    assert getattr(client, method)(path, **kwargs).status_code == 401


def test_wrong_password_is_refused_and_sets_no_cookie(client):
    response = client.post("/api/login", json={"password": "wrong password!!"})
    assert response.status_code == 401 and COOKIE not in response.cookies


def test_login_cookie_is_http_only_secure_and_strict(client):
    header = client.post("/api/login", json={"password": PASSWORD}).headers["set-cookie"].lower()
    assert "httponly" in header and "secure" in header and "samesite=strict" in header


def test_session_endpoint_follows_login_and_logout(client):
    assert client.get("/api/session").json() == {"authenticated": False}
    sign_in(client)
    assert client.get("/api/session").json() == {"authenticated": True}
    client.post("/api/logout")
    assert client.get("/api/session").json() == {"authenticated": False}


def test_repeated_failures_are_throttled_even_with_the_right_password(client):
    for _ in range(3):
        assert client.post("/api/login", json={"password": "nope nope nope"}).status_code == 401
    assert client.post("/api/login", json={"password": PASSWORD}).status_code == 429


def test_signed_in_operator_reads_fleet_and_run(client):
    sign_in(client)
    assert client.get("/api/fleet").json()["control"] == {"reachable": True}
    assert client.get("/api/run").json()["state"] == "idle"


def test_starting_a_run_needs_explicit_confirmation(client, launcher):
    sign_in(client)
    assert client.post("/api/run/start", json={}).status_code == 400
    assert client.post("/api/run/start", json={"confirm": False}).status_code == 400
    assert launcher.started == 0
    assert client.post("/api/run/start", json={"confirm": True}).json() == {"run": "20261217T100000"}
    assert launcher.started == 1


def test_second_start_and_idle_stop_are_conflicts(client, launcher):
    sign_in(client)
    assert client.post("/api/run/stop").status_code == 409
    launcher.busy = True
    assert client.post("/api/run/start", json={"confirm": True}).status_code == 409


def test_start_on_the_wrong_host_is_a_conflict_with_the_reason(client, launcher):
    sign_in(client)
    launcher.unavailable = True
    response = client.post("/api/run/start", json={"confirm": True})
    assert response.status_code == 409 and "inst-3" in response.json()["detail"]


def test_api_docs_are_not_exposed(client):
    assert client.get("/docs").status_code == 404 and client.get("/openapi.json").status_code == 404


def test_config_needs_every_setting_and_a_long_secret(tmp_path):
    env = {"MEDWEAVE_CONSOLE_DEPLOYMENT": "d", "MEDWEAVE_CONSOLE_HOST": "h", "MEDWEAVE_CONSOLE_STATE": "s",
           "MEDWEAVE_CONSOLE_PASSWORD_HASH": "x", "MEDWEAVE_CONSOLE_SESSION_SECRET": "ab" * 32}  # fmt: skip
    assert ConsoleConfig.from_env(env).port == 8090
    with pytest.raises(ConfigError, match="PASSWORD_HASH"):
        ConsoleConfig.from_env({k: v for k, v in env.items() if "PASSWORD" not in k})
    with pytest.raises(ConfigError, match="32 bytes"):
        ConsoleConfig.from_env(env | {"MEDWEAVE_CONSOLE_SESSION_SECRET": "ab" * 8})


def test_gate_config_needs_secrets_and_defaults_to_the_dashboard_port():
    from console.config import GateConfig

    env = {"MEDWEAVE_CONSOLE_PASSWORD_HASH": "x", "MEDWEAVE_CONSOLE_SESSION_SECRET": "ab" * 32}
    assert GateConfig.from_env(env).port == 8095
    with pytest.raises(ConfigError, match="PASSWORD_HASH"):
        GateConfig.from_env({k: v for k, v in env.items() if "PASSWORD" not in k})
    with pytest.raises(ConfigError, match="32 bytes"):
        GateConfig.from_env(env | {"MEDWEAVE_CONSOLE_SESSION_SECRET": "ab" * 8})

"""A login gate in front of the control plane dashboard, as ASGI middleware.

The dashboard (`control_plane.app`) has no authentication and can power hosts on or off, run shell commands
through SSM and issue client certificates. Wrapping it here keeps its files untouched and puts one check in
front of every HTTP route and the `/ws` stream:

- `/gate/login`, `/gate/logout`, `/gate/session` and the health checks are open;
- an unauthenticated page request gets the login page, an unauthenticated API call gets 401, an
  unauthenticated WebSocket is refused before it is accepted;
- everything else passes through once the session cookie is valid.
"""

import json
import time
from collections.abc import Awaitable, Callable, MutableMapping
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any

from console.auth import Throttle, session_valid, sign_session, verify_password
from console.config import GateConfig

Scope = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]
Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]

COOKIE = "medweave_session"
LOGIN_PAGE = Path(__file__).resolve().parent / "web" / "login.html"
OPEN_PATHS = frozenset({"/api/healthz", "/healthz"})
MAX_LOGIN_BYTES = 4096
SECURITY_HEADERS = [
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
]


def _cookie(scope: Scope) -> str | None:
    for name, value in scope["headers"]:
        if name == b"cookie":
            jar: SimpleCookie = SimpleCookie()
            jar.load(value.decode("latin-1"))
            return jar[COOKIE].value if COOKIE in jar else None
    return None


async def _respond(send: Send, status: int, body: bytes, content_type: str = "application/json", extra: list[tuple[bytes, bytes]] | None = None) -> None:
    headers = [(b"content-type", content_type.encode()), (b"content-length", str(len(body)).encode()), (b"cache-control", b"no-store"),
               *SECURITY_HEADERS, *(extra or [])]  # fmt: skip
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


def _json(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload).encode()


async def _body(receive: Receive) -> bytes | None:
    data = b""
    while True:
        message = await receive()
        data += message.get("body", b"")
        if len(data) > MAX_LOGIN_BYTES:
            return None
        if not message.get("more_body"):
            return data


class Gate:
    def __init__(self, app: Callable[[Scope, Receive, Send], Awaitable[None]], config: GateConfig, throttle: Throttle | None = None,
                 clock: Callable[[], float] = time.time) -> None:  # fmt: skip
        self.app, self.config, self.throttle, self.clock = app, config, throttle or Throttle(), clock

    def _signed_in(self, scope: Scope) -> bool:
        return session_valid(self.config.session_secret, _cookie(scope), self.clock(), self.config.session_seconds)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "websocket":
            if self._signed_in(scope):
                await self.app(scope, receive, send)
            else:
                await receive()
                await send({"type": "websocket.close", "code": 1008})
        elif scope["type"] == "http":
            await self._http(scope, receive, send)
        else:
            await self.app(scope, receive, send)

    async def _http(self, scope: Scope, receive: Receive, send: Send) -> None:
        path, method = scope["path"], scope["method"]
        if path == "/gate/login" and method == "POST":
            return await self._login(receive, send)
        if path == "/gate/logout" and method == "POST":
            expired = f"{COOKIE}=; Max-Age=0; Path=/; HttpOnly; Secure; SameSite=Strict".encode()
            return await _respond(send, 200, _json({"ok": True}), extra=[(b"set-cookie", expired)])
        if path == "/gate/session" and method == "GET":
            return await _respond(send, 200, _json({"authenticated": self._signed_in(scope)}))
        if path in OPEN_PATHS or self._signed_in(scope):
            return await self._forward(scope, receive, send)
        if method == "GET" and not path.startswith("/api/"):
            return await _respond(send, 200, LOGIN_PAGE.read_bytes(), "text/html; charset=utf-8")
        await _respond(send, 401, _json({"detail": "sign in first"}))

    async def _forward(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def with_headers(message: MutableMapping[str, Any]) -> None:
            if message["type"] == "http.response.start":
                message = {**message, "headers": [*message.get("headers", []), *SECURITY_HEADERS]}
            await send(message)

        await self.app(scope, receive, with_headers)

    async def _login(self, receive: Receive, send: Send) -> None:
        if self.throttle.blocked():
            return await _respond(send, 429, _json({"detail": "too many failed attempts; wait a minute"}))
        raw = await _body(receive)
        try:
            password = json.loads(raw or b"")["password"]
            if not isinstance(password, str):
                raise TypeError
        except (ValueError, KeyError, TypeError):
            return await _respond(send, 400, _json({"detail": "send {\"password\": ...}"}))
        if not verify_password(password, self.config.password_hash):
            self.throttle.failed()
            return await _respond(send, 401, _json({"detail": "wrong password"}))
        self.throttle.succeeded()
        token = sign_session(self.config.session_secret, self.clock())
        cookie = f"{COOKIE}={token}; Max-Age={self.config.session_seconds}; Path=/; HttpOnly; Secure; SameSite=Strict".encode()
        await _respond(send, 200, _json({"ok": True}), extra=[(b"set-cookie", cookie)])

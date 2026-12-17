"""Password check, signed session cookie and a login throttle for the console. Standard library only."""

import hashlib
import hmac
import secrets
import threading
import time
from collections import deque

SCRYPT = {"n": 2**14, "r": 8, "p": 1}


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, **SCRYPT)
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, salt, digest = stored.split("$")
        candidate = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), **SCRYPT)
    except ValueError:
        return False
    return scheme == "scrypt" and hmac.compare_digest(candidate.hex(), digest)


def _mac(secret: bytes, payload: str) -> str:
    return hmac.new(secret, payload.encode(), hashlib.sha256).hexdigest()


def sign_session(secret: bytes, issued: float) -> str:
    payload = str(int(issued))
    return f"{payload}.{_mac(secret, payload)}"


def session_valid(secret: bytes, token: str | None, now: float, max_age: float) -> bool:
    if not token or "." not in token:
        return False
    payload, mac = token.split(".", 1)
    if not hmac.compare_digest(mac, _mac(secret, payload)) or not payload.isdigit():
        return False
    return 0 <= now - int(payload) <= max_age


class Throttle:
    """Refuses further login attempts once `limit` have failed within `window` seconds.

    One counter for the whole console: it has a handful of operators, and behind the load balancer the
    peer address is not the client's.
    """

    def __init__(self, limit: int = 5, window: float = 60.0, clock=time.monotonic) -> None:
        self.limit, self.window, self._clock = limit, window, clock
        self._failures: deque[float] = deque()
        self._lock = threading.Lock()

    def _recent(self) -> deque[float]:
        horizon = self._clock() - self.window
        while self._failures and self._failures[0] <= horizon:
            self._failures.popleft()
        return self._failures

    def blocked(self) -> bool:
        with self._lock:
            return len(self._recent()) >= self.limit

    def failed(self) -> None:
        with self._lock:
            self._recent().append(self._clock())

    def succeeded(self) -> None:
        with self._lock:
            self._failures.clear()

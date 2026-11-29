"""Route 2: etcd's grpc-gateway JSON API (`/v3/...`) with the standard library only.

The gateway's JSON follows protobuf rules: bytes are base64, int64 values are strings, and fields at
their zero value are left out. A transaction that failed its comparison therefore has no `succeeded`
key at all; `false` has to be inferred from the absence. Streaming RPCs (keepalive, watch) are
HTTP/1.1 requests whose response body is a sequence of newline-separated `{"result": ...}` objects.
"""

import base64
import contextlib
import http.client
import json
import queue
import socket
import threading

from experiments.distributed.etcd_probe.routes import (
    KV,
    Event,
    LeaderKey,
    PollingKeeper,
    Read,
    Txn,
    WatchMessage,
    prefix_end,
)

RPC_TIMEOUT = 5.0


class GatewayError(RuntimeError):
    def __init__(self, status: int, body: dict) -> None:
        super().__init__(f"HTTP {status}: {body}")
        self.status, self.body = status, body


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def unb64(text: str | None) -> bytes:
    return base64.b64decode(text or "")


def number(message: dict, field: str) -> int:
    return int(message.get(field, 0))


def _kv(message: dict) -> KV:
    return KV(
        unb64(message.get("key")),
        unb64(message.get("value")),
        number(message, "create_revision"),
        number(message, "mod_revision"),
        number(message, "lease"),
    )


def _watch_message(result: dict) -> WatchMessage:
    events = tuple(
        Event(e.get("type", "PUT"), unb64(e["kv"].get("key")), unb64(e["kv"].get("value")), number(e["kv"], "mod_revision"))
        for e in result.get("events", [])
    )
    return WatchMessage(
        number(result.get("header", {}), "revision"),
        bool(result.get("created", False)),
        bool(result.get("canceled", False)),
        number(result, "compact_revision"),
        events,
    )


class GatewayWatch:
    """One `/v3/watch` request on its own connection; `close` shuts the socket."""

    def __init__(self, endpoint: str, prefix: bytes, start_revision: int) -> None:
        host, port = endpoint.rsplit(":", 1)
        self._connection = http.client.HTTPConnection(host, int(port), timeout=None)
        create = {"key": b64(prefix), "range_end": b64(prefix_end(prefix)), "start_revision": str(start_revision)}
        self._connection.request("POST", "/v3/watch", json.dumps({"create_request": create}))
        self._response = self._connection.getresponse()
        if self._response.status != 200:
            raise GatewayError(self._response.status, json.loads(self._response.read() or b"{}"))
        self._messages: queue.Queue = queue.Queue()
        self._closed = False
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        try:
            while line := self._response.readline():
                if line.strip():
                    self._messages.put(_watch_message(json.loads(line)["result"]))
        except (OSError, ValueError, AttributeError, http.client.HTTPException) as error:
            if not self._closed:  # after close, http.client drops its file object mid-read
                self._messages.put(error)

    def next(self, timeout: float) -> WatchMessage:
        message = self._messages.get(timeout=timeout)
        if isinstance(message, Exception):
            raise message
        return message

    def close(self) -> None:
        self._closed = True
        with contextlib.suppress(OSError):
            self._connection.sock.shutdown(socket.SHUT_RDWR)
        self._connection.close()


class GatewayRoute:
    name = "gateway"

    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint
        host, port = endpoint.rsplit(":", 1)
        self._connection = http.client.HTTPConnection(host, int(port), timeout=RPC_TIMEOUT)
        self._lock = threading.Lock()  # one request at a time on the shared connection

    def call(self, path: str, body: dict, timeout: float = RPC_TIMEOUT) -> dict:
        with self._lock:
            self._connection.timeout = timeout
            if self._connection.sock is not None:
                self._connection.sock.settimeout(timeout)
            self._connection.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            response = self._connection.getresponse()
            payload = json.loads(response.read() or b"{}")
        if response.status != 200:
            raise GatewayError(response.status, payload)
        return payload

    def grant(self, ttl: int) -> tuple[int, int]:
        response = self.call("/v3/lease/grant", {"TTL": str(ttl)})
        return number(response, "ID"), number(response, "TTL")

    def keepalive_once(self, lease: int) -> int:
        return number(self.call("/v3/lease/keepalive", {"ID": str(lease)})["result"], "TTL")

    def start_keepalive(self, lease: int, interval: float) -> PollingKeeper:
        return PollingKeeper(self, lease, interval)

    def time_to_live(self, lease: int) -> tuple[int, int]:
        response = self.call("/v3/lease/timetolive", {"ID": str(lease)})
        return number(response, "TTL"), number(response, "grantedTTL")

    def revoke(self, lease: int) -> None:
        self.call("/v3/lease/revoke", {"ID": str(lease)})

    def get(self, key: bytes) -> Read:
        response = self.call("/v3/kv/range", {"key": b64(key), "serializable": False})
        kvs = response.get("kvs", [])
        return Read(_kv(kvs[0]) if kvs else None, number(response["header"], "revision"))

    def put(self, key: bytes, value: bytes) -> int:
        return number(self.call("/v3/kv/put", {"key": b64(key), "value": b64(value)})["header"], "revision")

    def _txn(self, compare: dict, put: dict) -> Txn:
        response = self.call("/v3/kv/txn", {"compare": [compare], "success": [{"request_put": put}]})
        return Txn(bool(response.get("succeeded", False)), number(response["header"], "revision"))

    @staticmethod
    def _created_at(key: bytes, revision: int) -> dict:
        return {"result": "EQUAL", "target": "CREATE", "key": b64(key), "create_revision": str(revision)}

    def create_if_absent(self, key: bytes, value: bytes, lease: int) -> Txn:
        return self._txn(self._created_at(key, 0), {"key": b64(key), "value": b64(value), "lease": str(lease)})

    def fenced_put(self, fence_key: bytes, fence_rev: int, key: bytes, value: bytes) -> Txn:
        return self._txn(self._created_at(fence_key, fence_rev), {"key": b64(key), "value": b64(value)})

    def campaign(self, name: bytes, lease: int, value: bytes, timeout: float) -> LeaderKey:
        body = {"name": b64(name), "lease": str(lease), "value": b64(value)}
        leader = self.call("/v3/election/campaign", body, timeout=timeout)["leader"]
        return LeaderKey(unb64(leader.get("name")), unb64(leader.get("key")), number(leader, "rev"), number(leader, "lease"))

    def leader(self, name: bytes) -> KV | None:
        try:
            return _kv(self.call("/v3/election/leader", {"name": b64(name)})["kv"])
        except GatewayError as error:
            if "no leader" in str(error.body.get("message", "")):
                return None
            raise

    def compact(self, revision: int) -> None:
        self.call("/v3/kv/compaction", {"revision": str(revision), "physical": True})

    def watch(self, prefix: bytes, start_revision: int) -> GatewayWatch:
        return GatewayWatch(self.endpoint, prefix, start_revision)

    def close(self) -> None:
        self._connection.close()


def json_encoding_notes(route: GatewayRoute, key: bytes) -> dict:
    """Which keys the gateway actually sends for a failed comparison and a refresh of a dead lease."""
    failed = route.call("/v3/kv/txn", {"compare": [GatewayRoute._created_at(key, 1)], "success": []})
    lease, _ = route.grant(3)
    route.revoke(lease)
    refreshed = route.call("/v3/lease/keepalive", {"ID": str(lease)})["result"]
    return {
        "failed_txn_keys": sorted(failed),
        "failed_txn_has_succeeded": "succeeded" in failed,
        "dead_lease_keepalive_keys": sorted(refreshed),
        "dead_lease_keepalive_has_ttl": "TTL" in refreshed,
        "revision_type": type(failed["header"]["revision"]).__name__,
    }

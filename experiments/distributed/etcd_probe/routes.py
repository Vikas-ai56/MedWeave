"""What the probe needs from an etcd client, as plain values, so every route runs the same scenarios.

Reads are linearizable (`serializable` left false). A `Txn` result reports the comparison outcome and
the header revision etcd returned with it; ownership is decided from these and from reads, never from
a watch.
"""

import threading
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class KV:
    key: bytes
    value: bytes
    create_revision: int
    mod_revision: int
    lease: int


@dataclass(frozen=True)
class Read:
    kv: KV | None
    revision: int


@dataclass(frozen=True)
class Txn:
    succeeded: bool
    revision: int


@dataclass(frozen=True)
class LeaderKey:
    name: bytes
    key: bytes
    rev: int  # creation revision of the election key
    lease: int


@dataclass(frozen=True)
class Event:
    type: str
    key: bytes
    value: bytes
    mod_revision: int


@dataclass(frozen=True)
class WatchMessage:
    revision: int
    created: bool = False
    canceled: bool = False
    compact_revision: int = 0
    events: tuple[Event, ...] = ()


class Watch(Protocol):
    def next(self, timeout: float) -> WatchMessage: ...

    def close(self) -> None: ...


class Keeper(Protocol):
    def stop(self) -> list[int]: ...


class Route(Protocol):
    name: str

    def grant(self, ttl: int) -> tuple[int, int]: ...  # (lease id, granted TTL)

    def keepalive_once(self, lease: int) -> int: ...  # TTL now; 0 when the lease is gone

    def start_keepalive(self, lease: int, interval: float) -> Keeper: ...

    def time_to_live(self, lease: int) -> tuple[int, int]: ...  # (remaining, granted); -1 when expired

    def revoke(self, lease: int) -> None: ...

    def get(self, key: bytes) -> Read: ...

    def put(self, key: bytes, value: bytes) -> int: ...

    def create_if_absent(self, key: bytes, value: bytes, lease: int) -> Txn: ...

    def fenced_put(self, fence_key: bytes, fence_rev: int, key: bytes, value: bytes) -> Txn: ...

    def campaign(self, name: bytes, lease: int, value: bytes, timeout: float) -> LeaderKey: ...

    def leader(self, name: bytes) -> KV | None: ...

    def compact(self, revision: int) -> None: ...

    def watch(self, prefix: bytes, start_revision: int) -> Watch: ...

    def close(self) -> None: ...


def prefix_end(prefix: bytes) -> bytes:
    return prefix[:-1] + bytes([prefix[-1] + 1])


@dataclass
class PollingKeeper:
    """Refreshes a lease every `interval` seconds with one request each, until stopped."""

    route: Route
    lease: int
    interval: float
    ttls: list[int] = field(default_factory=list)
    _stop: threading.Event = field(default_factory=threading.Event)

    def __post_init__(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.ttls.append(self.route.keepalive_once(self.lease))
            self._stop.wait(self.interval)

    def stop(self) -> list[int]:
        self._stop.set()
        self._thread.join()
        return self.ttls

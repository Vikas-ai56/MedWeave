"""Real-time ring buffer and WebSocket fan-out for live cluster events."""

import asyncio
import threading
import time
from collections import deque
from typing import Any


class EventBus:
    def __init__(self, maxlen: int = 500) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._events: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = set()

    def emit(self, kind: str, data: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            event = {
                "seq": self._seq,
                "ts": time.time(),
                "kind": kind,
                **data,
            }
            self._events.append(event)
            subs = list(self._subscribers)
        for loop, queue in subs:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, event)
            except RuntimeError:
                pass
        return event

    def recent(self, since: int = 0, limit: int = 150) -> list[dict[str, Any]]:
        with self._lock:
            items = [e for e in self._events if e["seq"] > since]
        return items[-limit:]

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        with self._lock:
            self._subscribers.add((loop, queue))
        return queue

    def unsubscribe(self, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers.discard((loop, queue))


BUS = EventBus()

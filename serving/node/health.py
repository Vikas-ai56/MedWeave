"""Whether a node's own workers are worth trying right now.

A release whose workers all failed is marked down for a short cooldown. While it is down the node sends
the work to a neighbour at once instead of waiting for a dead worker to time out again; when the cooldown
ends the next request tries the workers (a probe), and a success clears the mark.
"""

import threading
import time
from collections.abc import Callable

DEFAULT_COOLDOWN = 3.0


class Health:
    def __init__(self, cooldown: float = DEFAULT_COOLDOWN, clock: Callable[[], float] = time.monotonic) -> None:
        self.cooldown = cooldown
        self.clock = clock
        self.lock = threading.Lock()
        self.down_until: dict[str, float] = {}

    def failed(self, key: str) -> None:
        with self.lock:
            self.down_until[key] = self.clock() + self.cooldown

    def worked(self, key: str) -> None:
        with self.lock:
            self.down_until.pop(key, None)

    def is_down(self, key: str) -> bool:
        with self.lock:
            return self.clock() < self.down_until.get(key, 0.0)

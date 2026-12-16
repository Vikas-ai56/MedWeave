"""Which files a process opened under the deployment's site roots, from Python's `open` audit events.

`FileAudit(roots)` registers a `sys.addaudithook` handler (it cannot be removed, so install it once per
process, early). Every `open` event whose path resolves under one of `roots` is kept. Opens by native
code that bypass Python's `open` (none on the training path: NumPy, torch and the TLS files all read
through Python file objects) are not seen; the audit is evidence of what was read, next to the
isolation by construction of a site's bundle, not a sandbox.
"""

import os
import sys
import threading
from pathlib import Path


class FileAudit:
    def __init__(self, roots: list[Path]) -> None:
        self.roots = [Path(root).resolve() for root in roots]
        self._seen: set[str] = set()
        self._lock = threading.Lock()
        sys.addaudithook(self._hook)

    def _hook(self, event: str, args: tuple) -> None:
        if event != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        try:
            path = Path(os.fsdecode(args[0])).resolve()
        except (OSError, ValueError):
            return
        if any(path.is_relative_to(root) for root in self.roots):
            with self._lock:
                self._seen.add(path.as_posix())

    def opened(self) -> list[str]:
        with self._lock:
            return sorted(self._seen)


def outside(opened: list[str], allowed: Path) -> list[str]:
    """The opened paths that are not under `allowed`."""
    root = Path(allowed).resolve()
    return [path for path in opened if not Path(path).is_relative_to(root)]

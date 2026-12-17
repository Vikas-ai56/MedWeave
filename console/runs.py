"""Starting and following one coordinator run from the console.

The console starts `coordinator.agent.coordinator_main` as a child process on its own host, with the
deployment and host records the hospitals already run under, and reads the report file that process
writes. Only one run is tracked at a time. The child is the console's own, so stopping it is the console's
to do; a run started before the console restarted is not tracked.
"""

import json
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

TAIL_EVENTS = 60


class Busy(RuntimeError):
    pass


class Unavailable(RuntimeError):
    """This console's host cannot run the coordinator for its deployment."""


def leader_mismatch(leader: str, site: str) -> str | None:
    """Why this host cannot run the coordinator, or None: `coordinator_main` runs only on the deployment's leader candidate."""
    if leader == site:
        return None
    return f"the coordinator for this deployment runs on {leader}; this console is on {site}"


def coordinator_command(python: str, deployment: Path, host: Path, report: Path) -> list[str]:
    return [python, "-m", "coordinator.agent.coordinator_main", "--deployment", str(deployment), "--host", str(host), "--report", str(report)]


def read_report(path: Path, limit: int = TAIL_EVENTS) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    events = []
    for line in path.read_text(encoding="utf-8").splitlines()[-limit:]:
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a line the coordinator is still writing
    return events


class RunLauncher:
    def __init__(self, state: Path, command: Callable[[Path], Sequence[str]], cwd: Path | None = None, unavailable: str | None = None) -> None:
        self.state, self._command, self._cwd, self._unavailable = state, command, cwd, unavailable
        self._process: subprocess.Popen | None = None
        self._report: Path | None = None
        self._started: float | None = None
        self._stopped = False
        self._lock = threading.Lock()

    def _running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self) -> str:
        with self._lock:
            if self._unavailable:
                raise Unavailable(self._unavailable)
            if self._running():
                raise Busy("a run is already in progress")
            folder = self.state / "runs" / time.strftime("%Y%m%dT%H%M%S")
            folder.mkdir(parents=True, exist_ok=False)
            self._report, self._started, self._stopped = folder / "report.jsonl", time.time(), False
            with (folder / "process.log").open("wb") as log:
                self._process = subprocess.Popen(list(self._command(self._report)), stdout=log, stderr=subprocess.STDOUT, cwd=self._cwd)
            return folder.name

    def stop(self) -> None:
        with self._lock:
            if not self._running():
                raise RuntimeError("no run is in progress")
            self._stopped = True
            self._process.terminate()

    def status(self) -> dict[str, Any]:
        with self._lock:
            availability = {"can_start": self._unavailable is None, "reason": self._unavailable}
            if self._process is None or self._report is None:
                return {"state": "idle", "events": [], **availability}
            code = self._process.poll()
            state = "running" if code is None else "stopped" if self._stopped else "finished" if code == 0 else "failed"
            return {"state": state, "returncode": code, "run": self._report.parent.name, "started_at": self._started, "events": read_report(self._report), **availability}

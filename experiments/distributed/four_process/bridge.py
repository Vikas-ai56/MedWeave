"""Coordinator-to-hospital calls between processes: a harness, not a production control protocol.

Each hospital process runs one `HospitalHost`: an authenticated loopback `multiprocessing.connection`
listener that serves pickled calls on its `Hospital`, one thread per connection. A `RemoteHospital`
opens one connection per calling thread, so a hospital can serve another owner's provider calls while
its own owner call is still running (T5.1's two roles per site). `clock` answers with the hospital
process's `time.monotonic()`, its process id and the clock's implementation, for the launcher's
calibration. `layout` lists the convolution layers of the committed private checkpoint (T5.4).
"""

import os
import secrets
import threading
import time
from multiprocessing.connection import Client, Connection, Listener

from coordinator.engine.fingerprint import institution_checkpoint_state
from coordinator.engine.staging import OutcomeSource
from coordinator.session.hospital import Hospital, SiteLost
from coordinator.transport.client import StepFailed
from experiments.distributed.four_process.common import conv_layout

CALLS = frozenset({"up", "address", "provide", "own", "deliver_update", "reconcile", "staged_digest", "committed_fingerprint", "clock", "layout"})


class HospitalHost:
    def __init__(self, hospital: Hospital, outcomes: OutcomeSource) -> None:
        self.hospital, self.outcomes = hospital, outcomes
        self.authkey = secrets.token_bytes(32)
        self.listener = Listener(("127.0.0.1", 0), authkey=self.authkey)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    @property
    def address(self) -> tuple[str, int]:
        return self.listener.address

    def close(self) -> None:
        self.listener.close()

    def _serve(self) -> None:
        while True:
            try:
                connection = self.listener.accept()
            except OSError:
                return  # closed
            threading.Thread(target=self._session, args=(connection,), daemon=True).start()

    def _session(self, connection: Connection) -> None:
        with connection:
            while True:
                try:
                    method, args = connection.recv()
                except (EOFError, OSError):
                    return  # the caller is gone
                connection.send(self._call(method, args))

    def _call(self, method: str, args: tuple) -> tuple[str, object]:
        if method not in CALLS:
            return ("error", f"unknown call {method}")
        hospital = self.hospital
        try:
            if method == "clock":
                return ("ok", (time.monotonic(), os.getpid(), time.get_clock_info("monotonic").implementation))
            if method in ("up", "address"):
                return ("ok", getattr(hospital, method))
            if method == "layout":
                return ("ok", committed_layout(hospital))
            if method == "reconcile":
                return ("ok", hospital.reconcile(self.outcomes))
            return ("ok", getattr(hospital, method)(*args))
        except SiteLost as lost:
            return ("lost", lost.site_id)
        except StepFailed as failure:
            return ("step-failed", str(failure))
        except Exception as error:  # noqa: BLE001 - returned to the caller, which raises it
            return ("error", f"{type(error).__name__}: {error}")


def committed_layout(hospital: Hospital) -> dict[str, list] | None:
    """The Head and Tail convolutions of the committed private checkpoint, or None before one exists."""
    if not hospital.site.checkpoint.exists():
        return None
    state = institution_checkpoint_state(hospital.site.checkpoint)
    return {part: conv_layout(state[part]) for part in ("head", "tail")}


class RemoteHospital:
    """A hospital in another process, as the coordinator (or the launcher) calls it."""

    def __init__(self, site_id: str, address: tuple[str, int], authkey: bytes) -> None:
        self.site_id, self._address, self._authkey = site_id, tuple(address), authkey
        self._local = threading.local()

    @property
    def up(self) -> bool:
        return self._call("up")

    @property
    def address(self) -> str:
        return self._call("address")

    def provide(self, assignment, parent) -> None:
        self._call("provide", assignment, parent)

    def own(self, assignment, provider_address: str, timeout: float = 30.0):
        return self._call("own", assignment, provider_address, timeout, provider=assignment.provider_id)

    def deliver_update(self, assignment) -> bytes:
        return self._call("deliver_update", assignment)

    def reconcile(self, outcomes=None):
        return self._call("reconcile")  # the hospital reads outcomes on its own control-store connection

    def staged_digest(self, contribution_id: str) -> str | None:
        return self._call("staged_digest", contribution_id)

    def committed_fingerprint(self) -> str | None:
        return self._call("committed_fingerprint")

    def clock(self) -> tuple[float, int, str]:
        return self._call("clock")

    def layout(self) -> dict[str, list] | None:
        return self._call("layout")

    def close(self) -> None:
        connection = getattr(self._local, "connection", None)
        if connection is not None:
            connection.close()
            self._local.connection = None

    def _connection(self) -> Connection:
        if getattr(self._local, "connection", None) is None:
            self._local.connection = Client(self._address, authkey=self._authkey)
        return self._local.connection

    def _call(self, method: str, *args, provider: str | None = None):
        connection = self._connection()
        connection.send((method, args))
        status, value = connection.recv()
        if status == "ok":
            return value
        if status == "lost":
            raise SiteLost(value)
        if status == "step-failed":
            raise SiteLost(provider or self.site_id)  # the driver treats both as the provider lost
        raise RuntimeError(f"{self.site_id}.{method}: {value}")

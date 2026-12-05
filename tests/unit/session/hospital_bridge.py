"""Test-only bridge that lets a coordinator in another process drive the hospitals of this one.

The hospitals (state directories, certificates, mutual-TLS split-step ports, staged checkpoints) live
in the test process and survive when the coordinator process is killed. The coordinator reaches them
through `RemoteHospital` proxies over one authenticated loopback `multiprocessing.connection`
(pickled calls). This is a harness for losing the coordinator alone; it is not a production control
protocol. The training data path stays hospital-to-hospital gRPC over mutual TLS.

Hospitals settle from their own control-store connection (`outcomes`): a hospital reads outcomes
itself and never relies on the coordinator for them. The coordinator also sends reports ("leader",
"barrier", "done") over the same connection; they are queued for the test.
"""

import queue
import secrets
import threading
from multiprocessing.connection import Client, Connection, Listener

from coordinator.engine.staging import OutcomeSource
from coordinator.session.hospital import Hospital, SiteLost
from coordinator.transport.client import StepFailed

CALLS = frozenset({"up", "address", "provide", "own", "deliver_update", "reconcile", "staged_digest"})


class HospitalHost:
    def __init__(self, hospitals: dict[str, Hospital], outcomes: OutcomeSource) -> None:
        self.hospitals, self.outcomes = hospitals, outcomes
        self.authkey = secrets.token_bytes(32)
        self.listener = Listener(("127.0.0.1", 0), authkey=self.authkey)
        self.reports: queue.Queue = queue.Queue()
        self.served: list[str] = []  # (site.method) in order, for the record
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    @property
    def address(self) -> tuple[str, int]:
        return self.listener.address

    def report(self, kind: str, timeout: float) -> object:
        """The next report, which must be of `kind`."""
        got, payload = self.reports.get(timeout=timeout)
        if got != kind:
            raise AssertionError(f"expected a {kind!r} report, got {got!r}: {payload!r}")
        return payload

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
                    message = connection.recv()
                except (EOFError, OSError):
                    self.reports.put(("disconnected", None))
                    return  # the coordinator process is gone
                if message[0] == "report":
                    self.reports.put((message[1], message[2]))
                    connection.send(("ok", None))
                    continue
                _, site, method, args = message
                self.served.append(f"{site}.{method}")
                connection.send(self._call(site, method, args))

    def _call(self, site: str, method: str, args: tuple) -> tuple[str, object]:
        if method not in CALLS:
            return ("error", f"unknown call {method}")
        hospital = self.hospitals[site]
        try:
            if method in ("up", "address"):
                return ("ok", getattr(hospital, method))
            if method == "reconcile":
                return ("ok", hospital.reconcile(self.outcomes))
            return ("ok", getattr(hospital, method)(*args))
        except SiteLost as lost:
            return ("lost", lost.site_id)
        except StepFailed as failure:
            return ("step-failed", str(failure))
        except Exception as error:  # noqa: BLE001 - returned to the coordinator, which raises it
            return ("error", f"{type(error).__name__}: {error}")


class RemoteHospital:
    """The coordinator's view of one hospital in the host process."""

    def __init__(self, connection: Connection, site_id: str) -> None:
        self._connection, self.site_id = connection, site_id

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
        return self._call("reconcile")  # the hospital reads outcomes from its own control-store connection

    def staged_digest(self, contribution_id: str) -> str | None:
        return self._call("staged_digest", contribution_id)

    def _call(self, method: str, *args, provider: str | None = None):
        self._connection.send(("call", self.site_id, method, args))
        status, value = self._connection.recv()
        if status == "ok":
            return value
        if status == "lost":
            raise SiteLost(value)
        if status == "step-failed":
            raise SiteLost(provider or self.site_id)  # the driver treats both as the provider lost
        raise RuntimeError(f"{self.site_id}.{method}: {value}")


def connect(address: tuple[str, int], authkey: bytes) -> Connection:
    return Client(address, authkey=authkey)

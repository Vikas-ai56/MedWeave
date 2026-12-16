"""Callers of a site agent: `RemoteSite` for the coordinator and `RemoteRegionStore` for artifact regions.

`RemoteSite` has the methods `SessionDriver` and `run_concurrently` use on a hospital, so the coordinator
runs unchanged against hospitals on other hosts. A connection failure or `UNAVAILABLE` reply is
`SiteLost` and an aborted training step is the provider's loss, as with the T5.3 bridge; any other
refusal is raised with the agent's reason.
"""

import threading
from typing import Any

import grpc

from coordinator.agent.service import MAX_MESSAGE_BYTES, SERVICE
from coordinator.agent.wire import frame, manifest_record, result_of, unframe
from coordinator.artifacts.regions import ObjectInfo
from coordinator.control.records import ArtifactManifest
from coordinator.engine.manifest import Assignment
from coordinator.session.hospital import OwnerResult, SiteLost
from coordinator.transport.tls import TARGET_NAME_OPTION, SiteTLS

LOST = frozenset({grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED, grpc.StatusCode.CANCELLED})


class AgentRefused(RuntimeError):
    def __init__(self, site_id: str, method: str, code: grpc.StatusCode, detail: str) -> None:
        super().__init__(f"{site_id}.{method}: {code.name}: {detail}")
        self.code = code


class AgentChannel:
    """One mutual-TLS channel to `site_id`'s agent at `target`, checked against the site's certificate."""

    def __init__(self, site_id: str, target: str, tls: SiteTLS, timeout: float = 30.0) -> None:
        self.site_id, self.target, self.timeout = site_id, target, timeout
        options = [(TARGET_NAME_OPTION, site_id), ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
                   ("grpc.max_send_message_length", MAX_MESSAGE_BYTES)]  # fmt: skip
        self._channel = grpc.secure_channel(target, tls.channel_credentials(), options=options)
        self._calls: dict[str, Any] = {}
        self._lock = threading.Lock()

    def call(self, method: str, header: dict[str, Any] | None = None, body: bytes = b"", timeout: float | None = None,
             lost_as: str | None = None) -> tuple[dict[str, Any], bytes]:  # fmt: skip
        with self._lock:
            stub = self._calls.setdefault(method, self._channel.unary_unary(f"/{SERVICE}/{method}"))
        try:
            reply = stub(frame(header or {}, body), timeout=timeout or self.timeout)
        except grpc.RpcError as error:
            code = error.code()
            if code in LOST:
                raise SiteLost(self.site_id) from error
            if code is grpc.StatusCode.ABORTED and lost_as:
                raise SiteLost(lost_as) from error  # the driver treats a failed step as the provider lost
            raise AgentRefused(self.site_id, method, code, error.details() or "") from error
        return unframe(reply)

    def close(self) -> None:
        self._channel.close()


class RemoteSite:
    def __init__(self, site_id: str, target: str, tls: SiteTLS, timeout: float = 30.0) -> None:
        self.site_id = site_id
        self._agent = AgentChannel(site_id, target, tls, timeout)
        self._described: dict[str, Any] | None = None

    def describe(self) -> dict[str, Any]:
        if self._described is None:
            self._described, _ = self._agent.call("Describe")
        return self._described

    @property
    def up(self) -> bool:
        try:
            self._agent.call("Clock", timeout=5.0)
            return True
        except SiteLost:
            return False

    @property
    def address(self) -> str:
        return str(self.describe()["split_step"])

    def provide(self, assignment: Assignment, parent: ArtifactManifest) -> None:
        self._agent.call("Provide", {"assignment": assignment.to_dict(), "parent": manifest_record(parent)})

    def own(self, assignment: Assignment, provider_address: str, timeout: float = 30.0) -> OwnerResult:
        header = {"assignment": assignment.to_dict(), "provider_address": provider_address, "timeout": timeout}
        reply, _ = self._agent.call("Own", header, timeout=timeout * (2 * assignment.work_budget + 4), lost_as=assignment.provider_id)
        return result_of(reply["result"])

    def deliver_update(self, assignment: Assignment) -> bytes:
        return self._agent.call("DeliverUpdate", {"assignment": assignment.to_dict()})[1]

    def reconcile(self, outcomes=None) -> dict[str, str]:
        return self._agent.call("Reconcile")[0]["settled"]  # the site reads outcomes on its own store connection

    def staged_digest(self, contribution_id: str) -> str | None:
        return self._agent.call("StagedDigest", {"contribution_id": contribution_id})[0]["digest"]

    def committed_fingerprint(self) -> str | None:
        return self._agent.call("CommittedFingerprint")[0]["fingerprint"]

    def clock(self) -> tuple[float, int, str]:
        reply, _ = self._agent.call("Clock")
        return reply["monotonic"], reply["pid"], reply["clock"]

    def layout(self) -> Any:
        return self._agent.call("Layout")[0]["layout"]

    def audit(self) -> list[str] | None:
        return self._agent.call("Audit")[0]["opened"]

    def close(self) -> None:
        self._agent.close()


class RemoteRegionStore:
    """`RegionStore` for another hospital's shared-artifact region, through its agent.

    `location()` is `agent://<hospital>`: every call is checked against that hospital's certificate, so
    the name is the region's identity, and it needs no call while the hospitals are still starting.
    `served_location()` asks the agent which store it serves (a directory, or a bucket on AWS).
    """

    def __init__(self, hospital: str, target: str, tls: SiteTLS, timeout: float = 60.0) -> None:
        self.hospital = hospital
        self._agent = AgentChannel(hospital, target, tls, timeout)

    def location(self) -> str:
        return f"agent://{self.hospital}"

    def served_location(self) -> str:
        return str(self._agent.call("RegionLocation")[0]["location"])

    def put_if_absent(self, key: str, data: bytes) -> bool:
        return bool(self._agent.call("RegionPut", {"key": key}, data)[0]["created"])

    def get(self, key: str) -> bytes | None:
        reply, data = self._agent.call("RegionGet", {"key": key})
        return data if reply["found"] else None

    def list(self, prefix: str) -> list[ObjectInfo]:
        return [ObjectInfo(o["key"], o["modified"]) for o in self._agent.call("RegionList", {"key": prefix})[0]["objects"]]

    def delete(self, key: str) -> None:
        self._agent.call("RegionDelete", {"key": key})

    def close(self) -> None:
        self._agent.close()

"""The site agent: one hospital's mutual-TLS service, replacing the T5.3 loopback bridge across hosts.

Every call is a unary gRPC method on `medweave.agent.v1.Site` carrying a `wire` frame. The caller is the
site id in its verified certificate (`caller_site`), from the deployment's split-step CA. Who may call
what:

| Calls | Caller | Also checked |
|---|---|---|
| `Provide`, `Own` | the live MedWeave leader (`ControlStore.leader`) | the assignment is exactly the one the store recorded for that attempt, still `open`, under the leader's current epoch |
| `DeliverUpdate` | the live leader | the assignment is the one the store recorded |
| `RegionPut`, `RegionDelete` | the live leader | the key is under `runs/` |
| `RegionGet`, `RegionList`, `RegionLocation`, `Describe`, `Clock`, `Reconcile`, `StagedDigest`, `CommittedFingerprint`, `Layout`, `Audit` | any hospital | region keys under `runs/` |

The witness has no certificate from this CA, so it cannot call any of them. Private checkpoints and data
never leave through the agent: `StagedDigest` and `CommittedFingerprint` return digests, `Layout` returns
layer names and shapes, and the region methods serve only the site's shared-artifact region, a directory
(or, on AWS, a bucket) separate from its private state.
"""

import os
import time
from collections.abc import Callable
from concurrent import futures
from typing import Any

import grpc

from coordinator.agent.wire import (
    WireError,
    assignment_of,
    frame,
    manifest_of,
    result_record,
    unframe,
)
from coordinator.artifacts.regions import RegionStore
from coordinator.control.records import AttemptRef, AttemptStatus
from coordinator.control.store import ControlStore
from coordinator.engine.manifest import Assignment
from coordinator.session.hospital import Hospital, SiteLost
from coordinator.transport.client import StepFailed
from coordinator.transport.tls import SiteTLS, caller_site

SERVICE = "medweave.agent.v1.Site"
MAX_MESSAGE_BYTES = 256 * 1024 * 1024
LEADER_TRAINING = frozenset({"Provide", "Own"})
LEADER_ONLY = LEADER_TRAINING | {"DeliverUpdate", "RegionPut", "RegionDelete"}
REGION_PREFIX = "runs/"

Handler = Callable[[dict[str, Any], bytes], tuple[dict[str, Any], bytes]]


class Refused(Exception):
    def __init__(self, code: grpc.StatusCode, message: str) -> None:
        super().__init__(message)
        self.code = code


class SiteAgent:
    def __init__(
        self,
        hospital: Hospital,
        store: ControlStore,
        region: RegionStore,
        hospitals: frozenset[str],
        layout: Callable[[], Any] | None = None,
        audit: Callable[[], list[str]] | None = None,
    ) -> None:
        if region.hospital != hospital.site_id:
            raise ValueError(f"region {region.hospital} is not {hospital.site_id}'s")
        self.hospital, self.store, self.region, self.hospitals = hospital, store, region, hospitals
        self._layout, self._audit = layout, audit
        self.handlers: dict[str, Handler] = {
            "Describe": self._describe, "Clock": self._clock,
            "Provide": self._provide, "Own": self._own, "DeliverUpdate": self._deliver_update,
            "Reconcile": self._reconcile, "StagedDigest": self._staged_digest,
            "CommittedFingerprint": self._committed_fingerprint, "Layout": self._layout_call, "Audit": self._audit_call,
            "RegionLocation": self._region_location, "RegionPut": self._region_put, "RegionGet": self._region_get,
            "RegionList": self._region_list, "RegionDelete": self._region_delete,
        }  # fmt: skip

    # authorization

    def authorize(self, method: str, caller: str | None) -> None:
        if caller is None or caller not in self.hospitals:
            raise Refused(grpc.StatusCode.PERMISSION_DENIED, f"{caller!r} is not a hospital of this deployment")
        if method in LEADER_ONLY:
            leader = self.store.leader()
            if leader is None or leader.holder_id != caller:
                raise Refused(grpc.StatusCode.PERMISSION_DENIED, f"{method} is for the live leader; {caller} is not it")

    def _recorded(self, assignment: Assignment, starting: bool) -> None:
        state = self.store.attempt(assignment.run_id, AttemptRef(assignment.task_id, assignment.attempt))
        if state is None or state.assignment != assignment:
            raise Refused(grpc.StatusCode.FAILED_PRECONDITION, f"{assignment.contribution_id} is not the recorded assignment")
        if starting:
            leader = self.store.leader()
            if state.status is not AttemptStatus.OPEN or leader is None or assignment.lease_epoch != leader.epoch:
                raise Refused(grpc.StatusCode.FAILED_PRECONDITION,
                              f"{assignment.contribution_id} is {state.status}, epoch {assignment.lease_epoch}; the leader's is {leader and leader.epoch}")  # fmt: skip

    @staticmethod
    def _key(header: dict[str, Any]) -> str:
        key = str(header.get("key", ""))
        if not key.startswith(REGION_PREFIX) or ".." in key.split("/") or "\\" in key:
            raise Refused(grpc.StatusCode.INVALID_ARGUMENT, f"region key {key!r} is outside {REGION_PREFIX}")
        return key

    # calls

    def _describe(self, header, body):
        return {"site": self.hospital.site_id, "split_step": self.hospital.address, "region": self.region.location(), "pid": os.getpid()}, b""

    def _clock(self, header, body):
        return {"monotonic": time.monotonic(), "pid": os.getpid(), "clock": time.get_clock_info("monotonic").implementation}, b""

    def _provide(self, header, body):
        assignment = assignment_of(header["assignment"])
        self._recorded(assignment, starting=True)
        self.hospital.provide(assignment, manifest_of(header["parent"]))
        return {}, b""

    def _own(self, header, body):
        assignment = assignment_of(header["assignment"])
        self._recorded(assignment, starting=True)
        result = self.hospital.own(assignment, str(header["provider_address"]), float(header.get("timeout", 30.0)))
        return {"result": result_record(result)}, b""

    def _deliver_update(self, header, body):
        assignment = assignment_of(header["assignment"])
        self._recorded(assignment, starting=False)
        return {}, self.hospital.deliver_update(assignment)

    def _reconcile(self, header, body):
        return {"settled": {cid: str(s) for cid, s in self.hospital.reconcile(self.store).items()}}, b""

    def _staged_digest(self, header, body):
        return {"digest": self.hospital.staged_digest(str(header["contribution_id"]))}, b""

    def _committed_fingerprint(self, header, body):
        return {"fingerprint": self.hospital.committed_fingerprint()}, b""

    def _layout_call(self, header, body):
        return {"layout": self._layout() if self._layout else None}, b""

    def _audit_call(self, header, body):
        return {"opened": self._audit() if self._audit else None}, b""

    def _region_location(self, header, body):
        return {"location": self.region.location()}, b""

    def _region_put(self, header, body):
        return {"created": self.region.put_if_absent(self._key(header), body)}, b""

    def _region_get(self, header, body):
        data = self.region.get(self._key(header))
        return {"found": data is not None}, data or b""

    def _region_list(self, header, body):
        return {"objects": [{"key": o.key, "modified": o.modified} for o in self.region.list(self._key(header))]}, b""

    def _region_delete(self, header, body):
        self.region.delete(self._key(header))
        return {}, b""

    # transport

    def handle(self, method: str, request: bytes, caller: str | None) -> bytes:
        self.authorize(method, caller)
        try:
            header, body = unframe(request)
            reply, data = self.handlers[method](header, body)
        except (WireError, KeyError, TypeError) as error:
            raise Refused(grpc.StatusCode.INVALID_ARGUMENT, f"{method}: {type(error).__name__}: {error}") from error
        except SiteLost as lost:
            raise Refused(grpc.StatusCode.UNAVAILABLE, f"site lost: {lost.site_id}") from lost
        except StepFailed as failure:
            raise Refused(grpc.StatusCode.ABORTED, f"step failed: {failure}") from failure
        except ValueError as error:
            raise Refused(grpc.StatusCode.FAILED_PRECONDITION, f"{method}: {error}") from error
        return frame(reply, data)


def _method(agent: SiteAgent, name: str) -> grpc.RpcMethodHandler:
    def call(request: bytes, context: grpc.ServicerContext) -> bytes:
        try:
            return agent.handle(name, request, caller_site(context))
        except Refused as refused:
            context.abort(refused.code, str(refused))

    return grpc.unary_unary_rpc_method_handler(call, request_deserializer=None, response_serializer=None)


def serve_agent(agent: SiteAgent, tls: SiteTLS, address: str, max_workers: int = 16) -> tuple[grpc.Server, int]:
    """Serve `agent` on `address` with the site's certificate; clients must present one from the same CA."""
    if tls.site_id != agent.hospital.site_id:
        raise ValueError(f"certificate is for {tls.site_id}, the agent is {agent.hospital.site_id}")
    options = [("grpc.max_receive_message_length", MAX_MESSAGE_BYTES), ("grpc.max_send_message_length", MAX_MESSAGE_BYTES)]
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers), options=options)
    handlers = {name: _method(agent, name) for name in agent.handlers}
    server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(SERVICE, handlers),))
    port = server.add_secure_port(address, tls.server_credentials())
    server.start()
    return server, port

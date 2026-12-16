"""Owner and provider slots on etcd: the cross-process ledger (T5.3), with T5.1's rules.

Keys, under `/medweave/<namespace>/slots/`:

    held/<site>/<role>       the `Lease` holding that slot (JSON), bound to the lease's etcd lease
    completed/<lease id>     contribution id of a lease that completed, as JSON (unleased: kept)

Every value is JSON, like the control store's, so one snapshot of the namespace reads them all.

- `reserve` grants an etcd lease for the TTL and, in one transaction, creates both slot keys bound to
  it only if both are absent. Otherwise it revokes the grant and answers `BUSY`: both or neither.
- The etcd lease id is the `Lease.lease_id`: etcd issues it once and never reuses it.
- Expiry is etcd's: when the lease ends, etcd deletes both keys together. No client clock is read, so
  `Lease.expires_at` is infinite here and an expired reservation reads as an absent key.
- `renew`, `release` and `complete` read both slot keys and apply `check_lease` (unchanged from T5.1)
  to each. Only a lease that still holds both proceeds, and a lease whose etcd lease has ended is
  refused as `EXPIRED`. The write is one transaction that compares both keys still bound to that
  lease. Release and complete delete both keys (complete also records the completion) and then revoke
  the lease.

Not fenced by the leader fence, as in T5.1: an unassigned reservation only holds capacity until it ends.
"""

import json
import math

import grpc

from coordinator.control.etcd_tls import EtcdTLS, etcd_channel
from coordinator.control.etcdpb import rpc_pb2 as rpc
from coordinator.control.etcdpb import rpc_pb2_grpc
from coordinator.control.slots import (
    Lease,
    LeaseCheck,
    Role,
    Slot,
    SlotResult,
    SlotVerdict,
    check_lease,
)

NEVER = math.inf


def _encode(lease: Lease) -> bytes:
    data = {"lease_id": lease.lease_id, "contribution_id": lease.contribution_id, "slots": [[s.site_id, str(s.role)] for s in lease.slots]}
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def _decode(raw: bytes) -> Lease:
    data = json.loads(raw)
    owner, provider = (Slot(site, Role(role)) for site, role in data["slots"])
    return Lease(data["lease_id"], data["contribution_id"], (owner, provider), NEVER)


class EtcdSlotLedger:
    def __init__(self, endpoint: str, namespace: str, timeout: float = 5.0, tls: EtcdTLS | None = None) -> None:
        self.prefix = f"/medweave/{namespace}/slots/".encode()
        self.timeout = timeout
        self._channel = etcd_channel(endpoint, tls)
        self._kv = rpc_pb2_grpc.KVStub(self._channel)
        self._lease = rpc_pb2_grpc.LeaseStub(self._channel)

    def slot_key(self, slot: Slot) -> bytes:
        return self.prefix + f"held/{slot.site_id}/{slot.role}".encode()

    def completed_key(self, lease_id: int) -> bytes:
        return self.prefix + f"completed/{lease_id}".encode()

    def reserve(self, contribution_id: str, owner_id: str, provider_id: str, ttl: float) -> SlotResult:
        slots = (Slot(owner_id, Role.OWNER), Slot(provider_id, Role.PROVIDER))
        granted = self._lease.LeaseGrant(rpc.LeaseGrantRequest(TTL=max(1, math.ceil(ttl))), timeout=self.timeout).ID
        lease = Lease(granted, contribution_id, slots, NEVER)
        absent = [rpc.Compare(result=rpc.Compare.EQUAL, target=rpc.Compare.CREATE, key=self.slot_key(s), create_revision=0) for s in slots]
        puts = [rpc.RequestOp(request_put=rpc.PutRequest(key=self.slot_key(s), value=_encode(lease), lease=granted)) for s in slots]
        if self._kv.Txn(rpc.TxnRequest(compare=absent, success=puts), timeout=self.timeout).succeeded:
            return SlotResult(SlotVerdict.GRANTED, lease)
        self._revoke(granted)
        held = {s: self.holder(s) for s in slots}
        busy = ", ".join(f"{s.site_id}/{s.role} by lease {h.lease_id}" for s, h in held.items() if h is not None)
        return SlotResult(SlotVerdict.BUSY, reason=f"held: {busy}")

    def renew(self, lease: Lease, ttl: float) -> SlotResult:
        """Refresh the etcd lease. etcd renews to the TTL it granted; `ttl` is kept for the interface."""
        if refused := self._refusal(lease, write=False):
            return refused
        response = next(iter(self._lease.LeaseKeepAlive(iter([rpc.LeaseKeepAliveRequest(ID=lease.lease_id)]), timeout=self.timeout)))
        if response.TTL <= 0:
            return self._refused(lease, (LeaseCheck.EXPIRED, LeaseCheck.EXPIRED))
        return SlotResult(SlotVerdict.RENEWED, lease)

    def release(self, lease: Lease) -> SlotResult:
        return self._end(lease, SlotVerdict.RELEASED, [])

    def complete(self, lease: Lease) -> SlotResult:
        """The attempt finished while its lease held both slots: it may be offered; its slots are freed."""
        record = rpc.RequestOp(request_put=rpc.PutRequest(key=self.completed_key(lease.lease_id), value=json.dumps(lease.contribution_id).encode()))
        return self._end(lease, SlotVerdict.COMPLETED, [record])

    def holder(self, slot: Slot) -> Lease | None:
        kvs = self._kv.Range(rpc.RangeRequest(key=self.slot_key(slot)), timeout=self.timeout).kvs
        return _decode(kvs[0].value) if kvs else None

    def live(self) -> dict[Slot, Lease]:
        start = self.prefix + b"held/"
        kvs = self._kv.Range(rpc.RangeRequest(key=start, range_end=start[:-1] + b"0"), timeout=self.timeout).kvs
        held = {}
        for kv in kvs:
            lease = _decode(kv.value)
            site, role = bytes(kv.key)[len(start) :].decode().split("/")
            held[Slot(site, Role(role))] = lease
        return held

    @property
    def completed(self) -> dict[int, str]:
        start = self.prefix + b"completed/"
        kvs = self._kv.Range(rpc.RangeRequest(key=start, range_end=start[:-1] + b"0"), timeout=self.timeout).kvs
        return {int(bytes(kv.key)[len(start) :]): json.loads(kv.value) for kv in kvs}

    def snapshot(self) -> dict[str, object]:
        return {"records": dict(sorted(self.live().items())), "completed": self.completed}

    def close(self) -> None:
        self._channel.close()

    def _end(self, lease: Lease, verdict: SlotVerdict, extra: list[rpc.RequestOp]) -> SlotResult:
        if refused := self._refusal(lease, write=True):
            return refused
        bound = [rpc.Compare(result=rpc.Compare.EQUAL, target=rpc.Compare.LEASE, key=self.slot_key(s), lease=lease.lease_id) for s in lease.slots]
        deletes = [rpc.RequestOp(request_delete_range=rpc.DeleteRangeRequest(key=self.slot_key(s))) for s in lease.slots]
        if not self._kv.Txn(rpc.TxnRequest(compare=bound, success=[*deletes, *extra]), timeout=self.timeout).succeeded:
            return self._refusal(lease, write=True) or self._refused(lease, (LeaseCheck.RELEASED, LeaseCheck.RELEASED))
        self._revoke(lease.lease_id)
        return SlotResult(verdict, lease)

    def _refusal(self, lease: Lease, write: bool) -> SlotResult | None:
        """`check_lease` on both slot records; then, for a write, whether etcd still runs the lease."""
        checks = tuple(check_lease(lease, self.holder(slot), 0.0) for slot in lease.slots)
        if any(check is not LeaseCheck.HOLDS for check in checks):
            return self._refused(lease, checks)
        if write and self._lease.LeaseTimeToLive(rpc.LeaseTimeToLiveRequest(ID=lease.lease_id), timeout=self.timeout).TTL <= 0:
            return self._refused(lease, (LeaseCheck.EXPIRED, LeaseCheck.EXPIRED))  # ended; etcd deletes its keys next
        return None

    def _refused(self, lease: Lease, checks: tuple[LeaseCheck, ...]) -> SlotResult:
        return SlotResult(SlotVerdict.REFUSED, checks=checks, reason=f"lease {lease.lease_id}: {', '.join(checks)}")

    def _revoke(self, lease_id: int) -> None:
        try:
            self._lease.LeaseRevoke(rpc.LeaseRevokeRequest(ID=lease_id), timeout=self.timeout)
        except grpc.RpcError as error:
            if error.code() is not grpc.StatusCode.NOT_FOUND:  # already ended: nothing to revoke
                raise

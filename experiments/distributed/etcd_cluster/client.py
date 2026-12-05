"""Per-member gRPC calls on the C1 generated stubs: status, membership, markers and a lease."""

from dataclasses import dataclass
from types import SimpleNamespace

import grpc


@dataclass(frozen=True)
class Status:
    member_id: int
    leader: int
    cluster_id: int
    raft_term: int
    raft_applied_index: int
    revision: int
    is_learner: bool


@dataclass(frozen=True)
class Member:
    id: int
    name: str
    is_learner: bool


@dataclass(frozen=True)
class Value:
    value: bytes | None
    mod_revision: int
    revision: int  # header revision of the read


class MemberClient:
    """One channel to one member's client port."""

    def __init__(self, endpoint: str, stubs: SimpleNamespace, timeout: float = 2.0) -> None:
        self.endpoint, self.stubs, self.timeout = endpoint, stubs, timeout
        self._channel = grpc.insecure_channel(endpoint)
        self._kv = stubs.rpc_grpc.KVStub(self._channel)
        self._maintenance = stubs.rpc_grpc.MaintenanceStub(self._channel)
        self._cluster = stubs.rpc_grpc.ClusterStub(self._channel)
        self._lease = stubs.rpc_grpc.LeaseStub(self._channel)

    def status(self) -> Status:
        r = self._maintenance.Status(self.stubs.rpc.StatusRequest(), timeout=self.timeout)
        return Status(r.header.member_id, r.leader, r.header.cluster_id, r.raftTerm, r.raftAppliedIndex, r.header.revision, r.isLearner)

    def members(self) -> list[Member]:
        r = self._cluster.MemberList(self.stubs.rpc.MemberListRequest(linearizable=True), timeout=self.timeout)
        return sorted((Member(m.ID, m.name, m.isLearner) for m in r.members), key=lambda m: m.name)

    def create(self, key: bytes, value: bytes) -> tuple[bool, int]:
        """Write `key` only if it has never existed: a retried marker cannot commit twice."""
        rpc = self.stubs.rpc
        absent = rpc.Compare(result=rpc.Compare.EQUAL, target=rpc.Compare.CREATE, key=key, create_revision=0)
        put = rpc.RequestOp(request_put=rpc.PutRequest(key=key, value=value))
        r = self._kv.Txn(rpc.TxnRequest(compare=[absent], success=[put]), timeout=self.timeout)
        return r.succeeded, r.header.revision

    def get(self, key: bytes, serializable: bool = False) -> Value:
        """Linearizable by default; `serializable=True` reads this member's local copy."""
        r = self._kv.Range(self.stubs.rpc.RangeRequest(key=key, serializable=serializable), timeout=self.timeout)
        kv = r.kvs[0] if r.kvs else None
        return Value(bytes(kv.value) if kv else None, kv.mod_revision if kv else 0, r.header.revision)

    def grant(self, ttl: int) -> int:
        return self._lease.LeaseGrant(self.stubs.rpc.LeaseGrantRequest(TTL=ttl), timeout=self.timeout).ID

    def time_to_live(self, lease: int) -> tuple[int, int]:
        r = self._lease.LeaseTimeToLive(self.stubs.rpc.LeaseTimeToLiveRequest(ID=lease), timeout=self.timeout)
        return r.TTL, r.grantedTTL

    def close(self) -> None:
        self._channel.close()

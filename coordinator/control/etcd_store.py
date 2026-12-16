"""ControlStore on etcd 3.6 through the committed bindings in `coordinator.control.etcdpb` (C3).

Keys, under `/medweave/<namespace>/`:

    leader                                   {holder_id, generation, epoch}, bound to the leader's lease
    epoch                                    last epoch issued (durable; never reused within a generation)
    generation                               the cluster's generation, written by its first leader and
                                             replaced only by `establish_generation` after a restore (C6)
    runs/<run>/manifest                      RunManifest
    runs/<run>/versions/<version:012d>       VersionRecord
    runs/<run>/publications/<publication>    version number (lookup and expected-absence guard)
    runs/<run>/attempts/<task>/<attempt:06d> AttemptState
    runs/<run>/contributions/<task>/<attempt:06d> AdmittedContribution
    runs/<run>/cursors/<owner>               committed sampler cursor
    runs/<run>/collections/<digest>          artifact garbage-collection record (C4)
    runs/<run>/windows/<parent:012d>         WindowRecord: pinned terms, then the frozen cohort (T5.3)
    deadlines/<run>/<parent:012d>            bound to the window's deadline lease; etcd deletes it at the
                                             deadline, on its own clock

Every protected write is one etcd transaction. It reads the leader record and the run's records in one
read-only transaction (a single revision R), checks the fence and the shared rule (`rules.py`) on what
it read, and then submits one transaction whose comparisons are:

- the live leader fence: the leader key's creation revision equals the fence's election revision and
  its value equals the fence's holder, generation and epoch;
- nothing in the run changed or appeared since the read: every key in the run's range has a mod
  revision of at most R;
- each record the decision used, at the mod revision read, and each record the write creates, absent.

If any comparison fails, nothing is written (publication, consumption and cursors included); the store
reads again and decides again, so a deposed leader then gets `StaleLeader` and a moved parent
`PARENT_MOVED`. The fence is never established by a separate read.
"""

import math
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import grpc

from coordinator.control import codec, rules
from coordinator.control import fence as fencing
from coordinator.control.etcd_tls import EtcdTLS, etcd_channel
from coordinator.control.etcdpb import rpc_pb2 as rpc
from coordinator.control.etcdpb import rpc_pb2_grpc
from coordinator.control.fence import Fence, FenceCheck
from coordinator.control.records import (
    AdmittedContribution,
    ArtifactManifest,
    AttemptRef,
    AttemptState,
    Collection,
    ControlError,
    LeadershipHeld,
    NotEligible,
    Publication,
    Result,
    StaleLeader,
    Verdict,
    VersionRecord,
    WindowRecord,
    WrongGeneration,
)
from coordinator.engine.manifest import Assignment, Contribution, RunManifest
from coordinator.engine.staging import UNKNOWN, Outcome

MAX_TRIES = 16
LEASE_TTL = 10  # seconds; renewed every LEASE_TTL / 3 while this client leads


def prefix_end(prefix: bytes) -> bytes:
    return prefix[:-1] + bytes([prefix[-1] + 1])


@dataclass(frozen=True)
class Read:
    """One consistent read: the leader record and every record of one run, at `revision`."""

    revision: int
    leader: Fence | None
    leader_lease: int
    records: dict[bytes, tuple[bytes, int]]  # key -> (value, mod revision)

    def mod(self, key: bytes) -> int:
        return self.records[key][1] if key in self.records else 0  # 0: absent


class _Keeper:
    """Renews one lease until stopped or until etcd reports it gone."""

    def __init__(self, lease_stub, lease: int, interval: float, timeout: float) -> None:
        self.lease, self._stub, self._interval, self._timeout = lease, lease_stub, interval, timeout
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                response = next(iter(self._stub.LeaseKeepAlive(iter([rpc.LeaseKeepAliveRequest(ID=self.lease)]), timeout=self._timeout)))
            except grpc.RpcError:
                continue  # transient; the lease outlives a few missed renewals
            if response.TTL <= 0:
                return  # revoked or expired: this client no longer leads

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=self._timeout)


class EtcdControlStore:
    def __init__(
        self,
        endpoint: str,
        namespace: str,
        hospitals: Iterable[str],
        generation: str = "g1",
        lease_ttl: int = LEASE_TTL,
        timeout: float = 5.0,
        tls: EtcdTLS | None = None,
    ) -> None:
        self.hospitals, self.generation, self.lease_ttl, self.timeout = frozenset(hospitals), generation, lease_ttl, timeout
        self.prefix = f"/medweave/{namespace}/".encode()
        self._channel = etcd_channel(endpoint, tls)
        self._kv = rpc_pb2_grpc.KVStub(self._channel)
        self._lease = rpc_pb2_grpc.LeaseStub(self._channel)
        self._keeper: _Keeper | None = None
        self.before_commit: Callable[[str], None] | None = None  # test hook: runs after the decision, before the transaction
        self.commits: list[tuple[str, bool]] = []  # (operation, transaction succeeded), in order

    # keys

    @property
    def leader_key(self) -> bytes:
        return self.prefix + b"leader"

    @property
    def epoch_key(self) -> bytes:
        return self.prefix + b"epoch"

    @property
    def generation_key(self) -> bytes:
        return self.prefix + b"generation"

    def run_prefix(self, run_id: str) -> bytes:
        return self.prefix + f"runs/{run_id}/".encode()

    def _key(self, run_id: str, *parts: str) -> bytes:
        return self.run_prefix(run_id) + "/".join(parts).encode()

    def manifest_key(self, run_id: str) -> bytes:
        return self._key(run_id, "manifest")

    def version_key(self, run_id: str, version: int) -> bytes:
        return self._key(run_id, "versions", f"{version:012d}")

    def publication_key(self, run_id: str, publication_id: str) -> bytes:
        return self._key(run_id, "publications", publication_id)

    def attempt_key(self, run_id: str, task_id: str, attempt: int) -> bytes:
        return self._key(run_id, "attempts", task_id, f"{attempt:06d}")

    def contribution_key(self, run_id: str, task_id: str, attempt: int) -> bytes:
        return self._key(run_id, "contributions", task_id, f"{attempt:06d}")

    def cursor_key(self, run_id: str, owner_id: str) -> bytes:
        return self._key(run_id, "cursors", owner_id)

    def collection_key(self, run_id: str, digest: str) -> bytes:
        return self._key(run_id, "collections", digest)

    def window_key(self, run_id: str, parent: int) -> bytes:
        return self._key(run_id, "windows", f"{parent:012d}")

    def deadline_key(self, run_id: str, parent: int) -> bytes:
        """Bound to the window's deadline lease; outside the run range, so its expiry moves no run record."""
        return self.prefix + f"deadlines/{run_id}/{parent:012d}".encode()

    # reading

    def _range(self, key: bytes, range_end: bytes = b"") -> rpc.RequestOp:
        return rpc.RequestOp(request_range=rpc.RangeRequest(key=key, range_end=range_end))

    def _read(self, run_id: str | None = None) -> Read:
        """The leader record and (optionally) one run's records, in one linearizable read."""
        reads = [self._range(self.leader_key)]
        if run_id is not None:
            reads.append(self._range(self.run_prefix(run_id), prefix_end(self.run_prefix(run_id))))
        response = self._kv.Txn(rpc.TxnRequest(success=reads), timeout=self.timeout)
        leader_kvs = response.responses[0].response_range.kvs
        leader = codec.decode_leader(leader_kvs[0].value, leader_kvs[0].create_revision) if leader_kvs else None
        records = {}
        if run_id is not None:
            records = {bytes(kv.key): (bytes(kv.value), kv.mod_revision) for kv in response.responses[1].response_range.kvs}
        return Read(response.header.revision, leader, leader_kvs[0].lease if leader_kvs else 0, records)

    def _state(self, run_id: str, read: Read) -> rules.RunState | None:
        manifest = read.records.get(self.manifest_key(run_id))
        if manifest is None:
            return None
        versions, attempts, contributions, cursors, collections, windows = {}, {}, {}, {}, {}, {}
        base = self.run_prefix(run_id)
        for key, (value, _) in read.records.items():
            kind, _, rest = key[len(base) :].decode().partition("/")
            if kind == "versions":
                versions[int(rest)] = codec.decode_version(value)
            elif kind == "attempts":
                task, number = rest.split("/")
                attempts.setdefault(task, {})[int(number)] = codec.decode_attempt(value)
            elif kind == "contributions":
                admitted = codec.decode_admitted(value)
                contributions[admitted.contribution.contribution_id] = admitted
            elif kind == "cursors":
                cursors[rest] = codec.decode(value)
            elif kind == "collections":
                collections[rest] = codec.decode_collection(value)
            elif kind == "windows":
                windows[int(rest)] = codec.decode_window(value)
        return rules.RunState(codec.decode_manifest(manifest[0]), versions, attempts, contributions, cursors, collections, windows)

    # transactions

    def _fence_compares(self, fence: Fence) -> list[rpc.Compare]:
        return [
            rpc.Compare(result=rpc.Compare.EQUAL, target=rpc.Compare.CREATE, key=self.leader_key, create_revision=fence.election_revision),
            rpc.Compare(result=rpc.Compare.EQUAL, target=rpc.Compare.VALUE, key=self.leader_key, value=codec.leader_value(fence)),
        ]

    def _unchanged_since(self, read: Read, run_id: str, used: Iterable[bytes]) -> list[rpc.Compare]:
        start = self.run_prefix(run_id)
        whole_run = rpc.Compare(result=rpc.Compare.LESS, target=rpc.Compare.MOD, key=start, range_end=prefix_end(start), mod_revision=read.revision + 1)
        each = [rpc.Compare(result=rpc.Compare.EQUAL, target=rpc.Compare.MOD, key=key, mod_revision=read.mod(key)) for key in dict.fromkeys(used)]
        return [whole_run, *each]

    def _commit(self, operation: str, compares: list[rpc.Compare], puts: list[tuple]) -> bool:
        """`puts`: (key, value) or (key, value, lease id)."""
        if self.before_commit is not None:
            self.before_commit(operation)
        success = [rpc.RequestOp(request_put=rpc.PutRequest(key=put[0], value=put[1], lease=put[2] if len(put) > 2 else 0)) for put in puts]
        succeeded = self._kv.Txn(rpc.TxnRequest(compare=compares, success=success), timeout=self.timeout).succeeded
        self.commits.append((operation, succeeded))
        return succeeded

    def _write(self, operation: str, fence: Fence, run_id: str, decide: Callable[[rules.RunState | None], Any]) -> Result:
        """Read, check the fence and the rule, then commit with the fence and every read compared."""
        for _ in range(MAX_TRIES):
            read = self._read(run_id)
            check = fencing.check_fence(fence, read.leader)
            if check is not FenceCheck.HOLDS:
                raise StaleLeader(check, fence)
            decision = decide(self._state(run_id, read))
            if isinstance(decision, Result):
                return decision  # refused or already applied: nothing to write
            puts, used, result = decision
            compares = [*self._fence_compares(fence), *self._unchanged_since(read, run_id, [*used, *(put[0] for put in puts)])]
            if self._commit(operation, compares, puts):
                return result
        raise ControlError(f"{operation}: {MAX_TRIES} transactions in a row lost a comparison")

    # leadership

    def acquire_leadership(self, candidate_id: str) -> Fence:
        if candidate_id not in self.hospitals:
            raise NotEligible(f"{candidate_id} is not a hospital")
        for _ in range(MAX_TRIES):
            reads = [self._range(self.leader_key), self._range(self.epoch_key), self._range(self.generation_key)]
            response = self._kv.Txn(rpc.TxnRequest(success=reads), timeout=self.timeout)
            leader_kvs, epoch_kvs, generation_kvs = (r.response_range.kvs for r in response.responses)
            if generation_kvs and codec.decode(generation_kvs[0].value) != self.generation:
                raise WrongGeneration(codec.decode(generation_kvs[0].value), self.generation)
            if leader_kvs:
                raise LeadershipHeld(codec.decode_leader(leader_kvs[0].value, leader_kvs[0].create_revision))
            last_epoch, epoch_mod = (codec.decode(epoch_kvs[0].value), epoch_kvs[0].mod_revision) if epoch_kvs else (0, 0)
            generation_mod = generation_kvs[0].mod_revision if generation_kvs else 0
            lease = self._lease.LeaseGrant(rpc.LeaseGrantRequest(TTL=self.lease_ttl), timeout=self.timeout).ID
            claimed = Fence(candidate_id, self.generation, last_epoch + 1, 0)
            compares = [
                rpc.Compare(result=rpc.Compare.EQUAL, target=rpc.Compare.CREATE, key=self.leader_key, create_revision=0),
                rpc.Compare(result=rpc.Compare.EQUAL, target=rpc.Compare.MOD, key=self.epoch_key, mod_revision=epoch_mod),
                rpc.Compare(result=rpc.Compare.EQUAL, target=rpc.Compare.MOD, key=self.generation_key, mod_revision=generation_mod),
            ]
            success = [
                rpc.RequestOp(request_put=rpc.PutRequest(key=self.epoch_key, value=codec.encode(claimed.epoch))),
                rpc.RequestOp(request_put=rpc.PutRequest(key=self.leader_key, value=codec.leader_value(claimed), lease=lease)),
            ]
            if not generation_kvs:  # the first leader of a cluster records its generation
                success.append(rpc.RequestOp(request_put=rpc.PutRequest(key=self.generation_key, value=codec.encode(self.generation))))
            result = self._kv.Txn(rpc.TxnRequest(compare=compares, success=success), timeout=self.timeout)
            if result.succeeded:
                self._stop_keeper()
                self._keeper = _Keeper(self._lease, lease, self.lease_ttl / 3, self.timeout)
                return Fence(candidate_id, self.generation, claimed.epoch, result.header.revision)
            self._lease.LeaseRevoke(rpc.LeaseRevokeRequest(ID=lease), timeout=self.timeout)
        raise ControlError(f"leadership: {MAX_TRIES} attempts lost a comparison")

    def resign(self, fence: Fence) -> None:
        for _ in range(MAX_TRIES):
            read = self._read()
            check = fencing.check_fence(fence, read.leader)
            if check is not FenceCheck.HOLDS:
                raise StaleLeader(check, fence)
            delete = rpc.RequestOp(request_delete_range=rpc.DeleteRangeRequest(key=self.leader_key))
            if self._kv.Txn(rpc.TxnRequest(compare=self._fence_compares(fence), success=[delete]), timeout=self.timeout).succeeded:
                self._stop_keeper()
                self._lease.LeaseRevoke(rpc.LeaseRevokeRequest(ID=read.leader_lease), timeout=self.timeout)
                return
        raise ControlError(f"resign: {MAX_TRIES} attempts lost a comparison")

    def leader(self) -> Fence | None:
        return self._read().leader

    def cluster_generation(self) -> str | None:
        kvs = self._kv.Range(rpc.RangeRequest(key=self.generation_key), timeout=self.timeout).kvs
        return codec.decode(kvs[0].value) if kvs else None

    def establish_generation(self, previous: str, new: str) -> None:
        """Restore step (C6): before any client of the restored cluster writes, replace generation
        `previous` (the snapshot's) by `new` and delete the leader record the snapshot carried, in one
        transaction. Fences of the old generation then never match a leader record here, and clients
        configured for the old generation cannot acquire leadership. Unfenced by design: the restored
        leader record is stale, so no live leader exists to fence this. Repeating it is a no-op.
        """
        if new == previous:
            raise ValueError("a restore needs a new generation")
        compare = rpc.Compare(result=rpc.Compare.EQUAL, target=rpc.Compare.VALUE, key=self.generation_key, value=codec.encode(previous))
        success = [
            rpc.RequestOp(request_put=rpc.PutRequest(key=self.generation_key, value=codec.encode(new))),
            rpc.RequestOp(request_delete_range=rpc.DeleteRangeRequest(key=self.leader_key)),
        ]
        if self._kv.Txn(rpc.TxnRequest(compare=[compare], success=success), timeout=self.timeout).succeeded:
            return
        current = self.cluster_generation()
        if current != new:
            raise WrongGeneration(current, previous)

    def _stop_keeper(self) -> None:
        if self._keeper is not None:
            self._keeper.stop()
            self._keeper = None

    # fenced writes

    def open_run(self, fence: Fence, manifest: RunManifest, artifact: ArtifactManifest) -> Result:
        run_id = manifest.run_id

        def decide(state):
            if refusal := rules.check_open_run(state, manifest, artifact, self.hospitals):
                return refusal
            genesis, cursors = rules.genesis_records(manifest, artifact, fence)
            puts = [
                (self.manifest_key(run_id), codec.encode_manifest(manifest)),
                (self.version_key(run_id, 0), codec.encode_version(genesis)),
                *((self.cursor_key(run_id, owner), codec.encode(cursor)) for owner, cursor in cursors.items()),
            ]
            return puts, [], Result(Verdict.RECORDED, version=genesis)

        return self._write("open_run", fence, run_id, decide)

    def assign(self, fence: Fence, assignment: Assignment) -> Result:
        run_id = assignment.run_id

        def decide(state):
            if refusal := rules.check_assign(state, fence, assignment):
                return refusal
            changed = rules.assign_records(state, assignment)
            puts = [(self.attempt_key(run_id, assignment.task_id, n), codec.encode_attempt(a)) for n, a in changed.items()]
            head = state.head.version
            used = [self.cursor_key(run_id, assignment.owner_id), self.version_key(run_id, head), self.version_key(run_id, head + 1)]
            return puts, used, Result(Verdict.RECORDED, attempt=changed[assignment.attempt])

        return self._write("assign", fence, run_id, decide)

    def abort(self, fence: Fence, run_id: str, attempt: AttemptRef) -> Result:
        def decide(state):
            if refusal := rules.check_abort(state, attempt):
                return refusal
            record = rules.abort_record(state, attempt)
            return [(self.attempt_key(run_id, attempt.task_id, attempt.attempt), codec.encode_attempt(record))], [], Result(Verdict.RECORDED, attempt=record)

        return self._write("abort", fence, run_id, decide)

    def admit(self, fence: Fence, contribution: Contribution, evidence: ArtifactManifest) -> Result:
        assignment = contribution.assignment
        run_id, task, number = assignment.run_id, assignment.task_id, assignment.attempt

        def decide(state):
            if refusal := rules.check_admit(state, contribution, evidence, self.hospitals):
                return refusal
            admitted, record = rules.admit_records(state, contribution, evidence)
            puts = [
                (self.contribution_key(run_id, task, number), codec.encode_admitted(admitted)),
                (self.attempt_key(run_id, task, number), codec.encode_attempt(record)),
            ]
            head = state.head.version
            used = [self.version_key(run_id, head), self.version_key(run_id, head + 1), self.collection_key(run_id, evidence.digest)]
            return puts, used, Result(Verdict.RECORDED, attempt=record, outcome=UNKNOWN)  # admitted from the head: not yet decided

        return self._write("admit", fence, run_id, decide)

    def publish(self, fence: Fence, publication: Publication) -> Result:
        run_id = publication.run_id

        def decide(state):
            if refusal := rules.check_publish(state, publication, self.hospitals):
                return refusal
            record, attempts, cursors = rules.publish_records(state, publication, fence)
            puts = [
                (self.version_key(run_id, record.version), codec.encode_version(record)),
                (self.publication_key(run_id, publication.publication_id), codec.encode(record.version)),
                *((self.attempt_key(run_id, a.assignment.task_id, a.assignment.attempt), codec.encode_attempt(a)) for a in attempts),
                *((self.cursor_key(run_id, owner), codec.encode(cursor)) for owner, cursor in cursors.items()),
            ]
            consumed = [
                self.contribution_key(run_id, c.assignment.task_id, c.assignment.attempt)
                for c in (state.contributions[cid].contribution for cid in publication.consumed)
            ]
            used = [self.version_key(run_id, publication.parent_version), self.collection_key(run_id, publication.artifact.digest), *consumed]
            return puts, used, Result(Verdict.RECORDED, version=record)

        return self._write("publish", fence, run_id, decide)

    def _collection(self, operation: str, fence: Fence, run_id: str, digest: str, check, record) -> Result:
        def decide(state):
            if refusal := check(state):
                return refusal
            collection = record(state)
            puts = [(self.collection_key(run_id, digest), codec.encode_collection(collection))]
            return puts, [], Result(Verdict.RECORDED, collection=collection)

        return self._write(operation, fence, run_id, decide)

    def condemn(self, fence: Fence, run_id: str, digest: str) -> Result:
        """Recorded only while no committed version or admitted contribution names `digest`; the run
        range comparison makes a concurrent admission or publication and this condemnation exclusive."""
        return self._collection("condemn", fence, run_id, digest, lambda s: rules.check_condemn(s, digest), lambda s: rules.condemn_record(s, digest))

    def collected(self, fence: Fence, run_id: str, digest: str) -> Result:
        return self._collection("collected", fence, run_id, digest, lambda s: rules.check_collected(s, digest), lambda s: rules.collected_record(s, digest))

    def rearm(self, fence: Fence, run_id: str, digest: str, collections: int) -> Result:
        return self._collection(
            "rearm", fence, run_id, digest, lambda s: rules.check_rearm(s, digest, collections), lambda s: rules.rearm_record(s, digest)
        )

    # aggregation windows (T5.3)

    def open_window(self, fence: Fence, window: WindowRecord) -> Result:
        """The window record and its deadline key in one transaction; the key carries a lease granted for
        the deadline, so etcd's clock ends it. etcd rounds a TTL up to whole seconds and to its minimum."""
        run_id, parent = window.run_id, window.parent_version
        lease = self._lease.LeaseGrant(rpc.LeaseGrantRequest(TTL=max(1, math.ceil(window.deadline_seconds))), timeout=self.timeout).ID

        def decide(state):
            if refusal := rules.check_open_window(state, window):
                return refusal
            puts = [(self.window_key(run_id, parent), codec.encode_window(window)), (self.deadline_key(run_id, parent), codec.encode(window.deadline_seconds), lease)]
            used = [self.version_key(run_id, parent), self.version_key(run_id, parent + 1)]
            return puts, used, Result(Verdict.RECORDED, window=window)

        result = None
        try:
            result = self._write("open_window", fence, run_id, decide)
            return result
        finally:
            if result is None or result.verdict is not Verdict.RECORDED:
                self._lease.LeaseRevoke(rpc.LeaseRevokeRequest(ID=lease), timeout=self.timeout)

    def freeze_window(self, fence: Fence, run_id: str, parent: int, closure: str, frozen: tuple[str, ...]) -> Result:
        """A deadline closure commits only if etcd had already ended the deadline lease, whatever any
        client's clock says; the deadline key is compared as read, so a window cannot be reopened under it."""
        deadline = self.deadline_key(run_id, parent)
        for _ in range(MAX_TRIES):
            created, remaining = self._deadline(run_id, parent)
            read = self._read(run_id)
            check = fencing.check_fence(fence, read.leader)
            if check is not FenceCheck.HOLDS:
                raise StaleLeader(check, fence)
            state = self._state(run_id, read)
            if refusal := rules.check_freeze_window(state, parent, closure, frozen, deadline_passed=remaining == 0):
                return refusal
            record = rules.freeze_record(state.windows[parent], closure, frozen)
            key = self.window_key(run_id, parent)
            compares = [
                *self._fence_compares(fence),
                *self._unchanged_since(read, run_id, [key, self.version_key(run_id, parent + 1)]),
                rpc.Compare(result=rpc.Compare.EQUAL, target=rpc.Compare.CREATE, key=deadline, create_revision=created),
            ]
            if self._commit("freeze_window", compares, [(key, codec.encode_window(record))]):
                return Result(Verdict.RECORDED, window=record)
        raise ControlError(f"freeze_window: {MAX_TRIES} transactions in a row lost a comparison")

    # authoritative reads

    def _run_state(self, run_id: str) -> rules.RunState | None:
        return self._state(run_id, self._read(run_id))

    def run(self, run_id: str) -> RunManifest | None:
        state = self._run_state(run_id)
        return None if state is None else state.manifest

    def head(self, run_id: str) -> VersionRecord | None:
        state = self._run_state(run_id)
        return None if state is None else state.head

    def version(self, run_id: str, version: int) -> VersionRecord | None:
        state = self._run_state(run_id)
        return None if state is None else state.versions.get(version)

    def cursor(self, run_id: str, owner_id: str) -> int | None:
        state = self._run_state(run_id)
        return None if state is None else state.cursors.get(owner_id)

    def attempt(self, run_id: str, attempt: AttemptRef) -> AttemptState | None:
        state = self._run_state(run_id)
        return None if state is None else state.attempts.get(attempt.task_id, {}).get(attempt.attempt)

    def admitted(self, run_id: str, contribution_id: str) -> AdmittedContribution | None:
        state = self._run_state(run_id)
        return None if state is None else state.contributions.get(contribution_id)

    def outcome(self, contribution_id: str, base_version: str) -> Outcome:
        return rules.outcome_of(self._run_state(contribution_id.split("/", 1)[0]), contribution_id, base_version)

    def collections(self, run_id: str) -> dict[str, Collection]:
        state = self._run_state(run_id)
        return {} if state is None else dict(state.collections)

    def window(self, run_id: str, parent: int) -> WindowRecord | None:
        state = self._run_state(run_id)
        return None if state is None else state.windows.get(parent)

    def window_remaining(self, run_id: str, parent: int) -> float | None:
        """The deadline lease's remaining TTL as etcd reports it (whole seconds); 0 once etcd ended it."""
        if self.window(run_id, parent) is None:
            return None
        return self._deadline(run_id, parent)[1]

    def _deadline(self, run_id: str, parent: int) -> tuple[int, float]:
        """(creation revision of the deadline key or 0, seconds left). The deadline has passed once etcd
        ended its lease: the key is gone, or its lease reports no time left (etcd deletes the key just
        after). An ended lease never comes back, so that answer cannot be undone."""
        kvs = self._kv.Range(rpc.RangeRequest(key=self.deadline_key(run_id, parent)), timeout=self.timeout).kvs
        if not kvs:
            return 0, 0.0
        ttl = self._lease.LeaseTimeToLive(rpc.LeaseTimeToLiveRequest(ID=kvs[0].lease), timeout=self.timeout).TTL
        return kvs[0].create_revision, float(max(0, ttl))

    def snapshot(self) -> dict[str, Any]:
        response = self._kv.Range(rpc.RangeRequest(key=self.prefix, range_end=prefix_end(self.prefix)), timeout=self.timeout)
        records = {bytes(kv.key)[len(self.prefix) :].decode(): [codec.decode(kv.value), kv.create_revision, kv.mod_revision] for kv in response.kvs}
        return {"revision": response.header.revision, "records": records}

    def close(self) -> None:
        self._stop_keeper()
        self._channel.close()

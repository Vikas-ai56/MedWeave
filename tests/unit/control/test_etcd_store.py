"""The shared ControlStore contract against etcd, plus etcd-specific regressions for the commit window.

Runs on a C2 five-voter loopback cluster (one per module); each test gets its own key namespace, and
client handles are spread over the five members. Needs an etcd 3.6 server binary:

    MEDWEAVE_ETCD_BIN=<etcd> pytest tests/unit/control/test_etcd_store.py
"""

import os
import threading

import pytest
from collection_contract import CollectionContract
from contract import (
    BUDGET,
    MANIFEST,
    RUN,
    ControlStoreContract,
    admitted,
    artifact,
    assignment,
    contribution,
    evidence,
    publication,
)
from recovery_contract import RecoveryContract

from coordinator.control.etcdpb import rpc_pb2
from coordinator.control.fence import FenceCheck
from coordinator.control.records import StaleLeader, Verdict
from coordinator.engine.staging import ABORTED, UNKNOWN

pytestmark = pytest.mark.skipif(not os.environ.get("MEDWEAVE_ETCD_BIN"), reason="needs MEDWEAVE_ETCD_BIN (an etcd 3.6 server binary)")


class TestEtcdControlStore(ControlStoreContract):
    @pytest.fixture
    def backend(self, etcd_backend):
        return etcd_backend


class TestEtcdCollections(CollectionContract):
    @pytest.fixture
    def backend(self, etcd_backend):
        return etcd_backend


class TestEtcdRecoveryReads(RecoveryContract):
    @pytest.fixture
    def backend(self, etcd_backend):
        return etcd_backend


def _paused_publish(store, fence, request):
    """Start `store.publish` in a thread and hold it after its decision, before its transaction."""
    decided, release, outcome = threading.Event(), threading.Event(), {}

    def hold(operation: str) -> None:
        if operation == "publish" and not decided.is_set():
            decided.set()
            assert release.wait(30)

    def run() -> None:
        try:
            outcome["result"] = store.publish(fence, request)
        except StaleLeader as error:
            outcome["error"] = error

    store.before_commit = hold
    thread = threading.Thread(target=run)
    thread.start()
    assert decided.wait(30), "publish never reached its transaction"
    return release, thread, outcome


def _history(store) -> dict:
    """The run's records only (the leader record is expected to change)."""
    return {key: value for key, value in store.snapshot()["records"].items() if key.startswith(f"runs/{RUN}/")}


def test_a_leader_paused_before_its_transaction_cannot_publish_after_leadership_moves(etcd_backend):
    a = etcd_backend.connect()
    fence_a = a.acquire_leadership("hospital-a")
    a.open_run(fence_a, MANIFEST, artifact("v0"))
    made = admitted(a, fence_a, "hospital-a")
    request = publication(0, [made])

    release, thread, outcome = _paused_publish(a, fence_a, request)  # A has read the state and decided to publish
    before = _history(a)
    etcd_backend.expire_leader()
    b = etcd_backend.connect()
    fence_b = b.acquire_leadership("hospital-b")
    release.set()  # A submits over its still-open connection
    thread.join(timeout=30)

    assert a.commits[-1] == ("publish", False) and [op for op, _ in a.commits].count("publish") == 1  # submitted once, refused
    assert outcome["error"].check is FenceCheck.SUPERSEDED and "result" not in outcome
    assert _history(b) == before  # no version, no consumption, no cursor advance
    assert (b.head(RUN).version, b.cursor(RUN, "hospital-a"), b.outcome(made.contribution_id, "0")) == (0, 0, UNKNOWN)

    result = b.publish(fence_b, request)
    assert result.verdict is Verdict.RECORDED and result.version.published_by == ("hospital-b", fence_b.epoch)
    assert (b.head(RUN).version, b.cursor(RUN, "hospital-a")) == (1, BUDGET)


def test_a_record_changed_after_the_decision_fails_the_transaction_and_the_decision_is_redone(etcd_backend):
    a = etcd_backend.connect()
    fence = a.acquire_leadership("hospital-a")
    a.open_run(fence, MANIFEST, artifact("v0"))
    first, second = admitted(a, fence, "hospital-a"), admitted(a, fence, "hospital-b")

    release, thread, outcome = _paused_publish(a, fence, publication(0, [first]))  # decided against parent 0
    other = etcd_backend.connect()
    winner = other.publish(fence, publication(0, [second]))  # the same leader publishes on another connection
    release.set()
    thread.join(timeout=30)

    assert winner.verdict is Verdict.RECORDED
    assert [ok for op, ok in a.commits if op == "publish"] == [False]  # the stale decision's transaction lost
    assert outcome["result"].verdict is Verdict.PARENT_MOVED and outcome["result"].version == winner.version  # redone on re-read
    assert (a.cursor(RUN, "hospital-a"), a.cursor(RUN, "hospital-b")) == (0, BUDGET)
    assert a.outcome(first.contribution_id, "0") == ABORTED


def test_replaying_a_publication_after_a_lost_acknowledgement_returns_the_original_version(etcd_backend):
    a = etcd_backend.connect()
    fence = a.acquire_leadership("hospital-a")
    a.open_run(fence, MANIFEST, artifact("v0"))
    request = publication(0, [admitted(a, fence, "hospital-a")])
    original = a.publish(fence, request).version  # committed; suppose the reply was lost
    a.publish(fence, publication(1, [admitted(a, fence, "hospital-b", base=1)]))  # a later version exists

    replay = etcd_backend.connect().publish(fence, request)  # retried from another connection and member
    assert (replay.verdict, replay.version) == (Verdict.ALREADY, original)
    assert a.head(RUN).version == 2 and a.cursor(RUN, "hospital-a") == BUDGET


def test_a_condemnation_held_before_its_transaction_loses_to_an_admission_that_references_the_digest(etcd_backend):
    cleaner = etcd_backend.connect()
    fence = cleaner.acquire_leadership("hospital-a")
    cleaner.open_run(fence, MANIFEST, artifact("v0"))
    assigned = assignment(fence, "hospital-b")
    cleaner.assign(fence, assigned)
    made = contribution(assigned)

    decided, release, outcome = threading.Event(), threading.Event(), {}

    def hold(operation: str) -> None:
        if operation == "condemn" and not decided.is_set():
            decided.set()
            assert release.wait(30)

    cleaner.before_commit = hold
    thread = threading.Thread(target=lambda: outcome.setdefault("result", cleaner.condemn(fence, RUN, made.shared_digest)))
    thread.start()
    assert decided.wait(30)  # the cleaner saw the digest unreferenced and decided to condemn it
    publisher = etcd_backend.connect()
    assert publisher.admit(fence, made, evidence(made)).verdict is Verdict.RECORDED  # the reference lands first
    release.set()
    thread.join(timeout=30)

    assert [ok for op, ok in cleaner.commits if op == "condemn"] == [False]  # its transaction lost the comparison
    assert outcome["result"].verdict is Verdict.REJECTED and "referenced" in outcome["result"].reason
    assert cleaner.collections(RUN) == {}


def test_a_closed_backend_leaves_no_leader_lease_to_expire_inside_a_later_test(etcd_namespace):
    """The shared cluster's revision is global: a leftover lease expiring later moved a later test's snapshot."""
    backend = etcd_namespace(("hospital-a",))
    backend.connect().acquire_leadership("hospital-a")
    observer = etcd_namespace(("hospital-a",))
    before = observer.connect().snapshot()["revision"]
    backend.close()
    leader_key = f"/medweave/{backend.namespace}/leader".encode()
    assert observer._kv.Range(rpc_pb2.RangeRequest(key=leader_key), timeout=5).kvs == []  # gone at teardown, not 10 s later
    assert observer.connect().snapshot()["revision"] == before + 1  # the one deletion, now

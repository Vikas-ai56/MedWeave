"""Artifact garbage collection in the control store (C4), written once for every backend.

A backend test module subclasses `CollectionContract` and provides the same `backend` fixture as for
`ControlStoreContract`. `contract.py` itself is unchanged.
"""

import pytest
from contract import (
    MANIFEST,
    RUN,
    admitted,
    artifact,
    assignment,
    contribution,
    evidence,
    publication,
    stale,
    unchanged,
)

from coordinator.control.fence import FenceCheck
from coordinator.control.records import CollectionStatus, Verdict

ORPHAN = "sha256-orphan"


class CollectionContract:
    @pytest.fixture
    def backend(self):
        raise NotImplementedError("a backend test module provides `backend`")

    @pytest.fixture
    def store(self, backend):
        return backend.connect()

    @pytest.fixture
    def opened(self, store):
        fence = store.acquire_leadership("hospital-a")
        assert store.open_run(fence, MANIFEST, artifact("v0")).verdict is Verdict.RECORDED
        return fence

    def test_an_unreferenced_digest_is_condemned_once(self, store, opened):
        first = store.condemn(opened, RUN, ORPHAN)
        assert first.verdict is Verdict.RECORDED and (first.collection.status, first.collection.collections) == (CollectionStatus.CONDEMNED, 0)
        assert unchanged(store, lambda: store.condemn(opened, RUN, ORPHAN)).verdict is Verdict.ALREADY
        assert store.collections(RUN)[ORPHAN] == first.collection

    def test_committed_and_admitted_digests_cannot_be_condemned(self, store, opened):
        pending = admitted(store, opened, "hospital-b")
        consumed = admitted(store, opened, "hospital-a")
        store.publish(opened, publication(0, [consumed]))
        published = store.head(RUN).artifact.digest
        for digest in (artifact("v0").digest, published, evidence(consumed).digest, evidence(pending).digest):
            assert unchanged(store, lambda d=digest: store.condemn(opened, RUN, d)).verdict is Verdict.REJECTED
        assert store.collections(RUN) == {}

    def test_a_condemned_or_collected_digest_cannot_be_admitted_or_published(self, store, opened):
        assigned = assignment(opened, "hospital-a")
        store.assign(opened, assigned)
        made = contribution(assigned)
        store.condemn(opened, RUN, made.shared_digest)
        assert unchanged(store, lambda: store.admit(opened, made, evidence(made))).verdict is Verdict.REJECTED
        ready = admitted(store, opened, "hospital-b")
        store.condemn(opened, RUN, "sha256-v1-hospital-b")
        assert unchanged(store, lambda: store.publish(opened, publication(0, [ready]))).verdict is Verdict.REJECTED
        store.collected(opened, RUN, made.shared_digest)
        assert unchanged(store, lambda: store.admit(opened, made, evidence(made))).verdict is Verdict.REJECTED

    def test_collection_completes_only_after_condemnation_and_counts(self, store, opened):
        assert unchanged(store, lambda: store.collected(opened, RUN, ORPHAN)).verdict is Verdict.UNKNOWN
        store.condemn(opened, RUN, ORPHAN)
        done = store.collected(opened, RUN, ORPHAN)
        assert done.verdict is Verdict.RECORDED and (done.collection.status, done.collection.collections) == (CollectionStatus.COLLECTED, 1)
        assert unchanged(store, lambda: store.collected(opened, RUN, ORPHAN)).verdict is Verdict.ALREADY

    def test_a_rearm_needs_a_finished_collection_and_the_count_it_observed(self, store, opened):
        assert unchanged(store, lambda: store.rearm(opened, RUN, ORPHAN, 0)).verdict is Verdict.ALREADY  # never collected
        store.condemn(opened, RUN, ORPHAN)
        assert unchanged(store, lambda: store.rearm(opened, RUN, ORPHAN, 0)).verdict is Verdict.REJECTED  # still deleting
        store.collected(opened, RUN, ORPHAN)
        assert unchanged(store, lambda: store.rearm(opened, RUN, ORPHAN, 0)).verdict is Verdict.REJECTED  # stale count
        live = store.rearm(opened, RUN, ORPHAN, 1)
        assert live.verdict is Verdict.RECORDED and live.collection.status is CollectionStatus.LIVE
        store.condemn(opened, RUN, ORPHAN)
        store.collected(opened, RUN, ORPHAN)
        assert unchanged(store, lambda: store.rearm(opened, RUN, ORPHAN, 1)).verdict is Verdict.REJECTED  # a later collection happened
        assert store.rearm(opened, RUN, ORPHAN, 2).verdict is Verdict.RECORDED

    def test_a_rearmed_digest_can_be_admitted_again(self, store, opened):
        assigned = assignment(opened, "hospital-a")
        store.assign(opened, assigned)
        made = contribution(assigned)
        store.condemn(opened, RUN, made.shared_digest)
        store.collected(opened, RUN, made.shared_digest)
        store.rearm(opened, RUN, made.shared_digest, 1)
        assert store.admit(opened, made, evidence(made)).verdict is Verdict.RECORDED

    def test_collection_writes_are_fenced(self, backend, store, opened):
        backend.expire_leader()
        backend.connect().acquire_leadership("hospital-b")
        for action in (lambda: store.condemn(opened, RUN, ORPHAN), lambda: store.collected(opened, RUN, ORPHAN), lambda: store.rearm(opened, RUN, ORPHAN, 0)):
            assert stale(store, action) is FenceCheck.SUPERSEDED

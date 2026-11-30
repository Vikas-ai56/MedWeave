"""Grace-period cleanup: what recovery needs survives, orphans go, and a publisher racing cleanup never
ends up referencing deleted copies. Both region backends x both control backends."""

import time

from artifact_helpers import ELIGIBLE
from contract import MANIFEST, RUN, assignment, contribution, publication

from coordinator.artifacts.cleanup import collect_garbage
from coordinator.artifacts.store import ArtifactStore
from coordinator.control.records import (
    AttemptRef,
    AttemptStatus,
    CollectionStatus,
    Verdict,
)

GRACE = 60.0


def later() -> float:
    return time.time() + 3600  # every copy made so far is older than GRACE


def setup(regions, control_backend):
    artifacts = ArtifactStore(RUN, regions[:3], ELIGIBLE)
    control = control_backend.connect()
    fence = control.acquire_leadership("hospital-a")
    control.open_run(fence, MANIFEST, artifacts.replicate("backbone", b"genesis").evidence())
    return artifacts, control, fence


def prepared(artifacts, control, fence, owner: str, data: bytes):
    """An assigned attempt whose shared update is replicated but not yet admitted."""
    assigned = assignment(fence, owner, base=control.head(RUN).version, cursor=control.cursor(RUN, owner))
    assert control.assign(fence, assigned).verdict is Verdict.RECORDED
    replication = artifacts.replicate("contribution", data)
    return contribution(assigned, shared=replication.digest), replication


def present(artifacts, digest) -> list[bool]:
    return [copy.verified for copy in artifacts.verify(digest).copies]


def test_cleanup_keeps_what_recovery_needs_and_removes_orphans(regions, control_backend):
    artifacts, control, fence = setup(regions, control_backend)
    consumed, update_a = prepared(artifacts, control, fence, "hospital-a", b"update a")
    control.admit(fence, consumed, update_a.evidence())
    backbone = artifacts.replicate("backbone", b"backbone v1")
    assert control.publish(fence, publication(0, [consumed], artifact=backbone.evidence())).verdict is Verdict.RECORDED
    pending, update_b = prepared(artifacts, control, fence, "hospital-b", b"update b from v1")  # needed for recovery
    control.admit(fence, pending, update_b.evidence())
    orphan = artifacts.replicate("contribution", b"a failed attempt's update").digest
    regions[2].down = True
    partial = artifacts.replicate("backbone", b"a publication that never completed").digest  # two copies only
    regions[2].down = False

    report = collect_garbage(artifacts, control, fence, GRACE, now=later)

    needed = [control.version(RUN, 0).artifact.digest, backbone.digest, update_a.digest, update_b.digest]
    assert sorted(report.collected) == sorted([orphan, partial]) and sorted(report.referenced) == sorted(needed)
    assert all(present(artifacts, digest) == [True, True, True] for digest in needed)
    assert all(region.list(f"runs/{RUN}/") and not any(digest in info.key for info in region.list(f"runs/{RUN}/")) for region in regions[:3] for digest in (orphan, partial))
    assert {d: (c.status, c.collections) for d, c in control.collections(RUN).items()} == {
        orphan: (CollectionStatus.COLLECTED, 1), partial: (CollectionStatus.COLLECTED, 1),
    }  # fmt: skip
    assert control.head(RUN).version == 1 and control.outcome(pending.contribution_id, "1").kind == "unknown"


def test_fresh_orphans_wait_for_the_grace_period(regions, control_backend):
    artifacts, control, fence = setup(regions, control_backend)
    orphan = artifacts.replicate("contribution", b"just written").digest
    report = collect_garbage(artifacts, control, fence, grace=3600)
    assert orphan in report.too_young and report.collected == [] and present(artifacts, orphan) == [True, True, True]


def test_when_cleanup_wins_the_publisher_replicates_again_and_rearms(regions, control_backend):
    artifacts, control, fence = setup(regions, control_backend)
    made, replication = prepared(artifacts, control, fence, "hospital-a", b"update about to be admitted")
    stale_evidence = replication.evidence()

    report = collect_garbage(artifacts, control, fence, GRACE, now=later)  # finds it unreferenced: collects it
    assert report.collected == [made.shared_digest] and present(artifacts, made.shared_digest) == [False, False, False]

    before = control.snapshot()
    assert control.admit(fence, made, stale_evidence).verdict is Verdict.REJECTED  # evidence of deleted copies
    assert control.snapshot() == before and control.cursor(RUN, "hospital-a") == 0
    assert control.attempt(RUN, AttemptRef(made.assignment.task_id, 1)).status is AttemptStatus.OPEN

    seen = control.collections(RUN)[made.shared_digest]
    assert (seen.status, seen.collections) == (CollectionStatus.COLLECTED, 1)
    again = artifacts.replicate("contribution", b"update about to be admitted")  # copies restored
    assert [copy.object for copy in again.copies] == ["created"] * 3
    assert control.rearm(fence, RUN, made.shared_digest, seen.collections).verdict is Verdict.RECORDED
    assert control.admit(fence, made, again.evidence()).verdict is Verdict.RECORDED
    assert present(artifacts, made.shared_digest) == [True, True, True]


def test_when_the_publisher_wins_cleanup_leaves_the_artifact_alone(regions, control_backend):
    artifacts, control, fence = setup(regions, control_backend)
    made, replication = prepared(artifacts, control, fence, "hospital-a", b"update admitted first")
    assert control.admit(fence, made, replication.evidence()).verdict is Verdict.RECORDED
    report = collect_garbage(artifacts, control, fence, GRACE, now=later)
    assert made.shared_digest in report.referenced and made.shared_digest not in report.collected
    assert present(artifacts, made.shared_digest) == [True, True, True] and control.collections(RUN) == {}


def test_a_publisher_inside_the_deletion_window_is_refused_until_the_collection_finishes(regions, control_backend):
    artifacts, control, fence = setup(regions, control_backend)
    made, replication = prepared(artifacts, control, fence, "hospital-a", b"update racing the cleaner")
    publisher = control_backend.connect()
    inside = {}

    def publisher_acts_between_condemnation_and_deletion(digest: str) -> None:
        if digest != made.shared_digest:
            return
        inside["admit"] = publisher.admit(fence, made, replication.evidence()).verdict
        inside["rearm"] = publisher.rearm(fence, RUN, digest, 0).verdict
        inside["copies"] = present(artifacts, digest)

    report = collect_garbage(artifacts, control, fence, GRACE, now=later, before_delete=publisher_acts_between_condemnation_and_deletion)

    assert inside == {"admit": Verdict.REJECTED, "rearm": Verdict.REJECTED, "copies": [True, True, True]}  # copies still there, yet refused
    assert made.shared_digest in report.collected and present(artifacts, made.shared_digest) == [False, False, False]
    assert control.cursor(RUN, "hospital-a") == 0
    again = artifacts.replicate("contribution", b"update racing the cleaner")
    assert publisher.rearm(fence, RUN, made.shared_digest, 1).verdict is Verdict.RECORDED
    assert publisher.admit(fence, made, again.evidence()).verdict is Verdict.RECORDED
    assert present(artifacts, made.shared_digest) == [True, True, True]


def test_an_interrupted_collection_keeps_the_digest_condemned_and_the_next_run_finishes_it(regions, control_backend):
    artifacts, control, fence = setup(regions, control_backend)
    orphan = artifacts.replicate("contribution", b"orphan").digest
    regions[1].down = True
    first = collect_garbage(artifacts, control, fence, GRACE, now=later)
    assert orphan in first.pending and "hospital-b" in first.pending[orphan] and "hospital-b" in first.unlisted
    assert control.collections(RUN)[orphan].status is CollectionStatus.CONDEMNED
    assert control.rearm(fence, RUN, orphan, 0).verdict is Verdict.REJECTED  # nobody can reuse it mid-collection
    regions[1].down = False
    second = collect_garbage(artifacts, control, fence, GRACE, now=later)
    assert second.collected == [orphan] and present(artifacts, orphan) == [False, False, False]
    assert control.collections(RUN)[orphan].status is CollectionStatus.COLLECTED

"""Partial replication cannot advance the history; completing the same artifact can, exactly once.

Runs for both region backends (temporary directories, offline S3 double) and both control backends
(memory, and the healthy C2 five-voter etcd cluster). Live regional durability on AWS is not exercised.
"""

import pytest
from artifact_helpers import ELIGIBLE
from contract import BUDGET, MANIFEST, RUN, assignment, contribution, publication

from coordinator.artifacts.store import ArtifactStore, NotDurable
from coordinator.control.records import (
    ArtifactManifest,
    AttemptRef,
    AttemptStatus,
    Verdict,
)
from coordinator.engine.staging import UNKNOWN, committed


def partial_evidence(replication) -> ArtifactManifest:
    """What a caller could claim from the copies that did verify: fewer than three regions."""
    return ArtifactManifest(replication.digest, replication.uri, replication.verified_regions)


def test_two_of_three_regions_cannot_advance_admission_or_publication(regions, control_backend, request):
    if hasattr(control_backend, "namespace"):  # etcd: the five-voter control cluster is healthy throughout
        assert len(request.getfixturevalue("etcd_cluster").running()) == 5
    a, b, c = regions[:3]
    artifacts = ArtifactStore(RUN, [a, b, c], ELIGIBLE)
    control = control_backend.connect()
    fence = control.acquire_leadership("hospital-a")
    assert control.open_run(fence, MANIFEST, artifacts.replicate("backbone", b"genesis").evidence()).verdict is Verdict.RECORDED

    assigned = assignment(fence, "hospital-a")
    assert control.assign(fence, assigned).verdict is Verdict.RECORDED
    update = b"hospital-a's shared update from version 0"

    c.down = True  # the third destination fails
    first = artifacts.replicate("contribution", update)
    assert first.verified_regions == ("hospital-a", "hospital-b") and not first.durable
    with pytest.raises(NotDurable, match="hospital-c"):
        first.evidence()
    made = contribution(assigned, shared=first.digest)
    before = control.snapshot()
    assert control.admit(fence, made, partial_evidence(first)).verdict is Verdict.REJECTED
    assert control.snapshot() == before  # nothing recorded
    assert control.cursor(RUN, "hospital-a") == 0 and control.attempt(RUN, AttemptRef(assigned.task_id, 1)).status is AttemptStatus.OPEN

    c.down = False  # restored: retry the same artifact
    second = artifacts.replicate("contribution", update)
    assert [(copy.hospital, copy.object, copy.verified) for copy in second.copies] == [
        ("hospital-a", "existing", True), ("hospital-b", "existing", True), ("hospital-c", "created", True),
    ]  # fmt: skip
    assert control.admit(fence, made, second.evidence()).verdict is Verdict.RECORDED

    backbone = b"backbone version 1"
    c.down = True
    partial_backbone = artifacts.replicate("backbone", backbone)
    request = publication(0, [made], artifact=partial_evidence(partial_backbone))
    before = control.snapshot()
    assert control.publish(fence, request).verdict is Verdict.REJECTED
    assert control.snapshot() == before and control.head(RUN).version == 0 and control.cursor(RUN, "hospital-a") == 0
    assert control.outcome(made.contribution_id, "0") == UNKNOWN

    c.down = False
    complete = publication(0, [made], artifact=artifacts.replicate("backbone", backbone).evidence())
    published = control.publish(fence, complete)
    assert published.verdict is Verdict.RECORDED and published.version.artifact.regions == ELIGIBLE[:3]
    after = control.snapshot()
    replay = control.publish(fence, complete)  # the acknowledgement was lost: same request again
    assert (replay.verdict, replay.version) == (Verdict.ALREADY, published.version)
    assert control.snapshot() == after  # exactly once: no second version, no second cursor advance
    assert control.head(RUN).version == 1 and control.version(RUN, 2) is None
    assert control.cursor(RUN, "hospital-a") == BUDGET and control.outcome(made.contribution_id, "0") == committed(1)
    assert all(copy.verified for copy in artifacts.verify(published.version.artifact.digest).copies)

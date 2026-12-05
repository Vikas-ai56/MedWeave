"""Grace-period cleanup of a run's unreferenced artifacts, run by the MedWeave leader.

Safety does not rest on timing. For each candidate digest the leader:

1. skips it while its newest copy is younger than `grace` (fresh work is left alone);
2. condemns it in the control store, which records the condemnation only if no committed version and
   no admitted contribution names the digest, atomically with that check (in etcd, one fenced
   transaction comparing the run's records). A referenced digest is never touched;
3. deletes its object and manifest in every destination;
4. marks it collected. If a deletion failed, the digest stays condemned and the next run resumes it.

A publisher that replicated a digest which is then condemned is refused at admission or publication; it
waits until the digest is collected, replicates it again (restoring the copies) and rearms it with the
collection count it saw, so evidence can never point at copies a collection deleted.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from coordinator.artifacts.store import ArtifactStore
from coordinator.control.fence import Fence
from coordinator.control.records import CollectionStatus, Verdict
from coordinator.control.store import ControlStore


@dataclass
class CleanupReport:
    collected: list[str] = field(default_factory=list)
    referenced: list[str] = field(default_factory=list)  # condemnation refused: committed or admitted
    too_young: list[str] = field(default_factory=list)
    pending: dict[str, dict[str, str]] = field(default_factory=dict)  # condemned, deletion incomplete
    unlisted: dict[str, str] = field(default_factory=dict)  # hospitals whose listing failed this run


def collect_garbage(
    artifacts: ArtifactStore,
    control: ControlStore,
    fence: Fence,
    grace: float,
    now: Callable[[], float] = time.time,
    before_delete: Callable[[str], None] | None = None,
) -> CleanupReport:
    run_id, report = artifacts.run_id, CleanupReport()
    found, report.unlisted = artifacts.digests()
    resume = {digest for digest, record in control.collections(run_id).items() if record.status is CollectionStatus.CONDEMNED}
    for digest in sorted(set(found) | resume):
        if digest not in resume and now() - found[digest] < grace:
            report.too_young.append(digest)
            continue
        condemned = control.condemn(fence, run_id, digest)
        if condemned.verdict not in (Verdict.RECORDED, Verdict.ALREADY):
            report.referenced.append(digest)
            continue
        if before_delete is not None:
            before_delete(digest)
        if errors := artifacts.delete(digest):
            report.pending[digest] = errors
            continue
        control.collected(fence, run_id, digest)
        report.collected.append(digest)
    return report

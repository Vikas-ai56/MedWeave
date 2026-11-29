"""The ControlStore contract, written once for every backend.

A backend test module subclasses `ControlStoreContract` and provides a `backend` fixture with:

- `connect() -> ControlStore`: a new client connection (a hospital's handle) to the same state;
- `expire_leader()`: the live leader's lease lapses (in etcd: its lease is revoked behind its back).

Artifact evidence comes from fixtures: real three-region object verification is C4.
"""

import threading
from collections.abc import Callable
from dataclasses import replace
from typing import Any, Protocol

import pytest

from coordinator.control.fence import Fence, FenceCheck
from coordinator.control.records import (
    ArtifactManifest,
    AttemptRef,
    AttemptStatus,
    LeadershipHeld,
    NotEligible,
    Publication,
    StaleLeader,
    Verdict,
)
from coordinator.control.store import ControlStore
from coordinator.engine.manifest import (
    Assignment,
    Contribution,
    RunManifest,
    TensorSpec,
)
from coordinator.engine.staging import ABORTED, UNKNOWN, committed
from coordinator.engine.turn import RunSettings

HOSPITALS = ("hospital-a", "hospital-b", "hospital-c", "hospital-d")
WITNESS = "witness-w"
RUN = "run-c"
BUDGET = 4

MANIFEST = RunManifest(
    run_id=RUN,
    adapter="path_cnn_v1-group",
    adapter_version="1",
    dataset_id="pathmnist",
    partition_id="seed-0",
    shared_tensors=(TensorSpec("backbone.weight", (4, 4), "torch.float32"),),
    head_boundary=TensorSpec("head_output", (32, 14, 14), "torch.float32"),
    backbone_boundary=TensorSpec("backbone_output", (128, 7, 7), "torch.float32"),
    serialization_version=1,
    checkpoint_schema="institution-checkpoint-v1",
    sharing_policy="backbone",
    aggregation_policy="sync-backbone-fedavg",
    participants=HOSPITALS,
    settings=RunSettings("adamw", 1e-4, 0, 32, True, 0.2, 0.15, 0),
    model_seed=0,
)


class ContractBackend(Protocol):
    def connect(self) -> ControlStore: ...

    def expire_leader(self) -> None: ...


def artifact(name: str, regions: tuple[str, ...] = HOSPITALS[:3]) -> ArtifactManifest:
    return ArtifactManifest(f"sha256-{name}", f"artifacts/{name}.json", regions)


def assignment(fence: Fence, owner: str, base: int = 0, cursor: int = 0, attempt: int = 1, task: str | None = None, **changes: Any) -> Assignment:
    provider = HOSPITALS[(HOSPITALS.index(owner) + 1) % len(HOSPITALS)]
    fields = {
        "run_id": RUN, "manifest_id": MANIFEST.manifest_id, "task_id": task or f"v{base}-{owner}",
        "attempt": attempt, "round_number": base + 1, "owner_id": owner, "provider_id": provider,
        "base_version": str(base), "lease_epoch": fence.epoch, "work_budget": BUDGET,
        "sampler_cursor": cursor, "learning_rate": 1e-3,
    }  # fmt: skip
    return Assignment(**(fields | changes))


def contribution(assigned: Assignment, shared: str | None = None, steps: int = BUDGET) -> Contribution:
    return Contribution(assigned, shared or f"shared-{assigned.contribution_id}", f"private-{assigned.contribution_id}", steps, steps * 32)


def evidence(made: Contribution, regions: tuple[str, ...] = HOSPITALS[1:]) -> ArtifactManifest:
    return ArtifactManifest(made.shared_digest, f"updates/{made.contribution_id}.json", regions)


def publication(parent: int, used: list[Contribution], name: str | None = None, **changes: Any) -> Publication:
    fields = {
        "run_id": RUN, "parent_version": parent, "new_version": parent + 1,
        "accepted": tuple(sorted(AttemptRef(c.assignment.task_id, c.assignment.attempt) for c in used)),
        "consumed": tuple(c.contribution_id for c in used),
        "artifact": artifact(name or f"v{parent + 1}-" + "-".join(c.assignment.owner_id for c in used)),
        "cursors": tuple(sorted((c.assignment.owner_id, c.next_cursor) for c in used)),
    }  # fmt: skip
    return Publication(**(fields | changes))


def admitted(store: ControlStore, fence: Fence, owner: str, base: int = 0, cursor: int = 0) -> Contribution:
    """Assign and admit one contribution for `owner` from version `base`."""
    assigned = assignment(fence, owner, base=base, cursor=cursor)
    assert store.assign(fence, assigned).verdict is Verdict.RECORDED
    made = contribution(assigned)
    assert store.admit(fence, made, evidence(made)).verdict is Verdict.RECORDED
    return made


def unchanged(store: ControlStore, action: Callable[[], Any]) -> Any:
    """Run `action` and require the authoritative state, revision included, to be exactly as before."""
    before = store.snapshot()
    result = action()
    assert store.snapshot() == before
    return result


def stale(store: ControlStore, action: Callable[[], Any]) -> FenceCheck:
    def attempt():
        with pytest.raises(StaleLeader) as refused:
            action()
        return refused.value.check

    return unchanged(store, attempt)


class ControlStoreContract:
    @pytest.fixture
    def backend(self) -> ContractBackend:
        raise NotImplementedError("a backend test module provides `backend`")

    @pytest.fixture
    def store(self, backend) -> ControlStore:
        return backend.connect()

    @pytest.fixture
    def leader(self, store) -> Fence:
        return store.acquire_leadership("hospital-a")

    @pytest.fixture
    def opened(self, store, leader) -> Fence:
        assert store.open_run(leader, MANIFEST, artifact("v0")).verdict is Verdict.RECORDED
        return leader

    # leadership

    def test_only_hospitals_may_lead(self, store):
        with pytest.raises(NotEligible):
            unchanged(store, lambda: store.acquire_leadership(WITNESS))
        fence = store.acquire_leadership("hospital-b")
        assert (fence.holder_id, fence.epoch) == ("hospital-b", 1) and store.leader() == fence

    def test_a_second_candidate_cannot_lead_while_a_leader_holds(self, backend, store, leader):
        other = backend.connect()
        with pytest.raises(LeadershipHeld) as held:
            unchanged(store, lambda: other.acquire_leadership("hospital-b"))
        assert held.value.current == leader

    def test_each_new_leader_gets_a_higher_epoch_and_election_revision(self, backend, store, leader):
        store.resign(leader)
        second = backend.connect().acquire_leadership("hospital-b")
        backend.expire_leader()
        third = store.acquire_leadership("hospital-a")
        assert leader.epoch < second.epoch < third.epoch
        assert leader.election_revision < second.election_revision < third.election_revision
        assert len({leader.generation, second.generation, third.generation}) == 1

    # stale leaders

    def test_a_former_leader_that_stays_connected_cannot_change_anything(self, backend, store, opened):
        made = admitted(store, opened, "hospital-a")
        pending = contribution(assignment(opened, "hospital-b"))
        backend.expire_leader()
        new_store = backend.connect()
        successor = new_store.acquire_leadership("hospital-c")

        attempts = {
            "open_run": lambda: store.open_run(opened, replace(MANIFEST, run_id="run-other"), artifact("v0")),
            "assign": lambda: store.assign(opened, assignment(opened, "hospital-b")),
            "abort": lambda: store.abort(opened, RUN, AttemptRef(made.assignment.task_id, 1)),
            "admit": lambda: store.admit(opened, pending, evidence(pending)),
            "publish": lambda: store.publish(opened, publication(0, [made])),
            "resign": lambda: store.resign(opened),
        }
        assert {name: stale(store, action) for name, action in attempts.items()} == dict.fromkeys(attempts, FenceCheck.SUPERSEDED)

        assert new_store.abort(successor, RUN, AttemptRef(made.assignment.task_id, 1)).verdict is Verdict.RECORDED
        retried = assignment(successor, "hospital-a", attempt=2, task=made.assignment.task_id)
        assert new_store.assign(successor, retried).verdict is Verdict.RECORDED
        fresh = contribution(retried)
        assert new_store.admit(successor, fresh, evidence(fresh)).verdict is Verdict.RECORDED
        result = new_store.publish(successor, publication(0, [fresh]))
        assert result.verdict is Verdict.RECORDED and result.version.published_by == ("hospital-c", successor.epoch)
        assert store.head(RUN) == result.version  # the former leader still reads the authoritative history

    def test_no_live_leader_means_no_writes(self, backend, store, opened):
        backend.expire_leader()
        assert stale(store, lambda: store.assign(opened, assignment(opened, "hospital-a"))) is FenceCheck.NO_LEADER

    def test_a_fence_from_another_generation_is_refused(self, store, opened):
        foreign = replace(opened, generation=opened.generation + "-restored")
        assert stale(store, lambda: store.assign(foreign, assignment(opened, "hospital-a"))) is FenceCheck.WRONG_GENERATION

    def test_a_re_elected_hospital_cannot_reuse_its_old_fence(self, backend, store, opened):
        backend.expire_leader()
        again = store.acquire_leadership("hospital-a")
        assert again.holder_id == opened.holder_id and again.epoch > opened.epoch
        assert stale(store, lambda: store.assign(opened, assignment(opened, "hospital-a"))) is FenceCheck.SUPERSEDED
        assert store.assign(again, assignment(again, "hospital-a")).verdict is Verdict.RECORDED

    # the history starts once

    def test_a_run_opens_once_at_version_0_with_every_cursor_at_0(self, store, opened):
        genesis = store.head(RUN)
        assert (genesis.version, genesis.parent, genesis.artifact) == (0, None, artifact("v0"))
        assert {owner: store.cursor(RUN, owner) for owner in HOSPITALS} == dict.fromkeys(HOSPITALS, 0)
        again = unchanged(store, lambda: store.open_run(opened, MANIFEST, artifact("v0")))
        assert (again.verdict, again.version) == (Verdict.ALREADY, genesis)
        assert unchanged(store, lambda: store.open_run(opened, MANIFEST, artifact("other"))).verdict is Verdict.CONFLICT

    @pytest.mark.parametrize(
        ("manifest", "initial"),
        [
            (replace(MANIFEST, participants=(*HOSPITALS[:3], WITNESS)), artifact("v0")),
            (MANIFEST, artifact("v0", regions=HOSPITALS[:2])),
            (MANIFEST, artifact("v0", regions=(*HOSPITALS[:2], WITNESS))),
        ],
        ids=["witness-participant", "two-regions", "witness-region"],
    )
    def test_a_run_needs_hospital_participants_and_a_durable_initial_artifact(self, store, leader, manifest, initial):
        assert unchanged(store, lambda: store.open_run(leader, manifest, initial)).verdict is Verdict.REJECTED

    # assignment

    def test_an_assignment_is_recorded_once_and_a_conflicting_copy_changes_nothing(self, store, opened):
        assigned = assignment(opened, "hospital-a")
        assert store.assign(opened, assigned).attempt.status is AttemptStatus.OPEN
        again = unchanged(store, lambda: store.assign(opened, assigned))
        assert again.verdict is Verdict.ALREADY and again.attempt.assignment == assigned
        conflicting = replace(assigned, provider_id="hospital-c")
        assert unchanged(store, lambda: store.assign(opened, conflicting)).verdict is Verdict.CONFLICT

    @pytest.mark.parametrize(
        "changes",
        [{"lease_epoch": 99}, {"base": 1}, {"cursor": 8}, {"manifest_id": "other"}, {"attempt": 2}, {"provider_id": WITNESS}],
        ids=["old-epoch", "not-head", "cursor", "manifest", "skips-attempt", "witness-provider"],
    )
    def test_an_assignment_must_match_the_leader_head_cursor_and_run(self, store, opened, changes):
        assert unchanged(store, lambda: store.assign(opened, assignment(opened, "hospital-a", **changes))).verdict is Verdict.REJECTED

    def test_a_new_attempt_supersedes_the_old_one(self, store, opened):
        first = admitted(store, opened, "hospital-a")
        second = assignment(opened, "hospital-a", attempt=2, task=first.assignment.task_id)
        assert store.assign(opened, second).verdict is Verdict.RECORDED
        assert store.attempt(RUN, AttemptRef(first.assignment.task_id, 1)).status is AttemptStatus.SUPERSEDED
        assert store.outcome(first.contribution_id, "0") == ABORTED
        assert unchanged(store, lambda: store.publish(opened, publication(0, [first]))).verdict is Verdict.REJECTED
        late = replace(first.assignment, provider_id="hospital-c", attempt=1)
        assert unchanged(store, lambda: store.assign(opened, late)).verdict is Verdict.CONFLICT

    # admission

    def test_a_contribution_is_bound_to_its_authorized_attempt(self, store, opened):
        assigned = assignment(opened, "hospital-a")
        store.assign(opened, assigned)
        made = contribution(assigned)
        refusals = {
            "other-provider": contribution(replace(assigned, provider_id="hospital-c")),
            "other-cursor": contribution(replace(assigned, sampler_cursor=4)),
            "no-such-attempt": contribution(replace(assigned, attempt=2)),
            "no-such-task": contribution(replace(assigned, task_id="v0-unassigned")),
        }
        verdicts = {name: unchanged(store, lambda c=c: store.admit(opened, c, evidence(c))).verdict for name, c in refusals.items()}
        assert verdicts == {"other-provider": Verdict.CONFLICT, "other-cursor": Verdict.CONFLICT, "no-such-attempt": Verdict.UNKNOWN, "no-such-task": Verdict.UNKNOWN}
        result = store.admit(opened, made, evidence(made))
        assert result.verdict is Verdict.RECORDED and result.attempt.status is AttemptStatus.ADMITTED and result.outcome == UNKNOWN

    def test_an_identical_redelivery_recovers_the_recorded_outcome(self, store, opened):
        made = admitted(store, opened, "hospital-a")
        before = unchanged(store, lambda: store.admit(opened, made, evidence(made)))
        assert (before.verdict, before.outcome) == (Verdict.ALREADY, UNKNOWN)
        store.publish(opened, publication(0, [made]))
        after = unchanged(store, lambda: store.admit(opened, made, evidence(made)))
        assert (after.verdict, after.outcome) == (Verdict.ALREADY, committed(1))

    def test_conflicting_content_under_an_admitted_id_changes_nothing(self, store, opened):
        made = admitted(store, opened, "hospital-a")
        other = contribution(made.assignment, shared="shared-different")
        assert unchanged(store, lambda: store.admit(opened, other, evidence(other))).verdict is Verdict.CONFLICT
        shorter = contribution(made.assignment, steps=2)
        assert unchanged(store, lambda: store.admit(opened, shorter, evidence(shorter))).verdict is Verdict.CONFLICT

    def test_a_superseded_or_aborted_attempt_cannot_be_admitted(self, store, opened):
        first = assignment(opened, "hospital-a")
        store.assign(opened, first)
        store.assign(opened, replace(first, attempt=2))
        old = contribution(first)
        assert unchanged(store, lambda: store.admit(opened, old, evidence(old))).verdict is Verdict.SUPERSEDED
        aborted = assignment(opened, "hospital-b")
        store.assign(opened, aborted)
        assert store.abort(opened, RUN, AttemptRef(aborted.task_id, 1)).verdict is Verdict.RECORDED
        late = contribution(aborted)
        assert unchanged(store, lambda: store.admit(opened, late, evidence(late))).verdict is Verdict.SUPERSEDED

    @pytest.mark.parametrize(
        "regions_or_digest",
        [HOSPITALS[:2], (*HOSPITALS[:2], WITNESS), (*HOSPITALS[:2], HOSPITALS[0]), "wrong-digest"],
        ids=["two-regions", "witness-region", "repeated-region", "wrong-digest"],
    )
    def test_admission_needs_durable_evidence_for_the_shared_update(self, store, opened, regions_or_digest):
        assigned = assignment(opened, "hospital-a")
        store.assign(opened, assigned)
        made = contribution(assigned)
        proof = replace(evidence(made), digest="other") if regions_or_digest == "wrong-digest" else evidence(made, regions_or_digest)
        assert unchanged(store, lambda: store.admit(opened, made, proof)).verdict is Verdict.REJECTED

    def test_an_aborted_attempt_is_settled_as_aborted(self, store, opened):
        assigned = assignment(opened, "hospital-a")
        store.assign(opened, assigned)
        ref = AttemptRef(assigned.task_id, 1)
        assert store.abort(opened, RUN, ref).verdict is Verdict.RECORDED
        assert unchanged(store, lambda: store.abort(opened, RUN, ref)).verdict is Verdict.ALREADY
        assert store.outcome(assigned.contribution_id, "0") == ABORTED

    # publication: the decisive tests

    def test_a_publication_records_parent_version_attempts_contributions_artifact_and_cursors_together(self, store, opened):
        used = [admitted(store, opened, "hospital-a"), admitted(store, opened, "hospital-c")]
        request = publication(0, used)
        before = store.snapshot()["revision"]
        result = store.publish(opened, request)

        record = result.version
        assert result.verdict is Verdict.RECORDED and store.head(RUN) == record == store.version(RUN, 1)
        assert (record.version, record.parent, record.publication_id) == (1, 0, request.publication_id)
        assert record.accepted == request.accepted and record.consumed == request.consumed
        assert record.artifact == request.artifact and record.cursors == (("hospital-a", BUDGET), ("hospital-c", BUDGET))
        assert {owner: store.cursor(RUN, owner) for owner in HOSPITALS} == {"hospital-a": BUDGET, "hospital-b": 0, "hospital-c": BUDGET, "hospital-d": 0}
        for made in used:
            assert store.attempt(RUN, AttemptRef(made.assignment.task_id, 1)).status is AttemptStatus.COMMITTED
            assert store.outcome(made.contribution_id, "0") == committed(1)
        assert store.snapshot()["revision"] == before + 1  # one atomic write

    def test_two_publishers_racing_on_one_parent_produce_exactly_one_transition(self, backend, store, opened):
        for parent in range(5):
            used = [admitted(store, opened, owner, base=parent, cursor=store.cursor(RUN, owner)) for owner in ("hospital-a", "hospital-b")]
            cursors = {c.assignment.owner_id: c.assignment.sampler_cursor for c in used}
            requests = [publication(parent, [made]) for made in used]
            clients = [backend.connect(), backend.connect()]
            start, results = threading.Barrier(2), [None, None]

            def race(i, clients=clients, requests=requests, start=start, results=results):
                start.wait()
                results[i] = clients[i].publish(opened, requests[i])

            threads = [threading.Thread(target=race, args=(i,)) for i in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30)

            assert sorted(r.verdict for r in results) == sorted([Verdict.RECORDED, Verdict.PARENT_MOVED])
            winner = 0 if results[0].verdict is Verdict.RECORDED else 1
            lost = used[1 - winner]
            assert store.head(RUN) == results[winner].version and store.head(RUN).version == parent + 1
            assert results[1 - winner].version == results[winner].version  # the loser is told what won
            assert store.cursor(RUN, lost.assignment.owner_id) == cursors[lost.assignment.owner_id]  # advanced nothing
            assert store.outcome(lost.contribution_id, str(parent)) == ABORTED
        assert [store.version(RUN, v).parent for v in range(1, 6)] == [0, 1, 2, 3, 4]  # one linear history

    def test_a_retry_after_a_lost_acknowledgement_recovers_the_original_outcome(self, store, opened):
        made = admitted(store, opened, "hospital-a")
        request = publication(0, [made])
        store.publish(opened, request)  # committed; the acknowledgement is lost
        after_commit = store.snapshot()

        retry = store.publish(opened, request)
        assert retry.verdict is Verdict.ALREADY and retry.version == store.version(RUN, 1)
        assert store.snapshot() == after_commit  # no second version, no second cursor advance
        assert store.cursor(RUN, "hospital-a") == BUDGET and store.version(RUN, 2) is None

        later = admitted(store, opened, "hospital-b", base=1)
        store.publish(opened, publication(1, [later]))
        again = unchanged(store, lambda: store.publish(opened, request))
        assert (again.verdict, again.version.version) == (Verdict.ALREADY, 1)  # still found once the head moved on

    @pytest.mark.parametrize(
        "broken",
        [
            lambda used: publication(0, used, new_version=2),
            lambda used: publication(0, used, accepted=used and (AttemptRef("v0-hospital-d", 1),)),
            lambda used: publication(0, used, cursors=(("hospital-a", BUDGET + 1),)),
            lambda used: publication(0, used, cursors=(("hospital-a", BUDGET), ("hospital-b", BUDGET))),
            lambda used: publication(0, used, consumed=(*[c.contribution_id for c in used], f"{RUN}/v0-hospital-d/1")),
            lambda used: publication(0, used, artifact=artifact("v1", regions=HOSPITALS[:2])),
            lambda used: publication(0, [*used, used[0]]),
        ],
        ids=["skips-version", "accepted-mismatch", "cursor-value", "cursor-extra-owner", "unadmitted", "two-regions", "repeated"],
    )
    def test_an_invalid_publication_changes_nothing(self, store, opened, broken):
        used = [admitted(store, opened, "hospital-a")]
        assert unchanged(store, lambda: store.publish(opened, broken(used))).verdict is Verdict.REJECTED

    def test_one_owner_cannot_advance_twice_in_one_version(self, store, opened):
        first = admitted(store, opened, "hospital-a")
        extra = assignment(opened, "hospital-a", task="v0-hospital-a-extra")
        store.assign(opened, extra)
        second = contribution(extra)
        store.admit(opened, second, evidence(second))
        assert unchanged(store, lambda: store.publish(opened, publication(0, [first, second]))).verdict is Verdict.REJECTED

    def test_a_publication_on_a_moved_parent_changes_nothing(self, store, opened):
        made = admitted(store, opened, "hospital-a")
        store.publish(opened, publication(0, [made]))
        late = publication(0, [made], name="late")
        result = unchanged(store, lambda: store.publish(opened, late))
        assert (result.verdict, result.version.version) == (Verdict.PARENT_MOVED, 1)

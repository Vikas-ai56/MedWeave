"""Incompatible contributions (T5.4): a v2 window refuses v1 work before anything is admitted.

Two runs share every id but the manifest: one trains `path_cnn_v1-group`, the other `path_cnn_v2-group`.
Both presets cut at the same shapes, so the transport boundaries cannot tell them apart; the manifest id
and the shared-tensor schema can. Each refusal must leave the v2 run exactly as it was (nothing admitted
or replicated, no version, no cursor advance, no private checkpoint promoted), and the same window must
still publish the valid v2 cohort, equal to an independent v2 reference.
"""

from pathlib import Path

import pytest
from session_world import HOSPITALS, RUN, FakeClock, build_world, train_alone

from coordinator.control.memory import MemoryCluster
from coordinator.control.slots import MemorySlotLedger
from coordinator.engine.adapters import PATH_CNN_V1, PATH_CNN_V2
from coordinator.engine.fingerprint import fingerprint
from coordinator.policy.fedavg import WEIGHTING
from coordinator.policy.spec import SyncFedAvgPolicy
from coordinator.policy.window import Screen, WindowState
from coordinator.session.aggregation import SyncBackboneFedAvg
from coordinator.session.concurrent import round_assignments, run_concurrently
from coordinator.session.payload import read_backbone, read_update, update_bytes
from experiments.distributed.sync_backbone_avg import average_backbone_deltas
from split_learning.compute_peer import BackboneUpdate

BUDGET = 4
DEADLINE = 60.0


@pytest.fixture(scope="module")
def certs(tmp_path_factory, make_certs):
    return make_certs(tmp_path_factory.mktemp("certs"), *(arg for site in HOSPITALS for arg in ("--site", site)))


@pytest.fixture
def run_of(tmp_path, provisioned_data_dir, certs):
    made = []

    def make(adapter):
        control = MemoryCluster(frozenset(HOSPITALS), clock=FakeClock()).connect()
        policy = SyncFedAvgPolicy(WEIGHTING, 3, DEADLINE).key
        made.append(build_world(tmp_path / adapter.adapter_id, provisioned_data_dir, certs, control, 1, budget=BUDGET, policy=policy, adapter=adapter))
        return made[-1]

    yield make
    for world in made:
        world.close()


def convs(state: dict) -> int:
    return sum(tensor.dim() == 4 for tensor in state.values())


def train_round(world) -> dict:
    attempts = run_concurrently(world.driver, MemorySlotLedger(), round_assignments(world.driver, 1), ttl=120)
    assert [a.error for a in attempts] == [""] * 4 and all(a.completed for a in attempts)
    return {a.assignment.owner_id: a for a in attempts}


def backbone_at(world, version: int) -> dict:
    record = world.control.version(RUN, version)
    return read_backbone(world.artifacts.read(record.artifact.digest), RUN, version)


def files_under(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


class Unchanged:
    """The v2 run's control records, artifact regions and private checkpoints, captured before a refusal."""

    def __init__(self, world, root: Path) -> None:
        self.world, self.root = world, root
        self.snapshot, self.files = world.control.snapshot(), files_under(root / "regions")

    def check(self, attempts: dict) -> None:
        world = self.world
        assert world.control.snapshot() == self.snapshot
        assert files_under(self.root / "regions") == self.files  # no contribution replicated
        assert all(world.control.admitted(RUN, a.assignment.contribution_id) is None for a in attempts.values())
        assert world.control.head(RUN).version == 0 and world.control.version(RUN, 1) is None
        assert {h: world.control.cursor(RUN, h) for h in HOSPITALS} == dict.fromkeys(HOSPITALS, 0)
        settled = {h: world.hospitals[h].reconcile(world.control) for h in HOSPITALS}
        assert "promoted" not in {str(s) for by_id in settled.values() for s in by_id.values()}
        assert {h: world.hospitals[h].committed_fingerprint() for h in HOSPITALS} == dict.fromkeys(HOSPITALS)


def assert_matches_reference(world, attempts: dict, root: Path, data_dir: Path) -> None:
    """The window's publication equals T2.1's sample-weighted delta average of v2 attempts trained alone."""
    parent, published = backbone_at(world, 0), backbone_at(world, 1)
    alone = {o: train_alone(root, data_dir, attempts[o].assignment, parent, PATH_CNN_V2.config) for o in HOSPITALS}
    for owner, (private, update, _) in alone.items():
        assert private == attempts[owner].result.private_digest
        assert fingerprint(update.state_dict) == fingerprint(read_update(attempts[owner].payload, attempts[owner].assignment.contribution_id).state_dict)
    total = sum(summary.num_samples for _, _, summary in alone.values())
    reference = average_backbone_deltas(parent, {o: (update.state_dict, summary.num_samples / total) for o, (_, update, summary) in alone.items()})
    assert fingerprint(published) == fingerprint(reference)
    assert (convs(parent), convs(published)) == (4, 4)  # v2's Backbone, not v1's two convs


def valid_v2_window_still_publishes(world, aggregation, attempts: dict, root: Path, data_dir: Path) -> None:
    assert aggregation.window.state is WindowState.OPEN
    for owner in HOSPITALS:
        assert aggregation.offer(attempts[owner].assignment, attempts[owner].result, attempts[owner].payload).counted
    assert aggregation.outcome.state is WindowState.PUBLISHED and world.control.head(RUN).version == 1
    assert {h: world.control.cursor(RUN, h) for h in HOSPITALS} == dict.fromkeys(HOSPITALS, BUDGET)
    for h in HOSPITALS:
        world.hospitals[h].reconcile(world.control)
    assert {h: world.hospitals[h].committed_fingerprint() for h in HOSPITALS} == {h: attempts[h].result.private_digest for h in HOSPITALS}
    assert_matches_reference(world, attempts, root / "reference", data_dir)


def test_a_valid_v1_contribution_is_refused_by_a_v2_window(run_of, tmp_path, provisioned_data_dir):
    v1, v2 = run_of(PATH_CNN_V1), run_of(PATH_CNN_V2)
    assert v1.driver.manifest.manifest_id != v2.driver.manifest.manifest_id
    foreign, own = train_round(v1), train_round(v2)
    assert convs(read_update(foreign["inst-1"].payload, foreign["inst-1"].assignment.contribution_id).state_dict) == 2
    aggregation = SyncBackboneFedAvg.open(v2.driver, [own[o].assignment for o in HOSPITALS])
    before = Unchanged(v2, tmp_path / PATH_CNN_V2.adapter_id)

    for owner in HOSPITALS:  # same run, task and attempt ids as the v2 contributions; only the manifest differs
        attempt = foreign[owner]
        assert attempt.assignment.contribution_id == own[owner].assignment.contribution_id
        offered = aggregation.offer(attempt.assignment, attempt.result, attempt.payload)
        assert offered.verdict is Screen.REJECTED and "manifest" in offered.reason
        print("T5.4 v1 contribution:", owner, offered.verdict.value, offered.reason)
    before.check(own)

    valid_v2_window_still_publishes(v2, aggregation, own, tmp_path, provisioned_data_dir)


def test_a_v2_assignment_carrying_a_v1_backbone_is_refused_by_its_schema(run_of, tmp_path, provisioned_data_dir):
    v1, v2 = run_of(PATH_CNN_V1), run_of(PATH_CNN_V2)
    foreign, own = train_round(v1), train_round(v2)
    assert (PATH_CNN_V1.head_boundary, PATH_CNN_V1.backbone_boundary) == (PATH_CNN_V2.head_boundary, PATH_CNN_V2.backbone_boundary)
    aggregation = SyncBackboneFedAvg.open(v2.driver, [own[o].assignment for o in HOSPITALS])
    before = Unchanged(v2, tmp_path / PATH_CNN_V2.adapter_id)

    for owner in HOSPITALS:
        attempt = own[owner]
        v1_state = read_update(foreign[owner].payload, foreign[owner].assignment.contribution_id).state_dict
        payload = update_bytes(attempt.assignment.contribution_id, BackboneUpdate("0", v1_state, BUDGET))
        assert read_update(payload, attempt.assignment.contribution_id).base_version == attempt.assignment.base_version
        offered = aggregation.offer(attempt.assignment, attempt.result, payload)  # authorized, well formed, wrong preset
        assert offered.verdict is Screen.REJECTED and "schema" in offered.reason, offered
        print("T5.4 v1 Backbone in a v2 artifact:", owner, offered.verdict.value, offered.reason[:200])
    before.check(own)

    valid_v2_window_still_publishes(v2, aggregation, own, tmp_path, provisioned_data_dir)


def test_a_v2_hospital_refuses_to_train_or_provide_a_v1_assignment(run_of):
    v1, v2 = run_of(PATH_CNN_V1), run_of(PATH_CNN_V2)
    foreign = round_assignments(v1.driver, 1)[0]
    hospital = v2.hospitals[foreign.provider_id]
    with pytest.raises(ValueError, match="names manifest"):
        hospital.provide(foreign, v2.control.head(RUN).artifact)
    with pytest.raises(ValueError, match="names manifest"):
        v2.hospitals[foreign.owner_id].own(foreign, "127.0.0.1:1")
    assert v2.hospitals[foreign.owner_id].committed_fingerprint() is None

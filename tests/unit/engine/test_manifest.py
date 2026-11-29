"""Run manifest, assignment and contribution records and their identity rules."""

import json
from dataclasses import replace

import pytest

from coordinator.engine.manifest import (
    Assignment,
    Contribution,
    Delivery,
    RecordError,
    Relation,
    RunManifest,
    TensorSpec,
    relate,
    tensor_specs,
)
from coordinator.engine.turn import MODEL_CONFIG, RunSettings, TurnAssignment
from split_learning.backbone import build_backbone

OWNERS = ("inst-1", "inst-2", "inst-3", "inst-4")
SETTINGS = RunSettings("adamw", 1e-4, 0, 32, True, 0.2, 0.15, 0)


@pytest.fixture(scope="module")
def manifest() -> RunManifest:
    return RunManifest(
        run_id="run-7",
        adapter="path_cnn_v1-group",
        adapter_version="1",
        dataset_id="a8b06965200029087d5bd730944a56c1",
        partition_id="seed-0",
        shared_tensors=tensor_specs(build_backbone(MODEL_CONFIG).state_dict()),
        head_boundary=TensorSpec("head_output", MODEL_CONFIG.head_output_shape, "torch.float32"),
        backbone_boundary=TensorSpec("backbone_output", MODEL_CONFIG.backbone_output_shape, "torch.float32"),
        serialization_version=1,
        checkpoint_schema="institution-checkpoint-v1",
        sharing_policy="backbone",
        aggregation_policy="sync-backbone-fedavg",
        participants=OWNERS,
        settings=SETTINGS,
        model_seed=MODEL_CONFIG.seed,
    )


@pytest.fixture
def assignment(manifest) -> Assignment:
    return Assignment(
        run_id=manifest.run_id,
        manifest_id=manifest.manifest_id,
        task_id="r1-inst-1",
        attempt=1,
        round_number=1,
        owner_id="inst-1",
        provider_id="inst-2",
        base_version="5",
        lease_epoch=3,
        work_budget=10,
        sampler_cursor=0,
        learning_rate=1e-3,
    )


def contribution_for(assignment: Assignment, shared_digest: str = "shared-a") -> Contribution:
    return Contribution(assignment, shared_digest=shared_digest, private_digest="private-a", steps=10, samples=320)


# Identity rules


def test_a_resent_contribution_keeps_its_id_under_a_new_delivery_id(assignment):
    contribution = contribution_for(assignment)
    first = Delivery(contribution, sender_id="inst-2")
    retry = Delivery(contribution_for(assignment), sender_id="inst-2")  # rebuilt after the ack was lost

    assert first.delivery_id != retry.delivery_id
    assert first.contribution_id == retry.contribution_id == "run-7/r1-inst-1/1"
    assert relate(first, retry) is Relation.REDELIVERY


def test_owners_starting_from_the_same_base_make_distinct_contributions(assignment):
    deliveries = [
        Delivery(
            contribution_for(replace(assignment, task_id=f"r1-{owner}", owner_id=owner, provider_id=provider)),
            sender_id=provider,
        )
        for owner, provider in zip(OWNERS, OWNERS[1:] + OWNERS[:1])
    ]
    assert {delivery.contribution.assignment.base_version for delivery in deliveries} == {"5"}
    assert len({delivery.contribution_id for delivery in deliveries}) == 4
    assert all(relate(a, b) is Relation.DISTINCT for a in deliveries for b in deliveries if a is not b)


def test_a_reassigned_attempt_is_a_new_contribution_even_from_the_same_base(assignment):
    original = Delivery(contribution_for(assignment), sender_id="inst-2")
    reassigned = Delivery(contribution_for(replace(assignment, attempt=2, provider_id="inst-3")), sender_id="inst-3")
    assert reassigned.contribution_id == "run-7/r1-inst-1/2"
    assert relate(original, reassigned) is Relation.DISTINCT


def test_a_second_task_for_the_same_owner_and_base_is_a_new_contribution(assignment):
    first = Delivery(contribution_for(assignment), sender_id="inst-2")
    second = Delivery(contribution_for(replace(assignment, task_id="r1-inst-1-b")), sender_id="inst-2")
    assert relate(first, second) is Relation.DISTINCT


def test_the_same_task_names_in_another_run_are_distinct(assignment):
    other_run = replace(assignment, run_id="run-8")
    assert relate(Delivery(contribution_for(assignment), "inst-2"), Delivery(contribution_for(other_run), "inst-2")) \
        is Relation.DISTINCT


def test_same_id_with_a_different_update_is_a_conflict(assignment):
    first = Delivery(contribution_for(assignment, shared_digest="shared-a"), sender_id="inst-2")
    altered = Delivery(contribution_for(assignment, shared_digest="shared-b"), sender_id="inst-2")
    assert first.contribution_id == altered.contribution_id
    assert relate(first, altered) is Relation.CONFLICT


def test_same_id_under_a_different_assignment_is_a_conflict(assignment):
    claimed = replace(assignment, provider_id="inst-4", lease_epoch=2)  # same run/task/attempt, other terms
    assert relate(Delivery(contribution_for(assignment), "inst-2"), Delivery(contribution_for(claimed), "inst-4")) \
        is Relation.CONFLICT


def test_delivery_ids_never_decide_identity(assignment):
    shared_id = "same-delivery-id"
    a = Delivery(contribution_for(assignment), "inst-2", delivery_id=shared_id)
    b = Delivery(contribution_for(replace(assignment, attempt=2)), "inst-2", delivery_id=shared_id)
    assert relate(a, b) is Relation.DISTINCT


# Serialization


def json_round_trip(record):
    return type(record).from_dict(json.loads(json.dumps(record.to_dict())))


def test_delivery_round_trip_preserves_both_ids(assignment):
    delivery = Delivery(contribution_for(assignment), sender_id="inst-2")
    restored = json_round_trip(delivery)

    assert restored == delivery
    assert restored.delivery_id == delivery.delivery_id
    assert restored.contribution_id == delivery.contribution_id
    assert restored.contribution.content_digest == delivery.contribution.content_digest
    assert relate(delivery, restored) is Relation.REDELIVERY


def test_manifest_round_trip_keeps_its_content_address(manifest):
    restored = json_round_trip(manifest)
    assert restored == manifest
    assert restored.manifest_id == manifest.manifest_id


def test_manifest_id_changes_with_the_tensor_contract(manifest):
    first = manifest.shared_tensors[0]
    reshaped = replace(manifest, shared_tensors=(replace(first, shape=(1, *first.shape)), *manifest.shared_tensors[1:]))
    assert reshaped.manifest_id != manifest.manifest_id
    assert replace(manifest, aggregation_policy="sequential").manifest_id != manifest.manifest_id


def test_assignment_and_contribution_round_trip(assignment):
    assert json_round_trip(assignment) == assignment
    contribution = contribution_for(assignment)
    assert json_round_trip(contribution) == contribution


def test_reading_refuses_another_format_or_unknown_fields(assignment):
    data = assignment.to_dict()
    with pytest.raises(RecordError, match="format"):
        Assignment.from_dict({**data, "format": 2})
    with pytest.raises(RecordError, match="unknown \\['priority'\\]"):
        Assignment.from_dict({**data, "priority": 1})
    del data["lease_epoch"]
    with pytest.raises(RecordError, match="missing \\['lease_epoch'\\]"):
        Assignment.from_dict(data)


# Validation and the bridge to the engine handlers


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"attempt": 0}, "attempt"),
        ({"task_id": "r1/inst-1"}, "task_id"),
        ({"owner_id": ""}, "owner_id"),
        ({"work_budget": 0}, "work_budget"),
        ({"sampler_cursor": -1}, "sampler_cursor"),
        ({"lease_epoch": True}, "lease_epoch"),
        ({"base_version": ""}, "base_version"),
        ({"learning_rate": 0.0}, "learning_rate"),
    ],
)
def test_invalid_assignments_are_refused(assignment, change, message):
    with pytest.raises(RecordError, match=message):
        replace(assignment, **change)


def test_local_compute_is_allowed(assignment):
    assert replace(assignment, provider_id="inst-1").provider_id == "inst-1"


def test_manifest_refuses_repeated_participants(manifest):
    with pytest.raises(RecordError, match="repeat"):
        replace(manifest, participants=("inst-1", "inst-1"))


def test_assignment_drives_the_existing_turn_handlers(assignment):
    assert assignment.as_turn(timeout=30.0) == TurnAssignment(
        round_number=1,
        owner_id="inst-1",
        peer_id="inst-2",
        backbone_version="5",
        relay_url="",
        num_batches=10,
        timeout=30.0,
        learning_rate=1e-3,
        sampler_cursor=0,
        contribution_id="run-7/r1-inst-1/1",
    )

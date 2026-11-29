"""Typed records for a distributed run: what the run is, who does which work, and what came back.

- `RunManifest`: the contract every party trains under (adapter, data, tensor
  layout, checkpoint schema, sharing and aggregation policy, settings, seeds).
  Content-addressed: `manifest_id` is a fingerprint of its fields.
- `Assignment`: one attempt at one task. Task identity, attempt, owner,
  provider, base version, lease epoch, work budget and sampler cursor.
- `Contribution`: the result of one assignment: digests of the shared update
  and of the owner's staged private candidate, plus the work done.
- `Delivery`: one transmission of a contribution.

Identity rules:

- The logical contribution id is `run/task/attempt`, taken from the assignment
  (and the path the owner stages its private candidate under). Sending the same
  contribution again after a lost acknowledgement gives the same id.
- Every send gets a fresh `delivery_id`, so retries stay traceable without
  becoming new contributions.
- Distinct work never shares an id: owners training concurrently from the same
  Backbone version have different tasks, and a reassigned task is a new attempt.
- `content_digest` covers the whole contribution, assignment included. Two
  deliveries with the same contribution id and digest are the same contribution
  (`Relation.REDELIVERY`); the same id with a different digest is a conflict.

`to_dict` / `from_dict` give JSON-safe dictionaries tagged with `RECORD_FORMAT`.
"""

import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

from torch import Tensor

from coordinator.engine.fingerprint import fingerprint
from coordinator.engine.turn import RunSettings, TurnAssignment

RECORD_FORMAT = 1
ID_SEPARATOR = "/"


class RecordError(ValueError):
    """A record is invalid or cannot be read."""


class Relation(StrEnum):
    DISTINCT = "distinct"  # different logical contributions
    REDELIVERY = "redelivery"  # the same contribution sent again
    CONFLICT = "conflict"  # the same contribution id with different contents


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TensorSpec":
        return cls(str(data["name"]), tuple(int(size) for size in data["shape"]), str(data["dtype"]))


def tensor_specs(state_dict: Mapping[str, Tensor]) -> tuple[TensorSpec, ...]:
    """Name, shape and dtype of every tensor, in state-dict order."""
    return tuple(TensorSpec(name, tuple(tensor.shape), str(tensor.dtype)) for name, tensor in state_dict.items())


@dataclass(frozen=True)
class RunManifest:
    run_id: str
    adapter: str
    adapter_version: str
    dataset_id: str
    partition_id: str
    shared_tensors: tuple[TensorSpec, ...]  # the Backbone, as exchanged and committed
    head_boundary: TensorSpec  # one sample's Head output: sent on Forward, its gradient returned on Backward
    backbone_boundary: TensorSpec  # one sample's Backbone output: returned on Forward, its gradient sent on Backward
    serialization_version: int  # tensor payload encoding
    checkpoint_schema: str  # layout of the private institution checkpoint
    sharing_policy: str  # which parts leave the institution, e.g. "backbone"
    aggregation_policy: str  # e.g. "sequential" or "sync-backbone-fedavg"
    participants: tuple[str, ...]
    settings: RunSettings
    model_seed: int  # with settings.partition_seed and settings.noise_seed, all seed inputs

    def __post_init__(self) -> None:
        _check_id("run_id", self.run_id)
        if not self.participants:
            raise RecordError("a run needs at least one participant")
        for participant in self.participants:
            _check_id("participant", participant)
        if len(set(self.participants)) != len(self.participants):
            raise RecordError(f"participants repeat: {list(self.participants)}")

    @property
    def manifest_id(self) -> str:
        return fingerprint(asdict(self))

    def to_dict(self) -> dict[str, Any]:
        return {"format": RECORD_FORMAT, **asdict(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RunManifest":
        fields = _read(data, cls)
        fields["shared_tensors"] = tuple(TensorSpec.from_dict(spec) for spec in fields["shared_tensors"])
        for name in ("head_boundary", "backbone_boundary"):
            fields[name] = TensorSpec.from_dict(fields[name])
        fields["participants"] = tuple(fields["participants"])
        fields["settings"] = RunSettings(**fields["settings"])
        return cls(**fields)


@dataclass(frozen=True)
class Assignment:
    """One attempt at one task. A reassigned task gets the next attempt number."""

    run_id: str
    manifest_id: str
    task_id: str
    attempt: int
    round_number: int
    owner_id: str
    provider_id: str  # may equal owner_id when the owner computes locally
    base_version: str
    lease_epoch: int
    work_budget: int  # batches
    sampler_cursor: int  # first batch position in the owner's stream (institution_data.batches)
    learning_rate: float

    def __post_init__(self) -> None:
        for name in ("run_id", "task_id", "owner_id", "provider_id"):
            _check_id(name, getattr(self, name))
        for name in ("manifest_id", "base_version"):
            if not getattr(self, name):
                raise RecordError(f"{name} must not be empty")
        _check_at_least("attempt", self.attempt, 1)
        _check_at_least("round_number", self.round_number, 1)
        _check_at_least("lease_epoch", self.lease_epoch, 0)
        _check_at_least("work_budget", self.work_budget, 1)
        _check_at_least("sampler_cursor", self.sampler_cursor, 0)
        if not self.learning_rate > 0:
            raise RecordError(f"learning_rate must be positive, got {self.learning_rate}")

    @property
    def contribution_id(self) -> str:
        return ID_SEPARATOR.join((self.run_id, self.task_id, str(self.attempt)))

    def as_turn(self, timeout: float, relay_url: str = "") -> TurnAssignment:
        """The engine handlers' view of this assignment."""
        return TurnAssignment(
            round_number=self.round_number,
            owner_id=self.owner_id,
            peer_id=self.provider_id,
            backbone_version=self.base_version,
            relay_url=relay_url,
            num_batches=self.work_budget,
            timeout=timeout,
            learning_rate=self.learning_rate,
            sampler_cursor=self.sampler_cursor,
            contribution_id=self.contribution_id,
        )

    def to_dict(self) -> dict[str, Any]:
        return {"format": RECORD_FORMAT, **asdict(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Assignment":
        return cls(**_read(data, cls))


@dataclass(frozen=True)
class Contribution:
    """What one assignment produced. Tensors stay out: only digests and work counts."""

    assignment: Assignment
    shared_digest: str  # the provider's Backbone update
    private_digest: str  # the owner's staged Head/Tail candidate, which stays in its region
    steps: int
    samples: int

    def __post_init__(self) -> None:
        for name in ("shared_digest", "private_digest"):
            if not getattr(self, name):
                raise RecordError(f"{name} must not be empty")
        _check_at_least("steps", self.steps, 0)
        _check_at_least("samples", self.samples, 0)

    @property
    def contribution_id(self) -> str:
        return self.assignment.contribution_id

    @property
    def content_digest(self) -> str:
        return fingerprint(asdict(self))

    @property
    def next_cursor(self) -> int:
        """The owner's cursor once this contribution is committed: one batch per step."""
        return self.assignment.sampler_cursor + self.steps

    def to_dict(self) -> dict[str, Any]:
        return {"format": RECORD_FORMAT, **asdict(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Contribution":
        fields = _read(data, cls)
        fields["assignment"] = Assignment.from_dict({"format": RECORD_FORMAT, **fields["assignment"]})
        return cls(**fields)


@dataclass(frozen=True)
class Delivery:
    """One transmission of a contribution; a retry is a new delivery of the same contribution."""

    contribution: Contribution
    sender_id: str
    delivery_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def __post_init__(self) -> None:
        _check_id("sender_id", self.sender_id)
        if not self.delivery_id:
            raise RecordError("delivery_id must not be empty")

    @property
    def contribution_id(self) -> str:
        return self.contribution.contribution_id

    def to_dict(self) -> dict[str, Any]:
        return {"format": RECORD_FORMAT, **asdict(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Delivery":
        fields = _read(data, cls)
        fields["contribution"] = Contribution.from_dict({"format": RECORD_FORMAT, **fields["contribution"]})
        return cls(**fields)


def relate(first: Delivery, second: Delivery) -> Relation:
    """How two deliveries relate under the identity rules; delivery ids never decide it."""
    if first.contribution_id != second.contribution_id:
        return Relation.DISTINCT
    if first.contribution.content_digest == second.contribution.content_digest:
        return Relation.REDELIVERY
    return Relation.CONFLICT


def _read(data: Mapping[str, Any], record: type) -> dict[str, Any]:
    """Check the format tag and the exact field names, and return the fields."""
    if data.get("format") != RECORD_FORMAT:
        raise RecordError(f"{record.__name__} format {data.get('format')!r} is not {RECORD_FORMAT}")
    fields = {key: value for key, value in data.items() if key != "format"}
    expected = set(record.__dataclass_fields__)
    if set(fields) != expected:
        missing, unknown = sorted(expected - set(fields)), sorted(set(fields) - expected)
        raise RecordError(f"{record.__name__} fields do not match: missing {missing}, unknown {unknown}")
    return fields


def _check_id(name: str, value: object) -> None:
    if not isinstance(value, str) or not value or ID_SEPARATOR in value:
        raise RecordError(f"{name} must be a non-empty string without {ID_SEPARATOR!r}, got {value!r}")


def _check_at_least(name: str, value: int, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise RecordError(f"{name} must be an integer >= {minimum}, got {value!r}")

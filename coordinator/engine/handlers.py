"""The three things an institution is asked to do, as plain functions.

- `compute_as_peer`: run the shared Backbone for another institution's turn and
  return the update.
- `train_as_owner`: train on the local shard through the remote Backbone; Head
  and Tail stay here and are staged under the turn's contribution id
  (`coordinator.engine.staging`), leaving the committed checkpoint untouched.
- `settle_contribution`: promote or discard a staged contribution once its
  outcome is known; `pending_contributions` lists what is still staged.
- `evaluate_held_out`: score the local Head and Tail with a given Backbone on a
  public split; only metrics come back.

Inputs are plain values and a `Transport` for the per-batch messages; the caller
decides how requests arrive and how results are sent back.

The owner's shard is opened lazily, on the first batch inside `run_owner_turn`,
so a data error goes through the turn's failure path and the compute peer is
told to stop at once instead of waiting for its timeout.

As data owner an institution perturbs the Head activations with
`privacy.GaussianActivationNoise` before they are sent. With `augment` its
batches get random flips, 90° rotations and colour jitter, seeded per
institution and round. Both roles build their optimizers at the turn's learning
rate; for the owner the rate is applied after the checkpoint is loaded, because
loading optimizer state restores the previous turn's rate.
"""

from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

from torch import Tensor

from coordinator.engine.randomness import BATCH_V2, augment_by_position, batch_generator
from coordinator.engine.staging import (
    InstitutionCheckpoints,
    Outcome,
    Pending,
    Settlement,
)
from coordinator.engine.turn import (
    DEFAULT_LEARNING_RATE,
    MODEL_CONFIG,
    EvaluationRequest,
    RunSettings,
    TurnAssignment,
)
from coordinator.flower_app.roles import Batch, Transport, run_owner_turn, run_peer_turn
from institution_data import (
    evaluation_loader,
    open_evaluation,
    open_institution_training,
    training_loader_at,
)
from institution_data.augment import Augment, augmented_batches
from privacy import GaussianActivationNoise, derive_seed
from split_learning.checkpoint import load_institution_checkpoint
from split_learning.compute_peer import BackboneUpdate, ComputePeer
from split_learning.config import SplitModelConfig, set_learning_rate
from split_learning.institution import Institution
from split_learning.training import Summary, evaluate


@dataclass(frozen=True)
class Site:
    """One institution's identity and the local directories it reads and writes."""

    institution_id: str
    state_dir: Path
    data_dir: Path

    @property
    def checkpoint(self) -> Path:
        """Where this institution keeps its private Head and Tail."""
        return self.state_dir / "institutions" / f"{self.institution_id}.pt"


@dataclass(frozen=True)
class OwnerReport:
    """What the data owner reports after its turn: metrics only, no tensors."""

    loss: float
    accuracy: float
    num_batches: int
    num_samples: int
    noise_std: float
    activation_change_pct: float

    def as_metrics(self) -> dict[str, float]:
        return asdict(self)


def compute_as_peer(
    site: Site,
    turn: TurnAssignment,
    backbone: Mapping[str, Tensor],
    settings: RunSettings,
    transport: Transport,
) -> BackboneUpdate:
    if turn.peer_id != site.institution_id:
        raise ValueError(f"{site.institution_id} received a compute-peer message meant for {turn.peer_id}")
    peer = ComputePeer(MODEL_CONFIG, settings.optimizer_at(turn.learning_rate))
    peer.load_backbone(backbone, turn.backbone_version)
    return run_peer_turn(peer, transport, site.institution_id, turn.timeout)


def train_as_owner(site: Site, turn: TurnAssignment, settings: RunSettings, transport: Transport) -> OwnerReport:
    me = site.institution_id
    if turn.owner_id != me:
        raise ValueError(f"{me} received a data-owner message meant for {turn.owner_id}")

    institution = load_institution(site, settings, turn.learning_rate)
    noise = GaussianActivationNoise(settings.noise_std, derive_seed(settings.noise_seed, me, turn.round_number))
    summary = run_owner_turn(
        institution,
        owner_batches(site, settings, turn, institution),
        transport,
        turn.peer_id,
        turn.backbone_version,
        turn.timeout,
        perturb=noise,
    )

    InstitutionCheckpoints(site).stage(turn.staging_id, turn.backbone_version, institution)
    return OwnerReport(
        loss=summary.loss,
        accuracy=summary.accuracy,
        num_batches=summary.num_batches,
        num_samples=summary.num_samples,
        noise_std=noise.noise_std,
        activation_change_pct=noise.summary().relative_change_pct,
    )


def settle_contribution(site: Site, contribution_id: str, outcome: Outcome) -> Settlement:
    return InstitutionCheckpoints(site).settle(contribution_id, outcome)


def pending_contributions(site: Site) -> list[Pending]:
    """The contributions this institution has staged and not yet settled."""
    return InstitutionCheckpoints(site).pending()


def evaluate_held_out(
    site: Site, request: EvaluationRequest, backbone: Mapping[str, Tensor], settings: RunSettings
) -> Summary:
    institution = load_institution(site, settings, DEFAULT_LEARNING_RATE)  # evaluation never steps
    peer = ComputePeer(MODEL_CONFIG)
    peer.load_backbone(backbone, request.backbone_version)
    held_out = open_evaluation(site.data_dir, request.split)
    return evaluate(institution, peer, evaluation_loader(held_out, request.batch_size))


def load_institution(site: Site, settings: RunSettings, learning_rate: float, model: SplitModelConfig = MODEL_CONFIG) -> Institution:
    """The institution's Head and Tail from its committed checkpoint, or fresh ones before its first commit.

    `model` is the run's preset (`adapters.adapter_of`); a checkpoint of another preset does not load.
    """
    institution = Institution(site.institution_id, model, settings.optimizer_at(learning_rate))
    if site.checkpoint.exists():
        load_institution_checkpoint(site.checkpoint, institution)
        for optimizer in (institution.head_optimizer, institution.tail_optimizer):
            set_learning_rate(optimizer, learning_rate)
    return institution


def turn_batches(site: Site, settings: RunSettings, turn: TurnAssignment) -> Iterator[Batch]:
    """The owner's training batches for this turn, augmented under the run's randomness policy."""
    me = site.institution_id
    local_data = open_institution_training(site.data_dir, settings.partition_seed, me)
    loader_rng = None  # round-v1 keeps its legacy process-wide draw, so the Flower stream is unchanged
    if settings.randomness == BATCH_V2:
        loader_rng = batch_generator("loader", settings.partition_seed, me, turn.first_batch)
    batches = training_loader_at(
        local_data, settings.batch_size, settings.partition_seed, turn.first_batch, turn.num_batches, loader_rng
    )
    if settings.augment:
        augment = Augment(settings.augment_jitter)
        if settings.randomness == BATCH_V2:
            batches = augment_by_position(batches, augment, settings.partition_seed, me, turn.first_batch)
        else:
            batches = augmented_batches(
                batches, augment, derive_seed(settings.partition_seed, "augment", me, turn.round_number)
            )
    yield from batches


def owner_batches(
    site: Site, settings: RunSettings, turn: TurnAssignment, institution: Institution
) -> Iterator[Batch]:
    """`turn_batches`, with each batch's dropout generator set just before the batch is trained (batch-v2)."""
    for position, batch in enumerate(turn_batches(site, settings, turn), start=turn.first_batch):
        if settings.randomness == BATCH_V2:
            generator = batch_generator("dropout", settings.partition_seed, site.institution_id, position)
            institution.use_dropout_generator(generator)
        yield batch

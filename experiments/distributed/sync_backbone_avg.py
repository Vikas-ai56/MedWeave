"""T2.1: sequential Backbone handoff vs same-base synchronous Backbone averaging, paired by seed, in process.

Both arms run the production training code (`coordinator.engine.handlers.owner_batches`, `train_batches`,
Gaussian activation noise as in `train_as_owner`) with `randomness-policy = batch-v2`, the same model, the
same partitions and sample order, and the same per-owner work: every owner trains `batches_per_turn`
batches per round, one turn per round, at the learning rate its turn has in the production cosine
schedule (turn index = position in `build_schedule`). Only the Backbone flow differs:

- sequential: the ring order of the Flower session; each turn starts from the Backbone the previous turn
  produced (one new version per turn).
- averaging: every owner in round r starts from the same base Backbone; after all owners are done the new
  Backbone is `base + sum_i w_i (theta_i - base)` with `w_i` = owner i's samples / all samples, reduced in
  sorted owner order (one new version per round).

In both arms each turn's compute peer starts a fresh Backbone optimizer (`ComputePeer.load_backbone`) and
its optimizer state is discarded after the turn; there is no server optimizer. Every owner keeps its own
Head, Tail and their optimizers; they are never averaged. Owners run one after another in one process, so
the averaging arm is not executed concurrently and its wall time is not a speedup measurement.

Seed `s` sets the model initialisation (`SplitModelConfig.seed`), the partition, the sample order, the
batch-v2 augmentation and dropout (partition seed) and the activation noise (noise seed).

    python -m experiments.distributed.sync_backbone_avg --data-dir .medweave_local/t21-data --seeds 0 1 2
    python -m experiments.distributed.sync_backbone_avg --preflight ...   # short pairing check, incl. noise

Writes `<out>/seed<s>_<arm>.json` per run and `<out>/summary.json`, and prints the paired results.
"""

import argparse
import hashlib
import json
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from torch import Tensor

from coordinator.engine.fingerprint import fingerprint, institution_state
from coordinator.engine.handlers import Site, owner_batches
from coordinator.engine.randomness import BATCH_V2
from coordinator.engine.turn import MODEL_CONFIG, RunSettings, TurnAssignment
from coordinator.scheduling.schedule import build_schedule
from institution_data import (
    DEFAULT_INSTITUTION_IDS,
    evaluation_loader,
    open_evaluation,
    open_institution_training,
)
from privacy import GaussianActivationNoise, derive_seed
from split_learning.backbone import build_backbone
from split_learning.compute_peer import ComputePeer
from split_learning.config import SplitModelConfig, set_learning_rate
from split_learning.institution import Institution
from split_learning.schedule import LRSchedule
from split_learning.training import evaluate, train_batches

ARMS = ("sequential", "averaging")
StateDict = dict[str, Tensor]


@dataclass(frozen=True)
class Config:
    """One paired run. The defaults are the Flower session's recipe (coordinator/flower_app/pyproject.toml)."""

    seed: int
    rounds: int = 3
    batches_per_turn: int = 351
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    lr_schedule: str = "cosine"
    lr_warmup: float = 0.05
    augment: bool = True
    augment_jitter: float = 0.2
    noise_std: float = 0.15
    evaluation_split: str = "val"
    evaluation_batch_size: int = 256
    institutions: tuple[str, ...] = DEFAULT_INSTITUTION_IDS

    def settings(self) -> RunSettings:
        return RunSettings(
            optimizer="adamw",
            weight_decay=self.weight_decay,
            partition_seed=self.seed,
            batch_size=self.batch_size,
            augment=self.augment,
            augment_jitter=self.augment_jitter,
            noise_std=self.noise_std,
            noise_seed=self.seed,
            randomness=BATCH_V2,
        )

    def model(self) -> SplitModelConfig:
        return replace(MODEL_CONFIG, seed=self.seed)


@dataclass
class Record:
    """What one arm did, for the pairing checks and the results."""

    arm: str
    config: dict
    start: dict[str, str] = field(default_factory=dict)  # fingerprints before any training
    partitions: dict[str, str] = field(default_factory=dict)  # sha256 of each owner's shard
    inputs: dict[str, str] = field(default_factory=dict)  # per owner: digest of every (position, batch) trained
    noise: dict[str, str] = field(default_factory=dict)  # per owner: digest of the noise generator state per draw
    learning_rates: dict[str, list[float]] = field(default_factory=dict)
    steps: dict[str, dict[str, int]] = field(default_factory=dict)  # optimizer step counts at the end
    examples: dict[str, int] = field(default_factory=dict)
    bases: list[dict[str, str]] = field(default_factory=list)  # per round: owner -> base Backbone fingerprint
    weights: list[dict[str, float]] = field(default_factory=list)
    private_retained: bool = True
    versions: int = 0
    evaluations: list[dict[str, float]] = field(default_factory=list)  # per round: owner -> val accuracy
    final_backbone: str = ""
    seconds: float = 0.0


class RecordedNoise(GaussianActivationNoise):
    """The production noise, also recording the generator state before each draw (the draw is a function of it)."""

    def __init__(self, noise_std: float, seed: int, digest: "hashlib._Hash") -> None:
        super().__init__(noise_std, seed)
        self._digest = digest

    def __call__(self, activations: Tensor) -> Tensor:
        self._digest.update(self._generator.get_state().numpy().tobytes() + repr(tuple(activations.shape)).encode())
        return super().__call__(activations)


def average_backbone_deltas(base: Mapping[str, Tensor], updates: Mapping[str, tuple[StateDict, float]]) -> StateDict:
    """`base + sum_i w_i (theta_i - base)` over the Backbone only, in sorted owner order, accumulated in float64."""
    total = sum(weight for _, weight in updates.values())
    if not updates or abs(total - 1.0) > 1e-9:
        raise ValueError(f"weights must sum to 1, got {total}")
    merged = {}
    for key, base_tensor in base.items():
        if any(state.keys() != base.keys() for state, _ in updates.values()):
            raise ValueError("an update does not match the Backbone's tensors")
        accumulated = base_tensor.double().clone()
        for owner in sorted(updates):
            state, weight = updates[owner]
            accumulated += weight * (state[key].double() - base_tensor.double())
        merged[key] = accumulated.to(base_tensor.dtype)
    return merged


def run_arm(arm: str, config: Config, data_dir: Path) -> Record:
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    started = time.perf_counter()
    model, settings, owners = config.model(), config.settings(), config.institutions
    record = Record(arm, asdict(config))
    factory = settings.optimizer_at(config.learning_rate)
    institutions = {owner: Institution(owner, model, factory) for owner in owners}
    backbone = clone(build_backbone(model).state_dict())
    record.start = {"backbone": fingerprint(backbone)} | {o: fingerprint(institution_state(i)) for o, i in institutions.items()}
    for owner in owners:
        shard = open_institution_training(data_dir, config.seed, owner).split
        record.partitions[owner] = hashlib.sha256(shard.images.tobytes() + shard.labels.tobytes()).hexdigest()

    schedule = build_schedule(owners, config.rounds)
    lr = LRSchedule(config.lr_schedule, len(schedule), config.lr_warmup)
    rates = {(turn.round_number, turn.data_owner_id): config.learning_rate * lr.factor(index) for index, turn in enumerate(schedule)}
    input_digests = {owner: hashlib.sha256() for owner in owners}
    noise_digests = {owner: hashlib.sha256() for owner in owners}
    last_private = {owner: record.start[owner] for owner in owners}

    def train(owner: str, peer_id: str, round_number: int, start: StateDict, version: int) -> tuple[StateDict, int]:
        institution = institutions[owner]
        if fingerprint(institution_state(institution)) != last_private[owner]:
            record.private_retained = False  # something other than this owner's own turn changed its state
        rate = rates[(round_number, owner)]
        for optimizer in (institution.head_optimizer, institution.tail_optimizer):
            set_learning_rate(optimizer, rate)
        record.learning_rates.setdefault(owner, []).append(rate)
        peer = ComputePeer(model, settings.optimizer_at(rate))
        peer.load_backbone(start, str(version))
        turn = TurnAssignment(
            round_number, owner, peer_id, str(version), "", config.batches_per_turn, 0.0,
            learning_rate=rate, sampler_cursor=(round_number - 1) * config.batches_per_turn,
        )
        site = Site(owner, data_dir, data_dir)
        noise = RecordedNoise(settings.noise_std, derive_seed(settings.noise_seed, owner, round_number), noise_digests[owner])
        batches = list_with_digest(owner_batches(site, settings, turn, institution), turn.first_batch, input_digests[owner])
        summary = train_batches(institution, peer, batches, perturb=noise)
        last_private[owner] = fingerprint(institution_state(institution))
        return clone(peer.backbone.state_dict()), summary.num_samples

    version = 0
    for round_number in range(1, config.rounds + 1):
        round_turns = [turn for turn in schedule if turn.round_number == round_number]
        if arm == "sequential":
            for turn in round_turns:
                backbone, samples = train(turn.data_owner_id, turn.compute_peer_id, round_number, backbone, version)
                record.examples[turn.data_owner_id] = record.examples.get(turn.data_owner_id, 0) + samples
                version += 1
        else:
            base, updates = backbone, {}
            record.bases.append({turn.data_owner_id: fingerprint(base) for turn in round_turns})
            for turn in round_turns:
                state, samples = train(turn.data_owner_id, turn.compute_peer_id, round_number, base, version)
                updates[turn.data_owner_id] = (state, samples)
                record.examples[turn.data_owner_id] = record.examples.get(turn.data_owner_id, 0) + samples
            total = sum(samples for _, samples in updates.values())
            weights = {owner: samples / total for owner, (_, samples) in updates.items()}
            private_before = {o: fingerprint(institution_state(i)) for o, i in institutions.items()}
            backbone = average_backbone_deltas(base, {o: (state, weights[o]) for o, (state, _) in updates.items()})
            if private_before != {o: fingerprint(institution_state(i)) for o, i in institutions.items()}:
                record.private_retained = False  # averaging must touch the Backbone only
            record.weights.append(weights)
            version += 1
        record.evaluations.append(evaluate_owners(institutions, model, backbone, version, config, data_dir))

    record.inputs = {owner: digest.hexdigest() for owner, digest in input_digests.items()}
    record.noise = {owner: digest.hexdigest() for owner, digest in noise_digests.items()}
    record.steps = {owner: optimizer_steps(institution) for owner, institution in institutions.items()}
    record.versions = version
    record.final_backbone = fingerprint(backbone)
    record.seconds = time.perf_counter() - started
    return record


def list_with_digest(batches, first_position: int, digest: "hashlib._Hash"):
    """Pass batches through, adding each one's position and exact tensors to `digest`."""
    for position, (images, labels) in enumerate(batches, start=first_position):
        digest.update(str(position).encode() + images.numpy().tobytes() + labels.numpy().tobytes())
        yield images, labels


def evaluate_owners(institutions, model, backbone, version, config, data_dir) -> dict[str, float]:
    held_out = open_evaluation(data_dir, config.evaluation_split)
    peer = ComputePeer(model)
    peer.load_backbone(backbone, str(version))
    return {
        owner: evaluate(institution, peer, evaluation_loader(held_out, config.evaluation_batch_size)).accuracy
        for owner, institution in institutions.items()
    }


def optimizer_steps(institution: Institution) -> dict[str, int]:
    def steps(optimizer) -> int:
        counts = {int(state["step"]) for state in optimizer.state.values()}
        return counts.pop() if len(counts) == 1 else -1

    return {"head": steps(institution.head_optimizer), "tail": steps(institution.tail_optimizer)}


def clone(state: Mapping[str, Tensor]) -> StateDict:
    return {key: tensor.detach().clone() for key, tensor in state.items()}


PAIRED_FIELDS = ("start", "partitions", "inputs", "noise", "learning_rates", "steps", "examples")


def pairing_problems(sequential: Record, averaging: Record) -> list[str]:
    """Everything that must be identical between the arms of one seed, plus the averaging arm's own rules."""
    problems = [f"{name} differs" for name in PAIRED_FIELDS if getattr(sequential, name) != getattr(averaging, name)]
    for round_number, bases in enumerate(averaging.bases, start=1):
        if len(set(bases.values())) != 1:
            problems.append(f"round {round_number}: owners started from different Backbones")
    if not averaging.private_retained or not sequential.private_retained:
        problems.append("a private Head/Tail changed outside its owner's turn")
    expected_steps = averaging.config["rounds"] * averaging.config["batches_per_turn"]
    if any(count != {"head": expected_steps, "tail": expected_steps} for count in averaging.steps.values()):
        problems.append(f"optimizer steps are not {expected_steps} per owner")
    return problems


def paired_summary(records: Mapping[int, Mapping[str, Record]]) -> dict:
    """Per seed and hospital: final accuracy of each arm and averaging - sequential in percentage points."""
    seeds = {}
    for seed, arms in sorted(records.items()):
        sequential, averaging = arms["sequential"].evaluations[-1], arms["averaging"].evaluations[-1]
        hospitals = {
            owner: {
                "sequential": sequential[owner],
                "averaging": averaging[owner],
                "difference_pp": 100 * (averaging[owner] - sequential[owner]),
            }
            for owner in sorted(sequential)
        }
        macro_sequential = statistics.fmean(sequential.values())
        macro_averaging = statistics.fmean(averaging.values())
        seeds[seed] = {
            "hospitals": hospitals,
            "macro_sequential": macro_sequential,
            "macro_averaging": macro_averaging,
            "macro_difference_pp": 100 * (macro_averaging - macro_sequential),
            "worst_site_difference_pp": min(h["difference_pp"] for h in hospitals.values()),
            "pairing_problems": pairing_problems(arms["sequential"], arms["averaging"]),
        }
    differences = [seed["macro_difference_pp"] for seed in seeds.values()]
    return {
        "seeds": seeds,
        "macro_difference_pp": {
            "mean": statistics.fmean(differences),
            "stdev": statistics.stdev(differences) if len(differences) > 1 else 0.0,
            "min": min(differences),
            "max": max(differences),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=Path, default=Path("experiments/results/sync_backbone_avg"))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--batches-per-turn", type=int, default=351)
    parser.add_argument("--noise-std", type=float, default=0.15)
    parser.add_argument("--preflight", action="store_true", help="2 rounds x 3 batches: check the pairing only")
    args = parser.parse_args(argv)
    if args.preflight:
        args.rounds, args.batches_per_turn = 2, 3

    args.out.mkdir(parents=True, exist_ok=True)
    records: dict[int, dict[str, Record]] = {}
    for seed in args.seeds:
        config = Config(seed, rounds=args.rounds, batches_per_turn=args.batches_per_turn, noise_std=args.noise_std)
        records[seed] = {}
        for arm in ARMS:
            record = run_arm(arm, config, args.data_dir)
            records[seed][arm] = record
            if not args.preflight:
                (args.out / f"seed{seed}_{arm}.json").write_text(json.dumps(asdict(record), indent=2) + "\n")
            print(f"seed {seed} {arm}: final {record.evaluations[-1]} ({record.seconds:.0f}s)", flush=True)

    summary = paired_summary(records)
    if not args.preflight:
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for seed, result in summary["seeds"].items():
        print(f"seed {seed}: macro {result['macro_sequential']:.4f} -> {result['macro_averaging']:.4f} "
              f"({result['macro_difference_pp']:+.2f} pp; worst site {result['worst_site_difference_pp']:+.2f} pp); "
              f"pairing problems: {result['pairing_problems'] or 'none'}")
    stats = summary["macro_difference_pp"]
    print(f"macro difference: mean {stats['mean']:+.2f} pp, stdev {stats['stdev']:.2f}, range [{stats['min']:+.2f}, {stats['max']:+.2f}]")
    return 1 if any(result["pairing_problems"] for result in summary["seeds"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())

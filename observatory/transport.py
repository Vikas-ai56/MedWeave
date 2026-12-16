"""One owner/provider turn over loopback mutual TLS, with or without a scheduled message fault.

The same production pieces as the T3.5/T3.6 evidence: `SplitStepClient.connect_tls`, a site-bound
`SplitStepPeer`, `FaultInjector` in front of it, `run_owner_attempt` on the owner side. A fault-free
in-process `train_batches` of the same work is the reference; the screen says "equal" only when every
fingerprint matches it.

The provider's compute step is wrapped to record what actually arrived (shape, dtype, SHA-256 of the
tensor bytes) and how often it ran, which is what the "one batch" screen shows. No tensor values leave
this module.
"""

import hashlib
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path

from coordinator.engine.fingerprint import (
    compute_peer_state,
    fingerprint,
    institution_state,
)
from coordinator.engine.handlers import Site, owner_batches
from coordinator.engine.manifest import Assignment
from coordinator.engine.randomness import BATCH_V2
from coordinator.engine.turn import MODEL_CONFIG, RunSettings
from coordinator.transport import split_step_pb2 as pb
from coordinator.transport.client import RetryPolicy, SplitStepClient, StepFailed
from coordinator.transport.faults import (
    Action,
    Direction,
    Fault,
    FaultInjector,
    ScheduledFaults,
)
from coordinator.transport.owner import run_owner_attempt
from coordinator.transport.server import SplitStepPeer, StepSchema, start_server
from coordinator.transport.tls import SiteTLS
from observatory.environment import environment
from privacy import GaussianActivationNoise, derive_seed
from split_learning.backbone import build_backbone
from split_learning.compute_peer import ComputePeer
from split_learning.institution import Institution
from split_learning.training import train_batches

OWNER, PROVIDER = "inst-1", "inst-2"
SETTINGS = RunSettings("adamw", 1e-4, 0, 4, True, 0.2, 0.15, 0, randomness=BATCH_V2)
BATCHES = 5
ASSIGNMENT = Assignment(
    run_id="observatory", manifest_id="observatory-turn", task_id=f"r1-{OWNER}", attempt=1, round_number=1,
    owner_id=OWNER, provider_id=PROVIDER, base_version="0", lease_epoch=0, work_budget=BATCHES,
    sampler_cursor=0, learning_rate=1e-3,
)  # fmt: skip
SCHEMA = StepSchema(SETTINGS.batch_size, MODEL_CONFIG.head_output_shape, MODEL_CONFIG.backbone_output_shape)
F, B = pb.FORWARD, pb.BACKWARD
REQ, REP = Direction.REQUEST, Direction.REPLY
KIND = {F: "forward", B: "backward"}

# Each fault the screen offers: what is scheduled, which step it targets, and the retry policy it runs under.
SCENARIOS = {
    "drop-reply": {"plan": {(REP, B, 1, 1): Fault(Action.DROP)}, "step": (B, 1), "timeout": 10.0},
    "duplicate": {"plan": {(REQ, F, 1, 1): Fault(Action.DUPLICATE)}, "step": (F, 1), "timeout": 10.0},
    "delay": {"plan": {(REP, F, 1, 1): Fault(Action.DELAY, seconds=1.5)}, "step": (F, 1), "timeout": 1.0},
    "reorder": {"plan": {(REQ, B, 1, 1): Fault(Action.HOLD, until=(F, 2))}, "step": (B, 1), "timeout": 1.0},
    "exhaust": {"plan": {(REP, B, 2, d): Fault(Action.DROP) for d in (1, 2, 3)}, "step": (B, 2), "timeout": 10.0},
}


@dataclass
class Turn:
    wire: list[dict] = field(default_factory=list)  # what the provider received and sent, per step
    timeline: list[dict] = field(default_factory=list)  # fault events and compute steps, in the order they happened
    fingerprints: dict[str, str] = field(default_factory=dict)
    failure: StepFailed | None = None
    computed: list[tuple[str, int]] = field(default_factory=list)


def fresh_state() -> tuple[Institution, ComputePeer, GaussianActivationNoise]:
    base = build_backbone(MODEL_CONFIG).state_dict()
    institution = Institution(OWNER, MODEL_CONFIG, SETTINGS.optimizer_at(ASSIGNMENT.learning_rate))
    peer = ComputePeer(MODEL_CONFIG, SETTINGS.optimizer_at(ASSIGNMENT.learning_rate))
    peer.load_backbone(base, ASSIGNMENT.base_version)
    noise = GaussianActivationNoise(SETTINGS.noise_std, derive_seed(SETTINGS.noise_seed, OWNER, ASSIGNMENT.round_number))
    return institution, peer, noise


def final_state(institution: Institution, peer: ComputePeer) -> dict[str, str]:
    owner, provider = institution_state(institution), compute_peer_state(peer)
    return {"head": fingerprint(owner["head"]), "tail": fingerprint(owner["tail"]), "backbone": fingerprint(provider["backbone"])}


def tensor_record(tensor) -> dict:
    data = tensor.detach().contiguous().cpu().numpy().tobytes()
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype).replace("torch.", ""), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def reference(site: Site) -> dict[str, str]:
    institution, peer, noise = fresh_state()
    train_batches(institution, peer, owner_batches(site, SETTINGS, ASSIGNMENT.as_turn(timeout=10.0), institution), perturb=noise)
    return final_state(institution, peer)


def run_turn(site: Site, certs: Path, plan: dict | None = None, rpc_timeout: float = 10.0) -> Turn:
    institution, peer, noise = fresh_state()
    turn, lock = Turn(), threading.Lock()
    faults = FaultInjector(ScheduledFaults(plan or {}))
    flushed = [0]  # fault events already copied into the timeline

    def flush() -> None:
        events = faults.events[flushed[0] :]
        turn.timeline.extend(_event(e) for e in events)
        flushed[0] += len(events)

    def note(entry: dict) -> None:
        with lock:
            flush()
            turn.timeline.append(entry)

    for kind in ("forward", "backward"):
        step = getattr(peer, kind)

        def recorded(batch_id, tensor, version, _kind=kind, _step=step):
            result = _step(batch_id, tensor, version)
            sequence = int(batch_id.rsplit("/", 1)[1])
            turn.computed.append((_kind, sequence))
            turn.wire.append({"operation": _kind, "sequence": sequence, "received": tensor_record(tensor), "sent": tensor_record(result)})
            note({"type": "compute", "kind": _kind, "sequence": sequence})
            return result

        setattr(peer, kind, recorded)

    provider = SplitStepPeer(site_id=PROVIDER)
    provider.open_attempt(ASSIGNMENT, peer, SCHEMA)
    server, port = start_server(provider, tls=SiteTLS.from_dir(certs, PROVIDER), faults=faults)
    policy = RetryPolicy(max_sends=3, step_deadline=30.0, rpc_timeout=rpc_timeout, initial_backoff=0.01, max_backoff=0.05)
    try:
        with SplitStepClient.connect_tls(f"127.0.0.1:{port}", PROVIDER, SiteTLS.from_dir(certs, OWNER), policy=policy, jitter=lambda cap: 0.0) as client:
            batches = owner_batches(site, SETTINGS, ASSIGNMENT.as_turn(timeout=10.0), institution)
            try:
                run_owner_attempt(institution, batches, client.attempt(ASSIGNMENT), noise)
            except StepFailed as failure:
                turn.failure = failure
    finally:
        faults.drain()
        server.stop(None)
    with lock:
        flush()
    turn.fingerprints = final_state(institution, peer)
    return turn


def _event(event) -> dict:
    return {
        "type": "message", "kind": KIND[event.key.kind], "sequence": event.key.sequence, "delivery": event.delivery,
        "direction": str(event.direction), "action": str(event.action), "note": event.note,
    }  # fmt: skip


def _site() -> tuple[Site, Path]:
    env = environment()
    return Site(OWNER, Path(tempfile.mkdtemp(prefix="turn-")) / "owner", env.data_dir), env.certs


def one_batch() -> dict:
    """A clean turn, reported as metadata only: what crossed between A and B for each batch."""
    site, certs = _site()
    turn = run_turn(site, certs)
    image_shape = [SETTINGS.batch_size, 3, 28, 28]
    shapes = {tuple(w["received"]["shape"]) for w in turn.wire} | {tuple(w["sent"]["shape"]) for w in turn.wire}
    return {
        "owner": OWNER, "provider": PROVIDER, "task": ASSIGNMENT.task_id, "attempt": ASSIGNMENT.attempt, "batches": BATCHES,
        "noise_std": SETTINGS.noise_std, "image_shape": image_shape, "batch_size": SETTINGS.batch_size,
        "wire": turn.wire, "shapes_seen": sorted(list(s) for s in shapes),
        "images_sent": sum(1 for s in shapes if list(s) == image_shape), "failure": None if turn.failure is None else str(turn.failure),
        "data": environment().describe()["data"],
    }  # fmt: skip


def run_fault(name: str) -> dict:
    scenario = SCENARIOS[name]
    site, certs = _site()
    expected = reference(site)
    turn = run_turn(site, certs, scenario["plan"], scenario["timeout"])
    kind, sequence = scenario["step"]
    target = [e for e in turn.timeline if e["kind"] == KIND[kind] and e["sequence"] == sequence]
    # a request reaches the provider once per event, except the moment a held one is set aside
    deliveries = sum(1 for e in target if e["type"] == "message" and e["direction"] == "request" and e["note"] != "held")
    steps = sum(1 for e in target if e["type"] == "compute")
    later = [e for e in turn.timeline if e["type"] == "message" and (e["sequence"], e["kind"] == "backward") > (sequence, kind == B)]
    return {
        "fault": name, "step": {"kind": KIND[kind], "sequence": sequence}, "rpc_timeout": scenario["timeout"],
        "deliveries": deliveries, "training_steps": steps, "target": target, "timeline": turn.timeline,
        "computed": [list(c) for c in turn.computed], "batches_total": BATCHES,
        "failure": None if turn.failure is None else {"status": turn.failure.status.name, "sends": turn.failure.sends,
                                                      "may_have_run": turn.failure.may_have_run, "message": str(turn.failure)},
        "sent_after_failure": len(later) if turn.failure is not None else 0,
        "equal": turn.failure is None and turn.fingerprints == expected, "fingerprints": turn.fingerprints, "reference": expected,
        "data": environment().describe()["data"],
    }  # fmt: skip

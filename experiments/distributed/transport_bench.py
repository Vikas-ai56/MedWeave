"""T3.7: the HTTPS relay against direct mutual-TLS gRPC on one machine, with the production transport code.

Both paths train the same owner turn: same model and starting state, owner batches, cursor, seeds,
batch-v2 policy, batch size and torch threads, and the same noise generator seed. The relay path is
`run_owner_turn` / `run_peer_turn` over `RelayClient` and an HTTPS `RelayServer`; the direct path is
`run_owner_attempt` over `SplitStepClient` to a site-bound `SplitStepPeer` behind `start_server(tls=)`.
No faults are injected. Each run checks that both paths end with identical training fingerprints
before any timing is used.

Latency, on the owner's monotonic clock (`time.perf_counter`), at the same boundaries on both paths:

- Forward: from the moment the noise has been applied to the Head output (ready to send) until the
  owner enters `tail_step` with the decoded Backbone output.
- Backward: from the moment `tail_step` returns the output gradient until the owner enters
  `head_backward` with the decoded gradient for its Head.

Both include encoding, transport and provider compute. Each transport keeps its normal connection
behaviour: the relay client opens a new HTTPS connection per request; the gRPC client keeps one channel.
Setup (servers and clients up) is timed separately and the first `--warmup` batches of each run are
reported apart from the steady-state samples. Runs alternate which path goes first.

Bytes, per completed batch, are application bytes, not encrypted wire bytes:

- raw tensor bytes: float32 elements x 4 of the four tensors crossing the cut
- relay: each payload-bearing leg through the relay (owner->relay POST, relay->recipient GET, for each
  of the four messages), counted at the relay as plaintext HTTP/1.1 (request or status line, headers,
  body) inside TLS; the `torch.save` body is also reported alone. The DONE message, the 204 acks of each
  POST and any empty 204 polls are reported separately. TLS records and handshakes, TCP and IP are not
  counted.
- gRPC: each serialized `StepRequest` and `StepReply` (`ByteSize`), counted by a client interceptor. The
  5-byte gRPC length prefix, HTTP/2 frames and headers, TLS and TCP are not counted.

    python -m experiments.distributed.transport_bench --data-dir .medweave_local/t21-data --certs <dir>

`<dir>` is `coordinator/flower_app/make_certs.sh <dir> --site inst-1 --site inst-2`.
"""

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

import grpc
import torch

from coordinator.engine.fingerprint import (
    compute_peer_state,
    fingerprint,
    institution_state,
)
from coordinator.engine.handlers import Site, owner_batches
from coordinator.engine.manifest import Assignment
from coordinator.engine.randomness import BATCH_V2
from coordinator.engine.turn import MODEL_CONFIG, RunSettings
from coordinator.flower_app.roles import run_owner_turn, run_peer_turn
from coordinator.relay.relay import Relay
from coordinator.relay.transport import RelayClient, RelayServer, TLSFiles
from coordinator.transport.client import CHANNEL_OPTIONS, RetryPolicy, SplitStepClient
from coordinator.transport.owner import run_owner_attempt
from coordinator.transport.server import SplitStepPeer, StepSchema, start_server
from coordinator.transport.tls import TARGET_NAME_OPTION, SiteTLS
from privacy import GaussianActivationNoise, derive_seed
from split_learning.backbone import build_backbone
from split_learning.compute_peer import ComputePeer
from split_learning.institution import Institution

OWNER, PROVIDER = "inst-1", "inst-2"
PATHS = ("relay", "grpc")
COMPONENTS = ("head", "tail", "head_optimizer", "tail_optimizer", "backbone", "backbone_optimizer")
RELAY_TIMEOUT = 60.0
CODE_DIRS = ("coordinator", "split_learning", "institution_data", "privacy", "experiments/distributed", "protos")


@dataclass(frozen=True)
class Config:
    data_dir: Path
    certs: Path
    batches: int = 40
    batch_size: int = 64
    runs: int = 6
    warmup: int = 5
    threads: int = 8
    seed: int = 0
    cursor: int = 0
    learning_rate: float = 1e-3
    noise_std: float = 0.15
    policy: RetryPolicy = field(default_factory=RetryPolicy)  # 10 s RPC timeout: provisional

    def settings(self) -> RunSettings:
        return RunSettings("adamw", 1e-4, self.seed, self.batch_size, True, 0.2, self.noise_std, self.seed, randomness=BATCH_V2)

    def assignment(self) -> Assignment:
        return Assignment(
            run_id="bench", manifest_id="bench", task_id=f"r1-{OWNER}", attempt=1, round_number=1,
            owner_id=OWNER, provider_id=PROVIDER, base_version="0", lease_epoch=0, work_budget=self.batches,
            sampler_cursor=self.cursor, learning_rate=self.learning_rate,
        )  # fmt: skip


@dataclass
class PathRun:
    path: str
    run: int
    position: int  # 0: this path ran first in the run
    setup_seconds: float = 0.0
    forward_ms: list[float] = field(default_factory=list)
    backward_ms: list[float] = field(default_factory=list)
    fingerprints: dict[str, str] = field(default_factory=dict)
    update_fingerprint: str = ""
    summary: dict[str, float] = field(default_factory=dict)
    threads: dict[str, list[int]] = field(default_factory=dict)  # torch threads seen by owner and provider
    raw_bytes: dict[str, int] = field(default_factory=dict)  # per direction, whole turn
    messages: list[dict[str, Any]] = field(default_factory=list)  # every counted application message
    retries: int = 0
    failures: list[str] = field(default_factory=list)


# ---- state, batches and owner-side timing -----------------------------------------------------------


def fresh_state(config: Config) -> tuple[Institution, ComputePeer, GaussianActivationNoise]:
    settings, assignment = config.settings(), config.assignment()
    institution = Institution(OWNER, MODEL_CONFIG, settings.optimizer_at(assignment.learning_rate))
    peer = ComputePeer(MODEL_CONFIG, settings.optimizer_at(assignment.learning_rate))
    peer.load_backbone(build_backbone(MODEL_CONFIG).state_dict(), assignment.base_version)
    noise = GaussianActivationNoise(settings.noise_std, derive_seed(settings.noise_seed, OWNER, assignment.round_number))
    return institution, peer, noise


def state_fingerprints(institution: Institution, peer: ComputePeer) -> dict[str, str]:
    owner, provider = institution_state(institution), compute_peer_state(peer)
    state = {name: owner[name] for name in COMPONENTS[:4]} | {name: provider[name] for name in COMPONENTS[4:]}
    return {name: fingerprint(value) for name, value in state.items()}


class OwnerClock:
    """Times Forward and Backward at the owner's boundaries by wrapping the noise and two owner methods."""

    def __init__(self, record: PathRun, institution: Institution, noise: GaussianActivationNoise, peer: ComputePeer | None) -> None:
        self.record, self._forward_start, self._backward_start = record, 0.0, 0.0
        record.threads = {"owner": [], "provider": []}
        tail_step, head_backward = institution.tail_step, institution.head_backward

        def timed_tail_step(*args):
            self.record.forward_ms.append(1000 * (time.perf_counter() - self._forward_start))
            result = tail_step(*args)
            self._backward_start = time.perf_counter()
            return result

        def timed_head_backward(*args):
            self.record.backward_ms.append(1000 * (time.perf_counter() - self._backward_start))
            self.record.threads["owner"].append(torch.get_num_threads())
            return head_backward(*args)

        institution.tail_step, institution.head_backward = timed_tail_step, timed_head_backward
        self.noise = noise
        if peer is None:  # the provider runs in another process (remote_turn)
            return
        forward = peer.forward

        def observed_forward(*args):
            self.record.threads["provider"].append(torch.get_num_threads())
            return forward(*args)

        peer.forward = observed_forward

    def __call__(self, activations: torch.Tensor) -> torch.Tensor:
        noisy = self.noise(activations)
        self._forward_start = time.perf_counter()
        return noisy


def raw_tensor_bytes(config: Config) -> dict[str, int]:
    per_tensor = config.batch_size * 4
    head, backbone = math.prod(MODEL_CONFIG.head_output_shape), math.prod(MODEL_CONFIG.backbone_output_shape)
    return {
        "owner_to_provider": config.batches * per_tensor * (head + backbone),  # activations + output gradient
        "provider_to_owner": config.batches * per_tensor * (backbone + head),  # Backbone output + Head gradient
    }


def finish(record: PathRun, institution: Institution, peer: ComputePeer, update, summary, config: Config) -> None:
    record.fingerprints = state_fingerprints(institution, peer)
    record.update_fingerprint = fingerprint(update.state_dict)
    record.summary = {"loss": summary.loss, "accuracy": summary.accuracy, "batches": summary.num_batches, "samples": summary.num_samples}
    record.raw_bytes = raw_tensor_bytes(config)


# ---- relay path ---------------------------------------------------------------------------------------


class _Counted:
    """A file object that counts the bytes read or written through it."""

    def __init__(self, inner) -> None:
        self._inner, self.count = inner, 0

    def read(self, *args):
        data = self._inner.read(*args)
        self.count += len(data)
        return data

    def readline(self, *args):
        data = self._inner.readline(*args)
        self.count += len(data)
        return data

    def write(self, data):
        self.count += len(data)
        return self._inner.write(data)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def counting_handler(base: type, messages: list[dict[str, Any]], lock: threading.Lock) -> type:
    """The relay's own request handler, counting each exchange's plaintext HTTP bytes at the relay."""

    class Counting(base):
        def setup(self) -> None:
            super().setup()
            self.rfile, self.wfile = _Counted(self.rfile), _Counted(self.wfile)
            self._kind, self._status, self._response_body = "", 0, 0

        def send_response(self, code, message=None) -> None:
            self._status = code
            super().send_response(code, message)

        def send_header(self, keyword, value) -> None:
            if keyword == "X-MedWeave-Kind":
                self._kind = value
            super().send_header(keyword, value)

        def _reply(self, status, body=b"", headers=None) -> None:
            self._response_body = len(body)
            super()._reply(status, body, headers)

        def finish(self) -> None:
            method = getattr(self, "command", "")
            headers = getattr(self, "headers", None)
            with lock:
                messages.append({
                    "method": method, "path": urllib.parse.urlsplit(getattr(self, "path", "")).path,
                    "kind": headers.get("X-MedWeave-Kind", "") if method == "POST" and headers else self._kind,
                    "status": self._status,
                    "request_bytes": self.rfile.count, "response_bytes": self.wfile.count,
                    "request_body_bytes": int(headers.get("Content-Length", 0)) if method == "POST" and headers else 0,
                    "response_body_bytes": self._response_body,
                })  # fmt: skip
            super().finish()

    return Counting


def relay_run(config: Config, run: int, position: int) -> PathRun:
    record = PathRun("relay", run, position)
    institution, peer, noise = fresh_state(config)
    clock = OwnerClock(record, institution, noise, peer)
    assignment, lock = config.assignment(), threading.Lock()
    site = Site(OWNER, config.data_dir / ".bench-state", config.data_dir)

    started = time.perf_counter()
    relay = Relay()
    server = RelayServer(relay, port=0, tls=TLSFiles(config.certs / "server.crt", config.certs / "server.key"))
    server._server.RequestHandlerClass = counting_handler(server._server.RequestHandlerClass, record.messages, lock)
    server.start()
    owner_client = RelayClient(server.url, ca_file=config.certs / "ca.crt")
    peer_client = RelayClient(server.url, ca_file=config.certs / "ca.crt")
    relay.open_turn(OWNER, PROVIDER, assignment.base_version)
    outcome: dict[str, Any] = {}
    provider = threading.Thread(target=lambda: outcome.update(update=run_peer_turn(peer, peer_client, PROVIDER, RELAY_TIMEOUT)))
    provider.start()
    record.setup_seconds = time.perf_counter() - started
    try:
        batches = owner_batches(site, config.settings(), assignment.as_turn(timeout=RELAY_TIMEOUT), institution)
        summary = run_owner_turn(institution, batches, owner_client, PROVIDER, assignment.base_version, RELAY_TIMEOUT, perturb=clock)
        provider.join(RELAY_TIMEOUT)
    except Exception as error:  # recorded, never hidden
        record.failures.append(f"{type(error).__name__}: {error}")
        raise
    finally:
        relay.close_turn()
        server.stop()
    finish(record, institution, peer, outcome["update"], summary, config)
    return record


# ---- direct gRPC path ---------------------------------------------------------------------------------


class CountingInterceptor(grpc.UnaryUnaryClientInterceptor):
    """Counts each serialized request and reply on the owner's channel."""

    def __init__(self, record: PathRun) -> None:
        self.record = record

    def intercept_unary_unary(self, continuation, client_call_details, request):
        kind = "forward" if request.kind == 1 else "backward"
        self.record.messages.append({"kind": kind, "direction": "request", "sequence": request.sequence,
                                     "delivery": request.delivery, "bytes": request.ByteSize(),
                                     "tensor_bytes": len(request.tensor.data)})  # fmt: skip
        if request.delivery > 1:
            self.record.retries += 1
        outcome = continuation(client_call_details, request)
        try:
            reply = outcome.result()
        except grpc.RpcError as error:
            self.record.failures.append(f"{kind} {request.sequence} d{request.delivery}: {error.code().name}")
            return outcome
        self.record.messages.append({"kind": kind, "direction": "reply", "sequence": reply.sequence,
                                     "bytes": reply.ByteSize(), "tensor_bytes": len(reply.tensor.data)})  # fmt: skip
        return outcome


def grpc_run(config: Config, run: int, position: int) -> PathRun:
    record = PathRun("grpc", run, position)
    institution, peer, noise = fresh_state(config)
    clock = OwnerClock(record, institution, noise, peer)
    assignment = config.assignment()
    site = Site(OWNER, config.data_dir / ".bench-state", config.data_dir)
    provider_tls, owner_tls = SiteTLS.from_dir(config.certs, PROVIDER), SiteTLS.from_dir(config.certs, OWNER)
    schema = StepSchema(config.batch_size, MODEL_CONFIG.head_output_shape, MODEL_CONFIG.backbone_output_shape)

    started = time.perf_counter()
    provider = SplitStepPeer(site_id=PROVIDER)
    provider.open_attempt(assignment, peer, schema)
    server, port = start_server(provider, tls=provider_tls)
    # The channel `connect_tls` would open, with the byte counter in front of the same stub.
    channel = grpc.secure_channel(
        f"127.0.0.1:{port}", owner_tls.channel_credentials(), options=(*CHANNEL_OPTIONS, (TARGET_NAME_OPTION, PROVIDER))
    )
    client = SplitStepClient(
        grpc.intercept_channel(channel, CountingInterceptor(record)), policy=config.policy, owner_id=OWNER, provider_id=PROVIDER
    )
    record.setup_seconds = time.perf_counter() - started
    try:
        batches = owner_batches(site, config.settings(), assignment.as_turn(timeout=config.policy.rpc_timeout), institution)
        summary = run_owner_attempt(institution, batches, client.attempt(assignment), clock)
        update = provider.backbone_update()
    except Exception as error:
        record.failures.append(f"{type(error).__name__}: {error}")
        raise
    finally:
        client.close()
        channel.close()
        server.stop(None)
    finish(record, institution, peer, update, summary, config)
    return record


# ---- summary ------------------------------------------------------------------------------------------


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def spread(values: list[float]) -> dict[str, float]:
    return {"min": min(values), "max": max(values)}


def latency_summary(records: list[PathRun], warmup: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for path in PATHS:
        mine = [record for record in records if record.path == path]
        for step in ("forward", "backward"):
            steady = [value for record in mine for value in getattr(record, f"{step}_ms")[warmup:]]
            per_run = [getattr(record, f"{step}_ms")[warmup:] for record in mine]
            out[f"{path}_{step}"] = {
                "samples": len(steady), "runs": len(mine),
                "p50_ms": percentile(steady, 0.5), "p95_ms": percentile(steady, 0.95),
                "run_p50_ms": spread([percentile(values, 0.5) for values in per_run]),
                "run_p95_ms": spread([percentile(values, 0.95) for values in per_run]),
                "warmup_ms": [round(v, 3) for record in mine for v in getattr(record, f"{step}_ms")[:warmup]],
            }  # fmt: skip
        out[f"{path}_setup_ms"] = {"median": 1000 * statistics.median(r.setup_seconds for r in mine),
                                   "min": 1000 * min(r.setup_seconds for r in mine), "max": 1000 * max(r.setup_seconds for r in mine)}  # fmt: skip
    return out


def bytes_summary(record: PathRun, batches: int) -> dict[str, Any]:
    """Per completed batch, from one run (every run moves the same bytes)."""
    if record.path == "grpc":
        out: dict[str, Any] = {}
        for direction, side in (("request", "owner_to_provider"), ("reply", "provider_to_owner")):
            chosen = [m for m in record.messages if m["direction"] == direction]
            out[side] = {"messages": len(chosen) / batches, "message_bytes": sum(m["bytes"] for m in chosen) / batches,
                         "tensor_bytes": sum(m["tensor_bytes"] for m in chosen) / batches}  # fmt: skip
        return out
    owner_kinds, provider_kinds = {"activations", "gradient"}, {"backbone_output", "input_gradient"}
    posts = [m for m in record.messages if m["method"] == "POST" and m["kind"] in owner_kinds | provider_kinds]
    gets = [m for m in record.messages if m["method"] == "GET" and m["status"] == 200 and m["kind"] in owner_kinds | provider_kinds]
    legs = {
        "owner_to_relay": [m["request_bytes"] for m in posts if m["kind"] in owner_kinds],
        "relay_to_provider": [m["response_bytes"] for m in gets if m["kind"] in owner_kinds],
        "provider_to_relay": [m["request_bytes"] for m in posts if m["kind"] in provider_kinds],
        "relay_to_owner": [m["response_bytes"] for m in gets if m["kind"] in provider_kinds],
    }
    bodies = [m["request_body_bytes"] for m in posts]
    counted = {id(m) for m in posts + gets}
    other = [m for m in record.messages if id(m) not in counted]
    return {
        "payload_legs_per_batch": sum(len(v) for v in legs.values()) / batches,
        "tls_connections_per_batch": (len(posts) + len(gets)) / batches,  # urllib closes after every request
        "http_bytes_per_batch": {name: sum(v) / batches for name, v in legs.items()},
        "torch_save_body_bytes_per_message": {"min": min(bodies), "max": max(bodies)},
        "other_exchanges_whole_turn": {
            "count": len(other), "request_bytes": sum(m["request_bytes"] for m in other),
            "response_bytes": sum(m["response_bytes"] for m in other),
            "kinds": sorted({f"{m['method']} {m['kind'] or '-'} {m['status']}" for m in other}),
        },
        "post_ack_response_bytes_per_batch": sum(m["response_bytes"] for m in posts) / batches,
        "get_request_bytes_per_batch": sum(m["request_bytes"] for m in gets) / batches,
    }  # fmt: skip


def environment(config: Config) -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=False).stdout.strip()

    return {
        "revision": git("rev-parse", "HEAD"),
        "uncommitted": git("status", "--porcelain", "--", *CODE_DIRS).splitlines(),
        "python": sys.version.split()[0], "platform": platform.platform(), "processor": platform.processor(),
        "cpus": os.cpu_count(), "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
        "grpcio": metadata.version("grpcio"), "protobuf": metadata.version("protobuf"),
        "command": " ".join([Path(sys.executable).name, "-m", "experiments.distributed.transport_bench", *sys.argv[1:]]),
    }  # fmt: skip


def run_benchmark(config: Config) -> dict[str, Any]:
    torch.set_num_threads(config.threads)
    records: list[PathRun] = []
    for run in range(config.runs):
        order = PATHS if run % 2 == 0 else PATHS[::-1]
        for position, path in enumerate(order):
            records.append((relay_run if path == "relay" else grpc_run)(config, run, position))
    reference = records[0]
    mismatches = [
        f"run {r.run} {r.path}" for r in records
        if (r.fingerprints, r.update_fingerprint, r.summary) != (reference.fingerprints, reference.update_fingerprint, reference.summary)
    ]  # fmt: skip
    threads = sorted({t for r in records for side in r.threads.values() for t in side})
    return {
        "config": {**{k: str(v) if isinstance(v, Path) else v for k, v in asdict(config).items() if k != "policy"},
                   "policy": asdict(config.policy)},
        "environment": environment(config),
        "parity": {"identical": not mismatches, "mismatches": mismatches, "fingerprints": reference.fingerprints,
                   "update": reference.update_fingerprint, "summary": reference.summary},
        "torch_threads_seen": threads,
        "latency": latency_summary(records, config.warmup) if not mismatches else "not interpreted: fingerprints differ",
        "bytes": {"raw_tensor_per_batch": {k: v / config.batches for k, v in reference.raw_bytes.items()},
                  "relay": bytes_summary(next(r for r in records if r.path == "relay"), config.batches),
                  "grpc": bytes_summary(next(r for r in records if r.path == "grpc"), config.batches)},
        "retries": {path: sum(r.retries for r in records if r.path == path) for path in PATHS},
        "failures": [f for r in records for f in r.failures],
        "raw": [asdict(r) | {"messages": r.messages} for r in records],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--certs", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=40)
    parser.add_argument("--runs", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("experiments/results/transport_bench/localhost.json"))
    args = parser.parse_args(argv)
    config = Config(args.data_dir, args.certs, batches=args.batches, runs=args.runs, warmup=args.warmup, threads=args.threads)
    result = run_benchmark(config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("parity", "torch_threads_seen", "latency", "bytes", "retries", "failures")}, indent=1))
    return 0 if result["parity"]["identical"] and not result["failures"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

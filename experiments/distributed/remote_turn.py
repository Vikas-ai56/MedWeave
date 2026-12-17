"""Two-region data-path smoke (T5.5 readiness): one owner turn over mutual TLS to a provider on another host.

    python -m experiments.distributed.remote_turn provide --config c.json --site-dir <bundle> --listen 0.0.0.0:7443 --out <dir>
    python -m experiments.distributed.remote_turn own     --config c.json --site-dir <bundle> --provider <host>:7443 --out <dir>
    python -m experiments.distributed.remote_turn compare --owner <dir> --provider <dir>
    python -m experiments.distributed.remote_turn local   --config c.json --certs <dir> --data-dir <d> --root <dir>

`<bundle>` is a `site_bundle` directory: the host's own certificate pair, the CA and (for an owner) its
own shard. Both roles build the genesis Backbone from the shared config's preset and seed; each records
the config's SHA-256, and `compare` refuses records of different configs.

There is no session driver, control store or artifact store here. Two hospital regions cannot publish
a model version (three verified regions, `MIN_ARTIFACT_REGIONS`), so this proves the data path only:

- **Provider** serves one attempt from the genesis Backbone on `--listen` with its site certificate,
  times the Backbone compute of every step, and saves its Backbone update once every step has run.
- **Owner** measures TCP-connect RTT to the provider (one SYN/SYN-ACK round trip per sample) and the
  channel setup (TCP, TLS, HTTP/2 to ready), trains its turn through the provider while timing Forward
  and Backward at its own boundaries and counting serialized gRPC bytes (`transport_bench`), then trains
  the same turn in process (same genesis, data, seeds, threads) as the reference.
- **Compare**: the owner's private state against the reference (on the owner's host: private state
  never leaves it), and the provider's Backbone update against the reference update (shared state).
  Identical fingerprints, or every element within `TOLERANCE` when the two hosts' kernels differ.
- **Local** runs both roles as separate processes from isolated bundles, the provider bound to 127.0.0.3
  and checks, from each process's `open` audit, that it read only its own bundle and output.
"""

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import grpc
import torch

from coordinator.agent.audit import FileAudit, outside
from coordinator.engine.adapters import PATH_CNN_V1, PATH_CNN_V2
from coordinator.engine.fingerprint import fingerprint, institution_state
from coordinator.engine.handlers import Site, owner_batches
from coordinator.engine.manifest import Assignment
from coordinator.engine.randomness import BATCH_V2
from coordinator.engine.turn import RunSettings
from coordinator.transport.client import CHANNEL_OPTIONS, RetryPolicy, SplitStepClient
from coordinator.transport.owner import run_owner_attempt
from coordinator.transport.server import SplitStepPeer, StepSchema, start_server
from coordinator.transport.tls import TARGET_NAME_OPTION, SiteTLS
from experiments.distributed.site_bundle import write_bundle
from experiments.distributed.transport_bench import (
    CountingInterceptor,
    OwnerClock,
    PathRun,
    bytes_summary,
    percentile,
)
from privacy import GaussianActivationNoise, derive_seed
from split_learning.backbone import build_backbone
from split_learning.compute_peer import ComputePeer
from split_learning.config import SplitModelConfig
from split_learning.institution import Institution
from split_learning.training import train_batches

PRESETS = {"v1": PATH_CNN_V1, "v2": PATH_CNN_V2}
TOLERANCE = 1e-5  # max |delta| per element when two hosts' float kernels differ; provisional until P5
GRACE_SECONDS = 2.0  # the provider keeps serving after the last step, so its reply reaches the owner


@dataclass(frozen=True)
class SmokeConfig:
    run_id: str = "smoke-2r"
    owner: str = "inst-1"
    provider: str = "inst-2"
    adapter: str = "v1"
    batches: int = 20
    batch_size: int = 64
    seed: int = 0
    cursor: int = 0
    learning_rate: float = 1e-3
    noise_std: float = 0.15
    threads: int = 2
    warmup: int = 3
    rtt_samples: int = 20
    rpc_timeout: float = 30.0

    @classmethod
    def read(cls, path: Path) -> "SmokeConfig":
        return cls(**json.loads(Path(path).read_text()))

    @property
    def digest(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()

    def model(self) -> SplitModelConfig:
        return replace(PRESETS[self.adapter].config, seed=self.seed)

    def settings(self) -> RunSettings:
        return RunSettings("adamw", 1e-4, self.seed, self.batch_size, True, 0.2, self.noise_std, self.seed, randomness=BATCH_V2)

    def assignment(self) -> Assignment:
        return Assignment(
            run_id=self.run_id, manifest_id=f"smoke-{self.digest[:16]}", task_id=f"r1-{self.owner}", attempt=1,
            round_number=1, owner_id=self.owner, provider_id=self.provider, base_version="0", lease_epoch=0,
            work_budget=self.batches, sampler_cursor=self.cursor, learning_rate=self.learning_rate,
        )  # fmt: skip

    def schema(self) -> StepSchema:
        model = self.model()
        return StepSchema(self.batch_size, model.head_output_shape, model.backbone_output_shape)

    def policy(self) -> RetryPolicy:
        return RetryPolicy(max_sends=4, step_deadline=2 * self.rpc_timeout, rpc_timeout=self.rpc_timeout)


def genesis(config: SmokeConfig) -> dict:
    return build_backbone(config.model()).state_dict()


def tensors(value: Any, prefix: str = "") -> dict[str, torch.Tensor]:
    """Every tensor in a nested state (dicts, lists, tuples), keyed by its path."""
    if isinstance(value, torch.Tensor):
        return {prefix: value}
    if isinstance(value, dict):
        items = value.items()
    elif isinstance(value, (list, tuple)):
        items = enumerate(value)
    else:
        return {}
    found: dict[str, torch.Tensor] = {}
    for key, item in items:
        found |= tensors(item, f"{prefix}/{key}")
    return found


def max_abs_delta(left: Any, right: Any) -> float:
    """Largest element-wise |left - right| over matching tensors; inf when the tensor sets differ."""
    a, b = tensors(left), tensors(right)
    if a.keys() != b.keys() or any(a[k].shape != b[k].shape for k in a):
        return float("inf")
    return max((float((a[k].double() - b[k].double()).abs().max()) for k in a if a[k].numel()), default=0.0)


def summarize(values: list[float]) -> dict[str, float]:
    return {"samples": len(values), "min": min(values), "p50": percentile(values, 0.5), "p95": percentile(values, 0.95), "max": max(values)}


def environment() -> dict[str, Any]:
    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, check=False).stdout.strip()
        except FileNotFoundError:  # a host without git (the AWS hosts run from a source archive)
            return ""

    return {"revision": git("rev-parse", "HEAD"), "python": sys.version.split()[0], "torch": torch.__version__,
            "host": socket.gethostname(), "cpus": os.cpu_count(), "pid": os.getpid()}  # fmt: skip


def write_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(record, indent=2, default=str))
    partial.replace(path)


# ---- provider ---------------------------------------------------------------------------------------


def provide(config: SmokeConfig, site_dir: Path, listen: str, out: Path, timeout: float, audit: FileAudit | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(config.threads)
    tls = SiteTLS.from_dir(site_dir / "certs", config.provider)
    assignment, model = config.assignment(), config.model()
    peer = ComputePeer(model, config.settings().optimizer_at(config.learning_rate))
    peer.load_backbone(genesis(config), assignment.base_version)
    compute: dict[str, list[float]] = {"forward": [], "backward": []}
    for name in compute:
        step = getattr(peer, name)

        def timed(*args, _step=step, _name=name):
            started = time.perf_counter()
            result = _step(*args)
            compute[_name].append(1000 * (time.perf_counter() - started))
            return result

        setattr(peer, name, timed)
    provider = SplitStepPeer(site_id=config.provider)
    provider.open_attempt(assignment, peer, config.schema())
    server, port = start_server(provider, address=listen, tls=tls)
    write_json(out / "ready.json", {"port": port, "pid": os.getpid()})
    record: dict[str, Any] = {"role": "provider", "site": config.provider, "config": asdict(config), "config_digest": config.digest,
                              "listen": listen, "port": port, "environment": environment(), "failures": []}  # fmt: skip
    deadline, total = time.monotonic() + timeout, 2 * config.batches
    try:
        while provider.frontier().completed < total:
            if time.monotonic() > deadline:
                raise TimeoutError(f"{provider.frontier().completed} of {total} steps after {timeout} s")
            time.sleep(0.05)
        time.sleep(GRACE_SECONDS)
        update = provider.backbone_update()
        torch.save(dict(update.state_dict), out / "provider-update.pt")
        record |= {"steps": total, "update_fingerprint": fingerprint(update.state_dict),
                   "compute_ms": {name: summarize(values[config.warmup:] or values) for name, values in compute.items()}}  # fmt: skip
    except Exception as error:  # noqa: BLE001 - recorded, then the process exits non-zero
        record["failures"].append(f"{type(error).__name__}: {error}")
    finally:
        server.stop(None)
    record["audit"] = audit.opened() if audit else None
    write_json(out / "provider.json", record)
    return record


# ---- owner ------------------------------------------------------------------------------------------


def tcp_rtt_ms(host: str, port: int, samples: int) -> list[float]:
    """One TCP handshake per sample: connect() returns after the SYN-ACK, one round trip."""
    times = []
    for _ in range(samples):
        started = time.perf_counter()
        with socket.create_connection((host, port), timeout=10):
            times.append(1000 * (time.perf_counter() - started))
    return times


def fresh(config: SmokeConfig) -> tuple[Institution, GaussianActivationNoise]:
    institution = Institution(config.owner, config.model(), config.settings().optimizer_at(config.learning_rate))
    settings = config.settings()
    noise = GaussianActivationNoise(settings.noise_std, derive_seed(settings.noise_seed, config.owner, config.assignment().round_number))
    return institution, noise


def reference(config: SmokeConfig, data_dir: Path, state_dir: Path) -> tuple[dict, dict, Any]:
    """The same turn in process from the same genesis: (private state, Backbone update, summary)."""
    institution, noise = fresh(config)
    peer = ComputePeer(config.model(), config.settings().optimizer_at(config.learning_rate))
    peer.load_backbone(genesis(config), "0")
    site = Site(config.owner, state_dir, data_dir)
    turn = config.assignment().as_turn(timeout=config.rpc_timeout)
    summary = train_batches(institution, peer, owner_batches(site, config.settings(), turn, institution), perturb=noise)
    return institution_state(institution), dict(peer.backbone_update().state_dict), summary


def own(config: SmokeConfig, site_dir: Path, target: str, out: Path, audit: FileAudit | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(config.threads)
    host, port = target.rsplit(":", 1)
    tls = SiteTLS.from_dir(site_dir / "certs", config.owner)
    assignment, data_dir = config.assignment(), site_dir / "data"
    record: dict[str, Any] = {"role": "owner", "site": config.owner, "provider": target, "config": asdict(config),
                              "config_digest": config.digest, "environment": environment(), "failures": []}  # fmt: skip
    record["rtt_ms"] = summarize(tcp_rtt_ms(host, int(port), config.rtt_samples))

    started = time.perf_counter()
    channel = grpc.secure_channel(target, tls.channel_credentials(), options=(*CHANNEL_OPTIONS, (TARGET_NAME_OPTION, config.provider)))
    grpc.channel_ready_future(channel).result(timeout=30)
    record["channel_setup_ms"] = 1000 * (time.perf_counter() - started)

    run = PathRun("grpc", 0, 0)
    institution, noise = fresh(config)
    clock = OwnerClock(run, institution, noise, None)
    client = SplitStepClient(grpc.intercept_channel(channel, CountingInterceptor(run)), policy=config.policy(),
                             owner_id=config.owner, provider_id=config.provider)  # fmt: skip
    turn_started = time.perf_counter()
    try:
        batches = owner_batches(Site(config.owner, out / "state", data_dir), config.settings(), assignment.as_turn(timeout=config.rpc_timeout), institution)
        summary = run_owner_attempt(institution, batches, client.attempt(assignment), clock)
    except Exception as error:  # noqa: BLE001 - recorded, then the process exits non-zero
        record["failures"].append(f"{type(error).__name__}: {error}")
        summary = None
    finally:
        client.close()
        channel.close()
    record["turn_seconds"] = time.perf_counter() - turn_started
    record["retries"], record["failures"] = run.retries, record["failures"] + run.failures
    if summary is None:
        record["audit"] = audit.opened() if audit else None
        write_json(out / "owner.json", record)
        return record

    warm = config.warmup
    record["latency_ms"] = {"forward": summarize(run.forward_ms[warm:]), "backward": summarize(run.backward_ms[warm:]),
                            "warmup_forward": run.forward_ms[:warm], "warmup_backward": run.backward_ms[:warm]}  # fmt: skip
    record["bytes_per_batch"] = bytes_summary(run, config.batches)
    record["summary"] = {"loss": summary.loss, "accuracy": summary.accuracy, "batches": summary.num_batches, "samples": summary.num_samples}

    private = institution_state(institution)
    ref_private, ref_update, ref_summary = reference(config, data_dir, out / "reference-state")
    torch.save(ref_update, out / "reference-update.pt")
    record["private"] = {"fingerprint": fingerprint(private), "reference": fingerprint(ref_private),
                         "identical": fingerprint(private) == fingerprint(ref_private), "max_abs_delta": max_abs_delta(private, ref_private)}  # fmt: skip
    record["reference"] = {"update_fingerprint": fingerprint(ref_update),
                           "summary": {"loss": ref_summary.loss, "accuracy": ref_summary.accuracy, "samples": ref_summary.num_samples}}  # fmt: skip
    record["audit"] = audit.opened() if audit else None
    write_json(out / "owner.json", record)
    return record


# ---- comparison and the local rehearsal -------------------------------------------------------------


def compare(owner_dir: Path, provider_dir: Path) -> dict:
    owner = json.loads((owner_dir / "owner.json").read_text())
    provider = json.loads((provider_dir / "provider.json").read_text())
    result: dict[str, Any] = {"config_digest": owner["config_digest"], "same_config": owner["config_digest"] == provider["config_digest"],
                              "failures": owner["failures"] + provider["failures"]}  # fmt: skip
    if result["failures"] or "private" not in owner or "update_fingerprint" not in provider:
        return result | {"passed": False}
    updated = torch.load(provider_dir / "provider-update.pt", weights_only=True)
    expected = torch.load(owner_dir / "reference-update.pt", weights_only=True)
    result["update"] = {"provider": provider["update_fingerprint"], "reference": owner["reference"]["update_fingerprint"],
                        "identical": provider["update_fingerprint"] == owner["reference"]["update_fingerprint"],
                        "max_abs_delta": max_abs_delta(updated, expected)}  # fmt: skip
    result["private"] = owner["private"]
    within = {name: result[name]["identical"] or result[name]["max_abs_delta"] <= TOLERANCE for name in ("update", "private")}
    result["within_tolerance"] = within
    result["passed"] = result["same_config"] and all(within.values())
    return result


def wait_for_file(path: Path, process: subprocess.Popen, timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file():
            try:
                return json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):  # being renamed into place
                pass
        if process.poll() is not None:
            raise RuntimeError(f"{process.args} exited {process.returncode} before writing {path}")
        time.sleep(0.1)
    raise TimeoutError(f"no {path} after {timeout} s")


def local(config: SmokeConfig, certs: Path, data_dir: Path, root: Path, provider_ip: str = "127.0.0.3") -> dict:
    """Both roles as separate processes, each from its own bundle only; the provider binds `provider_ip`, not
    127.0.0.1, so nothing can reach it through a default loopback address."""
    sites = root / "sites"
    for site in (config.owner, config.provider):
        write_bundle(certs, data_dir, site, sites, config.seed)
    config_path = root / "config.json"
    config_path.write_text(json.dumps(asdict(config)))
    module = [sys.executable, "-m", "experiments.distributed.remote_turn"]
    out = {site: root / "out" / site for site in (config.owner, config.provider)}
    common = ["--config", str(config_path), "--audit-root", str(root)]
    with (root / "provider.log").open("w") as log:
        provider = subprocess.Popen([*module, "provide", *common, "--site-dir", str(sites / config.provider),
                                     "--listen", f"{provider_ip}:0", "--out", str(out[config.provider])], stdout=log, stderr=subprocess.STDOUT)  # fmt: skip
    try:
        ready = wait_for_file(out[config.provider] / "ready.json", provider, 120)
        with (root / "owner.log").open("w") as log:
            owner = subprocess.run([*module, "own", *common, "--site-dir", str(sites / config.owner), "--provider",
                                    f"{provider_ip}:{ready['port']}", "--out", str(out[config.owner])], check=False, stdout=log, stderr=subprocess.STDOUT, timeout=600)  # fmt: skip
        provider.wait(timeout=120)
    finally:
        if provider.poll() is None:
            provider.kill()
    result = compare(out[config.owner], out[config.provider])
    audits = {role: json.loads((out[site] / f"{role}.json").read_text())["audit"] for role, site in (("owner", config.owner), ("provider", config.provider))}
    result["exit_codes"] = {"owner": owner.returncode, "provider": provider.returncode}
    result["provider_address"] = f"{provider_ip}:{ready['port']}"
    result["isolation"] = {
        role: {"opened": opened, "outside_own_bundle_and_output": [p for p in outside(opened, sites / site) if not Path(p).is_relative_to(out[site].resolve())]}
        for (role, opened), site in zip(audits.items(), (config.owner, config.provider), strict=True)
    }  # fmt: skip
    result["isolated"] = all(not entry["outside_own_bundle_and_output"] for entry in result["isolation"].values())
    write_json(root / "smoke.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Two-region data-path smoke: one owner turn through a remote provider")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("provide", "own", "local"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--audit-root", type=Path, help="record every file this process opens under this root")
    commands.choices["provide"].add_argument("--site-dir", type=Path, required=True)
    commands.choices["provide"].add_argument("--listen", required=True, help="bind address, e.g. 0.0.0.0:7443")
    commands.choices["provide"].add_argument("--out", type=Path, required=True)
    commands.choices["provide"].add_argument("--timeout", type=float, default=900.0)
    commands.choices["own"].add_argument("--site-dir", type=Path, required=True)
    commands.choices["own"].add_argument("--provider", required=True, help="host:port of the provider")
    commands.choices["own"].add_argument("--out", type=Path, required=True)
    commands.choices["local"].add_argument("--certs", type=Path, required=True)
    commands.choices["local"].add_argument("--data-dir", type=Path, required=True)
    commands.choices["local"].add_argument("--root", type=Path, required=True)
    compared = commands.add_parser("compare")
    compared.add_argument("--owner", type=Path, required=True)
    compared.add_argument("--provider", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "compare":
        result = compare(args.owner, args.provider)
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 1
    config = SmokeConfig.read(args.config)
    audit = FileAudit([args.audit_root]) if args.audit_root else None
    if args.command == "provide":
        return 1 if provide(config, args.site_dir, args.listen, args.out, args.timeout, audit)["failures"] else 0
    if args.command == "own":
        return 1 if own(config, args.site_dir, args.provider, args.out, audit)["failures"] else 0
    args.root.mkdir(parents=True, exist_ok=True)
    result = local(config, args.certs.resolve(), args.data_dir.resolve(), args.root.resolve())
    print(json.dumps({k: v for k, v in result.items() if k != "isolation"}, indent=2))
    return 0 if result["passed"] and result["isolated"] else 1


if __name__ == "__main__":
    sys.exit(main())

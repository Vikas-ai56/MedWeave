"""What every process of a cross-host deployment reads: the shared deployment record and its own host record.

`Deployment` (one JSON file, identical on every host; its SHA-256 is reported by each process) names the
run, the hospitals and their agent addresses, the leader candidate and the run's settings. `Host` (one
per host) names the site, its bind and advertised addresses, its etcd endpoint and its root directory,
under which the site's files follow one layout:

    certs/ca.crt, certs/sites/<site>.crt|key      split-step and agent identity (site_bundle)
    data/pathmnist/partition-seed<seed>/...        the site's own shard and the partition manifest
    etcd/ca.crt, etcd/clients/<site>.crt|key       etcd client identity (make_etcd_certs.sh)
    state/                                         private Head, Tail, staged and archived checkpoints
    region/                                        this hospital region's shared artifacts, unless `region_bucket`
                                                   names the region's S3 bucket (C4 `S3RegionStore`)
"""

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from coordinator.engine.adapters import PATH_CNN_V1, PATH_CNN_V2, ModelAdapter
from coordinator.engine.randomness import BATCH_V2
from coordinator.engine.turn import RunSettings
from coordinator.policy.fedavg import WEIGHTING
from coordinator.policy.spec import SyncFedAvgPolicy
from coordinator.session.driver import SessionPlan, session_manifest
from coordinator.transport.client import RetryPolicy

PRESETS = {"v1": PATH_CNN_V1, "v2": PATH_CNN_V2}


@dataclass(frozen=True)
class Deployment:
    run_id: str
    namespace: str
    agents: dict[str, str]  # hospital id -> agent host:port, as every other host dials it
    leader: str
    adapter: str = "v1"
    rounds: int = 1
    budget: int = 4
    floor: int = 3
    deadline: float = 120.0
    batch_size: int = 4
    seed: int = 0
    noise_std: float = 0.15
    base_rate: float = 1e-3
    lease_ttl: int = 3
    slot_ttl: float = 120.0
    rpc_timeout: float = 30.0

    @classmethod
    def read(cls, path: str | Path) -> "Deployment":
        return cls(**json.loads(Path(path).read_text()))

    @property
    def digest(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()

    @property
    def hospitals(self) -> tuple[str, ...]:
        return tuple(sorted(self.agents))

    @property
    def preset(self) -> ModelAdapter:
        return PRESETS[self.adapter]

    def settings(self) -> RunSettings:
        return RunSettings("adamw", 1e-4, self.seed, self.batch_size, True, 0.2, self.noise_std, self.seed, randomness=BATCH_V2)

    def plan(self) -> SessionPlan:
        return SessionPlan(self.hospitals, self.rounds, self.budget, self.base_rate)

    def manifest(self):
        policy = SyncFedAvgPolicy(WEIGHTING, self.floor, self.deadline)
        return session_manifest(self.run_id, self.hospitals, self.settings(), aggregation_policy=policy.key, adapter=self.preset)

    def retry(self) -> RetryPolicy:
        return RetryPolicy(max_sends=3, step_deadline=self.rpc_timeout, rpc_timeout=self.rpc_timeout / 3, initial_backoff=0.05, max_backoff=0.5)


@dataclass(frozen=True)
class Host:
    site: str
    root: str
    agent_listen: str  # e.g. 0.0.0.0:7400 on AWS
    split_step_listen: str  # e.g. 0.0.0.0:7443
    advertise: str  # the private name or address other hosts dial
    etcd_endpoint: str
    etcd_server_name: str | None = None
    threads: int = 1
    audit: bool = False  # record every file this process opens under `audit_root`
    audit_root: str | None = None
    region_bucket: str | None = None  # AWS: this region's shared-artifact bucket; None serves `region/`
    aws_region: str | None = None
    extra: dict[str, str] = field(default_factory=dict)

    @classmethod
    def read(cls, path: str | Path) -> "Host":
        return cls(**json.loads(Path(path).read_text()))

    def path(self, *parts: str) -> Path:
        return Path(self.root).joinpath(*parts)

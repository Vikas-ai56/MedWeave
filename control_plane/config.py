"""Static topology and configuration for the MedWeave 4-country AWS cluster."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class NodeSpec:
    name: str
    country: str
    region: str
    instance_id: str
    private_ip: str
    site_id: str | None
    role: str  # "hospital" | "witness"
    instance_type: str
    hourly_usd: float
    shared_bucket: str | None = None
    private_bucket: str | None = None
    x: float = 0.0
    y: float = 0.0


NODES: tuple[NodeSpec, ...] = (
    NodeSpec(
        name="mumbai",
        country="India",
        region="ap-south-1",
        instance_id="i-0f85b145c681df193",
        private_ip="10.10.2.5",
        site_id="inst-1",
        role="hospital",
        instance_type="c7i.xlarge",
        hourly_usd=0.1785,
        shared_bucket="medweave-mumbai-bucket-shared",
        private_bucket="medweave-mumbai-bucket-private",
        x=18.0,
        y=46.0,
    ),
    NodeSpec(
        name="singapore",
        country="Singapore",
        region="ap-southeast-1",
        instance_id="i-014aa080134b2a7ad",
        private_ip="10.20.2.246",
        site_id="inst-2",
        role="hospital",
        instance_type="c7i.xlarge",
        hourly_usd=0.1944,
        shared_bucket="medweave-singapore-bucket-shared",
        private_bucket="medweave-singapore-bucket-private",
        x=44.0,
        y=62.0,
    ),
    NodeSpec(
        name="tokyo",
        country="Japan",
        region="ap-northeast-1",
        instance_id="i-0c54815783eac6f15",
        private_ip="10.30.2.191",
        site_id="inst-3",
        role="hospital",
        instance_type="c7i.xlarge",
        hourly_usd=0.2000,
        shared_bucket="medweave-tokyo-bucket-shared",
        private_bucket="medweave-tokyo-bucket-private",
        x=78.0,
        y=24.0,
    ),
    NodeSpec(
        name="sydney",
        country="Australia",
        region="ap-southeast-2",
        instance_id="i-046e3825736e43ddf",
        private_ip="10.40.2.133",
        site_id="inst-4",
        role="hospital",
        instance_type="c7i.xlarge",
        hourly_usd=0.2112,
        shared_bucket="medweave-sydney-bucket-shared",
        private_bucket="medweave-sydney-bucket-private",
        x=82.0,
        y=78.0,
    ),
    NodeSpec(
        name="seoul",
        country="South Korea",
        region="ap-northeast-2",
        instance_id="i-01a186338c14659b3",
        private_ip="10.50.2.82",
        site_id="witness-w",
        role="witness",
        instance_type="t3.small",
        hourly_usd=0.0260,
        x=60.0,
        y=18.0,
    ),
)

NODES_BY_NAME: dict[str, NodeSpec] = {n.name: n for n in NODES}
NODES_BY_SITE: dict[str, NodeSpec] = {n.site_id: n for n in NODES if n.site_id}
HOSPITALS: tuple[NodeSpec, ...] = tuple(n for n in NODES if n.role == "hospital")
INFERENCE_REGIONS: tuple[str, ...] = tuple(n.region for n in HOSPITALS)

OPT_ROOT = Path("/opt/medweave")
IN_VPC: bool = (OPT_ROOT / "site" / "host.json").is_file() or (OPT_ROOT / "host.json").is_file()
REPO_ROOT = Path(__file__).resolve().parents[1]
CLIENT_PKI_DIR = (OPT_ROOT / "control-plane" / "pki") if IN_VPC else (REPO_ROOT / "inference-ca")
DURABLE_QUEUE_DIR = Path("/var/lib/medweave/control-plane-queue") if IN_VPC else (REPO_ROOT / ".medweave_local" / "cp-queue")
TRAINING_RUNS_DIR = Path("/var/lib/medweave/control-plane-runs") if IN_VPC else (REPO_ROOT / ".medweave_local" / "cp-runs")
RELEASE_CACHE_DIR = Path("/var/lib/medweave/control-plane-releases") if IN_VPC else (REPO_ROOT / ".medweave_local" / "cp-releases")

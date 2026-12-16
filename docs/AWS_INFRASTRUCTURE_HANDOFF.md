# MedWeave AWS Infrastructure Handoff

**Audience:** MedWeave project team
**Snapshot date:** 12 December 2026
**Purpose:** Explain the AWS environment that has been set up, how a training run flows through it, what was verified, and what remains.

> This handoff reflects the AWS setup and command output shared during the deployment session. It is not a fresh live query of the AWS account. Before making changes, confirm current resource IDs, route tables, bucket policies, and instance state in the AWS Console.

## Executive summary

The project has a five-region AWS prototype: four hospital nodes that hold separate PathMNIST training shards, plus a Seoul witness node for etcd coordination. The hospital nodes run MedWeave site agents and can exchange split-learning work over private cross-region networking. Each hospital stores its own site data and private training state in its region; shared model artifacts are replicated to the four hospital regions. A five-member etcd cluster coordinates membership and training state.

The AWS deployment completed a **small, one-round end-to-end validation**. The shared report showed four hospital contributions accepted, a model version published, and the run marked `done`. This proves that the deployed components communicated and completed that bounded run. It does **not** mean the full training campaign, full-dataset training, final evaluation, inference service, or all planned fault and scale tests are complete.

## 1. AWS topology

| MedWeave role | Region | AWS region code | Private node IP | etcd member name |
|---|---|---|---|---|
| Hospital A / `inst-1` | Mumbai | `ap-south-1` | `10.10.2.5` | `hospital-a` |
| Hospital B / `inst-2` | Singapore | `ap-southeast-1` | `10.20.2.246` | `hospital-b` |
| Hospital C / `inst-3` | Tokyo | `ap-northeast-1` | `10.30.2.191` | `hospital-c` |
| Hospital D / `inst-4` | Sydney | `ap-southeast-2` | `10.40.2.133` | `hospital-d` |
| Witness / `witness-w` | Seoul | `ap-northeast-2` | `10.50.2.82` | `witness-w` |

Each region was set up with a MedWeave VPC and public/private subnet layout, routing, security groups, and cross-region VPC peering. Hospital workloads use private addresses. The private subnets use outbound connectivity for bootstrap/package downloads; inbound access is controlled by security groups. AWS Systems Manager Session Manager is used for administrative sessions. The exact VPC IDs, subnet IDs, CIDR blocks, peering connection IDs, route-table IDs, and EC2 instance IDs should be copied from the console into the team’s resource inventory; they were not all present in the shared run output.

```mermaid
flowchart LR
  subgraph APAC[MedWeave AWS regions]
    subgraph MUM[Mumbai · ap-south-1]
      A[Hospital A / inst-1\nEC2 site agent + etcd voter\n10.10.2.5]
      SA[(Private S3 bucket\nsite shard + private state)]
      SMA[(Shared S3 bucket\nsource + shared artifacts)]
    end
    subgraph SIN[Singapore · ap-southeast-1]
      B[Hospital B / inst-2\nEC2 site agent + etcd voter\n10.20.2.246]
      SB[(Private S3 bucket)]
      SMB[(Shared S3 bucket)]
    end
    subgraph TYO[Tokyo · ap-northeast-1]
      C[Hospital C / inst-3\nEC2 site agent + etcd voter\n10.30.2.191]
      SC[(Private S3 bucket)]
      SMC[(Shared S3 bucket)]
    end
    subgraph SYD[Sydney · ap-southeast-2]
      D[Hospital D / inst-4\nEC2 site agent + etcd voter\n10.40.2.133]
      SD[(Private S3 bucket)]
      SMD[(Shared S3 bucket)]
    end
    subgraph SEL[Seoul · ap-northeast-2]
      W[Witness EC2\netcd voter only\n10.50.2.82]
    end
  end
  A <-->|private peering + mTLS| B
  A <-->|private peering + mTLS| C
  A <-->|private peering + mTLS| D
  B <-->|private peering + mTLS| C
  B <-->|private peering + mTLS| D
  C <-->|private peering + mTLS| D
  A <-->|control traffic| W
  B <-->|control traffic| W
  C <-->|control traffic| W
  D <-->|control traffic| W
  A --- SA
  A --- SMA
  B --- SB
  B --- SMB
  C --- SC
  C --- SMC
  D --- SD
  D --- SMD
```

The diagram shows the intended traffic relationships, not every AWS route-table entry. VPC peering is non-transitive: each required pair needs a direct peering connection and routes on both sides. The witness is part of the control plane; it does not hold hospital training shards or perform split-learning work.

## 2. Services and their roles

| AWS component | Role in this deployment |
|---|---|
| **Amazon VPC** | Isolated network boundary for each regional node. |
| **Public and private subnets** | Separate internet-facing routing resources from hospital instances. Hospital nodes are addressed by private IPs. |
| **Internet Gateway (IGW)** | Provides internet routing for resources in public subnets, including the NAT gateway path. It does not by itself make a private-subnet host reachable from the internet. |
| **NAT Gateway** | Lets private-subnet instances initiate outbound internet connections (for example, software/bootstrap downloads) without accepting unsolicited inbound internet connections. |
| **VPC peering** | Private IP connectivity between the regional VPCs. Routes and security-group rules must permit the required peer traffic in both directions. |
| **Security groups** | Instance-level stateful traffic controls for SSM/admin access, etcd, site-agent and split-step traffic. Review SSH sources and peer-port CIDRs in the console; do not assume a broad rule is safe just because the host is behind NAT. |
| **Amazon EC2** | Four hospital compute/site-agent nodes and one smaller-purpose witness node. The four hospitals execute local data-owner work and can provide remote backbone computation. |
| **Amazon S3** | Per-region private and shared buckets. Private buckets hold site-specific bundles/state; shared buckets distribute bootstrap/source and replicated shared artifacts. Regional S3 access is performed by the instance role or the configured download method. |
| **AWS IAM** | Human operator access and EC2 instance roles. EC2 roles provide machine credentials; do not put long-lived access keys in application files or share them in chat. |
| **AWS Systems Manager (SSM) Session Manager** | Administrative shell access to EC2 without relying on a public SSH endpoint. The nodes use the `AmazonSSMManagedInstanceCore` managed policy on their instance roles. |
| **AWS Budgets** | Spend alerting for the account/project. Budget notifications report spend; they do not stop instances or delete resources. |

The hospital-region bucket names used in the deployment commands were:

| Region | Private bucket | Shared bucket |
|---|---|---|
| Mumbai | `medweave-mumbai-bucket-private` | `medweave-mumbai-bucket-shared` |
| Singapore | `medweave-singapore-bucket-private` | `medweave-singapore-bucket-shared` |
| Tokyo | `medweave-tokyo-bucket-private` | `medweave-tokyo-bucket-shared` |
| Sydney | `medweave-sydney-bucket-private` | `medweave-sydney-bucket-shared` |

An S3 Gateway Endpoint may be used to route S3 traffic privately from a VPC. Confirm its presence and route-table associations in each region if the team intends to rely on it. S3 endpoints are regional; they do not create cross-region access by themselves.

## 3. Training and control-plane flow

```mermaid
sequenceDiagram
  participant Op as Operator
  participant S3 as Regional S3 buckets
  participant H1 as Hospital A / inst-1
  participant H2 as Hospital B / inst-2
  participant H3 as Hospital C / inst-3
  participant H4 as Hospital D / inst-4
  participant W as Seoul witness
  participant E as Five-member etcd cluster

  Op->>S3: Upload source archive, site bundles, manifests and certificates
  S3-->>H1: Hospital A fetches its site bundle and source
  S3-->>H2: Hospital B fetches its site bundle and source
  S3-->>H3: Hospital C fetches its site bundle and source
  S3-->>H4: Hospital D fetches its site bundle and source
  Note over H1,H4: Raw shard and private Head/Tail stay with the owning hospital
  H1->>E: Participate in control/coordination, authenticate with etcd client cert
  H2->>E: Participate in control/coordination, authenticate with etcd client cert
  H3->>E: Participate in control/coordination, authenticate with etcd client cert
  H4->>E: Participate in control/coordination, authenticate with etcd client cert
  W->>E: Vote/store control metadata only
  H1->>H2: Encrypted intermediate activations / split-step work when assigned
  H2-->>H1: Encrypted gradients / result for that step
  H2->>H3: Encrypted intermediate activations / split-step work when assigned
  H3-->>H2: Encrypted gradients / result for that step
  H3->>H4: Encrypted intermediate activations / split-step work when assigned
  H4-->>H3: Encrypted gradients / result for that step
  H4->>H1: Encrypted intermediate activations / split-step work when assigned
  H1-->>H4: Encrypted gradients / result for that step
  H1->>S3: Store/replicate shared model artifact to regional shared storage
  H2->>S3: Store/replicate shared model artifact to regional shared storage
  H3->>S3: Store/replicate shared model artifact to regional shared storage
  H4->>S3: Store/replicate shared model artifact to regional shared storage
```

At a high level, the site agent keeps local institution-specific data and private model layers in the hospital’s region. For a split step, the owner sends permitted intermediate values to an assigned provider; the provider computes the shared backbone segment and returns the corresponding result/gradient. Control metadata and election state go through etcd. The witness contributes a vote and metadata storage but does not become a training provider. Shared model artifacts are copied to the hospital regions so the sites can retrieve the common version.

## 4. What was installed and how code reached EC2

The deployment used a source archive made on the project computer, uploaded to S3, then downloaded and extracted on EC2. The EC2 instances were **not cloned from GitHub** during this setup.

On hospital instances, the working layout used `/opt/medweave/`:

| Path | Purpose |
|---|---|
| `/opt/medweave/app` | Extracted MedWeave source archive. |
| `/opt/medweave/venv` | Python virtual environment with project dependencies (including PyTorch and `boto3`). |
| `/opt/medweave/site` | Site-specific data shard, bundle manifest, TLS material, etcd client material, and readiness file. |
| `/opt/medweave/out` | Local service logs, PID files, and coordinator run report. |
| `/opt/medweave/deployment.json` | Shared run/deployment settings. |
| `/opt/medweave/host.json` | Host-specific identity, private IP advertise address, and regional storage settings. |

The site agent and coordinator were started with `nohup` during the run. Unlike the etcd systemd unit, those processes do not automatically come back after reboot unless a systemd service or another supervisor is added. `medweave-etcd` was enabled through systemd and is expected to auto-start after reboot. After restarting EC2, check etcd first, then restart the site agents and coordinator before another run.

## 5. Verified deployment and run evidence

### Infrastructure and control plane

- Four hospital EC2 nodes and a Seoul witness were provisioned and accessed through SSM.
- Cross-region private addressing was configured for the five nodes.
- The etcd v3.6.17 cluster was started. A health check from Mumbai returned healthy, and the `member list` output showed all five members as `started`.
- Each hospital agent had a ready marker with the expected private split-step address and the common deployment digest.
- The source and per-site bundles were downloaded from S3 onto the EC2 nodes.

### One-round training validation

The shared report for run `aws-full-4r-20261212-01` showed:

- Four hospitals registered in the deployment.
- MedWeave leader elected as `inst-3` for the run.
- Adapter `path_cnn_v1-group`, version `1`.
- One training window with all four owner contributions.
- Four attempts completed, each reporting 4 batches and 16 samples.
- All four contributions accepted; each had weight 0.25 in the published aggregation.
- Model version 1 published and final shared artifact replicated to all four hospital regions.
- Final report event: `{"kind":"done"}`.

This is evidence of the bounded AWS integration run. It is not a full-data, multi-epoch quality result. The four-batch setting was intentionally small for validation.

## 6. Current status: done vs remaining

| Area | Status | Notes |
|---|---|---|
| AWS account access, core regional VPCs/subnets, routing and peering | Set up for prototype | Confirm exact IDs, CIDRs and current routes from the account inventory before changes. |
| EC2 hospital nodes and Seoul witness | Set up | Hospital processes and etcd are installed. The app processes were launched manually with `nohup`. |
| S3 site/shared storage and initial bundles | Set up and used | Initial source, data/cert bundles and shared artifacts were transferred. Verify current bucket policy/versioning/encryption settings in the console before production use. |
| etcd membership and TLS | Started and checked | Five members were reported started; one endpoint health check succeeded. Recheck quorum after any stop/start. |
| Site-agent readiness | Verified during setup | All four hospital agents were configured with their private addresses and common deployment digest. |
| AWS one-round distributed validation | Completed | Small bounded job ended `done` with four contributions and model v1. |
| Full training campaign and model-quality evaluation | **Not complete** | Run the intended epochs/data budget after the pipeline/config is finalized; report metrics, convergence and per-site outcomes. |
| Inference deployment | **Not part of the completed AWS run** | No inference endpoint or production serving path was demonstrated. |
| Failure, scaling, WAN performance and cost campaign | **Not complete** | Measure all regional links, inject planned faults, record recovery and actual cost. |
| Automated application startup after EC2 reboot | **Not complete** | etcd is systemd-enabled; site agents/coordinator were manually launched and need a supervisor or a repeatable start runbook. |

The repository’s [distributed training plan](medweave-distributed-training-plan.md) and [distributed design](medweave-distributed-design.md) describe the broader target. Features in those documents are plans unless the code and run evidence demonstrate them.

## 7. Run flowchart and operator checklist

```mermaid
flowchart TD
  A[Finalize training code and run settings locally] --> B[Build a versioned source archive]
  B --> C[Upload archive and manifest to regional/shared S3]
  C --> D[Deploy the same release to all 4 hospital EC2 nodes]
  D --> E[Verify version, config digest, site readiness and TLS files]
  E --> F[Verify all 5 etcd members healthy and quorum available]
  F --> G[Start/restart all 4 site agents]
  G --> H[Start one coordinator process for the run]
  H --> I[Monitor coordinator report and per-site logs]
  I --> J{Run completed and artifacts replicated?}
  J -- No --> K[Stop/recover according to logs; preserve report and state]
  J -- Yes --> L[Evaluate model, save metrics and run manifest]
  L --> M[Copy evidence to team-owned storage and record AWS spend]
```

Before the next training run:

1. Finalize the pipeline and choose the intended dataset, number of rounds/epochs, batch budget, seed, adapter and evaluation plan.
2. Make a new versioned archive; do not silently replace the already-tested archive. Record its Git revision and SHA-256 in the run notes.
3. Upload the archive to the shared S3 locations used by the four hospitals. Preserve the per-site bundles and private shard paths.
4. On all four hospital nodes, deploy the same source version and confirm matching deployment/config digests. Confirm each `host.json` advertises that node’s private IP.
5. Start EC2 if stopped. Confirm `medweave-etcd` is `active (running)` on all five nodes and check endpoint health/member status from one hospital.
6. Start the four site agents and verify their `ready.json` files before starting the coordinator.
7. Start the coordinator once, from the selected coordinator host, and save `report.jsonl` and coordinator/site logs.
8. Confirm a terminal `done` event, expected accepted contributions/model version, and artifact copies in all four regions. Run the planned evaluation and record per-site and aggregate metrics.
9. Record actual AWS cost. If pausing, use **Stop** for EC2 rather than Terminate; EBS-backed etcd state is needed for restart. On resume, verify etcd quorum and relaunch the manually managed app processes.

## 8. Security and handoff notes

- Do not share root credentials, IAM access keys, private TLS keys, presigned S3 URLs, or `.env` files in chat or source control. Share this handoff and a controlled AWS resource inventory instead.
- EC2 should use instance roles for AWS API access. Human access should use the team’s approved IAM login method. Confirm attached policies and S3 scope in IAM rather than assuming every node has identical access.
- The etcd and split-step channels use separate TLS material. Keep the private keys scoped to their intended node/site and preserve the restrictive file permissions already applied.
- Security groups and network ACLs are separate controls. Verify the actual allowed source CIDRs and ports in the AWS Console; in particular review SSH and the etcd peer/client and split-step ports.
- Budget alerts are notifications, not an automatic shutdown. Check EC2 running state, NAT gateway charges, EBS, S3 storage/requests and inter-region data transfer when the project is idle.
- The system is an academic proof-of-concept. The shared run used PathMNIST test data and does not establish clinical readiness or a formal differential-privacy guarantee.

## 9. Useful project references

- [AWS readiness and cross-host evidence](distributed/aws-readiness.md)
- [Distributed training implementation plan](medweave-distributed-training-plan.md)
- [Geo-distributed architecture design](medweave-distributed-design.md)
- [Distributed progress tracker](distributed/PROGRESS.md)
- [Distributed work log](distributed/WORKLOG.md)

# T5.5 readiness: AWS prerequisites, the cross-host path, and the first billable request

Status on 2026-12-01, from `7a3696b` (T5.4) and the T5.5-readiness commit. **Nothing has been provisioned
and nothing has been spent.** This machine has no AWS profile or credentials (`~/.aws` holds an empty SSO
cache), so no account-specific call ran: no preflight, no `tofu plan`, no quota or price lookup in the
account. Every such item below is labelled **not run**.

G1, G2 and G3 stay open until their regional evidence exists.

## 1. P1–P6 against what exists

| Item | Verified | Completed locally in this change | Needs AWS (not run) |
|---|---|---|---|
| **P1** preflight: regions, quotas, instance and image availability | All five catalog regions (ap-south-1, ap-southeast-1, ap-northeast-1, ap-southeast-2, ap-northeast-2) predate AWS's 2019 opt-in regions, so they are expected to be enabled; to be confirmed by the preflight | `experiments/distributed/aws_preflight.py`: read-only (Describe/Get/List only, tests assert it). Reports per region: opt-in status, zones offering c7i.xlarge and t3.small, the On-Demand standard vCPU quota (L-1216C47A), the VPC quota (L-F678F1CE) and VPCs in use, the current Ubuntu 24.04 AMI, and the account's budgets; account id masked | `python -m experiments.distributed.aws_preflight --stage smoke-2r --profile <p> --out preflight.json` with a read-only profile |
| **P2** budget alerts, expiry tags, teardown inventory | — | Budget module (account-wide monthly cost budget, e-mail at 50 % and 100 % actual and 100 % forecast); every resource tagged through provider `default_tags` (`medweave:run`, `medweave:stage`, `medweave:owner`, `medweave:expires-at`, `Project`, `ManagedBy`); `expires_at` required and validated; `experiments/distributed/aws_inventory.py` (read-only teardown inventory by tag and by kind, tests) | Create the budget and confirm the alert e-mail arrives; run the inventory after `destroy` |
| **P3** OpenTofu: VPCs, peering, security groups, SSM, EC2, regional S3 + KMS | `tofu fmt -check` clean; `tofu init -backend=false` and `tofu validate` succeed for both stages (OpenTofu 1.13.11; hashicorp/aws 6.74.0, signed; lock file with linux_amd64, windows_amd64 and darwin_arm64 hashes) | `infra/tofu/modules/{region,node,peering,budget}`, `infra/tofu/deployment` with `smoke-2r.tfvars` (sites a, b) and `full-4r.tfvars` (a–d and w: 5 VPCs, 6 hospital + 4 witness peering links) | `tofu plan` (the AMI lookup, providers and budget need the account) |
| **P4** pinned images, per-site certificates, private names | Per-site bundles and the separate etcd PKI are exercised by the local cross-host run | `experiments/distributed/site_bundle.py` (one host's own pair, the CA, its own shard, a SHA-256 listing); `infra/pki/make_etcd_certs.sh` (etcd CA, member pairs with each voter's DNS and IP names, hospital client pairs). Peers verify the **site id** in the certificate, not an address, so private IPs serve as names and no private DNS zone is needed. Source is pinned by commit and archive SHA-256, Python dependencies by `requirements.txt` | A container image by digest (the Docker engine is not running here; the smoke uses the pinned source archive instead); pin the AMI through `ami_ids` from the first plan |
| **P5** WAN measurement matrix | The tools run on localhost | `remote_turn`: TCP-connect RTT, channel setup, per-step Forward and Backward latency, provider compute time, serialized bytes. Security groups admit ICMP echo from peers for `ping`. `overlap_bound.py`: the clock-offset bound for G3 | The ten regional paths and the five-voter control matrix |
| **P6** two-region smoke, then four sites + witness | Local rehearsals of both (§3, §4) | `remote_turn` (two hosts); `coordinator.agent` (site agent, `site_main`, cross-host `coordinator_main`) and `experiments/distributed/cross_host` (four sites and the witness, isolated) | Everything on AWS |
| **T0.8** one-round Flower smoke | **Closed:** `run_local.sh --run-config "num-rounds=1"` ended `finished:completed`, exit 0, twice | — | — |

## 2. One assignment, traced: what was same-host and what replaces it

The trace follows `r1-inst-1/1` (owner inst-1, provider inst-2) through one synchronous round.

| # | Step (code) | T5.3/T5.4 dependency | Cross-host path |
|---|---|---|---|
| 1 | Leadership and fence (`EtcdControlStore.acquire_leadership`) | Plaintext etcd client on `127.0.0.1` (`grpc.insecure_channel`) | `EtcdTLS`: mutual TLS on the etcd client API with its own PKI; each host talks to its own voter's private address |
| 2 | Genesis and `open_run` (`SessionDriver.open` → `ArtifactStore.replicate`) | `LocalRegionStore` directories under one shared `root/regions/` | `RemoteRegionStore` through each hospital's agent (locally); on AWS the agent serves the site's regional bucket (`S3RegionStore`). Still three verified hospital regions |
| 3 | Assignment and window (`round_assignments`, `ControlStore.assign`, `SyncBackboneFedAvg.open`) | none beyond step 1 | unchanged, over TLS etcd |
| 4 | Slot pair reservation (`EtcdSlotLedger`) | plaintext etcd | `EtcdSlotLedger(tls=...)` |
| 5 | Dispatch to the provider (`hospital.provide`) | The T5.3 bridge: pickled calls over `multiprocessing.connection` on a loopback listener, authkey handed over in a shared `ready/` directory | `RemoteSite.provide` → `SiteAgent.Provide` over mutual TLS. Only the **live leader's** certificate may call it, and only for the assignment the store recorded for that attempt, still `open`, at the leader's current epoch |
| 6 | Provider loads the parent (`Hospital.provide` → `artifacts.read`) | Shared region directories | Own region locally, the other three through their agents (AWS: buckets) |
| 7 | Owner trains through the provider (`Hospital.own`, split-step gRPC) | Provider address hard-coded as `127.0.0.1:<port>` | `Hospital(listen=, advertise=)`: binds `0.0.0.0` (or a host address), advertises its private address; split-step mTLS as since T3.4 |
| 8 | Update to the coordinator (`deliver_update`) | Bridge | `SiteAgent.DeliverUpdate` (leader only, recorded assignment) |
| 9 | Offer, schema checks, replication, admission (`SyncBackboneFedAvg.offer`) | Shared directories | Regions through agents / buckets; admission in etcd |
| 10 | Freeze, merge, publish | Shared directories | Same as 9; the publication commits in one etcd transaction |
| 11 | Private settlement (`Hospital.reconcile`) | Bridge call; the hospital read outcomes on its own etcd connection | `SiteAgent.Reconcile`; the hospital reads outcomes from its own TLS etcd connection |
| 12 | Process control and observation | One launcher starts every process, kills by `Popen` handle, reads ready files from a shared directory, calibrates clocks through the bridge | Each host is started on its own host (SSM on AWS); `ready.json` in the host root; `Clock`, `Audit`, `Layout` through the agent; faults by stopping a host's process (G4) |

What still depends on one machine, by design of the local rehearsal: all hosts share one CPU and one
clock; the launcher (the operator) reads published objects from a region directory and computes the
same-work reference from the original data; local etcd member certificates also name `127.0.0.1`,
because on one machine a member dials its peers from `127.0.0.1` and etcd checks the dialling member's
source address. The T5.3/T5.4 `four_process` harness keeps its loopback bridge; it remains the evidence
path for those milestones and is not used across hosts.

## 3. Local rehearsal of the cross-host path (four sites and the witness)

`python -m experiments.distributed.cross_host --data-dir .medweave_local/t21-data --certs .medweave_local/t53/certs --out <dir> --budget 4`

- **Hosts:** `hosts/inst-1..4` on 127.0.0.11–14 and `hosts/witness-w` on 127.0.0.15. Each holds only what
  that host would receive: its own certificate pair and the CA, its own shard and the partition manifest,
  its etcd member and client pairs, `state/` and `region/`. The witness holds the etcd CA, its member pair
  and its etcd data. The operator's etcd CA key stays in `operator/`.
- **Processes:** five TLS etcd voters, four `site_main` processes (agent and split-step on the host's own
  address), and `coordinator_main` on inst-3's host with inst-3's credentials only.
- **Run 20261201T120335 (real PathMNIST, 4 batches per owner, v1):** published v1, `complete`, all four
  included. Verified copies were found in all four regions, and the object's SHA-256 matched. The
  published Backbone, the four private checkpoints, the cursors (4 each) and the private layer layout all
  equal the same-work reference. Settlement promoted all four.
- **Each host read only its own files.** Each site's `open` audit, under the deployment root, lists only
  paths in its own host directory: its own certificate pair, its own shard and the manifest, its own etcd
  client pair, its own region, and its own committed and pending checkpoints. The coordinator opened only
  inst-3's certificates, etcd pair and its report: no data and no private state. No region holds anything
  outside `runs/<run>/`.
- **The witness holds control metadata only.** Its directory: `etcd/ca.crt`, `etcd/members/witness-w.*`,
  `etcd-data/` and `etcd.log`. The keyspace held 25 records, all JSON, the largest 1,401 bytes. There are
  no tensors, and no shard or checkpoint is on that host.
- **Refused:**
  - etcd without TLS (`UNAVAILABLE`);
  - etcd with a hospital's split-step certificate (`UNAVAILABLE`: another CA);
  - a hospital agent with the witness's certificate (handshake refused);
  - `Provide` from a hospital that is not the leader (`PERMISSION_DENIED`).
- Tests: `tests/unit/session/test_cross_host.py` (live, synthetic data) and
  `tests/unit/agent/test_site_agent.py`, which covers the authorization matrix, the wire format, region
  keys, and refusal of a foreign-CA certificate over real TLS.

## 4. Two-region smoke: the evidence, defined before provisioning

**What it can prove and what it cannot.** Two hospital regions carry the data path. They cannot publish a
model version: publication needs three verified hospital regions, and `ArtifactStore` refuses fewer than
three destinations ("needs at least 3 hospital regions"), so even genesis cannot be published. The smoke
therefore uses no session driver, control store or artifact store. It is one owner turn from a
deterministic genesis, built by both sides from the shared config.

**Run:** owner inst-1 in ap-south-1, provider inst-2 in ap-southeast-1, over their peering link and private
addresses. Config: v1, 60 batches of 64, batch-v2, two torch threads, 3 warm-up batches, 50 RTT samples.
```
provider (B): python -m experiments.distributed.remote_turn provide --config smoke.json --site-dir /opt/medweave/site --listen 0.0.0.0:7443 --out /opt/medweave/out --audit-root /opt/medweave
owner (A):    python -m experiments.distributed.remote_turn own --config smoke.json --site-dir /opt/medweave/site --provider <B private IP>:7443 --out /opt/medweave/out --audit-root /opt/medweave
              ping -c 50 <B private IP> ; (on B) ping -c 50 <A private IP>
operator:     python -m experiments.distributed.remote_turn compare --owner <A out> --provider <B out>
```

| # | Evidence | Pass criterion |
|---|---|---|
| E1 | A real remote mTLS training turn: 60 batches, 120 steps, across regions, with retries and failures counted | Both processes exit 0; no failures |
| E2 | State comparison: the owner's private state against its in-process reference, compared on the owner's host (private state never leaves A); the provider's Backbone update against the reference update | Identical fingerprints, or every element within 1e-5 (`TOLERANCE`, provisional) with both deltas recorded |
| E3 | RTT: 50 TCP-connect samples A→B and 50 ICMP echoes each way | min, p50 and p95 recorded |
| E4 | Bytes: serialized gRPC request and reply bytes per batch, each direction, against raw tensor bytes | Recorded (TLS and TCP overhead not counted, as in T3.7) |
| E5 | Step latency: Forward and Backward p50 and p95 at the owner, after warm-up, against provider compute p50 and p95 | Recorded; network share = latency − compute |
| E6 | Channel setup (TCP, TLS, HTTP/2 to ready) | Recorded |
| E7 | No publication: on A, `ArtifactStore` over the two regions | Refused with "needs at least 3 hospital regions" |
| E8 | Isolation: each process's `open` audit | Only its own bundle and output; the provider opens no data |
| E9 | Teardown: `tofu destroy`, then `aws_inventory` | Exit 0: nothing remains; KMS keys listed as `scheduled` |

**Localhost baseline (this machine, real shards, 12 batches of 64, two processes, provider on 127.0.0.3):**
- update and private state hash-identical to the reference;
- TCP RTT p50 0.30 ms; channel setup 55 ms;
- Forward p50 63 ms (p95 95 ms) and Backward p50 71 ms (p95 83 ms), against provider compute of 11 and
  17 ms;
- 3,211,443 bytes owner→provider and 3,211,439 bytes back per batch (3,211,264 of them tensor bytes).

## 5. Four-region overlap: a conservative lower bound under clock uncertainty

Each hospital stamps owner batch work on its own `time.monotonic()`. Implemented in
`experiments/distributed/overlap_bound.py` and tested:

1. **Calibrate.** The reference clock is the leader's host. It calibrates every hospital through the
   agent's `Clock` before the round, every 10 s during it, and after it. Each calibration keeps the
   fastest of 40 round trips: the offset at the round trip's midpoint ± half its RTT.
2. **Bound the drift between calibrations.** A host clock may drift from the reference by at most `slew`
   (default 500 ppm). Every host runs chrony with `maxslewrate 500`, set and checked in the runbook. Two
   successive calibrations that differ by more than the slew and their bounds allow void the bound for
   that run (`check_slew`).
3. **Map events.** An event at host time `r` between calibrations i and i+1 happened at reference time
   within `[r − hi, r − lo]`. Here `[lo, hi]` is the hull of both calibrations' ranges, each widened by
   `slew` times its distance from the event.
4. **Bound the overlap.**
   lower bound = min over owners of (finish − hi) − max over owners of (start − lo).
   A positive value proves four-owner overlap. The point estimate is reported beside it, never instead of
   it. On one host (T5.3) the bounds are tens of µs; across Asia-Pacific regions they are about half the
   round trip to the leader's host, on the order of 10–70 ms. The 1-second-scale overlaps measured
   locally would still be proven.

## 6. Repeatable deployment and teardown

```
tofu -chdir=infra/tofu/deployment workspace select -or-create smoke-2r
tofu -chdir=infra/tofu/deployment init -var-file=smoke-2r.tfvars
tofu -chdir=infra/tofu/deployment plan -var-file=smoke-2r.tfvars -var run_id=<id> -var expires_at=<UTC> \
     -var owner=<owner> -var alert_email=<email> -out smoke-2r.tfplan          # read-only; needs credentials
tofu -chdir=infra/tofu/deployment apply smoke-2r.tfplan                          # BILLABLE: needs approval
...
tofu -chdir=infra/tofu/deployment destroy -var-file=smoke-2r.tfvars -var run_id=<id> ...   # teardown
python -m experiments.distributed.aws_inventory --run <id> --regions ap-south-1 ap-southeast-1   # exit 0 = clean
```
The state stays local on the operator's machine (`infra/tofu/deployment/terraform.tfstate.d/<workspace>/`,
ignored by `infra/tofu/.gitignore`, never committed). Providers
iterate over the whole site catalog, so dropping a site never removes the provider that must destroy its
resources.

## 7. Request: the first billable stage only (smoke-2r)

**Decision requested:** approve `tofu apply` of `infra/tofu/deployment` with `smoke-2r.tfvars`, run the smoke
in §4, then destroy. Nothing else (no four-region stage, no image registry).

| Item | Detail |
|---|---|
| Regions | ap-south-1 (Mumbai, inst-1, owner) and ap-southeast-1 (Singapore, inst-2, provider); budget in us-east-1 (global service) |
| Compute | 2 × EC2 c7i.xlarge (4 vCPU, 8 GiB), On-Demand Linux, Ubuntu 24.04, 30 GiB gp3 root encrypted with the EBS default key, IMDSv2, SSM only (no SSH, no inbound internet rule) |
| Network | 2 VPCs (10.10/16, 10.20/16), 1 subnet each, internet gateway for egress only, public IPv4 per instance for egress (no NAT gateway, no interface endpoints), 1 cross-region peering link with routes both ways, security groups admitting 7400, 7443, 2380 and ICMP only from the peer CIDR |
| Storage and keys | Per region: private bucket (SSE-KMS, site key, own role only) and shared bucket (SSE-S3, run's hospital roles); 2 KMS keys (7-day deletion window) |
| IAM | One role and instance profile per host: SSM core, own private bucket and key, the run's shared buckets |
| Budget | `medweave-<run>`: USD 10 monthly, account-wide, e-mail at 50 % and 100 % actual and 100 % forecast. Billing data lags by hours, so the budget is a backstop: expiry and teardown are the controls |
| Tags | `Project=medweave`, `ManagedBy=opentofu`, `medweave:run`, `medweave:stage=smoke-2r`, `medweave:owner`, `medweave:expires-at` = apply time + 6 h |
| Expected runtime | apply 5–10 min; bootstrap (apt, AWS CLI, Python venv, CPU torch) about 10 min; smoke about 2 min (60 batches at roughly 0.2–0.4 s with an RTT of about 60 ms, plus the reference); collection 5 min; destroy 5–10 min; inventory 1 min. **About 45–60 min, capped at 3 h; expiry 6 h** |
| Teardown | `tofu -chdir=infra/tofu/deployment destroy -var-file=smoke-2r.tfvars -var run_id=<id> ...` (buckets have `force_destroy`) |
| Teardown verified by | `python -m experiments.distributed.aws_inventory --run <id> --regions ap-south-1 ap-southeast-1` exits 0. It finds nothing tagged with the run and no instance (other than terminated), volume, VPC, peering, bucket, IAM role or budget of the run; KMS keys show as `PendingDeletion` only. The output is recorded in WORKLOG |

**Estimated cost (list prices from third-party aggregators, collected 2026-12-01; confirm in the AWS
Pricing Calculator or the account before approving):**

| Line | Assumption | Estimate |
|---|---|---|
| EC2 | c7i.xlarge at about $0.1785/h (Mumbai) and $0.2058/h (Singapore), 3 h each | $1.15 |
| EBS | 2 × 30 GiB gp3 at about $0.10/GiB-month, 3 h | $0.03 |
| Public IPv4 | 2 addresses at $0.005/h, 3 h | $0.03 |
| KMS | 2 keys at $1/month; worst case charged through the 7-day deletion window | ≤ $0.47 |
| Inter-region transfer | 60 batches × about 6.4 MB ≈ 0.4 GB at about $0.08–0.09/GB (sources disagree; possibly $0.02) | ≤ $0.04 |
| S3, SSM, budget | Bundles of tens of MB, a few hundred requests; Session Manager sessions to EC2 have no charge; a budget without actions is expected to be free (confirm) | < $0.05 |
| **Total** | Expected run, about 1 h | **about $1** |
| **Worst case before expiry** | Left running to the 6 h expiry | **about $3** |

Approval covers only this stage. The four-region run (full-4r: four c7i.xlarge, one t3.small, five
regions, ten peering links) will come as a separate request with its own estimate.

Sources for the prices: [Mumbai c7i.xlarge](https://trucost.cloud/instances/ec2/ap-south-1/c7i.xlarge),
[Singapore c7i.xlarge](https://cloud.cloudquell.com/aws/ec2/c7i.xlarge/ap-southeast-1/),
[inter-region transfer](https://redresscompliance.com/aws-inter-region-transfer-costs-multiregion),
[AWS EC2 pricing](https://aws.amazon.com/ec2/pricing/on-demand/).

# T5.5 readiness: AWS prerequisites, the cross-host path, and the first billable request

Status on 2026-12-02 (P1 offline preparation, on top of `14f3514`). **Nothing has been provisioned and
nothing has been spent.** This machine still has no AWS profile (no `~/.aws/config`, no AWS CLI, no
`AWS_*` variables), so no account call has run: no preflight, no `tofu plan`, no quota lookup. Those items
are labelled **not run**. Prices are now AWS's own public price list (§7), which needs no account.

G1, G2 and G3 stay open until their regional evidence exists.

## 1. P1–P6 against what exists

| Item | Verified | Completed locally in this change | Needs AWS (not run) |
|---|---|---|---|
| **P1** preflight: regions, zones, images, quotas | Fake-client tests (`tests/unit/experiments/test_aws_scripts.py`): only Describe/Get/List calls are made; a check the profile cannot answer is `unknown`, never a pass | `experiments/distributed/aws_preflight.py --stage smoke-2r` checks per site: region opt-in; the zones offering c7i.xlarge **by zone id** (pins the first in sorted order); the current Ubuntu 24.04 AMI from Canonical's public SSM parameter, verified with `DescribeImages` (owner 099720109477, x86_64, available, EBS root) and pinned; vCPU headroom = On-Demand standard quota (L-1216C47A) − vCPUs of running and pending standard-family On-Demand instances, needing 4; VPC (L-F678F1CE) and internet gateway (L-A4707A72) headroom ≥ 1. Writes a local pins file (`*.pins.tfvars.json`, ignored by Git) that `tofu plan` requires: the deployment no longer looks up zones or AMIs itself | **Not run**: needs a read-only profile (§8) |
| **P2** budget alerts, expiry tags, teardown inventory, cutoff | `aws_inventory` reads every page of every list (a leftover on a later page is found; mutation-checked) and reports a failed call under `errors`, which makes the run not clean. The watchdog's timing, retries and refusals are tested with an injected clock and runner | Budget module; `default_tags` with `medweave:expires-at`; `aws_inventory`; `experiments/distributed/teardown_watchdog.py`; an on-host deadline in the first-boot script (§7.1) | Create the budget and confirm the alert e-mail; run the inventory after destroy |
| **P3** OpenTofu: VPCs, peering, security groups, SSM, EC2, regional S3 + KMS | `tofu fmt -check`, `init -backend=false` and `validate` pass (OpenTofu 1.13.11, hashicorp/aws 6.74.0). `validate` does not evaluate a stage's locals, so `tests/unit/experiments/test_tofu_config.py` asks `tofu console` for them: it caught a string `<` in the peering pairs (fixed: smoke-2r = `a-b`; full-4r = the 6 hospital pairs and 4 witness links), checks a stage without pins is refused, and parses the rendered first-boot script | `infra/tofu/modules/{region,node,peering,budget}`, `infra/tofu/deployment` with `smoke-2r.tfvars` and `full-4r.tfvars`; `ami_ids`, `availability_zone_ids` and `max_runtime_minutes` are required | `tofu plan` for smoke-2r (needs the account) |
| **P4** pinned images, per-site certificates, private names | Per-site bundles and the separate etcd PKI are exercised by the local cross-host run | `experiments/distributed/site_bundle.py` (one host's own pair, the CA, its own shard, a SHA-256 listing); `infra/pki/make_etcd_certs.sh` (etcd CA, member pairs with each voter's DNS and IP names, hospital client pairs). Peers verify the **site id** in the certificate, not an address, so private IPs serve as names and no private DNS zone is needed. Source is pinned by commit and archive SHA-256, Python dependencies by `requirements.txt` | A container image by digest (the Docker engine is not running here; the smoke uses the pinned source archive instead); the AMI is pinned by the P1 pins file |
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

The operator's machine needs OpenTofu 1.13.11, the AWS CLI v2 (sign-in only) and
`pip install -r infra/requirements-operator.txt` (boto3, pinned). Credentials stay in the AWS CLI's own
cache; nothing below writes them, and the budget e-mail is passed as `TF_VAR_alert_email`, never on a
command line or in a file.
```
# read-only profile (P1, plan)
python -m experiments.distributed.aws_preflight --stage smoke-2r --profile medweave-readonly \
    --out .medweave_local/aws/preflight-smoke-2r.json --pins .medweave_local/aws/smoke-2r.pins.tfvars.json
# run.tfvars.json (local): {"run_id": "<id>", "expires_at": "<apply + 6 h, UTC>", "owner": "<owner>"}
tofu -chdir=infra/tofu/deployment workspace select -or-create smoke-2r
tofu -chdir=infra/tofu/deployment init -var-file=smoke-2r.tfvars
tofu -chdir=infra/tofu/deployment plan -var-file=smoke-2r.tfvars -var-file=<pins> -var-file=<run> -out=<local>/smoke-2r.tfplan
sha256sum <local>/smoke-2r.tfplan                      # the approval names this digest
# deploy profile, only after approval
python -m experiments.distributed.teardown_watchdog --stage smoke-2r --run <id> --minutes 180 \
    --var-file <pins> --var-file <run> --profile medweave-deploy --log <local>/watchdog.log   # detached, BEFORE apply
tofu -chdir=infra/tofu/deployment apply <local>/smoke-2r.tfplan                             # BILLABLE
...  the smoke (§4)  ...
tofu -chdir=infra/tofu/deployment destroy -var-file=smoke-2r.tfvars -var-file=<pins> -var-file=<run>
python -m experiments.distributed.aws_inventory --run <id> --regions ap-south-1 ap-southeast-1   # exit 0 = clean
```
On Windows the watchdog is started detached with `Start-Process -WindowStyle Hidden` (the same command),
so closing the terminal does not stop it. The state stays local (`terraform.tfstate.d/<workspace>/`,
ignored). Providers iterate over the whole site catalog, so dropping a site never removes the provider
that must destroy its resources.

## 7. Request: the first billable stage only (smoke-2r)

**Scope: one remote turn and its measurements (E1–E9 in §4), nothing else.** Two hospital regions cannot
publish a model: durability needs three verified hospital regions, and `ArtifactStore` refuses fewer
(E7 records that refusal). No session driver, control store, four-region stage or image registry.

### 7.1 The three-hour cutoff: what actually destroys resources

| Layer | Who or what | When | Removes | Survives a failed run or launcher? | Depends on |
|---|---|---|---|---|---|
| 1. Normal teardown | the operator | after the evidence, about 1 h in | everything (`tofu destroy`), checked by `aws_inventory` | — | the operator |
| 2. **Teardown watchdog** | `teardown_watchdog.py`, started on the operator's machine **before** `apply` | start + 180 min on the wall clock (a machine that wakes late fires at once) | everything: `tofu destroy`, then `aws_inventory`; 3 attempts, 2 and 4 min apart, because the tagging API lists deleted resources for a while; logs `not clean` and exits 2 if it never is | **yes**: it watches only the clock, and destroy is idempotent, so it also fires harmlessly after a normal teardown | the machine awake and online; the deploy profile's sign-in session still valid at the deadline (confirm the IAM Identity Center session length at sign-in); the local state |
| 3. **On-host deadline** | each EC2 host: the first lines of its first-boot script write boot + `max_runtime_minutes` (180) to `/etc/medweave-deadline`; a systemd timer checks it every minute and powers off | first boot + 180 min (a few minutes after layer 2, since boot follows `apply`) | the instance, its root volume (`delete_on_termination`) and its public IPv4 address: `instance_initiated_shutdown_behavior = "terminate"` turns the power-off into termination | **yes**: no operator, no credentials, no network; survives reboots; training processes cannot stop it (only root through SSM can) | the first-boot script running. It leaves the VPCs, peering, buckets, KMS keys, IAM and budget, which together cost about $0.003/h (keys and stored bytes) until a destroy |
| — `medweave:expires-at` tag | a label: apply + 6 h | — | **nothing**. No automation reads it; the inventory and a person use it to see what is overdue | — | — |
| — Budget alert | AWS Budgets e-mail at 50 % / 100 % of $10 actual and 100 % forecast | when billing data arrives, hours late | **nothing**. It reports; it never stops or deletes | — | someone reading the e-mail |

If the watchdog fails (machine off, session expired), layer 3 still ends all compute at boot + 180 min;
what is left waits for a person to run destroy and the inventory, priced below as delayed teardown.

### 7.2 Resources (smoke-2r)

| Item | Detail |
|---|---|
| Regions | ap-south-1 (Mumbai, inst-1, owner) and ap-southeast-1 (Singapore, inst-2, provider); budget in us-east-1 (global service) |
| Compute | 2 × EC2 c7i.xlarge (4 vCPU, 8 GiB), On-Demand Linux, **AMI pinned by the preflight** (Ubuntu 24.04, Canonical), **zone pinned by id**, 30 GiB gp3 root encrypted, IMDSv2, SSM only (no SSH, no inbound internet rule), terminates itself 180 min after first boot |
| Network | 2 VPCs (10.10/16, 10.20/16), 1 subnet each, internet gateway for egress only, public IPv4 per instance (no NAT gateway, no interface endpoints), 1 cross-region peering link, security groups admitting 7400, 7443, 2380 and ICMP only from the peer CIDR |
| Storage and keys | Per region: private bucket (SSE-KMS, site key, own role only) and shared bucket (SSE-S3); 2 KMS keys (7-day deletion window) |
| IAM | One role and instance profile per host: SSM core, own private bucket and key, the run's shared buckets |
| Budget | `medweave-<run>`: USD 10 monthly, account-wide, notifications only (no actions) |
| Tags | `Project=medweave`, `ManagedBy=opentofu`, `medweave:run`, `medweave:stage=smoke-2r`, `medweave:owner`, `medweave:expires-at` = apply + 6 h |
| Expected runtime | apply 5–10 min; bootstrap about 10 min; smoke about 2 min; collection 5 min; destroy 5–10 min; inventory 1 min: **about 45–60 min. Maximum 180 min (watchdog); compute ends by first boot + 180 min (on host)** |

### 7.3 Estimate from AWS's public price list

Source: `https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/<offer>/current/<region>/index.csv`, read by
`experiments/distributed/aws_pricing.py` on 2026-12-02. Every rate matched exactly one row.

| Offer | Version (published) |
|---|---|
| AmazonEC2 | 20261201195509 (2026-12-01) |
| AmazonVPC | 20261130182728 (2026-11-30) |
| AmazonS3 | 20261129213300 (2026-11-29) |
| awskms | 20261125150214 (2026-11-25) |
| AWSDataTransfer | 20261119105841 (2026-11-19) |

| Rate | Mumbai (ap-south-1) | Singapore (ap-southeast-1) |
|---|---|---|
| c7i.xlarge On-Demand Linux | $0.1785/h | $0.2058/h |
| gp3 storage | $0.0912/GB-month | $0.096/GB-month |
| In-use public IPv4 | $0.005/h | $0.005/h |
| KMS key | $1/key-month (not billed while pending deletion) | $1/key-month |
| KMS requests | $0.03 per 10,000 | $0.03 per 10,000 |
| S3 Standard | $0.025/GB-month; $0.005 per 1,000 PUT; $0.004 per 10,000 GET | same |
| Transfer to the peer region | $0.086/GB | $0.09/GB |
| Internet egress | $0.1093/GB | $0.12/GB |

Assumptions per site: 30 GB disk; 0.1 GB in buckets (the 53 MB shard, source, certificates); 0.5 GB to
the peer (63 batches × 3.2 MB each way is 0.2 GB); 0.2 GB to the internet; 1,000 KMS requests; 200 PUT and
200 GET. Month prices are prorated over 730 h. Free tiers are ignored, so these are upper bounds. Budgets
without actions and Session Manager sessions to EC2 have no charge.

| Scenario (both sites) | EC2 | EBS | Public IPv4 | KMS | S3 | Transfer | **Total** |
|---|---|---|---|---|---|---|---|
| Expected: 1 h, destroyed by the operator | $0.384 | $0.008 | $0.010 | $0.009 | $0.002 | $0.134 | **$0.55** |
| Cutoff: 3 h, destroyed by the watchdog | $1.153 | $0.023 | $0.030 | $0.014 | $0.002 | $0.134 | **$1.36** |
| Watchdog failed: hosts end at 3 h 15 min, destroy a day later | $1.249 | $0.025 | $0.033 | $0.081 | $0.002 | $0.134 | **$1.52** |
| Watchdog failed: destroy a week later | $1.249 | $0.025 | $0.033 | $0.475 | $0.003 | $0.134 | **$1.92** |

If every cutoff failed, each further hour of both hosts costs $0.40. The record with SKUs, rate codes and
the SHA-256 of each file read stays local (`.medweave_local/pricing/smoke-2r-20261202.json`).

**Teardown verified by** `aws_inventory --run <id> --regions ap-south-1 ap-southeast-1` exiting 0: nothing
tagged with the run; no instance other than terminated; no volume, VPC, peering, bucket, IAM role,
instance profile or budget of the run; KMS keys only as `scheduled`; and no check left unanswered. The
output goes into WORKLOG.

Approval covers only this stage. The four-region run (full-4r) comes as a separate request with its own
plan and estimate.

## 8. Sign-in needed for P1

1. Install the AWS CLI v2 (the Windows MSI from AWS; it needs administrator rights).
2. `aws configure sso --profile medweave-readonly`, choosing the account and the AWS managed
   **ReadOnlyAccess** permission set (or a role with only that policy). It asks for the access portal URL
   and its region; the SSO session it creates lets the CLI refresh credentials.
3. `aws sso login --profile medweave-readonly`, in the browser.

Then P1, the pins file and the saved plan run with `--profile medweave-readonly`. A separate
`medweave-deploy` profile is needed only after approval, for `apply`, the watchdog and `destroy`.

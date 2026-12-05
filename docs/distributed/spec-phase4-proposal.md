# Proposal: SPEC amendment for phase 4 (geo-distributed training)

**Status:** Proposed — for review by all four members (SPEC §3.5). Nothing here is in effect.
`SPEC.md` and `global_rules.md` stay unchanged until every member approves.
**Author:** Member 2 · **Date:** 2026-11-29 · **Plan:** [medweave-distributed-training-plan.md](../medweave-distributed-training-plan.md)

## Why the spec has to change

The phase 4 training plan is the next step agreed for the project, but it conflicts with the
current spec and rules. Building it without an amendment would break our own rules.

| Where | Current text | Conflict with phase 4 |
|---|---|---|
| SPEC §1.7 | Excludes "Kubernetes or large-scale cloud deployment", "Complex fault-tolerance infrastructure", "Extensive benchmarking" | Phase 4 deploys to five AWS regions, survives leader and region failures, and measures eight properties |
| SPEC §2.1 | "The coordinator is trusted … The architecture is not coordinator-free." | No fixed coordinator: any hospital can be elected |
| SPEC §2.4 | "Training is sequential." | All available hospitals train concurrently; sequential stays the baseline |
| SPEC §2.5, §5.3, §9 | Flower orchestrates training and holds Backbone state | Flower becomes the baseline only (P3) |
| SPEC §2.6, §5.4 | Custom HTTP through a trusted relay; same local network | Direct owner–provider gRPC with mutual TLS across regions (P2) |
| SPEC §5.5 | Single laptop → four laptops → hybrid fallback | Adds a four-region AWS deployment with a fifth witness region (P4) |
| global_rules §2 | No "complex swarm consensus … or production infrastructure unless explicitly required by the specification" | etcd consensus and AWS infrastructure (P1, P4) |
| DECISIONS 2026-11-13 | Mutual TLS rejected | Every node now serves RPCs, so peers must authenticate each other (P2) |

## Proposed decisions

Full entries, with rejected alternatives and risks, are in [DECISIONS.md](../DECISIONS.md) under
2026-11-29, each marked **Proposed**.

| ID | Decision | One-line reason |
|---|---|---|
| **P1** | **etcd** (five voters) for coordination: elections, leases, transactions, durable metadata. The MedWeave coordinator is elected from the four hospitals and fences every write with its epoch. | Mature WAN consensus instead of writing and proving our own Raft |
| **P2** | **gRPC/Protobuf** over persistent mutual-TLS channels for training traffic, directly between data owner and compute provider. No relay in the distributed path. | One hop instead of two, reused connections, typed and deduplicated messages; `grpcio` already ships with Flower |
| **P3** | **Flower stays as the baseline.** The current sequential Flower run is kept unchanged and runnable; every distributed result is compared against it. | A fixed "before" for every measurement, without tying failover to Flower's restart behaviour |
| **P4** | **AWS topology with a witness:** hospitals in Mumbai, Singapore, Tokyo and Sydney; a fifth, metadata-only etcd voter in Seoul. The witness votes and stores control metadata only — no data, models, training, serving, or MedWeave leadership. | Five voters tolerate two failures and keep a majority through a 2–2 hospital split |

## Proposed spec text

If approved, these edits go into `SPEC.md` and `global_rules.md` in one commit that references this
proposal.

**§1.7** — add after the list:

> Phase 4 (§6) lifts the exclusions on cloud deployment, fault-tolerance infrastructure and
> benchmarking for the distributed training track only. Production hospital deployment, real patient
> data, clinical claims and formal privacy remain excluded.

**§6** — add a new phase after Phase 3:

> ## Phase 4 — Geo-distributed training
>
> **Objective:** Train the shared Backbone with four hospitals in four AWS regions, concurrently and
> without a fixed coordinator, and measure reliability, availability, concurrency, scalability,
> efficiency, priority and load balancing against the Phase 1–3 system.
>
> **Architecture:**
> - Coordination: a five-voter etcd cluster (four hospital regions plus a metadata-only witness).
>   One hospital is elected MedWeave coordinator; every assignment, admission and commit is an etcd
>   transaction that checks the current leader record and epoch. The coordinator never relays tensors.
> - Training traffic: direct gRPC between data owner and compute provider over mutual TLS. Requests
>   carry run, task, attempt and sequence; duplicates return the stored reply without a second
>   optimizer step; stale or out-of-order messages are rejected.
> - Model state: content-addressed Backbone versions written to three hospital regions before the
>   commit is recorded. Institution Head/Tail checkpoints are staged and promoted only after the
>   commit they belong to.
> - Training mode: concurrent same-base rounds with Backbone averaging; sequential training is the
>   baseline.
> - Baseline: the Phase 1–3 Flower system stays unchanged and runnable.
>
> **Trust model:** Hospitals are honest-but-curious peers. The elected coordinator sees metadata only.
> No Byzantine tolerance and no formal privacy guarantee are claimed.
>
> **Acceptance:** the gates G0–G5 in `docs/medweave-distributed-training-plan.md`.

**§2.1, §2.4, §2.5, §2.6, §5.4, §5.5** — add one line to each: "Phase 4 changes this; see §6 Phase 4."
The Phase 1–3 text stays as the description of the baseline.

**global_rules §2** — add:

> Phase 4 explicitly requires etcd consensus and AWS infrastructure for the distributed training track.

## What all four members need to approve

Tick each box with your member number when you agree. Any objection blocks that item.

| # | Item | M1 | M2 | M3 | M4 |
|---|---|---|---|---|---|
| 1 | Phase 4 scope: lift the §1.7 cloud, fault-tolerance and benchmarking exclusions for this track; add the global_rules §2 exception | ☐ | ☐ | ☐ | ☐ |
| 2 | P1 etcd coordination and no fixed coordinator (changes §2.1) | ☐ | ☐ | ☐ | ☐ |
| 3 | P2 direct gRPC training traffic with mutual TLS, replacing the relay in the distributed path (reverses the 2026-11-13 mutual-TLS rejection) | ☐ | ☐ | ☐ | ☐ |
| 4 | P3 Flower kept as the unchanged baseline only | ☐ | ☐ | ☐ | ☐ |
| 5 | P4 AWS regions and witness role, including that the witness may lead etcd's internal storage consensus (it can never lead MedWeave) | ☐ | ☐ | ☐ | ☐ |
| 6 | Concurrent training as the phase 4 target, sequential as the baseline (changes §2.4) | ☐ | ☐ | ☐ | ☐ |
| 7 | New dependencies: etcd 3.6 server, a Python etcd client (chosen after the C1 spike), `grpcio-tools` for code generation, OpenTofu | ☐ | ☐ | ☐ | ☐ |
| 8 | Module ownership: Member 2 changes `coordinator/` (Member 1's module) to extract Flower-free handlers and add the new transport and control layers; Member 1 reviews those changes | ☐ | ☐ | ☐ | ☐ |
| 9 | AWS account, enabled regions and budget limit, and who holds the account | ☐ | ☐ | ☐ | ☐ |

## Pending and not yet evidenced

These do not block approval, but nothing that depends on them should be claimed yet.

- **Multi-process Flower smoke run — pending.** `run_local.sh` is zsh-only and could not run on the
  Windows development laptop, and the Docker engine was not running. The in-process
  four-institution session test passes. Needed: a macOS/Linux run or `docker compose run --rm session`
  ending `finished:completed`.
- HTTPS relay tests error on Windows only (certificate script cannot run there); to be fixed with
  per-site certificates.
- Python etcd client not yet chosen (spike C1). If no client supports leases, transactions, elections
  and watches reliably, P1 needs a small adapter or a revisit.
- AWS preflight not done: region enablement, quotas, instance and image availability, measured
  latency between regions.
- The accuracy cost of concurrent Backbone averaging is not yet measured (experiment T2.1). If it
  costs more than about 2 points, item 6 falls back to sequential training plus the concurrency demo.

## After approval

1. Edit `SPEC.md` and `global_rules.md` as above in one commit.
2. Change the four DECISIONS entries from **Proposed** to **Accepted**, noting who approved and when.
3. Record the outcome in `docs/distributed/PROGRESS.md` (gate G0).

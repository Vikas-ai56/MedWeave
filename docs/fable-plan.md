\# MedWeave Phase 4 — Distributed, leaderless-by-election operation (plan only)



Deadline \*\*5 Dec 2026\*\* (20 days from 15 Nov). \*\*4 physical laptops\*\*, 4 students.

Planning only: nothing is committed. When implementation starts: no co-author or session

trailers in commits, no tool attribution anywhere in the repo.



\## 0. Context and corrected assumptions



MedWeave trains correctly today but is a client-server system: one fixed host runs the Flower

SuperLink, the ServerApp and the relay. The next phase must make it a peer system and \*prove\*

eight properties with measurements. I read `integration/demo` (docs + `coordinator/`,

`split\_learning/`, `database/`, `dashboard/`, compose files). Reading the code changes several

premises of the brief. These drive the whole design:



| # | Premise in the brief | What the code actually says | Consequence |

|---|---|---|---|

| C1 | "An aborted turn leaves state unchanged, so a retry is deterministic" | True for the Backbone only. `client\_app.train\_own\_data` saves the owner's Head/Tail \*\*before\*\* the coordinator commits (`session.\_exchange` commits after both replies). A turn that fails after the owner finished leaves Head/Tail one pass ahead of the Backbone. | Turn atomicity needs a prepare/promote step for institution checkpoints (§3, B4). Without it "accuracy unchanged after failures" is not provable. |

| C2 | "batch\_id protocol handles duplicates" | It \*\*detects\*\* them and kills the turn: `PendingBatch.put` raises `ProtocolError` on a second forward, `roles.\_expect` raises on any unexpected envelope, the relay mailbox has no dedup. | Add at-least-once delivery + receiver dedup at the transport layer; engine stays unchanged. |

| C3 | "Packet loss, duplicate, reordered messages" | Payloads ride TCP/TLS. The app never sees packet-level loss/dup/reorder, only \*\*latency, stalls and resets\*\*. Message-level dup/reorder comes only from our own retries and from a deposed leader. | Real packet loss is shown with `tc netem` (effect: latency/retries). Dup/reorder is shown with app-level injection. Say so on stage. |

| C4 | "An elected coordinator relays activations" | The relay doubles traffic and is the only reason a coordinator sees activations. `TurnInfo.relay\_url` is already a per-turn field and `Relay` already satisfies `roles.Transport`. | Move the data plane \*\*owner ↔ peer direct\*\* (peer hosts the endpoint). Leader sees metadata only. Tension (h) mostly disappears. |

| C5 | "1.6 MB per batch each way" | 4 tensors per batch (2 × `\[64,32,14,14]`, 2 × `\[64,128,7,7]`), each 1.6 MB → 6.4 MB/batch → \*\*≈2.25 GB per 351-batch turn\*\*, twice that on the wire through the relay. Localhost hides it (22 s/turn). On Wi-Fi my estimate is minutes per turn (to be measured in the first 48 h). | Multi-laptop demo needs direct transport, fp16 codec and a shorter `batches-per-turn`. |

| C6 | Relay client | `RelayClient` uses `urllib.urlopen`: a new TCP+TLS handshake per message, 8 per batch, \~2,800 per turn. | Persistent connections are a free latency win and reduce loss sensitivity. |

| C7 | "Replicate SQLite" | SQLite holds only derived dashboard metadata. The Backbone is \~92.7k parameters ≈ 0.37 MB, smaller than one activation batch. | Replicate a small \*\*event log + checkpoint blobs\*\*; rebuild SQLite from the log. |

| C8 | N = 4 voters | Majority is 3. The system tolerates \*\*one\*\* failed node. A 2–2 partition halts training on both sides (safe). | Claim f = 1, not "any failure". Training control is CP; inference is AP. |

| C9 | "Ambulance vs someone at home" | The model is a 9-class colorectal histology tile classifier. There is no ambulance or chatbot use. | Honest classes: intra-operative frozen section (STAT), routine biopsy (ROUTINE), research/QA re-scoring (BATCH). |

| C10 | Docs | `SPEC.md` §1.7 excludes "complex fault-tolerance" and "extensive benchmarking"; `global\_rules.md` §2 bans "complex swarm consensus" unless the spec requires it; SPEC §2.6/§5.4 call the coordinator a \*trusted relay\*. | First action is a SPEC amendment ("Phase 4") plus DECISIONS entries, otherwise the work violates the team's own rules. |



\---



\## 1. Gap analysis



| Property | Current state (evidence) | Target for 5 Dec | How it is proven |

|---|---|---|---|

| \*\*Scalability — horizontal\*\* | `num-institutions` fixed at registration (`session.register\_institutions`); schedule built once for the whole session (`build\_schedule`); no inference path at all. | Inference replicas and Backbone replicas join live. An institution joins between rounds (SHOULD). Training: sequential stays the default; parallel waves of disjoint pairs give ≈N/2 speed-up (SHOULD, gated by accuracy). | Throughput-at-SLO vs replica count; round time vs N for sequential and wave mode. |

| \*\*Scalability — vertical\*\* | Tiny CNN, CPU only. A 5-batch and a 50-batch turn both took 6.2 s (DECISIONS 2026-11-12): fixed per-turn overhead dominates. | Report inference req/s and per-batch time vs `torch` threads and micro-batch size. State that the model is too small for vertical scaling to matter much. | One table, single node, threads ∈ {1,2,4}. |

| \*\*Reliability\*\* | A failed turn stops the session (`run\_session` re-raises). `reassign\_peer` exists, unit-tested, never called. No retries in `RelayClient`. Duplicates are fatal (C2). Head/Tail not atomic with the Backbone (C1). | Crash of owner, peer or leader mid-batch/mid-commit, slow peer, 3–1 partition, loss, dup, reorder: session completes; final Backbone equals the failure-free run. | Chaos matrix (§3) × 10 trials; Backbone sha256 per version vs reference run. |

| \*\*Availability\*\* | Single SuperLink + ServerApp + relay on one host. Its death ends the session. Restart replays from turn 1 (`coordinator\_guide` §8). | No fixed coordinator. Leader failover < 5 s (Docker), < 8 s (Wi-Fi). Training resumes from the replicated cursor. Inference stays up during failover. | Failover time, MTTR, availability % under a stated fault schedule. |

| \*\*Efficiency\*\* | Two hops per tensor, 8 TLS handshakes per batch, fp32, no latency metrics recorded anywhere. | One hop, persistent connections, fp16 codec; p50/p95/p99 recorded for batch steps and for inference per class. | Before/after per-batch latency; bytes per turn. |

| \*\*Concurrency\*\* | Backbone: `CheckpointManager.commit` compare-and-set exists (`StaleUpdateError`) but only one writer ever runs. Relay holds exactly one turn (`Relay.open\_turn` rejects a second). | Concurrent updates are serialised by the replicated log (exactly one wins). Hundreds of concurrent inference users per node. | Race test with N concurrent submitters; load test. |

| \*\*Priority\*\* | None. | Three inference classes with deadlines, admission control and shedding; STAT p99 holds at 2× overload. | Per-class latency table at 0.5×/1×/1.5×/2× capacity. |

| \*\*Load balancing / loss\*\* | None. | Client-side power-of-two-choices across Backbone replicas; latency-aware compute-peer choice; adaptive timeouts. | Routing share and p95 before/after degrading one node. |



\---



\## 2. Target architecture and decision log



Every laptop runs \*\*one identical process\*\* (`python -m cluster.node`). No address is special.



```

&#x20;           ┌──────────────── node (×4, identical; +N replica nodes) ────────────────┐

&#x20;users ───► │ serving/gateway  ── priority scheduler ── Head ─► Backbone ─► Tail     │

&#x20;(HTTPS)    │        │ spill (noisy activations only)            ▲ released vK        │

&#x20;           │        ▼                                           │                    │

&#x20;           │ serving/balancer ─────────────► peer /v1/backbone/infer                 │

&#x20;           │                                                                         │

&#x20;           │ institution role:  owner turn ◄══ direct mTLS data plane ══► peer turn  │

&#x20;           │                    (Head/Tail, labels stay)      (Backbone step)        │

&#x20;           │                                                                         │

&#x20;           │ cluster/: membership+RTT │ raft (term, vote, log) │ state machine       │

&#x20;           │            heartbeats    │ majority = 3 of 4      │ ├ roster, cursor    │

&#x20;           │                                                     ├ checkpoint index  │

&#x20;           │ leader-only: session driver (existing run\_turn)     └ released version  │

&#x20;           │ blobs/<sha256>.pt  ─apply→  backbone\_vN.pt (CheckpointManager)          │

&#x20;           │ /status /metrics │ dashboard backend (any node serves the cluster view) │

&#x20;           └─────────────────────────────────────────────────────────────────────────┘

&#x20;  control plane: leader ⇄ all (term-stamped RPC)      data plane: owner ⇄ peer only

```



\### Decision log



| ID | Tension | Options compared | Choice | Why for this team | Risks |

|---|---|---|---|---|---|

| D1 | (a) Flower vs custom | \*\*A.\*\* Re-host SuperLink on the elected leader; SuperNodes re-target via a local proxy or restart. \*\*B.\*\* Thin custom control plane; keep Flower mode untouched as the baseline. | \*\*B.\*\* `session.py` is already written against a 2-method `Grid` protocol and `tests/unit/coordinator/fake\_grid.py` already drives the real ClientApp handlers without any Flower process. A `PeerGrid` over our own RPC is a third implementation of the same seam. | A makes failover time depend on SuperLink start-up, SuperNode reconnect back-off and the run being re-submitted (tens of seconds, outside our control, new node ids). B makes failover our own code, unit-testable in-process. Flower mode and its 306 tests stay as is and become the "before" in every measurement. | Deviates from SPEC §2.5 (Flower orchestrates). Needs a SPEC amendment. If the course \*requires\* Flower in the distributed path, fall back to A and accept \~30–60 s failover (Q1). |

| D2 | (b) Election | Bully; lease in external store (etcd/Consul); library Raft (PySyncObj); hand-written Raft subset. | \*\*Hand-written Raft subset\*\*: terms, randomized election, vote restriction, AppendEntries with consistency check, majority commit, persisted term/vote/log, leader no-op, check-quorum step-down. No snapshots (log is < 200 small entries per session). | Bully has no partition safety; adding epochs and quorum acks to fix it re-derives Raft badly. etcd is a fixed external service and a new dependency stack on Python 3.14. The subset is \~500 lines, explainable in a viva, and testable on a simulated network with a fake clock. | Subtle bugs. Mitigation: simulated-network property tests first; \*\*gate on 21 Nov\*\*; fallback PySyncObj (2 h spike on day 2 to confirm it runs on Python 3.14). |

| D3 | (b) What is replicated | SQLite file; everything; log + blobs. | \*\*Log entries\*\* (below) on a majority before they count; \*\*Backbone blobs\*\* content-addressed by sha256 and pushed to ≥ 2 followers \*before\* the entry is proposed; SQLite and MLflow are rebuilt/continued by the leader from the log. Head/Tail are \*\*never\*\* replicated (private by design). | Smallest state that makes "no committed state lost" true. Blobs are 0.37 MB. | Institution-local Head/Tail are lost if that laptop's disk dies. Disclosed, not solved. |

| D4 | (b) Consistency, split-brain | — | Linearizable log (single leader per term, majority commit). Every control RPC carries `term`; receivers reject lower terms. A commit exists only as a log entry, so a deposed leader cannot commit. The state machine re-checks `base\_version == latest` on apply by calling the existing `CheckpointManager.commit`. | Reuses the optimistic-concurrency check as the deterministic apply rule. | 2–2 partition: no progress (by design). |

| D5 | (c) Training concurrency | Sequential; parallel first-commit-wins; parallel waves with Backbone averaging; micro-batch pipelining. | \*\*Sequential is the default and the correctness baseline.\*\* MUST: a concurrency demo where several peers submit on one base and exactly one commits. SHOULD: \*\*waves of disjoint pairs\*\* (1→2 ∥ 3→4, then 2→3 ∥ 4→1) from one base, merged as `base + Σ wᵢ(θᵢ − base)`, one new version per wave. Stale (base ≠ latest) updates are \*\*rejected\*\*, never merged. Pipelining: designed only. | First-commit-wins alone wastes (k−1)/k of the work. Averaging is FedAvg on the middle segment and its accuracy cost can be measured \*\*in-process in 3 hours\*\* before any distributed code is written. Pipelining changes the engine's one-batch-in-flight contract (`PendingBatch`) and breaks the exact relay-equals-in-process test. | Averaging may cost accuracy with per-institution Heads. Gate: within 2 points of sequential at equal epochs, else stay sequential and report the negative result. |

| D6 | (d) Inference | Central model server; any-institution serving with a front load balancer; home-institution serving with Backbone spill-over. | \*\*Home institution serves its own users end-to-end\*\* (Head → local Backbone replica → Tail). Under overload it \*\*spills only the Backbone stage\*\* to the least-loaded peer replica, sending noisy activations (same exposure as training). The balancer is client-side inside each gateway: no central LB. | Raw input and the prediction never leave the home institution. Every node already holds every Backbone version through the log. `Institution.encode`, `ComputePeer.infer` and `evaluate\_tail` already exist. | For this tiny CNN, local is faster than remote unless the node is saturated. Spill-over value shows only under overload; say so. An institution's availability is bounded by its own node(s). |

| D7 | (d) Served version | Latest committed; pinned release. | \*\*Released version\*\*: after a round's evaluation the leader logs `ModelReleased{version}`. Nodes snapshot Head/Tail at that evaluation, load in the background and swap atomically. Last two releases are kept. Every response reports `backbone\_version`. | The pair (round-end Backbone, own Head/Tail) is the only combination the system has validated (per-round evaluation). | Serving lags training by up to one round. Intended. |

| D8 | (e) Priority | Strict priority; WFQ/DRR with aging; EDF. | \*\*Strict tier for rate-capped STAT, EDF below it\*\* with class-relative deadlines (§4). | EDF is aging with one clinically meaningful parameter per class. The STAT token bucket bounds the strict tier, so lower classes keep ≥ 70 % of capacity. | SLO numbers are provisional until capacity is measured (first 48 h). |

| D9 | (f) Payload | zlib/zstd; uint8 quantization; scaled fp16; chunking. | \*\*Scaled fp16\*\* for all four tensors (SHOULD, 2× smaller). Order is \*\*noise → quantize\*\*. uint8 for activations only as an experiment. Generic compression: measure once, expect no gain. Chunking: not built. | Gaussian noise removes the zeros that compression needs. fp16 rounding (\~5·10⁻⁴ relative) is far below noise std 0.15; gradients are scaled by max-abs before the cast to avoid underflow. | Accuracy must be A/B-checked (±1 point = seed spread). |

| D10 | (h) Transport trust | Keep leader relay; direct mTLS; relay + end-to-end encryption. | \*\*Direct mTLS\*\*, one certificate per node from the deployment CA. Reverses the 13 Nov "mutual TLS rejected" decision because every node is now a server and control RPCs must be authenticated. | Anyone on the Wi-Fi could otherwise vote or submit a Backbone. | Laptops must reach each other directly (firewalls, AP client isolation). Relay-with-E2E is designed only. |

| D11 | (i) Fault injection | tc netem; toxiproxy; app-level hooks. | \*\*netem + iptables inside containers\*\* for loss/delay/partition; \*\*app-level hook\*\* in our transport for dup/reorder/drop of whole messages (also used by unit tests). | netem is real packet loss; the hook is the only way to produce message-level dup/reorder over TCP (C3). No new runtime dependency. | netem under Docker Desktop on macOS/Windows is unverified: check in the first 24 h; fallback is the app-level hook everywhere. |



\### Replicated log entries (the entire shared state)



`Noop` · `MemberAdded/Removed{node\_id, institution\_id?, role, address, cert\_fingerprint}` ·

`SessionStarted{session\_id, run\_config, roster}` ·

`TurnAssigned{turn\_index, round, owner, peer, base\_version, attempt, learning\_rate}` ·

`TurnCommitted{turn\_index, attempt, base\_version, new\_version, sha256, created\_by, metrics}` ·

`TurnAborted{turn\_index, attempt, reason}` · `TurnDeferred{turn\_index, owner}` ·

`RoundEvaluated{round, version, split, accuracy{}, missing\[]}` · `ModelReleased{version, round}` ·

`SessionFinished{status}`.

The \*\*turn cursor\*\* is derived: the lowest `turn\_index` without `TurnCommitted`. This fixes "restart replays from turn 1" and keeps round numbers (hence batch positions, noise and augmentation seeds) correct after failover.



\---



\## 3. Failure model and guarantees



\*\*Model:\*\* crash-stop/crash-recover nodes with intact disks, asynchronous network with loss, delay, duplication, reordering and partitions, honest-but-curious peers. \*\*Not\*\* Byzantine. Tolerates one failed voter out of four.



\*\*Detection parameters:\*\* heartbeat 300 ms; peer suspected after 1.5 s silence; election timeout uniform 1.5–3.0 s; leader steps down after 3 s without a majority of acks; control RPC timeout 1 s. Tune upward if training load delays heartbeat threads on one laptop.



| Failure | Detection | Recovery | Guarantee afterwards |

|---|---|---|---|

| \*\*Compute peer crashes mid-batch\*\* | Owner's step RPC fails after retries; leader sees peer heartbeat loss and no batch progress for 6 s. | Leader logs `TurnAborted`, calls `reassign\_peer(turn, ids, online)`, logs `TurnAssigned{attempt+1}` on the \*\*same base version\*\*. Owner discards its pending Head/Tail. | Backbone unchanged (commit only at turn end). Retry is bit-identical on the same hardware because batches, noise and augmentation are seeded by round and the peer's optimizer starts fresh every turn. |

| \*\*Owner crashes mid-batch\*\* | Peer's receive times out; leader sees owner heartbeat loss. | `TurnAborted`; peer `discard\_pending`; after 3 attempts `TurnDeferred`: the round continues with the others and the deferred turn runs when the owner rejoins (SPEC §5.6). | No partial update. Durable `inst-N.pt` untouched (only `.pending` was written). A deferred turn changes turn order, so equality with the reference run no longer holds; reported as such. |

| \*\*Crash mid-commit, peer side\*\* (update computed, not delivered) | Leader's wait for the result times out. | Abort and retry as above. | Same as crash mid-batch. |

| \*\*Leader crashes before the commit entry reaches a majority\*\* | Followers' election timeout. | New leader commits `Noop`, finds `TurnAssigned` without an outcome, logs `TurnAborted("leader change")`, re-assigns. Orphan blob is garbage. (SHOULD: adopt the in-flight turn instead when owner and peer both report it alive.) | The entry was never acknowledged, so nothing committed is lost. |

| \*\*Leader crashes after majority, before replying\*\* | Same. | New leader has the entry (vote restriction). The peer's re-submission is answered "already committed as vN+1" (dedup on `turn\_index, attempt`). The owner promotes `.pending` when its own log replica shows `TurnCommitted`. | Exactly-once commit. Head/Tail and Backbone advance together or not at all. |

| \*\*Leader crashes between turns / during evaluation\*\* | Same. | New leader resumes from the cursor; evaluation is read-only and simply re-run. | No turn repeated or skipped. |

| \*\*Slow peer or slow link\*\* | Batch-progress rate in heartbeats < 25 % of the EWMA baseline for 10 s, or turn exceeds 3× EWMA turn time. | Abort, re-assign to the peer with the lowest owner↔peer RTT among online nodes (ring order as tie-break), retry. Inference: balancer score moves traffic away. | Liveness: one slow node cannot stall the session. Work on the slow turn is lost and counted. |

| \*\*Partition 3 \\| 1\*\* | Minority node loses heartbeats; if it was leader it steps down (check-quorum). | Majority elects (or keeps) a leader and continues; turns owned by the isolated node are deferred. On heal the node sees a higher term, drops uncommitted entries, pulls missing entries and blobs by hash. | One leader per term. Minority commits nothing. Converges after heal. |

| \*\*Partition 2 \\| 2\*\* | No majority anywhere. | Training halts on both sides. Inference continues on both sides with the last released version. Resumes on heal. | Safety over availability for training (CP); availability with bounded staleness for inference (AP). |

| \*\*Packet loss / delay\*\* | Per-RPC timeout from measured RTT; TCP retransmits underneath. | Retry on a fresh connection with the same idempotency key; adaptive timeout grows; persistent retries → slow-peer path. | Same result as loss-free run, slower. |

| \*\*Duplicate message\*\* | Peer compares `seq` with the last served `seq`. | Returns the cached response without recomputing (no second optimizer step). Control RPCs: dedup on `(term, turn\_index, attempt)`. | Exactly-once effect on the Backbone. |

| \*\*Reordered / stale message\*\* | `seq` not in {last, last+1}, or `term`/`attempt` older than current. | Rejected (409) and counted; never applied. | A deposed leader or an old attempt cannot change state. |

| \*\*Node restart\*\* | Rejoins with persisted term, vote and log. | Catches up log and blobs; resolves any `.pending` checkpoint against the log (promote if committed, else delete). | Durable state consistent with the log. |



\*\*Turn atomicity (fix for C1).\*\* The owner writes `inst-N.pending.pt` tagged `(turn\_index, attempt)` instead of overwriting `inst-N.pt`. The decision record is the replicated log, which every institution holds locally: `TurnCommitted` → atomic rename to `inst-N.pt`; `TurnAborted` or a newer attempt → delete. This is two-phase commit with presumed abort and no extra coordinator.



\*\*Not covered (state openly):\*\* two simultaneous node failures; disk loss on an institution (its Head/Tail are gone); malicious nodes; a leader that lies about peer assignment.



\---



\## 4. Concurrency and priority design



\### 4.1 Backbone concurrency (training)



\- \*\*Version rule:\*\* version N+1 exists iff a `TurnCommitted` (or `WaveCommitted`) entry is applied whose `base\_version == N`. Apply calls `CheckpointManager.commit`; `StaleUpdateError` becomes a recorded rejection on every replica identically.

\- \*\*Concurrent push demo (MUST):\*\* k peers train the same base and submit together. The leader serialises proposals; the first is committed, the rest get `StaleUpdateError` and retrain on the new base. Report commits, rejections and wasted batches.

\- \*\*Wave mode (SHOULD):\*\* per round build ⌊N/2⌋ disjoint pairs per wave from the ring; all pairs load base v; leader waits for all (or the wave deadline), then commits one merged version with weights wᵢ = samplesᵢ / Σ samples. A pair that fails is dropped from the merge and its turn retried in the next wave. Staleness bound τ = 0 (reject). Expected speed-up ≈ 2× with 4 nodes; on one laptop the bound is the core count.

\- \*\*Data plane, one batch:\*\* two synchronous RPCs instead of four mailbox messages.

&#x20; `POST /turn/{turn\_index}.{attempt}/step`, headers `kind`, `batch\_id`, `seq = 2·batch\_index + (0|1)`, `backbone\_version`, `codec`; response body is the reply tensor. Peer keeps `last\_seq` and the last response (≤ 1.6 MB). `roles.run\_owner\_turn` and `run\_peer\_turn` stay unchanged: a `DirectTransport` (owner) and `ServerTransport` (peer) implement the existing `Transport` protocol.

\- \*\*Timeouts and retries:\*\* connect 2 s; per-RPC timeout = clamp(SRTT + 4·RTTVAR, 1 s, 20 s), initial 5 s, estimated per peer and per kind; up to 4 retries, back-off 0.2 s·2ⁿ with full jitter, cap 3 s; batch budget 15 s then the attempt is aborted. Training steps are \*\*never hedged\*\* (they mutate state); they are retried against the same peer with the same `seq`.



\### 4.2 Inference priority (per node)



| Class | Honest meaning for a histology classifier | Relative deadline | Queue cap | Linger | Overload behaviour |

|---|---|---|---|---|---|

| \*\*STAT\*\* | Intra-operative frozen section: surgeon waiting | 250 ms | 64 | 0 ms | Token bucket at 30 % of measured capacity, burst 16. Excess is demoted to ROUTINE, keeping its deadline. Hedged to a second replica after the class p95 (SHOULD). |

| \*\*ROUTINE\*\* | Diagnostic biopsy worklist | 1 s | 256 | 5 ms | Spills the Backbone stage to a peer when local estimated wait > 200 ms; rejected (503 + `Retry-After`) when estimated wait > 0.8 × deadline. |

| \*\*BATCH\*\* | Research / QA re-scoring, slide archives | 30 s | 1024 | 25 ms | Shed first; never spilled. |

| (TRAIN) | Backbone steps for another institution's turn | — | — | — | Separate thread by default. SHOULD: yields between batch steps while STAT is queued, with a 20 % guaranteed share. |



All numbers are provisional and are recalibrated from the capacity measured in the first 48 h.



\- \*\*Data structures:\*\* `Job{id, cls, deadline, enqueued\_at, tensor, future}`; one `deque` for STAT (FIFO); one binary heap keyed `(deadline, seq)` shared by ROUTINE and BATCH; token bucket per class; EWMA of service time per image; per-class log-bucket latency histograms.

\- \*\*Algorithm (`PriorityScheduler.next\_batch`)\*\*: drop jobs whose deadline has passed → if STAT non-empty take up to 32 STAT jobs → else pop the earliest-deadline job and fill the micro-batch (max 32) with the next earliest of any lower class within its linger window. Execution is non-preemptive per micro-batch, so a STAT arrival waits at most one micro-batch (bounded priority inversion; measure it).

\- \*\*Starvation freedom:\*\* a waiting BATCH job's absolute deadline eventually precedes every newly arriving ROUTINE job (EDF = aging). STAT cannot starve the rest because its strict tier is rate-capped.

\- \*\*Admission:\*\* `estimated\_wait = queued\_images\_ahead × ewma\_service / workers`; reject at the door if it exceeds the deadline budget. Rejecting early is cheaper than timing out late.

\- \*\*Authorisation:\*\* a static token → maximum-class map per institution. A client cannot self-declare STAT.

\- \*\*Load balancing (`serving/balancer.py`)\*\*: candidates are the local Backbone and peers whose heartbeat is < 1.5 s old and that hold the released version. Pick two at random, choose the lower `score = (queue\_depth + 1) × ewma\_service + rtt`. Local wins ties. Remote failure or version mismatch (`ComputePeer.\_check\_version`) falls back to local. Hedging only for STAT, budget ≤ 5 % extra requests.

\- \*\*Compute-peer selection for training:\*\* `reassign\_peer` gains an optional ranking: among online, non-owner, non-suspected nodes prefer the lowest owner↔candidate RTT; ring order breaks ties. The leader logs the choice, so replicas need not agree on RTT.



\---



\## 5. Implementation plan



Branch: a new feature branch from `integration/demo`. Flower mode stays runnable throughout; the existing 306 tests must pass after every merge. New packages get one owner each (`global\_rules` §4).



\### Workstreams (hours are estimates; D = dependency)



\*\*WS-A — Cluster core (Member 1, critical path)\*\*



| ID | Tier | Work | Files | Tests | h | D |

|---|---|---|---|---|---|---|

| A1 | MUST | mTLS RPC server/client, term-stamped envelope, retry helper. Reuse `\_TLSHTTPServer` from `coordinator/relay/transport.py`. | `cluster/rpc.py` | wrong CA/unknown client refused; stale term rejected | 6 | D1 certs |

| A2 | MUST | Heartbeats, failure detector, RTT EWMA, status vector (role, term, commit index, active turn, batches done, queue depths). | `cluster/membership.py` | fake clock: suspect/recover timings | 6 | A1 |

| A3 | MUST | Raft subset + durable log/term/vote. | `cluster/raft.py`, `cluster/log\_store.py` | simulated network + fake clock: ≤ 1 leader per term, committed entries survive any single crash, log convergence after partitions, random-schedule fuzz (500 seeds) | 26 | A1 |

| A4 | MUST | State machine and replicated checkpoints: blob push/verify, apply → `CheckpointManager.commit`, catch-up, cursor. | `cluster/state\_machine.py`, `coordinator/checkpoint\_manager/replicated.py` | blob-before-entry; apply idempotent; restart re-applies; stale entry rejected on all replicas | 12 | A3 |

| A5 | MUST | Node entry point and leader lifecycle: on election rebuild SQLite via `DatabaseObserver` replay, resume the session driver; on step-down stop it. | `cluster/node.py`, `coordinator/p2p/leader.py` | in-process 4-node kill-leader integration test | 8 | A4, B5 |

| A6 | SHOULD | Live membership (one change at a time): replica join, institution join at a round boundary. | `cluster/raft.py`, `state\_machine.py` | join during traffic | 8 | A4 |

| A7 | COULD | Pre-vote, log compaction. Designed only. | — | — | — | — |



\*\*WS-B — Training plane (Member 2)\*\*



| ID | Tier | Work | Files | Tests | h | D |

|---|---|---|---|---|---|---|

| B1 | MUST | Move the bodies of `register`, `compute\_for\_peer`, `train\_own\_data`, `evaluate\_locally` into Flower-free functions; `client\_app.py` keeps thin wrappers. | `coordinator/flower\_app/handlers.py`, `client\_app.py` | existing suite unchanged and green | 5 | — |

| B2 | MUST | `PeerGrid` implementing `session.Grid` over cluster RPC; in-process double mirroring `fake\_grid.py`. | `coordinator/p2p/grid.py` | session tests re-run on `PeerGrid` | 8 | A1 (interface only) |

| B3 | MUST | Direct data plane: `DirectTransport`, `ServerTransport`, `seq` dedup cache, adaptive timeout, retries, persistent `http.client` connections, chaos hook. | `coordinator/relay/direct.py` | `test\_roles` equivalence (same loss and weights as `train\_batches`) over the new transport; duplicate → no second step; out-of-order → 409; drop → retry succeeds | 14 | A1 |

| B4 | MUST | Institution checkpoint prepare/promote/discard. | `split\_learning/checkpoint.py`, `handlers.py` | crash after owner done + abort → Head/Tail unchanged; commit → promoted | 6 | B1 |

| B5 | MUST | Cursor-driven session driver around the existing `run\_turn`: per-round schedule, ≤ 3 attempts, `reassign\_peer`, defer offline owner, evaluation that tolerates missing institutions, learning rate from `turn\_index`. | `coordinator/p2p/session\_driver.py`, `coordinator/scheduling/schedule.py`, `session.py` (evaluation only) | peer dies → reassigned and committed; owner dies → deferred then resumed; resumed session continues at the right round | 14 | B2, A4 |

| B6 | SHOULD | Scaled-fp16 codec and accuracy A/B. | `coordinator/relay/codec.py` | round-trip error bound; noise-then-quantize order | 6 | B3 |

| B7 | SHOULD | Wave mode: in-process accuracy experiment first (3 h), then scheduler + merge commit. | `experiments/distributed/wave\_accuracy.py`, `scheduling/waves.py`, `state\_machine.py` | merge determinism; failed pair dropped | 15 | B5 |

| B8 | SHOULD | Adopt an in-flight turn after leader change. | `session\_driver.py` | kill leader mid-turn → no batch repeated | 8 | A5 |

| B9 | COULD | Micro-batch pipelining (window 2). In-process experiment only. | `experiments/distributed/` | — | 4 | — |



\*\*WS-C — Inference and priority (Member 3)\*\*



| ID | Tier | Work | Files | Tests | h | D |

|---|---|---|---|---|---|---|

| C1 | MUST | Serving snapshot and atomic hot swap (Head/Tail + released Backbone, keep two). | `serving/model.py` | swap under load: no mixed versions in one response | 6 | — |

| C2 | MUST | Priority scheduler (§4.2). | `serving/scheduler.py` | fake clock: STAT bounded wait, BATCH not starved, shed order, expired jobs dropped | 10 | — |

| C3 | MUST | Gateway `POST /v1/classify` (FastAPI, already a dependency), token→class map, histograms. | `serving/gateway.py` | auth, 503 + Retry-After, response fields | 8 | C1, C2 |

| C4 | MUST | Balancer + `POST /v1/backbone/infer` with activation noise on spill. | `serving/balancer.py` | routing shifts when a replica slows; version mismatch → local | 8 | A2 |

| C5 | MUST | Open-loop load generator (Poisson arrivals, latency from \*intended\* send time, per-class CSV) and capacity probe. | `tools/loadgen.py` | self-test against a stub | 6 | — |

| C6 | MUST | Inference half of the measurement harness. | `experiments/distributed/inference\_\*.py` | — | 6 | C5 |

| C7 | SHOULD | STAT hedging; uint8/noise accuracy study for spill-over; same-institution second gateway replica. | `serving/` | hedge budget respected | 15 | C4 |

| C8 | SHOULD | Training steps as a schedulable class with a guaranteed share. | `serving/scheduler.py`, `direct.py` | STAT latency during a turn | 6 | B3 |



\*\*WS-D — Ops, chaos, observability, evaluation (Member 4)\*\*



| ID | Tier | Work | Files | Tests | h | D |

|---|---|---|---|---|---|---|

| D1 | MUST | Per-node certificates; P2P compose with 5 identical node services (`NET\_ADMIN`, `iproute2`, `iptables` in the image); advertise-address setting for laptops. | `coordinator/flower\_app/make\_certs.sh`, `docker-compose.p2p.yml`, `Dockerfile`, `scripts/p2p\_up.sh` | compose smoke test | 8 | — |

| D2 | MUST | Chaos CLI: `kill`, `restart`, `loss`, `delay`, `partition`, `heal`, `dup`, `reorder`; each writes a timestamped fault marker. | `chaos/cli.py`, `chaos/hooks.py` | hooks unit-tested | 10 | D1, B3 |

| D3 | MUST | `/status`, `/metrics` (JSON); dashboard backend `/api/cluster`, leader proxy for `/api/dashboard`; \*\*Cluster view\*\* (nodes, role, term, commit index, heartbeat age, partition), \*\*failover timeline with stopwatch\*\*, version chain with hash and replica count, retry/dedup counters. | `cluster/node.py`, `dashboard/backend/cluster.py`, `dashboard/frontend/src/views/ClusterView.jsx` | backend tests like `test\_backend.py` | 16 | A2 |

| D4 | MUST | Failover/MTTR/availability/equality measurement scripts and result tables. | `experiments/distributed/failover\_\*.py`, `docs/distributed\_results.md` | — | 6 | D2, A5 |

| D5 | MUST | Multi-laptop bring-up and runbook (LAN certs, firewall, AP isolation, clock check). | `docs/p2p\_runbook.md` | 4-laptop dry run | 10 | D1 |

| D6 | SHOULD | Inference panel (per-class latency, queue depth, shed, routing share); chaos buttons on the dashboard. | `dashboard/` | — | 12 | C3 |



\*\*Shared (all):\*\* SPEC "Phase 4" section, DECISIONS entries D1–D11, `shared\_interfaces.md` additions, rehearsals: \~12 h.



\*\*Totals:\*\* MUST ≈ 58 + 47 + 44 + 50 + 12 = \*\*≈ 211 h\*\*. That needs about 18 h per person per week for three weeks. It is tight. \*\*Cut order if behind:\*\* (1) A6 institution join (keep replica join only), (2) B8 adopt, (3) B7 waves, (4) netem on laptops (use app-level chaos there), (5) D6 inference panel (show loadgen output), (6) C4 spill-over reduced to failover only. Never cut A3–A5, B3–B5, D2, D4: they carry goals 1, 3 and 4.



\### New interfaces for `docs/shared\_interfaces.md` (§12–§18)



1\. \*\*§12 Node and membership\*\* — `NodeInfo{node\_id, institution\_id?, role, address, cert\_fingerprint}`, heartbeat status vector.

2\. \*\*§13 Control RPC envelope\*\* — `{term, sender, session\_id, turn\_index, attempt, seq}`; rejection rules.

3\. \*\*§14 Replicated log\*\* — entry types above; `Cluster.propose(entry) -> index`, `Cluster.leader()`, `Cluster.subscribe(apply)`; "committed" = durable on a majority.

4\. \*\*§15 Replicated checkpoints\*\* — blob-before-entry, sha256 addressing, apply via `CheckpointManager.commit`.

5\. \*\*§16 Direct data plane\*\* — step endpoint, `seq` rule, dedup, codec header, timeout/retry contract.

6\. \*\*§17 Institution checkpoint lifecycle\*\* — pending → promoted | discarded, decided by the log.

7\. \*\*§18 Inference\*\* — `/v1/classify`, `/v1/backbone/infer`, priority and deadline headers, response fields, error codes; released-version rule.



\### First 48 hours (15–17 Nov)



| Who | 0–24 h | 24–48 h |

|---|---|---|

| All (2 h) | Agree D1–D11. Write the SPEC "Phase 4" amendment, DECISIONS entries and interface stubs §12–§18. Create the branch. | — |

| Member 1 | `cluster/rpc.py` skeleton. Raft \*\*election only\*\* on the simulated network with tests. 2 h PySyncObj spike on Python 3.14 (fallback evidence). | 3 containers elect a leader and re-elect after `docker kill`. |

| Member 2 | B1 extraction with the full suite green. | `DirectTransport` passing the `test\_roles` equivalence test in-process; relay-vs-direct per-batch latency on localhost; start the overnight wave-accuracy experiment. |

| Member 3 | Load a finished session's Backbone + `inst-1.pt`; serve `/v1/classify` locally with the scheduler skeleton. | Loadgen v0; \*\*measure single-node capacity and service time\*\* (calibrates every SLO number in §4.2). |

| Member 4 | `docker-compose.p2p.yml` with 5 nodes and per-node certs; \*\*verify `tc netem` and `iptables` inside containers on each laptop's OS\*\*. | \*\*Two-laptop run of the existing Flower demo\*\* to measure real Wi-Fi turn time and bytes (validates C5); check the venue network for client isolation. |



\*\*Gate G1 (17 Nov evening):\*\* election works in containers; direct transport is exact; capacity number exists; netem verdict known; Wi-Fi turn time known.

\*\*G2 (22 Nov):\*\* fault-free P2P session on 4 containers; leader kill recovers by abort-and-retry; Raft go/no-go. \*\*G3 (28 Nov):\*\* all MUST merged; first full measurement pass; 4-laptop run. \*\*2 Dec:\*\* code freeze. \*\*3–4 Dec:\*\* two full rehearsals; record the fallback video.



\---



\## 6. Demo script (15 minutes)



Single-laptop version uses `docker-compose.p2p.yml` (nodes `n1`…`n5`). Multi-laptop differences are in the last column. Demo run uses `batches-per-turn=60` so turns last seconds.



| Min | Action | Audience sees | Proving metric | Fallback | Multi-laptop |

|---|---|---|---|---|---|

| 0:00 | `scripts/p2p\_up.sh` — four identical nodes, no coordinator address anywhere | Cluster view: four followers, then one crown | Time to first leader | Pre-started cluster | Each laptop starts its own node |

| 1:00 | `medweave session start` sent to a \*\*non-leader\*\* node | Redirect to leader; turns run; version chain v1, v2… each "4/4 replicas, hash …" | Entries committed, replica count | Start on the leader | Same |

| 2:30 | `tools/loadgen.py --mix stat:10,routine:60,batch:30 --rate 0.5x` | Per-class latency lines; "serving v-release" | p50/p95/p99 per class | Show loadgen terminal | Loadgen on a fifth device or one laptop |

| 3:30 | `chaos kill <leader>` during a turn | Node turns red, term increments, new crown, stopwatch stops; turn re-assigned, attempt 2; inference lines continue | \*\*Failover time\*\*; MTTR to next batch | Replay recorded event log in the timeline view; recorded video | `docker stop` on that laptop, or close its lid |

| 5:00 | `chaos kill <compute peer>` mid-batch | "Turn aborted → peer reassigned → attempt 2 → committed" | Batches wasted; version still increments by exactly one | Run the scripted integration test live | Same |

| 6:00 | `chaos restart` both nodes | Nodes catch up (log index bar fills), deferred turn runs | Catch-up time | — | Reopen laptop / `docker start` |

| 7:00 | `chaos loss n3 10% \&\& chaos delay n3 50ms` | Retries counter rises, adaptive timeout rises, turn slower; next turn avoids n3 as peer; inference routing share of n3 drops | Per-batch p95 before/after; routing share | App-level drop hook | netem in that laptop's container; else app-level hook |

| 8:30 | `chaos partition n4` (3 \\| 1), then `chaos partition n1,n2\\|n3,n4` | 3\\|1: majority continues, isolated node "no quorum". 2\\|2: training paused both sides, \*\*inference still answering both sides\*\* | Zero commits on a minority; inference success rate | Skip 2\\|2 | Turn Wi-Fi off on one laptop; 2\\|2 only in Docker |

| 10:00 | `chaos dup 0.2 \&\& chaos reorder 0.1` on the data plane | "duplicates ignored" and "stale rejected" counters rise; training continues | Backbone hash equals the reference run's hash for that version | Unit test output | Same (app-level) |

| 11:00 | Loadgen to `2x` capacity | BATCH shed count rises, ROUTINE spills to peers, STAT line flat | \*\*STAT p99 at 2× ≤ 1.5 × its unloaded p99\*\*; shed % per class | Pre-recorded CSV plotted | Same |

| 12:30 | `docker compose up n5` as Backbone replica; (SHOULD) `medweave join inst-5` | n5 appears, catches up, takes traffic; inst-5 scheduled from the next round | Throughput at SLO before/after | Show the scaling table | Fifth node as a container on one laptop |

| 13:30 | `tools/race\_commit.py --writers 3` | Three submissions on one base: one "committed", two "stale, rejected" | 1 commit, k−1 rejections, no divergence across replicas | — | Same |

| 14:00 | Evidence view | Final test accuracy next to the failure-free reference; summary table | Accuracy difference; hashes | Results document | Same |



Rules for the stage: every number shown is read from the event log or the CSV, not typed in. If a step fails, say so, use the fallback, move on.



\---



\## 7. Evaluation plan



| Metric | Definition and method | Honest reporting |

|---|---|---|

| \*\*Failover time\*\* | Chaos CLI timestamp of the kill → timestamp at which the new leader's `Noop` is committed. Both read by one observer process (no cross-laptop clock comparison). 10 trials each for Docker and Wi-Fi. | Median, min, max. State the detection parameters; failover is mostly the election timeout. |

| \*\*Training MTTR\*\* | Kill → first completed batch step after recovery, and kill → next committed version. Split by which role was killed (leader, peer, owner). | Report wasted batches too. |

| \*\*Availability\*\* | Control plane: 1 − leaderless time / window. Inference: requests answered within deadline / requests sent, per class. Both over a 20-minute scripted schedule (one node kill every 2 minutes). | Always quote the fault schedule. Do not convert to "nines" or extrapolate to real deployments. |

| \*\*Latency\*\* | Open-loop load at 0.5×, 1×, 1.5×, 2× measured capacity, ≥ 5,000 requests per class per point. p50/p95/p99 from intended send time. Training: per-batch step latency relay vs direct vs direct+fp16. | Report shed/rejected % beside every percentile (percentiles of survivors alone mislead). |

| \*\*Throughput vs nodes\*\* | Inference: req/s at SLO for 1–4 replicas (laptops) and 1–8 (Docker). Training: round time and samples/s for N = 2…8, sequential and wave mode. | Docker on one laptop shares cores; label those curves "coordination scaling", not hardware scaling. Sequential samples/s does \*\*not\*\* grow with N; show it. |

| \*\*Vertical\*\* | Single node, torch threads ∈ {1, 2, 4}, micro-batch ∈ {1, 8, 32}. | Small model; expect modest gains. |

| \*\*Correctness after failures\*\* | Reference run (no faults) vs chaos run, same seeds, same peer assignment: compare sha256 of every Backbone version; final test accuracy per institution. | Claim "identical" only if hashes match (expected on one host). Across laptops or after a reassignment/deferral, report max weight difference and accuracy delta against the ±1 point seed spread. |

| \*\*Concurrency\*\* | `race\_commit.py`: commits, rejections, replica divergence (must be 0). Wave mode: speed-up and accuracy delta. | Report wasted work for first-commit-wins. |

| \*\*Efficiency\*\* | Bytes per turn and turn time: Flower+relay baseline vs P2P direct vs +fp16. | Baseline numbers come from the untouched Flower mode. |



All raw CSVs go to `experiments/distributed/results/`; the report is `docs/distributed\_results.md`.



\*\*Verification of the build itself:\*\* `python -m pytest tests` (existing 306 + new unit and in-process integration tests) on every merge; `pytest -m chaos` (Docker-based, not in the default run) nightly from G2; `coordinator/flower\_app/run\_local.sh --run-config "num-rounds=1"` must still end `finished:completed`.



\---



\## 8. Risks, claims to avoid, open questions



\### Risks



| Risk | Likelihood | Mitigation |

|---|---|---|

| Raft subset has a safety bug found late | Medium | Simulated-network fuzz tests before any container work; 21 Nov gate; PySyncObj fallback. |

| MUST scope (\~211 h) exceeds real capacity | High | Cut order in §5; WS-C is independent of WS-A and can ship even if consensus slips. |

| Wi-Fi cannot carry 2 GB turns; AP isolates clients | High | Measure in 48 h; bring a private router; direct + fp16; `batches-per-turn=60` live; wired fallback. |

| Heartbeats starved by training on one laptop → false elections | Medium | Dedicated heartbeat thread, conservative timeouts, `torch.set\_num\_threads` cap per container. |

| netem unavailable under Docker Desktop | Medium | App-level chaos hook everywhere; one Linux laptop for netem. |

| Wave averaging loses accuracy | Medium | 3-hour in-process experiment decides; negative result is still reportable. |

| Mixed laptop OSes (the repo has a zsh launcher and a PowerShell plan) | Medium | Docker on every laptop; runbook per OS. |

| Dashboard work crowds out measurements | Medium | Cluster view first; inference panel is SHOULD. |



\### Do NOT claim



\- "Fully fault tolerant" or "no single point of failure" without "for one node failure out of four".

\- Byzantine or malicious-node tolerance. Raft and this design assume honest-but-curious peers.

\- Differential privacy, or that noise protects labels: gradients still leak labels to the compute peer. Direct transport removes the coordinator's view; it does not change what the compute peer sees.

\- That inference inputs are private from other institutions beyond "raw images are not sent"; activations may be invertible and no reconstruction attack was run.

\- That training throughput scales with institutions in sequential mode.

\- "Exactly-once delivery". The claim is at-least-once delivery with idempotent, exactly-once \*effect\*.

\- "Handles packet duplication/reordering" at packet level. TCP does that; we handle message-level duplicates and stale messages.

\- Availability "nines", clinical urgency handling, or any diagnostic use. STAT/ROUTINE/BATCH are a scheduling demonstration on a public benchmark.

\- Bit-identical recovery across different machines unless the hashes were actually compared.

\- Anything listed SHOULD/COULD that did not get built and measured; label it "designed only".



\### Open questions for you



1\. \*\*Is Flower mandatory in the distributed path\*\* (course or supervisor requirement)? If yes, D1 flips to re-hosting the SuperLink and failover becomes tens of seconds.

2\. \*\*Is hand-written Raft acceptable\*\*, or would the evaluators prefer a known library?

3\. \*\*Laptop OS mix and venue network:\*\* which OSes, and can you bring your own router?

4\. \*\*Hours per person per week\*\* until 5 Dec, and who is Member 1–4 today (docs say Member 1 built much of Member 4's scope)?

5\. \*\*May any institution serve a public demo user\*\*, or must users stay with their home institution (affects the user-facing failover demo)?

6\. \*\*Is a fifth container on one laptop acceptable\*\* for the scale-out step, given four physical laptops?

7\. \*\*Branch naming:\*\* this session's assigned branch name contains a tool name. You asked for no such trail, so I need your permission to use a neutral branch (for example `feature/distributed`) before any commit.

8\. \*\*Deferred turns\*\* change the turn order and so break exact equality with the reference run. Is "accuracy within seed spread" acceptable for that case?


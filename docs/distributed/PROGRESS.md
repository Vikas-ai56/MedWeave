# Distributed training progress

Status: `todo` · `doing` · `done` · `blocked`. ★ = wanted before the 5 Dec rehearsal.
Update the row (status, commit, evidence) in the same commit as the work.

## Next up

**G3 is done on AWS (2026-12-16, WORKLOG D6).** Run `g3-1216` used a fresh `full-4r` stage, with four
hospitals and the witness. It ran one parity round and five training rounds:
- same-work parity was exact;
- a proven overlap of at least 66.75 s;
- test accuracy 0.829–0.834 after five rounds.

The stage was destroyed and the inventory was clean.

**G0 confirmed by the team (2026-12-17).** **G2 closed:** every exit criterion in the plan has evidence.
The Compose harness and coordinator death with voter loss were extra hardening and stay for later.

**Console (2026-12-17, WORKLOG D10).** Phase 1 is built and tested locally on `feature/console`: a login, a
read-only fleet view and a run launcher on the leader's host, plus an OpenTofu stack for an ALB in Mumbai
(plan: 16 to add, nothing applied). Applying it, importing the certificate and installing the service on
the host each wait for the project owner's approval; the allowed networks are not chosen yet.

**Observatory page rebuilt (2026-12-17, WORKLOG D12).** On `feature/observatory-ui`, not pushed: one
TypeScript page replaces the eight Observatory screens and the session dashboard, with every panel
labelled by source. Recorded AWS results come from a sanitized bundle; the page has no cloud access.
Pushing and a review by the team wait for the project owner.

Next:
1. **G1: the link campaign `g1-links` (WORKLOG D7)**. It runs the two-region data-path smoke on every
   ordered hospital pair of a new full-4r stage:
   - E1–E6 and E8 per link;
   - TCP connects to the witness;
   - the two-region publication refusal (E7) on each hospital;
   - teardown and inventory (E9).

   Tooling is ready and checked locally. The AWS run awaits approval.
2. Confirm the account's actual cost in Cost Explorer once it updates (about 24 h). Record it in D6.
3. Learning rate: the team wants one rate per synchronous round. Today the schedule advances per
   task (DECISIONS 2026-12-16).

**Integration.** PRs [#3](https://github.com/Vikas-ai56/MedWeave/pull/3),
[#4](https://github.com/Vikas-ai56/MedWeave/pull/4) and
[#5](https://github.com/Vikas-ai56/MedWeave/pull/5) are merged. The inference merge
`9e9293b` preserves the Observatory's pinned scheduler `6cf2b07`.

The 12 Dec deployment's instances belong to the inference benchmarks. Leave them to their owner.

T5.1–T5.4 are done. Four owners overlapped in process (T5.1), and their same-base updates merge into
one version per window (T5.2). In four separate hospital processes plus a coordinator process, they
overlapped for 1029.1 ms (±0.07 ms) on real PathMNIST, with the window and slot leases in etcd and a
successor publishing the frozen cohort after the coordinator died (T5.3). Two presets
(`path_cnn_v1-group`, `path_cnn_v2-group`) ran end to end as separate four-process jobs. Each matched
its own same-work reference and built its preset's layers. A v2 window refused v1 contributions and a
v1 Backbone under a v2 assignment before admission (T5.4). These are local results. AWS overlap
(T5.5) stays open.

C5 and C6 are done. Locally evidenced for G2:
- the short session;
- survival of coordinator death before and after commit;
- one model transition;
- no owner checkpoint ahead of the outcome;
- restore from a real snapshot into a fresh generation, with stale fences refused and private state
  reconciled by proof (rolled back, or blocked without a backup).

Still open for G2:
- the repeatable four-hospital + witness boot (AWS P3/P4/P6; locally the Docker Compose validation of
  the C2 harness);
- coordinator death combined with etcd voter loss.

T2.1 result (averaging -9.93 points, see DECISIONS) goes to the team with T0.5 item 6.

## Gates

| Gate | Exit evidence (from the training plan §6) | Status |
|---|---|---|
| G0 | Suite and short Flower smoke pass on this branch; baseline manifest and C1 reproduction recorded; regions, budget and witness-leadership choice confirmed | done: suite and the one-round Flower smoke pass (T0.8, twice); regions, budget and witness leadership confirmed by the team (2026-12-17) |
| G1 | Same-step FP32 parity with the in-process reference; duplicate / out-of-order messages cause no extra step; two-region smoke; all ten regional paths measured | doing: loopback parity (T3.5), duplicate / out-of-order / drop / delay evidence (T3.2, T3.3, T3.6) and the localhost transport baseline (T3.7) done. On AWS (`g3-1216`, D6), cross-region turns trained the full epoch with the same-work state identical to the in-process reference, and ICMP RTT was measured on all ten paths. Open: per-link bytes, step latency and channel setup on the WAN (smoke E4–E6) and the two-region no-publication refusal (E7) |
| G2 | Five-member local cluster runs a short session and survives leader death before and after commit; one model transition; no owner checkpoint ahead of the outcome; four sites + witness boot from repeatable deployment | done: local session, coordinator death before and after commit (process kill), one transition and no owner checkpoint ahead (T4.2, C5); restore into a fresh generation (C6); four sites + witness booted on AWS from the OpenTofu stage and the SSM runbook (`g3-1216`, D6). Later hardening, outside the gate: the Docker Compose harness and coordinator death combined with etcd voter loss |
| G3 | Four owners overlap on AWS; same-work CPU parity within tolerance; full four-region run gives a traceable versioned Backbone; two model adapters end to end | done: T5.1–T5.4 locally. Four-region AWS run `g3-1216` (T5.5, D6): proven overlap lower bound 66.75 s in the one-round run and 67.7–83.2 s in each of five rounds. Same-work parity was exact: Backbone max abs difference 0.0 and private state identical on every host. v0→v1 and v0→v5 were published with complete cohorts. The second adapter ran end to end locally (T5.4), not on AWS |
| G4 | Partition, region loss, retry, replacement, catch-up evidence; adaptive budgets and drift/normalization measured; winning config frozen | todo |
| G5 | Release hand-off; final fault and scaling campaign; eight-dimension report with cost, limitations, runbook | todo |

## G0 — Baseline and decisions

| ID | Item | Status | Commits | Evidence |
|---|---|---|---|---|
| ★T0.1 | Branch from `integration/demo`; track plan docs; laptop plan renamed and cleaned | done | `0ba0e03` | no tool names in `docs/` |
| ★T0.2 | Progress tracker, work log, index | done | `1d70052` | — |
| ★T0.3 | Baseline: requirements, full suite, Flower smoke, `baseline.md` | done (smoke owed) | this commit | 304 passed, 2 Windows-only TLS errors; Flower smoke needs macOS/Linux or Docker |
| ★T0.4 | Reproduce C1 (owner Head/Tail saved before the Backbone commit) as an `xfail` test | done | `0d9db9a` | strict xfail fails on `inst-1.pt` existing |
| ★T0.5 | SPEC phase 4 amendment proposal + DECISIONS entries (needs team consensus) | done (awaiting approval) | this commit | `spec-phase4-proposal.md`; 4 Proposed entries in DECISIONS |
| T0.6 | Windows HTTPS relay test fixtures (portable `make_certs.sh`, Git for Windows bash) | done | `4865463` | both HTTPS tests reach their assertions from Git Bash and PowerShell; full suite on the exact tree 377 passed, 1 xfailed, 0 errors |
| T0.7 | CI: `Linux full suite` (Ubuntu, Python 3.14, CPU torch, `python -m pytest tests -q`) and `Windows coordinator` (Windows, Python 3.13, coordinator tests; both HTTPS relay tests must pass, not skip or xfail) | done locally, hosted run pending | this commit | workflow structure checked; Windows commands run locally: 95 passed, both HTTPS tests passed; full suite 397 passed on Windows 3.13; Linux 3.14 job needs a hosted runner (first run after an authorized push) |
| T0.8 | Multi-process Flower smoke: `coordinator/flower_app/run_local.sh --run-config "num-rounds=1"` ends `finished:completed`, reproducibly | done | this commit (record) | run unchanged from a clean clone of `7a3696b` in WSL Ubuntu (Linux venv, Python 3.12.3, pinned requirements with CPU torch 2.15.0, zsh 5.9 unpacked without root): run 13544875724040082492 `finished:completed`, exit 0, 5 min 06 s; repeat run 3842264038304450498 `finished:completed`, exit 0, 3 min 32 s. Not yet in CI (needs the hosted runner and a push) |

## G1 — Training plane, local

| ID | Item | Status | Commits | Evidence |
|---|---|---|---|---|
| ★T1.1 | Flower-free handlers extracted from `client_app.py` | done | this commit | `coordinator/engine/` imports no `flwr` (subprocess test); 7 engine tests; coordinator suite unchanged incl. C1 strict xfail; full suite 311 passed, 1 xfailed, 2 Windows-only TLS errors |
| ★T1.2 | Canonical state fingerprint | done | this commit | 18 tests: checkpoint round trips, two fresh processes with different hash seeds, each of 8 independent changes alters only its own part, pinned known-answer digest; full suite 329 passed, 1 xfailed, 2 Windows-only TLS errors |
| ★T1.3 | Run manifest, assignment and contribution types | done | this commit | 24 tests: lost-ack resend keeps the contribution id under a new delivery id; same-base owners, reassigned attempts, second tasks and other runs stay distinct; conflicting payloads detected; JSON round trips keep both ids and the manifest address; full suite 353 passed, 1 xfailed, 2 Windows-only TLS errors |
| ★T1.4 | Durable per-owner sampler cursor | done | this commit | cursor = next full-batch position; recorded pre-change indices reproduced; split budgets across epoch boundaries equal one turn; replay equal; Flower owner-batch digest over 4 owners × 3 rounds × 2 budgets identical to HEAD (`c159b6a4…`); full suite 375 passed, 1 xfailed, 2 Windows-only TLS errors |
| ★T1.5 | Staged institution checkpoints (pending → promote / discard) | done | this commit | C1 xfail now passes (first and later turn); promotion verified by fingerprint; lost settlement finished on restart, repeatable; restart reconciles two owners by each one's base + 1 (winner promoted, superseded discarded, unknown kept); late old attempt refused; crash before replace, after replace, during staging; staging 15 passed, session 18 passed, full suite 397 passed, 0 errors |
| ★T1.6 | Deterministic RNG per role (dropout seeding, thread-safe seeded construction) | done | this commit | `batch-v2` policy recorded in the manifest; (1) three repeated four-hospital sessions give identical fingerprints incl. optimizer state (legacy sessions differ); (2) actual augmented tensors of splits (1,4), (3,2), (2,1,2) across epoch boundaries equal one uninterrupted assignment, replay and retry equal; dropout masks follow position; other-role construction does not perturb a stream; legacy digest still pinned; full suite 412 passed. Multi-process confirmation waits for T0.8 |
| ★T2.1 | Experiment: sequential vs same-base synchronous Backbone averaging | done | this commit | 3 seeds, paired, batch-v2, production recipe; all pairing checks pass (start, partitions, inputs, noise draws, LRs, steps, examples); averaging - sequential macro val accuracy -8.54 / -12.37 / -8.89 points (mean -9.93, stdev 2.12); fails the provisional 2-point gate; no concurrency, so no speedup |
| ★T3.1 | Protobuf split-step contract and pinned stubs | done | this commit | `protos/coordinator/transport/split_step.proto` (`medweave.splitstep.v1`, Forward/Backward); stubs from pinned `grpcio-tools==1.81.2` import on `grpcio==1.85.4` / `protobuf==6.33.6`; regeneration reproduces the committed files byte for byte (a stale stub fails the test); forward and backward requests and replies round-trip with identity and tensor metadata; resend = same key and bytes, backward / reassigned attempt / other owner = different key; 12 tests; full suite 431 passed |
| ★T3.2 | Peer server with checks, dedup cache and ack frontier | done | this commit | `SplitStepPeer` + `start_server`; checks before torch also on cache hits; lost Backward reply over the generated stub returns the original reply bytes and the peer fingerprint equals a reference that ran Backward once; 4 simultaneous copies run the compute step once; conflict `ALREADY_EXISTS`, out of order / stale / evicted / restarted `FAILED_PRECONDITION`, never re-executed; mutation check: with dedup disabled both regressions fail; 75 tests (direct and real gRPC); transport 87, full suite 506 passed |
| ★T3.3 | Owner client: persistent channel, deadlines, bounded retry | done | this commit | `SplitStepClient` / `AttemptClient` / `RetryPolicy` (4 sends, 30 s step deadline, 10 s send cap, full jitter 0.2-2 s); lost Backward reply (aborted after the step, or held past the 1 s timeout) through the real client, stub and server: resent automatically with delivery 2, cached reply, one compute call, fingerprint equal to one execution; resent Forward perturbed and built once; one channel and stub across two attempts, closed with the client; permanent statuses stop after one send and halt the attempt; send limit, deadline during backoff and capped timeouts on a fake clock; 18 tests; transport 105, full suite 524 passed |
| ★T3.4 | Per-site mTLS and identity bound to the assignment | done | this commit | `make_certs.sh --site <id>` (CN and only SAN = site id, server+client auth; relay flow unchanged, both HTTPS relay tests pass on Windows); `tls.SiteTLS`, `caller_site`; owner verifies the assigned provider via target name, provider serves only the attempt's owner before any check or cache; loopback mTLS: assigned pair completes Forward/Backward; no client cert, untrusted CA either side, wrong provider fail the handshake (UNAVAILABLE, 3 sends, nothing reaches the provider); wrong owner PERMISSION_DENIED after 1 send; another trusted site replaying the owner's cached request gets no tensor, no compute; inst-2 provides then owns; 11 tests; transport 116, full suite 535 passed |
| ★T3.5 | Direct-transport parity with `train_batches` | done | this commit | loopback evidence only: 5-batch batch-v2 turn (cursor 3, augmentation, dropout, noise 0.15) over `connect_tls` + `SplitStepPeer` equals `train_batches` exactly: Head, Tail, both owner optimizers, Backbone and its optimizer fingerprints after every batch, Backbone update, loss, accuracy, 5 batches / 20 samples; same with the Backward reply of batch 2 lost after the step (resent once, gradient applied once); first divergence before the fix: batch 0, Backbone forward, channels-last vs contiguous input (4e-6), fixed by computing received tensors contiguous at the cut; clean `dcb2e59` full suite 535 passed; now transport 120, full suite 540 passed |
| ★T3.6 | Message-level fault hook (dup / reorder / drop / delay) | done | this commit | opt-in `FaultInjector` (`start_server(faults=)`); fault = f(seed, key, delivery, direction); seeds 0, 9, 21 (drop 0.1, duplicate 0.1, delay 0.1 at 0.05 s) each fire all five request/reply fault kinds and end exactly in the fault-free state; seed 9's recorded schedule (12 faults) replays the same 31-event trace; request drop never reached the provider, reply drop after it ran; seed 10, all-F2-requests-dropped and all-B2-replies-dropped exhaust 3 sends: `UNAVAILABLE`, may_have_run true, nothing later sent, provider ran F0-F2 / F0-B1 / F0-B2; held B1 d1 released after F2's reply, replayed, Backward 1 stepped once; 11 fault tests (5 repeats stable); transport 131, full suite 551 passed |
| ★T3.7 | Bytes and step latency per link; relay vs direct | done | this commit | localhost only: 6 alternating runs x 40 batches of 64, 5 warm-up, 8 torch threads, identical fingerprints on both paths; Forward p50/p95 relay 74.5/102.5 ms, gRPC 76.7/95.3 ms; Backward relay 75.5/109.3, gRPC 80.6/102.4 (210 samples each; per-run p50 ranges overlap); application bytes per batch: raw 6,422,528, gRPC 6,422,858, relay 12,861,042 (x2.0024: every payload crosses two legs, 8 TLS connections per batch); no retries or failures; 10 s RPC timeout stays provisional; full suite 555 passed |

## G2 — Durable coordination

| ID | Item | Status | Commits | Evidence |
|---|---|---|---|---|
| ★C1 | Spike: etcd client from Python (generated bindings / gateway / Go adapter) | done | this commit | selected: stubs generated from etcd v3.6.17 protos on the existing grpcio 1.85.4 / protobuf 6.33.6 pins (DECISIONS); disposable single-member etcd 3.6.17 windows-amd64; stale-coordinator rejection (record and Election API) and watch resume passed on generated gRPC and gateway JSON under Python 3.13.7 and 3.14.6: stale fence `succeeded=false`, protected value and store revision unchanged, B's write lands; resume from last revision + 1 delivered exactly the missed changes; compacted resume canceled with `compact_revision`; 5 runs, 250 checks, 0 failed; etcd3 0.12.0 fails to import on protobuf 6; etcd3gw 2.8.0 drops compaction cancels; Go adapter assessed, not exercised (no toolchain); Linux and five voters not yet run; full suite 560 passed, 2 skipped |
| ★C2 | Local five-voter etcd harness | done | this commit | native loopback processes (Docker Compose pending: no engine here); 5 distinct voting members, one cluster ID, all agree on the leader; marker 1 committed; current leader + one other killed with membership kept; with exactly 3 alive a new leader (term 3) was observed 0.99–1.61 s after both exited and marker 2 committed 1–7 ms later; both markers linearizable on the survivors; the 2 restarted on their original data dirs and member IDs and all 5 converged 1.05–1.16 s after the restart; 6 runs, 72 checks, 0 failed; startup failure and timeout clean up only harness processes and dirs (offline tests); loopback only, local test tuning (heartbeat 100 ms, election 1000 ms); full suite with live etcd tests 566 passed, 0 skipped (563 passed, 3 skipped without the env vars) |
| ★T4.1 | `ControlStore` protocol, in-memory store, shared contract tests | done | this commit | in-memory contract evidence only (C3 must show the same on etcd): one fenced history per run; a publication records parent, version, accepted attempts, consumed contributions, artifact manifest and cursors in one write (+1 revision); two publishers racing on one parent: exactly one transition in each of 5 rounds, the loser advanced nothing; a retry after a lost ack returned the original version with an identical snapshot (no second version or cursor advance), also after the head moved on; a former leader that stays connected is refused on all 6 writes with state unchanged while the successor writes; only hospitals lead; check_fence written by the project owner (11 cases); 40 shared contract tests + 11 fence tests = 51 passed; mutation check: 3 deliberately broken behaviours each caught; full suite with live etcd 617 passed, 0 skipped (3 live tests ran) |
| C3 | `EtcdControlStore` passing the contract tests | done | this commit | the 40 shared contract tests ran unchanged against etcd (C2 five-voter loopback cluster, isolated namespace per test, handles spread over the members) and against memory: 40 + 40 passed; `contract.py` byte-identical to `392df11`; each protected write is one transaction comparing the leader key's creation revision and holder/generation/epoch value, the run range unchanged since the read and each decision key's revision or absence; etcd-only regressions: publisher held between its decision and its transaction while leadership moved: its one transaction failed, `StaleLeader`/superseded, no version, consumption or cursor change, successor published; publisher held while another connection published: transaction failed, decision redone as `PARENT_MOVED`; replay after a lost ack and a later version returned the original version from another member; mutation check: without the in-transaction fence comparison only the held-publisher regression fails (the shared contract cannot see it), without the read comparisons the race and changed-record tests fail; 5 repeat runs 43/43; bindings namespaced in `coordinator.control.etcdpb` (no top-level `etcd` module loaded); full suite with live etcd 662 passed, 0 skipped. Coordination metadata only: artifact evidence still fixtures (C4); G2 stays open |
| C4 | Content-addressed artifact store (local, then S3) | done | this commit | offline evidence only (temporary directories and an offline S3 request double; live regional durability pending AWS authorization): replicate hashes the bytes, conditionally creates object then manifest per region, reads both back and verifies, and gives evidence only with 3 distinct eligible hospital regions; decisive test on both region backends x both control backends (memory, healthy five-voter etcd): with the third region down, admission and publication were refused with state, attempt and cursor unchanged; after restoring it the retry verified the 2 existing copies, created the third, and the history advanced exactly once (replay `ALREADY`, cursor 4); corrupt bytes at the digest key not counted and not overwritten; duplicate region label and two labels for one location refused; concurrent identical creators both got evidence with one copy per region; witness and private checkpoints refused; grace-period cleanup through fenced condemn / collected / rearm: committed versions and admitted (consumed and pending) contributions kept, orphans (unreferenced and partially replicated) removed; publisher racing cleanup refused in each order and inside the deletion window, then replicated again and rearmed; interrupted collection resumed; etcd regression: a condemnation held before its transaction loses to an admission; mutation check: 4 deliberately broken behaviours each caught; artifacts 53 passed (14 on etcd), control 111 passed (51 on etcd); `contract.py` unchanged; full suite with live etcd 730 passed, 0 skipped |
| T4.2 | Cursor-driven session driver | done | this commit | sequential direct-path sessions over real loopback mutual TLS (per-site certificates and ports), temporary hospital artifact directories (C4 three-region evidence) and both control backends (memory; C2 five-voter etcd, all 5 voters running); every attempt assigned at the store's head and the owner's committed cursor, learning rate from the logical turn index, batch-v2; uninterrupted 2-round session (8 versions) bit-identical to the same tasks chained in process (Backbone, all 4 private checkpoints, cursors); at every admission the owner's cursor and committed checkpoint were unchanged and the outcome unknown; decisive regression: owner inst-4 staged attempt 1 of r1-inst-4, provider inst-1 lost before publication, attempt 2 on inst-2 started from the same base 3, cursor 0, learning rate and committed private state (owner-loaded and provider-loaded fingerprints equal); attempt 1's late reply refused `SUPERSEDED` with the snapshot unchanged, before and after attempt 2's publication; settlement discarded attempt 1 and promoted attempt 2 (v4); inst-4's cursor advanced exactly once per committed task (2, 4); final state equal to the uninterrupted reference; provider lost mid-turn (`StepFailed` UNAVAILABLE): nothing staged, reassigned, equal to reference; owner lost after staging: attempt aborted, deferred, back mid-round but rejoined only at the round boundary, discarded its pending state, resumed at committed cursor 2 (not round-based 4), 3-round result equal to the reference without that task; owner lost after reporting: published while away (committed checkpoint behind the store, never ahead), promoted on return; mutation check: 7 broken rules each caught; session 13 passed (6 on etcd); full suite with live etcd 745 passed, 0 skipped. Coordinator death is C5; G2 stays open |
| C5 | Recovery from authoritative records on leader change | done | this commit | coordinator run as its own OS process holding the etcd leader lease (TTL 3 s), killed without resignation (`Popen.kill`) at exact barriers while the four hospitals (state, staged and committed checkpoints, mTLS ports), temporary artifact regions and the five-voter etcd cluster stayed up; successor inst-1 was refused (`LeadershipHeld`) until the lease lapsed, then took epoch 2 in the same generation g1 (2.41 s / 2.61 s after the kill) with a new `SessionDriver`; before commit (killed after admission of r2-inst-2/1, parent v5): cursor 2 and committed private checkpoint unchanged, outcome unknown; the old leader's delayed publication `StaleLeader` with the snapshot unchanged; recovery adopted the admitted contribution (three-region shared copies + owner's staged digest) and published v6 under the new fence, cursor 2 -> 4, private state promoted, exactly one transition; after commit (killed after etcd accepted v6, before settlement): successor found v6, promoted the staged checkpoint, resumed at r2-inst-3, no second attempt, training or publication of the task; old leader's replayed publication and abort `StaleLeader`, snapshot unchanged; recovery run twice (second on a new driver object) wrote nothing; both sessions finished equal to the uninterrupted reference (Backbone, 4 private checkpoints, cursors); in-process variant on memory and etcd adds rerun when the owner lost its staged state and when an attempt was open; new read `admitted` with a shared contract on both backends (`contract.py` unchanged); mutation check: 5 broken rules each caught; full suite with live etcd 757 passed, 0 skipped. Restore into a fresh generation is C6; G2 stays open |
| C6 | Backup restore into a fresh cluster generation (disaster restore) | done | this commit | real `etcdctl` snapshot at revision 15 (head v4); the original cluster then committed v5 (r2-inst-1/2) and was killed with its data removed; `etcdutl` restore into five new voters (new cluster and member IDs, revision bumped to 1,000,015); the restored cluster carried the old leader record exactly (old fence HOLDS against it) until `establish_generation` g1 -> g2 deleted it in one transaction before any write (repeat: no-op); a client configured for g1 refused (`WrongGeneration`); same holder inst-3 re-elected g2 epoch 2 rev 1,000,017; old fence (g1 epoch 1 rev 2) and a forged g1 fence with the live epoch and revision both `WRONG_GENERATION`, snapshot unchanged; reconciliation (read-only, before any training or promotion): v0..v4 and consumed updates verified in >= 3 regions, the 2 post-snapshot artifacts unreferenced, inst-1 AHEAD (r2-inst-1/2 at v5) rolled back to its hash-verified backup of r1-inst-1/1, others kept; the restored session republished v5 with the same number and Backbone digest but contribution r2-inst-1/1, and the quarantined checkpoint still does not belong; final state equal to the uninterrupted reference; no backup: BLOCK (project owner's policy), cursor stays 2, task deferred, no attempt; snapshot at the admitted-but-unpublished boundary (revision 17): the admitted update counted as referenced with its actual copies, 3 copies -> adopted, 1 copy missing -> rerun ('shared update verified in 2 regions'), both equal to the reference, post-snapshot v5 unreferenced; finding: contribution ids repeat across a restore (a provider refused a reused id), so hospitals rejoin with fresh serving state and unproven pending / archived files are quarantined; mutation check: 5 broken rules each caught; restore + recovery + death with live etcd 18 passed; full suite with live etcd 765 passed, 0 skipped on the rerun (the first run had 3 unexplained intermittent failures, see WORKLOG). Not exercised: DNS/endpoint cutover, per-generation certificates, a still-running old cluster; G2 stays open |

## Platform (apply only on explicit go-ahead)

| ID | Item | Status | Commits | Evidence |
|---|---|---|---|---|
| P1 | AWS preflight: regions, zones, images, quotas | done | `99e2590` | `aws_preflight.py` ran for full-4r with no problems: zones aps1-az1, apse1-az1, apne1-az1, apse2-az1, apne2-az1; verified Ubuntu 24.04 AMIs; 16 vCPU quota with 12 of headroom per region; VPC headroom 3 (D6) |
| P2 | Budget alerts, expiry tags, teardown inventory, cutoff | done | `99e2590` | For `g3-1216` (D6): a $25 budget with the alert email passed only through the environment; `expires-at` tags; the watchdog armed before apply (it did not arm on Windows until `99e2590`); on-host power-off timers on all five hosts. After `tofu destroy` (128 resources), `aws_inventory` exited 0: nothing remains and four KMS keys are `PendingDeletion` |
| P3 | OpenTofu: five VPCs, peering, security groups, SSM, EC2, regional S3 + KMS | done | `99e2590` | full-4r saved plan with 128 to add (sha256 `64e0cc4d…`), applied, operated over SSM and destroyed cleanly (D6) |
| P4 | Pinned images, per-site certificates, private names | done | `bf715de` | AMIs pinned by the P1 pins file. The code was pinned as a source archive checked by sha256, with pinned CPU `torch==2.15.0`. Per-site bundles and a separate etcd PKI. Each host read only its own files (open audits, D6). No container image was used |
| P5 | WAN measurement matrix | done | `e59a40f` | 50 ICMP echoes each way on all ten paths, 0% loss, averages 31.5–173.7 ms (D6). WAN bytes and step latency per link are not covered (G1) |
| P6 | Two-region smoke, then four sites + witness | done (four sites + witness) | `bf715de` | Four hospitals and the witness ran two sessions on AWS (D6). The separate two-region smoke was not run; its E4–E7 measurements remain under G1 |

## G3 — Four-way training

| ID | Item | Status | Commits | Evidence |
|---|---|---|---|---|
| T5.1 | Owner / provider slot reservation with a common lease | done | this commit | in process, one monotonic clock, ring inst-1→2→3→4→1 over loopback mutual TLS, 4 batches per owner: all four owners in batch work together for 208.2 ms (latest start before earliest finish); every owner completed and its lease completed; each site provided for one attempt (8 steps) while training its own; every ledger sample held at most one lease per slot, all 8 slots by 4 leases while running; a fifth reservation `BUSY`; every attempt's private state and update equal its isolated reference. Expiry race (fake clock): the expired attempt's renew / release / complete refused (superseded), it could not collect the update or publish, ledger and store unchanged, the successor published. The full suite exposed a random-stream race (a DataLoader's base-seed draw changing another owner's seeded construction); fixed for batch-v2, regression-tested, 0/80 failing trials after (17/100 before). `check_lease` written by the project owner. Full suite with live etcd: 783 passed, 0 skipped, exit 0 (log in WORKLOG). |
| T5.2 | Per-run policy interface and synchronous Backbone FedAvg | done | this commit | per-run policy key pinned in the manifest (`sync-backbone-fedavg:weights=samples,floor,deadline`; batch-v2 required); one window per parent pins parent, eligible attempts, budget, floor and deadline, freezes accepted ids before reducing and publishes at most once; T2.1 float64 delta merge in sorted owner order, schema-checked, non-floating tensors kept only if every update agrees. Hand-calculated unequal samples (10/30/20/40): weights 0.1/0.3/0.2/0.4, merge [1.4, 1.1] (equal-owner would give [2.0, 0.5]). T5.1 ring, four concurrent owners: 24 delivery orders give one identical publication, one v0→v1 transition, bit-equal to T2.1's averaging; one cursor advance per owner; each owner promoted its own Head/Tail. Deadline (fake clock) with 3 of 4: v2 from three, excluded owner's cursor and committed checkpoint unchanged, its late reply `LATE`; below the floor nothing published, all attempts aborted. Identical redelivery `ALREADY` (recorded outcome), conflict / second attempt never counted, stale-parent publish `PARENT_MOVED` with the head unchanged. Weights written by the project owner. The full suite also exposed a test-fixture lease leak (a closed etcd store's leader lease expiring inside a later test); the fixture now revokes it at teardown, regression-tested. Full suite with live etcd: 840 passed, 0 skipped, exit 0 (log in WORKLOG). |
| T5.3 | Localhost four-process concurrent run | done | this commit | four hospital processes plus a coordinator process and five etcd voters (11 distinct pids); aggregation window durable in the control store (pinned terms, store-clock deadline as an etcd lease, frozen cohort the publication must consume) and the slot ledger on etcd (one lease per pair, T5.1 rules); clocks calibrated before and after (QueryPerformanceCounter, offsets within ±69 µs); real PathMNIST, 32 batches per owner: all four owners in batch work together for 1029.1 ms, each site serving 64 provider steps, merged Backbone, every private checkpoint and cursor equal to the same-work reference. Coordinator killed after freezing a deadline cohort and before publication: successor (fresh fence, epoch 2) read the exact frozen ids and parent from etcd and published v1 once; late contribution `LATE`, replay `ALREADY`, store unchanged, versions [0, 1], one cursor advance each, excluded owner untouched. Command and traces in WORKLOG. Full suite with live etcd: 877 passed, 0 skipped, exit 0; focused live 255 passed (logs in WORKLOG). |
| T5.4 | Second model adapter and incompatible-contribution rejection | done | this commit | presets `path_cnn_v1-group` v1 (default, = Flower `MODEL_CONFIG`; v1 manifest id unchanged) and `path_cnn_v2-group` v1 (Backbone 4 convs / 277,632 params vs 2 / 92,736; same cut shapes); manifest pins id, version, schema, boundaries; coordinator and hospitals resolve the preset with `adapter_of(manifest)` (genesis, private layers, checkpoint loading, provider Backbone, both split-step boundaries). Real PathMNIST, 16 batches, batch-v2, sample-weighted, one four-process job per preset: v1 overlap 402.2 ms, v2 497.5 ms; published Backbone, all private checkpoints and cursors equal to that preset's same-work reference; v2 published 4 Backbone convs and every site's Head 2 convs (v1: 2 and 1). Rejection: a valid v1 contribution offered to a v2 window refused by manifest; a valid v2 assignment with a correctly hashed v1-Backbone artifact refused by shared-tensor schema; after each, control snapshot and artifact regions unchanged, nothing admitted, no version, no cursor advance, nothing promoted; the same window then published the valid v2 cohort equal to the v2 reference. Each guard shown decisive by mutation. Flower tests 97 passed. Full suite with live etcd: 890 passed, 0 skipped, exit 0; focused live 352 passed (logs in WORKLOG). Details in WORKLOG. |
| T5.5 | Four-region AWS run | done | `bf715de`, `e59a40f`, `3e55c86` | `g3-1216` (D6): one full-epoch round with exact same-work parity and a proven 66.75 s overlap; five rounds with adaptive placement, slowest owner 136.8 s → 103.6–110.1 s, test accuracy 0.829–0.834 at r5 across the four hospitals; refusals, isolation audits and teardown inventory recorded. Per-task learning-rate finding in DECISIONS |

## G4 / G5 — Recovery, policy, evidence

Paired mid-turn checkpoints · provider replacement · FedBuff with bounded staleness · FedNova ·
FedProx · FedCompass budgets · scaled FP16 · fault harness · release hand-off · results manifest ·
final report. Broken into items when G3 is in progress.

| ID | Item | Status | Commits | Evidence |
|---|---|---|---|---|
| D1 | Observatory: evaluator walkthrough on the live pipeline | done | this commit | 8 screens on real code (`observatory/README.md`); browser run on real PathMNIST 2026-12-11: publish round equal to the same-work reference, recover 7/7 checks (lease lapse 3.16 s, A epoch 2), all five faults one training step, serve urgent p95 30.6 ms; see WORKLOG 2026-12-11 |
| D2 | Recover adaptive placement after `0a1eae5` | done | `e75953f` | Both new tests failed before the fix. Afterward 20 targeted tests passed, then 938 passed with etcd and OpenTofu, no skips. See WORKLOG 2026-12-16. |
| D3 | Preserve the Observatory pin through branch cleanup | done | `38100fd` | Missing-object regression, 6 Observatory tests, production build and browser mixed load. Combined test results in WORKLOG. |
| D4 | Portable watchdog preflight test | done | this commit | PR #4 Linux caught a missing execute bit on the dummy binary. The watchdog itself is unchanged. |
| D10 | Console behind a Mumbai load balancer (phase 1) | done locally | this commit | `console/` and `infra/tofu/console/`. 35 tests; real-process smoke over HTTP; `tofu validate` passes and `tofu plan` against the live Mumbai VPC adds 16 resources, changes 0, destroys 0. **Nothing applied.** Training control from the page (SSM) and inference wait for approval; see WORKLOG D10 |
| D11 | Control plane dashboard on the internet behind a login gate | done locally | this commit | Merged `demo/newui-batch-infer` (`68a9ec7`), added `console/gate.py` (default deny, HTTP and `/ws`). 57 tests incl. the real app with AWS calls patched to raise; page builds; plan 16/0/0. **Nothing applied.** Needs `allowed_cidrs`, apply, cert import, host install, IAM policy; see WORKLOG D11 |
| D12 | Observatory page rebuilt in TypeScript; session dashboard folded in | done locally | `fb897bf`..this commit | Six areas, globe, guided demo (3 and 10 min), split model in 3D; 8 Playwright tests on the production build with the backend mocked; live lab checked in the browser: publish v0→v1 equal to the reference, recover 7/7 (lapse 2.55 s, A epoch 2), drop-reply fault one training step, mixed load urgent p95 30.9 ms. Branch not pushed; see WORKLOG D12 |
| D13 | Observatory reads the live AWS deployment (`--cloud`, read-only, SSM) | done locally | this commit | Five instances started with the owner's approval; live poll: 5/5 running, 5/5 etcd answering, leader C Tokyo term 8, all units active, aws-full-4r epoch 1, no coordinator, latest v1; live predictions from Inference › One request via the Mumbai control plane (lymphocytes 0.997, 34 ms pipeline); `/api/cloud` checked free of ids and IPs; 10 Playwright tests, 15 observatory unit tests. See WORKLOG D13 |

## Blockers and open questions

- SPEC §1.7 excludes complex fault tolerance and SPEC §3.5 needs all four members to agree on spec
  changes: the T0.5 proposal (`spec-phase4-proposal.md`, 9 approval items) is awaiting sign-off.
- **T3.1 → T0.5 item 3:** the split-step contract is a proposal under item 3 (direct gRPC) and a new
  shared interface (`shared_interfaces.md` §12); it needs the four-member approval before it replaces the
  relay in the distributed path. The Flower path is unchanged.
- **T2.1 → T0.5 item 6:** averaging costs about 10 points at equal work; the governing plan sets no
  threshold, the provisional 2-point gate (laptop plan D5) fails. Concurrent averaging as the phase 4 target
  needs a team decision; recommended: sequential training plus the concurrency demonstration.
- **Green-suite rule:** commits `8f239eb`, `c1da996`, `f3759ac` and `5fc1655` were made with the two
  Windows-only HTTPS relay fixture errors present, which the rule does not allow. Fixed by `4865463`
  (T0.6); every commit from there on has a green suite.
- Under `randomness-policy = round-v1` (the Flower default) in-process sessions are still not
  bit-reproducible: legacy dropout draws from the process-wide generator. `batch-v2` (T1.6) is
  reproducible; switching the Flower default is a team decision, since it changes the baseline's
  augmentation and dropout.
- T1.4 added `training_loader_at` / `round_cursor` to Member 3's `institution_data` (additive; `training_loader`
  unchanged in behaviour). T5.1 added an optional `generator` to `training_loader_at` (default unchanged).
  Member 3 to review.
- Concurrent owners need `batch-v2`: under `round-v1` the loader and legacy dropout still draw from the
  process-wide generator, which can change another owner's model construction (T5.1). Since T5.2,
  `run_concurrently` and every synchronous-averaging run refuse round-v1.
- T5.2 pins a run's aggregation policy in the existing `RunManifest.aggregation_policy` string
  (`sync-backbone-fedavg:weights=samples,floor=<n>,deadline=<s>`); part of the T1.3 record contract under
  T0.5 review. Weights by samples (project owner's choice). Since T5.3 the window is a control record
  (`open_window` / `freeze_window`), also part of the §13 contract under T0.5 review.
- T5.4 pins the model preset in the existing `RunManifest.adapter` / `adapter_version` fields (`path_cnn_v1-group`
  or `path_cnn_v2-group`, version `1`); the ids and `path_cnn_v2_config` join the T1.3 contract under T0.5 review.
- The T1.3 records are a cross-member contract; add them to `docs/shared_interfaces.md` once T0.5 is
  approved (that document asks for agreement before shared contracts change).
- T1.1 changed Member 1's `coordinator/flower_app/` (`client_app.py`, `protocol.py`). Done on Member 2's
  go-ahead ahead of the team review; Member 1 still needs to review it (approval item 8).
- Confirm AWS account, enabled regions, budget, and whether an etcd-internal leader on the witness
  is acceptable (training plan §3).
- Local Python is 3.13; the Docker image pins 3.14.
- The site agent's call surface and authorization rules (`coordinator/agent/service.py`) and the separate etcd PKI
  join the T0.5 review with the other phase 4 contracts.
- T0.8 passed in WSL Ubuntu on Python 3.12.3 (two runs). Not yet run on the image's Python 3.14 or in
  hosted CI.
- AWS access: the 16 Dec inventory used read-only API calls. `medweave-readonly` (ReadOnlyAccess, through IAM Identity
  Center) is needed for the P1 preflight and `tofu plan`; `medweave-deploy` only after approval. Its
  sign-in session must outlast the watchdog's deadline. The budget alert e-mail is passed at apply time and
  never committed.

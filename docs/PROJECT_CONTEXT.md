# MedWeave: project context

One file that says where things are, what is proven, and how the report, slides and paper get built.
Updated 2026-12-16 during integration. Where this file and a source document disagree, the
source wins; fix this file in the same commit.

## 1. Picking the work up (two people, or two sessions)

Git is the only thing both sides share. Anything not committed does not travel.

1. `git fetch --all --prune`, switch to the branch you are continuing, `git pull --ff-only`.
2. Read, in order: this file, then `docs/distributed/PROGRESS.md` (**Next up**), then the last entry of
   `docs/distributed/WORKLOG.md`.
3. Record a design choice in `docs/DECISIONS.md` (`## [YYYY-MM-DD] Title`, with Decision, Why, Rejected
   alternatives, Risks). Update the PROGRESS row and add a WORKLOG entry in the same commit as the work.
4. Record next steps in WORKLOG and commit. Push only with authorization.
5. Two sessions never work on one branch at once. If the other side is mid-task, branch from theirs.

**Local files** (keep secrets and private state on their authorized hosts): the local instructions file and
`.remember/` (local only), `docs/temp.md`, `.git/hooks/commit-msg` (the conventional-commit and no-attribution guard), and
everything under `.medweave_local/` (certificates, data, etcd binary, raw run evidence, logs).

Commit rules: conventional commits, `type(scope): summary` of at most 72 characters; no co-author
trailers and no tool names in commits, branch names or tracked files; stage explicit paths only; never
commit `data/`, `mlruns/`, `.medweave_local/`, checkpoints or credentials.

## 2. Integration history (2026-12-16)

Use `git fetch --prune origin` and `git branch -r --no-merged origin/main` for current status.
Use revisions for reproduction because branch names can disappear after review.

| Source | Revision | State on 2026-12-16 |
|---|---|---|
| `main` before integration | `92cb160` | Includes the original distributed training work through `970e971` |
| PR #3 `feature/pathmnist-reporting` | merged as `60cb7cf` | PathMNIST reproduction, figures and recipe notes |
| PR #4 `training-demo` | merged as `c542ecc` (merge commit; head `cb901e0`) | Observatory, AWS handoff, corrected adaptive placement (`e75953f`), fetch-by-commit pin (`38100fd`), portable watchdog test. Linux and Windows CI and the secret scan passed. Branch deleted after merge. |
| PR #5 `fix/inference-integration` | head `71b5d05`, **open** | Regional inference node plus failover tests; includes `66532ec` and the pinned scheduler `6cf2b07`. Windows CI passes. Linux CI fails one test, see the note below. Do not merge until that is explained. |
| `feature/inference-node` | `66532ec` | Contained in PR #5. Delete after #5 merges. |
| `feature/inference-mvp` | `7f43244` | Three commits not in `main` or either PR (`8761340`, `7790973`, `7f43244`). Keep. |

The Observatory's Serve screen pins the scheduler at `6cf2b07`, which `main` does not yet contain.
It is reachable only from PR #5, `feature/inference-node` and `feature/inference-mvp`, so merge #5 with a
merge commit (never squash) and keep those branches until it is on `main`.

## 3. The system in one page

- **Task:** 9-class PathMNIST histology classifier (28x28 patches), four simulated hospitals
  (`inst-1..4`, shown as A to D) plus a witness site.
- **U-shaped split learning:** each hospital keeps its Head and Tail and its labels; the shared Backbone
  runs on a peer hospital. Only noisy activations and gradients cross the wire.
- **Transport:** owner-to-provider gRPC (`medweave.splitstep.v1`) over per-site mutual TLS, with
  deduplication, bounded retry and an opt-in fault injector.
- **Control plane:** five etcd voters (four hospitals and the witness). The coordinator role is a leased
  fence (holder, generation, epoch); every protected write is one etcd transaction that checks it.
- **Training round:** a durable aggregation window (deadline held by etcd) collects same-base Backbone
  updates, freezes the accepted list, and publishes one new version, exactly once. A successor
  coordinator can finish a frozen window from the records.
- **Artifacts:** each update and version is copied to three verified hospital regions before admission.
- **Serving:** urgent, routine and batch classes with a per-hospital ceiling.
- **Where to read more:** `docs/CODEBASE.md` (map), `docs/medweave-distributed-training-plan.md` and
  `docs/medweave-distributed-design.md` (plan and design), `docs/SPEC.md`, `docs/shared_interfaces.md`.

## 4. What is proven, and where the record is

Unless marked otherwise, training measurements are from one development laptop (Windows 11, Python 3.13.7, torch 2.15.0+cpu, etcd 3.6.17).
"Local-only" means the raw record is under the git-ignored `.medweave_local/`; see the archive
in section 7.

| Claim | Number | Source (PROGRESS / branch) | Revision, date | Raw record |
|---|---|---|---|---|
| Full test suite, live etcd | 932 passed, 4 skipped (need `MEDWEAVE_TOFU_BIN`), exit 0, 8 min 51 s | WORKLOG 2026-12-11 | `5bdaf0e`, 2026-12-11 | local-only: `logs/full-suite-observatory-20261211.log` |
| Same suite at `0a1eae5` | **16 failed**, 916 passed, 4 skipped, 6 min 53 s. Cause: `AdaptiveScheduler.place` in `coordinator/scheduling/adaptive.py` records only one of its candidate pairs (the `pair_edges` comprehension uses a leaked `pair` variable as its key), so the placement is nearly empty and the round stops with `NoQuorumError`. Fails every concurrent-round test and the four-process, cross-host and incompatible-preset tests. Keying the comprehension by `(owner, provider)` made all 18 tests in those five files pass in a scratch checkout (log `logs/affected-with-matcher-fix-20261216.log`); see WORKLOG for the fix and follow-up runs | this file; 2026-12-16 | `0a1eae5` | local-only: `logs/full-suite-training-demo-0a1eae5-20261216.log` |
| Corrected training branch | 938 passed with live etcd and OpenTofu, zero skipped | WORKLOG D2 | `e75953f`, 2026-12-16 | local-only `logs/training16.log` |
| Combined checkout before the Observatory hint change | 1,225 passed, 12 skipped with live etcd | WORKLOG D3 | `803d28b` and `71b5d05`, 2026-12-16 | local-only `logs/integrated16.log` |
| Four hospital processes train at once | all four in batch work together for 1029.1 ms (clock offsets within ±69 us); merged Backbone, private checkpoints and cursors equal the same-work reference; real PathMNIST, 32 batches per owner | T5.3 | `970e971`, 2026-12-01 | local-only: `t53/run-20261201T103016/evidence.json`; tracked replay `observatory/recorded/t53-overlap.json` |
| Coordinator death mid-publication | successor (epoch 2) published exactly the frozen list once; late update `LATE`, replay `ALREADY`, old fence refused | T5.3, C5 | `970e971` | `evidence.json` above |
| Same, run live in the demo | lease lapsed in 3.16 s, A took over at epoch 2, 7 of 7 checks | WORKLOG 2026-12-11 | `5bdaf0e` | demo session, not archived |
| Direct gRPC vs the HTTPS relay | 6,422,858 vs 12,861,042 bytes per batch (-50.1%); step latency not improved (Forward p50 76.7 vs 74.5 ms) | T3.7 | `8cee4b0`, 2026-11-29 | tracked: `experiments/results/transport_bench/` |
| Lost, repeated, delayed, reordered messages | seeds 0, 9, 21 each fire all five fault kinds and end in the fault-free state; one training step per fault | T3.2, T3.3, T3.6 | 2026-11 | tests under `tests/unit/transport/` |
| etcd leader failover | new leader 0.99 to 1.61 s after 2 of 5 voters stopped (3 alive); 6 runs, 72 checks | C2 | `4ac2ad4`, 2026-11-30 | tracked: `experiments/results/etcd_cluster/` |
| Averaging all four updates vs taking turns | mean -9.93 points macro validation accuracy (-8.54, -12.37, -8.89; stdev 2.12); fails the 2-point gate | T2.1, DECISIONS | `523a251` | tracked: `experiments/results/sync_backbone_avg/` |
| Two model presets, one four-process job each | v1 overlap 402.2 ms, v2 497.5 ms (16 batches); each equals its own reference; Backbone 92,736 vs 277,632 parameters; incompatible contributions refused before admission | T5.4 | `7a3696b`, 2026-12-01 | local-only: `t54/*/evidence.json` |
| Cross-host path, run as isolated hosts on one machine | published v1 equal to the reference; each host read only its own files; four wrong credentials refused | T5.5 readiness | `14f3514` | local-only logs |
| Flower baseline smoke | `finished:completed`, 3 min 32 s and 5 min 06 s (WSL Ubuntu, Python 3.12.3) | T0.8 | 2026-12-01 | local-only: `logs/t08-*` |
| Serving queue, mixed load | urgent wait p95 30.6 ms, batch p95 554.8 ms; peak batch queue 14; hospital D's urgent requests served as routine. Model time is a 40 ms sleep, so this measures the queue, not the model | WORKLOG 2026-12-11 | scheduler `6cf2b07` | demo session |
| PathMNIST accuracy | test accuracy 0.791 (baseline), 0.873 (+augmentation), 0.883 +/- 0.009 (+GroupNorm, weight decay, cosine LR); macro F1 0.834, ROC AUC 0.987; hospital gap 13.5 to 0.7 points | `feature/pathmnist-reporting`: `docs/cnn_improvements.md` | `d7f285c`, 2026-11-29 | figures in `docs/figures/` |
| AWS one-round validation (five regions: Mumbai, Singapore, Tokyo, Sydney hospitals; Seoul witness) | run `aws-full-4r-20261212-01`: leader `inst-3`, one window, four attempts of 4 batches and 16 samples each, all four contributions accepted at weight 0.25, version 1 published and replicated to the four hospital regions, report ends `done`. A plumbing check, not a quality result | `docs/AWS_INFRASTRUCTURE_HANDOFF.md`, snapshot 2026-12-12, written from shared command output; **not independently verified here** | code revision **not recorded** (source archive built on the project computer) | the run's report on the hospital nodes; not in the repository |
| AWS cost estimate (the planned two-region smoke only) | expected $0.55, cutoff at 3 h $1.36, destroyed a day late $1.52, a week late $1.92. These are estimates; the cost of the five-region run above is not recorded anywhere | P1, `aws-readiness.md` section 7.3 | `ef37389` | local-only: `pricing/smoke-2r-20261202.json` |

## 5. What is not proven (say so in every deliverable)

- **AWS scope.** The handoff reports one bounded window. The raw report, source revision and
  actual cost are missing. No WAN matrix, AWS fault or scale campaign, full-data training or measured
  cross-region overlap is established. See [PROGRESS](distributed/PROGRESS.md) for open gates.
- **Possible running cost.** On 16 December a read-only check found all five handoff instances stopped,
  five attached volumes and five available NAT gateways. This check did not verify the training result
  or measure charges.
- **Concurrency costs accuracy.** Averaging all four updates scored 9.93 points lower than sequential
  turns at equal work (T2.1). The system shows overlap as a systems property, not a better model.
- **Accuracy table:** Step 3 is the mean of only 2 repeats (3 for the others), and the "centralized"
  reference (0.838) uses the Step 1 recipe, so it is not a like-for-like comparison with Step 3.
- **Open:** the Docker Compose etcd harness,
  coordinator death combined with etcd voter loss, the scale-out and scale-up benchmarks, anything in G4
  and G5. Efficiency (time to accuracy) and load-aware placement are partial or open.
- **Adaptive placement.** `tests/unit/coordinator/test_adaptive.py` covers a tied four-site ring
  and a scarce provider. Performance under WAN load remains unmeasured.
- **Serving evidence.** The Observatory tests queueing at `6cf2b07` using a sleep for model compute.
- **Not demonstrated on AWS:** inference serving, and application restart after an instance reboot (the
  site agents and coordinator were started by hand).

## 6. Deliverables

Nothing below is done unless ticked. Build each from section 4; do not add a number that is not there.

**Report (long form)**
- [ ] Problem and privacy model (`docs/SPEC.md`, `docs/features/data-and-privacy.md`)
- [ ] Architecture and design choices (`docs/medweave-distributed-design.md`, `docs/DECISIONS.md`)
- [ ] Implementation by component (`docs/CODEBASE.md`)
- [ ] Results (section 4) and the negative result (T2.1)
- [ ] Limitations (section 5); AWS runbook (`docs/distributed/aws-readiness.md`, plus
  `docs/AWS_INFRASTRUCTURE_HANDOFF.md` for what was actually deployed) and actual cost

**Slides** (the Observatory's eight screens are already the storyline: cluster, one batch, train
together, faults, publish, recover, serve, evidence)
- [ ] Problem and why split learning; [ ] architecture; [ ] one batch; [ ] four at once
- [ ] faults; [ ] exactly-once publish; [ ] kill the coordinator (the main event); [ ] serving
- [ ] what is proven and what is not; [ ] next steps

**IEEE-style paper** (two-column conference format, `IEEEtran`; check page limit and rules of the venue)
- [ ] Abstract, Introduction, Related work, System design, Implementation, Evaluation, Limitations,
  Conclusion
- Related-work topics to look up and cite properly (no references are collected yet; do not cite from
  memory): U-shaped and split learning; federated averaging and its asynchronous and staleness-aware
  variants named in the plan (FedBuff, FedNova, FedProx, FedCompass); MedMNIST and PathMNIST; Raft and
  etcd; leader leases and fencing tokens; mutual TLS.
- Claim discipline: each sentence with a number points to a row in section 4.

**Other documents**
- [ ] Refresh `README.md`; [ ] user guide: `observatory/README.md` exists; [ ] runbook for the AWS run.

## 7. Evidence archive

The local archive `.medweave_local/archives/evidence-20261216.zip` holds 57 files with a verified
SHA-256 manifest, including the evidence below. It stays on the original machine. Review local paths
and sensitive details before sharing any extracts. Selected sources include
`.medweave_local/t53/run-20261201T103016/evidence.json` (11 KB), `.medweave_local/t54/*/evidence.json`
(2 files, about 10 KB each), historical files from `.medweave_local/logs/`,
`.medweave_local/pricing/smoke-2r-20261202.json`. Also local-only: `.medweave_local/viva/` (a demo and
viva guide, not audited here).

## 8. Figures

| Figure | Data | Where |
|---|---|---|
| Overlap timeline | `observatory/recorded/t53-overlap.json` | tracked |
| Confusion matrix, learning curves, metrics by split, hospital agreement | `docs/figures/*.png` | `d7f285c` |
| Bytes and latency, relay vs direct | `experiments/results/transport_bench/` | tracked |
| Sequential vs averaging | `experiments/results/sync_backbone_avg/` | tracked |
| Architecture, message sequence, recovery sequence | redraw from the design doc | to do |
| Screens | run the Observatory (`python -m observatory`) | tracked code |

## 9. Reproduce

- Suite: `MEDWEAVE_ETCD_BIN=<etcd 3.6.17> venv/Scripts/python.exe -m pytest tests -q`
  (`tests/unit/experiments` is slow; run only the file you touched).
- Flower baseline: `coordinator/flower_app/run_local.sh --run-config "num-rounds=1"` (zsh; WSL on Windows).
- Four-process run and the demo: `venv/Scripts/python.exe -m observatory --build`, then press Start.
- Use the project venv: system Python 3.13 has protobuf 5, which cannot load the generated stubs.
- Details: `docs/distributed/baseline.md`, `observatory/README.md`.

## 10. People and stale documents

- Use `git shortlog -sne origin/main` for commit attribution. Confirm member roles with the team.
- **Stale:** `docs/PROJECT_IMPLEMENTATION_REPORT.md` describes `split_learning @ 90dacc4` (2026-11-12).
  Do not quote it for the current state.

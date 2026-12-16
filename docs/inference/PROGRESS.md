# Inference progress

Status: `todo` · `doing` · `done` · `blocked`. Update the row (status, commit, evidence) in the same
commit as the work.

## Next up

1. **Spec review** — the inference lead reviews this suite.
2. **Proposal** — all four members review [proposal.md](proposal.md).
3. **01, 02** — built and committed on `feature/inference`; CI not yet run. Next: **03**, the deployed path (needs the AWS and Modal go-ahead).

## Direction change (2026-12-07)

The inference track must demonstrate the distributed-systems properties (fault tolerance, availability,
priority, load balancing, scalability), so serving moves from one AWS gateway to a **regional node** per
region (gateway, scheduler, Backbone workers), with Modal as an extra worker pool. Slices 01 and 02 carry
over unchanged. Slices 03–07 are being rewritten around this; until then the rows below describe the old
single-gateway plan. First build, on `feature/inference-node` (not committed): the Backbone worker
(`serving/worker`), the node (`serving/node`: identity from the device certificate, entitlement, size
checks, replaceable placement), the PC client with ordered failover (`serving/client`) and the inference
certificate authority (`serving/pki`). Scheduler added (`serving/node/scheduler.py`): urgent/routine/batch classes limited by the lowest of request, site
and model ceilings; urgent volume cap; batch reserve; fair share by site weight; slack ordering; early "busy" with
retry-after; bounded queue with displacement; node load in `Status`. Evidence: 166 serving tests pass (72 new, 41
over real sockets and certificates, 19 scheduler rules), stable over five runs; breaking each of twelve rules made a
test fail; ruff clean. Separate processes on loopback:
worker, two nodes and the client CLI answer; killing a node moves the client to the other (2 attempts); killing
the worker too gives "not answered". Release used: untrained PathCNN, parity passed; the trained test
checkpoint is not on this machine. 
### MVP work (2026-12-16, `feature/inference-mvp` off `feature/inference-node` `66532ec`, not committed)

Scope: DECISIONS 2026-12-16 "Inference MVP scope". Done so far:
- **Importer accuracy check.** One adapter per training pipeline (`path_cnn_v1-group` ÷255,
  `path_cnn_v1-group-experiment` ÷127.5 − 1); `import-plugs --training-accuracy` refuses a pair more than 0.01
  below training's recorded accuracy. The test checkpoint was being served at 13–25%; release `b6d5790d7a44`
  now matches training exactly at all four sites (0.8171, 0.8444, 0.8350, 0.8291 on 7,180 images).
- **One certificate per PC, deny list, registry.** `issue-device <authority> <site> <pc>`; the node reads the
  site from the certificate's DNS name and refuses any non-device certificate (a peer certificate named like
  an entitled site used to pass); `denied_devices` in the serving manifest; the node follows the manifest file
  and takes only higher versions.
- **Modal test run** (one-off, removed): 503 at once with no container, and that request starts one (200
  after 5.2 s on a CPU container); 429 at `max_concurrency`; RBAC workspaces need the proxy token allowed per
  environment. Details in DECISIONS 2026-12-16 "Modal Server behaviour measured".

Evidence: serving tests 302 passed, 6 skipped (GPU), 3 failed: the pre-existing harness and proxy timing
failures below. 4 mutations of the new security and registry rules (deny check, device unit, one DNS name,
version must grow) each make a test fail; ruff clean.

Found, not yet fixed (Udit's code; needs a decision on who fixes):
- Neighbour load reports get a deadline equal to the poll interval (`peering.py:138`) and any failure drops
  the neighbour, so over a 120 ms link a node never forwards.
- `grpc.min_reconnect_backoff_ms=200` (client and peering channels) is also gRPC's minimum connect timeout:
  a first connection to a node about 35 ms or more away fails every time.
- The global call cap ahead of the fair scheduler (see spec 04 note).
- `test_proxy` asserts 0.4 s, which depends on how late the machine's timers fire.

Next: Modal worker pool (deploy module, `ModalBackend`, placement), monitoring, the `medweave-client` package.

### Measurement and fault-injection harness (2026-12-14, `feature/inference-node`, not committed)

Spec and results: `09-harness.md`. `python -m serving.harness <scenario>` runs real processes (worker + node per
region) behind fault-injecting TCP proxies and an open-loop load, and prints latency, availability and
throughput tables. Seven scenarios. Headline: with a region's workers dead, a hospital with no help is 0%
answered for the whole fault, with client failover or node neighbours it stays 100% (median 84 ms, from 9 ms);
urgent keeps a 142 ms median under a batch flood that leaves batch 18% answered; goodput scales linearly with
nodes and with slots. It also found a real bug: gRPC's default reconnect backoff (up to two minutes) left a
recovered node unused by clients; channels now reconnect within 2 s. 290 serving tests pass (22 new); 6 of 7
harness rules broken were caught (the seventh is guarded twice by design); ruff clean.

### Hostile-client tests (2026-12-14, `feature/inference-node`, not committed)

Seven tests talk to a node with a bare gRPC stub instead of the real client: a 300-request flood from one
hospital while another is served (not refused once), a flood refused quickly, a one-hour client deadline
held to the class cap, an unknown class number served as routine, urgent asked for without the right served
as routine, a message over the size limit refused. They found one real gap: a client that gave up
(cancelled or disconnected) while queued still had its request run on a worker. Fixed: waiting requests
now notice the caller has gone and leave the queue; a request cancelled as it is granted gives the slot back
and does not update the service-time estimate. Not found to be gaps: a per-site rate limit was suspected but
the queue bound and worst-first displacement held under 300 concurrent requests, so none was added.
268 serving tests pass; 6 rules broken, each caught.

### Neighbour-region placement (2026-12-14, `feature/inference-node`, not committed)

Spec: `08-neighbour-placement.md`. A node that cannot serve a request in time hands it to a neighbour node and
returns the neighbour's answer; the hospital sees a slower answer and the reply says which node ran it and how
long forwarding took. Triggers: workers down (remembered for a cooldown, so a dead worker is not retried per
request), busy, and, for urgent requests only, a neighbour whose expected wait plus round trip beats the local
wait by a margin. One hop only; the neighbour caps forwarded work, re-checks entitlement and sizes, and
schedules it under the hospital's own name. Nodes authenticate each other with a separate peer certificate.

Evidence: 259 serving tests pass (36 new), three full runs; 16 rules broken one at a time, 3 survived first
and each got a test, then all 16 were caught; ruff clean. Real processes (two workers, two nodes with
`--peer`, the client CLI talking only to node-a): healthy, node-a answers; after node-a's worker is killed the
same three images give the same predictions, "via node-a, run by node-b (+20 ms, then +2 ms)".

### Request grouping and the durable PC queue (2026-12-13, `feature/inference-node`, not committed)

**Request grouping.** A Backbone can be made to run several requests in one model run (`--max-batch N` on
`import-backbone`, ONNX only; the card records `max_batch`, default 1). Its batch dimension is open in the
file; the import checks a full batch row by row against one-at-a-time PyTorch, and the worker repeats that
check when it starts and refuses to start if grouped and single answers differ. The worker takes requests
that arrive while the model is busy, up to `max_batch`, oldest first, runs them together and gives each
caller its own row. There is no timer, so a request at an idle worker runs at once and alone. If a group
fails, each member is run alone so one bad request fails only itself. Measured honestly (PathCNN Backbone,
10-core Mac, real worker process behind HTTP): throughput is the same with and without grouping (about 2,800
requests/s at 32 callers), because each request costs about 0.8 ms in HTTP and protobuf against 0.1 ms in the
model; grouping cut model runs by about 30% (4,800 → 3,300) and added no latency when idle. Called on its
own, with no HTTP in front, grouping is slower for this model (thread hand-off costs more than the 0.1 ms it
saves). So it is opt-in per release and should be turned on where the model run dominates: a heavier
Backbone, a small VM, or a GPU worker on Modal.

**Durable PC queue.** `DurableClient` (`serving/client/durable.py`, store in `store.py`) accepts a request
onto disk before `submit` returns, then delivers it however long that takes. One SQLite file (WAL, fsync on
every change, owner-only, deleted data overwritten) holds a reference to each input file, never input bytes
or tensors. Senders claim rows atomically, most urgent class first then oldest; each attempt runs the Head
again, tries the nodes in order and, if none answers, waits longer each time (per-class start and cap,
jitter, never less than a busy node's retry-after). Every attempt carries the same request id. A request
ends when answered, refused for good (permission, sizes), unreadable, or past its time (urgent 60 s,
routine 1 h, batch 24 h by default); each such end is reported to an alert callback. The answer is handed
over once. A client or PC that dies loses nothing: a restarted client resumes, and a row held by a dead
sender is claimed again when its lease ends. CLI: `--queue FOLDER` with `--submit-only` and `--collect`.
Changed from the old spec in 05: the expiry is per class rather than 24 h for all, and no "release not
served" refresh yet (that belongs with the release lifecycle, 06).

Evidence: 223 serving tests pass (57 new: 8 batched-Backbone, 6 batcher, 2 live grouping, 2 worker, 13 store,
19 delivery, 5 live queue including a client killed with `os._exit` after accepting requests, 2 CLI), stable over
five full runs; breaking each of 11 grouping rules and 15 queue rules made a test fail; ruff clean. Separate
processes on loopback: with the node down the client accepted 4 requests and exited, the node started, a later
`--collect` run answered all four (one served urgent, three demoted to routine by the urgent cap), and the worker
ran them in 3 model runs, largest group 2. Not built yet: Modal pool, neighbour-region placement, registry in the control log,
deny-list, measurement harness.

## Slices

| Slice | What | Status | Gated by | Commit | Evidence |
|---|---|---|---|---|---|
| P | SPEC amendment proposal | doing: drafted | — | — | — |
| 01 | Contracts and wire | doing: built; CI not yet run | — | `feature/inference` | 2026-12-04: cut to plain definitions; plugs made model-agnostic (named, several inputs and outputs, optional labels); 31 tests pass (`tests/unit/serving`); removing each of five rules made a test fail; ruff clean |
| 02 | Artifacts and importers | doing: built; CI not yet run | — | `feature/inference` | 2026-12-05: four runtimes behind one runner interface, split parity. All four formats pass on an NVIDIA L4 (Modal one-off, synthetic data): 98 tests, untrained PathCNN within 6e-6 of PyTorch. Test checkpoint → releases `74b86bcac8d2` (ONNX) and `857253d61564` (`torch.export`), 4 sites × 7,180 images, 100% same top label, largest difference 6.4e-5 and 0; a test-only adapter unlike PathCNN passes in both CPU formats; 94 serving tests pass, 2 GPU tests skipped; breaking each of 15 rules made a test fail; ruff clean |
| 03 | Deployed path | todo | P 1–4, 7; AWS and Modal go-ahead | — | — |
| 04 | Gateway protection | todo | P 4 | — | — |
| 05 | Client queue | doing: built for the regional-node design; not committed | P 2 | `feature/inference-node` | 2026-12-13: see "Request grouping and the durable PC queue" above; 223 serving tests pass; 15 queue rules broken, each caught |
| 08 | Neighbour placement | doing: built; not committed | P 4 | `feature/inference-node` | 2026-12-14: see "Neighbour-region placement" above; 259 serving tests pass; 16 rules broken, each caught |
| 09 | Harness | doing: built; not committed | — | `feature/inference-node` | 2026-12-14: see "Measurement and fault-injection harness" above |
| 06 | Release lifecycle | todo | P 5 | — | — |
| 07 | Acceptance A1–A7 | todo | P | — | — |

## Inputs in hand

- Test checkpoint: `~/.medweave/fixtures/pathcnn-v1-group-seed0/` (Backbone and four hospitals' Head/Tail,
  3 rounds, test accuracy 83.1%), trained from a frozen copy of `feature/distributed-training` at
  `970e971`. For development only.

## Blockers and open questions

- Open decisions R1–R7 in [00-overview.md](00-overview.md#open-decisions).
- AWS and Modal access are needed before slice 03 deploys.

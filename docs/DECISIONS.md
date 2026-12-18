# Decisions

## [2026-12-16] Make local inference faults reproducible on Windows

**Decision:** Terminate workers with the subprocess API. Bound local proxy connection setup to
200 ms, disable buffering of small TCP writes and use one intra-op thread per CPU ONNX session.
**Why:** A refused loopback connection took 2.04 s on Windows. A thread pool per model part
also competed with concurrent requests. Both interfered with the failover timing tests.
**Rejected alternatives:** Increasing the request deadlines or relaxing the forwarding checks
would change what those tests demonstrate.
**Risks / edge cases found:** Remeasure throughput when comparing against older builds.
Process suspension still needs POSIX signals. Windows permissions need separate ACL verification.

## [2026-11-12] PathMNIST from the pinned Zenodo file, not the `medmnist` package
**Decision:** Download `pathmnist.npz` from Zenodo record 10519652 and verify MD5
`a8b06965200029087d5bd730944a56c1` (both from medmnist 3.0.2 metadata); read it with NumPy.
**Why:** The file and its counts are the agreed dataset; the reader needs only NumPy and torch.
**Rejected alternatives:** `pip install medmnist` (pulls pandas, scikit-learn, scikit-image, torchvision,
fire for one `np.load`).
**Risks / edge cases found:** Zenodo download took ~4.5 min here; it happens once per machine and before
Flower starts, never inside a turn. A wrong or partial file is rejected by MD5.

## [2026-11-12] Institutions are provisioned with their own shard before a session
**Decision:** `python -m institution_data prepare` (run by `run_local.sh`) writes one shard per
institution plus a manifest under `$MEDWEAVE_DATA_DIR` (default `~/.medweave/data`). The ClientApp opens
only its own shard. Partitioning is stratified round-robin over seeded per-class shuffles.
**Why:** A ClientApp only knows its own id, and in deployment each laptop holds only its own data;
partitioning inside the ClientApp would need the full roster. Round-robin gives exactly 22,499 each and
class counts within one.
**Rejected alternatives:** partitioning inside each ClientApp from `num-institutions`; storing data under
`.medweave_local/` (a state reset would re-download 205 MB).
**Risks / edge cases found:** A non-default `partition-seed` needs `prepare --seed N` first (clear error
otherwise). Session tests now need provisioned data; they use a 40-sample fixture in the official format.

## [2026-11-12] A turn's batches are a pure function of the round number
**Decision:** Training is one deterministic stream of full batches over seeded epochs; round `r` with `n`
batches per turn reads positions `[(r-1)·n, r·n)`.
**Why:** The coordinator fixes `num_batches` per turn and rejects other counts, and each ClientApp call
builds a fresh Institution, so no iterator position can survive between turns.
**Rejected alternatives:** one full epoch per turn (would force `batches-per-turn` to the partition size);
keeping iterator state in Flower's `context.state`.
**Risks / edge cases found:** A restarted session restarts at round 1 and so replays round-1 batches
(same as the coordinator's existing turn-order limitation).

## [2026-11-12] Activation noise: absolute std, training-only, seeded per institution and round
**Decision:** `noise_std` is an absolute Gaussian std in activation units, set by run setting `noise-std`
(default 0). Seeds come from `derive_seed(noise-seed, institution, round)`; evaluation is clean. Low and
high levels for the comparison are 0.1 and 0.5, chosen from an untrained-Head activation std of ~0.28.
**Why:** Matches the guide's recommendation and keeps utility measured consistently.
**Rejected alternatives:** a relative-to-activation scale; Opacus or formal DP (out of scope per team
decisions).
**Risks / edge cases found:** At 0.5, noisy-train accuracy (~0.44) is far above clean validation (~0.21),
a train/eval mismatch. Noise does nothing for gradient-based label leakage.

## [2026-11-12] Noise comparison runs in-process with Adam and validation-only evaluation
**Decision:** `experiments/noise_comparison.py` follows the coordinator's rotation in one process, uses
Adam lr 1e-3 per party, and scores each owner on the official validation split after its turn.
**Why:** With the engine's default SGD lr 0.01 every condition stayed at the majority-class rate (~15%),
which would make any noise comparison meaningless; Adam reaches ~56% in 3 rounds. Test ownership is
undecided, so test is not touched.
**Rejected alternatives:** running the comparison through Flower (slower, same maths; the relay test
already proves equivalence with in-process training).
**Risks / edge cases found:** The Flower path then still used the engine default optimizer (loss ~2.20
≈ ln 9 in a demo); resolved by "Adam for every party, chosen by run setting" below.

## [2026-11-12] Adam for every party, chosen by run setting; checkpoints record their optimizer
**Decision:** `optimizer` (`adam`) and `learning-rate` (0.001) run settings feed
`split_learning.config.optimizer_factory`, used for Head, Tail and Backbone. Institution checkpoints
store the optimizer type and refuse to load into a different one. The engine's own default stays SGD 0.01.
**Why:** Same architecture and data, 400 batches: SGD 0.01 → 16% validation, Adam 1e-3 → 54%. In the
Flower path one round now reaches ~0.5 mean validation accuracy instead of ~0.10.
**Rejected alternatives:** changing the engine default (would silently change every caller and test);
a key-set comparison of optimizer state (rejects the same optimizer saved by another torch version).
**Risks / edge cases found:** torch accepts SGD state into Adam and crashes at `step()` with
`KeyError: 'betas'`; the recorded type turns that into a clear error. Checkpoints saved before this change
carry no type and load unchecked. The peer's Adam state is reset every turn (engine design).

## [2026-11-12] Every round ends with local held-out evaluation by every institution
**Decision:** After each round the coordinator sends the latest Backbone with an `evaluate.held_out`
message; each institution scores its own Head and Tail on the public validation split (setting
`evaluation-split`, `none` to skip) and returns only loss, accuracy and sample count.
`run_session` returns `SessionResult(turns, evaluations)`.
**Why:** The coordinator cannot evaluate alone (Heads and Tails never leave institutions), and before
this there was no held-out accuracy at all. Every institution already receives the Backbone as a
compute peer, so nothing new is exposed; the evaluation images are public.
**Rejected alternatives:** sending Heads and Tails to the coordinator (breaks locality); evaluating only
in the offline experiment.
**Risks / edge cases found:** Test-set ownership is still undecided, so the default split is `val`.
An institution evaluated before its first turn scores its untrained Head and Tail.

## [2026-11-12] run_local.sh exits on the SuperLink's run status
**Decision:** Start the run with `flwr run --format json`, stream with `flwr log --stream`, then read
`flwr ls --run-id --format json` and exit 0 only for `finished:completed`.
**Why:** `flwr run --stream` exits 0 even when the ServerApp raises; the SuperLink's status is the
authoritative signal (checked: failing run → `finished:failed`, exit 1).
**Rejected alternatives:** matching error text in the streamed log.
**Risks / edge cases found:** The status can lag the end of the stream; the script polls it for up to 30 s.

## [2026-11-12] The owner's data is opened inside the turn
**Decision:** The ClientApp passes a generator that opens the shard on first use, so data errors are
raised inside `run_owner_turn`.
**Why:** Opened before the turn, a data error skipped the turn's "done" message and the compute peer
waited the full `turn-timeout` (300 s) before the turn was reported failed.
**Risks / edge cases found:** None found; a session test asserts the failure arrives in under 10 s.

## [2026-11-12] One shard pass per turn; current CNN kept
**Decision:** `batches-per-turn` = 351 (22,499 // 64). The split CNN is unchanged.
**Why:** A 5-batch and a 50-batch turn both took 6.2 s: the cost is a fixed per-turn overhead, and a full
pass takes ~12 s, far inside the 300 s timeout. Trained in one piece over the four shards, wider
variants (51k and 111k parameters vs 14.6k) reached 0.656 and 0.663 validation accuracy vs 0.643.
**Rejected alternatives:** the wider models (2 points for 3.5–7.6× the parameters; the widest also
doubles the transmitted activation size).
**Risks / edge cases found:** Changing `batch-size` without `batches-per-turn` no longer means one pass.

## [2026-11-12] Noisy evaluation is an option, clean is the default
**Decision:** `split_learning.training.evaluate` takes an optional `perturb`; the experiment's
`--evaluation clean|noisy` records the mode in every row. The Flower evaluation stays clean.
**Why:** The team has not decided; both numbers can now be produced and compared.
**Risks / edge cases found:** Noisy evaluation uses its own seed stream, so it never replays training noise.

## [2026-11-12] GroupNorm in the split CNN; BatchNorm rejected; 2 rounds by default
**Decision:** `SplitModelConfig.group_norm` adds GroupNorm after every conv (4 channels per group);
`MODEL_CONFIG` turns it on. `num-rounds` default is 2 (about 2 minutes on one laptop). Noise levels for
the comparison are rescaled to the new activation size (std ≈ 0.69): low 0.25, high 1.25.
**Why:** Same budget (2 rounds × 351 batches, in-process): plain CNN 0.654 mean validation accuracy,
BatchNorm 0.583, GroupNorm 0.762. Real 2-round Flower session with noise 0.25: 0.763.
**Rejected alternatives:** BatchNorm: the shared Backbone's running statistics follow whichever
institution trained last, so other institutions' Heads are normalised with the wrong statistics at
evaluation (per-institution accuracy 0.43–0.71). Shorter turns (4 rounds × 175): 0.634 vs 0.654, no gain.
The ResNet-style model, augmentation and learning-rate schedules are deferred (longer training needed).
**Risks / edge cases found:** Checkpoints from the previous model no longer load; delete
`.medweave_local/` (and any old institution checkpoints) after pulling this change.

## [2026-11-12] MLflow tracking behind a small interface, coordinator-side only
**Decision:** New `tracking/` package: `Tracker` interface, `NullTracker`, `MlflowTracker` (only importer
of `mlflow`). Flower sessions (`tracking` setting, default `mlflow`) and the noise comparison (`--tracking`)
each become MLflow runs in a local SQLite store under `$MEDWEAVE_TRACKING_DIR` (default `~/.medweave/mlflow`).
**Why:** Runs were compared by reading logs and CSVs. The coordinator already receives every turn's metrics
and every round's evaluation, so it can record them without institutions changing or sending anything new.
**Rejected alternatives:** MLflow calls inside `session.py` or the institutions (hard dependency, more
data paths); a tracking server (not needed for one laptop; the guide puts server/UI work out of scope).
**Risks / edge cases found:** The ServerApp's working directory is Flower's app folder, so the store and
artifact locations are absolute. Real runs match untracked runs exactly (0.762/0.766/0.564; 0.763).
MLflow 3.18 on Python 3.14 logs a SQLAlchemy deprecation warning from its own code.

## [2026-11-13] GroupNorm uses a fixed 8 groups
**Decision:** `NORM_GROUPS = 8` for every GroupNorm layer (Member 2's setting), replacing Member 3's
`channels // 4`. `conv_blocks`, `Head` and `Backbone` take every norm/pool option keyword-only.
**Why:** It is the setting behind the measured 0.883 test accuracy (docs/integration_plan.md).
Keyword-only options stop a positional call from silently swapping `batch_norm` and `group_norm`,
which the two branches had in different positions.
**Rejected alternatives:** 4 channels per group.
**Risks / edge cases found:** Channel widths must be divisible by 8 (checked in `SplitModelConfig`).
Member 3 to confirm.

## [2026-11-13] MedWeavePathCNN-v1 with GroupNorm is the system model
**Decision:** `MODEL_CONFIG = path_cnn_v1_config(norm="group")`. Boundary tensor `[B, 32, 14, 14]`.
**Why:** Best measured model; GroupNorm keeps no running statistics, so the shared Backbone does not
carry the last institution's BatchNorm statistics.
**Risks / edge cases found:** Old Backbone and institution checkpoints no longer load; start from a
clean state directory. Each batch moves about 1.6 MB each way.

## [2026-11-13] One learning rate per turn, computed by the coordinator
**Decision:** The coordinator turns `learning-rate`, `lr-schedule` (`cosine`) and `lr-warmup` (0.05)
into one rate per turn and sends it in `TurnInfo.learning_rate`. Owner and peer both train at it; the
owner sets it after loading its checkpoint. The schedule maths is `split_learning/schedule.py`.
**Why:** One new field, no change to the relay or the per-batch protocol, and the coordinator already
knows the turn index and the total.
**Rejected alternatives:** a per-batch schedule (needs each party to count batches across turns).
**Risks / edge cases found:** Loading an institution checkpoint restores the previous turn's rate, so
it must be set afterwards; a test covers it. With few turns the warm-up is a single turn.

## [2026-11-13] Augmentation is seeded per institution and round
**Decision:** `augment = true`: flips, 90° rotations and colour jitter 0.2 (`institution_data/augment.py`),
with a generator seeded by `derive_seed(partition-seed, "augment", institution, round)`.
**Why:** It keeps a turn a pure function of the round number, like the batch order.
**Risks / edge cases found:** Moved from `experiments/pathmnist/augment.py`, which now wraps it for its
[-1, 1] inputs; the system's inputs are [0, 1].

## [2026-11-13] Demo noise 0.15 from the recalibrated curve
**Decision:** `noise-std = 0.15`, the largest level costing at most 2 accuracy points in a 3-round sweep
with the demo model and recipe (`experiments/results/noise_comparison_pathcnn_*`).
**Why:** The rule in docs/integration_plan.md, step 4. With the new model 0.25 costs 3.5 points.
**Risks / edge cases found:** One seed; run-to-run spread is about ±1 point.

## [2026-11-13] The last round also reports test accuracy
**Decision:** `final-evaluation-split = "test"`: after the last round every institution scores the
official test split once. Per-round evaluation stays on validation.
**Why:** Team decision (2026-11-13) so the demo can report the benchmark number.
**Risks / edge cases found:** Test is never used to choose anything; it is scored once at the end.

## [2026-11-13] TLS everywhere, with a private CA per deployment
**Decision:** `make_certs.sh` creates a CA and the coordinator's certificate. The SuperLink and the relay
serve TLS; SuperNodes, the `flwr` CLI and relay clients verify with the CA. `run_local.sh` and Docker
never use `--insecure`. TLS file paths come from `MEDWEAVE_TLS_CERT`, `MEDWEAVE_TLS_KEY`, `MEDWEAVE_TLS_CA`.
**Why:** SPEC §5.4 requires encrypted transport before the multi-laptop deployment.
**Rejected alternatives:** mutual TLS (institution certificates); not needed to encrypt the traffic.
**Risks / edge cases found:** Python 3.14 requires key-identifier extensions in the certificates. The
certificate must name the address institutions use (LAN IP or hostname), passed to `make_certs.sh`.

## [2026-11-13] Docker Compose deployment with one image
**Decision:** One image for every process; Compose runs setup, the coordinator, 4 institutions with
separate state volumes and the dashboard; `docker compose run --rm session` starts a run.
**Why:** One build to maintain, and the same commands as a real deployment.
**Risks / edge cases found:** The data volume is shared read-only in Compose. The dashboard's state
volume must be writable because SQLite WAL readers need the `-shm` file.

## [2026-11-29] Proposed: etcd for distributed coordination
**Status:** Proposed — needs approval from all four members
(`docs/distributed/spec-phase4-proposal.md`, item 2). Not in effect.
**Decision:** A five-voter etcd 3.6 cluster (one voter per hospital region plus the witness) holds
coordination metadata: membership, run settings, assignments, attempts, admitted contributions,
commits and releases. The MedWeave coordinator is elected from the four hospitals with a
lease-bound election record; its epoch (the election key's creation revision) fences every
write. Every assignment, abort, admission and commit is an etcd transaction that compares the
current leader record. The coordinator assigns work and records outcomes; it never relays tensors.
**Why:** The current coordinator is a single fixed host, and a restart replays from turn 1. Leader
election and a replicated log across regions need proven consensus. etcd provides leases,
transactions, elections, watches and snapshots, and has documented WAN tuning.
**Rejected alternatives:** a hand-written Raft subset (laptop plan D2: about 500 lines, but its
safety would need our own partition, crash and persistence evidence); re-hosting Flower's
SuperLink on an elected node (failover would depend on SuperLink restart and SuperNode reconnect);
bully election (no partition safety); PySyncObj (unproven on our Python version, gives a log but
no leases or transactions).
**Risks / edge cases found:** The common Python client (`etcd3`) is unmaintained. Spike C1 chooses
between generated gRPC bindings from etcd's protos, the HTTP gateway, or a small Go adapter. etcd
adds a server process per region and an operations burden (snapshots, voter replacement).
Tolerates two voter failures, not "any failure".

## [2026-11-29] Proposed: direct gRPC for training traffic
**Status:** Proposed — needs approval from all four members
(`docs/distributed/spec-phase4-proposal.md`, item 3). Not in effect.
**Decision:** In the distributed path, owner and compute provider talk directly over a
persistent gRPC channel with mutual TLS. Each batch is two unary calls (forward, backward) in
FP32, one batch in flight per attempt. Requests are identified by (run, task, attempt, sequence):
an identical retry gets the stored reply without a second optimizer step, and a mismatched,
stale or out-of-order request is rejected. Schema, size and digest are checked before any tensor
reaches PyTorch. The existing `roles.Transport` interface stays, so `run_owner_turn` and
`run_peer_turn` are unchanged. This reverses the 2026-11-13 rejection of mutual TLS: every node
now serves RPCs, so peers must prove their identity.
**Why:** The relay doubles every tensor's traffic (about 2.25 GB per 351-batch turn becomes about
4.5 GB on the wire), opens a new TLS connection per message, and is the only reason a coordinator
sees activations. Duplicates currently abort the turn (`PendingBatch.put` raises `ProtocolError`).
`grpcio` 1.85 already comes with flwr 1.43, so the only new package is `grpcio-tools` for code generation.
**Rejected alternatives:** keeping the relay with retries (still two hops, and the coordinator
still sees activations); HTTP with `http.client` keep-alive (laptop plan; no deadlines or typed
schemas); relay plus end-to-end encryption (two hops and more key handling).
**Risks / edge cases found:** Every node must reach its peers directly (peering routes and
security groups across regions). Per-site certificates need issuing, rotation and revocation. On
Windows, `make_certs.sh` does not run under Git Bash; certificate generation must work on every platform.

## [2026-11-29] Proposed: Flower stays as the baseline
**Status:** Proposed — needs approval from all four members
(`docs/distributed/spec-phase4-proposal.md`, item 4). Not in effect.
**Decision:** The current sequential Flower run (`coordinator/flower_app`, relay, `run_local.sh`,
Docker Compose) is kept unchanged and runnable. Every distributed measurement is compared against
it, and conventional Flower FedAvg is added as an extra comparator. New behaviour lives alongside
it; shared logic is extracted into Flower-free functions that the Flower app keeps calling, so its
tests keep passing.
**Why:** Claims such as "less traffic", "faster recovery" or "same accuracy" need a fixed "before".
The Flower path already has a working end-to-end run, 300+ tests and measured accuracy.
**Rejected alternatives:** migrating the Flower app to the new path (no clean baseline left);
deleting Flower (loses the comparator and the teammates' working demo).
**Risks / edge cases found:** Two paths to maintain. Extraction touches Member 1's module and needs
Member 1's review. The multi-process Flower smoke run is still pending on this branch (zsh script,
Docker engine not running on the Windows laptop).

## [2026-11-29] Proposed: AWS regions and a metadata-only witness
**Status:** Proposed — needs approval from all four members
(`docs/distributed/spec-phase4-proposal.md`, items 5 and 9). Not in effect.
**Decision:** Hospitals A–D run in Mumbai `ap-south-1`, Singapore `ap-southeast-1`, Tokyo
`ap-northeast-1` and Sydney `ap-southeast-2`, each with its own VPC, encrypted storage and keys.
A fifth site W in Seoul `ap-northeast-2` is a small etcd voter with an encrypted volume for
control metadata only: no data, models, artifacts, training, serving, or MedWeave coordinator
candidacy. Control decisions need 3 of 5 voters; a new model version also needs verified copies
in three hospital regions.
**Why:** With four voters a 2–2 hospital split leaves no majority and only one failure is
tolerated. A fifth voter tolerates two failures and lets the side of a 2–2 split that reaches W
keep coordinating. Keeping W out of data and leadership keeps the extra region cheap.
**Rejected alternatives:** four voters (freezes on a 2–2 split); an etcd learner as the fifth node
(learners do not vote); putting the fifth voter in a hospital region (a single region loss would
remove two voters).
**Risks / edge cases found:** W is an ordinary etcd voter, so it can lead etcd's internal storage
consensus even though it can never lead MedWeave. If the team requires a witness that never leads
at the storage layer, the backend must be revisited. Regions, quotas and costs need an AWS
preflight before anything is provisioned; cross-region transfer is billed.

## [2026-11-29] Institution handlers live outside Flower
**Decision:** The data-owner, compute-peer and evaluation logic moves from the Flower ClientApp into
`coordinator/engine/handlers.py` (`train_as_owner`, `compute_as_peer`, `evaluate_held_out`). They take
plain values: a `Site` (institution id, state directory, data directory), a `TurnAssignment`,
`RunSettings` and a `Transport`. The ClientApp handlers only read Flower's `Context` and the environment,
call the engine, and pack the result into a record. `protocol.TurnInfo` is now a subclass of
`TurnAssignment` that adds the ConfigRecord conversion, so the session and its tests are unchanged.
**Why:** The direct gRPC path (T3.x) must run exactly the same turn code as the Flower baseline,
otherwise parity measurements compare two implementations instead of two transports. Explicit paths
also let tests drive a turn without environment variables.
**Rejected alternatives:** Moving `roles.py` into the engine in the same change (churns Member 1's test
imports for no behaviour change; can follow later). Having the gRPC server build fake Flower messages and
call the ClientApp (keeps Flower types in the distributed path).
**Risks / edge cases found:** Order of side effects is kept: the owner still saves Head/Tail right after
its batches, before the coordinator commits (C1; the strict xfail still fails on `inst-1.pt`), and the
shard is still opened lazily so a data error tells the peer to stop at once. `RunSettings.from_mapping`
reads all eight institution settings, so evaluation now needs the full run config rather than only
`optimizer` and `weight-decay`; `pyproject.toml` always provides it. `bool(settings["augment"])` keeps the
old truthiness rule.

## [2026-11-29] Canonical training-state fingerprint
**Decision:** `coordinator/engine/fingerprint.py` hashes training state with SHA-256 over a canonical,
type-tagged, length-prefixed encoding (scheme `medweave-fingerprint-v1`). Mapping keys are sorted; sequence
order is kept; tensors contribute dtype, shape and raw little-endian element bytes from a contiguous CPU
copy; floats are hashed by their exact bits; unsupported types raise `TypeError`. `training_fingerprint`
combines named parts (Backbone, each institution, a compute peer) and keeps per-part digests so a mismatch
names the part that diverged. The institution part is exactly what the institution checkpoint holds:
`split_learning.checkpoint.institution_state` is now shared by the saver and the fingerprint.
**Why:** Same-host parity (Flower vs direct gRPC, uninterrupted vs recovered run) needs an exact, cheap
oracle that also works on checkpoint files written by another process.
**Rejected alternatives:** Hashing `torch.save` bytes (pickle framing and zip metadata are not canonical);
`repr`-based hashing (silently accepts new types, prints floats lossily); sorting optimizer `params` (their
order maps moment estimates to parameters, so it is training state); excluding optimizer settings such as
`lr` (they change the next step).
**Risks / edge cases found:** Torch adds optimizer group keys between versions, so fingerprints compare
runs on the same torch version; cross-host comparisons (G3) use bounded deltas, not this hash. `0` vs `0.0`
and `0.0` vs `-0.0` hash differently on purpose. The Backbone checkpoint part is weights only; the version
label is metadata. A pinned known-answer test catches accidental encoding changes.

## [2026-11-29] Contribution identity: logical id from the assignment, delivery id per send
**Decision:** `coordinator/engine/manifest.py` defines `RunManifest`, `Assignment`, `Contribution` and
`Delivery`. The logical contribution id is `run/task/attempt`, taken from the assignment; every send gets
a fresh random `delivery_id`. `content_digest` fingerprints the whole contribution, assignment included.
`relate(a, b)` is the identity rule: different ids are `DISTINCT`, equal ids and digests a `REDELIVERY`,
equal ids with different digests a `CONFLICT`. Delivery ids never decide identity. The manifest is
content-addressed (`manifest_id` = fingerprint of its fields) and every assignment names it.
**Why:** A hospital that loses an acknowledgement and resends must not create a second contribution
(training plan §3.2: "Separate the logical contribution ID from its retried delivery ID"), and
concurrent owners starting from the same Backbone version must stay distinguishable. `run/task/attempt`
is also the path an owner stages its private candidate under, and matches the request identity
`(run, task, attempt, sequence)` the transport will use.
**Rejected alternatives:** Ids from the payload digest (two owners could in principle produce equal
updates, and a conflicting resend would look like new work). Ids including the base version (does not
separate concurrent owners on one base; the base is a field instead). Treating a reassignment as the same
contribution (a new provider does different work; the policy admits at most one attempt per task).
**Risks / edge cases found:** Owner and provider may be the same site (local compute), so that is
allowed. Ids may not contain `/`. Task ids are chosen by the coordinator; uniqueness of `(run, task,
attempt)` is enforced at admission (T4.1), not here. Records hold digests and counts only, never tensors.

## [2026-11-29] Sampler cursor: next batch position in the owner's stream
**Decision:** The sampler cursor on `Assignment` is the index of the next full batch in the owner's
deterministic batch stream (`institution_data/batches.py`): units are batches of the run's batch size,
epoch `cursor // (shard size // batch size)`, offset the remainder. `training_loader_at(..., cursor, n)`
reads `[cursor, cursor + n)`; `round_cursor(r, n) = (r - 1) * n` is the Flower baseline's schedule and
`training_loader` now delegates to it. `TurnAssignment.sampler_cursor` is optional; unset means the
round schedule, and the Flower record omits it, so baseline messages are unchanged. A committed
contribution moves the cursor to `Contribution.next_cursor = cursor + steps` (one batch per step).
**Why:** Variable budgets, retries and resumed work must neither repeat nor skip batches (training plan
§3.2). The stream was already position-based, so the cursor is its natural index.
**Rejected alternatives:** A cursor in samples (epochs drop their trailing partial batch, so sample
offsets do not map to batches cleanly). Storing sampler RNG state (positions are reproducible from the
seed alone, so an integer is enough to persist).
**Risks / edge cases found:** A cursor is only meaningful for the shard, seed and batch size in the
manifest. Augmentation draws are seeded per round from one generator, so splitting one round's work
across assignments reproduces the batch order but not the augmentation; per-position augmentation seeds
would change the baseline's pixels and are left for later. Persisting and advancing the cursor on commit
belongs to the control store (T4.1/T4.2).

## [2026-11-29] Finding: in-process sessions are not bit-reproducible
**Decision:** Logged as tracked item T1.6; not fixed in T1.4.
**Why:** While building a before/after check for T1.4, two identical in-process four-hospital sessions
gave different training-state fingerprints. A single turn is reproducible once the global seed is fixed;
multi-turn sessions are not. Causes: the Tail's `Dropout(0.2)` draws from torch's global generator, which
nothing seeds per turn, and `split_learning.config.seeded` uses `torch.random.fork_rng`, which saves and
restores the process-wide generator, so owner and peer threads building models concurrently interleave
their seed and restore calls. Separate processes avoid the race but still leave dropout unseeded.
**Risks / edge cases found:** G1's same-step FP32 parity needs per-turn dropout seeding and thread-safe
model construction (explicit generators or a lock). Until then exact parity tests must run one role per
process with a fixed seed, or compare single turns. The T1.4 regression used a batch-level digest instead.

## [2026-11-29] Staged institution checkpoints, settled from the commit record
**Decision:** A finished owner turn stages its Head, Tail and optimizer state under the contribution id
(`<state>/institutions/pending/<institution>/<run>/<task>/<attempt>.pt`) and leaves the committed
checkpoint untouched. The outcome settles it: committed → promote (atomic replace; the committed file
records the contribution and Backbone version), aborted → discard, unknown → keep. Evidence: each Backbone
commit now records the contribution and owner inside `backbone_v{N}.pt`, written by the same atomic
replace as the weights. Because a commit only succeeds on the latest version, a contribution trained from
version B is committed iff `v(B+1)` names it, aborted if `v(B+1)` names other work, and unknown while
`v(B+1)` does not exist (`ManagerOutcomes`). The Flower session sends `query.settle` after each commit and stops
if the owner does not confirm. A session starts by asking every institution for its staged contributions
(`query.pending`) and settling each against its own `v(B+1)`. Baseline turns use the contribution id
`baseline/<owner>-r<round>-v<base>/1` (`TurnAssignment.staging_id`).
**Why:** C1: the owner used to overwrite its checkpoint before the coordinator committed, so a failed turn
left it one pass ahead of the Backbone. A timeout says nothing about the outcome, so only a durable commit
record may promote or discard.
**Rejected alternatives:** Inferring the outcome from a later turn's base version (another owner's commit
also advances it). A separate commit-record file (a crash between the two writes would leave a version
without its record and turn a committed contribution into an apparent abort). Promoting on the owner's own
reply (the owner replies before the commit).
**Risks / edge cases found:** Promotion refuses any version not newer than the committed checkpoint's, so a
late outcome for an old attempt cannot overwrite newer state; a repeated settlement of the promoted
contribution is a no-op, which makes recovery safe to repeat. A crash between replacing the committed file
and removing the pending one is finished by recovery. No `fsync`: the atomic replace protects against
process crashes, not power loss. A later version can commit while an earlier owner still needs settlement:
the session prevents it within one session, but `run_turn` alone does not, and an owner may be absent
when a restarted session begins. So reconciliation decides every staged contribution by its own base + 1,
never by the latest version (a regression with two owners and a restart covers it; a latest-version rule
fails it). Work with no outcome yet stays pending; a failed turn's pending file is discarded once a later
commit shows it was superseded. The restarted baseline schedule reuses
round numbers, but base versions differ after any commit, so ids do not collide with committed work.

## [2026-11-29] Randomness policy batch-v2: per-batch-position augmentation and dropout
**Decision:** Training randomness is chosen by a named, versioned policy recorded in `RunSettings.randomness`
(run config `randomness-policy`), so it is part of the run manifest and its id. `round-v1` is the legacy
behavior and stays the Flower default (`pyproject.toml` declares it): one augmentation generator per turn
seeded by (partition seed, "augment", owner, round), dropout from torch's process-wide generator.
`batch-v2` (approved 2026-11-29) gives every batch its own generators, derived with `derive_seed` from the
run seed (the partition seed), the policy name, the purpose ("augment" or "dropout"), the owner and the
batch's absolute position in the owner's stream. The Tail's dropout is now a `Dropout` module that takes an
optional generator (unset: exactly `nn.Dropout`; no parameters, so checkpoints are unchanged). Model
construction (`seeded`) holds a process-wide lock around `fork_rng` + `manual_seed`.
**Why:** T1.4 found that in-process sessions were not reproducible and that splitting a round's work
changed the augmentation. Exact parity runs (G1) and recovery need the same owner and batch position to get
the same transforms and the same dropout mask after a retry, a replay or a change in assignment
boundaries.
**Rejected alternatives:** Seeding dropout per turn only (a split assignment would still get different
masks). Changing `round-v1` in place (would silently change the baseline and its pinned batch digest).
Re-initialising parameters from explicit generators instead of locking (would change every model's initial
weights).
**Risks / edge cases found:** Activation noise keeps its per-turn generator under both policies, so a split
assignment reproduces augmentation and dropout but not the noise draws; changing that is a privacy-module
decision (Member 3). Under `round-v1`, dropout still draws from the process-wide generator, so a legacy
thread drawing during another thread's model construction can still perturb that construction; under
`batch-v2` nothing on the training path draws from it. Positions are batches of the run's batch size, so a
different batch size is a different run. Bit-equality is claimed within one platform and torch build only.

## [2026-11-29] T2.1 result: same-base Backbone averaging costs about 10 points
**Decision:** Not a decision on scope, a measured input to one. In process, at equal work, same-base
synchronous averaging of Backbone deltas (equal sample weights, private Head/Tail kept) ended 9.93 points
below sequential Backbone handoff in macro per-site validation accuracy (mean of three seeds; stdev 2.12;
range -12.37 to -8.54; all 12 hospital pairs negative). Recommendation: keep sequential handoff as the
phase 4 training mode, as T0.5 item 6 and laptop-plan D5 prescribe for a cost above about 2 points, and
treat four-way averaging as a reported negative result plus a concurrency demonstration, until a policy
that closes the gap is shown (shorter local budgets, more rounds, FedProx; none tested here).
**Why:** The governing training plan (§D, "First concurrent mode") asks to "compare equal work and per-site
validation quality" but sets no threshold, so its criterion is open. The only numeric gate is laptop-plan
D5, "within 2 points of sequential at equal epochs", repeated in the T0.5 proposal, which is not yet
approved. Under that provisional gate the result fails by a wide margin on every seed.
**Rejected alternatives:** Interpreting the gap as noise (it is about 4.7 standard deviations of the
paired differences from zero, and every hospital pair is negative). Reporting a speedup (the experiment ran
owners one after another, not concurrently).
**Risks / edge cases found:** One configuration only (production recipe: 3 rounds, 351 batches per turn,
AdamW 1e-3 cosine, noise 0.15, batch-v2). The averaging arm gets 3 Backbone versions against 12, each from
full-epoch local work co-adapted to private Heads; the gap narrows from round 1 to 3 (about -16 to -10
points), so more rounds might reduce it. Validation split only; the test split stays reserved.
**Revision:** measured at `523a251` with the harness committed in `dfbd183`. The later T3.5 change
(`6e77373`, received tensors computed contiguous at the cut) alters in-process numerics; its effect on
this result is unmeasured, because the experiment has not been rerun.

## [2026-11-29] Split-step wire contract: identity, digest and generator pin (T3.1)
**Decision:** `medweave.splitstep.v1` has two unary calls per batch, `Forward` and `Backward`, both
`StepRequest -> StepReply`. Step identity is `(run_id, task_id, attempt, sequence, kind)`: the first three
are the engine assignment's contribution id, `sequence` is the 0-based batch index within the attempt
(declared `optional` so a missing value is not read as batch 0; sampler position = cursor + sequence),
and `kind` separates Forward and Backward of one batch. `base_version` travels with the attempt and is
checked, not identity; `delivery` (1, 2, …) counts resends for tracing. A resend is the stored request
with only `delivery` raised. There is no end-of-turn call. Tensors are `FLOAT32` / `RAW_LE`, and
`data_sha256` covers the `data` bytes exactly as sent and nothing else. The proto lives at
`protos/coordinator/transport/` so generated imports resolve to `coordinator.transport`. Generator pinned
at `grpcio-tools==1.81.2`; `grpcio==1.85.4` and `protobuf==6.33.6` become direct pins.
**Why:** One integer per batch maps straight to the T1.4 sampler cursor and to batch-v2 randomness by
position, and makes the one-batch-in-flight order `F0 B0 F1 B1 …` easy to check. Keeping `base_version`
out of the key makes a wrong base a rejected mismatch instead of a new operation. Resending stored bytes
matters because recomputing the activations would draw new noise. The provider already knows the work
budget, so a `done` message only adds a way to disagree with the assignment. Shape, dtype and codec are
fixed by the manifest's tensor schema, so the digest only needs to protect the payload, and a digest of
plain bytes is easy to reproduce anywhere. grpcio-tools 1.82 and later generate for protobuf 7, which
flwr 1.43 (< 7) cannot install; 1.81.2 generates for protobuf 6.33.5 and grpcio 1.81.2, both at or below
the runtime pins. The generated modules import `grpc` and `google.protobuf` directly, so they are pinned
directly instead of arriving through flwr.
**Rejected alternatives:** A message counter as sequence (2i forward, 2i+1 backward): duplicates `kind`
and loses the direct batch position. Digest over header and data: the header is checked against the
schema anyway. `torch.save` payloads as on the relay: pickle-based, not language-neutral, and the size
cannot be checked from a header before loading. Separate request types per call: one shape keeps one key
function and one cache. A newer generator with protobuf 7: conflicts with flwr. Generating into a flat
`protos/` package: the gRPC plugin writes absolute imports that would not resolve.
**Risks / edge cases found:** Spec change: rides on T0.5 item 3, not yet approved, and replaces the relay
only in the distributed path. proto3 enums are open, so unknown dtype/codec/kind values arrive and must be
refused (the builders do; the server must too). A Windows checkout with CRLF conversion would make the
stub drift test fail on line endings, so it compares LF-normalised bytes. Upgrading the generator means
regenerating and re-checking that its protobuf and grpcio floors stay at or below the runtime pins.

## [2026-11-29] Split-step peer server: deduplication rule and its lifetime (T3.2)
**Decision:**
- **Check order.** `SplitStepPeer` checks every request before it looks at any cache: first the
  request itself, then the open attempt, then the tensor (dtype, codec, manifest shape, size limit,
  exact byte length, digest). Only then does it decide.
- **The `decide` rule.** Steps are numbered `2 × sequence` (+1 for Backward). A step at the frontier
  runs. A step ahead of it gets `FAILED_PRECONDITION`. For a step behind it, the signature is compared
  first: a different one gets `ALREADY_EXISTS`. An equal one whose reply was evicted gets
  `FAILED_PRECONDITION`. Otherwise the stored reply bytes are returned.
- **Retry equality.** A signature is the operation key, base version, tensor shape, dtype, codec and
  `data_sha256`. `delivery` is not part of it.
- **Frontier and cache.** Accepting step p acknowledges every earlier step. Acknowledged replies are
  evicted oldest first, down to `cache_size` (default 2). Signatures stay for the life of the attempt.
- **Concurrency and failure.** One lock covers the checks and the compute step. A failed compute step
  marks the attempt failed.
- **Lifetime.** The guarantee holds while the attempt is open in the provider process. After a
  restart, every request for the old attempt gets `FAILED_PRECONDITION`.
- **Manifest.** `RunManifest.boundary` is replaced by `head_boundary` and `backbone_boundary`.

**Why:**
- *Conflict before eviction.* A copy with a different signature means the owner's view of the step
  disagrees with what already ran, for example activations recomputed with a new noise draw. The owner
  has to stop either way. Checking the signature first means a conflict is reported as a conflict
  whatever the cache size or timing, and never disguised as a benign "already ran" answer.
- *Keeping signatures.* Because signatures outlive replies, a delayed copy of an evicted step is still
  recognised and never runs again. The cost is 2 × work_budget records of about 100 bytes each.
- *Why eviction is safe.* With one batch in flight, the next request is itself the acknowledgement,
  so only replies the owner already holds are evicted.
- *The lock.* It makes "only one copy reaches the compute step" true by construction. With one batch
  in flight there is no parallel work for finer locking to gain.
- *Lifetime.* The Backbone and optimizer being trained are in memory as well. Persisting the
  deduplication state without them would protect nothing, so recovery is a new fenced attempt (and
  later a paired checkpoint).
- *Both boundaries.* A provider receives two layouts, the Head output on Forward and the
  Backbone-output gradient on Backward, and the single `boundary` described only the first. Taking the
  second from the model config would bypass the manifest, which is the contract every party trains
  under. No manifest had been stored, so `RECORD_FORMAT` stays 1.

**Rejected alternatives:**
- An in-flight marker with futures so compute runs outside the lock: more code for no gain at one
  batch in flight.
- Evicting signatures together with replies: conflict detection would then depend on cache size.
- A separate acknowledgement message: the next request already is one.
- Relying on `ComputePeer`'s pending-batch check. A mutation run shows it refuses a second Backward,
  but by failing the attempt with `INTERNAL` instead of returning the reply, and it does not stop
  duplicate Forwards from both running.
- Persisting the cache: see *Lifetime* above.

**Risks / edge cases found:**
- A hung compute step holds the lock, and every later call waits. The owner's deadlines are T3.3, and
  fault injection is T3.6.
- One attempt per provider at a time; T5.1 adds slots.
- The port has no TLS until T3.4.
- The set of attempts a process has served grows by one entry per attempt.
- gRPC rejects messages over its configured limit with `RESOURCE_EXHAUSTED` before the provider's own
  checks run.

## [2026-11-29] Owner client: what is resent, for how long, and what happens after (T3.3)
**Decision:**
- **One request per step.** `SplitStepClient` keeps one channel and one stub per provider. Each
  logical step is perturbed and encoded once into a `StepRequest`. A resend is `contract.resend` of
  it, so only `delivery` changes.
- **Retry policy.** Only `UNAVAILABLE` and `DEADLINE_EXCEEDED` are resent. Each step is bounded by
  `max_sends` (4) and `step_deadline` (30 s, monotonic clock). A send's timeout is
  `min(rpc_timeout = 10 s, remaining)`. The backoff is full jitter with a cap of
  `min(2 s, 0.2 s × 2^(n−1))`, cut to the remaining budget. gRPC transparent retries are off.
- **After a failure.** `StepFailed` carries the key, last status, sends and `may_have_run`. The
  `AttemptClient` then stops for good, and the client has no way to open a replacement attempt.

**Why:**
- *Resending is safe.* T3.2 answers an identical resend from its cache, so the owner never needs to
  know whether a step ran. It must not rebuild the request, though: a second noise draw would be a
  conflict (`ALREADY_EXISTS`).
- *Which statuses.* Only the two transport-level statuses are worth resending. Every other status is
  the provider's considered answer, and resending would get the same answer.
- *Two bounds.* A send limit alone could stretch a step by many long timeouts. A deadline alone could
  hammer a fast-failing link. Full jitter spreads resends when many owners lose a link together.
- *Turning off gRPC's own retries* makes `max_sends` exact.
- *Stopping after a failure.* A step whose outcome is unknown cannot be followed by the next one: the
  Backbone may or may not have stepped. Only the control plane can settle that (T4.2/C5), by reading
  the provider's state or fencing a new attempt.

**Rejected alternatives:**
- gRPC's built-in retry policy (service config): its attempt count and backoff are not visible per
  step, it cannot report `may_have_run`, and it is harder to test on a fake clock.
- Resending every status except `INVALID_ARGUMENT`: `FAILED_PRECONDITION` and `ALREADY_EXISTS` are
  final for an attempt.
- Rebuilding the request on each try: it draws new noise.
- Exponential backoff without jitter: synchronised resends.

**Risks / edge cases found:**
- The defaults are placeholders against a loopback measurement (Forward and Backward at B = 64 take
  about 40 ms at p50, at most 87 ms). T3.7 and P5 set real per-link deadlines.
- A reply held past the RPC timeout still reaches the provider's cache, and the resend gets the cached
  reply. This is tested with a held reply.
- `UNAVAILABLE` can also mean the request never left the owner. It is still counted as "may have
  run", which errs towards asking the control plane.
- The channel has no TLS until T3.4.

## [2026-11-29] Per-site mutual TLS: the certificate names the site, the assignment gives the role (T3.4)
**Decision:**
- **One certificate per site.** `make_certs.sh --site <id>` issues one certificate per site from the
  deployment CA. CN = `<id>`, and the only SAN is `DNS:<id>`. Its extended key usage covers both
  server and client authentication.
- **Owner check, in the handshake.** The owner dials with `grpc.ssl_target_name_override = provider_id`,
  so the handshake only succeeds against the assigned provider's certificate.
- **Provider check, before anything else.** The provider requires a client certificate from the same
  CA. Its first check, under the lock and before request validation, any cache lookup or compute,
  is: caller site (`peer_dns` of the verified certificate) = the open attempt's `owner_id`. Anything
  else gets `PERMISSION_DENIED`.
- **Binding at both ends.** A site-bound provider opens only attempts assigned to it, and the client
  refuses attempts for another pair.
- **Local tests.** Without a site ID, the insecure mode stays for local tests only.
- **The relay is unchanged.** The coordinator's `server.crt` flow for the Flower relay stays as it
  was.

**Why:**
- *Name-only SAN.* Hospitals change roles from one attempt to the next, so a certificate cannot carry
  a role. It names the site, and the assignment decides what that site may do now.
- *Checking a name, not an address.* With no IP or hostname in the SAN, a peer is checked by name,
  so a misrouted address cannot impersonate the assigned provider.
- *Identity before the cache.* Checking identity before the cache stops another trusted site from
  receiving the owner's cached activations or gradients by replaying its bytes. That would be a
  privacy leak even though no step would run.
- *Handshake failures stay transport failures.* They surface as `UNAVAILABLE`, and the T3.3 budget
  already bounds them. A wrong role, by contrast, is final (`PERMISSION_DENIED`, not resent).

**Rejected alternatives:**
- Role in the certificate (an owner certificate and a provider certificate): roles change per
  attempt.
- SPIFFE-style URI SANs: the owner would need a custom verifier, whereas a DNS name works with
  gRPC's built-in target-name check.
- Authorization in a gRPC interceptor: the check needs the open attempt under the same lock as the
  cache.
- Treating handshake failures as permanent: gRPC cannot tell them apart from a lost connection
  reliably.
- RSA-4096 site keys: 2048-bit keys are faster to issue per site and are sufficient for a 365-day
  certificate.

**Risks / edge cases found:**
- `may_have_run` is true after handshake failures. That is conservative, because the client cannot
  tell them from lost sends.
- There is no revocation: a leaked site key is trusted until the CA is replaced.
- Certificates last 365 days, with no renewal yet.
- One `ca.key` issues everything, and it should stay on the coordinator.
- AWS deployment (P4) will distribute each site's pair through its own secret store.

## [2026-11-29] Tensors received at a cut are computed contiguous, the wire's layout (T3.5)
**Decision:** `split_learning.forward.backbone_forward` and `tail_forward` call `.contiguous()` on the
received tensor before using it. Senders and the wire format are unchanged.

**Why:**
- *What diverged.* The first T3.5 parity run diverged at batch 0, in the provider's Backbone
  forward, by up to 4.05e-6, from equal weights and bit-identical activations.
- *The cause.* The data loader turns NHWC images into NCHW with a permute, which leaves a
  channels-last view, and the convolutions carry that layout through the Head. In process, the
  Backbone therefore received channels-last activations with strides (6272, 1, 448, 32). Over the
  split-step wire (RAW_LE, C-contiguous) it received NCHW, strides (6272, 196, 14, 1).
- *Why that changes the numbers.* CPU kernels pick different algorithms per layout and round
  differently. Both runs used 16 threads. The raw production Backbone alone shows a 4.17e-6
  difference between the two layouts of the same values.
- *Why fix it at the cut.* The cut is where a tensor would cross a network. Making the receiver
  compute on the wire's layout makes in-process training, the Flower relay (whose `torch.save`
  keeps strides) and direct gRPC compute the same bits. For the gRPC path the call is a no-op.

**Rejected alternatives:**
- Sending the memory format on the wire: it exposes an accident of the loader as protocol.
- Making the loader's output contiguous (`institution_data`, Member 3): it leaves every later layout
  change able to break parity.
- Comparing with a tolerance: same-machine FP32 parity can be exact, and a tolerance would hide real
  divergence.

**Risks / edge cases found:**
- In-process and Flower runs now differ in the last bits from runs before this change, so runs are
  only bit-comparable on the same side of it.
- The T2.1 result (mean paired macro difference −9.93 points) was measured at `523a251` with the
  harness committed in `dfbd183`. It predates this change and has not been rerun, so the effect of the
  change on it is unmeasured.
- The extra copy costs one activation-sized buffer per received tensor, and only when the input was
  not already contiguous.

## [2026-11-29] Message faults: a server interceptor, chosen by message identity (T3.6)
**Decision:**
- **Placement.** Faults are injected by `FaultInjector`, a gRPC server interceptor between TLS and
  the provider's servicer, installed only through `start_server(faults=)`.
- **Actions.** Requests can be dropped (before the provider runs anything), duplicated, delayed or
  held until a named later step has replied. Replies can be dropped (after the provider ran the
  step) or delayed.
- **Selection.** Each fault is a pure function of (seed or schedule, operation key, delivery,
  direction).
- **Trace.** Every message is recorded, and the faults that fired convert into an exact replay
  schedule.

**Why:**
- *Why a server interceptor.* On the server side, the two drops the tests must tell apart can be
  observed precisely: a request drop never reaches `SplitStepPeer`, while a reply drop happens after
  it returned.
- *Why the hook sees authenticated messages.* It sits after TLS, so it acts on real authenticated
  messages, and production servers simply don't install it.
- *Why selection uses message identity.* Keying on identity rather than a shared random stream makes
  the selection independent of thread arrival order and wall-clock time. The delivery number is
  itself deterministic, since the client raises it only after a failed send.
- *Why reordering is a hold with a release step.* With one batch in flight, a held request can only
  become late relative to later steps. So the hold waits for a named later reply, and the test does
  not need to guess a delay.

**Rejected alternatives:**
- A client-side interceptor: it cannot see whether the provider ran the step.
- A shared seeded RNG consumed per message: its draws depend on arrival order.
- Network-level faults (`tc netem`): kept for the AWS and Linux fault harness (G4). They cannot
  target one message.
- Duplicating or reordering replies: a unary RPC carries exactly one reply.

**Risks / edge cases found:**
- **Delays and holds use real time.** In the seeded tests, delays (0.05 s) are kept far below the RPC
  timeout (10 s), so they never change the delivery numbers. The hold test depends on a 1 s RPC
  timeout expiring, which is deterministic in effect because the hold is released only by a later
  reply.
- **A released request races the owner's next step.** In 3 of 3 traced runs it was replayed from the
  cache before B2 arrived. The test also accepts `FAILED_PRECONDITION` (reply evicted), and it
  requires one execution either way.
- **`may_have_run` cannot tell a dropped request from a dropped reply.** It is true in both cases;
  only the trace tells them apart.

## [2026-11-29] etcd client: Python stubs generated from etcd's own protos, on the existing pins (C1)

**Decision:**
- **The client.** The hospital coordinator reaches etcd through Python gRPC stubs generated from etcd
  v3.6.17's own protos: `rpc`, `kv`, `auth` and `v3election`, with Go-only options stripped.
  - They are built with the T3.1 generator pin (`grpcio-tools==1.81.2`) and run on the existing
    runtime pins (`grpcio==1.85.4`, `protobuf==6.33.6`). No runtime dependency is added.
  - Lease keepalive and watch each use one long-lived bidirectional stream.
- **For C3.** The stripped protos and stubs are committed the way the split-step stubs are: pinned
  source digests and one regeneration command, under a MedWeave-owned package name (see risks). The
  spike keeps them in `.medweave_local/c1/stubs`.

**Why:**
- **The deciding test passed on every route and runtime.** It ran on the generated stubs and on the
  grpc-gateway JSON route, on Python 3.13.7 and 3.14.6, against a disposable single-member etcd
  3.6.17. Revisions were identical everywhere:
  - In the record mode, A acquired the record at creation revision 2 and kept it alive for 6.0 s on a
    3 s TTL; it had 2 s left at the write. A's fenced write landed at rev 3.
  - Keepalive was stopped. The lease was gone 2.14–2.55 s later. A refresh after that returned TTL 0.
  - B acquired the same key at creation revision 5.
  - A's still-connected client then sent the old fence: `succeeded = false`, header revision 5. The
    protected value was still `a-1` at mod revision 3, and the store revision had not moved. B's fenced
    write landed at rev 6.
  - The `campaign` mode (etcd's Election API: A rev 8, B rev 11) behaved the same way.
  - Watch resume worked: last observed revision 15, then a disconnect, puts at 16 and 17, and a resume
    from 16 that delivered exactly 16 and 17. A resume from below a compaction (compacted at 18) was
    canceled with `compact_revision = 18` and no events. Rebuilding from a linearizable read (rev 18)
    and watching from 19 resumed cleanly.
- **The choice therefore rests on the client side.** Rejection of the stale writer is enforced by
  etcd's comparison, whichever route carries it. The generated stubs win on four points:
  - *Typed results.* `TxnResponse.succeeded` is an explicit bool, and revisions are int64. The
    gateway follows protobuf JSON rules, measured on the wire: a failed comparison returns only
    `header`, with no `succeeded` key. A dead lease's refresh returns no `TTL`. Revisions arrive as
    strings. A fence check written against that JSON is one wrong default away from reading a
    rejected write as accepted.
  - *Streams.* Keepalive and watch are gRPC streams with explicit cancel and a status on failure. The
    gateway equivalent is a chunked HTTP/1.1 body of `{"result": ...}` lines on its own connection.
    Its end looks the same whether the server failed or the client closed it.
  - *Pins.* The stubs use the pins T3.1 already carries, and they work unchanged on 3.13 and 3.14.
  - *Election.* `v3election` (Campaign, Leader, Resign) comes typed, the same service etcd's Go
    `concurrency` package wraps.
- **The PyPI clients don't fit.**
  - `etcd3` 0.12.0 does not import with `protobuf==6.33.6`: its gencode predates protobuf 3.20
    ("Descriptors cannot be created directly").
  - `etcd3gw` 2.8.0 (gateway) imports, but its watch loop ignores `canceled` and `compact_revision`.
    A watch from a compacted revision blocked with no event and no error (measured, 3 s), so a
    coordinator would never learn that it must rebuild. It also reads a dead lease's refresh as −1
    (TTL key absent) where gRPC says 0, and it has no election API.

**Rejected alternatives:**
- **The gateway JSON route, raw or through `etcd3gw`.** It works, but it is untyped where the fence is
  decided, and streams cost a connection each. It stays useful for `curl` diagnosis.
- **`etcd3` 0.12.0.** It is incompatible with the protobuf pin and unmaintained.
- **A small Go adapter (clientv3 + `concurrency`).** It was assessed, not exercised: no Go toolchain is
  installed here, and none was installed within the time box.
  - It would pass the same server-side test.
  - It would add a toolchain and a binary to every hospital image, plus a process boundary with its
    own protocol. That protocol would have to carry transaction outcomes, revisions, lease loss and
    watch cancellation: the surface the stubs already give directly.
  - `concurrency.Session` renews leases inside the adapter, so a lost lease would have to be surfaced
    deliberately.
  - Nothing in the decision depends on a Go-only capability.

**Risks / edge cases found:**
- **Platform coverage.**
  - Only the windows-amd64 release build was run. Production voters run Linux (C2 / P4), where these
    scenarios have not run yet.
  - Only one member was run. Lease behaviour across an etcd leader change, where etcd extends
    remaining TTLs, belongs to the five-voter harness (C2).
- **Expiry is a timer, the fence is the guard.** The lease ended about TTL after the last refresh
  (2.14–2.55 s after the stop, with refreshes every 1 s). Until a deposed coordinator next reads or
  refreshes, nothing tells it that it is deposed. A refresh of a dead lease returns TTL 0, so the
  client must treat TTL ≤ 0 as loss.
- **The two election shapes fail for different reasons.**
  - In `record` mode, A's comparison fails against B's newer creation revision of the same key.
  - In `campaign` mode, it fails because A's own per-lease key is gone (`create_revision` reads 0).
  - Which shape production uses, and whether its transactions also compare an epoch value or a cluster
    generation, is the epoch-fence decision for T4.1 / C3. That decision is a learning-mode
    checkpoint: the probe's `CREATE(key) == rev` exists only to exercise the clients.
- **Package name.** The generated modules are a top-level package `etcd`, the same name the
  `python-etcd` (v2) package installs. C3 generates them under a MedWeave package path instead.
- **Option stripping is textual.**
  - It is covered by a unit test that also compiles the result, and the source digests are pinned.
  - A new etcd tag reruns `protos.py`, and a new option form would fail there, not at runtime.
- **Compaction.** A watch resumed from below the compaction point gets no replay. The client must
  rebuild from a linearizable read and watch from that read's revision + 1, which is plan §3.1's
  "rebuild from authoritative records".

## [2026-11-30] Local five-voter etcd harness: native loopback processes (C2)

**Decision:**
- **The harness.** It runs five native etcd 3.6.17 processes on loopback: `hospital-a` to
  `hospital-d` and `witness-w` (`experiments/distributed/etcd_cluster/`). Each voter gets:
  - its own member name, client port, peer port, data directory and log, under one temporary root
    that the harness creates;
  - the same `--heartbeat-interval 100 --election-timeout 1000`, plus one shared initial-cluster
    list and token.
- **The tuning values are local test values** (etcd's defaults). WAN tuning comes from the regional
  measurements (P5), and will be applied uniformly across voters as plan §3.1 requires.
- **Startup is bounded** (30 s). It ends once all five report healthy *and* agree on the negotiated
  cluster version (3.6.0).
- **Shutdown is bounded** (10 s per process wait). Cleanup goes only through the process handles the
  harness spawned and the root it created. It runs after any exit: success, a failed check, or a
  partial startup failure.
- **Stopping a voter** kills its process and keeps its data directory and its membership. A restart
  uses the original flags and data, so etcd rejoins with its original member ID.
- **Docker Compose is not used here.** The plan names Compose, but this machine has a Docker client
  and no running engine. Compose validation stays pending until it actually runs.

**Why:**
- **Native processes.** The C1 binary and stubs already run here, and native processes give exact
  control over which member dies and which data directory comes back. On Linux the same harness
  needs only a different binary path.
- **Waiting for the cluster version.** At first the scenario started as soon as `/health` passed. At
  that point `/version` still reported cluster 3.0.0 and storage 3.5.0, because etcd raises the
  cluster version on a periodic check that needs every member reachable. The scenario also ended
  before the check could run, since two members were down for part of it. Waiting for 3.6.0 (3.12–3.75 s
  after healthy over 6 runs) means the scenario runs against a settled 3.6 cluster.
- **Which voters to stop.** The scenario stops the current leader and the first other voter in A–W
  order, so the pair depends on who leads. It was usually hospital-a and hospital-b; in one run
  etcd elected hospital-c first, and the harness stopped hospital-c and hospital-a.

**Rejected alternatives:**
- **Docker Compose now:** there is no engine on this machine.
- **Removing stopped members from membership:** C2 must show three of five *original* voters keep
  quorum, and the plan keeps the voting set stable (§3.1).
- **Killing etcd by image name during cleanup:** it could hit processes the harness did not start.

**Risks / edge cases found:**
- **Timing is distorted if slow probes run inside the timed section.** In the first measured run a
  reachability probe of the stopped members waited out two 2 s deadlines before the leader poll
  started, and recorded a "0.002 s" election. Recovery is now timed from the moment both processes
  have exited, and the reachability probe runs after the timed steps.
- **Retried writes.** Markers are written create-if-absent, and a retry confirms the stored value is
  this run's. A write that times out after it has committed therefore cannot commit twice. No
  retries were needed in 6 runs.
- **Windows.** A venv's `python.exe` is a launcher that starts a child interpreter, so the fake-etcd
  tests use the base interpreter: killing the launcher would orphan the child.
- **Port allocation.** Ports are taken from probe sockets and released before etcd binds them, so
  another process could grab one in between. A bind failure surfaces as a startup failure, which the
  harness cleans up.
- **What this proves.** etcd's own quorum behaviour on loopback, with no network latency and no
  partitions (no 2+W vs 2 split). MedWeave coordinator failover (C3 / C5), the production epoch fence
  (T4.1 / C3, a learning-mode checkpoint) and model publication (three artifact regions plus a
  cohort) are separate gates.

## [2026-11-30] Control-store contract: one fenced history, shared rules, one contract suite (T4.1)

**Decision:**
- **One history per run.** `ControlStore` (`coordinator/control/`) keeps one authoritative history per
  run:
  - `open_run` records version 0, with every participant's cursor at 0.
  - Each `publish` adds one `VersionRecord`. That record holds the expected parent, the new version,
    the accepted attempts, the consumed contribution ids, the artifact manifest and the affected owners'
    cursors after it. All of it is written in one atomic step (one store revision).
- **Every write is fenced.** The writes are `open_run`, `assign`, `abort`, `admit`, `publish` and
  `resign`. Each presents the caller's `Fence` (holder, generation, epoch, election revision), which
  `check_fence` compares with the live leader record in the same atomic step as the change. A stale
  fence raises `StaleLeader` and writes nothing.
- **Leadership.** Only hospitals are eligible. Each new leader record gets the next epoch and the
  current store revision. Leases stay inside the backend.
- **Results.** Writes return a `Result`, and only `RECORDED` changed anything.
  - `ALREADY` is an identical retry, returning the recorded outcome. A publication's content is its
    identity, so a retry after a lost acknowledgement finds the recorded version, even after the head
    has moved on.
  - `CONFLICT`, `SUPERSEDED`, `UNKNOWN`, `REJECTED` and `PARENT_MOVED` change nothing.
- **Shared rules.** The decisions are pure functions over one run's state (`rules.py`). The in-memory
  store applies them under one lock with the fence check. C3's etcd store will apply the same
  functions to state read linearizably, then write in one transaction comparing the leader record and
  the mod revisions it read.
- **Contract suite.** One backend-independent suite (`tests/unit/control/contract.py`, 40 tests) is
  bound to the in-memory backend now and to etcd in C3. A backend supplies only `connect()` (a client
  handle) and `expire_leader()`.
- **Bindings.** An admitted contribution must carry exactly the `Assignment` recorded for its task and
  attempt. An assignment must carry the leader's epoch as its `lease_epoch`, the head as its base, and
  the owner's committed cursor.
- **Publication rules.** A publication may consume only admitted contributions trained from its
  parent, at most one per owner, and must set each affected owner's cursor to that contribution's
  `next_cursor`. Artifact evidence must name three distinct hospital regions (fixtures here; real
  verification is C4).
- **Outcomes.** `ControlStore.outcome` is a `staging.OutcomeSource`, so an owner settles its staged
  Head and Tail from the authoritative record.

**Why:**
- **Atomicity.** Plan §3.1 has every assignment, abort, admission and commit compare the active
  leader record in its transaction, and §3.2 commits parent, attempts, updates, manifest and cursors
  together. A single atomic step per write is the only shape that survives a leader change between
  check and write.
- **Identity.** Making the publication's content its identity turns the lost-acknowledgement retry
  into a lookup, not a second transition.
- **Reads.** Reads are unfenced, so a deposed leader learns from the record what happened to its last
  request. Its writes are refused.
- **Pure rules.** These keep the two backends from drifting. The contract suite then checks the parts
  the rules cannot: atomicity, fencing and races.

**Rejected alternatives:**
- **Checking the fence with a separate read before writing.** Leadership can change between the two.
- **A new version for every publish call.** A retried request would create a second version and
  advance a cursor twice.
- **Raising on every refusal.** Refusals are normal outcomes for a coordinator: a moved parent or a
  superseded attempt. Only a stale fence raises, because a deposed leader must stop.
- **Separate per-backend test suites.** These drift. One suite subclassed per backend does not.

**Risks / edge cases found:**
- **Policy.** The rules assume same-base publication (sequential and synchronous averaging). FedBuff's
  bounded staleness will need its own `base` rule.
- **Earlier-epoch contributions.** A new leader may publish contributions admitted under an earlier
  leader's epoch. Whether recovery should instead abort or re-admit such contributions is C5's
  decision.
- **Losing racer.** The losing publisher of a race leaves its attempt `admitted`, and its outcome reads
  `aborted` (its base has passed). The attempt record is not rewritten.
- **Cohort.** There is no cohort rule yet (provisional floor of two distinct owners for a degraded
  window). It belongs to the policy layer (T5.2).
- **Contract verification.** The suite was first run with a temporary fence stand-in outside the
  repository. Three deliberately broken behaviours were each caught by the intended tests: a fence that
  always holds (4 failures), a publish without idempotency (1), and a publish that ignores the parent
  (2).

**The epoch fence (written by the project owner):** `check_fence` returns `NO_LEADER` when no live
record exists, then `WRONG_GENERATION` when the generations differ, then `SUPERSEDED` unless the
presented fence equals the live record in all four fields, and otherwise `HOLDS`. It is an exact match,
not "newer wins": a fence from the future is refused, and a re-elected hospital's old fence fails even
though its holder matches. The 11 cases in `tests/unit/control/test_fence.py` fix this order.

**Invariant carried into C3:** etcd must compare the live leadership fence *inside the same
transaction* as the protected write. That means the leader record's key, its creation revision and
its value (holder, generation, epoch), together with the mod revisions of every record the rules read.
A separate read before the write would leave a window in which leadership changes before the write
lands.

**Scope of the evidence:** T4.1 is in-memory contract evidence. C3 must demonstrate the same
behaviour against etcd by passing the same 40 contract tests unchanged.

## [2026-11-30] etcd control store: fence and decision inputs compared in the writing transaction (C3)

**Decision:**
- **`EtcdControlStore` reuses T4.1's records and rules.** Each protected write (open_run, assign,
  abort, admit, publish, resign) runs in three steps:
  1. One read-only transaction reads the leader record and every record of the run at one revision
     R.
  2. `check_fence` and the shared rule decide on what was read. A stale fence raises `StaleLeader`,
     and a refusal returns its `Result`. Neither writes.
  3. One transaction performs every put, and only if all of its comparisons hold:
     - the live leader fence: the leader key's `CREATE == fence.election_revision` and
       `VALUE == {holder_id, generation, epoch}`;
     - the run unchanged since the read: `MOD < R + 1` over the run's whole key range (`range_end`),
       which also proves that no record appeared;
     - each decision key at its read mod revision, and each created key absent (`MOD == 0`).
- **On a failed comparison** nothing is written, so no publication, no consumption and no cursor moves.
  The store reads and decides again, up to 16 times. A deposed leader then raises `StaleLeader`; a
  publisher whose parent moved gets `PARENT_MOVED` with the winning version; a replay gets `ALREADY`.
- **Leadership.** One transaction creates the leader key (expected absent) on a fresh lease and
  advances the durable `epoch` key (compared at its read mod revision). The fence's election revision
  is that transaction's revision. The holder renews its lease every TTL/3 (TTL 10 s). Resign deletes
  the key under the same fence comparisons, then revokes the lease.
- **Bindings.** The etcd bindings are regenerated into `coordinator/control/etcdpb/` (namespaced
  imports, committed, excluded from Ruff, deterministic across regenerations). The C1 probe and the C2
  harness now use the same package, and `MEDWEAVE_ETCD_STUBS` is retired: the live tests need only
  `MEDWEAVE_ETCD_BIN`.
- **The shared rules now also produce the records** each permitted write stores. Neither backend
  builds records itself.

**Why:**
- **One range comparison.** A single range comparison covers every record and every expected absence
  the rules relied on, without enumerating them. The per-key comparisons state each transaction's
  intent and would still guard the keys if the range rule changed.
- **The fence must be in the transaction.** A fence checked by a separate read leaves a window in which
  leadership can move before the write lands. The shared contract cannot see that window, because its
  pre-read check already refuses a stale leader before any transaction. So an etcd-specific regression
  holds a publisher inside it.
- **One copy of the bindings.** Two copies in one process are refused by protobuf (duplicate
  `etcdserverpb.*` symbols), and the old top-level name collided with `python-etcd`.

**Rejected alternatives:**
- **etcd's Election API (Campaign) for MedWeave leadership.** Per-lease keys and a blocking campaign
  call fit badly with "acquire or report the holder", and the fence would still have to be compared on
  every write.
- **Comparing only the keys being written.** It misses decision inputs that are read but not written,
  such as the parent version and the absence of a newer version, and records that appear meanwhile.
- **Locking with etcd leases or mutexes around a read-then-write.** A lock's holder can be deposed while
  holding it, so the transaction must still compare the fence.

**Risks / edge cases found:**
- **Contention.** Any write in the same run between a read and its transaction forces a re-decision.
  Under heavy concurrent writing in one run that can exhaust the 16 tries, which raises `ControlError`;
  the 5-round race never needed more than one retry.
- **Deletions.** A range `MOD` comparison cannot see deletions. The store never deletes run records; the
  leader key is guarded by its own creation-revision and value comparison.
- **Lease timing.** The leader's lease renewal runs in a client thread. A long pause can let the lease
  lapse; the fence comparison then refuses the write, which is the intended outcome.
- **Earlier-epoch contributions.** As in T4.1, a successor may publish contributions admitted under an
  earlier epoch (the paused-publisher regression does this). Whether recovery should abort them
  instead is C5's decision.
- **Scope.** C3 is coordination metadata only. Artifact evidence is still a fixture (three-region
  verification is C4). The cluster is loopback, plaintext and Windows-built. G2 stays open until a
  short training session survives leader death before and after commit (T4.2 / C5) and the AWS
  deployment boots.

## [2026-11-30] Shared artifact store: verified in three hospital regions, collected through the control store (C4)

**Decision:**
- **One interface, two backends.** `RegionStore` (create-if-absent, get, list, delete, `location()`)
  has a local-filesystem backend and an S3 backend. Each destination is configured for one eligible
  hospital. Its physical location is read from the destination itself: the resolved directory, or the
  bucket and the region S3 reports for it.
- **`ArtifactStore.replicate(kind, data)`:**
  - It accepts only shared kinds (`backbone`, `contribution`) and computes SHA-256 from the bytes.
  - In each destination it creates the object and then a canonical manifest, both only if absent,
    reads both back, and verifies the object's hash and the manifest's exact bytes. An existing object
    (a retry or a concurrent creator) is verified the same way and never overwritten.
  - It returns the control store's `ArtifactManifest` evidence only when at least three distinct
    hospital regions verified. The evidence's regions are the destinations that verified.
- **Configuration refusals.** The store refuses a witness destination, a hospital label used twice,
  two labels for one physical location, and fewer than three destinations.
- **The local backend** creates an object by writing a temporary file and hard-linking it into place,
  so readers never see partial bytes and a second creator gets "exists". Keys are checked lexically.
- **The S3 backend** uses `PutObject` with `If-None-Match: *` (412 means it exists; 409 is retried)
  and `ChecksumSHA256`. It takes an injected boto3-style client and error class. boto3 is not yet a
  dependency, so the backend was exercised only against an offline double.
- **Cleanup goes through the control store.** It skips copies younger than the grace period, then:
  1. condemns the digest in the control store, which succeeds only while no committed version and no
     admitted contribution names it (a fenced write; in etcd one transaction comparing the run);
  2. deletes the copies in every region;
  3. marks the digest collected, which increments a per-digest count.
- **What the control store enforces.** Admission and publication refuse a condemned or collected
  digest. A publisher replicates again after it sees `collected`, then `rearm`s with the count it
  observed. If a deletion fails, the digest stays condemned and the next cleanup finishes it.
- **Contract changes.** Three fenced writes (`condemn`, `collected`, `rearm`) and one read
  (`collections`) were added to `ControlStore`, implemented in both backends. `contract.py` is
  unchanged, and the new behaviour has its own shared suite (`collection_contract.py`).

**Why:**
- **Durability.** Plan §3.2 requires each required artifact and its manifest in three distinct
  hospital regions, with SHA-256 verified against the actual objects, before durable acceptance. A
  copy is counted only after reading it back, so an asynchronous replication request or a corrupt
  object at the right key never counts.
- **Region identity from the destination.** One physical store reached under two labels would
  otherwise count as two regions.
- **Why cleanup needs the control store.** Objects live in the regional stores and references in the
  control store, and no transaction spans both. Age checks alone leave a window: a publisher verifies
  an old orphan, cleanup deletes it, then the publisher references it. With condemnation, cleanup and
  publisher serialize through the fenced control store:
  - the condemnation commits only while the digest is unreferenced, and refused admissions keep it so;
  - a reference that commits first makes the condemnation fail;
  - the collection count stops a rearm based on an earlier observation from succeeding after a later
    collection deleted the copies again.

**Rejected alternatives:**
- **Grace period plus a reference re-check before deleting.** It leaves the check-then-delete window
  open.
- **Refreshing an object's age on reuse (git-style "freshen").** It shrinks the window but does not
  close it, and S3 objects cannot be touched without rewriting them.
- **Permanent condemnation.** Deterministic retries reproduce identical bytes, and those must remain
  usable.
- **Overwriting a corrupt object at its digest key.** Content addressing means a correct writer never
  needs to. Repair is an operator action; a fourth hospital region can still provide three verified
  copies.

**Risks / edge cases found:**
- **Windows path resolution.** `Path.resolve()` on a partly created path under concurrent writers
  produced a false "escapes the root" on Windows. The local key check is now lexical.
- **A digest can be collected repeatedly.** A digest that is collected, re-replicated and left
  unreferenced can be collected again after another grace period. The count makes a rearm based on an
  earlier observation fail.
- **Assumptions.** Grace and age use each backend's clock (file mtime, S3 `LastModified`). Safety
  does not depend on them; they only spare fresh work.
- **Not covered here.** Region identity for S3 trusts the bucket's reported region; mapping regions to
  AWS accounts or KMS keys is P3 / P4. Live regional durability, real S3 behaviour (consistency, 409
  frequency, checksum handling) and cross-region latency need AWS and stay pending until authorized.
- **Recovery semantics.** Whether a successor should publish contributions admitted under an earlier
  epoch remains C5's decision; cleanup keeps every admitted contribution's artifacts regardless.

## [2026-11-30] Session driver: every attempt from committed state, retries never advance anything (T4.2)

**Decision:**
- **Logical tasks and attempts.** `logical_tasks` turns `build_schedule(hospitals, rounds)` into one
  task per turn, id `r<round>-<owner>`. Its learning rate is `base * LRSchedule.factor(index)` for the
  turn's position in the schedule, as in the Flower baseline. The rate belongs to the task, not the
  attempt, so a retry trains at the same rate and a deferred task does not shift anyone else's.
- **Each attempt is built from the control store.** It reads the head version, the owner's committed
  cursor and the first attempt number the store has no record of, then assigns under the leader's
  fence. A new attempt supersedes the open one in the same write; a provider loss is not aborted
  separately.
- **Sequential policy on the direct path.** Steps:
  1. The provider reads the parent Backbone from its C4 artifact by the digest the version record
     names, checking SHA-256 as well as run and version.
  2. The owner trains through the provider's mutual-TLS port from its committed private checkpoint,
     then stages the result under the contribution id.
  3. The provider's update (with its contribution id) is replicated and admitted with three-region
     evidence.
  4. Its updated Backbone is replicated as version base+1 and published with the owner's
     `next_cursor`.
  5. The owner settles from `ControlStore.outcome`.

  Randomness is batch-v2 throughout.
- **Failure handling.**
  - *Provider lost* (no update, or `StepFailed` while training): the same task is assigned again
    under a fresh attempt to the next reachable provider (`reassign_peer`). A late reply from the old
    attempt goes through the normal admission path and is refused as superseded.
  - *Owner lost before reporting:* the attempt is aborted and the owner deferred.
  - *Owner lost after reporting:* the publication goes ahead and its staged state waits for its
    return.
- **A lost hospital rejoins only at a round boundary.** There it first settles every staged
  contribution from the store's outcomes, then trains from its committed cursor. Deferred tasks are
  skipped, not replayed. Leader loss is C5.
- **Hospitals are separate in process.** Each `Hospital` has its own state directory, site
  certificate and split-step port. The split-step data path is real loopback mutual TLS. The leader
  still calls the hospitals' roles directly; a control RPC between leader and hospitals is not part of
  this item.

**Why:**
- **Only committed state can drive a retry.** The staged checkpoint of a failed attempt holds
  training that may never be published. Starting a retry from it would let an attempt that lost
  change the model. Reading base, cursor and private state from committed records makes a retried
  attempt the same computation as the first one, so the session can be checked bit for bit against
  an uninterrupted run.
- **The rate is fixed per task** for the same reason. If it were taken from an attempt counter or
  from the number of turns run so far, a retry or a deferral would change every later turn.
- **Supersede instead of abort-then-assign.** One write. If the leader dies between abort and
  reassignment, C5 finds an aborted task with no open attempt; with supersession it finds the open
  newer attempt and decides.
- **Settlement comes from the store, never from the driver's view.** The owner promotes only what a
  published version names and discards what the store calls aborted. A late reply therefore cannot
  promote state even if it reaches the owner first.
- **Round boundaries keep the schedule's order.** A hospital that comes back mid-round could otherwise
  take a provider slot or owner turn out of schedule order; waiting for the boundary keeps every
  round's order the schedule's.

**Rejected alternatives:**
- **Retrying from the staged checkpoint** (resume a provisional turn): needs paired owner/provider
  mid-turn checkpoints (G4) and a proof both sides hold the same acknowledged state.
- **Replaying deferred tasks later in the session.** It would change the schedule's turn order and
  rates; the cursor already guarantees no batch is skipped or repeated.
- **Aborting a lost provider's attempt before reassigning:** two writes, see above.
- **Replicating the new Backbone under the same bytes as the contribution.** The manifest's kind would
  differ for one digest, so the second replication could not verify. The update payload names its
  contribution id and the Backbone its version, so their digests differ.

**Risks / edge cases found:**
- **Module name collision.** pytest imports test modules by basename here, and
  `tests/unit/coordinator/test_session.py` (the Flower session) already exists. The new tests are
  `tests/unit/session/test_session_driver.py`.
- **Admission is not commitment.** At admission the owner's cursor and committed checkpoint are
  unchanged and the outcome is unknown. A test checks this on every turn.
- **No owner checkpoint ahead of the store.** While an owner is away after reporting, its committed
  checkpoint lags the store's cursor. It is never ahead. On return it promotes from the published
  version.
- **Liveness is a flag.** Reachability is the `Hospital.up` flag plus the split-step port. Lease-based
  liveness and deadlines for a provider that hangs rather than disappears are not modelled; real
  timeouts come with the WAN measurements (P5).
- **A task given up** after `max_attempts` provider losses is aborted for this session.

## [2026-11-30] Successor recovery: resolve the frontier task from records, adopt only proven admissions (C5)

**Decision:**
- **What a successor starts from.** A successor coordinator (another hospital) waits for the
  predecessor's leader lease to lapse and takes a fresh fence in the same cluster generation (epoch +
  1). It starts a new `SessionDriver` with no predecessor state and calls `recover(driver)`, then
  `driver.run(resume_index)`. Ordinary leader turnover never changes the generation. A new generation
  is reserved for restoring a backup into a fresh cluster (C6).
- **`recover` reads only authoritative state:**
  - the run manifest, which must equal the driver's;
  - the head version, whose Backbone must have verified copies in three hospital regions;
  - every reachable hospital's staged contributions, settled from the store's outcomes (this is where
    a published but unreported contribution is promoted);
  - the attempts of the *frontier*: the last logical task with any attempt record.
- **How the frontier task is resolved:**

  | Latest record | Resolution |
  |---|---|
  | committed | continue after it; it is never trained or published again |
  | aborted | closed (owner lost or task given up); continue after it |
  | open (assigned, nothing admitted) | ambiguous in flight: run the task again; the new attempt supersedes it in the same write |
  | admitted under the earlier epoch | adopt if `adoption_refusal` finds no reason, i.e. publish it under the new fence and promote the owner's staged state; otherwise run the task again |

- **`adoption_refusal`** (plan §3.4, "adopt only after both roles prove the same acknowledged
  checkpoint"). The shared half is proved by verified copies of the update in three hospital regions,
  the private half by the owner's staged state hashing to the `private_digest` it reported. The head
  must also still be the attempt's base. If any proof is missing, the task is run again from committed
  state.
- **New contract read: `ControlStore.admitted(run, contribution_id)`.** It returns the admitted
  contribution with its evidence, in both backends, and is covered by a shared
  `recovery_contract.py`. `contract.py` is unchanged.
- **Driver changes.** `run(start)` resumes at a task index, with round boundaries taken from the task
  index. `publish_admitted` / `sequential_publication` build the same publication whether the
  original leader or a successor publishes. `Hospital.staged_digest` is the owner's proof.

**Why:**
- **The records already decide every case.** Same-base publication commits at most one attempt per
  task. The publication transaction writes version, consumption, attempt status and cursor together.
  The owner's checkpoint moves only on a published outcome. So the store says whether the frontier's
  model transition happened, and the hospitals' staged files say whether its private half survived. A
  successor needs no log from its predecessor.
- **Adopting a proven admission avoids discarding finished work.** With both halves proven, adoption
  publishes exactly the bytes the predecessor would have published: the publication's content is its
  identity, and the Backbone payload is deterministic. Running the task again would give the same
  model at the cost of a full turn.
- **Recovery writes only the adoption.** It never aborts before it reassigns, so a successor that dies
  mid-recovery leaves records the next successor resolves the same way. A second recovery writes
  nothing; the tests compare snapshots.

**Rejected alternatives:**
- **Always abort and rerun earlier-epoch admissions.** Safe, but it throws away a fully proven turn.
  Kept as the fallback whenever a proof is missing.
- **Adopting without the owner's proof.** The publication would advance the owner's cursor while its
  private half might be lost, leaving a Backbone trained against Head/Tail state no one holds.
- **A predecessor-written recovery log.** It duplicates the store and can itself be partial.
- **Bumping the cluster generation on every takeover.** The generation names a cluster's history;
  turnover within one cluster keeps it.

**Risks / edge cases found:**
- **Faking the coordinator's death.** Popping the driver object in process cannot exercise lease expiry.
  The etcd tests therefore run the coordinator as its own OS process and kill it without resigning;
  the in-process variant covers both backends and every resolution branch.
- **The test bridge.** The coordinator drives the hospitals through a pickled, authenticated loopback
  connection (`tests/unit/session/hospital_bridge.py`). It is a harness, not a production control
  protocol. Hospitals read outcomes on their own control-store connection.
- **Deferred tasks are skipped.** Tasks before the frontier without records were deferred by the
  predecessor and stay skipped. A task the predecessor deferred *after* its last record looks
  unstarted and gets a turn if its owner is reachable. That is harmless (its cursor is committed
  state) but differs from what the predecessor would have done.
- **Delayed writes from the old leader** (its pending publication, a replayed publication, an abort)
  raise `StaleLeader` and change nothing. The leader key's creation revision and value are compared
  inside the writing transaction (C3).
- **Not covered:**
  - leader death while an etcd voter is also down (C2 showed quorum loss and recovery separately);
  - leader death during an adoption's publication (the next successor sees committed or still
    admitted, both handled);
  - restore into a fresh generation (C6).

## [2026-11-30] Disaster restore: a fresh generation established before use, hospitals reconciled by proof (C6)

**Decision:**
- **The generation is cluster state.**
  - etcd keeps a `generation` key. The first leader of a cluster writes it in its acquisition
    transaction.
  - Every later acquisition compares it in that same transaction and refuses a client configured for
    another generation (`WrongGeneration`).
  - The in-memory cluster already held its generation; it gained `backup()` / `restore(backup,
    generation)`.
- **The restore procedure, in order:**
  1. `etcdctl snapshot save` (hash-checked) from one member, at a known committed version.
  2. `etcdutl snapshot restore` into five new data directories, with a new cluster token (new cluster
     and member IDs) and `--bump-revision 1000000 --mark-compacted`.
  3. Start the new cluster.
  4. `establish_generation(previous, new)`: one transaction that checks the snapshot's generation,
     writes the new one and deletes the leader record the snapshot carried. It runs before any client
     of the restored cluster acquires leadership or writes. It is unfenced because no live leader
     exists to fence it, and repeating it is a no-op.
- **Ordinary leader turnover (C5) never changes the generation.** Only a restore does.
- **Hospital reconciliation before anything trains or promotes** (`coordinator/session/restore.py`).
  The control store is only read.
  1. Every version's Backbone and every admitted update in the restored history must have verified
     copies in three regions. Artifacts the history does not name are reported as unreferenced.
  2. Staged contributions the restored store cannot prove are quarantined. Proof means admitted, with
     the staged state hashing to the admitted `private_digest`. Archived states that are not commits
     of the restored history are quarantined too.
  3. `assess` classifies the committed private checkpoint as none, matches, behind, ahead or
     inconsistent. It belongs to the history only if the version it names consumed its contribution
     id and the admitted `private_digest` equals its fingerprint.
  4. `decide` (policy, below) chooses keep / roll back / re-onboard / block; `apply` carries it out.
     Files are quarantined, never deleted; a blocked site may still provide compute but never owns
     work.
- **Every promotion keeps an archived copy** (`institutions/archive/<site>/`). This is the site's own
  backup and the only source a rollback may use.
- **Hospitals rejoin the restored generation with fresh serving state** (new split-step providers and
  ports). Their state directories, archives and checkpoints are kept.
- **Private-state policy (`decide`, written by the project owner).**
  - Keep the state when it matches the restored history or there is none.
  - Roll back when the owner never committed in the restored history (no private state then
    matches), or when a verified backup of its latest commit there exists.
  - Otherwise **block**: the site stays a compute provider but owns no work, its owner cursor stays
    where the restored history left it, and its quarantined state waits for an operator to restore the
    site's own backup.

  Re-onboarding with fresh Head/Tail is supported by `apply` but not chosen. It would train new
  private layers cold against a Backbone that co-trained with the lost ones.
- **Admitted but unpublished at the snapshot.** The update is part of the restored history: restore
  counts it as referenced (never unreferenced) and counts its actual verified copies. Recovery's
  unchanged C5 rule then adopts it only with three verified copies and the owner's proven staged
  state, and otherwise reruns the task under a fresh attempt. Restore does not fail on it, because
  recovery has a safe path.

**Why:**
- **A snapshot restores the leader record too.** Before `establish_generation` the restored cluster
  held the old leader's record exactly, so the old fence would have passed every comparison. Deleting
  that record and changing the generation in one transaction, before use, closes this.
- **Same holder, rejected on generation alone.** With the generation in every leader record, an old
  fence fails as `WRONG_GENERATION` even when the holder is the same hospital and the epoch and
  revision are copied from the live record.
- **Why the revision bump.** Without it the restored cluster would reissue revisions the lost cluster
  had already used, so an election revision alone could coincide.
- **Proof needs a digest, not a number.** Numbers and artifacts recur after a restore. Attempt numbers
  restart and version numbers are reissued; deterministic training even reproduces the same Backbone
  bytes, so the same artifact digest recurs. Only the restored store's record that a version consumed
  a contribution, together with the admitted `private_digest`, ties a private checkpoint to the
  restored history.
- **Archives make rollback possible without trusting the hospital's word.** The archived state is
  hashed against the restored history's `private_digest` before it is reinstated.

**Rejected alternatives:**
- **Keeping the generation as client configuration only.** A client configured for the old generation
  could then lead the restored cluster.
- **Restoring without deleting the snapshot's leader record.** This is the hazard shown in the test.
- **Trusting the committed checkpoint because its version number exists**, or because its Backbone
  artifact verifies. Both recur after a restore.
- **Deleting state that is ahead.** Quarantine keeps it for inspection.
- **Promoting staged work the restored store never admitted.**

**Risks / edge cases found:**
- **Contribution ids are unique within one history, not across a restore.** Attempt numbers restart
  from the snapshot. In the first run a provider that had served `r2-inst-1/1` in the lost history
  refused it in the restored one, correctly, since it cannot tell the two apart. Fresh serving state
  on rejoin and the quarantine of unproven staged and archived files keep a reused id from meeting
  lost-history state. With a stale fault hook still active, a rerun even reused the lost history's
  exact id `r2-inst-1/2`; the archive quarantine kept that harmless.
- **What a real cutover adds** (not exercised locally):
  - the old cluster is stopped and its members' data destroyed, or at least isolated;
  - clients are re-pointed to the new endpoints (DNS / service discovery);
  - the new cluster gets new client certificates and security-group rules, so old clients cannot
    reach it;
  - hospitals are reconfigured with the new generation.

  The local test exercises: the original five voters killed and their root removed; a restored cluster
  with new cluster and member IDs on new ports; a client configured for g1 refused at acquisition; old
  and forged g1 fences refused with the snapshot unchanged. A still-running old cluster that clients
  keep writing to is not exercised. Locally nothing prevents that except the configured endpoints.
- **Restore used to miss pending updates.** As first written, restore treated only consumed updates as
  referenced. An update admitted but not yet published at the snapshot would have been reported as
  unreferenced and its copies left unchecked. It is now enumerated through each task's attempts,
  since the control store looks admitted contributions up by id only.
- **Snapshot age bounds the loss.** Work committed after the snapshot is lost from the history; the
  hospitals' state for it is quarantined and the tasks run again.

## [2026-11-30] Owner and provider slots under one lease; four owners overlap in process (T5.1)

**Decision:**
- **Slots per hospital.** Every hospital has one owner slot (training its own private layers on its
  own data) and one provider slot (serving another owner's Backbone). An assignment needs its owner's
  owner slot and its provider's provider slot.
- **One lease covers both slots.** `MemorySlotLedger.reserve` takes both under one new `Lease`, with a
  never-reused id and an expiry on the ledger's clock, or takes neither. Renew, release and complete
  act on both slots together; a refusal changes nothing.
- **`check_lease(presented, current, now)`, written by the project owner,** decides whether a lease
  holds a slot whose record is `current`:
  - no record means released;
  - a record naming another lease id means superseded;
  - `now >= current.expires_at` means expired (the store's record decides the expiry, not the
    caller's copy);
  - otherwise it holds.

  The same rule decides whether a slot is free to reserve, so a lease that expired, was released or
  was reclaimed can never renew, release or complete again.
- **`complete` gates admission.** Only a lease that still holds both slots completes, which also
  frees the slots. `concurrent.run_concurrently` aborts an attempt in the control store when its
  completion is refused.
- **`round_assignments` / `run_concurrently`.** One assignment per task of a round, all from the head:
  1. reserve every slot pair (if any is refused, release the granted ones and run nothing);
  2. assign them under the leader's fence;
  3. run one thread per attempt; all attempts start their batch work together after every provider
     has opened its attempt (a barrier, reported as such);
  4. complete the leases.

  Nothing is admitted or published: combining concurrent same-base contributions is T5.2.
- **Role isolation stays structural.** Each attempt builds its own owner state (`Institution`,
  optimizers, pending activations, staging path keyed by the contribution id) and provider state
  (`ComputePeer`, the one open attempt on the site's port). Hospitals now report owner batch-work
  start and finish and every provider step on `time.monotonic()`.
- **A batch-v2 training loader draws from its own generator.** `training_loader_at` takes a
  `generator`. Under batch-v2, `turn_batches` passes `batch_generator("loader", …, first_batch)`.
  Round-v1 keeps the process-wide draw.

**Why:**
- **Four owners need two roles per site.** With one slot per site, four owners need eight sites in a
  ring. With separate owner and provider capacity, four sites carry four owners (plan §G3: "only if
  each site reserves separate owner and provider capacity at the same time").
- **A common lease makes expiry reclaim both slots together** (plan: "reserve each owner–provider
  assignment with a common lease and reclaim both slots on expiry"). A half-reclaimed pair would let a
  late attempt keep one side.
- **Ids that are never reused, plus the record's own expiry,** are what make delayed messages
  harmless. A stale copy of a renewed lease still holds, because it carries the same id, but a copy
  cannot extend itself, and an old id can never match a slot that was taken over.
- **An injected clock** places expiry exactly in tests, without sleeps.
- **The loader's base-seed draw changed another owner's initial weights.**
  - Every `DataLoader` iterator draws a worker base seed from the process-wide generator unless it
    has its own. With no workers, the value is unused.
  - When one owner started its first batch while another was inside `seeded()` building its Head and
    Tail, that draw took values from the builder's seeded stream. The builder started from different
    weights.
  - batch-v2 already promised that nothing on the training path draws from the process-wide
    generator; the loader was the one exception.

**Rejected alternatives:**
- **One slot per hospital.** It halves concurrency in a four-site ring; two disjoint pairs are the
  plan's lower-capacity mode.
- **A separate lease per slot.** Expiry of one half could free one slot while the other stays held.
- **Letting a late renewal revive an expired lease that no one reclaimed yet.** It would make
  correctness depend on whether a reclaim happened to come first.
- **Putting reservations in the etcd control store now.** The T5.1 exit is in-process. The
  cross-process ledger for T5.3 maps onto etcd: both slot keys in one transaction, bound to one etcd
  lease, created only if absent; expiry deletes them. That design is recorded, not built.
- **A private generator for every loader, round-v1 included.** Round-v1 dropout draws from the
  process-wide stream after the loader's draw. Removing that draw would shift every legacy dropout
  mask, and with them the Flower baseline.
- **Holding the construction lock while a loader iterator is created.** It covers one draw site and
  leaves the next one to be found by a flake.
- **Pinning torch threads or disabling oneDNN.** Measured and refuted: with oneDNN off, mismatches
  continued (3/30 trials, against 4/30 with it on).

**Risks / edge cases found:**
- **A test that passed for the wrong reason.** The thread-contention test first passed against the
  scaffold, because losing threads raised inside the worker and the exceptions were swallowed. It now
  collects thread errors and requires none.
- **The barrier.** It aligns the four starts. The overlap it shows is real batch work, but natural
  scheduling without it was not measured.
- **Expiry presumes the old holder dead.** An expired attempt whose thread still runs on a site keeps
  computing there. The ledger and the store make its results ineligible, and its staged files sit under
  its own contribution id. Hospital-side cancellation of expired work is not implemented.
- **Leases are not renewed in the background.** `run_concurrently` uses one TTL for the whole attempt.
  Heartbeat renewal, and separating heartbeats from batch progress (plan §G3), come with T5.3 and the
  WAN measurements.
- **Reservations are not fenced by the leader fence.** Assignments are. An unassigned reservation only
  holds capacity until it expires.
- **A concurrency race in model construction, found by the full suite.**
  - The overlap test failed once in the full run: an owner's private digest differed from its
    isolated reference.
  - Tracing every owner-side tensor placed the divergence at the initial private state, before the
    first batch. The wrong values repeated exactly across trials, which pointed to a shifted random
    stream, not numerical noise.
  - A two-thread experiment named the draw: a `DataLoader` iteration in one thread changed a seeded
    build in the other in 105 of 300 builds; with its own generator, 0 of 300.
  - Regression test: a batch-v2 stream leaves the process-wide RNG state untouched.
- **Concurrency needs batch-v2.** Under round-v1, legacy dropout and the loader still draw from the
  process-wide generator, so concurrent round-v1 owners can still disturb each other's construction.
  `run_concurrently` does not check the policy; T5.2's per-run policy interface should refuse it.
  `evaluation_loader` also still draws process-wide; evaluation does not run concurrently with
  training today.

## [2026-11-30] Same-base synchronous Backbone averaging: one window, one version (T5.2)

**Decision:**
- **The policy is pinned per run in the manifest.** `RunManifest.aggregation_policy` holds either
  `sequential` (the default: T4.2 and the Flower baseline, unchanged) or a canonical key such as
  `sync-backbone-fedavg:weights=samples,floor=3,deadline=60.0` (`coordinator/policy/spec.py`).
  - The manifest is content-addressed and every assignment carries its id, so a run cannot change its
    policy midway.
  - A key that is not canonical, a weighting this code does not implement, a floor above the
    participants, or settings other than batch-v2 are refused.
  - The sequential driver refuses to publish in a synchronous run, and `run_concurrently` refuses
    round-v1.
- **One aggregation window per parent** (`coordinator/policy/window.py`, a pure state machine on an
  injected clock).
  - **Pinned at opening:** the parent version, the eligible owners with the one attempt each may
    contribute, the fixed work budget, the floor and the deadline (opening time plus the policy's
    length).
  - **Screening order:** already accepted (`ALREADY` if identical, `CONFLICT` otherwise); closed
    (`LATE`); not the pinned attempt of an eligible owner (`NOT_ELIGIBLE`); another parent or not
    exactly the budget (`REJECTED`).
  - **Closing:** `COMPLETE` as soon as every owner is in; at the deadline (inclusive) `DEADLINE` with
    at least the floor, or `BELOW_FLOOR` with fewer, which abandons the window.
  - **Freezing:** closing freezes the accepted contribution ids in owner order before anything is
    reduced. A window ends `PUBLISHED` once, or `ABANDONED`.
- **`SyncBackboneFedAvg`** (`coordinator/session/aggregation.py`) handles each reply in order:
  1. read the payload, check it against the manifest's tensor schema and the parent;
  2. screen it in the window;
  3. only then replicate and admit it;
  4. accept it.

  At closing it merges the frozen updates, replicates the merge, and publishes one `Publication` on
  the parent: the frozen attempts and contributions, and each included owner's cursor plus its budget.
  Excluded owners' pinned attempts are aborted. Below the floor, every pinned attempt is aborted and
  nothing is published. If the publish returns `PARENT_MOVED`, the window is abandoned and aborts
  nothing, because the newer head already decided those attempts.
- **The merge** (`coordinator/policy/fedavg.py`) follows T2.1's conventions:
  `parent + sum_i w_i (theta_i - parent)`, Backbone only; weights sum to 1 within 1e-9; float64
  accumulation in sorted owner order; one cast back to the parent's dtype.
  - Every state is checked against `shared_tensors` (names, shapes, dtypes) and must be finite.
  - **Non-floating tensors** (the batch-norm preset's int64 `num_batches_tracked`; the group-norm
    production Backbone has none) are not averaged. All updates must agree on them, and the merge
    keeps that value. Otherwise the merge is refused.
- **Weights = samples, written by the project owner.** `contribution_weights` gives each accepted
  owner `samples / total samples`. It reads the counts in sorted owner order and refuses an empty
  cohort or a non-positive count. `WEIGHTING = "samples"` is part of every synchronous run's policy
  key.

**Why:**
- **One version per window.** "A stale submission or second submission cannot publish another model"
  (plan §D). The window publishes once. The store's `parent == head` check adds a second line of
  defence across windows and leaders.
- **Freezing before reducing.** "Freeze the eligible set before merge" (plan §D). The publication's
  contents follow from the frozen set alone, so an arrival during the merge cannot change what is
  published.
- **Screening before any write.** A refused arrival leaves no artifact copy and no control record, so
  a late, conflicting or second attempt is invisible to garbage collection and recovery.
- **Sorted reduction.** It makes the merge independent of arrival order, bit for bit, as in T2.1.
- **Sample weighting** is standard FedAvg and T2.1's rule: an owner's delta counts in proportion to
  the data it trained on. Under fixed budgets of full batches every owner has the same samples, so
  production weights are equal. The rule starts to matter once budgets or batch sizes differ (G4).
- **The deadline is inclusive**, matching `check_lease`, so "at the deadline" has one meaning
  throughout.
- **The floor** is the policy's to set; the plan's provisional floor for a degraded window is two
  distinct owners ("Separate gates").

**Rejected alternatives:**
- **Equal-owner weighting.** Every site would get the same say whatever its data volume. Not chosen;
  T2.1's four equal 0.25 weights could not tell it apart from sample weighting, so a hand-calculated
  case with unequal counts now pins the rule.
- **A new structured field on `RunManifest`.** It changes a cross-member record (T1.3, pending T0.5);
  the existing string field already names the policy.
- **Admitting before screening.** A late or ineligible arrival would leave admitted records and
  artifact copies behind.
- **Averaging non-floating buffers, or taking the parent's value.** A step counter averaged becomes a
  fraction; the parent's value would drop the work the update did.
- **Letting a later window replace a published version.** Publication is on the parent only, and the
  store answers `PARENT_MOVED`.

**Risks / edge cases found:**
- **The window lives in the leader's memory.** A leader lost between freezing and publishing loses
  the window. Nothing has been published, so a successor opens a new one. A durable window record is
  for the cross-process ledger (T5.3).
- **A reassigned provider (attempt 2) is not eligible** in the window that pinned attempt 1. Provider
  replacement inside a window is G4.
- **Owners are aborted after the publication, not in the same transaction.** Until the abort lands,
  `outcome_of` already reports them aborted, because the head moved past their base.
- **The deadline is checked only when the window is offered something or polled** (`close_if_due`).
  Nothing runs a timer.
- **The full suite found a test-fixture lease leak.**
  - A closed `EtcdControlStore` leaves its leader lease to expire `LEASE_TTL` (10 s) later. On a
    module's shared cluster, that deletion moved the cluster-wide revision inside a later test's
    "nothing changed" snapshot comparison (`test_session_driver`, provider lost after staging, etcd).
  - The fixture now revokes the namespace's leader lease at teardown, with a regression test.
  - Production `close()` is unchanged: a coordinator that stops without resigning should let its lease
    expire, as C5 relies on.
  - C6's two intermittent `TestEtcdCollections` failures use the same whole-snapshot comparison: they
    are consistent with this cause but not confirmed.

## [2026-12-01] Four hospital processes: slot leases and aggregation windows in etcd (T5.3)

**Decision:**
- **The aggregation window is a control record** (`WindowRecord`, in both backends, shared contract
  `tests/unit/control/window_contract.py`).
  - `open_window` is create-only per parent, on the head. It pins the parent, one attempt per eligible
    owner, the work budget, the floor and the deadline length. Opening it again with the same terms is
    `ALREADY`: the record and the deadline stay as they were.
  - `freeze_window` is create-only. It records how the window closed and the frozen cohort, which must
    be exactly the window's pinned attempts admitted at that moment, in owner order.
  - A publication on a windowed parent must consume exactly that cohort. Nothing more is admitted to a
    frozen window (`SUPERSEDED`), though an identical redelivery still gets `ALREADY`.
- **The deadline is the store's clock, never a process clock.**
  - In etcd, `open_window` grants a lease with TTL = the deadline (rounded up to whole seconds and to
    etcd's minimum) and binds a deadline key to it, in the same transaction as the window record.
  - The deadline has passed once etcd has ended that lease: the key is gone, or the lease reports no
    time left.
  - `window_remaining` returns the lease's remaining TTL. A `deadline` or `below_floor` freeze commits
    only if etcd says the lease has ended.
  - In memory, the deadline is opening time plus the length, on the cluster's injected clock.
  - **Recovering the deadline:** a coordinator, the first or a successor, never stores, sends or
    compares a monotonic timestamp. `SyncBackboneFedAvg` asks the store whether the deadline has
    passed before every offer and poll, and its own window object's deadline is infinite. A successor
    therefore inherits the original deadline: about 5 s left of an 8 s window opened 3 s earlier, and
    reopening does not reset it.
- **Recovery from records** (`SyncBackboneFedAvg.recover`) rebuilds a window from the store alone:
  - its terms;
  - the accepted contributions (pinned attempts the store admitted, with their updates read back from
    C4 by the admitted evidence digest);
  - the frozen cohort, if one is recorded.

  A frozen window publishes its recorded cohort, so the successor never re-decides which contributions
  count. If another coordinator froze it first, a local closure adopts the stored cohort (`CONFLICT` →
  adopt).
- **The slot ledger on etcd** (`coordinator/control/etcd_slots.py`, `EtcdSlotLedger`) keeps T5.1's
  rules across processes.
  - `reserve` grants one etcd lease and, in one transaction, creates both slot keys bound to it if
    both are absent; otherwise it revokes the grant and answers `BUSY`.
  - The etcd lease id is the never-reused `lease_id`. Expiry is etcd deleting both keys at once.
  - `check_lease` (the project owner's, unchanged) decides renew, release and complete on the stored
    records. A write also requires etcd to still run the lease, then commits with both keys compared
    as bound to it.
  - `run_concurrently` takes any `SlotLedger`.
- **Process layout** (`experiments/distributed/four_process/`):
  - five etcd voters;
  - four hospital processes, each with its own state directory (committed and staged private
    checkpoints, optimizer state), its own certificate and mutual-TLS split-step port, and its own
    store connection for outcomes, at one torch thread each;
  - one coordinator process: leader fence, slot ledger, window, publication;
  - the launcher: process start, clock calibration, traces, the same-work reference.

  Coordinator-to-hospital calls use an authenticated loopback `multiprocessing.connection` harness
  (one connection per calling thread). The data path is hospital-to-hospital gRPC over mutual TLS.
- **Timing basis.** Every hospital records `time.monotonic()` in its own process. The launcher
  calibrates each process before and after the run: it keeps the fastest of 40 round trips to the
  remote clock, so `offset = remote − midpoint` holds within ±rtt/2. Times are comparable when every
  offset is within its bound. That held in every run (offsets of a few µs within bounds of 20–70 µs),
  so the overlap is computed on the shared clock and reported with the largest bound.
- **Teardown revokes every namespace lease** (leader, window deadlines, slot reservations) on the
  shared test cluster, extending the T5.2 fix.

**Why:**
- **"A replacement coordinator must be able to determine which contributions count from stored
  records."** A cohort kept in memory dies with its coordinator. A recorded cohort plus "publish
  exactly the frozen cohort" makes the successor's publication the same one the dead leader would have
  made, and the merge is deterministic, so a replay is `ALREADY`.
- **Freezing exactly the admitted pinned attempts** leaves the leader no choice to make wrongly, and
  lets the store check the cohort with no extra state.
- **A lease as the deadline.** It is the one clock all coordinators already trust (etcd's), it needs no
  wall-clock synchronisation (which T5.5 across regions could not assume), and a successor reads the
  time left instead of computing it from another process's timestamp.
- **A lease per slot pair** gives "both or neither" and "expire together" from etcd itself, with no
  client clock, as T5.1 planned.

**Rejected alternatives:**
- **Storing the deadline as a wall-clock time.** It needs synchronised clocks across hosts and
  regions; on one host it would still be a second clock basis to trust.
- **Storing the opening time from the coordinator's `time.monotonic()`.** Another process's monotonic
  clock has an unrelated origin in general (it only coincides here on one Windows host).
- **Keeping the window in memory and re-deriving the cohort after a takeover.** A successor could then
  pick a different set than the one the dead leader had decided on.
- **Fencing slot reservations with the leader fence.** Unchanged from T5.1: assignments are fenced, and
  an orphaned reservation only holds capacity until its lease ends.
- **The C5 single-host bridge** (all hospitals in one process). It cannot show separate processes.

**Risks / edge cases found:**
- **etcd lease granularity.** TTLs are whole seconds with a minimum (2 s here), and a deadline can end
  up to about a second after its nominal length. etcd also renews leases when its own leader changes,
  which can extend a deadline but never shorten it.
- **A snapshot read every key under the namespace as JSON.** The slot ledger's first completion records
  stored a bare contribution id and broke `snapshot()`. Completion records are JSON now.
- **One host, one clock.** On Windows every process's `time.monotonic()` is QueryPerformanceCounter,
  which the calibration confirms. Across hosts (T5.5) the same calibration gives offsets and bounds
  but no shared basis; the overlap would then carry the larger bound.
- **What runs in process 0.** The launcher computes the reference and acts as the successor
  coordinator in the kill scenario. The successor is still a separate process from the killed leader,
  and the hospitals stay in their own processes.
- **Etcd load.** The coordinator asks etcd for the deadline before every offer and every 0.2 s while
  waiting; fine for four owners, to be measured on WAN links (P5).

## [2026-12-01] Two model presets selected by the manifest; incompatible contributions refused before admission (T5.4)

**Decision:**
- **Presets are named adapters** (`coordinator/engine/adapters.py`), each an id, a version and a
  `SplitModelConfig`:
  - `path_cnn_v1-group` v1 is `path_cnn_v1_config(norm="group")`. It is the default and equals
    `MODEL_CONFIG`, the Flower baseline's model.
  - `path_cnn_v2-group` v1 is `path_cnn_v2_config(norm="group")`, with two conv units per stage.
    Its Backbone has 4 convs (277,632 parameters) against v1's 2 (92,736), and its Head has 2 against 1.
    The cut shapes are the same: Head output 32×14×14, Backbone output 128×7×7.
- **The manifest pins the preset.** `session_manifest(..., adapter=)` writes the preset's id and
  version, its shared-tensor schema and both boundaries into the run manifest. A v1 manifest built
  this way has the same manifest id as before T5.4.
- **One resolver for every party.** `adapter_of(manifest)` gives the preset seeded with the manifest's
  model seed. It first checks that the manifest's shared tensors and boundaries are exactly the
  preset's, and raises `AdapterError` otherwise. Its callers:
  - the coordinator, for genesis (`SessionDriver.open`);
  - each hospital, for its private Head and Tail, checkpoint loading (`load_institution(..., model)`),
    the provider's Backbone and the split-step schema of both transport boundaries
    (`Hospital.run_model`, which reads the run's manifest from the control store, `manifests=`).
  Hospitals are never told the preset. In the four-process run only the coordinator is configured with
  it.
- **The window refuses an incompatible contribution before anything is replicated or admitted**
  (`SyncBackboneFedAvg.offer`), checking in this order:
  1. the assignment's manifest id must be the run's;
  2. the update must have exactly the manifest's shared-tensor schema (names, shapes, dtypes; already
     present since T5.2);
  3. the base must be the window's parent, and the contribution must pass the window's own screen;
  4. the assignment must be the one the store recorded for that attempt.
- **A hospital refuses** to provide or own an assignment that names another manifest than its run's,
  before any model is built.

**Why:**
- **"A different manifest ID alone would allow a mislabeled v1 run to pass."** So identity is checked
  against content in three places:
  - `adapter_of` refuses a manifest whose schema is not its preset's;
  - the four-process evidence compares the conv layers of the published Backbone and of every committed
    private checkpoint with the layers the selected preset builds;
  - the window checks every update's tensors against the manifest.
- **The transport cannot tell the presets apart.** v1 and v2 have equal `StepSchema`s because they cut
  at the same shapes. A v1 Backbone sent under a valid v2 assignment would pass every boundary check.
  Only the shared-tensor schema separates the presets, so that check stands on its own and does not
  rely on the manifest check before it.
- **Resolving from the manifest, not from configuration,** means a hospital cannot train a different
  model than the run it joined. Checkpoints enforce the same rule independently: a v1 private
  checkpoint does not load into v2 (`CheckpointError`, "does not match the configured architecture").

**Rejected alternatives:**
- **Selecting the preset by a process flag or environment variable.** Each process could disagree with
  the run, and nothing recorded would show it.
- **Trusting the manifest id alone,** or the adapter label alone. See Why.
- **Detecting the preset from tensor shapes at the boundary.** The cut shapes are equal.
- **Checking compatibility only at merge time.** A refused contribution would already be replicated and
  admitted, and might be frozen into a cohort.

**Risks / edge cases found:**
- **The guards overlap on purpose.** With the manifest check disabled, a v1 contribution is still
  refused, by its schema. With the schema check disabled, a v1 Backbone under a valid v2 assignment was
  *accepted* into the window. Each regression test fails on its own guard.
- **A hospital that ignored the manifest** (shown by forcing `run_model` to v1) cannot take part in a v2
  run. The provider cannot load the v2 parent, and nothing is published.
- **Presets are frozen once used.** Changing a preset's layers needs a new adapter version, otherwise
  old manifests would resolve to a different model. Unknown ids or versions are refused.
- **`path_cnn_v2_config` and the adapter ids are part of the T1.3 manifest contract** under T0.5
  review. They are not yet in `docs/shared_interfaces.md`.

## [2026-12-01] Cross-host path through site agents; etcd on its own PKI; one OpenTofu root per stage (T5.5 readiness)

**Decision:**
- **Coordinator-to-hospital calls go through a site agent** (`coordinator/agent`). It is a unary gRPC
  service over the site's mutual-TLS certificate, with a length-prefixed JSON header and raw bytes; nothing
  is pickled. Callers:
  - `Provide` and `Own`: the **live leader** only (`ControlStore.leader`), and only for the assignment the
    store recorded for that attempt, still `open`, under the leader's current epoch;
  - `DeliverUpdate`, `RegionPut` and `RegionDelete`: the live leader;
  - reads (`RegionGet`, `RegionList`, `Clock`, `Describe`, `Reconcile`, digests, layer layout, audit): any
    hospital.
  Region keys must stay under `runs/`.
- **Shared-artifact regions are reached through their hospital's agent** (`RemoteRegionStore`), backed by
  the site's `region/` directory locally or its regional S3 bucket on AWS (C4 `S3RegionStore`). A remote
  region's `location()` is `agent://<hospital>`: every call is verified against that hospital's
  certificate, and the name needs no call while hospitals are still starting.
- **etcd uses mutual TLS on client and peer URLs with its own CA** (`infra/pki/make_etcd_certs.sh`,
  `coordinator/control/etcd_tls.py`). Hospitals hold a client pair; every voter, the witness included,
  holds a member pair. A split-step certificate cannot open etcd, and the witness's certificate cannot
  open an agent.
- **`Hospital(listen=, advertise=)`**: the split-step port binds the given address and advertises the
  host's private address. The default remains `127.0.0.1`.
- **The two-region smoke is the data path only** (`experiments/distributed/remote_turn.py`): one owner
  turn from a deterministic genesis, compared with the in-process reference. It has no publication,
  because two regions cannot meet the three-region rule.
- **The four-owner overlap across hosts is reported as a lower bound** (`overlap_bound.py`): each host's
  offset range comes from round-trip calibrations every 10 s, widened by a stated slew (chrony
  `maxslewrate 500`). Calibrations that contradict the slew void the bound.
- **One OpenTofu root** (`infra/tofu/deployment`): a site catalog and `smoke-2r` / `full-4r` var files,
  providers `for_each` over the whole catalog, every resource tagged with the run, stage, owner and expiry.
  Egress goes through an internet gateway with a public IPv4 per instance and no inbound rule; access is
  SSM only.

**Why:**
- **The T5.3 bridge cannot cross hosts safely.** It unpickles whatever arrives on a loopback socket, and
  its authkey travels through a shared directory. mTLS with the deployment's certificates gives each
  call a verified caller. Binding `Provide`/`Own` to the recorded assignment and the live epoch implements
  "workers use the authoritative record before changing externally visible state": a stale leader, a
  replayed message or a forged budget cannot start work.
- **JSON frames instead of new protobuf messages:** no codegen step or new pinned stubs for a small
  control surface. Tensors still travel in the typed split-step contract (T3.1).
- **A separate etcd PKI** keeps the witness's credentials useless anywhere but etcd's peer and client
  ports, and keeps hospital split-step keys out of the control plane.
- **Data path first.** It isolates network, TLS and placement from durability, which needs three regions
  by design.
- **A lower bound** is the only overlap claim that survives clock uncertainty across regions; a point
  estimate could report overlap that never happened.
- **Egress through an IGW with public IPv4 and no inbound rule** costs about $0.005/h per address. The
  alternatives are a NAT gateway (hourly per region plus per-GB) or three interface endpoints per region,
  either of which would dominate a one-hour smoke.

**Rejected alternatives:**
- **Hospitals pulling assignments from etcd.** It would need a new dispatch protocol, and the driver's
  semantics (reassignment, lost sites) are proven with push calls.
- **Exposing the T5.3 bridge over TLS.** Pickle stays unsafe even behind TLS.
- **One CA for split-step and etcd**, which would give every credential every door.
- **Private DNS zones for names.** Peers verify the site id in the certificate, not the address.
- **One root per stage.** Two copies of the topology would drift apart.
- **A NAT gateway or interface endpoints for the smoke.** See Why.

**Risks / edge cases found:**
- **etcd peer client-cert auth checks the dialling member's source address.** On one machine every member
  dials from `127.0.0.1`, so local member certificates also name it. On AWS a member dials from its own
  private address.
- **Provider `for_each` and module `for_each` over the same set** let shrinking `sites` remove a provider
  with the resources it must destroy (OpenTofu warned). Providers now iterate over the whole catalog.
- **`CLOCK_MONOTONIC` is slewed by NTP**, and chrony can adjust faster than 500 ppm unless configured. The
  slew is a stated, configured assumption, checked against the calibrations.
- **The S3-backed region on AWS has run only against the C4 offline double** (boto3 is not installed
  here). It is untested live until the smoke or the four-region run.
- **The account-wide budget counts all of the account's spend.** It is a lagging backstop; expiry and
  teardown are the controls.

## [2026-12-02] The three-hour cutoff enforced on the hosts and by a watchdog; pins from the preflight; official prices (P1 preparation)

**Decision:**
- **The time limit is enforced by two independent destroyers.**
  - A teardown watchdog (`experiments/distributed/teardown_watchdog.py`) starts on the operator's
    machine before `apply`. At start + 180 min it runs `tofu destroy` in the stage's workspace and then
    `aws_inventory`, up to three times.
  - Each host has its own deadline. Its first-boot script writes boot + `max_runtime_minutes`, and a
    systemd timer powers it off then. `instance_initiated_shutdown_behavior = "terminate"` turns that
    power-off into termination, which also deletes the disk and releases the public IPv4 address.
- **The other two controls only report.** The `medweave:expires-at` tag is a label. The budget is an alert.
- **The preflight pins the placement and the image.** Zones are pinned by zone id, and the deployment no
  longer looks up zones or AMIs. `ami_ids` and `availability_zone_ids` are required variables, filled
  from the preflight's local pins file.
- **The AMI is verified, not only looked up.** It comes from Canonical's public SSM parameter and is
  checked with `DescribeImages` for owner, architecture, state and root device.
- **Unknown is not a pass.**
  - A preflight check that the profile cannot answer is `unknown`, with the reason.
  - An inventory call that fails goes under `errors`, and the run is then not clean.
  - Every list is read to its last page.
- **Prices come from AWS's public price list files**, read without an account. Each rate must match
  exactly one row. The record keeps each file's version, publication date and SHA-256.
- **`validate` is not enough.** `tofu console` evaluates each stage's locals in a test.

**Why:**
- The request asks for one mechanism that destroys at three hours whatever the run does. The watchdog
  watches only the clock, so a hung training process or a failed launcher does not delay it. Destroy is
  idempotent, so the watchdog can fire after a normal teardown without harm.
- The watchdog still depends on the operator's machine and sign-in session. The host deadline depends on
  neither, and it covers everything billed by the hour.
- What the host deadline leaves (VPCs, peering, buckets, keys, IAM, budget) costs about $0.003/h until
  someone destroys it.
- Zone names map to different physical zones in each account; zone ids do not. A plan should not
  change its image because Canonical published one between plan and apply.
- An `AccessDenied` that reads as "nothing found" would report a dirty account as clean.
- A first page that reads as "everything" would hide a leftover.
- The earlier estimate used third-party aggregators.
- `validate` accepted a string `<` comparison that fails as soon as the peering pairs are evaluated.

**Rejected alternatives:**
- **The expiry tag as the mechanism.** Nothing acts on a tag unless a scheduled job is deployed, and that
  job would be one more resource, with its own permissions, to create and tear down.
- **A budget action.** Budget data lags by hours, and an action can stop instances but cannot destroy the
  stack.
- **A scheduled Lambda or EventBridge rule in the account** that terminates by tag. It is credential-free,
  but it is more infrastructure than a one-hour smoke needs. The host deadline gives the same guarantee
  for compute.
- **Relying on `tofu destroy`'s exit status.** The watchdog checks with the inventory.
- **Pinning zone names.** See Why.
- **Looking up the AMI at plan time.** See Why.

**Risks / edge cases found:**
- **The default workspace.** `tofu destroy` there finds no state and removes nothing, exit 0. The
  watchdog sets `TF_WORKSPACE` to the stage; a test covers it.
- **The tagging API lists resources for a while after they are deleted.** That is why the watchdog's
  retries wait 2 and then 4 minutes.
- **The IAM Identity Center session must outlast the deadline**, or the watchdog's destroy fails. The
  host deadline still ends compute. The session length is to be confirmed at sign-in.
- **A host that never runs its first-boot script has no deadline.** The watchdog covers it.
- **Free tiers are ignored**, so the estimate is an upper bound.
- **A KMS key pending deletion is not billed** (AWS KMS pricing page). Only a key whose deletion was
  never scheduled keeps costing.

## [2026-12-11] The evaluator demo drives the real pipeline, not a mock-up (D1)

**Decision:** The Observatory starts the real components behind every live screen: five etcd voters,
the four-process harness's hospital and coordinator processes, the split-step client and server with the
production fault injector, and the inference node's scheduler. The page only renders what those
processes report. Recorded numbers carry their commit and date, and the page labels each screen live or
recorded.

**Why:**
- The point of the demo is explainability. A drawn animation explains a design; a live run shows that the
  design holds, and the evaluator can ask for it to be broken (stop a voter, kill the coordinator).
- The harness already had the scenarios (`overlap_run`, the `frozen` barrier, `withhold`). Reusing them
  costs less than a separate simulation that could drift from the code.
- The kill button unlocks only once the coordinator is paused at the lock point (`barrier="frozen"`), so
  the outcome never depends on how fast someone clicks.
- Each scenario gets a fresh etcd namespace and run directory, so runs never see each other's state.

**Rejected alternatives:**
- **Scripted timelines.** Faster to build and always smooth, but they would show nothing an evaluator
  could not draw on a whiteboard, and they would quietly go stale.
- **Merging `feature/inference-node` to get the scheduler.** It is a teammate's unmerged branch.
  `serving.py` extracts the pinned files with `git show` and runs them unchanged, and screen 7 says so.
- **A new frontend stack.** The page uses Vite + React like the existing dashboard.

**Risks / edge cases found:**
- **The recover deadline.** An 8 s window closed below the floor before training finished on real data.
  It is now 20 s, and the arm step refuses any closure other than `deadline`.
- **System Python has protobuf 5**, which cannot load the generated 6.33 stubs; the README says to use
  the venv.
- **The live overlap number depends on the laptop.** Screen 3 defaults to the recorded T5.3 run and labels
  the live one as this machine's.

## [2026-12-16] Keep every candidate edge in adaptive placement

**Decision:** Index each edge by the owner and provider from the current cost entry.

**Why:** The flow solver can select several pairs. Reading its result requires the forward edge
for each candidate. Reusing the last pair from the cost loop discarded the other edges.

**Rejected alternatives:** Falling back to a fixed ring would ignore timing and wait age when
providers are scarce.

**Risks / edge cases found:** An empty placement can incorrectly halt a healthy round. Tests cover
both a four-site tie and the waiting owner's next turn with one provider.

## [2026-12-01] Proposed: MedWeave serves only models it trains
**Status:** Proposed — needs approval from all four members (`docs/inference/spec-inference-proposal.md`,
item 1). Not in effect.
**Decision:** Inference serves only models trained or fine-tuned through MedWeave. An open-weight model
enters only as a starting point the hospitals fine-tune together. "Any model" means any architecture that
can be trained through MedWeave and cut into Head, Backbone and Tail as its model contract declares.
**Why:** Serving an unchanged external model adds nothing over a hospital running it itself; a release
needs MedWeave training provenance.
**Rejected alternatives:** a general serving layer for any downloaded model.
**Risks / edge cases found:** No fine-tuning path from an open-weight start exists yet. Federated LLM
fine-tuning is usually adapter averaging (LoRA), not U-shaped split learning.

## [2026-12-01] Proposed: split inference as a service
**Status:** Proposed — needs approval from all four members (proposal item 2). Not in effect.
**Decision:** Hospital PCs run the hospital's private Head and Tail (stateless, as many instances as
users). MedWeave runs the shared Backbone as a stateless, multi-version service on AWS. One request is
one image. The image and the prediction stay on the PC; only the cut tensor travels, over mutual TLS.
**Why:** Hospitals need no GPU or cloud account; the split mirrors training, so it only works with
models MedWeave trains; the image and prediction never leave the hospital.
**Rejected alternatives:** whole-model serving at each hospital (no different from downloading a model,
`medweave-distributed-inference-plan.md:11`); running the Backbone on other hospitals' machines
(`medweave-distributed-design.md:256`, breaks per-hospital isolation); hospital-owned cloud cells
(hospitals will not run cloud accounts).
**Risks / edge cases found:** The service is one shared failure domain. A shallow Head sends tensors close
to the image. The cut tensor can be larger than the image (PathMNIST: 25,088 bytes FP32 against 2,352
raw), so a model's cut should sit after downsampling. The inference plan was superseded before it was
approved; ownership of `serving/` is open (D1).

## [2026-12-01] Proposed: no activation noise at inference
**Status:** Proposed — needs approval from all four members, Member 3 first (proposal item 3).
**Decision:** Inference sends clean cut tensors. Activation noise remains a training setting. Confirms
the 2026-11-12 entry that evaluation is clean (`:34-36`); supersedes the noisy offload in
`medweave-distributed-inference-plan.md:42`, `:52`, `:73` and `medweave-distributed-design.md:263`.
**Why:** Noise costs accuracy (σ = 0.25: 3.5 points; σ = 0.5: 5.7 points,
`docs/features/data-and-privacy.md:114-117`), and a model not trained with noise cannot take noisy
inputs. Published inversion attacks still succeed at the noise levels that keep accuracy.
**Rejected alternatives:** raising σ; new privacy algorithms.
**Risks / edge cases found:** Clean tensors are readable by the service operator (see the trust-model
entry). The only finite-value check today is in `privacy/noise.py:37`; the service must check itself.

## [2026-12-01] Proposed: inference trust model and protections
**Status:** Proposed — needs approval from all four members (proposal items 4 and 7).
**Decision:** The MedWeave Backbone service is an honest-but-curious party. It is reached only over
mutual TLS with per-device client certificates whose single DNS name is the hospital's site id; it
checks a deny-list of certificate fingerprints; it stores and logs no tensors; it keeps each
hospital's requests apart and enforces a per-site in-flight cap. It runs on AWS only. A Nitro Enclave
executor (`docs/inference/I7-enclave.md`) later removes MedWeave's operators from the trust base for
CPU Backbones. AWS itself and physical attacks stay trusted.
**Why:** The service must read a tensor to compute on it; transport security alone does not hide it.
AWS is the team's only cloud and offers no confidential GPU.
**Rejected alternatives:** one shared certificate per hospital (one leak exposes every PC); Azure or Google
Cloud confidential VMs (not available to the team); a TEE on another hospital's own hardware.
**Risks / edge cases found:** Extends the 2026-11-29 proposed mutual TLS to inference and needs the
revocation the T3.4 entry lacks (`:621-623`). One CA key can impersonate any hospital, so it must stay
off the service. An L7 load balancer would break certificate identity; use TCP passthrough.

## [2026-12-01] Proposed: release approval in the control store; adoption and rollback are local
**Status:** Proposed — needs approval from all four members (proposal item 5).
**Decision:** A `ReleaseRecord` is a fenced control-store write that proves provenance from existing
records: the Backbone version's digest, and each site's admitted `private_digest`. Revocation is a
second fenced write. A hospital adopts an approved release after its own parity check and can return to
its previous approved release with a local pin, with no control-store write and no quorum, within a
freshness bound (D2). The service loads an approved-digest manifest produced by a sync job and never
connects to etcd.
**Why:** A bad release must be reversible during a control-store outage; reads are linearizable, so a
site without quorum cannot read or write. Supersedes `medweave-distributed-inference-plan.md:56`.
**Rejected alternatives:** rollback as a new fenced revision (needs quorum); the service reading etcd
directly (the etcd channels are insecure, `etcd_store.py:122`).
**Risks / edge cases found:** Revocation cannot reach a partitioned hospital until the freshness bound
expires. A C6 restore must quarantine pins newer than its snapshot.

## [2026-12-01] Scope: one-pass models first; stateful models and scale later
**Status:** Proposed (proposal item 6).
**Decision:** P0 serves one-pass models with one image per request. Stateful and generative models
(LLM, VLM), cross-request batching, load and capacity work, priority classes and multi-AZ come later.
The model contract reserves an `AUTOREGRESSIVE` execution class and serving refuses it.
**Why:** There is no running inference system to measure yet; splitting a generative model costs one
network round trip per token and leaves session state on the service.
**Rejected alternatives:** building five adapters and multi-region serving now.
**Risks / edge cases found:** The contract must be general enough now to avoid a breaking change.

## [2026-12-01] Proposed: inference implementation shape
**Status:** Proposed — implementation detail of the entries above; final text lands with each slice.
**Decision:** New top-level package `serving/` above `coordinator/` (`coordinator` never imports it).
Serving uses read-only `FrozenStage`s from `split_learning.inference`, never `Institution` or
`ComputePeer`. The model contract (`ModelSpec`) lives in `split_learning` as plain data; the registry
binding it to a config and preprocessing lives in `coordinator/engine/models.py`, and the training
manifest's model fields are derived from it so `manifest_id` stays stable. Wire contract
`medweave.backbone_inference.v1` with its own `Tensor`; FLOAT32 only in P0. No deduplication cache: a
request is a pure function and the reply echoes `request_id` and `BackboneRef`. No new runtime
dependency except `boto3` for S3 reads.
**Why:** Keeps training code and the Flower baseline untouched; one contract for both paths; nothing on
the service that could hold one hospital's data for another.
**Rejected alternatives:** extending `split_step.proto` with inference messages (ties serving to the
training wire); reusing `ComputePeer` (holds one version and an optimizer); `safetensors` for bundles
(not needed: `torch.load(weights_only=True)` is the repo's format).
**Risks / edge cases found:** Changing `turn.py` and `manifest.py` while T5.4 is in flight risks merge
conflicts; I2 lands after T5.4.

## [2026-12-03] Inference wait budget: 5 seconds per prediction
**Status:** Proposed (user decision; part of the inference SPEC amendment).
**Decision:** A single-image prediction counts as successful only when the doctor has it within 5
seconds, end to end (Head on the PC, network, Backbone, network, Tail). This is the request deadline
and the success metric: predictions from the served release delivered within 5 s, measured per
hospital. Per-hospital caps are sized from it in I6.
**Why:** Interactive use with headroom for slow hospital networks; sub-second would force capacity and
network work there is no load to justify yet.
**Rejected alternatives:** under 1 second (interactive only on good networks); minutes (lab-report
style, loses the interactive use).
**Risks / edge cases found:** Slow hospital uplinks eat the budget; I6 must report the network share of
the 5 s separately from compute.

## [2026-12-03] Service outage: the hospital queues the request and retries
**Status:** Proposed (user decision; closes open decision D6; replaces "explicit error").
**Decision:** When the Backbone service cannot be reached, the hospital client keeps the request in a
local queue, shows it as pending, and completes it automatically when the service returns. The queue
holds the image reference on the PC, not a cut tensor, so the Head runs at send time with the release
current then. No Backbone weights are ever shipped to the hospital.
**Why:** A network or AWS outage should delay a doctor's work, not lose it; queuing adds no new trust
and keeps the "MedWeave serves what it trains" rule.
**Rejected alternatives:** explicit error after one resend (the doctor must retry by hand); a local
Backbone fallback (ships weights, same as Hugging Face).
**Risks / edge cases found:** A queued request outlives the 5 s budget and is reported as degraded, not
failed. The queue must survive a PC restart and must not leave images outside the hospital's normal
storage.

## [2026-12-03] The service serves only the latest stable release
**Status:** Proposed (user decision; supersedes the local pin and rollback part of the 2026-12-01
entry "release approval in the control store; adoption and rollback are local").
**Decision:** The Backbone service serves one release: the latest stable one, meaning the newest
approved, unrevoked release. Every hospital uses it with its matching Head/Tail from the same release.
Rollback is MedWeave-wide: revoking the latest release makes the previous stable release the latest.
Hospitals no longer pin or roll back on their own.
**Why:** One served version keeps the service simple and makes the loaded set exact; the spec's
"current and previous per hospital" set was unknowable because pins never left the hospital.
**Rejected alternatives:** all approved releases loaded with explicit retire; hospitals reporting their
pins; loading a version on first request (cold starts).
**Risks / edge cases found:** Hospitals cannot swap Head/Tail at the same instant, so the outgoing
release must stay loaded for a bounded handover window during a switch (length to be specified). A bad
release reaches every hospital at once, so the switch needs a check before traffic moves. A hospital
can no longer stay on an older release by itself.

## [2026-12-03] GPU work runs on external providers; AWS runs the gateway
**Status:** Proposed (user decision; supersedes "AWS only" in the 2026-12-01 entries "split inference
as a service" and "inference trust model and protections").
**Decision:** Hospitals connect only to MedWeave's gateway on AWS (mTLS, site identity, admission,
deadlines, routing). Every GPU Backbone runs on a serverless GPU provider such as Modal or fal, behind
the gateway, through the `BackboneExecutor` interface. Swapping a provider never touches a hospital.
**Why:** Always-on GPUs are not affordable; serverless providers scale to zero and start in seconds,
while AWS scale-to-zero GPU cold starts are reported in minutes (AWS documents only "a brief delay").
**Rejected alternatives:** AWS only (SageMaker scale-to-zero, slow cold starts); critical models
warm on AWS with providers only for burst (two GPU estates to run).
**Risks / edge cases found:** The provider holds Backbone weights and sees hospital cut tensors in
memory, so it is a subprocessor: a BAA/DPA is required before any real patient data. Modal's BAA is
Enterprise-only and its security page excludes memory snapshots, its fast-start feature; fal has no
first-party BAA statement found. A Nitro enclave on AWS now covers only the gateway, not the compute,
so I7 needs re-scoping. Data residency depends on the provider's regions.

## [2026-12-03] Criticality is declared per model
**Status:** Proposed (user decision).
**Decision:** Each model's `ModelSpec` declares a criticality class, `CRITICAL` or `ROUTINE`. A
`CRITICAL` model always keeps warm capacity and is never routed to a cold start; a `ROUTINE` model may
scale to zero, and a cold start that overruns the 5 s budget is absorbed by the hospital queue. A
request cannot raise its own class. Completion-time routing across backends comes later; P0 ships the
field and the per-model warm floor.
**Why:** Capacity is planned per model; a per-request flag needs authorization and abuse limits.
**Rejected alternatives:** a per-request urgent flag set by the doctor.
**Risks / edge cases found:** A warm floor on a provider is a standing cost for every critical model.

## [2026-12-03] Known-answer probes: next, not P0
**Status:** Proposed (user decision).
**Decision:** Random known-answer probes (test tensors and expected Backbone outputs in the release
bundle, sent by the hospital client at random times) are deferred to the slice after P0.
**Why:** P0 keeps its current scope; the reply's echoed `BackboneRef` and the release parity check cover
P0's demo.
**Rejected alternatives:** probes in P0.
**Risks / edge cases found:** Until probes land, a provider running the wrong weights is detected only by
accuracy drift, since the echoed digest is the service's own claim.

## [2026-12-03] Inference scope: serve the latest stable checkpoint; training produces it
**Status:** Proposed (user decision).
**Decision:** The inference track takes the latest stable checkpoint and serves it to every node that
asks. Producing that checkpoint is the training track's job: parallel training, merging updates,
deadlocks and race conditions, and supplying a matching Head/Tail for every hospital that will use the
release. Inference does not design or change any of it.
**Why:** Clear ownership between the two teams; the inference side needs only a stable hand-off.
**Rejected alternatives:** inference adding training-side rules (FedBuff-style buffering, per-hospital
Head/Tail refits).
**Risks / edge cases found:** If a release lacks a Head/Tail for some hospital, that hospital cannot be
served; the hand-off must state this requirement to the training team.

## [2026-12-03] Inference build approach: deployed path first, separate from training
**Status:** Proposed (user decision).
**Decision:** The first thing built is the real path: hospital client → gateway on AWS → Backbone
worker on Modal (or the chosen provider) → back. Local loopback runs only in tests, because CI cannot
reach the provider. Inference code stays separate from training: `serving/` imports only the model
architecture and the checkpoint readers from `split_learning`, and changes no training code. The
hand-off is simply "the latest stable checkpoint" (PyTorch `.pt` today; other formats such as ONNX
behind the same loader interface later). Resolves D8: PathCNN v1 runs on the provider in P0.
**Why:** The provider and the AWS gateway are the biggest unknowns; building them first finds problems
early. Training and inference share little beyond the model definition.
**Rejected alternatives:** a same-machine first build with the deployment last; importing training
components such as `Institution` or `ComputePeer`.
**Risks / edge cases found:** Needs AWS and provider access, a budget alert and a teardown inventory
before anything is provisioned. The trained PathMNIST Head/Tail files were never kept (the run used a
temporary folder; only `backbone_best.pt` reached `mlruns/`), so a stand-in checkpoint needs a new run.

## [2026-12-03] Inference spec suite rewritten from scratch
**Status:** Proposed (spec rewrite; the new suite is `docs/inference/00`–`07`, `proposal.md`).
**Decision:** The earlier inference suite (I0–I7 and its proposal) is replaced in full and archived
outside the repository. Earlier inference entries in this log:
- **Still stand:** 2026-12-01 "serves only models it trains", "no activation noise at inference",
  "one-pass models first"; 2026-12-03 "5 s budget", "queue on outage", "criticality per model",
  "probes next", "inference scope", "build approach" (its format line is replaced below).
- **Stand in rule, mechanism replaced:** 2026-12-01 "split inference as a service" (now gateway plus
  provider workers); 2026-12-03 "latest stable release" (now a release tool and an SSM manifest, not
  control-store records); 2026-12-03 "GPU work on providers" (now Modal Servers).
- **Superseded:** 2026-12-01 "inference trust model and protections", "release approval in the control
  store; adoption and rollback are local", "inference implementation shape".
**Why:** Decisions made on 2–3 December changed the design enough that editing the old specs would have
mixed two plans.
**Rejected alternatives:** patching the old suite file by file.
**Risks / edge cases found:** Readers of older notes may meet terms that no longer exist (`FrozenStage`,
`ReleaseRecord`, local pins); the archive is the only place they remain.

## [2026-12-03] Serving artifacts are single-file ONNX; importers are the only bridge to training
**Status:** Proposed; "Head includes preprocessing (uint8 input), Tail includes softmax" narrowed to
PathCNN's adapter by "[2026-12-04] Inference is model-agnostic through adapters".
**Decision:** Every Backbone and plug is served as one ONNX file with its weights embedded, loaded from
bytes after a SHA-256 check, with no custom-op libraries and basic graph optimisation. The Head includes
preprocessing (uint8 input) and the Tail includes softmax. ONNX Runtime runs on PCs (CPU) and workers
(TF32 off on GPU). Training checkpoints in any format are converted by importers, the only code that
imports torch, `split_learning` or `institution_data`. Parity gate: max absolute difference ≤ 1e-3
and 100% top-class agreement on the held-out set.
**Why:** Serving must not depend on training's code. ONNX is self-describing and runs no code on load;
onnxruntime is a 17–28 MB install with Python 3.14 wheels. Measured on the test checkpoint: opset 23
export, 100% top-class agreement on 7,180 images, max difference 5.7e-5.
**Rejected alternatives:** state_dict plus model code (couples serving to training, torch on every PC);
TorchScript (deprecated since PyTorch 2.10); `torch.export` `.pt2` (its loader uses pickle);
AOTInductor and TensorRT plans (native code; tied to one GPU and version).
**Risks / edge cases found:** Export of future transformer Backbones is unproven; flip the Backbone to
safetensors plus serving-owned code if export fails or ONNX Runtime is materially slower on GPU. The
exporter writes weights to separate `.data` files by default; importers must embed them.

## [2026-12-03] Plug files stay at their hospital
**Status:** Proposed.
**Decision:** Importers run in three steps: MedWeave imports the Backbone; each hospital imports its own
Head and Tail and runs parity locally; MedWeave assembles a release from cards (fingerprints) only.
**Why:** Inference privacy without noise depends on the Head being private; published attacks invert
cut tensors when the Head's weights are known.
**Rejected alternatives:** MedWeave holding every hospital's plug files.
**Risks / edge cases found:** Getting new plugs onto PCs is manual in P0 (R5).

## [2026-12-03] What "any model" means for inference
**Status:** Proposed; "fixed or bounded tensor shapes" narrowed to fixed shapes by "[2026-12-04]
Inference wire: check once, send only bytes".
**Decision:** Served models must be one pass per input, with fixed or bounded tensor shapes, a private
Head, and plugs light enough for a CPU PC. Generation token by token, diffusion loops, ragged shapes and
public unmodified first layers as the Head are refused until a new design exists.
**Why:** Research on 2026-12-03: split generation needs a network trip per token and server-side
caches (Petals); hidden states of public LLM layers give back the input exactly (SipIt) and stay
attackable after fine-tuning (BiSR); cut tensors of larger models are 0.3–33 MB per request.
**Rejected alternatives:** "serve any model" without limits.
**Risks / edge cases found:** Medical VLMs and report generation fall outside P0.

## [2026-12-03] Cut contract fields
**Status:** Superseded by "[2026-12-04] Inference wire: check once, send only bytes".
**Decision:** The contract has named tensors on each side, each dim fixed or bounded, an explicit batch
dim of 1, dtypes FLOAT32 (P0), FLOAT16, BFLOAT16 and INT8 reserved, little-endian row-major data, and a
contract id on every request. No session, cache, generation, compression or per-request metadata
fields. Wire package `medweave.inference.v1`; the gateway sends the same messages to workers over HTTPS.
**Why:** Leaves room for masks, several tensors and text-like inputs without a breaking change, while
keeping the service stateless and free of patient metadata.
**Rejected alternatives:** a single unnamed tensor (breaks on the first two-input model); adding session
fields now (makes the service stateful).
**Risks / edge cases found:** Bounded dims leak input length unless padded to the bound or to buckets.

## [2026-12-03] Workers are Modal Servers, one deployment per release
**Status:** Proposed.
**Decision:** Each release's Backbone runs in its own Modal app as a Server (an ordinary HTTP server),
with Modal's proxy authentication plus a MedWeave worker key. `CRITICAL` models keep at least two warm
containers; `ROUTINE` scale to zero. No memory snapshots.
**Why:** Modal's docs state Functions keep inputs and outputs for up to 7 days with no off switch, while
Servers never write payloads to disk. GPU containers can be preempted, so one warm container is not
enough for a critical model. Memory snapshots are outside Modal's BAA.
**Rejected alternatives:** Modal Functions called with `.remote()`; one app holding several releases.
**Risks / edge cases found:** A Server with no warm container answers 503 and does not queue; the
gateway retries within the deadline and the client queue takes the rest. Modal logs are stored in the
US. Singapore is not confirmed as a Modal region.

## [2026-12-03] Gateway P0: one EC2 instance, mTLS in the gateway, a CA only for inference
**Status:** Proposed.
**Decision:** One t4g.small instance with an Elastic IP; mutual TLS ends in the gateway process, which
reads the site id from the certificate's single DNS name and the device id from the certificate hash.
Certificates come from a CA used only for inference. A deny-list in SSM blocks lost devices. Secrets and
the serving manifest are SSM parameters. Several instances later sit behind a TCP pass-through NLB.
**Why:** Keeps identity exactly where it is checked today, at about $16 a month.
**Rejected alternatives:** NLB mTLS (gives targets no certificate data); ALB mTLS (identity in headers
not documented as spoof-proof); API Gateway (no gRPC); reusing training's CA (training certificates
would grant inference access).
**Risks / edge cases found:** One instance is a single point of failure in P0; the client queue absorbs
outages.

## [2026-12-03] Serving manifest and release tool
**Status:** Proposed.
**Decision:** What is served is an SSM parameter (per model: latest release and outgoing release with
its window), written only by `python -m serving.release` through pure transitions (`publish`,
`withdraw`, `expire`) and polled by the gateway every 30 s. `publish` deploys the worker and checks smoke
inputs before the manifest changes.
**Why:** Serving must keep working when training's control store is busy or down, and the parameter's
version history records what was served when.
**Rejected alternatives:** release records in training's control store; a local manifest file on the
gateway host.
**Risks / edge cases found:** Changes take effect within one poll interval, not instantly.

## [2026-12-03] Serving scope is framed as cases of the latent at the cut
**Status:** Proposed (refines "What 'any model' means for inference", same day).
**Decision:** What can be served is decided by what crosses the cut, the latent representation. Eight
cases:
- **P0:** A, one input and one task.
- **Fit the contract, need training support:** B, many Tails on one latent; C, many Heads into one
  latent; D, the latent as an embedding product; E, whole-slide images as one request per tile with
  aggregation on the PC.
- **Later:** F, several inputs per request (named tensors reserved); G, state over time, possible
  without service memory if the PC holds the state.
- **Out:** H, generative models.
**Why:** Plug-and-play across inputs and tasks is a property of the shared latent, not of the model
family. The earlier wording used LLM examples that do not reflect MedWeave's imaging use. Equal shapes
are not enough; plugs must be trained to the same latent, so they ship with their Backbone version.
**Rejected alternatives:** a single list of limits illustrated with LLM figures.
**Risks / edge cases found:** Case D indexes must be rebuilt on each release unless training adopts
backward-compatible representations. Case E multiplies requests per slide by thousands, so batching
and per-slide latency need their own design before it is offered.

## [2026-12-03] Serving cases are organised by how the computation runs, not by latent representation
**Status:** Proposed (replaces the framing in "Serving scope is framed as cases of the latent at the
cut", same day; the eight cases and their statuses are unchanged).
**Decision:** The serving cases are described by what a request needs: one pass or many, how much
travels, whether state carries over. The latent-representation view stays as background only: a Head
and Tail are trained with one Backbone version and ship with it.
**Why:** The latent view explains single predictions (cases A–D) but is counterintuitive for whole
slides, data over time and generation, where the computation pattern decides.
**Rejected alternatives:** organising every case around the latent at the cut.
**Risks / edge cases found:** None new.

## [2026-12-03] Model priority beyond warm capacity
**Status:** Proposed (extends "Criticality is declared per model").
**Decision:** Criticality acts at every point where requests compete, not only at the worker:
- **Gateway:** R of its N threads are reserved for `CRITICAL` models, and each site has a separate
  in-flight cap per class.
- **PC queue:** critical rows are sent first, with faster retries (1 s to 15 s against 5 s to 5 min
  for routine), and an alert if a critical row waits more than 60 s or expires.
- **Status:** the class is reported so the client can order its queue.
- **Source of truth:** the class always comes from the serving manifest; requests carry no priority.
**Why:** With warm capacity alone, a routine burst could fill a hospital's slots and block a critical
request, and the queue would retry critical work behind old routine rows. Workers need no priority,
because each release has its own deployment.
**Rejected alternatives:** a per-request priority field (a request could promote itself); preemption
of running work (not needed for one-pass requests of a few hundred ms).
**Risks / edge cases found:** R and the caps must be sized from measurements (07); too large a reserve
wastes capacity when no critical model is in use.

## [2026-12-04] Inference wire: check once, send only bytes
**Status:** Proposed (supersedes "Cut contract fields", 2026-12-03); built in inference slice 01 on
`feature/inference`.
**Decision:** Everything known before a request is fixed by the release and checked once. Tensor
names, order, number type and shape are checked when `assemble` builds a release, when the client
loads a release's plugs, when the gateway loads the serving manifest and when the worker starts. A
request is `{request_id, release_id, tensors}`, with the tensors as raw bytes in contract order. Per
request, only four things are checked: the release is served, the request id is a UUID, the tensor
count is right, and each byte length is right. Arrays are then read in place without a copy. The PC
checks that the Tail's final output is finite before showing it. The gateway's gRPC receive limit is
set once at start from its configuration, and connections are opened once and reused on both hops.
The contract keeps `FLOAT32` for cut tensors and `UINT8` for a Head's local input; all dims are fixed.
**Why:** Shape, type and names cannot change between requests of one release, so checking them on
every tensor repeats a one-time fact. A SHA-256 per tensor duplicates TLS, which authenticates every
byte on both hops, and an unkeyed hash stops no attacker. Non-finite values cannot harm the worker;
they matter only in what a doctor sees, so they are checked once, at the end. The release id already
fixes the model and the contract, so the `model` and `contract_id` fields were redundant. The removed
checks were not a measured bottleneck at 25 KB per tensor; they were redundant work and code.
**Rejected alternatives:** the previous design, where every receiver ran seven checks on every tensor:
dtype, batch, dims, length, SHA-256, conversion, finiteness. Also rejected: keeping names, types and
shapes on the wire for flexibility, because variable sizes can come later as an optional shape field,
an additive protobuf change. And rejected: reserving FLOAT16, BFLOAT16, INT8 and bounded dims now,
because P0 uses none of them.
**Risks / edge cases found:** Variable-size inputs, such as text, need that additive change before they
can be served. A release whose request exceeds the gateway's receive limit is refused at manifest load
until the limit is raised and the gateway restarted. A hospital's plug copy must now include
`release.json`, so the client can confirm the release and its contract once.

## [2026-12-04] Serving types are pydantic models
**Status:** Accepted for `serving/` (inference lead); the dependency is listed in proposal PI8.
**Decision:** Every type in `serving/` is a pydantic model on one base, `ContractModel`. The base is
frozen, forbids unknown fields and is strict, so nothing is silently converted. JSON goes through
`model_dump_json` / `model_validate_json`. Invalid input raises pydantic's `ValidationError`, which
`serving.contract` re-exports. No dataclasses in `serving/`. Content ids still come from canonical JSON
written by `fingerprint.py`. `pydantic==2.14.3` is pinned in `requirements.txt`.
**Why:** The inference lead's choice. It also replaces a hand-written JSON converter and error type with
the standard library for validated models: field constraints are declared, not coded, and errors name
the exact location.
**Rejected alternatives:** frozen dataclasses with a hand-written JSON layer (the first build of slice
01, replaced the same day); pydantic in its default lax mode (it would accept "23" for an int and turn
lists into tuples silently).
**Risks / edge cases found:**
- Pydantic adds about 0.1–0.3 s to process start on hospital PCs.
- It is not on the per-request path: requests travel as protobuf.
- `model_copy(update=...)` skips validation, so changed copies must be built through the constructor.
- Ids must not use pydantic's own JSON output, whose key order follows field order.

## [2026-12-04] Inference slice 01 cut to plain definitions
**Status:** Accepted (inference lead); replaces the first two builds of slice 01 from the same day.
**Decision:** Slice 01 holds only definitions: tensor specs, cards, the serving manifest, content ids,
the proto, and three wire helpers. Validation is structural only: a batch of 1, positive dims, float32
cut tensors, unique names, `previous` with `previous_until`, and unique models and releases.
Rules that need several cards together move to the slice that applies them:
- plugs fitting their release, one Head and one Tail per site, and the release id check go to
  `assemble` (02) and to client load (03);
- the parity report goes to 02;
- worker URL and request id rules go to 03.

Renamed:
- `ContractModel` → `FrozenModel`
- `fingerprint.py` → `ids.py`
- `PlugCard(role, outer, labels)` → `HeadCard(input_spec)` and `TailCard(output_spec, class_names)`
- `dims` → `shape`
- `outgoing` → `previous`
- `encode` / `decode` / `check_lengths` → `to_bytes` / `from_bytes`
- `new_request` / `reply_for` → `make_request` / `make_reply`
- proto `ServedRelease` → `ReleaseStatus`

Validators are named `validate_<field>`.
**Why:** The first builds put later slices' rules inside types, kept enums with one member and helpers
nothing used, and used names that read like sentences. Slice 01 was meant to be simple definitions.
**Rejected alternatives:** keeping the self-validating release manifest. It hid release-building rules
inside a type, and those rules are the job of `assemble`.
**Risks / edge cases found:** A `ReleaseManifest` can now hold a wrong `release_id`, so every loader
must recompute it once with `release_id(...)` (02, 03). The 2026-12-04 pydantic entry names
`ContractModel` and `fingerprint.py`; read them as `FrozenModel` and `ids.py`.

## [2026-12-04] One generated wire file; inference has its own code map
**Status:** Accepted (inference lead).
**Decision:** Only `serving/wire/inference_pb2.py` is generated and committed. The `.pyi` type-hint
file is dropped. The gRPC stub file is generated in slice 03, the first slice that uses it. Inference
code is documented in `docs/inference/CODEBASE.md`, modelled on the SCALA code map: big picture, repo
map, review path, file tables, who writes what, terms, tasks, tests and a verified table.
`docs/CODEBASE.md` keeps one row pointing there, and `serving/README.md` is a pointer.
**Why:** Three unreadable generated files for one small `.proto` were noise. The shared one-row-per-
package table did not explain the inference code well enough to review it days later.
**Rejected alternatives:** not committing generated code. The code would not import until someone ran
the generator, and training commits its own generated files. Also rejected: rewriting the whole shared
`docs/CODEBASE.md` now, because other members own most of it.
**Risks / edge cases found:** Every inference change must update `docs/inference/CODEBASE.md` in the
same change, including the review path and the verified table.

## [2026-12-04] Inference is model-agnostic through adapters
**Status:** Accepted (inference lead).
**Decision:**
- **Pipeline and adapters.** Importing is one pipeline for every model: export to single-file ONNX,
  parity, cards, `assemble`. Each model family supplies one adapter. The adapter builds the parts with
  training's code, declares what its plugs take in and give out, and supplies parity samples. The
  adapter name is training's `RunManifest.adapter` (`path_cnn_v1-group`).
- **Complete plugs.** A Head takes the input as the hospital's app has it, and a Tail returns the final
  answer. Preprocessing and softmax are PathCNN's choices, not rules.
- **Cards.** `HeadCard` and `TailCard` have a `name` and a list of inputs or outputs, and `TailCard`
  has optional `labels` per output. `DType` gains `INT64` for a Head's own inputs, such as token ids. A
  site has at least one Head and one Tail.
- **Parity.** The gate checks values on every cut tensor and Tail output, and the top label only where
  an output has labels.
- **Placement.** `assemble` moves to `serving/release/`, because it needs no torch. The client's
  `classify` becomes `predict` with named inputs and outputs.
- **Model settings.** The hand-written architecture note is dropped. The model name and criticality
  are flags of `import-backbone` and `assemble`, and worker hardware is a release-tool setting.

**Why:** The previous plan assumed one image in and class probabilities out, and one Head and one Tail
per site. That held in four places:
- `TailCard.class_names` and single `input_spec` / `output_spec`;
- softmax and ÷255 written as rules (L6);
- a top-class-only parity gate;
- `classify()` returning a class.

This contradicted serving cases B (several Tails, e.g. a risk score), C (Heads for other input types,
e.g. text) and D (embeddings), which the overview lists as in scope. The note also copied training's
config by hand.

**Rejected alternatives:**
- A generic `Stage` interface over runtimes. There is one runtime. A second format would add a
  `format` field to cards when the logged ONNX flip trigger fires.
- Reading training's `MODEL_CONFIG` from `coordinator`. Serving never imports `coordinator`, so the
  PathCNN adapter calls `path_cnn_v1_config(norm="group")` from `split_learning`.
- A free-form metadata dictionary on cards. It is not checked.

**Risks / edge cases found:**
- Training's run manifest names the adapter but not its split point (`head_stages`). If training
  changes the split under the same name, weight loading fails with a shape error, not silently. Ask
  training to version the adapter name when the split changes.
- Text Heads need inputs padded to a fixed length (L16).

## [2026-12-04] Inference slice 02 built: ONNX files, importers, assemble
**Status:** Accepted (inference lead).
**Decision:**
- **Separate weight files.** `OnnxModel.load` reads each file with `onnx` and refuses any tensor that
  points to a separate data file, before onnxruntime sees it. So `onnx` is a runtime dependency of
  `serving/artifacts`, not only of the importers.
- **CPU only.** `OnnxModel.load` runs on CPU only. The CUDA option, with TF32 off, comes with the first
  GPU worker.
- **Backbone checkpoint for parity.** `import-plugs` takes the Backbone checkpoint as well as
  `backbone.onnx`, because parity compares the whole torch chain with the whole ONNX chain.
- **Pass rule.** `ParityReport.passed` is computed from the report's own numbers against the fixed
  1e-3 gate. The report does not store a pass flag or a tolerance.
- **Export bytes.** The exporter's bytes are taken from its in-memory model, which already holds the
  weights.

**Why:**
- On 2026-12-04, onnxruntime 1.32.0 loaded a model given as bytes whose weights were in a separate
  file, reading that file from the working directory. The earlier claim that loading from bytes blocks
  external files was wrong.
- There is no GPU worker to test CUDA on.
- A report that carried its own tolerance or pass flag could not be trusted by `assemble`.

**Rejected alternatives:**
- Setting onnxruntime's external-initializer folder to an empty directory. It is a workaround, not a
  check.
- Running parity only part by part. That misses errors that build up along the chain.

**Risks / edge cases found:**
- A part larger than 2 GB cannot be one ONNX file. This is added to the flip trigger for the
  Backbone format.
- Parity cannot catch a preprocessing mistake, because both chains share the wrapped Head. A test
  compares the PathCNN Head with training's `to_model_inputs` directly.
- The local venv has grpcio 1.85.1 against the 1.85.4 pin. This fails
  `test_stubs_import_and_run_on_the_pinned_runtime`, and predates this slice.

**Evidence:** test checkpoint → release `9de0908b64a4`. Four sites × 7,180 test images: 100% same top
label; largest difference 6.4e-5 (Backbone output, inst-3); about 12 s per site on CPU.

## [2026-12-05] Serving runs parts through several runtimes, not ONNX only
**Status:** Accepted (inference lead). Supersedes the ONNX-only rule of "Serving artifacts are single-file
ONNX; importers are the only bridge to training" (2026-12-03), and the full-chain plug check of
"[2026-12-04] Inference slice 02 built".
**Decision:** Every served part names its file format on its card. Serving loads a part through one
runner interface with one runner class per runtime. Importers export each part to the format chosen at
import time. Four runtimes:
- ONNX Runtime (built).
- PyTorch: a `torch.export` file. Its SHA-256 is checked against the card before torch opens it.
- TensorRT engine: built by TensorRT from the part's ONNX export; runs with TensorRT alone.
- Torch-TensorRT: a `torch.export` file in which TensorRT runs the operations it supports and PyTorch
  runs the rest.
All four are tested on an NVIDIA L4 (2026-12-05, below); on machines without an NVIDIA GPU the
TensorRT variants of the tests skip.
**Parity is split by who can run what:**
- MedWeave checks the Backbone file against PyTorch when it imports the Backbone, on the machine that
  will serve it (for TensorRT, the worker's GPU type). MedWeave holds no hospital Head, so the inputs
  are fixed random cut tensors; the check covers values, not labels.
- Each hospital checks its Heads and Tails as served, with the PyTorch Backbone in both chains.
- The Backbone card records the SHA-256 of the Backbone checkpoint, and `import-plugs` refuses any
  other Backbone checkpoint, so every hospital checks against the Backbone the release was made from.
- The full served chain is checked at publish (06) and acceptance (07).
**Why:** The inference lead needs to serve models that run on TensorRT or PyTorch, not only models that
export to ONNX. The 2026-12-03 entry named a flip trigger, but the code had no seam for a second format.
**Rejected alternatives:** ONNX only, with a later flip of the Backbone: every new format would then
change the cards, the importers and parity at once. Keeping the full-chain hospital check for
CPU-capable Backbones and splitting only for TensorRT: two parity rules to maintain. Pinning `tensorrt`,
`cuda-python` and `torch-tensorrt` in `requirements.txt`: they do not install on macOS; they are pinned
in the GPU worker image (03). Safetensors plus model code for the PyTorch format: workers and PCs would
need training's packages.
**Risks / edge cases found:**
- torch 2.15 loads a `torch.export` `.pt2` file with pickle (`torch.load(weights_only=False)` and
  `pickle.loads` in `torch/export/pt2_archive/_package.py:893–980`), so opening one can run code.
- A TensorRT engine is tied to one GPU type and one TensorRT version. It cannot be built or tested on
  the development Mac (no CUDA).
- A hospital cannot run a GPU-only Backbone, so `import-plugs` cannot check the full served chain
  when the Backbone is TensorRT.

- The SHA-256 check moved from the ONNX loader into `load_runner`, so it runs before any runtime (and
  before pickle) reads a file. Runner modules are imported only when their format is loaded; a fresh
  process loading an ONNX part imports no torch (tested).
- A `torch.export` file keeps inputs and outputs by position, so its runner checks number types and
  shapes in order and takes names from the specs.
- Found while building: parity differences on uint8 outputs wrapped around (5 − 3 read as 254); they
  are now taken in float64.
- Found by mutation testing: a test that drifts every part at once cannot show that the Head and Tail
  checks run their own files; the test now drifts one part at a time. With only the Backbone drifted,
  the Backbone check fails and the plug check passes, as the split intends.

**Evidence (2026-12-05):** the test checkpoint through the three commands, 4 sites × 7,180 test images,
100% same top label in both CPU formats. ONNX release `74b86bcac8d2`: Backbone check 3.3e-6, largest plug
difference 6.4e-5. `torch.export` release `857253d61564`: 0 everywhere. Locally 94 serving tests pass
and the 6 GPU variants skip; breaking each of 15 rules made a test fail.

**GPU test run (2026-12-05):** with the inference lead's go-ahead, one-off ephemeral Modal apps ran the
serving tests on an NVIDIA L4 (TensorRT 11.4.0.106, Torch-TensorRT 2.15.0, torch 2.15.0 with CUDA 13.2).
Only code and synthetic data were sent; nothing stayed deployed. 98 passed, 2 skipped. An untrained
PathCNN matched PyTorch within 6e-6 in every format, 100% same top label. Findings:
- TensorRT takes a uint8 input only straight into a cast. PathCNN's Head reordered the image before
  casting and was refused; it now casts first, which gives the same values.
- TensorRT keeps one logger per process; the runner and the exporter now share one.
- The code, written against TensorRT 10's interface, ran unchanged on 11.4.
- The local Modal client on the development Mac was disconnected mid-run three times, which cancels an
  attached run; detached runs that print their report to Modal's logs completed.

## [2026-12-16] Recover the Observatory scheduler by commit

**Decision:** Fetch the exact scheduler revision when a checkout lacks it.
**Why:** The source branch can disappear after integration. The demonstration measures one
specific scheduler revision.
**Rejected alternatives:** Reading the current scheduler would silently change the workload.
**Risks / edge cases found:** A shallow checkout may lack the object even after a merge.
The missing-object test checks the full commit ID in the recovery command.

## [2026-12-16] Run G3 on a fresh stage, with checks on each host

**Decision:** The four-region run used a new `full-4r` stage, `g3-1216`, created from this
repository's OpenTofu code. The operator drove every step through SSM Run Command
(`experiments/distributed/aws_run/`). Each hospital checked its own same-work parity and test
accuracy on its own host. The Windows watchdog now passes `TF_VAR_alert_email` under its exact
name.
**Why:** The instances from 12 Dec were in use by another member's inference benchmarks. A fresh,
isolated stage ensures every resource is from one plan and can be destroyed with that plan. Doing the
parity and evaluation on each host means private weights and data never leave their hospital: only
fingerprints, accuracy and the Backbone update are returned. On Windows, `os.environ` uppercases
names, so OpenTofu never saw `TF_VAR_ALERT_EMAIL` as the variable and the watchdog refused to arm.
**Rejected alternatives:** Reusing the 12 Dec hosts would have interrupted benchmarks and mixed
the two efforts. Downloading private checkpoints to the operator for comparison breaks isolation.
SSH would require keys and open ports; SSM needs neither.
**Risks / edge cases found:**
- SSM `AWS-RunShellScript` runs `/bin/sh` (dash). Scripts run under bash from a temporary file.
- Assignments carry `base_version` as a string. The reference reads the parent Backbone as the
  hospital does (`int(...)`).
- Checkpoints record their optimizer. The evaluation builds the institution with the run's
  optimizer (AdamW), not the default SGD.
- The learning-rate schedule advances once per *task*, not once per round. In a synchronous
  round, the four owners train at different rates. The rates depend on the round count:
  - 1 round: 0.001, 0.001, 0.00075, 0.00025;
  - 5 rounds: 0.001, 0.001, 0.000993, 0.000973.

  Round 1 of `g3-parity` and round 1 of `g3-train` therefore published different v1s from the
  same genesis. Same-work parity is unaffected because the reference uses each assignment's own
  rate. Whether a synchronous round should share one rate is a proposal for the team. It is not
  changed here.
- PowerShell 5.1 splits `-var-file=path.json` at the dot. Run OpenTofu from bash.

## [2026-12-17] G1 on every hospital link of a four-region stage

**Decision:** G1's data-path smoke (aws-readiness §4, E1–E9) runs on all 12 ordered hospital pairs of a
new `full-4r` stage (`g1-links`), not on the single Mumbai–Singapore pair of `smoke-2r`:
- two disjoint pairs per slot, so no host is owner and provider at once;
- a 60-batch `remote_turn` per pair;
- TCP connects to the witness's etcd peer port;
- the two-region publication refusal (E7) on each hospital.
G0 is confirmed by the team. G2 is closed: its exit criteria are met (WORKLOG D6, C5, C6).
**Why:** The gate asks for a passing two-region smoke and all ten regional paths measured. Only ICMP was
measured on the ten paths. One pair would leave five hospital links without bytes, step latency or
channel setup. The four-region stage, install and runbook are already proven (D6), and every extra pair
costs seconds of compute.
**Rejected alternatives:**
- `smoke-2r`: one link only, and its runbook is not exercised.
- Reusing the 12 Dec instances: they belong to the inference benchmarks.
- Running pairs concurrently on shared hosts: owner and provider work would contend for four vCPUs and
  distort the step latency.
**Risks / edge cases found:**
- The owner's own partition `manifest.json` lives under `data/`. Isolation flags only a shard (`.npz`)
  named for another hospital, and any data file opened by the provider.
- `remote_turn` recorded the revision with `git`, which the archive-based hosts may lack. It now
  records an empty revision instead of failing; the run records its revision in `prepared.json`.
- E7 reads both buckets' locations before the count check. A refusal therefore shows that two real
  regions were reached and still could not publish.
- The Compose harness and coordinator death with voter loss are outside G2's exit criteria. They stay
  as later hardening.

## [2026-12-17] A web console behind a Mumbai load balancer, read-only first

**Decision:** The console (`console/`) runs on the existing Mumbai hospital host, behind an internet-facing
ALB in two new public subnets of the existing Mumbai VPC (`infra/tofu/console/`). Phase 1:
- login by one shared password (scrypt) and a signed `HttpOnly`, `Secure`, `SameSite=Strict` cookie;
- a fleet view: each site agent's `Clock` and `Describe`, and etcd's leader, epoch and published version;
- start and stop of one coordinator run, only on the deployment's leader candidate.
The console calls agents through `ReadOnlySite`, which exposes `describe` and `clock` only.
The ALB admits only `allowed_cidrs` (required, no default, never `0.0.0.0/0`), serves HTTPS with a
self-signed certificate imported into ACM (no domain), and carries browser traffic only. `expires_at` tags
it for the teardown inventory.
**Why:** The console needs a stable public address and TLS; an ALB gives both and health checks. The
host already holds a hospital certificate, so it can read every agent without a new identity (a new
identity needs a spec change, SPEC §3.5). Read-only wrapping stops that certificate being used for
leader-only training calls.
**Rejected alternatives:**
- L7 balancer in front of the hospital mTLS ports: breaks certificate identity (2026-12-01 trust model).
- A separate console instance: more cost; added only if the console disturbs timings on the host.
- Console starting training on other hosts through SSM: changes an existing IAM role, so it needs the
  project owner's approval; left to phase 2.
- CloudFront and S3 only: cannot control anything.
**Risks / edge cases found:**
- `coordinator_main` runs only on `deployment.leader`; the `g3` runs use `inst-3` (Tokyo). A Mumbai
  console can start a run only if the deployment names `inst-1`; otherwise the button is disabled with
  the reason.
- Runs started here have no clock calibration (the AWS run script starts `mw-calibrate` first), so they
  are demonstrations, not paper measurements.
- The existing host's security group already admits `0.0.0.0/0` on the agent, split-step, etcd peer and SSH
  ports and all traffic; the hosts have no public address, which is what keeps them unreachable. The
  console's own ingress rule on that group is therefore redundant today and becomes necessary only if the
  group is tightened. Not changed here.
- The four hospital hosts were found running on 2026-12-17 (started 04:38Z by someone else); they
  bill by the hour. The console does not start or stop hosts.

## [2026-12-17] Batch inference in the control plane: one request per image, metrics from the kept rows
**Status:** Accepted (inference lead, 2026-12-17); built on `ui/control-plane-theme` off `feature/inference-node`
`f1563f7`, not committed.
**Decision:** A batch job runs each image as its own request in the job's class (or a fixed 20/30/50 urgent,
routine, batch mix), up to 16 in flight, on the machine acting as the hospital PC, and keeps one row per image.
Metrics are computed from the rows: answered, refused, unanswered, failed and skipped counts; images per second;
latency percentiles overall and per asked class; served-by counts; predicted-class counts; answers below 50%
confidence; image bytes kept and tensor bytes of answered images; and, with true labels, accuracy, balanced
accuracy, precision and recall per class and the confusion matrix (rows are the true class), over answered,
labelled images only. Inputs: the PathMNIST test set with its labels, uploaded images with an optional
`file,label` CSV, or an `.npz`; at most 1,000 images. Jobs live in memory (the newest 8 are kept) and can be
cancelled between images. A CSV row counts only when its first cell names an uploaded file.
**Why:** the wire carries one image per request (batch dimension 1), so a batch is many requests; server-side
grouping of simultaneous requests already exists per release (`--max-batch`). Keeping every row lets the page
show what went wrong, not only averages, and the labelled metrics catch a release that serves the wrong
accuracy, which parity alone cannot.
**Rejected alternatives:** a multi-image request on the wire (changes the cut contract and every node and
worker); reusing the burst benchmark (it cycles 32 built-in images and keeps no predictions); guessing that a
first CSV row with an unknown label is a header (it silently dropped a bad label; found by a test).
**Risks / edge cases found:** uploaded images go from the browser to the Mumbai EC2 that acts as the hospital
PC, so the upload path is for public or test data only. Tensor bytes count answered images only; a refused
request also carried its tensor to the node. Jobs are lost when the control plane restarts. Not yet run on the
AWS cluster: checked on this laptop against a local node and worker with release `b6d5790d7a44`.

## [2026-12-17] The control plane uses the Fenon look
**Status:** Accepted (inference lead, 2026-12-17); built on `ui/control-plane-theme`, not committed.
**Decision:** The control-plane page uses the look of the Fenon review pages: white paper, ink `#090a09`, stone
greys, orange `#d14300` as the one accent (the data path and highlights), green only for healthy, red only for
faults, square corners, Funnel Display headings, Inter text, Fira Code labels. The header shows the MedWeave logo
beside the title "MedWeave"; the "MW" mark and "4-Country Control Plane" are removed. Components and behaviour are
unchanged.
**Why:** the inference lead's chosen style for MedWeave material, so the page and the explainer read as one.
**Rejected alternatives:** the earlier green design-note theme (tried first, replaced at the lead's request);
keeping the dark neon theme.
**Risks / edge cases found:** fonts load from Google Fonts, so an offline demo falls back to system fonts.

## [2026-12-17] The dashboard header uses the MedWeave logo

The header pairs the MedWeave title with four woven jade loops around a medical cross. The loops represent the four hospitals collaborating while keeping patient data at each site. Vite bundles the transparent PNG with the dashboard so it can load from the local server. The adjacent title supplies the accessible name.

## [2026-12-17] The control plane dashboard goes on the internet only behind a login gate

**Decision:** The control plane dashboard (`control_plane.app`, inference team) is served through
`console.gate.Gate`, an ASGI middleware that denies every HTTP route and the `/ws` stream without a signed
session cookie. Open: `/api/healthz`, `/healthz`, `/gate/login|logout|session`. Entry point
`python -m console.dashboard` on port 8095; the ALB module's default port and health path now match.
The dashboard's files are not changed; integration is the merge `68a9ec7` from `demo/newui-batch-infer`.
**Why:** The dashboard has no authentication and allows every CORS origin, while its routes power EC2
hosts on or off (`/api/ec2/power`), run shell commands (SSM), issue client certificates
(`/api/security/issue`), edit the deny-list and inject faults. On a public ALB that is control of the
account's hosts and of inference-client identity for anyone who finds the address. Default deny at the
edge fails closed for routes added later.
**Rejected alternatives:**
- Editing `control_plane/app.py` to add auth: it is the inference team's file and a second source of truth.
- ALB OIDC (Cognito): needs an identity provider and a domain.
- IP allow-list alone: one leaked or shared address would still expose every route.
- Basic auth: browsers cache it and cannot log out.
**Risks / edge cases found:**
- One shared password: no per-person audit. A per-user login is a later step.
- The dashboard's own risky routes have no confirmation step; the gate only decides who may call them.
- It needs `control-plane-access.yaml` applied to the Mumbai instance role (existing IAM, not applied).
- The page build (`control_plane/web/dist`) is outside the source archive and must be copied to the host.
- The branch's code hard-codes instance ids, private IPs and bucket names in a public repository.
- Not run live here: tests drive the real app with its AWS operations patched to raise.

## [2026-12-17] The Observatory page is rebuilt as one typed app that replaces the session dashboard

**Decision:** `observatory/web` is rewritten in TypeScript (Vite 6, React 19, strict mode) as one page with
six areas: Overview, Training, Inference, Resilience, Experiments, Evidence. It absorbs the eight
Observatory screens and the session dashboard (`dashboard/frontend`); the dashboard's API is mounted under
`/session` on the Observatory backend. three.js draws the globe and the split model; charts are hand-drawn
SVG; routing is the URL hash; state is small stores read with `useSyncExternalStore`. The guided demo is
a replay driven by one timer that each view reads as a 0–1 progress value.
**Why:** two pages told overlapping halves of the story with different looks and no shared vocabulary for
where a number came from. A typed client catches backend shape drift at build time, and one origin removes
the second port and its CORS setting.
**Rejected alternatives:**
- Next.js: server rendering adds nothing to a page served by the FastAPI backend from static files.
- A chart library: none gave the clock-uncertainty Gantt or the strands view, and the table-plus-CSV rule
  applies to every chart anyway.
- Globe libraries (globe.gl and similar): heavier than the few three.js objects used here, and harder to
  give honest arc semantics.
- Keeping `dashboard/frontend` as a second page: its features now live in Training › Session.
**Risks / edge cases found:**
- The three.js and coastline chunks are about 1 MB before compression; they load only with the globe and
  model views.
- `dashboard/frontend` still exists and still runs alone; removing it is for its owners to decide.

## [2026-12-17] Every Observatory panel names its source, and live labels follow the connection

**Decision:** Each panel carries one of: live on this machine, lab offline, recorded on AWS, recorded
locally, simulation, explanation, not measured. A panel is labelled live only while `/api/state` answers.
The session view shows the coordinator database or, on request, a simulation named as one; it never
switches by itself. Inference shows measured timings and the ground-truth label, never a prediction,
because the page is not connected to the inference deployment. Faults and the recover scenario run only
from their own buttons, never from the guided demo.
**Why:** the page is used to argue claims in a viva and in the paper. A number whose origin is unclear
weakens every number next to it.
**Rejected alternatives:**
- Silent fallback to simulation when the backend is down: it looks like a working system that is not there.
- A plausible fixed prediction for the inference demo: invented output.
- One "recorded" label for AWS and local runs: the C2 failover was measured on one machine, and saying AWS
  would overstate it.
**Risks / edge cases found:**
- The end-to-end suite found the cluster, faults, recover, publish and session-evidence headers still
  claiming live data with the backend down; fixed in `adbc427`, now covered by a test.
- Figures in prose are derived from the bundle. Two hard-coded ones (103.6 s, 66.7 s) disagreed with it
  by rounding and were replaced.

## [2026-12-17] The Observatory reads AWS results from a sanitized evidence bundle

**Decision:** `python -m observatory.evidence_bundle --ref <git ref>` reads the evidence tables from a Git
ref (default `docs/ieee-paper`) and writes `web/src/records/recorded.json` with the fields the page needs,
plus nine PathMNIST test tiles in `web/public/samples/`. The page imports the bundle at build time and
never reaches AWS.
**Why:** the spec forbids cloud access and credentials in the browser, and the evidence already exists
in the paper's tables, tied to a commit.
**Rejected alternatives:**
- Reading `evidences/` at runtime through the backend: the page would then depend on a branch being checked
  out next to it.
- Copying the CSVs whole: the page would ship columns it does not use, and sanitizing would be spread
  over every view instead of one script.
**Risks / edge cases found:**
- The root `.gitignore` ignores every `data/` folder, so the bundle lives in `src/records/`, not
  `src/data/`.
- The bundle is a snapshot: newer evidence needs a regeneration commit.

## [2026-12-18] The Observatory reads the live AWS deployment, server-side and read-only

**Decision:** `python -m observatory --cloud` starts a background poller (`observatory/cloud.py`) that every
15 s runs one SSM shell command per host: `systemctl is-active` for the `medweave-*` units, and etcd status
and member list through the local voter's JSON gateway with curl. Mumbai also lists the `/medweave/` keys
for epoch, coordinator lease and latest version. `GET /api/cloud` returns that snapshot; the page shows it
under Resilience › AWS. This replaces the 2026-12-17 rule that the page never reaches AWS, at the owner's
explicit request; the rest of that rule holds: no credentials in the browser, no writes.
**Why:** the owner asked to wire the AWS SSM credentials to the site so it shows the deployment as it runs.
**Rejected alternatives:**
- Calling each voter's client port 2379 from one host: it is not reachable across regions (peer port 2380 is).
- `etcdctl` on every host: only Mumbai has it; curl is everywhere.
- Hosting the backend on AWS: needs new resources (load balancer, security groups), which need their own approval.
- Start/stop buttons: spending and destructive actions stay outside the page.
**Risks / edge cases found:**
- boto errors carry ARNs with the account id; `scrub()` removes 12-digit ids, instance ids and IPv4 before
  an error reaches the page. `poll()` never forwards instance ids or private IPs.
- The gateway returns uint64 ids as strings while etcdctl returns numbers; the parser compares them as strings.
- A host whose command exits non-zero looked unreachable; each script ends with `true` so the parsed sections decide.
- Predictions (added the same day, at the owner's request): `POST /api/cloud/infer` sends one of the nine
  bundled test tiles through Mumbai's control plane. Only those tiles can be sent, never browser bytes, and
  the JSON body travels base64-encoded so no image byte meets the shell. The page shows the prediction next
  to the ground truth and the class the gateway reports serving, which can differ from the one asked.

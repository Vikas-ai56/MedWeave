# Distributed training work log

Newest entry last. Each entry: what was done, commits, tests run and their result, measurements,
anything surprising, and the next step.

## 2026-11-29 — Setup

**Done**
- Read the training plan, geo-distributed design, laptop plan and the `integration/demo` code.
  Findings that shape the work:
  - The owner saves Head/Tail (`client_app.py`) before the coordinator commits the Backbone
    (`session._exchange`), so a failed turn leaves the owner one pass ahead (C1).
  - Duplicate messages reach `PendingBatch.put` and raise `ProtocolError`; there is no retry,
    dedup, mutual TLS or connection reuse. `RelayClient` opens a new TLS connection per message.
  - `reassign_peer` is tested but never called. Batch positions are `(round-1)·n`
    (`institution_data/batches.py`), so a restarted session replays round 1.
  - `session.Grid` is still typed with Flower messages; `FakeGrid` already drives the real
    handlers without Flower and is the model for an in-memory control store.
  - `grpcio` already comes in through `flwr`, so a gRPC data plane only adds `grpcio-tools` for
    code generation.
- Cut `feature/distributed-training` from `integration/demo` (`32f061e`), upstream unset so it
  cannot push to the shared branch by accident.
- Tracked the four plan documents. The laptop plan was exported with every newline doubled and
  Markdown escaped; restored it and renamed it `phase4-laptop-plan.md`.
- Added this log, `PROGRESS.md` and the index.

**Commits:** `0ba0e03` docs(distributed): track geo-distributed design and phase 4 plans; plus the
commit adding these files.

**Tests:** none yet on this branch (T0.3).

**Next:** T0.3 baseline.

## 2026-11-29 — Baseline and C1 reproduction

**Done**
- Installed the pinned runtime into `venv/` (torch 2.15.0 was already there; added flwr 1.43.0,
  mlflow 3.18.0, fastapi, uvicorn, pytest, ruff, scikit-learn). grpcio 1.85.4 arrives with flwr.
- Full suite: 304 passed, 2 errors in 65 s. Both errors are the HTTPS relay tests: the fixture runs
  `make_certs.sh` directly (`WinError 193`); under Git Bash `-subj /CN=…` is rewritten as a path,
  and even with `MSYS_NO_PATHCONV=1` the script fails at a later step. Environment gap, deferred to T3.4.
- `run_local.sh` is zsh-only and the Docker engine was not running, so the multi-process Flower smoke
  run is still owed. The in-process four-institution session test passes.
- Wrote `baseline.md` (revision, data MD5, settings, environment, known behaviour).
- Added `test_uncommitted_turn_leaves_the_owner_checkpoint_unchanged` as a strict xfail. With
  `--runxfail` it fails exactly on `inst-1.pt` existing while the Backbone is still v0, so it
  reproduces C1 and nothing else.
- The local commit-msg hook rejected a 73-character subject; shortened it.

**Commits:** `0d9db9a` test(coordinator): reproduce owner checkpoint saved before commit; plus the
commit adding `baseline.md`.

**Tests:** full suite as above; `test_session.py -k "uncommitted or missing_reply"` → 1 passed, 1 xfailed.

**Next:** T0.5 SPEC proposal and DECISIONS entries, then T1.1 handler extraction.

## 2026-11-29 — Phase 4 spec proposal (T0.5)

**Done**
- Drafted `spec-phase4-proposal.md` for team review: the eight places where the current SPEC,
  global rules and an earlier decision conflict with phase 4; proposed decisions P1–P4; proposed
  SPEC text (a §1.7 note, a new Phase 4 section, cross-references); a nine-item approval table for
  Members 1–4; pending evidence.
- Added four DECISIONS entries marked **Proposed**: etcd coordination, direct gRPC training
  traffic (reverses the 2026-11-13 mutual-TLS rejection), Flower as the unchanged baseline, AWS
  regions with a metadata-only witness.
- `SPEC.md` and `global_rules.md` are deliberately unchanged until all four members approve.
- The multi-process Flower smoke run stays listed as pending.

**Found while drafting:** the proposal also has to cover §2.4 ("Training is sequential"), §2.1
("not coordinator-free"), and module ownership, since the extraction changes Member 1's
`coordinator/`. Added as approval items 6 and 8.

**Tests:** none (documentation only).

**Next:** review of the draft, then T1.1.

## 2026-11-29 — Flower-free institution handlers (T1.1)

**Done**
- Started on the go-ahead before team review of T0.5; T0.5 stays proposed.
- New `coordinator/engine/`:
  - `turn.py`: `TurnAssignment`, `RunSettings` (`from_mapping` reads the hyphenated run-config keys),
    `EvaluationRequest`, `MODEL_CONFIG`, `DEFAULT_LEARNING_RATE`.
  - `handlers.py`: `compute_as_peer`, `train_as_owner`, `evaluate_held_out`, plus `Site` (institution
    id, state dir, data dir) and `OwnerReport`.
- `client_app.py` is now thin wrappers: read `Context` and the environment, build the relay client,
  call the engine, convert to records. `protocol.TurnInfo` subclasses `TurnAssignment` and only adds
  `to_record` / `from_record`, so `session.py`, `server_app.py` and the tests are untouched.
- Kept the order of side effects: owner checkpoint saved straight after its batches (C1 still
  reproduces), shard opened lazily inside `run_owner_turn`, identity checks with the same messages.
- Docs: DECISIONS entry, CODEBASE row for `coordinator/engine/`, coordinator README layout,
  coordinator guide (Member 3's hook point is now `train_as_owner()`), one comment in
  `experiments/noise_comparison.py`.

**Found:** importing `coordinator.flower_app.roles` does not load Flower (empty package `__init__`), so
the engine can reuse it; a subprocess test asserts `flwr` never enters `sys.modules`, and the same check
on `protocol.py` exits 1, so the guard works. Python's `write_text` on Windows wrote CRLF; normalised.

**Tests**
- `tests/unit/engine`: 7 passed (turn over an in-process relay, no checkpoint on a failed owner turn,
  identity checks, evaluation, settings parsing, no-Flower import).
- Four-hospital session and related: `test_session.py -k "four_institutions or uncommitted or meant_for
  or without_its_data or learning_rate"` → 5 passed, 1 xfailed. `--runxfail` on the C1 test still fails
  on `inst-1.pt` existing.
- Full suite: 311 passed, 1 xfailed, 2 errors (the same Windows-only HTTPS relay fixtures as baseline).
- `ruff check` clean on the changed files; 7 remaining findings in untouched coordinator files were
  there at the base (8 before, the old `client_app.py` import order is now fixed).

**Next:** T1.2 canonical state fingerprint. Member 1 to review the `coordinator/` change.

## 2026-11-29 — Canonical state fingerprint (T1.2)

**Done**
- Read the checkpoint formats first. Backbone: `{version, state_dict}`. Institution: `{institution_id,
  optimizer, head, tail, head_optimizer, tail_optimizer}`. Optimizer state is torch's `state_dict()`:
  per-parameter state keyed by integer position, plus `param_groups` with settings and an ordered
  `params` list. AdamW holds `step` (0-d float32), `exp_avg`, `exp_avg_sq`; settings are floats, bools,
  `None` and a `betas` tuple.
- `coordinator/engine/fingerprint.py`: `fingerprint(value)` (SHA-256, canonical type-tagged and
  length-prefixed encoding; mapping keys sorted, sequence order kept, tensors as dtype + shape + raw
  bytes, exact float bits, unknown types refused) and `training_fingerprint(parts)` with per-part
  digests and `differing_parts`. State readers: `institution_state`, `institution_checkpoint_state`,
  `backbone_checkpoint_state`, `compute_peer_state` (Backbone + its optimizer, for mid-turn checks).
- `split_learning.checkpoint.institution_state` now builds the institution checkpoint dict; the saver
  and the fingerprint share it so they cannot drift. Saved bytes are unchanged.
- DECISIONS entry with the encoding rules and their limits; CODEBASE row updated.

**Found:** reversing an optimizer group's `params` keeps `params == [0, 1, …]` in the state dict but
moves the per-parameter state to other indices, so the order is still visible to the hash. Two
independent CPU training runs from the same seeds give identical fingerprints, so exact equality is a
usable oracle on one host.

**Tests**
- `tests/unit/engine/test_fingerprint.py`: 18 passed. Covers institution and Backbone save/load round
  trips (file and reloaded object match the live state), two fresh processes with `PYTHONHASHSEED` 1 and
  2, and eight independent changes (Backbone weight, Backbone optimizer moment, Head weight, Tail weight,
  Head moment, Tail step count, learning rate, parameter order), each changing only its own part. It
  also covers encoding rules and a pinned digest.
- Regression: `tests/unit/split_learning` 115 passed; `test_session.py -k "four_institutions or
  uncommitted"` 1 passed, 1 xfailed; full suite 329 passed, 1 xfailed, 2 errors (Windows-only HTTPS
  relay fixtures, as at baseline). `ruff check` clean on changed files.

**Next:** T1.3 run manifest, assignment and contribution types.

## 2026-11-29 — Run manifest, assignment and contribution records (T1.3)

**Done**
- Followed the training plan §3.2 field lists. `coordinator/engine/manifest.py`:
  - `RunManifest`: run id, adapter and version, dataset and partition ids, Backbone tensor specs, boundary
    activation spec, serialization version, checkpoint schema, sharing and aggregation policy,
    participants, `RunSettings`, model seed. `manifest_id` is its fingerprint.
  - `Assignment`: run, manifest id, task, attempt, round, owner, provider, base version, lease epoch,
    work budget, sampler cursor, learning rate. `as_turn()` gives the existing `TurnAssignment`, so the
    T1.1 handlers can run it unchanged.
  - `Contribution`: assignment plus shared and private digests and work counts; `content_digest`.
  - `Delivery`: contribution, sender, fresh `delivery_id` per send.
  - `relate()`: `DISTINCT` / `REDELIVERY` / `CONFLICT`, decided by contribution id and content digest only.
  - `to_dict` / `from_dict`: JSON-safe, tagged `format: 1`, exact field names required.
- Reused engine pieces: `fingerprint` for `manifest_id` and `content_digest`, `RunSettings` inside the
  manifest, `TurnAssignment` as the handler bridge.
- DECISIONS entry on the identity rule; CODEBASE row updated. `shared_interfaces.md` left unchanged until
  T0.5 is approved (noted in PROGRESS).

**Found:** the plan allows local compute, so `provider_id == owner_id` must be valid. A conflicting claim
on the same `run/task/attempt` with different assignment terms (other provider or epoch) is caught by
the content digest because it covers the assignment, not only the update digests.

**Tests**
- `tests/unit/engine/test_manifest.py`: 24 passed. Identity: resend after a lost ack (same id, new
  delivery id, `REDELIVERY`); four owners on one base, reassigned attempt, second task for the same owner
  and base, same names in another run (all `DISTINCT`); changed update or changed assignment terms under
  one id (`CONFLICT`); equal delivery ids do not merge distinct contributions. Serialization: JSON round
  trips of delivery (both ids and digest kept), manifest (address kept), assignment, contribution;
  wrong format, unknown and missing fields refused. Validation and the `as_turn` bridge.
- Engine: 49 passed. `test_session.py -k "four_institutions or uncommitted"`: 1 passed, 1 xfailed.
  Full suite: 353 passed, 1 xfailed, 2 errors (Windows-only HTTPS relay fixtures, as at baseline).
  `ruff check` clean.

**Next:** T1.4 durable per-owner sampler cursor.

## 2026-11-29 — Per-owner sampler cursor (T1.4)

**Done**
- Read `institution_data/batches.py` and its callers (`coordinator/engine/handlers.turn_batches`, which
  the Flower owner turn uses, and `experiments/noise_comparison.py`). The stream was already
  position-based: `TurnBatchSampler(first_batch, n)`; `training_loader` only computed `(r-1)·n`.
- Defined the cursor: index of the next full batch in the owner's stream (batches of the run's batch
  size; one shard and seed). Added `training_loader_at(..., cursor, n)` and `round_cursor(r, n)`;
  `training_loader` delegates. Exported both from `institution_data`.
- Propagation: `TurnAssignment.sampler_cursor` (optional) and `first_batch`; `Assignment.as_turn()`
  passes its cursor; `turn_batches` reads from `first_batch`; `TurnInfo` omits the field when unset, so
  Flower messages keep their eight keys. `Contribution.next_cursor = cursor + steps`.
- Docs: DECISIONS (cursor; finding below), data-and-privacy batches paragraph, CODEBASE rows. PROGRESS
  adds T1.6.

**Regression references, captured before changing code**
- Sampler indices for 10 samples, batch 3, seed 7, two batches per turn, rounds 1–3 (crossing two epoch
  boundaries), pinned in `test_sampler_cursor.py`.
- SHA-256 over every batch the Flower owner turn trains on (`turn_batches`, augmentation on) for four
  owners × rounds 1–3 × budgets 2 and 3: `c159b6a488720c8dbb05bbc170742de0b6d89284345fbf2c31b21ed3a802446e`
  at HEAD and identical after the change.

**Found:** two identical in-process four-hospital sessions give different training fingerprints, so the
session-level fingerprint could not serve as the before/after check. A single engine turn is
reproducible with a fixed global seed; multi-turn sessions are not, even with one torch thread. Cause:
Tail `Dropout(0.2)` uses the global generator, and `seeded()` uses `fork_rng`, which saves and restores
process-wide state, so concurrent owner and peer threads interleave. Logged as T1.6 (DECISIONS entry).
Split equivalence holds for batch order; augmentation is seeded per round, so it does not survive a
split within a round (documented, left as is to keep the baseline's pixels).

**Tests**
- `tests/unit/institution_data/test_sampler_cursor.py` (16) and `tests/unit/engine/test_cursor_propagation.py`
  (6): pinned round schedule; cursor `(r-1)·n` equals the round loader for 9 (round, n) pairs; budgets
  (2,5), (5,2), (1,1,5), (4,3) equal one uninterrupted turn across epoch boundaries; replay from a saved
  cursor; range checks; Flower batches unchanged with an explicit round cursor (augmentation on); two
  assignments chained by `next_cursor` equal one assignment across two epoch boundaries; Flower record
  carries the cursor only when assigned.
- Engine tests with the institution_data cursor tests: 72 passed. `test_session.py` +
  `tests/unit/institution_data`: 52 passed, 1 xfailed; the four-hospital session test passed and C1 still
  xfails. Full suite: 375 passed, 1 xfailed, 2 errors (Windows-only HTTPS relay fixtures, as at baseline).
  `ruff check` clean.

**Next:** T1.5 staged institution checkpoints, then T1.6 deterministic RNG per role.

## 2026-11-29 — Windows HTTPS relay test fixtures (T0.6)

**Done**
- Cause of the two errors since the baseline: the `certs` fixture executed `make_certs.sh` directly
  (`WinError 193`: Windows cannot run a script), and under Git Bash the script failed twice more:
  `-subj "/CN=…"` was rewritten as a Windows path, and `-extfile <(printf …)` became `/dev/fd/63`, which
  the native Windows openssl cannot open.
- `make_certs.sh`: exports `MSYS_NO_PATHCONV=1` and `MSYS2_ARG_CONV_EXCL='*'` (no effect outside MSYS) and
  writes the extensions to a temporary `server.ext` that it removes. Same certificates as before: CA with
  key identifiers, server certificate for `DNS:localhost, IP:127.0.0.1`, `openssl verify` OK.
- Fixture runs the script with bash explicitly. On Windows it uses the bash that ships with Git for
  Windows, found next to `git`: from PowerShell `shutil.which("bash")` returns `System32\bash.exe`
  (WSL), which cannot see these paths. Elsewhere it uses `bash` from PATH.
- Certificate validation stays on: without the deployment CA the client fails with
  `CERTIFICATE_VERIFY_FAILED`; plain HTTP to the TLS port is reset; with the CA the round trip succeeds.

**Tests**
- Both HTTPS relay tests pass from Git Bash and from PowerShell.
- This commit's exact tree, checked out in a separate worktree: full suite 377 passed, 1 xfailed (the
  C1 reproduction), 0 errors. `ruff check` clean on `test_relay.py`.

**Next:** commit T1.5 on a green suite.

## 2026-11-29 — Staged institution checkpoints (T1.5)

**Done**
- Read the commit path: `CheckpointManager.commit` is a compare-and-swap on the latest version and wrote
  only `{version, state_dict}`; the owner replied before the commit and never learned the outcome. No
  evidence existed for an owner to settle anything after a restart.
- Evidence: a commit now records `{contribution_id, owner_id, created_by}` inside `backbone_v{N}.pt`
  (`split_learning.checkpoint.read_backbone_commit`, `CheckpointManager.commit_record`). An update from
  version B can only become B + 1, so `v(B+1)` decides: names it → committed, names other work → aborted,
  absent → unknown (a timeout alone stays unknown).
- `coordinator/engine/staging.py`: `InstitutionCheckpoints` (`stage`, `settle`, `recover`,
  `committed_from`), `Outcome`, `ManagerOutcomes`. Atomic writes; promotion refuses versions not newer than
  the committed checkpoint; repeated settlement is a no-op.
- `train_as_owner` stages under `TurnAssignment.staging_id` (assignment `run/task/attempt`, or
  `baseline/<owner>-r<round>-v<base>/1` for Flower turns). New `settle_contribution` and
  `pending_contributions` handlers.
- Flower: `query.settle` (`settle_pending`) and `query.pending` (`report_pending`) ClientApp handlers. The
  session records the contribution with each commit, settles the owner after the commit and stops if that
  fails, and at session start reconciles every institution's staged contributions, each against its own
  base + 1. Augmentation, sampling and training are unchanged.
- Docs: DECISIONS entry, coordinator README and guide, CODEBASE rows. PROGRESS: T1.6 has two separate exit
  checks (repeated sessions identical; split assignment reproduces augmented batches).

**Recovery invariant checked before committing:** can a later Backbone version commit while an earlier
owner still needs settlement? Within one `run_session`, no: a failed settlement stops the session (the
lost-settlement test now schedules two turns and asserts `latest_version == 1`). But `run_turn` alone can
commit v2 while v1's owner is unsettled, and the first version of this change only re-settled the *latest*
commit at session start, skipping an absent owner, so older committed work could be left unpromoted.
Replaced that with reconciliation of every staged contribution by its own base + 1. Regression
`test_restart_settles_each_staged_checkpoint_against_its_own_next_version`: inst-2 stages from v0 (peer
reply lost), inst-1 wins v0 → v1 but its settlement fails, inst-3 commits v2 anyway, inst-2 stages again
from v2; a restarted coordinator (new `CheckpointManager` on the same store) promotes inst-1 at v1
(fingerprint equal to its staged state) although v2 is latest, discards inst-2's superseded attempt, keeps
inst-2's v2 attempt pending, and a second reconciliation changes nothing. With a latest-version rule
instead of base + 1 the test fails (inst-1 not promoted).

**Crash windows the tests cover** (simulated with exceptions and file copies, not process kills)
- Owner fails mid-batches: nothing staged, committed untouched.
- Owner staged, update never committed (peer reply lost): first turn and later turn; outcome unknown → kept;
  superseded by other work → discarded.
- Commit done, settlement never delivered: restart promotes, twice is a no-op (session and engine level),
  also when later versions committed in between.
- Crash while staging (replace fails): no pending, committed intact, temporary file cleaned on recovery.
- Crash during promotion before the committed file is replaced: old checkpoint intact, recovery promotes.
- Crash after the replace, before the pending file is removed: recovery reports already promoted.
- Reassignment: aborted attempt discarded, committed attempt promoted; a late attempt staged after a newer
  promotion, and a wrong or older committed claim, are refused (superseded).
- Coordinator restart: outcomes read from a fresh `CheckpointManager` on the same directory.

**Not covered:** real process kills and power loss (no `fsync`); a crash inside `CheckpointManager.commit`
itself (its own atomic replace, unchanged); the multi-process Flower path (smoke run still pending);
concurrent commits from one base (later policies); a lost reply *after* the owner promoted is covered only
at engine level (repeat settle), because the fake grid cannot drop a single message type.

**Mutation checks:** disabling the version guard fails the late-reply test; disabling the already-promoted
check fails three recovery tests; deciding outcomes by the latest version fails the two-owner restart test.
All reverted.

**Tests (final tree)**
- `tests/unit/engine/test_staging.py`: 15 passed. `tests/unit/coordinator/test_session.py`: 18 passed.
- Full suite: 397 passed, 0 failed, 0 errors, 0 xfailed (the former C1 xfail is a regular test now; the
  HTTPS relay tests pass since `4865463`).
- `ruff check` on every changed and new Python file: one finding, `BLE001` in `tests/unit/coordinator/fake_grid.py`,
  present at HEAD (the fake grid's deliberate catch-all that mimics Flower error replies). An unrelated
  import re-sort that `ruff --fix` made in `roles.py` was reverted.

**Next:** T1.6 deterministic RNG per role. Multi-process Flower smoke run still pending.

## 2026-11-29 — CI workflow (T0.7)

**Done**
- Read the Dockerfile and dependency files first: the image is `python:3.14-slim` with `openssl`, installs
  `torch==2.15.0` from the CPU-only index and then `requirements.txt`; tests add `pytest` and, for the
  experiment tests, `scikit-learn` (`experiments/requirements.txt`). `httpx` (for FastAPI's TestClient)
  and `matplotlib` arrive with `flwr` and `mlflow`. Tests run as `python -m pytest` from the repository
  root (no pytest config; `-m` puts the root on `sys.path`).
- `.github/workflows/ci.yml`: on pull requests into `integration/demo` and `main` and pushes to
  `feature/distributed-training`; `permissions: contents: read`; checkout without a persisted token; no
  secrets or cloud credentials. Test pins match the local venv (`pytest==9.2.0`, `scikit-learn==1.9.1`).
  - `Linux full suite`: ubuntu-latest, Python 3.14, CPU torch, `python -m pytest tests -q`, 30-minute
    timeout.
  - `Windows coordinator`: windows-latest, Python 3.13, PowerShell, `python -m pytest tests/unit/coordinator
    -q --junitxml=coordinator-junit.xml`, 25-minute timeout. The JUnit flag only adds a report; selection
    and exit status are unchanged.
- `.github/scripts/require_passed.py`: fails unless each named test is in the report without `skipped`,
  `failure` or `error`. pytest exits 0 for skips and xfails, so the Windows job runs it for both HTTPS
  relay tests after the test step.
- Exit status: GitHub's bash runs steps with `-e -o pipefail` and its pwsh wrapper exits with
  `$LASTEXITCODE`; no step pipes pytest, uses `continue-on-error`, or swallows a failure. The Windows install
  step checks `$LASTEXITCODE` between its two pip calls.

**Checks that ran locally**
- Workflow structure (PyYAML, no network): triggers, branches, read-only permissions, job names, runners,
  Python versions, timeouts, exact test commands, CPU torch index, pinned `actions/checkout@v5` and
  `actions/setup-python@v6`, no secrets or AWS references, no failure-swallowing: 0 problems.
- Step scripts: `bash -n` on the Linux steps; the PowerShell parser on the Windows steps: no errors.
- Windows job commands from PowerShell with the Python 3.13 venv: coordinator tests 95 passed (exit 0);
  checker confirms both HTTPS tests passed (exit 0).
- Checker rejects real pytest reports in which one HTTPS test is skipped, xfailed, failing or missing (exit
  1 each); in the skip, xfail and missing cases pytest itself exits 0.
- Linux job's test command on Windows / Python 3.13 as a stand-in: 397 passed (exit 0).
- Every direct pin has a Linux CPython 3.14 x86_64 wheel (`torch-2.15.0+cpu-cp314`, `numpy`, `scikit-learn`
  compiled; the rest pure Python). A full cross-platform dry-run resolve is not possible from Windows: pip
  evaluates `sys_platform` markers against the host and asks for `pywin32`.
- `ruff check` clean on `require_passed.py`.

**Still needs a hosted runner:** the Linux job end to end (Ubuntu, Python 3.14, transitive dependency
resolution, the full suite there); the Windows job on `windows-latest` (Git for Windows' bash and openssl as
installed on the image, pip cache); action-level validation (actionlint was not run: downloading its
binary was not permitted here). The first hosted run happens after an authorized push.

**Separate:** the multi-process Flower smoke (`run_local.sh --run-config "num-rounds=1"`) is tracked as T0.8
and is not part of CI until the one-round command is reproducible.

## 2026-11-29 — Randomness policy batch-v2 (T1.6)

**Reference before the change:** `0ce3783`, full suite 397 passed, 0 errors, 0 xfailed locally (Windows,
Python 3.13.7); recorded in `baseline.md`. CI (`9c9b053`) is committed but has not run on a hosted runner.

**Done**
- Pinned the legacy Flower batch digest `c159b6a4…802446e` as a test first (it was only a T1.4 probe) and
  confirmed it passes on the unchanged code.
- `coordinator/engine/randomness.py`: policies `round-v1` (legacy) and `batch-v2`, `batch_generator(purpose,
  run seed, owner, position)`, `augment_by_position`. `RunSettings.randomness` (run config
  `randomness-policy`, default `round-v1`, validated), so the manifest and its id record the policy; the
  Flower `pyproject.toml` declares `round-v1` explicitly.
- `turn_batches`: under `batch-v2` each batch is augmented with the generator of its absolute position;
  under `round-v1` the legacy per-turn stream is unchanged. `owner_batches` sets the Institution's dropout
  generator for each batch just before it is trained (`batch-v2` only).
- `split_learning`: the Tail's `nn.Dropout` became `Dropout`, which takes an optional generator (unset it
  is `nn.Dropout`; checkpoint keys unchanged); `Institution.use_dropout_generator`; `seeded()` holds a
  process-wide lock around `fork_rng` + `manual_seed`.
- Docs: DECISIONS entry, coordinator guide and README settings, CODEBASE row, baseline reference.

**Exit check 1 (repeated sessions):** three full four-hospital, two-round sessions under `batch-v2`, each in
its own state directory with its own coordinator store, give identical T1.2 training fingerprints over the
final Backbone and every institution's Head, Tail and both optimizers (each Tail optimizer at step 4).
Contrast: two `round-v1` sessions differ. Five consecutive fresh-process runs of these tests passed.

**Exit check 2 (split assignments):** the actual augmented tensors of one uninterrupted assignment (cursor 1,
5 batches, spanning epochs 0–2) equal those of the unequal splits (1, 4), (3, 2) and (2, 1, 2), each piece a
separate assignment with its own round number; checked that the tensors really are augmented. Replay from a
saved cursor after unrelated work, and a retry under another round number, give the same tensors. Under
`round-v1` the same split does not reproduce (the reason for the new policy). Labels and batch order are
the same under both policies. Dropout masks under `batch-v2` follow the position: equal for split and
uninterrupted work, a different mask per batch.

**Isolation:** building ComputePeers and Institutions and drawing from the process-wide generator in two
other threads does not change a `batch-v2` owner's augmented batches or dropout outputs. Eight threads
constructing models at once build identical models.

**Mutation checks (all reverted):** no per-batch dropout generator → the dropout, isolation and repeated-
session tests fail; per-round augmentation under `batch-v2` → all split, replay and retry tests fail;
construction lock removed → the concurrent-construction test fails in 5 of 5 runs.

**Tests**
- `tests/unit/engine/test_randomness.py`: 13 passed; two new session tests passed.
- Full suite: 412 passed, 0 errors, 0 xfailed. `ruff check` on changed files: one finding, `RUF007` on the
  Tail's `zip(widths, widths[1:])`, present at HEAD.

**Verified in-process only; waits for the multi-process Flower smoke (T0.8):** that SuperNodes in separate
processes receive `randomness-policy` through `flwr run --run-config`, that repeated real Flower runs reach
identical fingerprints over the HTTPS relay, and that the policy appears in the tracked run parameters.
Separate processes no longer share a process-wide generator, so the in-process thread race does not apply
there, but end-to-end equality is not yet shown. Cross-platform bit-equality (Windows vs the Linux CI job)
is not claimed.

**Next:** T2.1 sequential vs same-base synchronous averaging experiment.

## 2026-11-29 — Sequential vs same-base Backbone averaging (T2.1)

**Acceptance criterion, flagged first:** the governing training plan (§D, "First concurrent mode") gives
no numeric threshold: "Compare equal work and per-site validation quality against sequential and in-process
controls." The only number is laptop-plan D5, "within 2 points of sequential at equal epochs", also in the
T0.5 proposal (not approved). Applied provisionally as: mean over seeds of the paired difference in macro
per-site validation accuracy ≥ -2.0 points; worst-site and per-seed results reported alongside.

**Setup** (`experiments/distributed/sync_backbone_avg.py`, at `523a251` plus this change)
- Data: `pathmnist.npz` MD5 `a8b06965200029087d5bd730944a56c1`, provisioned to `.medweave_local/t21-data`
  for partition seeds 0, 1, 2 (`python -m institution_data prepare --data-dir .medweave_local/t21-data
  --seed S`), 22,499 training samples per hospital, validation split 10,004 samples.
- Recipe (Flower `pyproject.toml`): 4 hospitals, 3 rounds, 351 batches per turn (one epoch), batch size
  64, AdamW lr 1e-3 with weight decay 1e-4, cosine schedule with 5% warm-up over the 12 turns, augmentation
  with jitter 0.2, activation noise std 0.15, `randomness-policy = batch-v2` set explicitly in both arms (the
  Flower default stays `round-v1`).
- Seed s sets model initialisation (`SplitModelConfig.seed`), partition, sample order, batch-v2
  augmentation and dropout (partition seed) and noise (noise seed). Seeds 0, 1, 2.
- Sequential arm: ring turns, each from the previous turn's Backbone (12 versions). Averaging arm: every
  owner in round r starts from the same base; new Backbone = base + sum_i w_i (theta_i - base), w_i = samples
  share (0.25 each), sorted owner order, float64 accumulation (3 versions). Per-owner LR is the production
  schedule's value for that owner's turn, the same in both arms. Backbone optimizer: a fresh AdamW per turn
  in both arms, discarded afterwards; no server optimizer. Private Head, Tail and their optimizers stay with
  each owner in both arms and are never averaged.
- Commands: preflight `python -m experiments.distributed.sync_backbone_avg --data-dir
  .medweave_local/t21-data --seeds 0 1 2 --preflight` (2 rounds x 3 batches, pairing only; 44 s), then the
  full run without `--preflight` (9 min 32 s, 16 torch threads, owners one after another).

**Noise check before the full run:** the noise is `randn(shape, generator)` with one generator per (noise
seed, owner, round), so a draw depends only on the generator state and the batch shape. Both arms give each
owner one turn per round over the same positions, so the layout already matches. Verified by recording the
generator state before every draw: identical in both arms for every seed (preflight and full run). No
noise-off control needed; production noise unchanged.

**Pairing checks (all three seeds, full run):** identical starting fingerprints (Backbone and every
Head/Tail), shard hashes, digests of the exact augmented input tensors per owner and position, noise
generator states, per-owner learning rates, optimizer steps (1,053 per Head and Tail = 3 x 351) and examples
(67,392 per owner). Averaging arm: every owner started each round from the same Backbone, weights 0.25 each,
no private state changed outside its owner's turn and averaging touched the Backbone only.

**Results** (final validation accuracy after round 3; difference = averaging - sequential, points)

| Seed | Hospital | Sequential | Averaging | Difference |
|---|---|---|---|---|
| 0 | inst-1 | 78.55 | 70.03 | -8.52 |
| 0 | inst-2 | 79.45 | 72.15 | -7.30 |
| 0 | inst-3 | 80.92 | 72.55 | -8.37 |
| 0 | inst-4 | 81.00 | 71.02 | -9.98 |
| 1 | inst-1 | 80.21 | 68.67 | -11.54 |
| 1 | inst-2 | 80.35 | 66.73 | -13.61 |
| 1 | inst-3 | 81.49 | 70.34 | -11.15 |
| 1 | inst-4 | 81.03 | 67.84 | -13.18 |
| 2 | inst-1 | 81.83 | 72.03 | -9.80 |
| 2 | inst-2 | 81.38 | 74.03 | -7.35 |
| 2 | inst-3 | 82.58 | 73.86 | -8.72 |
| 2 | inst-4 | 82.38 | 72.69 | -9.69 |

Macro per seed: 79.98 → 71.44 (-8.54), 80.77 → 68.40 (-12.37), 82.04 → 73.15 (-8.89). Worst site per seed:
-9.98, -13.61, -9.80. Mean paired macro difference -9.93 points, stdev 2.12, range -12.37 to -8.54. Per-round
macro (sequential / averaging): seed 0 65.39/50.94, 73.04/67.25, 79.98/71.44; seed 1 67.68/52.98,
76.33/66.05, 80.77/68.40; seed 2 71.36/47.85, 77.09/69.93, 82.04/73.15. Raw records:
`experiments/results/sync_backbone_avg/seed{0,1,2}_{sequential,averaging}.json`, `summary.json`.

**Conclusion:** fails the provisional 2-point gate on every seed and every hospital; the gap is large
against its spread. The governing criterion is open, so this is reported, not decided: recommended for T0.5
item 6 is sequential training as the phase 4 mode plus the concurrency demonstration. No wall-clock speedup
is reported: the averaging arm did not execute owners concurrently.

**Tests:** `tests/unit/experiments/test_sync_backbone_avg.py` 7 passed (averaging rule, pairing, private
state, determinism, mismatch detection, summary). Engine + harness 90 passed. Full suite 419 passed. `ruff
check` clean on the new files.

**Still pending:** T0.8 multi-process Flower smoke; first hosted CI run (needs an authorized push).

**Next:** T3.1 Protobuf split-step contract and pinned stubs.

## 2026-11-29 — Split-step wire contract and pinned stubs (T3.1)

**Done**
- `protos/coordinator/transport/split_step.proto`, package `medweave.splitstep.v1`: service `SplitStep`
  with `Forward` and `Backward` (`StepRequest -> StepReply`), `AttemptRef`, `StepKind`, `Tensor` (`shape`,
  `DType.FLOAT32`, `Codec.RAW_LE`, `data`, `data_sha256`). It starts from the relay exchange in
  `coordinator/flower_app/roles.py`: `activations -> backbone_output` becomes Forward, `gradient ->
  input_gradient` becomes Backward, and `done` is dropped (the work budget ends the attempt).
- Identity: key `(run_id, task_id, attempt, sequence, kind)`. The first three come from the T1.3
  `Assignment` and join to its contribution id. `sequence` is the 0-based batch index within the attempt.
  `base_version` is checked, not identity. `delivery` counts resends. Full rules, retry table and status
  codes for T3.2/T3.3: `protos/README.md`.
- `coordinator/transport/contract.py`: `attempt_ref`, `step_request`, `resend`, `step_reply`,
  `operation_key`, `encode_tensor` / `decode_tensor` (float32 only; length and digest checked).
- Generated `split_step_pb2.py`, `.pyi`, `split_step_pb2_grpc.py`. The generator is pinned in
  `protos/requirements.txt`. One command regenerates, from the repository root:
  `python -m grpc_tools.protoc -Iprotos --python_out=. --pyi_out=. --grpc_python_out=. protos/coordinator/transport/split_step.proto`.
- `requirements.txt` pins `grpcio==1.85.4` and `protobuf==6.33.6`, the versions flwr already installed.
  The CI Linux job installs `protos/requirements.txt`. `ruff.toml` excludes the three generated files
  and otherwise keeps the default rules.
- Docs: `shared_interfaces.md` §12 (proposed), CODEBASE rows, `coordinator/README.md`, DECISIONS.

**Found**
- From 1.82 on, grpcio-tools generates for protobuf 7, and flwr 1.43 requires protobuf < 7.
  - 1.82.1 to 1.85.4 require protobuf ≥ 7.35.1.
  - 1.82.0 declares ≥ 6.33.5 but emits gencode 7.35.0 (checked in an isolated install). It is yanked
    on PyPI for that reason.
  - Code from 1.85.4 would fail its runtime version check. The pin is 1.81.2, the newest release that
    generates for protobuf 6 (gencode 6.33.5, grpc gencode 1.81.2).
- Each cut tensor at batch 64 is 1,605,632 bytes (`[64, 32, 14, 14]` and `[64, 128, 7, 7]`). That is below
  gRPC's 4 MiB default, so no limit override is needed for `path_cnn_v1`.
- Wheels exist for the CI targets: grpcio 1.85.4 and grpcio-tools 1.81.2 for cp314 manylinux and cp313
  win_amd64; protobuf 6.33.6 is a pure-Python wheel. `pip install -r requirements.txt --dry-run` installs
  nothing new in the venv.
- The system `python` (3.13.7) has protobuf 5.29.5 and grpcio 1.76.0, below the pins, so the stubs
  import only in `venv/` or after `pip install -r requirements.txt`. All runs above used `venv/`.

**Tests**
- `tests/unit/transport/test_split_step_contract.py`, 12 passed:
  - the stubs import on the pinned runtime, the service has the expected methods, and a stub builds on a
    channel;
  - regeneration with the pinned generator gives the committed files byte for byte. Checked against a
    hand-edited stub: the test failed (`split_step_pb2_grpc.py is stale`), then passed after regenerating;
  - forward and backward requests and replies round-trip through protobuf encoding with identity, base
    version, delivery, shape, dtype, codec, digest and values intact;
  - a resend has the same key and bytes; a backward for the same batch, a reassigned attempt and another
    owner on the same base all have different keys;
  - the digest covers exactly the little-endian data bytes (a one-bit flip is refused, a reshape is not
    covered); malformed steps and tensors are refused;
  - a production batch fits the default message limit.
- Full suite: 431 passed. `ruff check` is clean on `coordinator/transport`, `protos` and the test.

**Still pending:** T0.8 multi-process Flower smoke; first hosted CI run (needs an authorized push).

**Next:** T3.2 peer server with checks, dedup cache and acknowledged frontier.

## 2026-11-29 — Split-step peer server (T3.2)

**Done**
- **`coordinator/transport/server.py`:**
  - `SplitStepPeer` serves one open attempt with a `ComputePeer` that is already loaded.
  - Checks run in order, all before any tensor is built: request (kind = method, attempt, sequence,
    delivery ≥ 1), then attempt (open attempt, base version, not failed, sequence < budget), then
    tensor (FLOAT32, RAW_LE, manifest shape at the batch size, size limit, exact byte length, digest).
  - Only after those checks does `decide` run, the deduplication rule written by the user (learning
    mode). Positions go F0 B0 F1 B1 …: run at the frontier; `FAILED_PRECONDITION` ahead of it; behind
    it, the signature is compared first (`ALREADY_EXISTS`), then reply eviction (`FAILED_PRECONDITION`),
    then the stored bytes are returned.
  - `StepSignature` is the operation key, base version, shape, dtype, codec and digest; `delivery` is
    left out.
  - `Frontier(completed, acknowledged, cached)`; acknowledged replies are evicted down to `cache_size`
    (default 2), and signatures are kept for the attempt.
  - One lock covers the checks and the compute step.
  - `SplitStepService` wraps it in the generated servicer, and `start_server` gives a local port with
    no TLS (T3.4).
- **Manifest:** `RunManifest.boundary` becomes `head_boundary` + `backbone_boundary`;
  `StepSchema.from_manifest` reads both and the batch size.
- **Docs:** retry, frontier and lifetime rules in `protos/README.md`, `shared_interfaces.md` §12,
  CODEBASE, `coordinator/README.md`, DECISIONS.

**Found**
- The manifest described only the Head-output cut, but the provider also receives Backbone-output
  gradients, so it now records both (no manifest had been stored).
- **Mutation check:** with `decide` replaced by "always run" (a throwaway pytest plugin, not
  committed), the lost-Backward regression fails. `ComputePeer` refuses the second Backward but fails
  the attempt with `INTERNAL` ("no forward pass is pending"). The simultaneous-copies test fails too,
  with `['forward', 'forward']`. So it is the deduplication that turns a lost reply into a successful
  resend.

**Tests** (`venv/`)
- `tests/unit/transport/test_peer_server.py`, 75 passed. Each behaviour runs on `SplitStepPeer.handle`
  directly and through `SplitStepStub` against a real local gRPC server.
  - **Lost Backward reply** (decisive; passes through the generated stub):
    - F0 runs, then B0 runs and its reply is treated as lost.
    - The resend with `delivery` 2 returns bytes equal to the original reply.
    - Compute calls are `['forward', 'backward']`.
    - The peer's Backbone + AdamW fingerprint equals a reference `ComputePeer` that ran F0 and B0 once,
      and differs from one that ran Backward twice.
  - **Simultaneous copies:** four copies released at once, with Forward slowed by 50 ms, give one
    compute call and four identical replies.
  - **Conflict:** the same key with other content gets `ALREADY_EXISTS`, and the original still
    replays.
  - **Out of order:** Backward before Forward, F1 before F0, and F1 while B0 is owed all get
    `FAILED_PRECONDITION`, with no compute.
  - **Stale:** after a reassignment, the old attempt, another task and another base all get
    `FAILED_PRECONDITION`, and reopening a served attempt raises.
  - **Eviction:** after F0 B0 F1 B1, `Frontier(4, 3, (2, 3))`. Resent F0 and B0 get
    `FAILED_PRECONDITION`, a conflicting F0 gets `ALREADY_EXISTS`, and B1 replays. There are no new
    compute calls and the fingerprint is unchanged. With `cache_size` 1, the unacknowledged reply still
    replays.
  - **14 malformed variants**, each on the first send and on a resend after success: the documented
    code, with no compute call and no tensor decoded.
  - A failed compute step gets `INTERNAL`, then `FAILED_PRECONDITION`.
  - A whole 3-batch attempt matches the in-process peer reply for reply and in its final fingerprint.
  - **Restart:** a fresh server refuses the old attempt with `FAILED_PRECONDITION` ("no attempt is
    open").
  - The schema comes from the manifest; float16 and a too-small limit are refused.
- **Transport suite:** 87 passed (75 + 12 contract). Manifest and randomness tests after the
  manifest change: 37 passed.
- **Full suite:** 506 passed.
- **Ruff:** clean on all changed Python files.

**Still pending:** T0.8 multi-process Flower smoke; first hosted CI run (needs an authorized push).

**Next:** T3.3 owner client: persistent channel, deadlines, finite jittered resend.

## 2026-11-29 — Owner-side split-step client (T3.3)

**Done**
- **`coordinator/transport/client.py`:**
  - `SplitStepClient` holds one channel and one generated stub per provider, shared by every step and
    attempt. `connect(target)` opens it without TLS (T3.4), and `close` or the context manager closes
    it.
  - `attempt(assignment)` gives an `AttemptClient`. It sends F0 B0 F1 B1 … in order, applies
    `perturb` once, builds each `StepRequest` once and decodes the reply.
  - `send` runs the retry loop. `RetryPolicy` defaults: `max_sends` 4, `step_deadline` 30 s,
    `rpc_timeout` 10 s, `initial_backoff` 0.2 s, `multiplier` 2, `max_backoff` 2 s, full jitter.
  - Only `UNAVAILABLE` and `DEADLINE_EXCEEDED` are resent. Each send's timeout and each pause are cut
    to the remaining budget, and gRPC transparent retries are off.
  - `StepFailed` carries the key, last status, sends and `may_have_run`. After it, the attempt sends
    nothing more.
  - The clock, sleep and jitter source can be injected.
- **Contract:** the message-size constants moved from `server.py` to `contract.py` so both ends share
  them without the owner importing the server.
- **Docs:** retry limits in `protos/README.md`, CODEBASE, `coordinator/README.md`, DECISIONS.

**Measured** (loopback, `venv/`, 16 torch threads, B = 64, 35 steps after 5 warm-up, real client and
server): Forward p50 37.4 ms, p95 55.9 ms, max 86.7 ms; Backward p50 36.1 ms, p95 64.7 ms, max 68.3
ms. This is indicative only. T3.7 measures relay vs direct properly, and P5 the WAN links.

**Tests** (`tests/unit/transport/test_owner_client.py`, 18 passed)
- **Lost Backward reply**, real `SplitStepClient` + generated stub + local gRPC server. A lossy
  servicer runs the step on the T3.2 provider, then loses the reply. Two variants:
  - aborted with `UNAVAILABLE`;
  - held for 1.5 s, past the 1 s RPC timeout, giving `DEADLINE_EXCEEDED`.

  In both, the client resent automatically: the server saw Backward deliveries `[1, 2]`, identical
  apart from `delivery`. Compute calls were `['forward', 'backward']`. The returned gradient equals a
  reference peer's, and the peer's Backbone + AdamW fingerprint equals one execution.
- **Resent Forward:** after a lost reply, `perturb` ran once (a fresh random draw each call) and the
  request was built once. Both sends carried the same tensor message.
- **Channel reuse:** one `insecure_channel` and one `SplitStepStub` for four steps of attempt 1 and a
  step of reassigned attempt 2. After `close`, a call fails with "closed channel".
- **Fake clock and jitter:**
  - Six permanent statuses stop after one send, with no sleep, `may_have_run` false, and a halted
    attempt that sends nothing more.
  - A refusal after a lost send reports `may_have_run` true.
  - Four `UNAVAILABLE` stop at the send limit: deliveries 1–4, one logical request, sleeps 0.05 /
    0.1 / 0.15 (half of the caps 0.1 / 0.2 / 0.3), and the failure names run-1/r1-inst-1/1 sequence
    0 FORWARD.
  - Transient errors then an answer complete the step, and the attempt moves on.
  - The deadline runs out during backoff: one send at 0.6 s, a 1.0 s pause cut to 0.4 s, then
    `StepFailed` "step deadline passed" with `DEADLINE_EXCEEDED`.
  - Send timeouts are capped by the remaining budget: 0.6 / 0.45 / 0.05.
  - A reply for another step is refused.
  - Out-of-order calls are refused without sending.
  - The policy is validated.
- **Mutation checks** (throwaway pytest plugins, not committed):
  - With nothing resendable, the lost-reply and resent-Forward tests fail ("refused … last status
    UNAVAILABLE / DEADLINE_EXCEEDED").
  - With resends that keep `delivery`, they fail at the send limit, because each copy looks like the
    first delivery and its reply is lost again.
- **Transport suite:** 105 passed (18 client, 75 server, 12 contract).
- **Full suite:** 524 passed.
- **Ruff:** clean on all changed Python files.

**Still pending:** T0.8 multi-process Flower smoke; first hosted CI run (needs an authorized push).

**Next:** T3.4 per-site mutual TLS bound to the assignment.

## 2026-11-29 — Per-site mutual TLS for the split-step channel (T3.4)

**Done**
- **`make_certs.sh <dir> [--site <id> ...] [extra-name ...]`:**
  - The old form and outputs are unchanged.
  - Each `--site` adds `sites/<id>.crt` and `sites/<id>.key`: RSA-2048, CN `<id>`, SAN `DNS:<id>`
    only, server and client authentication, signed by the deployment CA, key mode 600.
  - Re-runs keep existing files and add only missing sites. A new CA discards old site pairs.
    Invalid IDs are refused (exit 2).
- **`.gitignore`:** `certs/` and `*.key`. No key or certificate was tracked.
- **`coordinator/transport/tls.py`:** `SiteTLS` (`from_dir`, server and channel credentials) and
  `caller_site` (the single `peer_dns` name of the verified client certificate).
- **Server:** `SplitStepPeer(site_id)` opens only attempts assigned to it. Its first check, under the
  lock, is caller = the open attempt's owner, else `PERMISSION_DENIED`. `start_server(..., tls=)`
  binds a mutual-TLS port and refuses a certificate for another site.
- **Client:** `SplitStepClient.connect_tls(target, provider_id, tls)` sets the TLS target name to
  `provider_id`. `attempt()` refuses an assignment for another pair before sending.
- **Tests:** the bash lookup for `make_certs.sh` moved from `test_relay.py` into `tests/conftest.py`
  (`make_certs` fixture), so the relay and mTLS tests share the Windows handling.
- **Docs:** `protos/README.md` (identity section, failure table), `shared_interfaces.md` §12,
  CODEBASE, `coordinator/README.md`, `baseline.md`, DECISIONS.

**Found**
- **What gRPC reports.** On loopback, the server's auth context gives `peer_dns = [b'inst-1']`,
  `x509_common_name = [b'inst-1']`, `transport_security_type = [b'ssl']` and TLS 1.3. It gives
  nothing without a certificate.
- **Handshake failures.** The target-name override on a single-label name refuses another site's
  certificate ("No match found for server name"). A missing client certificate fails with
  `PEER_DID_NOT_RETURN_A_CERTIFICATE`, and a foreign CA with `CERTIFICATE_VERIFY_FAILED`. All of
  these reach the owner as `UNAVAILABLE`.

**Tests** (`venv/`)
- `tests/unit/transport/test_mtls.py`, 11 passed, all on real loopback mTLS ports.
  - **Assigned pair.** inst-1 to inst-2 completes 2 Forward/Backward pairs. Every request carried
    caller `inst-1`, the replies equal a reference peer's, and the final fingerprint is equal.
  - **Handshake failures** (no client certificate; owner trusts a rogue CA; owner's certificate from
    a rogue CA; the dialled address serves inst-3's trusted certificate). Each gave `UNAVAILABLE` 3
    times, then `StepFailed` "send limit reached" with `may_have_run` true. Nothing reached the
    provider's application, and there was no compute.
  - **Wrong owner** (inst-3 with a trusted certificate, believing it owns the attempt). The
    handshake succeeded, the provider recorded caller `inst-3`, and the outcome was
    `PERMISSION_DENIED` after 1 send (`may_have_run` false). No compute ran and no tensor was
    decoded.
  - **Cached request replay.** inst-1's Forward 0 is cached. inst-3 resends the identical bytes and
    gets `PERMISSION_DENIED` naming inst-3, with no tensor. Compute stays `['forward']` and one
    decode. inst-1's resend then gets the original reply bytes. Outcomes: OK, PERMISSION_DENIED, OK.
  - **Role switch.** inst-2 provides for inst-1, then owns a later attempt with inst-3 as provider,
    using the same certificate. Both complete.
  - **Binding at both ends.** The client refuses another provider or owner, a provider refuses an
    attempt assigned elsewhere, `start_server` refuses another site's certificate, and a site-bound
    provider without TLS denies every caller.
  - **`make_certs.sh`.** Four distinct keys. Each certificate has CN and only DNS SAN = its site,
    no IP, server and client authentication, and is issued by the CA. A re-run with a new site keeps
    the CA, `server.crt` and existing keys byte for byte, and a bad ID fails.
- **Relay regressions:** `test_https_round_trip_with_the_deployment_ca` and
  `test_https_relay_is_refused_without_the_ca_and_over_plain_http` passed on Windows through the
  shared fixture.
- **Suites:** transport 116 passed (11 mTLS, 18 client, 75 server, 12 contract); transport +
  coordinator 213 passed; full suite 535 passed.
- **Ruff:** clean on all changed Python files.

**Still pending:** T0.8 multi-process Flower smoke; first hosted CI run (needs an authorized push).

**Next:** T3.5 direct-transport parity with `train_batches`.

## 2026-11-29 — Direct-transport parity with train_batches (T3.5)

**Baseline first:** the full suite on the clean `dcb2e59` tree, with only the untracked `AGENTS.md`,
gave 535 passed. This settles the T3.4 count, which was taken before its last two edits.

**Done**
- `coordinator/transport/owner.py` `run_owner_attempt`: the owner's turn over `AttemptClient`. It
  follows `train_step`'s order: Head, noise (applied by the client, once), Forward, Tail, Backward,
  Head.
- `split_learning/forward.py`: received tensors are made contiguous at both cuts (see Found).
- `tests/unit/transport/test_parity.py` (4 tests) and `tests/unit/split_learning/test_forward.py`
  (the layout regression).

**Setup**
- **One assignment, two paths.** Owner inst-1, provider inst-2, base version 3, 5 batches from
  cursor 3 (positions 3–7, across epochs 1–3), lr 1e-3, batch 4 from the shared test data.
- **Settings.** AdamW, weight decay 1e-4, `randomness = batch-v2`, augmentation jitter 0.2, Tail
  dropout via per-position generators, noise std 0.15.
- **Independent state.** Each path builds its own `Institution`, `ComputePeer` and
  `GaussianActivationNoise`, with the seed `derive_seed(0, inst-1, 1)`. The starting fingerprints are
  equal.
- **Reference:** `train_batches` over `owner_batches(site, settings, assignment.as_turn())`.
- **Transport:** `SplitStepClient.connect_tls` to `SplitStepPeer(site_id=inst-2)` behind
  `start_server(tls=...)`, on real loopback mutual TLS, driven by `run_owner_attempt` over the same
  `owner_batches`.
- **Snapshots.** The T1.2 fingerprints of Head, Tail, Head optimizer, Tail optimizer, Backbone and
  Backbone optimizer are taken before every batch and after the last, on both sides.

**Found**
- **First divergence.** The first run failed at "state before batch 1 differs in all six
  components". A throwaway diagnostic, not committed, compared batch 0 tensor by tensor:
  - the inputs and the sent noisy activations were bit-identical;
  - the Backbone output differed by up to 4.053e-6, and everything after inherited that.
- **Cause.** At the Backbone's entry, the in-process input was channels-last (strides
  (6272, 1, 448, 32); the loader's NHWC-to-NCHW permute carried through the Head), while the wire
  delivered contiguous NCHW (6272, 196, 14, 1). Both used 16 threads. The raw production Backbone
  shows 4.17e-6 between the two layouts of the same values.
- **Fix.** It is in the engine's receive step, and both paths still go through it: `backbone_forward`
  and `tail_forward` compute on `.contiguous()` received tensors. Afterwards every batch-0 tensor
  matched exactly.
- **The new layout test is meaningful.** It fails with `forward.py` stashed and passes with it.

**Results** (exact equality, same machine, FP32)
- **Uninterrupted turn.** All six component fingerprints match after every one of the 5 batches. The
  Backbone update state dict fingerprint, its base version 3 and its 5 batches match. The `Summary`
  matches bit for bit (loss, accuracy, 5 batches, 20 samples). Head backward ran for sequences
  0–4 once each, and every component changed during the turn.
- **Lost Backward reply** (batch 2's reply aborted with `UNAVAILABLE` after the provider applied
  the optimizer step). The provider saw Backwards (0,1) (1,1) (2,1) (2,2) (3,1) (4,1): the client
  resent once. The owner applied the replayed gradient once (Head backward sequences 0–4) and
  finished the remaining batches. The final state, update and summary equal the uninterrupted
  reference exactly.
- **Scope.** This is loopback parity evidence for T3.5. It is not G1's two-region smoke or the
  regional measurements, which need AWS.

**Tests:** parity 4 passed; transport suite 120 passed; split_learning + transport 236 passed; full
suite 540 passed (535 + 4 parity + 1 layout). Ruff clean on all changed Python files.

**Still pending:** G1 two-region smoke and the ten regional path measurements (AWS); T0.8
multi-process Flower smoke; first hosted CI run (needs an authorized push).

**Next:** T3.6 message-level fault hook.

## 2026-11-29 — Correction: T2.1 and the T3.5 layout change

The T3.5 decision entry claimed the layout change "cannot move" the T2.1 result. That was not
measured, so the claim has been withdrawn.
- **The measured result stands as recorded.** The mean paired macro difference is −9.93 points
  (stdev 2.12; seeds 0–2), measured at `523a251` with the harness committed in `dfbd183`.
- **The effect of `6e77373` on it is unmeasured.** That commit computes received tensors contiguous
  at the cut, and the experiment has not been rerun since.

DECISIONS now says this in both the T2.1 entry (Revision) and the T3.5 entry (Risks).

## 2026-11-29 — Seeded message-level fault injection (T3.6)

**Done**
- **`coordinator/transport/faults.py`.** `FaultInjector` is a gRPC server interceptor, opt-in through
  `start_server(..., faults=)`.
  - Faults: request drop, duplicate, delay and hold-until-a-later-reply; reply drop and delay.
  - Plans: `SeededFaults(seed, drop, duplicate, delay)` selects each message's fault from
    `derive_seed(seed, run, task, attempt, sequence, kind, delivery, direction)`.
    `ScheduledFaults({(direction, kind, sequence, delivery): Fault})` names them.
  - Trace: a `FaultEvent` for every message, in arrival order (index, seed, key, delivery,
    direction, action, note). `replay_schedule(events)` rebuilds the fired faults as a schedule, and
    `drain()` delivers anything still held.
- **Harness.** `tests/unit/transport/turn_harness.py` is the T3.5 full-turn harness moved out of
  `test_parity.py`. It adds a `faults` parameter (drained before the server stops) and an
  `observer` on provider compute; `test_parity.py` now uses it. The T3.2 server and T3.3 client are
  unchanged apart from the `faults` parameter.
- **T2.1 wording corrected first** (separate entry above).

**Seeds and observed outcomes**
- Everything ran over loopback mTLS with the production `SplitStepClient.connect_tls` and
  `SplitStepPeer`.
- Rates were drop 0.1, duplicate 0.1 (requests) and delay 0.1 at 0.05 s, and the client policy was 3
  sends with a 10 s RPC timeout.
- Each seed's schedule was worked out from the seed alone before running, and the runs matched it.
- In every run, "executed" is what the provider computed.

| Run | Faults that fired | Outcome |
|---|---|---|
| seed 0 | B0 d1 reply drop; B0 d2 request duplicate (copy: same reply); B2 d1 request drop; F3 d1 reply delay; F4 d1 request duplicate (same reply); B4 d1 request delay | recovered; executed F0–B4 once each; exact parity |
| seed 9 | F1 d1 request drop; F1 d2 reply drop; B1 d1 request duplicate + reply drop; B1 d2 request duplicate; F2 d1 request duplicate + reply drop; F2 d2 request delay; B2 d1 request delay + reply delay; B3 d1 request duplicate; F4 d1 reply delay | recovered; executed once each; exact parity; the recorded schedule (12 faults) replayed the same 31-event trace and the same state |
| seed 21 | F0 d1 reply drop; B1 d1 request delay; F2 d1 request drop; F2 d2 request duplicate + reply drop; F2 d3 request duplicate; B2 d1 request delay + reply delay; B3 d1 request delay; F4 d1 reply drop; F4 d2 request drop; B4 d1 request duplicate + reply delay | recovered; executed once each; exact parity |
| scheduled: F1 d1 request drop + B1 d1 reply drop | as named | F1 computed after its d2 request event (the dropped d1 never reached the provider); B1 computed after its d1 request event, before the reply drop; B1 d2 got the stored reply; exact parity |
| seed 10 | B0 d1 request drop; F2 d1 request drop; F2 d2 reply drop; F2 d3 request drop | budget exhausted at F2: `StepFailed` UNAVAILABLE, 3 sends, `may_have_run` true; provider executed F0 B0 F1 B1 F2 (F2 once, via d2), frontier 5; no B2 or later message |
| scheduled: every F2 request dropped | F2 d1–d3 request drop | `StepFailed` UNAVAILABLE, 3 sends, `may_have_run` true; provider executed F0 B0 F1 B1 only (F2 never ran), frontier 4; nothing later sent |
| scheduled: every B2 reply dropped | B2 d1–d3 reply drop | `StepFailed` UNAVAILABLE, 3 sends, `may_have_run` true; provider executed F0–B2 (B2 once), frontier 6; nothing later sent |
| scheduled: hold B1 d1 until F2's reply (1 s RPC timeout) | trace 6: B1 d1 held; 7–8: B1 d2 executed; 9–10: F2 executed; 11: B1 d1 released; 12: its reply (replayed from cache); 13: B2 | the original arrived after the next Forward; Backward 1 stepped once, for d2; exact parity; identical trace in 3 of 3 runs |

Coverage counts only faults the trace shows firing. Each of seeds 0, 9 and 21 fired all five kinds
(request drop, duplicate, delay; reply drop, delay), and the hold test fired the hold.

**Tests** (`venv/`, exact tree of this commit)
- `tests/unit/transport/test_faults.py`: 11 passed, and 5 consecutive repeats all passed.
- Parity tests: 4 passed, on the shared harness.
- Transport suite: 131 passed. Full suite: 551 passed.
- Ruff: clean on all changed Python files.

**Still pending:** G1 two-region smoke and the ten regional path measurements (AWS); T0.8
multi-process Flower smoke; first hosted CI run (needs an authorized push).

**Next:** T3.7 bytes and step latency per link, relay vs direct on localhost.

## 2026-11-29 — Localhost benchmark: HTTPS relay vs direct mTLS gRPC (T3.7)

**Done**
- `experiments/distributed/transport_bench.py` runs the same owner turn over both production
  transports:
  - **Relay:** `run_owner_turn` / `run_peer_turn` over `RelayClient` and an HTTPS `RelayServer`.
  - **Direct:** `run_owner_attempt` over `SplitStepClient` to a site-bound `SplitStepPeer` behind
    `start_server(tls=)`.
  - No faults are injected. The same model, starting state, owner batches, cursor, seeds, batch-v2,
    batch size, noise seed and torch threads are used on both paths.
  - Each run checks the final fingerprints of both paths before any timing is interpreted.
- `tests/unit/experiments/test_transport_bench.py` (4 tests on the tiny shared data): parity,
  alternation, sample counts and byte counters.
- Raw results: `experiments/results/transport_bench/localhost.json`. It holds every latency sample,
  every counted message, setup times, fingerprints, the config and the environment.

**Method**
- **Latency** is measured on the owner's monotonic clock (`time.perf_counter`), at the same
  boundaries on both paths:
  - Forward: from the moment the noise has been applied to the Head output until the owner enters
    `tail_step` with the decoded Backbone output.
  - Backward: from the moment `tail_step` returns the output gradient until the owner enters
    `head_backward` with the decoded gradient.
  - Both include encoding, transport, provider compute and decoding. Owner Head and Tail compute are
    excluded.
- **Connections** keep each transport's normal behaviour. The relay client opens a new HTTPS
  connection per request, so every relay message pays TLS setup twice. The gRPC client keeps one
  channel, whose handshake falls in batch 0, a warm-up batch.
- **Setup** (servers and clients up, before batch 0) is timed separately. The first 5 batches of each
  run are warm-up and are reported apart from the steady state. Runs alternate which path goes first.
- **Bytes** are application bytes, not encrypted wire bytes:
  - Raw tensor bytes: float32 × 4 of the four tensors crossing the cut.
  - Relay: counted at the relay as plaintext HTTP/1.1 inside TLS (request or status line, headers,
    body) for each payload-bearing leg: owner→relay POST and relay→recipient GET response, for each
    of the 4 messages per batch. The `torch.save` body is also reported alone. POST 204 acks, GET
    request lines and headers, and the DONE exchange are counted separately. No empty 204 polls
    occurred. TLS records and handshakes, TCP and IP are not counted.
  - gRPC: the `ByteSize` of each `StepRequest` and `StepReply`, from a client interceptor on the
    channel `connect_tls` would open. The 5-byte gRPC prefix, HTTP/2 frames and HPACK headers, TLS and
    TCP are not counted.
- **Process layout.** Owner, relay or provider, and both servers share one process (threads), so they
  share the GIL and the CPU. That is equal for both paths, but it is not the deployment layout.

**Command and environment**
- Certificates: `bash coordinator/flower_app/make_certs.sh .medweave_local/bench-certs --site inst-1 --site inst-2`
- Benchmark: `venv/Scripts/python.exe -m experiments.distributed.transport_bench --data-dir .medweave_local/t21-data --certs .medweave_local/bench-certs --batches 40 --runs 6 --warmup 5 --threads 8`
  It took 1 min 35 s, exit 0.
- Revision: `0948c0f` with this commit's `transport_bench.py` (uncommitted when run; recorded in the
  JSON).
- Environment: Windows 11 (10.0.26300), Intel Family 6 Model 183, 24 logical CPUs, Python 3.13.7,
  torch 2.15.0+cpu with 8 threads (seen in both owner and provider compute on both paths), grpcio
  1.85.4, protobuf 6.33.6.
- Data: `pathmnist.npz` MD5 `a8b06965200029087d5bd730944a56c1`, partition seed 0, owner inst-1,
  provider inst-2, cursor 0, 40 batches of 64. Noise 0.15, AdamW lr 1e-3. Default `RetryPolicy`: 4
  sends, 10 s RPC timeout (provisional).

**Parity:** all 12 path runs ended with the same six component fingerprints, Backbone update and
summary (loss 2.03137, accuracy 0.24023, 40 batches, 2,560 samples).

**Latency** (steady state, nearest-rank percentiles, 6 runs × 35 batches = 210 samples per row)

| Path, step | p50 ms | p95 ms | per-run p50 (min–max) | per-run p95 (min–max) | max |
|---|---|---|---|---|---|
| relay Forward | 74.5 | 102.5 | 63.3–79.5 | 92.3–136.0 | 174.5 |
| gRPC Forward | 76.7 | 95.3 | 74.7–81.5 | 93.4–104.4 | 109.5 |
| relay Backward | 75.5 | 109.3 | 59.8–83.6 | 82.4–112.3 | 136.7 |
| gRPC Backward | 80.6 | 102.4 | 77.0–87.5 | 93.1–108.5 | 124.3 |

- **Setup:** relay median 12.4 ms (8.8–19.3); gRPC 22.3 ms (17.0–26.2).
- **Warm-up batches:** 42–98 ms. Every warm-up sample is in the JSON.
- **Order effect:** the path that ran second was 2–4 ms slower at p50, for both paths. The
  alternation balances it.
- **Retries and failures:** none. Relay errors 0; gRPC deliveries above 1: 0; `StepFailed` 0.

**Bytes per completed batch** (identical in every run)

| | owner → provider side | provider → owner side | total |
|---|---|---|---|
| raw tensors | 3,211,264 | 3,211,264 | 6,422,528 |
| gRPC messages (2 requests, 2 replies) | 3,211,431 | 3,211,427 | 6,422,858 |
| relay, payload legs into the relay (2 POSTs each side) | owner→relay 3,215,076.5 | provider→relay 3,215,086.5 | |
| relay, payload legs out of the relay (2 GET responses each side) | relay→provider 3,214,900.5 | relay→owner 3,214,910.5 | |
| relay, all traffic through the relay (8 legs + 4 POST acks + 4 GET requests) | | | 12,861,042 |

- **Encoding cost per message:** `torch.save` body 1,607,209 bytes, +1,577 over raw (+0.098%).
  Protobuf adds +83.5 (request) / +81.5 (reply) bytes (+0.005%).
- **Relay HTTP cost per leg:** +329 B per POST, +241 B per GET response, plus 119 B per POST ack and
  148 B per GET request. Each relay request is its own TLS connection, so 8 per batch. The DONE
  exchange costs 791 B per turn.
- **Hop cost:** the relay moves 2.0024× the gRPC application bytes, because every payload crosses
  the relay twice.

**Reading**
- **Latency.** On loopback the two paths cannot be told apart: each path's per-run medians fall
  inside the other's range, and provider compute dominates.
- **Bytes.** The relay's extra hop doubles the application bytes. Its per-request TLS connections
  cost little at about 0 ms RTT, but they will cost a round trip or more each on a real link.
- **Next step.** This is the local baseline for the regional comparison (P5): rerun the same command
  per link.
- **Timeout.** The 10 s RPC timeout is about 57× the worst steady-state step seen here. It stays
  provisional until real-link data exists.

**Tests:** benchmark harness 4 passed; transport + benchmark 135 passed; full suite 555 passed. Ruff
clean on all changed Python files.

**Still pending:** AWS runs (G1 two-region smoke, ten regional paths, P5 matrix); T0.8 multi-process
Flower smoke; first hosted CI run (needs an authorized push).

**Next:** C1 etcd client spike (time-boxed).

## 2026-11-29 — etcd client spike (C1)

**Time box:** 3 hours from 17:17 UTC; done by 17:50 UTC.

**Question:** which client lets a replacement hospital coordinator take over safely. The deciding
test is stale-coordinator rejection, plus watch resume.

**Done**
- `experiments/distributed/etcd_probe/`:
  - `protos.py`: fetches etcd's `rpc`, `kv`, `auth` and `v3election` protos at v3.6.17, checks
    their pinned SHA-256s, strips the Go-only options (gogoproto, HTTP rules, OpenAPI, version
    markers) and generates stubs with `grpcio-tools==1.81.2`.
  - `server.py`: a disposable etcd with a temporary data dir and free loopback ports, killed on exit.
  - `grpc_route.py` and `gateway_route.py`: the generated stubs, and the grpc-gateway JSON over a
    persistent `http.client` connection. Both implement the surface in `routes.py`.
  - `scenarios.py`: stale-coordinator rejection in two election shapes (`record`: one fixed key
    created only if absent; `campaign`: etcd's Election API), and watch resume including the
    compaction case.
  - `__main__.py`: one fresh etcd per route, results to JSON, exit 1 on any failed check.
- `tests/unit/experiments/test_etcd_probe.py`: 5 offline tests (option stripping plus compile, digest
  refusal, the gateway's omitted zero fields, `prefix_end`) and 2 live tests, gated on
  `MEDWEAVE_ETCD_BIN` and `MEDWEAVE_ETCD_STUBS`.
- Raw results: `experiments/results/etcd_probe/py3.13.json` and `py3.14.json`.

**Commands**
- etcd: `etcd-v3.6.17-windows-amd64.zip` from the GitHub release, SHA-256
  `5058585ef84ce6171d0cda77293f7c54978c4083e8cc8551d85312257e5dba17`, checked against the release
  `SHA256SUMS`. Version 3.6.17, git `0689586`, go1.26.11.
- Stubs: `venv/Scripts/python.exe -m experiments.distributed.etcd_probe.protos .medweave_local/c1`
- Probe on 3.13: `venv/Scripts/python.exe -m experiments.distributed.etcd_probe --etcd
  .medweave_local/c1/etcd/etcd-v3.6.17-windows-amd64/etcd.exe --stubs .medweave_local/c1/stubs/py`
- Probe on 3.14: the same command with `.medweave_local/c1/py314/Scripts/python.exe`. That venv was
  made with `uv venv --python 3.14.6` and has only `grpcio==1.85.4` and `protobuf==6.33.6`.
- Live tests: `MEDWEAVE_ETCD_BIN=<etcd.exe> MEDWEAVE_ETCD_STUBS=.medweave_local/c1/stubs/py
  venv/Scripts/python.exe -m pytest tests/unit/experiments/test_etcd_probe.py -q` gave 7 passed.

**Runtime combinations actually exercised** (all with etcd 3.6.17 windows-amd64, single member,
plaintext loopback, Windows 11)

| Route | Python 3.13.7 | Python 3.14.6 |
|---|---|---|
| generated stubs (grpcio 1.85.4, protobuf 6.33.6, gencode 1.81.2) | passed (4 runs) | passed (1 run) |
| gateway JSON (stdlib `http.client`) | passed (4 runs) | passed (1 run) |
| `etcd3` 0.12.0 + protobuf 6.33.6 | import fails | not tried |
| `etcd3gw` 2.8.0 | imports; compacted watch blocks silently | not tried |

**Not exercised:**
- the Go adapter (no toolchain);
- Linux etcd;
- more than one member;
- TLS between client and etcd;
- free-threaded Python.

**Stale-coordinator rejection** (identical revisions on every route and runtime; TTL 3 s, keepalive
every 1 s)

| Step | record mode | campaign mode |
|---|---|---|
| A acquires (creation revision) | 2 | 8 |
| A holds past TTL: seconds held at the write, TTL left | 6.0 s, 2 s | 6.0 s, 2 s |
| A's fenced write | ok, rev 3 | ok, rev 9 |
| Keepalive stopped; lease gone and key gone (observed at rev) | 4 | 10 |
| A's refresh after expiry | TTL 0 | TTL 0 |
| B acquires (creation revision) | 5 | 11 |
| A's still-connected client writes with its old fence | `succeeded=false`, header rev 5 | `succeeded=false`, header rev 11 |
| Protected value after the stale write (value, mod rev, store rev) | `a-1`, 3, 5 | `a-1`, 9, 11 |
| B's fenced write | ok, rev 6 | ok, rev 12 |

- Expiry came 2.14–2.55 s after the keepalive stopped (20 observations over 5 runs).
- Ownership was always established from transaction results and linearizable reads; B's lease was
  confirmed as the holder.

**Watch resume:**
- Put at 14, then watch from 15; it saw `v1` at 15. Disconnected.
- Puts at 16 and 17 while disconnected. The resume from 16 delivered exactly 16 and 17. A read
  confirmed `v3` at 17.
- Put at 18 and compacted to 18. A resume from 16 was canceled with `compact_revision=18` and no
  events. Rebuilt from a read (rev 18), watched from 19, and saw `v5` at 19.

**Gateway wire encoding** (recorded in the JSON):
- A failed transaction returns only `header`; there is no `succeeded` key.
- A dead lease's keepalive returns `ID` and `header`, with no `TTL`.
- Revisions arrive as strings.

**Totals:** 5 probe runs (2 recorded and 3 repeats on 3.13), 250 checks, 0 failed.

**Decision:** stubs generated from etcd's own protos on the existing pins (DECISIONS, C1). The
production epoch fence stays a learning-mode checkpoint for T4.1 / C3.

**Tests:** etcd probe 5 passed and 2 skipped offline, 7 passed live. Full suite: 560 passed, 2 skipped (the live tests). Ruff is
clean on the new files.

**Still pending:** AWS runs (G1 two-region smoke, ten regional paths, P1–P6); T0.8 multi-process
Flower smoke; first hosted CI run (needs an authorized push); T0.5 approval; Member 1 and Member 3
reviews.

**Next:** C2, the local five-voter etcd harness (no Docker engine on this machine; choose the harness
form first), then T4.1.

## 2026-11-30 — Local five-voter etcd harness (C2)

**Done**
- `experiments/distributed/etcd_cluster/`:
  - `cluster.py`: `five_voter_cluster` starts `hospital-a`, `hospital-b`, `hospital-c`,
    `hospital-d` and `witness-w` as native etcd 3.6.17 processes on loopback. Each has a distinct
    member name, client and peer port, data directory and log under one harness-created temporary
    root. All share `--heartbeat-interval 100 --election-timeout 1000` (local test values), one
    initial-cluster list and one token.
  - Startup is bounded at 30 s: all five healthy, then the cluster version negotiated to 3.6.0.
  - `stop` kills a voter and keeps its data dir and membership; `start` restarts it on the original
    flags and data.
  - `close` kills only the processes the harness spawned and removes only its root. It runs on every
    exit, including a partial startup failure.
  - `client.py`: per-member status, membership, create-if-absent markers, reads and leases, on the
    C1 generated stubs.
  - `quorum.py`: the acceptance scenario.
  - `__main__.py`: the run plus layout, tuning, version and cleanup report, written to
    `experiments/results/etcd_cluster/loopback.json`.
- `experiments/distributed/etcd_probe/server.py`: `get_json` and `wait_healthy` are now public for
  reuse.
- `tests/unit/experiments/test_etcd_cluster.py`:
  - 3 offline tests: the layout and uniform tuning, and two partial-startup cases with a fake etcd
    (one voter exits; startup times out). Both check that all five spawned processes exited, that
    only the harness root was removed, and that a bystander process survived.
  - 1 live test, gated like C1's.
- Decision: native processes; Docker Compose stays pending (DECISIONS, C2).

**Commands**
- `venv/Scripts/python.exe -m experiments.distributed.etcd_cluster --etcd
  .medweave_local/c1/etcd/etcd-v3.6.17-windows-amd64/etcd.exe --stubs .medweave_local/c1/stubs/py`
  (stubs from `python -m experiments.distributed.etcd_probe.protos .medweave_local/c1`).
- Live verification: `MEDWEAVE_ETCD_BIN=$PWD/.medweave_local/c1/etcd/etcd-v3.6.17-windows-amd64/etcd.exe
  MEDWEAVE_ETCD_STUBS=$PWD/.medweave_local/c1/stubs/py venv/Scripts/python.exe -m pytest tests -q`
- Environment: Windows 11, Python 3.13.7, grpcio 1.85.4, protobuf 6.33.6, etcd 3.6.17
  windows-amd64. Docker client present, engine not running.

**Recorded run** (`loopback.json`)
- **Members:** hospital-a `28e5c49a87242773`, hospital-b `713af88e472a8ca1`, hospital-c
  `b609f623a60abb97`, hospital-d `14bc22bd65e08c74`, witness-w `e3f015f83c601f52`. Cluster
  `504614f0f5eeef06`. Five voters, no learners.
- **Leaders:** all five agreed on leader `28e5c49a87242773` (hospital-a, term 2), at cluster version
  3.6.0, settled 3.24 s after healthy.
- **Marker 1** committed at rev 2 and was read linearizably on all five.
- **The stop:** hospital-a (the leader) and hospital-b were killed; hospital-c, hospital-d and
  witness-w were running.
- **New leader:** `14bc22bd65e08c74` (hospital-d) was observed with term 3 at 0.99 s. Marker 2 committed at rev 3, at
  0.992 s, on the first attempt.
- **While two were down:** both markers read linearizably on all three survivors. Membership still
  listed the same five IDs. A 60 s lease granted before the stop reported 56 s left.
- **Recovery:** hospital-a and hospital-b were restarted on their original data dirs. All five
  converged at 1.16 s, with the same member IDs as before, one leader (`14bc22bd65e08c74`), term 3, applied
  index 19 and revision 3. Both markers were read linearizably and locally on all five.
- **Cleanup:** 7 processes spawned (5 plus 2 restarts), none left, root removed. The run's raw file
  holds the exact leader and timings; repeat runs differ.

**Spread over 6 runs** (the recorded run plus 5 repeats; 72 checks, 0 failed, cleanup complete
every time)

| | min | median | max |
|---|---|---|---|
| new leader observed after both stopped processes exited (s) | 0.99 | 1.29 | 1.61 |
| marker 2 committed after the same moment (s) | 0.99 | 1.30 | 1.61 |
| restart to all five converged (s) | 1.05 | 1.15 | 1.16 |
| healthy to cluster version 3.6.0 at startup (s) | 3.12 | 3.31 | 3.75 |

- **New leaders:** hospital-d once, hospital-c twice, witness-w three times. W leading etcd is
  allowed by the plan; W never leads MedWeave.
- **Stopped pairs:** hospital-a + hospital-b in 5 runs; hospital-c + hospital-a in 1, where etcd
  had elected hospital-c first.

**Found and fixed during the work**
- A reachability probe placed inside the timed section produced a false "0.002 s" election, because
  it waited out two 2 s deadlines. Recovery is now timed from the moment both processes exit, and
  the probe runs afterwards.
- `/version` reported cluster 3.0.0 when the scenario started straight after `/health`. Startup now
  waits for the negotiated 3.6.0.

**Tests**
- C2 file: 3 offline passed. Live: C1 gRPC, C1 gateway and the C2 failover each passed.
- Full suite with `MEDWEAVE_ETCD_BIN` and `MEDWEAVE_ETCD_STUBS` set: 566 passed, 0 skipped.
- Without them the 3 live tests skip (the etcd files give 8 passed, 3 skipped; the full suite gives
  563 passed, 3 skipped).
- No orphaned interpreters after the fake-etcd tests. Ruff is clean.

**Limits:**
- loopback only: no latency and no partitions (2+W vs 2 is untested);
- the Windows build only; Linux and Docker Compose have not run;
- local test tuning, not WAN values;
- etcd quorum only: MedWeave coordinator failover, the production epoch fence (T4.1 / C3,
  learning-mode checkpoint) and model publication are separate gates.

**Still pending:** AWS runs (G1 two-region smoke, ten regional paths, P1–P6); T0.8 multi-process
Flower smoke; first hosted CI run (needs an authorized push); T0.5 approval; Member 1 and Member 3
reviews; Docker Compose validation of the harness.

**Next:** T4.1, the `ControlStore` contract with the in-memory store. The epoch fence is a
learning-mode checkpoint. Then C3 on etcd, with the stubs namespaced.

## 2026-11-30 — Control-store contract and in-memory store (T4.1)

**Done**
- `coordinator/control/`:
  - `fence.py`: `Fence` (holder, generation, epoch, election revision), `FenceCheck`, and
    `check_fence`, written by the project owner at the learning-mode checkpoint. Order: no leader,
    then generation, then exact match.
  - `records.py`: `ArtifactManifest` evidence, `Publication` (its content is its identity),
    `VersionRecord`, `AttemptState`, `Verdict` / `Result`, `StaleLeader` / `NotEligible` /
    `LeadershipHeld`.
  - `rules.py`: pure checks for open_run, assign, abort, admit and publish, plus `outcome_of`.
  - `store.py`: the `ControlStore` protocol.
  - `memory.py`: `MemoryCluster` (shared state) and `InMemoryControlStore` (one client handle). The
    fence check and the change run under one lock, and the revision rises once per applied write.
- Reused: `RunManifest`, `Assignment`, `Contribution` (`contribution_id`, `content_digest`,
  `next_cursor`) and `staging.Outcome`. `ControlStore.outcome` is a `staging.OutcomeSource`.
- `tests/unit/control/contract.py`: `ControlStoreContract`, 40 backend-independent tests.
  `test_memory_store.py` binds it to `MemoryCluster`, and C3 binds it to etcd unchanged (`contract.py`
  SHA-256 `2cceff4e3714634a9f23063419338e52747fd51862e1f5c44b8c77c41176f012` as committed, from
  `git show HEAD:tests/unit/control/contract.py | sha256sum`).
- `tests/unit/control/test_fence.py`: 11 presented / current cases.
- DECISIONS (T4.1), CODEBASE row, shared_interfaces §13.

**Evidence (in memory; C3 must show the same against etcd)**
- **Atomic publication.** One publish from v0 consumed hospital-a's and hospital-c's contributions
  and recorded, as version 1:
  - parent 0 and the publication id;
  - the accepted attempts and consumed ids;
  - the artifact manifest;
  - cursors hospital-a 4 and hospital-c 4 (b and d stayed at 0).
  The store revision rose by exactly 1.
- **Race.** Two client handles published different contributions against the same parent behind a
  barrier, over 5 rounds. Each round gave exactly one `RECORDED` and one `PARENT_MOVED`. The loser was
  told the winning version, its owner's cursor did not move, and its contribution's outcome read
  `aborted`. Versions 1–5 form one chain.
- **Lost acknowledgement.** Retrying the committed request returned `ALREADY` with the original
  version 1. The snapshot was identical (no version 2, cursor still 4, revision unchanged). It was still
  `ALREADY` after another version had been published on top.
- **Former leader.** hospital-a's lease was expired and hospital-c took over. hospital-a's still-open
  handle was then refused with `SUPERSEDED` on open_run, assign, abort, admit, publish and resign, with
  the snapshot unchanged each time. hospital-c then aborted, reassigned, admitted and published, and
  hospital-a's handle read the new head.
- **Other refusals,** each with the snapshot unchanged:
  - no live leader gives `NO_LEADER`; a foreign generation gives `WRONG_GENERATION`; a re-elected
    hospital's old fence gives `SUPERSEDED`;
  - the witness is not eligible to lead;
  - conflicting assignments and contributions give `CONFLICT`; superseded or aborted attempts give
    `SUPERSEDED`;
  - wrong epoch, base, cursor, manifest or attempt number give `REJECTED`, as do non-durable evidence
    (two regions, a witness region, a repeated region, the wrong digest) and broken publications
    (skipped version, accepted ≠ consumed, wrong or extra cursor, unadmitted, repeated contribution,
    two contributions from one owner).
- **Mutation check** (temporary stand-in, outside the repo). The suite caught each deliberately broken
  behaviour with the intended tests: a fence that always holds (4 failures), a publish without
  idempotency (1), and a publish that ignores the parent (2).

**Tests**
- Control: 51 passed (40 contract + 11 fence).
- Full suite with `MEDWEAVE_ETCD_BIN` and `MEDWEAVE_ETCD_STUBS` set: 617 passed, 0 skipped. The three
  live etcd tests ran and passed: C1 gRPC, C1 gateway and the C2 failover.
- Ruff is clean on `coordinator/control` and `tests/unit/control`.

**Invariant for C3:** compare the live leadership fence inside the same etcd transaction as the
protected write, together with the mod revisions the rules read. A separate read leaves a window for
leadership to change before the write lands.

**Open points**
- Same-base policy only (FedBuff needs its own base rule).
- Whether a new leader may publish contributions admitted under an earlier epoch is left to C5.
- The cohort floor belongs to T5.2.

**Still pending:** AWS runs (G1 two-region smoke, ten regional paths, P1–P6); T0.8 multi-process
Flower smoke; first hosted CI run (needs an authorized push); T0.5 approval; Member 1 and Member 3
reviews; Docker Compose validation of the C2 harness.

**Next:** C3, `EtcdControlStore` passing the same 40 contract tests on the C2 harness, with namespaced
stubs.

## 2026-11-30 — etcd control store against the five-voter cluster (C3)

**Done**
- `coordinator/control/etcd_store.py`: `EtcdControlStore`. Every protected write reads the leader record
  and the run at one revision, decides with `check_fence` and the shared rules, then commits in one
  transaction. That transaction compares:
  - the live leader fence (leader key `CREATE == election revision` and
    `VALUE == holder/generation/epoch`);
  - the run's range `MOD < R + 1`;
  - each decision key at its read revision, or absent.

  A lost comparison writes nothing and redecides. Leadership is created with the leader key
  expected-absent, on a lease, advancing the durable epoch key. Resign is fenced.
- `coordinator/control/codec.py`: canonical JSON for etcd values that decodes to the same dataclasses
  (tuples included).
- `rules.py` now also returns the records each permitted write produces. `memory.py` uses them,
  unchanged in behaviour (40/40).
- `coordinator/control/etcdpb/`: regenerated, namespaced bindings (`protos.py` re-paths the protos and
  rewrites imports; `--pyi_out` added). Two regenerations gave identical bytes. Excluded from Ruff
  (`ruff.toml`).
- **Migration of earlier tools.** The C1 probe and the C2 harness load `coordinator.control.etcdpb`.
  `--stubs` is gone from both CLIs, and the live tests gate on `MEDWEAVE_ETCD_BIN` only:
  `MEDWEAVE_ETCD_STUBS` is retired, and it is harmless if still set.
- **Tests:**
  - `tests/unit/control/test_etcd_store.py`: binds `ControlStoreContract` to an `EtcdBackend` fixture.
    It uses a module-scoped C2 cluster, a fresh namespace per test, handles round-robin over the five
    members, and expiry by revoking the leader's lease. It also holds 3 etcd-only regressions.
  - `tests/unit/control/test_etcdpb.py`: 2 offline namespacing checks.
- DECISIONS (C3), protos/README "etcd bindings", CODEBASE, shared_interfaces §13.

**Command**
- `MEDWEAVE_ETCD_BIN=$PWD/.medweave_local/c1/etcd/etcd-v3.6.17-windows-amd64/etcd.exe
  venv/Scripts/python.exe -m pytest tests -q`
- Regenerate bindings: `venv/Scripts/python.exe -m experiments.distributed.etcd_probe.protos .medweave_local/c1`

**Evidence** (etcd 3.6.17 windows-amd64, five native voters on loopback, local test tuning)
- **Shared contract on etcd:** all 40 cases ran and passed, unchanged (`contract.py` has no diff
  against `392df11`). The same 40 passed on memory.
- **Held publisher, leadership moved:**
  - A read and decided to publish, then was held by a hook before submitting.
  - A's lease was revoked and B acquired leadership.
  - Released, A submitted once over its open connection. The transaction failed (`commits[-1] ==
    ("publish", False)`), and the re-read raised `StaleLeader(SUPERSEDED)`.
  - The run's records were byte-identical (head 0, hospital-a's cursor 0, outcome unknown).
  - B then published the same request (version 1, published by B, cursor 4).
- **Held publisher, state changed:** another connection of the same leader published first. A's held
  transaction failed and the re-decision returned `PARENT_MOVED` with the winning version. hospital-a's
  cursor stayed 0 and its contribution read `aborted`.
- **Replay after a lost acknowledgement:** after version 2 existed, the replay of version 1's request
  from another member returned `ALREADY` with the original version 1. The head stayed 2 and the cursor
  stayed 4.
- **Mutation check** (temporary patches outside the repo):
  - Removing the in-transaction fence comparison fails only the held-publisher regression; all 40
    shared cases still pass.
  - Removing the read comparisons fails the race test and the changed-record regression.
- **Stability:** 5 repeat runs of the etcd module gave 43/43 each (about 7 s each, including cluster
  start).

**Tests**
- Control on etcd: 43 passed (40 contract + 3 regressions).
- Control offline: 53 passed (40 memory contract + 11 fence + 2 namespacing). Without the binary, the 43
  etcd tests skip.
- C1 and C2 live tests pass on the committed bindings.
- Full suite with `MEDWEAVE_ETCD_BIN` set: 662 passed, 0 skipped.
- Ruff is clean on all changed files. 10 findings elsewhere in the repo predate this change and are in
  files it does not touch.

**Limits:**
- coordination metadata only, with artifact evidence still fixtures (C4);
- loopback, plaintext, the Windows etcd build, local tuning;
- G2 stays open: an integrated short training session surviving leader death before and after commit
  (T4.2 / C5) and the AWS boot are still owed.

**Still pending:** AWS runs (G1 two-region smoke, ten regional paths, P1–P6); T0.8 multi-process
Flower smoke; first hosted CI run (needs an authorized push); T0.5 approval; Member 1 and Member 3
reviews; Docker Compose validation of the C2 harness.

**Next:** C4, the content-addressed artifact store (local, then S3), with three-region verification
producing the evidence the control store requires.

## 2026-11-30 — Content-addressed artifact store, three-region evidence, safe cleanup (C4)

**Done**
- `coordinator/artifacts/`:
  - `regions.py` (`RegionStore`; `LocalRegionStore` with temp file + hard-link create-if-absent and
    lexical key checks);
  - `s3.py` (`S3RegionStore`: conditional `PutObject` with `IfNoneMatch="*"` and `ChecksumSHA256`, 409
    retried, `location()` from `GetBucketLocation`; client and error class injected, no SDK
    dependency);
  - `store.py` (`ArtifactStore.replicate` / `verify` / `digests` / `delete`, `Replication.evidence()`,
    `NotDurable`);
  - `cleanup.py` (`collect_garbage`).
- `coordinator/control/`: `Collection` / `CollectionStatus`; rules `check_condemn` / `check_collected`
  / `check_rearm` and their records, `referenced`, `collection_block` (admission and publication
  refuse condemned or collected digests). `condemn` / `collected` / `rearm` / `collections` were added
  to both backends; in etcd they are fenced single transactions like every other write.
- **Tests:**
  - `tests/unit/conftest.py`: the five-voter etcd fixtures, moved here for sharing.
  - `tests/unit/artifacts/`: `fake_s3.py` (offline S3 request double), `artifact_helpers.py`, and
    four test files.
  - `tests/unit/control/collection_contract.py` (7 shared cases), bound to both backends.
  - A new etcd window regression in `test_etcd_store.py`.

**Command:** `MEDWEAVE_ETCD_BIN=$PWD/.medweave_local/c1/etcd/etcd-v3.6.17-windows-amd64/etcd.exe
venv/Scripts/python.exe -m pytest tests -q`

**Evidence: offline** (temporary directories as regions; the offline S3 double with buckets in the
plan's AWS regions; control on memory and on the healthy C2 five-voter etcd cluster)
- **Partial replication** (4 combinations: local or S3 regions x memory or etcd control; on etcd all 5
  voters were running):
  - The genesis Backbone was replicated to 3 regions and opened the run. hospital-a was assigned.
  - With hospital-c down, the shared update verified in hospital-a and hospital-b only, and
    `evidence()` raised `NotDurable` naming hospital-c.
  - Admission with the two-region claim was `REJECTED`: snapshot identical, attempt still open,
    cursor 0.
  - hospital-c was restored and the same bytes retried. Outcomes: a existing+verified, b
    existing+verified, c created+verified. Admission was then `RECORDED`.
  - A Backbone v1 replicated with hospital-c down could not be published: `REJECTED`, snapshot
    identical, head 0, cursor 0, outcome unknown.
  - Retried with hospital-c up, v1 was `RECORDED` with regions a/b/c. A replay of the same request
    gave `ALREADY` with the same version and an identical snapshot: head 1, no version 2, cursor 4,
    outcome committed(1). All copies verify.
- **Corrupt object.** Garbage at hospital-b's digest key gave "stored bytes do not match the digest".
  It was not overwritten and not counted (2 regions, `NotDurable`). With a fourth destination the
  evidence was a/c/d. A differing manifest is not counted either.
- **Configuration refusals:** a duplicate hospital label, two labels for one directory or bucket, a
  witness destination, and fewer than 3 destinations. Private kinds (head, tail, optimizer,
  institution checkpoint) were refused with nothing written anywhere.
- **Concurrency.** Two threads replicating identical bytes behind a barrier both got identical
  evidence. In each region exactly one was "created" and one "existing", with one object. 8
  concurrent creators of one key gave exactly 1 creation.
- **S3 request behaviour** (double): 412 on an existing key, 409 retried twice then created,
  `BadDigest` on a wrong checksum, 503 surfaced, listing paginated (3 pages for 5 keys), location
  `s3://bucket@region` (us-east-1 when S3 reports None).
- **Cleanup** (4 combinations each):
  - Kept: the genesis and v1 Backbones, the consumed and the pending admitted updates, all verified in
    3 regions.
  - Collected: an unreferenced orphan and a two-region partial (collection count 1).
  - Fresh orphans stay for the grace period.
- **Cleanup racing a publisher:**
  - *Cleanup first:* admission with the old evidence was `REJECTED` (cursor 0, attempt open). The
    publisher saw `collected` with count 1, replicated again (3 created), rearmed with count 1 and was
    admitted.
  - *Publisher first:* condemnation was refused (referenced) and the copies kept.
  - *Inside the window between condemnation and deletion* (driven from cleanup's hook): admission and
    rearm were both `REJECTED` while the copies still existed. After the collection, a re-replicate,
    rearm with count 1 and admission succeeded.
  - *Interrupted:* with one region down, the digest stayed condemned (pending; the region is reported
    unlisted) and rearm was refused. The next run collected it.
- **etcd window.** A condemnation held between its decision and its transaction lost to an admission
  that landed meanwhile. Its one transaction failed, and it was redone as `REJECTED` (referenced).
- **Mutation check** (temporary patches outside the repo), each failure confined to its intended
  tests:
  - admission not blocked for collected digests: 10 failures;
  - condemnation ignoring references: 19 failures, including the preservation tests;
  - no hash verification: the 2 corrupt-digest tests;
  - etcd without read comparisons: the condemnation-window and C3 race regressions.

**Tests**
- Artifacts: 53 passed (39 offline, 14 on etcd).
- Control: 111 passed (51 on etcd: 40 contract + 7 collection + 4 regressions).
- Focused suites: 164 passed in each of 3 repeats. Without the binary: 99 passed, 65 skipped.
- Full suite with `MEDWEAVE_ETCD_BIN` set: 730 passed, 0 skipped.
- `contract.py` unchanged. Ruff is clean on all changed files.

**Not shown: live regional durability.** Real S3 buckets in ap-south-1 / ap-southeast-1 /
ap-northeast-1 / ap-southeast-2, cross-region behaviour and costs are pending explicit AWS
authorization (P1–P6).

**Still pending:** AWS runs (G1 two-region smoke, ten regional paths, P1–P6, live artifact
durability); T0.8 multi-process Flower smoke; first hosted CI run (needs an authorized push); T0.5
approval; Member 1 and Member 3 reviews; Docker Compose validation of the C2 harness. G2 stays open.

**Next:** T4.2, the cursor-driven session driver over the control and artifact stores; then C5.

## 2026-11-30 — Cursor-driven session driver over mTLS, etcd and three-region artifacts (T4.2)

**Done**
- `coordinator/session/`:
  - `driver.py`: `SessionPlan`, `logical_tasks` (task `r<round>-<owner>` per schedule turn, learning
    rate from the turn index) and `SessionDriver`. The driver assigns each attempt at the store's head
    and the owner's committed cursor, with the first unrecorded attempt number. It runs the provider and
    the owner, then `offer` replicates and admits the update and replicates and publishes the next
    Backbone. Owners settle from `ControlStore.outcome`. A lost provider is reassigned with
    `reassign_peer` under a fresh attempt; a lost owner is aborted and deferred. Lost hospitals settle
    and rejoin at round boundaries. Everything is recorded in `trace`.
  - `hospital.py`: `Hospital`, with per-site state directory, certificate and mutual-TLS split-step
    port. As provider it reads the parent Backbone from C4 by digest; as owner it trains from its
    committed checkpoint and stages; `reconcile` settles. Also `SiteLost` and `OwnerResult`.
  - `payload.py`: Backbone and update artifact bytes, loaded with `weights_only`.
- Small additions:
  - `ArtifactStore.read(digest)`: the first copy whose SHA-256 matches;
  - `SplitStepPeer.assignment`: the attempt open on the provider;
  - `etcd_namespace(hospitals)` fixture in `tests/unit/conftest.py`.
- **Tests:** `tests/unit/session/` (`session_world.py`, the in-process reference;
  `test_session_driver.py`: 6 session tests x {memory, etcd} plus 1 schedule test = 13). Plus one
  artifact read test x 2 region backends.
- The Flower path code is unchanged; `tests/unit/coordinator` (Flower session, roles, handlers) has 97
  passed. The multi-process Flower smoke is still T0.8.

**Command:** `MEDWEAVE_ETCD_BIN=$PWD/.medweave_local/c1/etcd/etcd-v3.6.17-windows-amd64/etcd.exe
venv/Scripts/python.exe -m pytest tests -q`

**Setup:**
- Four hospitals inst-1..inst-4, each with its own state directory, site certificate
  (`make_certs.sh --site`) and loopback mTLS port, and a temporary directory as its artifact region.
- Leader inst-3 throughout. Batch-v2, budget 2 batches of 4, base rate 1e-3 with cosine schedule.
- Control on memory and on the C2 five-voter etcd cluster (all 5 voters running, isolated namespace).
- Reference: the same logical tasks chained in process with `train_batches` (no transport, store or
  artifacts).

**Evidence** (each scenario on memory and on etcd)
- **Uninterrupted session** (2 rounds, 8 versions): Backbone, all four committed private checkpoints
  and cursors are bit-identical to the reference. Assignments were at base 0..7, with cursor 0 in round
  1 and 2 in round 2.
- **Admission is not commitment.** At each of 4 admissions the owner's cursor and committed checkpoint
  were unchanged, its staged file existed, the outcome was unknown and the head had not moved.
- **Provider loss after private staging** (decisive), trace on etcd:

  ```
  assigned      r1-inst-4 a1 inst-4 <- inst-1 base=3 cursor=0
  provider-lost r1-inst-4 a1 inst-4 <- inst-1 base=3   (owner had staged a1; update held back)
  assigned      r1-inst-4 a2 inst-4 <- inst-2 base=3 cursor=0
  refused       r1-inst-4 a1  admit superseded: attempt is superseded   (late reply of a1)
  admitted      r1-inst-4 a2
  published     r1-inst-4 a2 cursor=2 v4
  settled       r1-inst-4 a2 session-1/r1-inst-4/1: discarded, session-1/r1-inst-4/2: promoted
  rejoined      inst-1 cursor=2   (round boundary)
  ```

  - Attempt 2 had the same base, cursor, learning rate, budget and epoch as attempt 1. The owner-loaded
    and provider-loaded fingerprints were equal across the two attempts and differed from attempt 1's
    staged digest.
  - The late reply was refused with the control snapshot unchanged, while both attempts were staged
    and again after publication.
  - Store: a1 superseded / outcome aborted; a2 committed in v4.
  - inst-4's cursor appears in exactly two versions (2, then 4).
  - The final state equals the uninterrupted reference.
- **Provider lost mid-turn:** the provider's port was closed after it opened the attempt. The owner got
  `StepFailed` (UNAVAILABLE) and staged nothing. The task was reassigned and the final state equals the
  reference.
- **Owner lost after staging** (3 rounds):
  - r2-inst-2 a1 was assigned at cursor 2, then `owner-lost` (attempt aborted, outcome aborted), then
    deferred.
  - inst-2 was reachable again mid-round but stayed away. Its pending file, committed checkpoint and
    store cursor 2 were all unchanged at the end of round 2.
  - At the boundary it logged `rejoined inst-2 cursor=2 session-1/r2-inst-2/1: discarded`.
  - r3-inst-2 was assigned at cursor 2 (round-based would be 4) with the rate of schedule index 9.
  - Final cursors 6/4/6/6. The state equals the reference with r2-inst-2 skipped.
- **Owner lost after reporting:**
  - r1-inst-2 was published (v2) while inst-2 was away.
  - r2-inst-1's provider was reassigned to inst-3.
  - While away, inst-2's committed checkpoint was behind the store (none vs cursor 2), never ahead.
  - On return it promoted r1-inst-2/1 (committed(2)), resumed at cursor 2, and the state equals the
    reference with r2-inst-2 skipped.
- **Mutation check** (temporary plugins outside the repo). Each broken rule failed its targeted tests:
  - rate per attempt;
  - round-based cursor;
  - owner trains from staged state;
  - aborted contribution promoted;
  - promotion before the publish commits;
  - mid-round rejoin;
  - no reassignment.

**Tests**
- Session: 13 passed (7 on memory and units, 6 on etcd). Without the binary: 7 passed, 6 skipped.
- Session + artifacts + transport: 199 passed (179 passed, 20 skipped without the binary).
- Full suite with `MEDWEAVE_ETCD_BIN` set: 745 passed, 0 skipped.
- Ruff is clean on all changed files. The repository-wide findings are pre-existing, in files this
  change does not touch.

**Not shown:**
- Coordinator (leader) death and recovery from records: C5.
- Hosted control RPC between leader and hospitals.
- Hang-style provider failures with real deadlines (needs P5 measurements).
- Regional durability on AWS.

**Still pending:**
- AWS runs: G1 two-region smoke, ten regional paths, P1–P6, live artifact durability.
- T0.8 multi-process Flower smoke.
- First hosted CI run (needs an authorized push).
- T0.5 approval.
- Member 1 and Member 3 reviews.
- Docker Compose validation of the C2 harness.

G2 stays open.

**Next:** C5, recovery from authoritative records on leader change, before and after commit.

## 2026-11-30 — Coordinator death before and after commit, successor recovery from records (C5)

**Done**
- `coordinator/session/recovery.py`: `recover(driver)`, `adoption_refusal`, `Resolution`,
  `RecoveryReport`, plus a `recovered` trace event.
- `coordinator/session/driver.py`: `run(start)`, `publish_admitted`, `sequential_publication`.
- `coordinator/session/hospital.py`: `Hospital.staged_digest`.
- Control store: the `admitted(run, contribution_id)` read, added to the protocol, memory and etcd,
  with a shared `tests/unit/control/recovery_contract.py` bound to both. `contract.py` is unchanged.
- **Tests** (`tests/unit/session/`):
  - `test_recovery.py`: in process, both backends; the predecessor driver object stops at a barrier
    and its lease lapses (`expire_leader`).
  - `test_coordinator_death.py`: etcd; the coordinator is a separate OS process and is killed.
  - Harness: `coordinator_process.py`, `hospital_bridge.py`, and `successor()` in `session_world.py`.

**What was lost and what was simulated** (`test_coordinator_death.py`)
- **Lost:** the coordinator process. It held the leader lease (TTL 3 s, renewed every second by that
  process only), the `SessionDriver`, its artifact-store client, its etcd connection and its bridge
  connection. It was killed with `Popen.kill()` (TerminateProcess on Windows): no resignation, no
  cleanup.
- **Kept:** the four hospitals in the test process (state directories, staged and committed
  checkpoints, mutual-TLS split-step ports), their temporary artifact regions and the five-voter etcd
  cluster (all 5 running).
- **Harness:** the coordinator drove the hospitals over an authenticated loopback
  `multiprocessing.connection` (test harness, not a production protocol). Hospitals settle from their
  own etcd connection.
- **Barriers:** the coordinator reported and blocked at the driver's `admitted` point (after
  admission, before publication) or its `published` point (after etcd accepted the publication,
  before the owner was settled).

**Command:** `MEDWEAVE_ETCD_BIN=$PWD/.medweave_local/c1/etcd/etcd-v3.6.17-windows-amd64/etcd.exe
venv/Scripts/python.exe -m pytest tests -q`

**Evidence: process kill on the five-voter etcd cluster**
- Session: 2 rounds, batch-v2, loopback mTLS, temporary artifact regions. The task at the barrier is
  r2-inst-2 attempt 1: owner inst-2, parent v5, owner cursor 2.

| | Before commit (killed at `admitted`) | After commit (killed at `published`) |
|---|---|---|
| Old fence | inst-3 g1 epoch 1 | inst-3 g1 epoch 1 |
| First successor try | `LeadershipHeld` by the old fence | same |
| New fence | inst-1 g1 epoch 2, 2.41 s after the kill | inst-1 g1 epoch 2, 2.61 s after the kill |
| At takeover | attempt admitted; head v5; inst-2 cursor 2; committed checkpoint = the one it trained from; outcome unknown; staged file present | head v6 (published by inst-3 epoch 1); cursor 4; committed checkpoint still the old one (behind, not ahead); staged file present |
| Delayed old-leader writes | its pending publication: `StaleLeader`, snapshot unchanged | its publication replayed and an abort: both `StaleLeader`, snapshot unchanged |
| Recovery 1 | adopted: published v6 (parent 5, consumed r2-inst-2/1, cursor 2 → 4, published by inst-1 epoch 2); inst-2 promoted | committed: inst-2 promoted; v6 unchanged |
| Recovery 2 (new driver object) | committed, resume at task 6, nothing settled, snapshot unchanged | same |
| Continue | tasks 6–7; no v7 from the adoption; r2-inst-2 staged once in total | resumed at r2-inst-3; no attempt 2 for r2-inst-2; staged once, published once |
| Final vs uninterrupted reference | Backbone, all 4 private checkpoints and cursors equal | equal |

**Evidence: in process, memory and etcd** (`test_recovery.py`, 4 scenarios x 2 backends)
- The before- and after-commit cases as above, with recovery run twice.
- **Owner lost its staged state:** the admitted contribution was refused for adoption ("owner cannot
  show its staged state"). The task was rerun under the new epoch; attempt 1 was superseded and attempt
  2 committed in v6. The state equals the reference.
- **Coordinator stopped with an open attempt:** rerun; attempt 1 superseded, attempt 2 committed. The
  state equals the reference.

**Mutation check** (temporary plugin outside the repo). Each broken rule failed its targeted tests:
- no settlement during recovery;
- adoption without the owner's proof;
- rerunning a committed task;
- treating an open attempt as closed;
- never adopting.

**Tests**
- Session: 23 passed (`test_session_driver` 13, `test_recovery` 8, `test_coordinator_death` 2).
- Control: recovery reads 2 passed (memory and etcd).
- Full suite with `MEDWEAVE_ETCD_BIN` set: 757 passed, 0 skipped. It ran in 12 min 34 s; the machine
  was running about 3x slower than in the T4.2 session, and an unchanged T4.2 test was correspondingly
  slower.
- Ruff is clean on all changed files.

**G2 local criteria**
- *Evidence:* a short session on the five-member local cluster (T4.2, C5). It survives coordinator
  death before and after commit with one model transition. No owner checkpoint was ahead of the
  outcome, and the session ends equal to the uninterrupted reference.
- *Open:*
  - four sites + witness booting from a repeatable deployment (AWS P3/P4/P6; locally the Docker
    Compose validation of the C2 harness);
  - coordinator death combined with etcd voter loss;
  - restore into a fresh cluster generation (C6).

**Still pending:**
- AWS runs: G1 two-region smoke, ten regional paths, P1–P6, live artifact durability, the repeatable
  four-hospital + witness boot.
- T0.8 multi-process Flower smoke.
- First hosted CI run (needs an authorized push).
- T0.5 approval.
- Member 1 and Member 3 reviews.
- Docker Compose validation of the C2 harness.

G2 stays open.

**Next:** C6, backup restore into a fresh cluster generation; then T5.1.

## 2026-11-30 — Disaster restore from a real etcd snapshot into a fresh generation (C6)

**Done**
- **Control**:
  - etcd `generation` key, written by a cluster's first leader and compared inside every
    acquisition (`WrongGeneration` for a client configured for another generation);
  - `EtcdControlStore.establish_generation(previous, new)`: one transaction that checks the
    snapshot's generation, writes the new one and deletes the restored leader record;
  - `cluster_generation()`;
  - `MemoryCluster.backup()` / `MemoryCluster.restore(backup, generation)`.
- **etcd harness**:
  - `experiments/distributed/etcd_cluster/snapshot.py` (`etcdctl snapshot save`, `etcdutl snapshot
    status` / `restore` with a new cluster token, `--bump-revision 1000000 --mark-compacted`, and
    `endpoint status`);
  - `five_voter_cluster(..., restore_from=(etcdutl, snapshot))`.
- **Staging**: every promotion keeps an archived copy (`institutions/archive/<site>/`);
  `quarantine` (move aside, never delete) and `reinstate`.
- **`coordinator/session/restore.py`**: `reconcile_restored` (read-only on the control store),
  `verify_history`, the pending and archive quarantines, `belongs`, `latest_commit`, `assess`,
  `decide`, `apply`. `decide` is the project owner's BLOCK policy.
- **Driver**: `blocked` owners (they may provide, never own); recovery does not settle blocked sites.
- **Tests**: `tests/unit/session/test_restore.py` (8). `build_world(..., regions=)` sets how many
  artifact regions a test replicates to; `reference_session(..., fresh_before=)` was added.

**Command:** `MEDWEAVE_ETCD_BIN=$PWD/.medweave_local/c1/etcd/etcd-v3.6.17-windows-amd64/etcd.exe
venv/Scripts/python.exe -m pytest tests -q`

**Evidence: live snapshot restore** (`test_live_etcd_snapshot_restored_into_a_fresh_generation`)
- **Original cluster:** five voters at generation g1. Round 1 committed v1..v4. A real snapshot was
  taken with `etcdctl` at **revision 15** (25 keys, head v4). Then r2-inst-1 committed **v5** as
  attempt 2 after a provider loss. The original cluster was then killed and its root removed.
- **Restored cluster:** five new voters from that snapshot, with new cluster and member IDs and the
  revision bumped to **1,000,015**.
- **The hazard.** Before the restore step the restored cluster held the old leader record exactly
  (inst-3 g1 epoch 1, creation revision 2), and `check_fence(old fence, that record)` was HOLDS.
  `establish_generation("g1", "g2")` deleted it and set **g2**. Repeating it was a no-op.
- **Same hospital, new generation.**
  - A client configured for g1 was refused at acquisition (`WrongGeneration`).
  - inst-3, the same hospital that led before, was elected **g2 epoch 2** at revision 1,000,017.
  - The old fence (inst-3 g1 epoch 1 rev 2) and a forged fence carrying the live epoch and revision
    (inst-3 g1 epoch 2 rev 1,000,017) both failed their publication with `StaleLeader` /
    `WRONG_GENERATION`. The snapshot was unchanged.
  - The new leader then wrote (assignments and publications of the resumed session).
- **Reconciliation, before any training or promotion.** The control snapshot was unchanged and no
  observer events fired.
  - v0..v4 and four consumed updates were verified in at least 3 regions each.
  - The 2 post-snapshot artifacts (v5 Backbone, r2-inst-1/2 update) were reported as unreferenced.
  - inst-1: **ahead**, committed from r2-inst-1/2 at v5. Its latest commit in the restored history
    is r1-inst-1/1 at v1, cursor 2. Its archived backup of that commit was hash-verified.
  - Action: **roll back**. The ahead checkpoint was quarantined and the backup reinstated. The lost
    history's archived r2-inst-1/2 was also quarantined (asserted in the memory run). The other three
    sites were kept.
- **Resume.**
  - Recovery reported committed and resumed at task 4.
  - The restored session published a new v5 consuming r2-inst-1/1. The **number** and the **Backbone
    digest** are the same as the lost v5, yet the quarantined checkpoint still does not belong to the
    history (different contribution).
  - The final Backbone, all 4 private checkpoints and the cursors equal the uninterrupted reference.

**Evidence: admitted-but-unpublished boundary** (live etcd and memory; artifacts replicated to exactly
three regions)
- **Setup:** the snapshot was taken inside the `admitted` point of r2-inst-1/1 (snapshot **revision
  17**). The old coordinator then published v5 after the snapshot and died before settlement.
- **Three copies:**
  - restore listed r2-inst-1/1 as pending with verified copies inst-1/2/3, not as unreferenced; the
    post-snapshot v5 Backbone was unreferenced;
  - the owner's staged state was proven and kept, and all sites were kept;
  - recovery **adopted** it and published v5; the final state equals the reference.
- **One copy missing** (deleted from inst-1's region): pending copies inst-2/3 only. Recovery **reran**
  the task ("shared update verified in 2 regions") under attempt 2, which committed v5. The final
  state equals the reference.

**Evidence: in memory**
- **No backup:** with inst-1's archive removed, the action was **BLOCK**.
  - The ahead state was quarantined; inst-1 has no committed state and is the only blocked site.
  - Its cursor stayed at 2 before and after the session.
  - r2-inst-1 was deferred ("owner blocked: private state not reconciled") with no attempt recorded.
  - Everything else equals the reference without that task.
- **Staged work the restored store never admitted** was quarantined, not promoted.
- **Rollback branch:** same results as the live run.

**Finding.** Contribution ids repeat across a restore, because attempt numbers restart. A provider
that had served r2-inst-1/1 in the lost history refused it in the restored one. Hospitals now rejoin
with fresh serving state, and unproven pending and archived files are quarantined.

**What is exercised and what is not**
- **Exercised:**
  - old voters killed and their data removed;
  - a restored cluster with distinct IDs and ports;
  - old-generation clients and fences refused;
  - revisions bumped past the old cluster's.
- **Not exercised:**
  - DNS or endpoint cutover;
  - certificate rotation per generation;
  - network isolation of an old cluster that keeps running. Locally only configuration keeps clients
    off it.

**Mutation check** (temporary plugins outside the repo). Each was caught:
- version-number-only proof (2 tests);
- no archive quarantine;
- no pending quarantine;
- no generation check at acquisition (live);
- `establish_generation` as a no-op (live).

**Tests**
- Restore, recovery and coordinator death with live etcd: 18 passed (restore 8, recovery 8, death 2).
- Full suite with `MEDWEAVE_ETCD_BIN` set: 765 passed, 0 skipped on the rerun (the first run had 3 unexplained intermittent failures, see WORKLOG).
- **Intermittent, not explained.** The first full run (17 min, machine slow) had 3 failures. Two were
  `TestEtcdCollections` tests (`test_committed_and_admitted_digests_cannot_be_condemned`,
  `test_a_rearm_needs_a_finished_collection_and_the_count_it_observed`); the third was not captured
  (only the summary tail was kept). The control suite alone then passed (113), and the full rerun
  passed (765). The cause is not established; load-related etcd timeouts are a hypothesis, not a
  finding. Keep full output on the next full runs to catch it.
- Ruff is clean on changed files.

**Still pending:**
- AWS runs: G1 two-region smoke, ten regional paths, P1–P6, real artifact durability, the repeatable
  four-hospital + witness boot.
- T0.8 multi-process Flower smoke.
- First hosted CI run (needs an authorized push).
- T0.5 approval.
- Member 1 and Member 3 reviews.
- Docker Compose validation of the C2 harness.
- Coordinator death combined with etcd voter loss.

G2 stays open.

**Next:** T5.1, owner/provider slot reservation with a common lease.

## 2026-11-30 — Owner and provider slots under one lease; four owners overlap in process (T5.1)

**Done**
- `coordinator/control/slots.py`: `Role`, `Slot`, `Lease`, `LeaseCheck` and `check_lease` (the
  project owner's lease rule), plus `MemorySlotLedger` (reserve / renew / release / complete,
  `holder`, `live`, `snapshot`) on an injected clock.
- `coordinator/session/concurrent.py`: `round_assignments` and `run_concurrently`.
- `coordinator/session/hospital.py`: `batches-started` / `batches-finished` and `provider-step`
  events on `time.monotonic()`.
- `SessionDriver.next_attempt` is now public.
- **Tests:**
  - `tests/unit/control/test_slots.py` (15): 9 `check_lease` cases and 6 ledger tests, including a
    16-thread contention test that now fails if any thread raises.
  - `tests/unit/session/test_concurrency.py` (2): the four-way overlap and the expiry race.
- `session_world`: `plan(rounds, budget)`, `build_world(..., budget=)`, `isolated_attempt` and
  `FakeClock`.
- Fix found by the full suite: under batch-v2 the training loader draws from its own generator
  (`training_loader_at(..., generator)`, `turn_batches`). Regression test in
  `tests/unit/engine/test_randomness.py`.

**Commands**
- Targeted: `venv/Scripts/python.exe -m pytest tests/unit/control/test_slots.py
  tests/unit/session/test_concurrency.py -q -s`.
- Full: `MEDWEAVE_ETCD_BIN=... venv/Scripts/python.exe -m pytest tests -q -rf --tb=long`. Complete
  output and exit status are in `.medweave_local/logs/` (untracked); the file name is in
  `.medweave_local/logs/latest-t5.1`.

**Evidence: in-process G3 concurrency (local evidence only; not the G3 gate)** (one process, four hospitals, real loopback mutual TLS,
batch-v2, 4 batches per owner, memory control store; ring inst-1 → inst-2 → inst-3 → inst-4 → inst-1,
owner → provider, all from v0)
- **Four-owner overlap.** This is the run after the fix, on one monotonic clock, in ms relative to the
  first owner's first batch:

| Owner task | Batch work start | Batch work finish |
|---|---|---|
| r1-inst-1 | 0.3 | 209.4 |
| r1-inst-2 | 0.4 | 245.9 |
| r1-inst-3 | 0.0 | 209.8 |
| r1-inst-4 | 1.2 | 210.6 |

  The latest start (1.2) precedes the earliest finish (209.4): all four owners were in batch work
  together for **208.2 ms**. Every owner completed its training and its lease (4/4 `COMPLETED`). A
  barrier aligns the starts after every provider has opened its attempt; the overlap after it is real
  batch work. An earlier passing run, before the fix, gave 336.2 ms with the same fingerprints.
- **Per-site capacity:**
  - Each site provided for exactly one attempt and ran all 8 of its steps (4 Forward + 4 Backward):
    - inst-1: 55.9–201.2 ms
    - inst-2: 56.4–200.6 ms
    - inst-3: 55.8–240.6 ms
    - inst-4: 57.2–201.4 ms

    Each site's provider-step interval overlaps its own owner's batch work, so every site trained
    its own private layers while serving another owner's Backbone.
  - 40 ledger samples were taken at every batch and provider-step event. Every sample held at most
    one lease per slot, with both slots of each lease. 39 held all 8 slots under 4 distinct leases;
    the last came after some leases had completed.
  - A fifth reservation during the run (inst-1 owner + inst-3 provider) was `BUSY`.
  - After the run no slot was held and all 4 leases had completed.
- **Isolated references.** Each attempt was compared with the same assignment trained alone in process
  from the same starting state (fresh private state, v0 Backbone), by fingerprints of private state
  and Backbone update:
  - r1-inst-1: `46f781ec42e7` / `53236cd402a6`
  - r1-inst-2: `c765044da1af` / `96176958eb73`
  - r1-inst-3: `3136f7cc03a8` / `f3393fe1097b`
  - r1-inst-4: `9cde9a0025bc` / `39de8a8fe21c`

  All four are equal for the owner's reported digest, its staged file and the provider's update. The
  four attempts stayed open in the store; nothing was published (aggregation is T5.2).
- **Expiry race** (`FakeClock`, real hospitals):
  - A (r1-inst-1/1) reserved both slots, trained, staged and produced its update; its lease lapsed
    before it reported.
  - B (attempt 2) reclaimed both slots: the store superseded A, the provider opened B, and B trained
    and staged.
  - A's late renew, release and complete were each `REFUSED` (superseded, superseded); A could not
    collect the provider's update ("not the attempt open"); its offer was refused (`SUPERSEDED`).
  - Ledger and control snapshots were unchanged; B kept both slots, its open provider attempt and its
    staged digest; A never completed.
  - B completed and was published (v1). Settlement discarded A's staged state and promoted B's. B's
    private state and Backbone equal its isolated reference.
- **Ledger cases** (fake clock): both slots or neither; owner and provider roles independent per site
  (the full ring fits, a fifth does not); renewal extends; an expired lease cannot renew; release and
  complete work once; 16 contending threads never shared a slot (4 granted, 8 distinct slots, no
  thread errors).

**Full-suite failure, traced and fixed: a random-stream race in model construction**
- **Failure.** The first full run (`.medweave_local/logs/full-suite-t5.1-20261130T183314.log`: 1
  failed, 781 passed, exit status 1) failed
  `tests/unit/session/test_concurrency.py::test_four_owners_overlap_in_the_ring_within_capacity`
  at line 99. Attempt r1-inst-2's reported private digest equalled its staged digest (`37a3748f…`)
  but not the isolated reference (`ef83caea…`). The traceback is kept in that log and in
  `.medweave_local/logs/t51-diag/run12.log`.
- **Reproduction** (`.medweave_local/logs/t51-diag/`):
  - the test alone at default threads passed 15/15;
  - with one or two torch threads it failed 1/3, 1/8 and 1/8;
  - a standalone script running the ring and its references failed 10/40 trials at one thread.
  - Each failure hit one attempt, both private state and update.
- **Narrowing:**
  - The isolated reference was stable: one value per task across 60 trials.
  - The wrong values repeated exactly: r1-inst-2's `37a3748f…` recurred, and r1-inst-3's `64695c0e…`
    appeared twice. That is a shifted random stream, not numerical noise.
  - oneDNN was refuted as the cause: 4/30 failing trials with it on, 3/30 with it off.
  - Tracing every owner-side tensor (inputs, activations, Backbone output, gradients) put the
    divergence at the **initial private state**, before the first batch, in all 6 traced failures.
- **Cause.** Every `DataLoader` iterator draws a worker base seed from the process-wide generator
  unless it has its own (`torch/utils/data/dataloader.py:690`). With no workers, the value is unused.
  When one owner began its first batch while another was inside `seeded()` building its Head and
  Tail, the draw took values from the builder's seeded stream. In a two-thread experiment, iterating a
  loader alongside 300 seeded builds changed 105 of them; with its own generator, 0. A process-wide
  `bernoulli_` control changed 98; draws with explicit generators changed none.
- **Fix.** Under batch-v2, the training loader gets its own generator (`batch_generator("loader", …)`);
  round-v1 is unchanged, and its pinned legacy batch digest still holds. Regression test:
  `test_a_batch_v2_stream_draws_nothing_from_the_process_wide_generator` failed before the fix (RNG
  state changed at the first batch) and passes after.
- **After the fix:** 0/40 failing trials at one thread and 0/40 at eight threads, run in parallel.
  Before the fix, 17 of 100 trials failed (10/40, 4/30, 3/30).

**Not shown, separate milestones:** four-process overlap (T5.3), AWS overlap (T5.5), aggregation of the
concurrent contributions (T5.2). Also not measured: speedup, overlap without a start barrier, heartbeat
renewal.

**Tests**
- T5.1: 18 passed (slots 15, concurrency 2, loader regression 1).
- Full suite with `MEDWEAVE_ETCD_BIN` set, after the fix: **783 passed, 0 failed, 0 skipped, exit status
  0**, in 6 min 24 s (`.medweave_local/logs/full-suite-t5.1-20261130T191133.log`, complete output and
  exit status). The 5 warnings are third-party deprecations (typer/click, starlette, mlflow/sqlalchemy).
- Ruff is clean on all 7 changed Python files.
- The three intermittent failures from the C6 first run did not recur and remain **unexplained**.
  Two were etcd artifact-collection tests that build no models, so the construction race found here
  is not evidence for their cause.

**Still pending:**
- AWS runs: G1 two-region smoke, ten regional paths, P1–P6, live artifact durability, the four-hospital
  + witness boot.
- T0.8 multi-process Flower smoke.
- First hosted CI run (needs an authorized push).
- T0.5 approval.
- Member 1 and Member 3 reviews.
- Docker Compose validation of the C2 harness.
- Coordinator death combined with etcd voter loss.

G2 and G3 stay open.

**Next:** T5.2, same-base synchronous Backbone aggregation.

## 2026-11-30 — Same-base synchronous Backbone averaging: one window, one version (T5.2)

**Done**
- `coordinator/policy/`:
  - `spec.py`: `SyncFedAvgPolicy`, the per-run key, `run_policy` and `require_batch_v2`.
  - `fedavg.py`: `check_schema`, `reduce_backbone`, and `contribution_weights` / `WEIGHTING` (written
    by the project owner).
  - `window.py`: `AggregationWindow`, `WindowTerms`, `Screen`, `Closure`, `WindowState`.
- `coordinator/session/aggregation.py`: `SyncBackboneFedAvg`, `WindowOutcome`.
- `session_manifest(..., aggregation_policy=)`. The sequential publish path refuses synchronous runs,
  and `run_concurrently` refuses round-v1.
- **Tests** (56 new for T5.2, plus 1 fixture regression):
  - `tests/unit/policy/`: weights 8, reduce 13, window 15, policy spec 12;
  - `tests/unit/session/test_aggregation.py`: 8, on the T5.1 ring.
- `session_world.build_world(..., policy=)`.

**Commands**
- Focused: `venv/Scripts/python.exe -m pytest tests/unit/policy tests/unit/session/test_aggregation.py
  tests/unit/session/test_concurrency.py tests/unit/session/test_session_driver.py
  tests/unit/control/test_slots.py tests/unit/engine/test_randomness.py tests/unit/engine/test_manifest.py
  -q`.
- Full: `MEDWEAVE_ETCD_BIN=... venv/Scripts/python.exe -m pytest tests -q -rfs --tb=long`, with complete
  output and exit status in `.medweave_local/logs/` (untracked; the file name is in `latest-t5.2`).

**Evidence (aggregation correctness, in process; not an accuracy measurement)**
- **Unequal sample counts, hand-calculated.** Parent `[1, 0]`; four owners with these deltas:

| Owner | Delta | Samples |
|---|---|---|
| inst-1 | `[2, 1]` | 10 |
| inst-2 | `[-2, 2]` | 30 |
| inst-3 | `[4, -4]` | 20 |
| inst-4 | `[0, 3]` | 40 |

  - Weights 0.1 / 0.3 / 0.2 / 0.4, summing to exactly 1.0.
  - Merged `[1.4, 1.1]`, bit-equal to float32 1.4 and 1.1.
  - Equal-owner weighting would give `[2.0, 0.5]`, so this case tells the rules apart. T2.1's four
    equal 0.25 weights could not; that case is kept as a test that passes under every rule.
- **Delivery-order independence on the T5.1 ring.**
  - Setup: inst-1 → inst-2 → inst-3 → inst-4 → inst-1, owner → provider, real loopback mutual TLS,
    batch-v2, 4 batches per owner, 16 samples each, so the weights are 0.25.
  - Four owners trained concurrently from v0. 24 windows were opened on v0, one per permutation of the
    four replies, and each window was offered the replies in its order.
  - All 24 windows ended `PUBLISHED` with the identical version record. Identical merges make an
    identical publication, which the store records once.
  - The store has one transition (v0 → v1, no v2), consuming the four contributions in owner order.
  - The merged Backbone is bit-equal to T2.1's `average_backbone_deltas` over the same four updates
    with the same weights.
  - Cursors 0 → 4 for each owner, one advance each; all four attempts committed.
  - Each owner's settlement promoted exactly its own staged Head/Tail: its committed fingerprint equals
    its own reported `private_digest`, and the four are distinct.
  - The reduction alone, over all 24 orders of real Backbone tensors, gives identical bits.
- **Partial cohort at the deadline** (controllable clock, floor 3, deadline 60 s):
  - Round 1 merged all four (v1). In round 2, inst-1, inst-2 and inst-3 replied; the window stayed open
    until the clock reached the deadline (inclusive), then closed `DEADLINE` and published v2 on v1
    from those three, with weights over the three.
  - The v2 Backbone is bit-equal to the T2.1 reference over the three updates.
  - The excluded owner inst-4:
    - its round-2 attempt was aborted;
    - its cursor stayed at 4 while the others moved to 8;
    - settlement discarded its round-2 staged state, and its committed private checkpoint is unchanged
      from round 1.
  - inst-4's late reply was `LATE`, with the control snapshot and the head unchanged.
- **Below the floor:** two of four replies at the deadline gave `BELOW_FLOOR`. Nothing was published
  (head v0), all four pinned attempts were aborted, cursors stayed 0, every owner discarded its staged
  state, and a later reply was `LATE`.
- **Three distinct cases:**
  - **Identical redelivery** returns the recorded outcome: `ALREADY` (open, not yet committed) before
    the publication, `ALREADY` committed in v1 after it. The control store was unchanged both times.
  - **Conflicting or second attempt:** the same contribution id with a different private digest is a
    `CONFLICT`; attempt 2 of a pinned task is `NOT_ELIGIBLE`. Neither wrote a control record or an
    artifact copy. The publication consumed inst-1 once (attempt 1), and the merge equals the
    reference of the four original updates.
  - **Stale parent:** a delayed window on v0 that had accepted three replies closed at its deadline
    after another window had published v1. Its publish was refused (`PARENT_MOVED`) and the window
    abandoned. The control snapshot was unchanged, the head stayed v1 with the other window's
    Backbone, and there was no v2.
- **Window on a fake clock:**
  - an arrival exactly at the deadline is late and closes the window;
  - frozen ids do not change after closing;
  - a window publishes at most once;
  - mixed parents or budgets, two attempts of one owner, and a floor above the owners are refused at
    opening.
- **Reduction:**
  - schema refusals: missing, unknown, wrong shape, wrong dtype, non-finite;
  - weight refusals: missing owner, sum not 1, zero, not a float;
  - batch-norm `num_batches_tracked` kept at parent + budget when all updates agree, refused when one
    differs;
  - the parent tensors are not modified.

**Full-suite failure, traced to a test-fixture lease leak (not T5.2 code)**
- **First full run** (`.medweave_local/logs/full-suite-t5.2-20261130T205022.log`: 1 failed, 838 passed,
  exit status 1) failed
  `tests/unit/session/test_session_driver.py::test_a_provider_lost_after_the_owner_staged_is_retried_from_committed_state[etcd]`
  at line 156, `assert control.snapshot() == after`. The traceback is also kept in
  `.medweave_local/logs/t52-fail-provider-lost.txt`.
  - Only the etcd revision differed (69 against 68); every record was identical. The refused offer had
    written nothing.
  - That T4.2 path is untouched by T5.2.
- **Cause.** The revision is cluster-wide, and every test module shares one five-voter cluster.
  - Closing a store stops its keepalive but leaves its leader key's lease (TTL 10 s) to expire later.
  - `72[etcd]`'s leader key would expire about 10 s after its teardown, which falls inside
    `104[etcd]`.
  - Experiment on a real cluster (`.medweave_local/logs/t52-lease-leak.log`): after `close()`, the
    revision moved 2 → 3 after 10.3 s with no client writing; after `resign`, it stayed unchanged for
    12 s.
  - The exact timing in the failing run was not reproduced.
- **Fix** (`tests/unit/conftest.py`). `EtcdBackend.close` revokes its namespace's live leader lease at
  teardown (best-effort when the cluster has no quorum) and is idempotent.
- **Regression test.** `test_a_closed_backend_leaves_no_leader_lease_to_expire_inside_a_later_test`
  checks that after close the leader key is gone at once and the revision moved by exactly that one
  deletion. It failed against the old fixture (the key was still there) and passes now.
- **C6's three intermittent failures.** Two of them (`TestEtcdCollections`) assert `unchanged(...)`,
  the same whole-snapshot comparison, on a shared cluster. They are consistent with this mechanism, but
  their tracebacks were not kept, so they stay listed as not confirmed.

**Not shown:** accuracy (T2.1's −9.93-point result stays attached to `523a251`), four-process overlap
(T5.3), AWS overlap (T5.5), a durable window across leader loss, and provider replacement inside a
window.

**Tests**
- Focused, final, with `MEDWEAVE_ETCD_BIN` set: **124 passed, exit status 0**
  (`.medweave_local/logs/focused-t5.2-20261130T211311.log`). An earlier focused run without the binary gave
  118 passed, 6 skipped (the etcd-gated tests), exit status 0.
- Full suite with `MEDWEAVE_ETCD_BIN` set:
  - first run: 1 failed, 838 passed, exit status 1 (the lease leak above);
  - after the fixture fix: **840 passed, 0 failed, 0 skipped, exit status 0** in 7 min 15 s
    (`.medweave_local/logs/full-suite-t5.2-20261130T210528.log`, complete output and exit status).
  - The 5 warnings are third-party deprecations.
- Ruff is clean on all changed Python files.
- Before the weights were written, all 56 new tests passed with each candidate rule (samples, owners)
  patched in from a scratch plugin outside the repo, so the tests distinguish the rules and do not
  assume one.

**Still pending:**
- AWS runs: G1 two-region smoke, ten regional paths, P1–P6, live artifact durability, the four-hospital
  + witness boot.
- T0.8 multi-process Flower smoke.
- First hosted CI run (needs an authorized push).
- T0.5 approval.
- Member 1 and Member 3 reviews.
- Docker Compose validation of the C2 harness.
- Coordinator death combined with etcd voter loss.
- C6's three intermittent failures: consistent with the lease leak fixed here, not confirmed.

G2 and G3 stay open.

**Next:** T5.3, the localhost four-process concurrent run (the four-process overlap milestone). T5.5,
AWS overlap, stays open.

## 2026-12-01 — Four hospital processes on localhost: slot leases and aggregation windows in etcd (T5.3)

**Done**
- **Durable aggregation window** (both backends):
  - `WindowRecord`; `open_window`, `freeze_window`, `window`, `window_remaining` on `ControlStore`;
  - rules `check_open_window`, `check_freeze_window`, `window_cohort`; `check_publish` consumes exactly
    the frozen cohort; `check_admit` refuses a frozen window;
  - etcd: a window record, plus a deadline key bound to a lease granted for the deadline; the memory
    cluster takes an injected clock.
- `coordinator/control/etcd_slots.py`: `EtcdSlotLedger`; `slots.SlotLedger` protocol.
- `SyncBackboneFedAvg.open` / `.recover`: the deadline is asked of the store; recovery is from records;
  an `on_frozen` hook. `AggregationWindow.close_at_deadline`, `restore`, `adopt`.
- `experiments/distributed/four_process/` (`common`, `bridge`, `hospital_main`, `coordinator_main`,
  `harness`, `__main__`).
- `tests/unit/conftest.py`: teardown revokes every lease of a namespace.
- **Tests:**
  - window contract × 2 backends (`window_contract.py`);
  - etcd: natural deadline expiry, a second client reading the original deadline, and lease teardown;
  - `test_etcd_slots.py` (6);
  - `test_aggregation.py`: successor keeps the original deadline, delayed coordinator adopts the
    recorded cohort;
  - `test_four_process.py` (2).

**Commands**
- **Reproduce** (real PathMNIST partitions, seed 0; certificates from `make_certs.sh --site inst-1 ..
  --site inst-4`):

      MEDWEAVE_ETCD_BIN=<etcd.exe> venv/Scripts/python.exe -m experiments.distributed.four_process \
        --data-dir .medweave_local/t21-data --certs .medweave_local/t53/certs \
        --out .medweave_local/t53/run-<timestamp> --budget 32 --scenario both

  The recorded run: `.medweave_local/t53/run-20261201T103016/`, holding `evidence.json` (the command,
  layout, calibration, timeline, outcomes, reference), `overlap/trace/<site>.jsonl` and
  `kill/trace/<site>.jsonl` (every hospital event with pid and time), the coordinator report
  `*.report.jsonl`, and the per-process configs and logs. Exit status 0.
- **Live tests:** `MEDWEAVE_ETCD_BIN=... venv/Scripts/python.exe -m pytest tests/unit/session/test_four_process.py -s`
  (synthetic data, 4 batches).

**Evidence: four-process overlap** (recorded run; real PathMNIST, 32 batches per owner, batch 4,
batch-v2, one torch thread per hospital, sample-weighted policy, the T5.1 ring)
- **Processes** (all distinct, 11):

| Process | PID |
|---|---|
| Launcher | 119048 |
| Coordinator | 121532 |
| inst-1 | 120644 |
| inst-2 | 119952 |
| inst-3 | 120340 |
| inst-4 | 120716 |
| etcd voters | 119612, 120172, 120580, 119724, 120008 |

  Each hospital's trace events carry only its own pid.
- **Timing basis.** Every hospital process reports `time.monotonic()` as `QueryPerformanceCounter()`.
  Calibration took the fastest of 40 round trips per process (offset / ±bound, in µs):

| Hospital | Before | After |
|---|---|---|
| inst-1 | −0.9 / 65.0 | −1.7 / 40.1 |
| inst-2 | 10.8 / 69.0 | −1.8 / 24.1 |
| inst-3 | 0.6 / 25.5 | 0.0 / 32.1 |
| inst-4 | −0.3 / 20.6 | 0.1 / 30.7 |

  Every offset was within its bound, so the four processes share one clock basis to within 69 µs.
- **Owner batch work and provider steps** (ms from the first owner's first batch; lease ids are etcd
  lease ids):

| Hospital | Owner batch work | Provider steps (first–last, count) | Owner-slot lease | Provider-slot lease (serving) |
|---|---|---|---|---|
| inst-1 | 5.9–1035.1 | 216.8–1062.9, 64 | …233630 | …233639 (r1-inst-4) |
| inst-2 | 3.8–2534.4 | 215.2–1021.9, 64 | …233633 | …233630 (r1-inst-1) |
| inst-3 | 0.0–1071.2 | 217.4–2521.0, 64 | …233636 | …233633 (r1-inst-2) |
| inst-4 | 3.8–1074.8 | 216.2–1057.3, 64 | …233639 | …233636 (r1-inst-3) |

  The lease ids in full are 2903592711706233630, 2903592711706233633, 2903592711706233636 and
  2903592711706233639.
  - **All four owners were in batch work together from 5.9 ms to 1035.1 ms: 1029.1 ms (±0.07 ms).**
  - Each site served one attempt with all 64 steps while training its own.
  - inst-2 finished last because its provider, inst-3, served its last steps late (2521.0 ms).
- **Same-work reference.** Each attempt was trained alone in the launcher at one thread from v0, and
  merged with T2.1's sample-weighted delta average (128 samples each, weights 0.25).
  - The window closed `COMPLETE` and published v1.
  - The merged Backbone (`7676858683fe…`) equals the reference.
  - Every private checkpoint equals its reference (inst-1 `85e45f7f0175…`, inst-2 `e76fab94853e…`,
    inst-3 `a98d80fa0746…`, inst-4 `c69a86f00bf4…`).
  - Every cursor is 32.
- The live test repeated this on synthetic data (4 batches): 137.7 ms all-four overlap, offsets ≤ 1.6 µs
  within bounds of 19.7–32.9 µs, every match true.

**Evidence: coordinator death between freeze and publication** (recorded run; floor 3, deadline 15 s,
inst-4's reply withheld)
- The window opened before training. The coordinator offered inst-1, inst-2 and inst-3, waited for etcd
  to end the deadline lease, and froze `deadline` with those three. Its `on_frozen` barrier then
  reported and blocked, before any merge or publication, and the launcher killed it (pid 123632,
  `Popen.kill`). Nothing was published at that point (head v0).
- The leader lease lapsed after 3.27 s. inst-1 took a fresh fence (epoch 2, old epoch 1), and
  `SyncBackboneFedAvg.recover` read the window back from etcd. It is identical to what the dead leader
  reported: parent 0, the same four pinned attempts, closure `deadline`, frozen
  `r1-inst-1/1, r1-inst-2/1, r1-inst-3/1`.
- The successor published v1 once, consuming exactly that cohort, with inst-4 excluded and aborted.
- **Late contribution:** inst-4's update, fetched from its provider process, was `LATE` ("window
  published (deadline)"), with the control-store snapshot unchanged.
- **Replay:** a second `recover(...).close_if_due()` ended `PUBLISHED` on the same version, and a
  direct re-publish of the head's publication was `ALREADY`. The store was unchanged both times.
- **Result:** versions are exactly [0, 1]. Cursors are inst-1..3 = 32 (one advance each) and inst-4 = 0.
  Settlement promoted inst-1..3 and discarded inst-4. The merged Backbone (`e279ae30c687…`) and the
  three private checkpoints equal the same-work reference of those three. inst-4 has no committed
  checkpoint.
- **The deadline without a freeze before death:**
  - memory store: a successor 40 s into a 60 s window reads 20 s left; reopening leaves it at 20 s; it
    publishes the three accepted contributions at the original deadline under its own fence;
  - etcd: a second client reads about 5 s left of an 8 s deadline opened 3 s earlier, and reopening is
    `ALREADY`.

**Found on the way**
- The slot ledger's completion records were not JSON, so `snapshot()` of the namespace failed. They
  are JSON now.
- etcd reports an ended lease as TTL 0 slightly before it deletes the key, so a freeze read "time left
  0" while the key still existed. "Passed" now means the lease has ended, which cannot be undone.
- The first focused live run (`.medweave_local/logs/focused-t5.3-20261201T103122.log`: 254 passed, 1
  error, exit status 1) errored at setup of
  `test_four_process.py::test_a_successor_publishes_the_frozen_cohort_once_after_the_coordinator_dies_before_publication`:
  a `PermissionError` reading `ready/inst-2.json`. On Windows the launcher opened the file at the instant
  the hospital renamed it into place. The launcher now retries the read until it gives a whole record.
  The traceback is kept in `.medweave_local/logs/t53-focused-error.txt`.
- The CLI's first two attempts failed before starting anything (output directory not created; relative
  paths), leaving `.medweave_local/t53/run-20261201T102929*` and `run-20261201T102950*`. An automated
  safety check blocked removing them, so they are still there.

**Not shown:** AWS overlap (T5.5), speedup, a deadline across an etcd leader change, cross-host clock
bases, provider replacement inside a window (G4), and a coordinator killed while it is still admitting.

**Tests**
- Focused live (control, policy, session) with `MEDWEAVE_ETCD_BIN` set, after that fix: **255 passed, exit
  status 0** (`.medweave_local/logs/focused-t5.3-20261201T103525.log`; its four-process overlap on
  synthetic data was 119.9 ms).
- Full suite with `MEDWEAVE_ETCD_BIN` set: **877 passed, 0 failed, 0 skipped, exit status 0** in 6 min 34 s
  (`.medweave_local/logs/full-suite-t5.3-20261201T103928.log`, complete output and exit status). The 5
  warnings are third-party deprecations.
- Ruff is clean on all 25 changed Python files.

**Still pending:**
- AWS runs: G1 two-region smoke, ten regional paths, P1–P6, live artifact durability, the four-hospital
  + witness boot.
- T0.8 multi-process Flower smoke.
- First hosted CI run (needs an authorized push).
- T0.5 approval.
- Member 1 and Member 3 reviews.
- Docker Compose validation of the C2 harness.
- Coordinator death combined with etcd voter loss.
- C6's intermittent failures: consistent with the lease leak, not confirmed.

G2 and G3 stay open.

**Next:** T5.4, the second model adapter and incompatible-contribution rejection. T5.5, the AWS overlap
run, stays open.

## 2026-12-01 — Two model presets end to end; incompatible contributions refused before admission (T5.4)

**Done**
- `coordinator/engine/adapters.py`:
  - `ModelAdapter` (id, version, config);
  - presets `PATH_CNN_V1` = `path_cnn_v1-group` v1 (the default, equal to `MODEL_CONFIG`) and
    `PATH_CNN_V2` = `path_cnn_v2-group` v1;
  - `resolve`, and `adapter_of(manifest)`, which checks the manifest's shared tensors and boundaries
    against the preset (`AdapterError`).
- `session_manifest(..., adapter=)` pins the preset's id, version, schema and boundaries. Genesis uses
  `adapter_of`.
- `load_institution(..., model)`.
- `Hospital(manifests=)` with `run_model`: the preset and split-step schema come from the run's
  manifest for provide, own and checkpoint loading. An assignment naming another manifest is refused.
- `SyncBackboneFedAvg.offer` now refuses, before anything is replicated or admitted:
  - an assignment of another manifest;
  - an assignment the store did not record for that attempt.
  The schema check from T5.2 remains.
- **Four-process harness:**
  - `--adapter v1` or `v2`; only the coordinator is configured with the preset;
  - hospitals read the manifest from etcd (`manifests=store.run`);
  - the coordinator reports the manifest it pinned;
  - the bridge has a `layout` call (conv layers of the committed private checkpoint);
  - the reference trains with the launcher's preset;
  - the evidence compares the conv layers of the published Backbone and of every private checkpoint
    with the preset's.
- **Tests:**
  - `tests/unit/engine/test_adapters.py` (9);
  - `tests/unit/session/test_incompatible.py` (3);
  - `test_four_process.py` overlap parametrized over v1 and v2 (2 jobs) plus the kill run;
  - `session_world`: `build_world(adapter=)`, hospitals with `manifests=`, `train_alone`.

**Adapter identities**

| Preset | Adapter id, version | Manifest id (four-process run) | Backbone convs / params | Head convs / params | Tail params | Cut shapes |
|---|---|---|---|---|---|---|
| v1 | `path_cnn_v1-group`, `1` | `79340f2c9c88…` | 2 / 92,736 | 1 / 960 | 1,161 | 32×14×14, 128×7×7 |
| v2 | `path_cnn_v2-group`, `1` | `f8da37411c33…` | 4 / 277,632 | 2 / 10,272 | 1,161 | 32×14×14, 128×7×7 |

The v1 manifest built by `session_manifest` has the same id as before T5.4 (test). The two presets
have equal `StepSchema`s and different shared-tensor schemas.

**Commands**
- **Real-data jobs, one per preset** (PathMNIST partitions, seed 0, 16 batches per owner, batch 4,
  batch-v2, sample-weighted sync policy, floor 3, one torch thread per hospital, the T5.1 ring):

      MEDWEAVE_ETCD_BIN=<etcd.exe> venv/Scripts/python.exe -m experiments.distributed.four_process \
        --data-dir .medweave_local/t21-data --certs .medweave_local/t53/certs \
        --out .medweave_local/t54/<preset>-run-<timestamp> --budget 16 --adapter <v1 or v2> --scenario overlap

  The runs: `.medweave_local/t54/v1-run-20261201T111020/` and `.medweave_local/t54/v2-run-20261201T111035/`
  (`evidence.json`, traces, coordinator report). Console output and exit status (0 each) are in
  `.medweave_local/logs/t54-cli-v1-20261201T111020.log` and `t54-cli-v2-20261201T111035.log`.
- **Live tests:** `MEDWEAVE_ETCD_BIN=... venv/Scripts/python.exe -m pytest tests/unit/session/test_four_process.py -s`
  (synthetic data, 4 batches; 3 passed, exit status 0, `.medweave_local/logs/t54-four-process-*.log`).

**Evidence: each preset end to end** (separate jobs: own five-voter cluster, own processes, own namespace)

| | v1 job | v2 job |
|---|---|---|
| Coordinator's pinned manifest | `path_cnn_v1-group` v1 | `path_cnn_v2-group` v1 |
| Distinct pids (launcher, coordinator, 4 hospitals) | 231236, 124500, 227580 / 206288 / 232832 / 224904 | 237652, 229204, 218832 / 200652 / 219128 / 221864 |
| Clock offsets (max, all within bound) | 1.9 µs | 1.1 µs |
| All-four owner overlap | 402.2 ms | 497.5 ms |
| Window | complete, published v1, none excluded | complete, published v1, none excluded |
| Published Backbone = same-work reference | `7e53e1f91b54…` = reference | `1143bc04ea33…` = reference |
| Private checkpoints = reference | all 4 | all 4 |
| Cursors | 16 each | 16 each |
| Published Backbone conv layers | `layers.0` 64×32×3×3, `layers.4` 128×64×3×3 | `layers.0` 64×32, `layers.3` 64×64, `layers.7` 128×64, `layers.10` 128×128 (3×3) |
| Committed Head conv layers (every site) | `layers.0` 32×3×3×3 | `layers.0` 32×3×3×3, `layers.3` 32×32×3×3 |

- Each reference was trained alone in the launcher from that job's v0, at one thread, with the
  launcher's preset, not the one the processes resolved. Each was merged with T2.1's sample-weighted
  delta average (64 samples each).
- The v2 job's layers come from the published artifact and from each hospital's committed checkpoint,
  so a v1 run under a v2 label would fail the `layers` match. The test asserts 4 Backbone and 2 Head
  convs for v2, against 2 and 1 for v1, from literals rather than from the preset.
- **A hospital that ignores the manifest.** Forcing `Hospital.run_model` to v1 made the v2 job fail:
  the provider cannot load the v2 parent, and nothing is published. The test failed (restored after).

**Evidence: incompatible contributions** (`test_incompatible.py`; memory store; four v2 owners trained
concurrently; window open on v0; reasons printed in `.medweave_local/logs/t54-incompatible-20261201T111205.log`)
- **A valid v1 contribution offered to the v2 window.** The v1 run's own assignment, result and
  update have the same run, task and attempt ids as the v2 contributions. All four were refused
  `REJECTED`, with "assignment is for manifest 989f22c34ae5, the run's is 2de0e5b9754f".
- **A valid v2 assignment with a correctly hashed artifact holding a v1 Backbone.** The base version is
  right, and the cut shapes and boundaries are equal. All four were refused `REJECTED`, with
  "tensors do not match the schema: missing ['layers.10.bias', … ], unknown ['layers.5.bias', …]".
- **After each refusal:**
  - the control-store snapshot is identical to before (no attempt admitted, no window change);
  - the artifact regions hold the same files (nothing replicated);
  - `admitted(...)` is None for every contribution id;
  - head is v0 and version 1 does not exist;
  - every cursor is 0;
  - reconcile promoted nothing, and no hospital has a committed checkpoint.
- **Then the same window took the four valid v2 contributions** and published v1:
  - cursors are 4 each;
  - every committed private checkpoint equals its attempt's digest;
  - the published Backbone equals the sample-weighted merge of the four attempts trained alone with
    the v2 preset (`train_alone`), whose private and update fingerprints also match;
  - parent and published Backbone have 4 convs.
- **A v2 hospital asked to provide or own a v1 assignment** raised "names manifest" before building
  any model, and has no committed checkpoint.
- **Each guard is decisive** (mutation checks, code restored afterwards):
  - with the manifest check off, test 1 fails: the v1 contribution is still refused, but by schema;
  - with the schema check off, test 2 fails: the v1 Backbone was `ACCEPTED` into the v2 window.

**Flower baseline:** `coordinator/flower_app/` and `split_learning/` are unchanged, and the v1 manifest
id is unchanged. `tests/unit/coordinator` (Flower session, roles, handlers): 97 passed, exit status 0
(`.medweave_local/logs/t54-flower-20261201T110918.log`). The multi-process Flower smoke is still T0.8.

**Not shown:** a second preset on AWS (T5.5); presets other than these two; a preset change inside a
run (refused by construction: the manifest is fixed); mixed-preset evaluation.

**Tests**
- Focused live (engine, control, policy, session) with `MEDWEAVE_ETCD_BIN` set: **352 passed, exit
  status 0** (`.medweave_local/logs/t54-focused-20261201T110438.log`).
- Full suite with `MEDWEAVE_ETCD_BIN` set: **890 passed, 0 failed, 0 skipped, exit status 0** in 6 min 56 s
  (`.medweave_local/logs/full-suite-t5.4-20261201T111313.log`, complete output and exit status). The 5
  warnings are third-party deprecations.
- Ruff is clean on all 15 changed Python files (`.medweave_local/logs/t54-ruff.log`, exit status 0).

**Still pending:**
- AWS runs: G1 two-region smoke, ten regional paths, P1–P6, live artifact durability, the four-hospital
  + witness boot, T5.5 (explicit yes before any spend).
- T0.8 multi-process Flower smoke.
- First hosted CI run (needs an authorized push).
- T0.5 approval, now also covering the adapter ids and `path_cnn_v2_config` in the manifest contract.
- Member 1 and Member 3 reviews.
- Docker Compose validation of the C2 harness.
- Coordinator death combined with etcd voter loss.
- C6's intermittent failures: consistent with the lease leak, not confirmed.

G2 and G3 stay open.

**Next:** T5.5, the four-region AWS overlap run. It needs explicit spend authorization before any
`tofu apply` or resource creation.

## 2026-12-01 — T5.5 readiness: the cross-host path, the deployment, the regional evidence, T0.8 closed

Scope: local preparation and non-billable, read-only preflight only. **Nothing was provisioned, nothing
was spent, nothing was pushed.** This machine has no AWS profile or credentials (`~/.aws` holds only an
empty SSO cache) and boto3 is not installed, so no account-specific call ran. The full record, including
the first billable request, is in `docs/distributed/aws-readiness.md`.

**Done**
- **Cross-host path** (`coordinator/agent/`):
  - `SiteAgent` / `serve_agent`: mutual-TLS gRPC with JSON-header frames and no pickle. `Provide`/`Own` are
    taken only from the live leader, for the recorded `open` assignment of its epoch; updates and region
    writes come from the leader only; reads come from any hospital.
  - `RemoteSite` and `RemoteRegionStore`.
  - `Deployment` / `Host` records.
  - `site_main` (one hospital host, its region as a directory or its S3 bucket).
  - `coordinator_main` (on the leader's host).
  - `FileAudit`.
- **etcd over mutual TLS:** `EtcdTLS` / `etcd_channel` for `EtcdControlStore` and `EtcdSlotLedger`
  (plaintext stays the default for the local harnesses), and `infra/pki/make_etcd_certs.sh`, a separate CA.
- **Smaller changes:**
  - `Hospital(listen=, advertise=)`;
  - `coordinator/session/round.py`, one round shared by the T5.3 harness (refactored onto it) and the
    cross-host coordinator;
  - `four_process.harness.reference(settings=)`;
  - `transport_bench.OwnerClock` works without a local peer.
- **Two-region smoke:** `experiments/distributed/remote_turn.py` (provide / own / compare / local) and
  `site_bundle.py`.
- **Cross-host rehearsal:** `experiments/distributed/cross_host/` (`etcd_tls.py`, `launcher.py`,
  `__main__.py`).
- **Overlap bound and AWS checks:** `overlap_bound.py` (with `check_slew`); `aws_preflight.py` (P1) and
  `aws_inventory.py` (P2), both read-only with injected clients.
- **OpenTofu:** `infra/tofu/modules/{region,node,peering,budget}`, `infra/tofu/deployment` (`smoke-2r`,
  `full-4r`), `.gitignore`, and a provider lock.
- **Tests:**
  - `tests/unit/agent/test_site_agent.py` (6);
  - `tests/unit/session/test_cross_host.py` (1, live);
  - `tests/unit/transport/test_remote_turn.py` (3);
  - `tests/unit/session/test_overlap_bound.py` (6);
  - `tests/unit/experiments/test_aws_scripts.py` (5).

**One assignment, traced.** See aws-readiness.md §2: twelve hops from leadership to private settlement.
Each dependency was named and replaced:
- the plaintext loopback etcd;
- the shared `regions/` directory;
- the pickled loopback bridge and its authkey in a shared `ready/` directory;
- the `127.0.0.1` split-step address;
- same-host process start, kill and calibration.

What remains same-host, by design of the rehearsal: one CPU and one clock; the operator reads region
directories and computes the reference; local member certificates also name 127.0.0.1.

**Evidence: cross-host rehearsal** (`.medweave_local/t55/cross-host-20261201T120335/evidence.json`; log
`.medweave_local/logs/t55-cross-host-20261201T120335.log`, exit 0; real PathMNIST, 4 batches, v1)
- **Hosts:** inst-1..4 on 127.0.0.11–14 and the witness on 127.0.0.15. There are five TLS etcd voters,
  four `site_main` processes (pids 380292, 380356, 380336, 380372) and `coordinator_main` on inst-3's host
  (pid 381056).
- **Outcome:** published v1, `complete`, all four included. Object `71d47a8cf6ea…`, SHA-256 verified, is
  in all four regions. The published Backbone, the four private checkpoints, the cursors (4 each) and the
  Head layer layout equal the same-work reference. All four settled `promoted`.
- **Isolation (from each process's `open` audit):**
  - every site opened only files in its own host directory: its own pair and CA, its own shard and the
    manifest, its own etcd client pair, its own region, and its own committed and pending checkpoints;
  - the coordinator opened only inst-3's certificates, etcd pair and its report;
  - no region holds a file outside `runs/cross-host-1/`.
- **Witness:** its directory holds `etcd/ca.crt`, `etcd/members/witness-w.*`, `etcd-data/` and `etcd.log`.
  The keyspace held 25 records, all JSON, the largest 1,401 bytes.
- **Refusals:**
  - etcd without TLS: `UNAVAILABLE`;
  - etcd with a split-step certificate: `UNAVAILABLE`;
  - an agent with the witness's certificate: handshake refused;
  - `Provide` from a non-leader hospital: `PERMISSION_DENIED`.
- **First attempt:** the voters never became healthy (`.medweave_local/t55/cross-host-20261201T120040`,
  exit 1). etcd's peer client-cert check compares the dialling member's source address (127.0.0.1 on one
  machine) with its certificate. Local member certificates now also name 127.0.0.1; on AWS a member dials
  from its own private address.

**Evidence: two-region smoke rehearsal** (`.medweave_local/t55/smoke-local-20261201T114251/smoke.json`,
log `.medweave_local/logs/t55-smoke-local-smoke-local-20261201T114251.log`, exit 0)
- **Setup:** owner inst-1 and provider inst-2 as separate processes, each from its own bundle; the
  provider bound to 127.0.0.3. Real shards, v1, 12 batches of 64, 2 threads.
- **State:** the update (`9e620a898217…`) and the private state (`54af199a5c6a…`) are hash-identical to
  the in-process reference (max |Δ| 0).
- **Measurements:**
  - TCP RTT p50 0.30 ms, p95 14.7 ms (20 samples);
  - channel setup 55.0 ms;
  - Forward p50 63.4 ms, p95 94.7 ms; Backward p50 71.0 ms, p95 82.8 ms;
  - provider compute: Forward p50 11.1 ms, Backward p50 16.6 ms;
  - 3,211,443 bytes owner→provider and 3,211,439 bytes back per batch (3,211,264 of them tensor bytes).
- **Isolation:** the owner opened its own pair, shard and manifest only. The provider opened its own pair
  only, and no data.
- **First attempt:** the owner failed writing its output, because the output directory did not exist
  (`smoke-local-20261201T114213`); the turn itself had completed. Fixed by creating it.

**T0.8 closed** (`.medweave_local/t55/t08/run_t08.sh`; logs
`.medweave_local/logs/t08-flower-smoke-20261201T113901.log` and
`t08-flower-smoke-20261201T114515-repeat.log`)
- **Setup:** WSL Ubuntu (Linux 6.18, 24 CPUs), a clean clone of `7a3696b`, a Linux venv (Python 3.12.3;
  torch 2.15.0+cpu, flwr 1.43.0, numpy 2.5.4, grpcio 1.85.4, protobuf 6.33.6, mlflow 3.18.0). zsh 5.9 was
  unpacked without root: sudo needs a password here.
- **Command:** `zsh coordinator/flower_app/run_local.sh --run-config "num-rounds=1"`, unchanged.
- **Results:**
  - run 13544875724040082492: `finished:completed`, exit 0, 5 min 06 s;
  - repeat run 3842264038304450498: `finished:completed`, exit 0, 3 min 32 s.
- **Earlier failed attempts (no run started):**
  - WSL re-joined the command line, so the outer shell expanded `$PATH` (which contains `(x86)`);
  - Git Bash rewrote the `/mnt/c` path;
  - zsh unpacks to `bin/`, not `usr/bin/`.
  Each fix was made in the script.

**OpenTofu** (`.medweave_local/logs/t55-tofu-validate-20261201T121848.log`): OpenTofu 1.13.11 for Windows,
downloaded and checked against the release's SHA256SUMS (signature not verified). `tofu fmt -check
-recursive infra/tofu` passes, and `init -backend=false` and `validate` pass for `smoke-2r` and `full-4r`.
The provider is hashicorp/aws 6.74.0, signed; the lock holds linux_amd64, windows_amd64 and darwin_arm64.
The first validation warned that providers and modules shared one `for_each`, which could strand
resources on teardown; providers now iterate over the whole catalog. **`tofu plan` was not run (needs the
account).**

**Not run (account-specific):**
- the P1 preflight;
- `tofu plan`;
- quotas, AMI and prices in the account;
- the budget and its alert;
- the inventory against AWS.
Prices in the request come from third-party aggregators (cited in aws-readiness.md) and must be confirmed.

**Tests**
- Focused live (agent, control, engine, policy, session, transport, artifacts, AWS scripts) with `MEDWEAVE_ETCD_BIN`
  set: **558 passed, exit status 0** (`.medweave_local/logs/t55-focused-20261201T123224.log`).
- Full suite with `MEDWEAVE_ETCD_BIN` set: **911 passed, 0 failed, 0 skipped, exit status 0** in 8 min 05 s
  (`.medweave_local/logs/full-suite-t5.5-readiness-20261201T123900.log`, complete output and exit status). The
  5 warnings are third-party deprecations.
- Ruff is clean on every changed Python file (`.medweave_local/logs/t55-ruff.log`).

**Still pending:**
- AWS:
  - approval of the first billable stage (smoke-2r);
  - then the ten regional paths, live artifact durability, the four-hospital + witness boot, and T5.5
    (full-4r), each with its own explicit yes;
  - a read-only AWS profile on this machine for P1 and `tofu plan`.
- The container image by digest (Docker engine).
- The first hosted CI run (needs an authorized push).
- T0.5 approval.
- Member 1 and Member 3 reviews.
- Docker Compose validation of the C2 harness.
- Coordinator death combined with etcd voter loss.
- C6's intermittent failures: consistent with the lease leak, not confirmed.

G1, G2 and G3 stay open.

**Next:** with approval, the smoke-2r stage (aws-readiness.md §7). Without it, the remaining local items
(the Compose validation of C2, coordinator death with voter loss).

## 2026-12-02 — P1 offline preparation for smoke-2r: pins, paginated inventory, an operational cutoff, official prices

**Scope (user's request):** P1 read-only preflight for smoke-2r only, from `14f3514`. Local preparation and
non-billable account reads were authorized. Not authorized: `tofu apply`, region enablement, resource
creation, push, spend.

**Account access:** no read-only profile exists on this machine. There is no `~/.aws/config`, no AWS CLI and no
`AWS_*` variable, and boto3 lists no profiles. So no account call ran, and the offline fixes were finished
instead. The sign-in steps are in aws-readiness.md §8.

**Done**
- **Preflight aligned with the deployment.**
  - Each site's zone is pinned **by zone id** from the zones offering c7i.xlarge.
  - The Ubuntu 24.04 AMI from Canonical's public SSM parameter is verified with `DescribeImages` (owner,
    architecture, state, root device) and pinned.
  - vCPU headroom: the L-1216C47A quota minus the running and pending standard-family On-Demand vCPUs; it
    needs 4.
  - VPC and internet gateway headroom: needs at least 1.
  - A check the profile cannot read is `unknown`, with the reason, never a pass.
  - It writes a pins file (`*.pins.tfvars.json`, now ignored). The deployment requires `ami_ids` and
    `availability_zone_ids` and no longer looks either up.
- **Inventory pagination.** Every list is read to its last page. A failed call goes under `errors`, and the
  result is then not clean. Mutation check: dropping the next-page token makes
  `test_a_leftover_on_a_later_page_is_still_found` fail.
- **The cutoff is operational** (aws-readiness.md §7.1).
  - The watchdog is started before `apply`. At +180 min it runs `tofu destroy` in `TF_WORKSPACE=<stage>`,
    then the inventory, up to 3 times, 2 and 4 min apart.
  - It refuses to arm without tofu, the var files and `TF_VAR_alert_email`, or with a deadline beyond 6 h.
  - The on-host deadline is set as the first lines of the first-boot script: poweroff at boot + 180 min,
    and shutdown terminates the instance.
  - The expiry tag is a label only, and the budget is an alert only.
  - Found while writing the runbook: without the workspace, destroy would run in the default workspace and
    remove nothing. A test now covers it.
- **A peering bug fixed.** `tofu validate` passed a string `<` comparison in the peering pairs, but
  `tofu console` showed it fails. Pairs now use sorted-key indices: smoke-2r = `a-b`; full-4r = 10 links.
  `test_tofu_config.py` evaluates both stages, checks the refusal without pins, and parses the rendered
  first-boot script (deadline before `apt-get`): 4 passed in 144 s.
- **Official prices.** `aws_pricing.py` streams AWS's public price-list files (no account) and takes
  exactly one row per rate. The record keeps the SKU, rate code, offer version, publication date and the
  file's SHA-256 (`.medweave_local/pricing/smoke-2r-20261202.json`; log
  `.medweave_local/logs/t55-p1-pricing-20261202.log`).
  - Mumbai: c7i.xlarge $0.1785/h; gp3 $0.0912/GB-mo; transfer to Singapore $0.086/GB.
  - Singapore: c7i.xlarge $0.2058/h; gp3 $0.096/GB-mo; transfer to Mumbai $0.09/GB.
  - Both regions: public IPv4 $0.005/h; KMS $1/key-month.
  - Estimate (both sites, free tiers ignored):

    | Scenario | Total |
    |---|---|
    | Expected run | $0.55 |
    | Cutoff at 3 h | $1.36 |
    | Watchdog failed, destroyed a day later | $1.52 |
    | Watchdog failed, destroyed a week later | $1.92 |
    | Each further compute hour, if every cutoff failed | $0.40 |

  - KMS keys pending deletion are not billed (AWS KMS pricing page), and budgets without actions are free.
- `infra/requirements-operator.txt` pins boto3 1.44.17, which is installed in the venv.

**Tests**
- Targeted: `test_aws_scripts.py` 8, `test_teardown_watchdog.py` 7, `test_aws_pricing.py` 6:
  21 passed.
- `test_tofu_config.py` with `MEDWEAVE_TOFU_BIN`: 4 passed.
- `tofu fmt -check` and `validate` after the fix: clean (`.medweave_local/logs/t55-p1-tofu-validate-20261202T2.log`).
- Full suite with `MEDWEAVE_ETCD_BIN` and `MEDWEAVE_TOFU_BIN` set: **931 passed, 0 failed, 0 skipped, exit status 0** in 10 min 33 s (`.medweave_local/logs/full-suite-t55-p1-20261202.log`); the 5 warnings are third-party deprecations.
- Ruff on the changed Python files: clean (`.medweave_local/logs/t55-p1-ruff-20261202.log`).

**Not run (needs the sign-in):** the preflight, the pins file, `tofu plan`, the account's quotas and AMIs.

**Next:** the user signs in (`medweave-readonly`, ReadOnlyAccess). Then run P1, then `tofu plan` for smoke-2r
only, saved locally and identified by its SHA-256. Then one approval request covering that plan, 180 min at
most, and the teardown. full-4r and G1–G3 stay open.

## 2026-12-11 — The Observatory: an evaluator walkthrough on the live pipeline (D1)

**What:** a new top-level `observatory/` package and page (branch `training-demo`). Eight screens, each
on the real components: etcd voters, the four-process harness, the split-step transport and fault
injector, and the inference node's scheduler pinned at `6cf2b07`. Recorded numbers carry their commit and
date. Decision in DECISIONS 2026-12-11; layout in `observatory/README.md`.

**Run on this machine (real PathMNIST, 32 batches per hospital, etcd 3.6.17, browser-driven):**
- Cluster: stopping a voter moved the etcd leader from A to W (term 2 → 3); the page followed it.
- Faults: drop-reply, duplicate, delay and reorder each gave 1 training step, with fingerprints equal to
  the no-fault turn. Exhaust gave UNAVAILABLE after 3 sends.
- Publish: v0 → v1 from A, B, C, D, with 4 copies verified (3 needed). Backbone and all four private parts
  were equal to the same-work reference. All four trained at once for 3,829.4 ms.
- Recover: C killed at the lock point; its lease lapsed in 3.16 s; A took over at epoch 2 and published the
  locked list A, B, C as v1. Versions [0, 1]; repeat publish ALREADY; D LATE; C's epoch-1 write superseded;
  final Backbone equal to the reference. 7/7 checks.
- Serve: 16 urgent, 42 routine and 90 batch requests. Urgent p95 30.6 ms, batch p95 554.8 ms, peak batch
  queue 14. D's 2 urgent asks were served as routine.

**Fixed along the way:**
- The recover window's 8 s deadline closed below the floor on real data; it is now 20 s, and closures
  other than `deadline` are refused.
- The "trained" line no longer claims the hospitals finished at the same time.
- The Recover button and hint after a finished run now match.
- Fault-step wording for the reorder case is now driven by reply history.

**Tests:** `tests/unit/observatory/test_narration.py`, 5 passed; ruff clean on `observatory/` and the
tests. Full suite with `MEDWEAVE_ETCD_BIN`: **932 passed, 0 failed, 4 skipped** (the 4 are `test_tofu_config.py`, which needs `MEDWEAVE_TOFU_BIN`), exit 0, 8 min 51 s (`.medweave_local/logs/full-suite-observatory-20261211.log`).

**Not checked in the browser:** the Train screen's live toggle (it reuses `recorded.replay`, the function
that built the bundled replay).

**Next:** unchanged: P1 for smoke-2r, waiting for the read-only sign-in.

## 2026-12-16 — Adaptive placement recovery (D2)

At `0a1eae5` both new tests returned an empty matching. The graph had all the edges but the
lookup retained only the last candidate. Each forward edge now has its own owner/provider key.
The four-site preferred ring and the rotation of a single provider both pass.

Windows, project Python 3.13 environment, one OpenMP and MKL thread. Logs in `.medweave_local/logs/`.

- Red test run, 2 failed (`adaptive-red16.log`).
- Regression tests plus aggregation, concurrency, cross-host, four-process and incompatible-preset
  suites, 20 passed (`adaptive-green16.log`).
- `python -m pytest tests -q --tb=short` with etcd 3.6.17 and OpenTofu 1.13.11, 938 passed,
  zero skipped in 663.45 s (`training16.log`). After the import cleanup both regression tests
  passed again (`adaptive-final16.log`). Ruff passed on the changed Python files.

The 12 Dec AWS handoff describes a bounded validation. On 16 Dec read-only EC2 queries matched
one stopped instance at each handoff address, each with one attached volume and one available
NAT gateway in its VPC. No resources were changed. The raw report, source revision and charges
remain outstanding. Review recurring resources with the account owner before any new deployment.

## 2026-12-16 — Report evidence and integration context

[Project context](../PROJECT_CONTEXT.md) links the placement fix `e75953f`, historic measurements,
limitations and reproduction steps. The reporting checkout at `d7f285c` passed 161 tests
(`report16-run.log`). PR #3 merged as `60cb7cf` after both hosted suites passed. No accuracy rerun.

The local archive `.medweave_local/archives/evidence-20261216.zip` passed a CRC test and a
SHA-256 read-back of all 57 entries listed in its manifest. Archive SHA-256
`9e10ccc7be63d71ba2cd9244f41274a5d2ba8f01e8267b0a66b0b82eaed405f0`.
It contains historic logs and evidence, no training shards or checkpoints. Keep it private.
Next, verify the combined tree and keep the Observatory scheduler revision reachable.

## 2026-12-16 — Integration checks and Observatory pin (D3)

The reporting merge `60cb7cf` joined training in `803d28b`. The only conflict was DECISIONS.
Both versions' nonblank lines were verified in order. The inference candidate `71b5d05` preserves
`66532ec` and scheduler `6cf2b07`. Three additional commits at `7f43244` remain a separate track.

Windows results under `.medweave_local/logs/` from the project environment:

- Inference initially failed collection with two test modules called `test_store.py`. After the
  rename the first live run had 13 failures and a teardown error (`node16-run.log`).
  With the portability fixes, serving passed 288 with 8 skips (`node-serving16.log`).
  The default inference suite passed 1,057 with 116 skips (`node-default16.log`).
- Combined checkout of reporting, training and inference before D3, verified against the proposed
  merge outside docs, with live etcd. 1,225 passed, 12 skipped in 539.23 s (`integrated16.log`).
  Skips were four OpenTofu tests (passed in the D2 run), six GPU tests and two POSIX mode checks.
- D3 reproduced the missing-commit hint pointing to a branch slated for removal. The new test
  failed before the fix, then all six Observatory tests and Ruff passed. Default suite on the
  training and reporting merge after D3 passed 922 with 120 skips (`training-merged16.log`,
  without etcd, OpenTofu or GPU runtimes).
- Production web build passed. The initial restricted browser run could not launch Git Bash for
  certificate setup. With normal local access, the state endpoint returned 200. The Serve screen
  identified `6cf2b07`, processed 16 urgent, 42 routine and 90 batch requests, and capped both
  urgent requests from D at routine. The workload simulates model service time.

Next, confirm both integration tips are reachable from main before retiring their refs.
For the AWS evidence follow-up see PROGRESS.

## 2026-12-16 — Hosted integration checks (D4)

[Training PR #4](https://github.com/Vikas-ai56/MedWeave/pull/4) failed one Linux test at
`38100fd`. The watchdog checks executable availability with `shutil.which`. The fixture created
an empty file without execute permission. A WSL check reproduced the lookup failure, then found
the file when created with mode 0700. The test now gives its placeholder that mode. It still
checks the missing-binary case and never invokes a cloud operation. All seven watchdog tests
and Ruff passed locally. The full default suite passed 922 with 120 skips in 219.56 seconds
(`.medweave_local/logs/pr4-watchdog16.log`, without etcd, OpenTofu or GPU runtimes).

[Inference PR #5](https://github.com/Vikas-ai56/MedWeave/pull/5) at `71b5d05` initially had a
single Linux failure. One of six requests from a second site was refused during a 300-request
burst. The test recorded only the refusal count. Eight Windows trials with fresh fixtures passed
(`.medweave_local/logs/pr5-fresh16.log`). This observation remains relevant to the load campaign.

## 2026-12-16 — PR #4 merged; PR #5 burst refusal not reproduced (D5)

[PR #4](https://github.com/Vikas-ai56/MedWeave/pull/4) passed Linux, Windows and the secret scan
at `cb901e0` and was merged with a merge commit as `c542ecc` (parents `60cb7cf` and `cb901e0`).
The matcher fix `e75953f` and the pin commit `38100fd` are on `main`. The `training-demo` branch
and the local `feature/distributed-training` (`ef37389`, contained in `main`) were then deleted.

[PR #5](https://github.com/Vikas-ai56/MedWeave/pull/5) at `71b5d05` still fails one Linux test twice:
`test_a_hospital_flooding_the_node_does_not_keep_another_hospital_out` refuses `inst-1` once in six
while `inst-2` sends 300 requests. The test records only the count, so the refusal code is unknown.
I could not reproduce it:

- Windows, 24 threads: 12 isolated runs, 6 runs with 1,500 flood requests and 12 runs with the process
  pinned by affinity mask (whether the mask took effect is unverified). All passed, with refusal
  logging added in a scratch copy.
- Linux (WSL Ubuntu, Python 3.12, torch 2.15 CPU, CI's requirements): 10 isolated runs passed. The
  serving suite on two cores passed 4 of 4 (288 passed, 6 skipped). The full `tests` tree on four
  cores passed the flood test; four unrelated failures there come from my setup: a WSL clock 53 s
  behind the host (two `certificate is not yet valid`), a copy without `.git`, and no pinned stub
  generator. Log: `.medweave_local/logs/pr5-linux-full-suite-20261216.log`.

Untested hypothesis from reading the code: `serving/node/server.py` sets
`maximum_concurrent_rpcs` to capacity + queue + 4 (14 here). gRPC applies that cap before the handler
knows the hospital, so a flood that keeps all 14 slots busy would refuse `inst-1` with
`RESOURCE_EXHAUSTED` however fairly the scheduler orders work. I could not make that happen.

Next: apply `.medweave_local/patches/pr5-refusal-diagnostics.patch` to the PR #5 branch (it puts each
refusal's code and details in the assertion message, and leaves the requirement that all six requests
succeed), and read the next CI failure. Do not merge #5 or loosen the test before the cause is known.

[Update, 2026-12-17] PR #5 passed Linux, Windows and the security scan at `116980b`.
It merged as `9e9293b`. The earlier burst refusal's cause was still unconfirmed.

## 2026-12-16 — Four-region AWS run `g3-1216` (D6, T5.5)

The stage was a new `full-4r` OpenTofu workspace in account `296368270626`, operated by the `medweave`
profile:

| Site | Region | Instance |
|---|---|---|
| inst-1 | Mumbai | c7i.xlarge |
| inst-2 | Singapore | c7i.xlarge |
| inst-3 | Tokyo | c7i.xlarge |
| inst-4 | Sydney | c7i.xlarge |
| witness | Seoul | t3.small |

- **Preflight:** P1 ran with no problems: zones pinned by ID, verified Ubuntu 24.04 AMIs, and 12 vCPUs
  of headroom per region.
- **Plan and apply:** the saved plan had 128 resources to add (sha256 `64e0cc4d…6eda`). It created five
  VPCs, 10 peering links, five instances, eight S3 buckets with KMS and a $25 budget. Apply finished
  around 17:27Z.
- **Cutoffs:** the teardown watchdog was armed before apply, with a 21:25Z deadline. Each host also
  had an on-host power-off deadline.
- **Code on the hosts:** training code was deployed at `bf715de`, an archive with sha256
  `31375674…`. Only the evidence script `aws_run/host.py` was replaced later, at `3e55c86`.
- **Local records:** raw outputs are in `.medweave_local/aws/g3-1216/`: `records/`, `summary-*.json`,
  `wan.json`, `ssm.jsonl` and the apply and destroy logs.

**Boot.**
- A five-voter etcd 3.6.17 cluster with mutual TLS (heartbeat 250 ms, election 2500 ms). All five
  were healthy, with the members listed at their private addresses.
- One bundle per host. inst-1's bundle held only its own certificate and key, shard, etcd pair and
  validation/test file. The witness bundle held only the etcd CA and its member pair.

**WAN (P5).** 50 ICMP echoes each way on every link, 0% loss. Average RTT in ms, row = sender:

| From | inst-1 | inst-2 | inst-3 | inst-4 | witness |
|---|---|---|---|---|---|
| inst-1 | – | 82.6 | 155.8 | 154.9 | 128.0 |
| inst-2 | 60.0 | – | 77.1 | 93.3 | 66.7 |
| inst-3 | 154.6 | 68.2 | – | 103.3 | 33.0 |
| inst-4 | 173.7 | 93.1 | 102.7 | – | 142.2 |
| witness | 128.8 | 64.7 | 31.5 | 142.7 | – |

**Run 1, `g3-parity`: one full-epoch round.**
- **Setup:** leader candidate inst-3. Ring placement: inst-1→2, 2→3, 3→4, 4→1. 351 batches of 64 per
  owner, 702 provider steps each.
- **Outcome:** v1 published and complete, weights 0.25 each.
- **Overlap:** proven lower bound 66.75 s (point estimate 66.91 s). The calibration bounds were all
  ≤ 68.7 ms; drift was under 0.25 ms.
- **Owner epoch time across regions:** inst-1 66.9 s, inst-2 79.9 s, inst-3 108.3 s, inst-4 138.7 s.
  The same work run alone in-process on the same host took 12.3, 11.6, 11.8 and 15.4 s.
- **Same-work parity:**
  - Each host recomputed its own assignment in-process.
  - Private state (Head and Tail) was identical on every host, compared there.
  - The four Backbone updates, merged by the operator, are identical to published v1: maximum
    absolute difference 0.0.
- **Counts:** 22,464 samples per owner; every cursor at 351. etcd held 24 keys, the largest
  1,400 bytes.
- **Refusals:** etcd without TLS → UNAVAILABLE; a split-step certificate used against etcd →
  UNAVAILABLE; `provide` without the live leadership → PERMISSION_DENIED.
- **Isolation:** each hospital's `open` audit shows 12 files, none belonging to another hospital.

**Run 2, `g3-train`: five rounds** (17:54:29Z–18:08:39Z, cosine learning rate).
- **Outcome:** every round published and complete, with four contributions. Cursors 1,755 each;
  etcd 88 keys, largest 1,399 bytes. The same three refusals. Audits show 16 files per hospital, none
  foreign.
- **Overlap lower bounds (all proven):** 67.69, 68.19, 67.82, 70.12 and 83.24 s.
- **Adaptive placement:**

  | Round | Placement (owner→provider) | Slowest owner |
  |---|---|---|
  | r1 | ring | 136.8 s |
  | r2 | 1→2, 2→4, 3→1, 4→3 | — |
  | r3–r5 | 1→2, 2→1, 3→4, 4→3 | 103.6–110.1 s |

- **Test accuracy:** the official 7,180-image PathMNIST test split, evaluated on each host with its own
  private parts and the published Backbone.

  | Site | r1 | r2 | r3 | r4 | r5 |
  |---|---|---|---|---|---|
  | inst-1 | .6223 | .6599 | .7545 | .8297 | .8334 |
  | inst-2 | .6054 | .7486 | .7903 | .8220 | .8325 |
  | inst-3 | .6212 | .7492 | .7909 | .8124 | .8292 |
  | inst-4 | .6089 | .7448 | .8001 | .8238 | .8343 |

**v1 differs between the runs.** The two runs had the same genesis Backbone, checked by fingerprint.
Their v1s differ because the cosine schedule advances once per task across `rounds × hospitals`
tasks, and round 1's four owners got these rates:
- `g3-parity`: 0.001, 0.001, 0.00075, 0.00025 (from inst-3's report);
- `g3-train`: 0.001, 0.001, 0.000993, 0.000973.

Recorded in DECISIONS as a proposal, not changed.

**Fixes made during the run** (each with a test or a local check before the host update):
- the watchdog did not arm on Windows (`99e2590`, failing test first);
- dash under SSM;
- `base_version` given as a string;
- the checkpoint optimizer (AdamW versus SGD).

The evaluation path was checked locally on the T5.5 checkpoint: 0.1748 accuracy on 7,180 images.

**Teardown (E9).**
- `tofu destroy` removed 128 resources, finishing at 18:20Z.
- `aws_inventory` over the five regions exited 0: nothing remains, and four KMS keys are
  `PendingDeletion`.
- The watchdog (pid 230924) was stopped after that check.

**Cost (estimate).** About 55 minutes of compute:
- on-demand prices from the Pricing API: c7i.xlarge $0.1785 (Mumbai), $0.2058 (Singapore), $0.2247
  (Tokyo) and $0.2331 (Sydney) per hour; t3.small $0.026 per hour;
- compute about $0.85, plus five public IPv4 addresses and small volumes.

Inter-region transfer was not metered by the run. The account's Cost Explorer figure follows in about
24 h.

**Not covered by this run:**
- the smoke's byte, step-latency and channel-setup measurements (E4–E6) and the two-region
  no-publication refusal (E7);
- a second adapter on AWS (T5.4 covered it locally);
- coordinator death with voter loss.

## 2026-12-17 — G0 confirmed, G2 closed, G1 link campaign prepared (D7)

**Gate status:**
- G0 is confirmed by the team.
- G2 closes on its exit criteria in the plan. The five-member local cluster ran a short session and
  survived leader death before and after commit, with one transition and no owner checkpoint ahead
  (T4.2, C5, C6). Four sites and the witness booted on AWS from the OpenTofu stage (D6).
- The Compose harness and coordinator death with voter loss were extra and stay for later.

**G1 tooling.**
- **Module:** `experiments/distributed/aws_run/links.py` covers the six-slot schedule (every ordered
  hospital pair once, two disjoint pairs per slot), host scripts, witness TCP probes, the E7 check over
  two real shared buckets, and the analysis. That analysis yields per link: parity, TCP RTT, channel
  setup, Forward/Backward p50 and p95 against provider compute, bytes per batch, goodput, retries and
  isolation.
- **Tests:** `tests/unit/experiments/test_aws_links.py` has 7 tests. Together with `test_remote_turn.py`
  and `test_aws_run.py`, 16 passed.
- **Local check, one pair:** `remote_turn local` on the full seed-0 partition, inst-1 → inst-2, 8
  batches, then `links.analyze` on its records.
  - Update and private state identical to the reference.
  - Owner and provider exit 0.
  - Bytes per batch: 3,211,437 / 3,211,433, of which 3,211,264 are tensor bytes.
  - Forward p50 48.4 ms against 7.7 ms compute.
  - Isolated.
  - That run caught a false isolation flag on the owner's own manifest, fixed before commit.

**Stage.**
- Read-only preflight for full-4r: ready, no problems, pins unchanged from D6.
- Saved plan `g1-1217`: 128 to add, sha256 `ac7cdab1…4919`, no alert email in the plan text.
- Not applied: awaiting approval.
- Estimate: about 1 h, $1.5 (compute about $0.87/h for the five hosts, about 4.6 GB between regions).
  At most $3 if the 3-hour watchdog has to destroy the stage.

## 2026-12-17 — Console behind a Mumbai load balancer, phase 1 (D10)

Branch `feature/console` from `origin/main` (3406709). Nothing applied on AWS; nothing started or changed
on any host.

**Built.**
- `console/`: `auth.py` (scrypt password, signed session, login throttle), `fleet.py` (read-only
  probes of every site agent and the etcd leader; `ReadOnlySite`), `runs.py` (one coordinator child
  process, report tail, stop), `app.py` (FastAPI), `web/index.html` (one file, no build), `deploy/`
  (systemd unit, installer), `passwd.py` (hash and session secret generator).
- `infra/tofu/console/`: ALB, two public subnets, route table, security groups, target group,
  listeners, one ingress rule on the host's group. `infra/pki/make_console_cert.sh`: self-signed
  certificate; `--import` (not run) would create the ACM certificate.

**Checked.**
- `tests/unit/console`: 35 passed. Includes the fleet view against a real site agent over mutual TLS
  (live agent up, closed port down) and a check that the console's wrapper cannot reach `provide`,
  `own`, `deliver_update` or `reconcile`.
- `ruff check console tests/unit/console`: clean.
- Real-process smoke (uvicorn on loopback, stub fleet): `/healthz` 200, page 200, `/api/fleet` 401 without
  login, wrong password 401, right password sets `HttpOnly; Secure; SameSite=Strict`, `/docs` 404.
- `tofu validate`: valid. `tofu plan` with the live Mumbai VPC, host and security group (read-only
  describe calls; placeholder allowed network and certificate): 16 to add, 0 to change, 0 to destroy.

**Found, not acted on.**
- The leader candidate of the `g3` runs is `inst-3`, so a Mumbai console cannot start those runs. The button
  is disabled with the reason when `deployment.leader` is not this host.
- Four hospital hosts are running (started 2026-12-17 04:38Z); only the Seoul witness is stopped. Not
  started by this work.
- The Mumbai host's security group admits `0.0.0.0/0` on several ports (see DECISIONS); the host has no
  public address.

**Waiting for approval.** `tofu apply` of the console stack; ACM certificate import; installing the
service on the host (SSM); the SSM permission for training control on other hosts; the allowed networks.

## 2026-12-17 — Control plane dashboard brought in and put behind a login gate (D11)

Branch `feature/console-ui` (from `feature/console`), merge `68a9ec7` of `origin/demo/newui-batch-infer`
(inference team: control plane backend, React dashboard, batch inference). Their branch is untouched.
Nothing applied on AWS; nothing started or changed on any host.

**Found.** The dashboard has no authentication and `allow_origins=["*"]`; it exposes EC2 power control,
SSM commands, certificate issuing, deny-list edits and fault injection. Exposing it as is was refused.

**Built.** `console/gate.py` (ASGI default-deny gate: HTTP and `/ws`), `console/web/login.html`, `console/dashboard.py`
(`python -m console.dashboard`, port 8095), `GateConfig`, `console/deploy/medweave-dashboard.service`, and an
installer taking `dashboard` or `console`. The ALB module now defaults to port 8095 and `/api/healthz`.

**Checked.**
- `tests/unit/console` and `tests/unit/control_plane`: 57 passed; ruff clean on `console` and its tests.
- Gate tests include the real dashboard app with `set_ec2_power` and `inject_fault` patched to raise:
  power, chaos, certificate issue and overview return 401 and the WebSocket is refused without a session.
- `npm ci && npm run build` in `control_plane/web`: built.
- `tofu validate` valid; `tofu plan` (read-only, placeholder inputs): 16 to add, 0 to change, 0 to destroy.
- **Not run:** the real dashboard serving locally (the auto-mode classifier declined the live smoke because that app
  can call AWS); the signed-in WebSocket over `wss://` was tested over `ws://` with the cookie sent by hand.

**Waiting for approval.** Choosing `allowed_cidrs`; `tofu apply`; importing the ACM certificate; copying the
page build and installing the service on the Mumbai host; applying `control-plane-access.yaml` to the
Mumbai instance role.

## 2026-12-17 — Observatory page rebuilt in TypeScript (D12)

Branch `feature/observatory-ui` from `c96018d`, not pushed. Commits `fb897bf` (evidence bundle), `ca23e72`
(session API under `/session`), `0e0edc3` (the page), `66b5e99` (visual pass), `adbc427` (offline labels),
`5103425` (end-to-end tests), then the docs. No AWS call, no cloud resource touched.

**Built.** One page in `observatory/web` (Vite, React 19, TypeScript strict) with six areas, a three.js
globe of the five sites and of the split model, a guided demo (quick 192 s, full 625 s at 1×) that replays
recorded evidence and sends no write request, and a source label on every panel. The eight Observatory
screens and the session dashboard map onto it (table in `observatory/README.md`). AWS numbers come from
`observatory/evidence_bundle.py`, built from `docs/ieee-paper @ 8abf7c3`.

**Checked.**
- `npm run typecheck` and `npm run build` clean.
- Playwright, production build, backend mocked, Edge: 8 passed. The first run caught the cluster, faults,
  recover, publish and session-evidence headers saying "Live" with the backend down; fixed in `adbc427`.
- Browser, live lab on this machine: five voters up; publish v0→v1 equal to the same-work reference
  (964.2 ms overlap); recover 7/7 checks (C's lease lapsed 2.55 s after the kill, A took over at epoch 2,
  versions [0, 1]); drop-reply fault: 2 deliveries, 1 training step, fingerprints equal to the no-fault
  run; mixed load: urgent wait p95 30.9 ms; session view with no database and with the simulation.
- Visual pass of every view at 1600×900 and 1280×720, night and paper themes, reduced motion. Fixed: a
  "v1 → v1" label, two figures hard-coded in prose that disagreed with the bundle by rounding, overflow
  in two-column charts, a translucent demo dock, a light-blue label unreadable on paper, the dark globe's
  labels on the paper theme.
- `pytest tests/unit/observatory`: 8 passed; ruff clean on `observatory` and its tests.
- Full suite with no lab or server running: 1235 passed, 122 skipped, 1 failed —
  `tests/unit/serving/harness/test_cluster.py::test_a_killed_worker_is_covered_by_the_neighbour_and_comes_back`.
  It passed 3 of 3 alone; the branch changes nothing under `serving/`, `coordinator/` or
  `tests/unit/serving` since `c96018d`. An earlier full run with the lab, backend and dev server up
  failed `test_urgent_work_overtakes_a_queue_of_batch_work` (0.691 s against a 0.6 s bound) instead; it
  passed in this run. Both are load-sensitive process tests.

**Not done.** Pushing and a team review; removing `dashboard/frontend` (its owners' call); the page is not
connected to the inference deployment, so it shows no predictions.


## D13 — 2026-12-18 — Observatory reads the live AWS deployment

**Asked.** Wire the AWS SSM credentials to the site so the backend shows the deployment as it runs; start
all five servers (owner approved starting the five MedWeave instances).

**Done.** Started the five instances (all were stopped); SSM online on all five. `observatory/cloud.py`
polls each host over SSM every 15 s (unit states, etcd status and members through the local JSON gateway;
Mumbai also reads epoch, lease and latest version). `python -m observatory --cloud` turns it on;
`GET /api/cloud` serves the snapshot; Resilience › AWS shows it, with an "AWS · n/5 up" chip in the top bar.
Credentials stay in the backend; errors are scrubbed of account ids, instance ids and IPs.

**Checked.**
- Live: 5/5 running and reachable, 5/5 etcd answering, Raft leader hospital-c (Tokyo), term 8; etcd,
  site-agent, inference-worker, inference active on all four hospitals, control-plane on Mumbai, etcd on
  the witness; namespace aws-full-4r, epoch 1, no coordinator lease, run aws-full-4r-20261212-01 at v1;
  $0.81/h. Page checked in Edge against the live backend, no script errors.
- `/api/cloud` response searched for instance ids, 12-digit ids and IPv4: none.
- `pytest tests/unit/observatory`: 15 passed. Playwright: 10 passed (2 new, cloud mocked). Full suite
  without experiments: 1158 passed, 115 skipped. ruff clean, typecheck and build clean.

**Predictions.** Owner then asked for "Send for a prediction" to work. Added `POST /api/cloud/infer`: the
backend relays one bundled tile over SSM to the control plane on Mumbai (`/api/infer`, port 8095).
Live: adipose tile → adipose 0.986; cancer-associated stroma tile → debris 0.837 (a real miss, shown as
one); lymphocytes tile → lymphocytes 0.997 through the page in Edge, pipeline 34.3 ms, Backbone on the
Mumbai gateway. The gateway reports "routine" for requests asked as urgent; shown as reported, not chased.
Round trip about 1.7 s warm, 10.8 s on the first request (SSM relay). 18 observatory unit tests, 11 Playwright.

**Not done.** The instances are still running and billing; stopping them needs the owner's yes. No training
round started on AWS; no server actions on the page.

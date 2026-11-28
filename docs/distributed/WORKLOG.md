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

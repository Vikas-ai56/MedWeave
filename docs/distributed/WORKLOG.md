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

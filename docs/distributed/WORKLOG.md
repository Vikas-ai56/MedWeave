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

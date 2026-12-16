# Baseline

The reference every distributed measurement is compared against. Recorded 2026-11-29.

## Revision and data

| Item | Value |
|---|---|
| Code base | `integration/demo` at `32f061e` (branch `feature/distributed-training`, docs-only commits on top) |
| Dataset | `pathmnist.npz`, MD5 `a8b06965200029087d5bd730944a56c1` (matches DECISIONS 2026-11-12) |
| Model | `MODEL_CONFIG = path_cnn_v1_config(norm="group")`, boundary tensor `[B, 32, 14, 14]` |
| Run settings | `coordinator/flower_app/pyproject.toml`: 4 institutions, 3 rounds, 351 batches per turn, AdamW, cosine LR, noise std 0.15 |
| Training semantics | Sequential ring turns; owner `i` uses peer `i+1`; one batch in flight; Backbone commit by compare-and-set after each turn |

## Environment (development laptop)

| Item | Value |
|---|---|
| OS | Windows 11, Git Bash |
| Python | 3.13.7 in `venv/` (the Docker image uses 3.14) |
| Packages | torch 2.15.0+cpu, flwr 1.43.0, mlflow 3.18.0, grpcio 1.85.4 (via flwr), fastapi 0.138.2, pytest, ruff |

## Reference before T1.6

`0ce3783` (T1.5, staged institution checkpoints) is the reference for everything T1.6 changes: full suite
**397 passed, 0 errors, 0 xfailed** locally (Windows, Python 3.13.7), also on that commit's exact tree in a
separate worktree. Randomness there is the legacy `round-v1` behavior; its Flower owner batches have the
pinned digest `c159b6a4…802446e` (`tests/unit/engine/test_randomness.py`). Hosted CI had not run yet.

## Test suite

`python -m pytest tests -q` on this branch: **304 passed, 2 errors** (65 s), plus the C1
reproduction added in T0.4 as an expected failure.

The two errors are the HTTPS relay tests in `tests/unit/coordinator/test_relay.py`. Their fixture
executes `make_certs.sh` directly, which Windows cannot do (`WinError 193`). Run through bash, the
script still stops early because Git Bash rewrites `-subj /CN=…` into a Windows path; with
`MSYS_NO_PATHCONV=1` it gets further and fails at a later step. This is a Windows environment
gap, not a relay defect; the tests pass on the team's macOS/Linux machines and in Docker.
Per-site certificates (`make_certs.sh --site`, T3.4) are generated the same way on every platform, through Git for Windows' bash on Windows.

## End-to-end Flower run

`run_local.sh` is a zsh script (`${0:A:h}`, `venv/bin/`) and does not run on Windows. Docker is
installed but the engine was not running. The in-process session tests
(`test_full_session_with_four_institutions_and_two_rounds`) drive a full four-institution session
through the real handlers and a real HTTP relay and pass.

**T0.8, 2026-12-01:** the one-round smoke ran unchanged in WSL Ubuntu from a clean clone of `7a3696b`.
- Setup: Linux venv, Python 3.12.3, `requirements.txt` with CPU torch 2.15.0; zsh 5.9 unpacked without
  root.
- `zsh coordinator/flower_app/run_local.sh --run-config "num-rounds=1"` ended
  `run 13544875724040082492: finished:completed`, exit 0, in 5 min 06 s.
- A repeat run ended `run 3842264038304450498: finished:completed`, exit 0, in 3 min 32 s.
- Still not run: Python 3.14 (the image) and hosted CI.

## Known behaviour of the baseline (what phase 4 changes)

- C1: a turn that fails after the owner finished leaves the owner's Head/Tail one pass ahead of the
  Backbone (reproduced by `test_uncommitted_turn_leaves_the_owner_checkpoint_unchanged`).
- Any failed turn stops the session; `reassign_peer` is never called.
- Duplicate or out-of-order messages raise `ProtocolError` and abort the turn.
- Every tensor goes through the relay (two hops); each message opens a new TLS connection.
- A restarted session starts again from round 1.

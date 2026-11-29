# Codebase map

Dependencies point one way: `split_learning`, `institution_data`, `privacy` and `tracking` depend on
nothing else in the repo; `coordinator` uses all four; `experiments` sits on top of everything.

| Path | Owner | What it holds |
|---|---|---|
| `split_learning/` | Member 2 | U-shaped engine: Head/Backbone/Tail, forward/backward passes, `Institution`, `ComputePeer`, checkpoints (institution checkpoints record their optimizer type), `optimizer_factory`, `train_batches`/`evaluate` (optional evaluation noise). See `split_learning/README.md`. |
| `institution_data/` | Member 3 | PathMNIST source (`pathmnist.py`), stratified partitioning and manifest (`partition.py`), provisioning and opening shards (`provision.py`), tensors and per-turn DataLoaders (`batches.py`: `training_loader` by round, `training_loader_at` by sampler cursor), `python -m institution_data prepare` (`__main__.py`). |
| `privacy/` | Member 3 | Gaussian activation noise and `perturb` hook (`noise.py`), perturbation statistics and heatmaps (`statistics.py`). |
| `coordinator/scheduling/` | Member 1 | Turn order and peer rotation. |
| `coordinator/checkpoint_manager/` | Member 1 | Versioned canonical Backbone store. Each commit can record the contribution and owner it came from (`commit_record`), the evidence an owner uses to settle its staged checkpoint. |
| `coordinator/relay/` | Member 1 | Per-turn relay rules and HTTP transport for activations and gradients. |
| `coordinator/engine/` | Member 2 | Flower-free institution handlers (`handlers.py`: `compute_as_peer`, `train_as_owner`, `evaluate_held_out`, `Site`, `OwnerReport`) plain turn types (`turn.py`: `TurnAssignment`, `RunSettings`, `EvaluationRequest`, `MODEL_CONFIG`), the canonical training-state fingerprint (`fingerprint.py`: `fingerprint`, `training_fingerprint`, state readers for live objects and checkpoint files), randomness policies (`randomness.py`: `round-v1` legacy, `batch-v2` per-batch-position augmentation and dropout generators), staged institution checkpoints (`staging.py`: `InstitutionCheckpoints` stage / settle / recover, `ManagerOutcomes`), and the distributed run records (`manifest.py`: `RunManifest`, `Assignment`, `Contribution` (`next_cursor`), `Delivery`, `relate` identity rule, JSON-safe `to_dict`/`from_dict`). The owner turn reads its shard lazily and applies the noise hook; both roles build optimizers from the `optimizer` setting. Imports no Flower (tested). |
| `coordinator/transport/` | Member 2 | Direct owner-provider split-step wire contract `medweave.splitstep.v1` (T3.1, proposed with SPEC phase 4 item 3): generated `split_step_pb2*` (never edited by hand) and `contract.py` (requests and replies from an engine `Assignment`, `OperationKey`, FLOAT32 / RAW_LE tensors with `data_sha256` over the data bytes) and `server.py` (T3.2: `SplitStepPeer` with checks before torch, deduplication and the step frontier; `start_server`, per-site mutual TLS or plain for local tests) and `client.py` (T3.3: `SplitStepClient`, one channel and stub per provider; `AttemptClient` sends steps in order; `RetryPolicy` resends one built request on `UNAVAILABLE` / `DEADLINE_EXCEEDED` within a send limit and a monotonic step deadline; `StepFailed`; `connect_tls`) and `tls.py` (T3.4: `SiteTLS` per-site certificate, key and CA; `caller_site` reads the caller's site from its verified certificate; the assignment decides the role). |
| `protos/` | Member 2 | Protobuf sources laid out like the Python packages they generate, the pinned generator (`requirements.txt`) and the one regeneration command (`README.md`). |
| `coordinator/flower_app/` | Member 1 | Flower ServerApp/ClientApp, `protocol.py` (`MODEL_CONFIG`: 3×28×28, 9 classes; message types incl. `evaluate.held_out`), `session.py` (turns, then per-round local evaluation; returns `SessionResult`), `roles.py`, `pyproject.toml` run settings, `run_local.sh` (provisions data, exits on the SuperLink's run status). The ClientApp handlers are thin wrappers that convert Flower records and call `coordinator/engine/`. |
| `tracking/` | shared | Experiment tracking: `Tracker` interface and no-op, MLflow backend (only importer of `mlflow`), store location, `python -m tracking ui`. See `docs/features/experiment-tracking.md`. |
| `experiments/distributed/` | Member 2 | `sync_backbone_avg.py` (T2.1): sequential Backbone handoff vs same-base synchronous Backbone averaging, paired by seed, in process, with pairing checks; results in `experiments/results/sync_backbone_avg/`. |
| `experiments/` | Member 3 | `noise_comparison.py`: in-process noise comparison (clean or noisy evaluation) and activation inspection; results in `experiments/results/`. |
| `tests/conftest.py` | shared | Tiny official-format PathMNIST fixture, provisioned through the production code. |
| `tests/unit/<package>/` | per package | Unit tests; `tests/integration/` drives data and noise through the real engine. |
| `docs/` | shared | `coordinator_guide.md` (running sessions), `features/data-and-privacy.md`, `DECISIONS.md`, this map. |
| `.github/` | Member 2 | CI (`workflows/ci.yml`): `Linux full suite` and `Windows coordinator`; `scripts/require_passed.py` fails unless named tests passed in a JUnit report (pytest exits 0 on skips and xfails). |
| `docs/distributed/` | Member 2 | Phase 4 distributed training: `PROGRESS.md` (status and next item), `WORKLOG.md` (session log), `baseline.md`, index of the governing plans. |

Local, git-ignored: `venv/`, `.medweave_local/` (session state), `.medweave_verify/` (verification
runs). Outside the repo: `~/.medweave/data` (dataset, or `$MEDWEAVE_DATA_DIR`) and `~/.medweave/mlflow`
(tracking store, or `$MEDWEAVE_TRACKING_DIR`).

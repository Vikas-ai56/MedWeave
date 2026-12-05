# MedWeave — Shared Interfaces

This document defines the initial contracts between the main MedWeave components.

Implementations may change internally, but public interfaces must remain compatible.

## 1. Main Components

| Component | Responsibility |
|---|---|
| Coordinator | Training schedule, institution management and Backbone checkpoint coordination |
| Institutional Client | Local data, Head, Tail, labels and local optimization |
| Compute Peer | Remote Backbone computation |
| Privacy Layer | Activation noise before transmission |
| Dashboard | Monitoring and visualization |

## 2. Model Architecture

MedWeave uses U-shaped Split Learning.

Each institution owns:
- A local Head.
- A local Tail.
- Its own dataset and labels.
- Its own Head and Tail optimizer states.

The shared Backbone is maintained as one canonical model, with its latest checkpoint managed by the coordinator.

A compute peer temporarily loads the current Backbone checkpoint to perform the assigned computation.

## 3. Model Interfaces

All model components should be implemented as standard PyTorch `nn.Module` classes.

Expected components:

```python
class Head(nn.Module):
    def forward(self, x):
        ...

class Backbone(nn.Module):
    def forward(self, activations):
        ...

class Tail(nn.Module):
    def forward(self, activations):
        ...
```

The architecture must support configurable:
- Input channels and dimensions.
- Number of output classes.
- Hidden dimensions or channel widths.
- Model split configuration.

The final dataset and architecture-specific dimensions will be finalized separately.

## 4. U-Shaped Forward Pass

The training flow is:

1. The institution sends its local batch through the Head.
2. The Head produces intermediate activations.
3. The Privacy Layer optionally adds configured noise.
4. The activations are sent to the assigned compute peer.
5. The compute peer runs the Backbone.
6. Backbone output activations are returned to the institution.
7. The institution runs the Tail.
8. The institution calculates the loss using its local labels.

Labels must never be sent to the compute peer.

## 5. Backward Pass

The backward flow is:

1. The institution calculates loss locally.
2. Backpropagation runs through the Tail.
3. The institution obtains the gradient with respect to the Backbone output.
4. That gradient is sent to the compute peer.
5. The compute peer backpropagates through the Backbone.
6. The compute peer updates the Backbone parameters.
7. The gradient with respect to the Backbone input is returned.
8. The institution backpropagates through the Head and updates its local Head parameters.

The implementation must correctly preserve the computation graph across the distributed boundary using detached tensors and explicitly exchanged gradients.

## 6. Tensor Exchange Contract

The following logical payloads are required.

### Activation payload

```python
{
    "institution_id": str,
    "batch_id": str,
    "activations": torch.Tensor,
    "backbone_version": str
}
```

### Backbone output

```python
{
    "institution_id": str,
    "batch_id": str,
    "activations": torch.Tensor,
    "backbone_version": str
}
```

### Gradient payload

```python
{
    "institution_id": str,
    "batch_id": str,
    "gradient": torch.Tensor,
    "backbone_version": str
}
```

These are logical payload definitions. The transport layer may serialize them into the format required by the communication implementation.

The exact serialization format must be agreed upon before network integration.

## 7. Checkpoint Interface

The coordinator owns the canonical Backbone checkpoint.

The compute peer must support:

- Loading a Backbone state dictionary.
- Checking the expected model version.
- Performing the assigned training computation.
- Returning the updated Backbone state dictionary.
- Identifying the version associated with the update.

Head and Tail checkpoints remain institution-specific.

Use standard PyTorch `state_dict` and `load_state_dict` wherever possible.

## 8. Responsibility Boundaries

### Split Learning Engine
Responsible for:
- Head, Backbone and Tail.
- Forward propagation.
- Backward propagation.
- Gradient exchange logic.
- Optimizers and model updates.
- Model initialization.
- Checkpoint loading and saving utilities.

### Coordinator
Responsible for:
- Assigning institutions and compute peers.
- Managing sequential training.
- Distributing canonical Backbone checkpoints.
- Receiving and storing updated Backbone checkpoints.
- Tracking training state.

### Dataset and Privacy
Responsible for:
- Dataset loading.
- Dataset partitioning.
- Data loaders.
- Activation noise configuration and injection.
- Activation perturbation metrics.

### Infrastructure
Responsible for:
- Docker and Docker Compose.
- Service startup and networking.
- Deployment configuration.
- Dashboard and monitoring.

## 9. Communication Boundary

The split-learning engine must not independently implement coordinator scheduling or Flower orchestration.

The engine should expose functions and classes that can be called by the coordinator and compute-peer services.

HTTP communication and serialization belong to the relevant service/infrastructure integration layer, unless explicitly agreed otherwise.

## 10. Important Constraints

- Raw input data stays at its institution.
- Labels stay at their institution.
- The Backbone is shared.
- Head and Tail weights are institution-specific.
- The compute peer must not receive labels.
- The engine must support separate processes and eventual network communication.
- Activation noise is applied outside the core model architecture.
- No formal differential privacy guarantee should be claimed merely because noise is added.

## 11. Compatibility

If a required interface is missing or ambiguous:
1. Identify the missing information.
2. Propose the smallest change.
3. Keep the implementation isolated until the change is agreed upon.

Do not silently change shared contracts.

## 12. Phase 4 split-step wire contract (proposed)

Proposed with SPEC phase 4 item 3 (direct owner-provider gRPC, `docs/distributed/spec-phase4-proposal.md`);
it needs the same four-member approval. It is the serialization §6 asks to agree before network
integration, for the distributed path only: the Flower path keeps the relay payloads of §6.

- Source: `protos/coordinator/transport/split_step.proto`, package `medweave.splitstep.v1`; generated
  modules and builders in `coordinator/transport/`. Full rules: `protos/README.md`.
- Per batch, two calls from data owner to compute provider: `Forward` (Head output → Backbone output) and
  `Backward` (d loss / d Backbone output → d loss / d Head output). No end-of-turn message: the work budget
  in the assignment says when the attempt is complete.
- Step identity `(run_id, task_id, attempt, sequence, kind)`. `run_id/task_id/attempt` is the engine's
  contribution id; `sequence` is the 0-based batch index within the attempt. `base_version` is checked
  against the assignment, and `delivery` counts resends; neither is identity.
- Tensors: `shape`, `FLOAT32`, `RAW_LE` (C-contiguous little-endian bytes), `data`, and `data_sha256` =
  SHA-256 of the `data` bytes only; shape, dtype and codec are checked against the run manifest's schema.
- The run manifest describes both cuts: `head_boundary` (sent on Forward, its gradient returned on
  Backward) and `backbone_boundary` (returned on Forward, its gradient sent on Backward).
- Both ends authenticate with per-site certificates from the deployment CA (`make_certs.sh --site`).
  The certificate names the site and the assignment gives its role. The owner verifies the assigned
  provider in the handshake, and the provider serves only the attempt's owner (`PERMISSION_DENIED`
  otherwise, before any cached reply).
- The provider (`coordinator/transport/server.py`) replays an identical resend from its cache, never
  runs a completed step twice, and keeps that guarantee while the attempt is open in its process.

## 13. Control-store contract (distributed path)

Member 2's coordination track (T4.1), behind the Phase 4 proposal; the Flower path does not use it.

- One authoritative history per run: version 0 from `open_run`, then one `VersionRecord` per
  publication naming its parent, the accepted attempts, the consumed contribution ids
  (`run/task/attempt`), the artifact manifest and the affected owners' cursors after it, written in
  one atomic step.
- Only hospitals may hold MedWeave leadership. Every write presents the leader's `Fence` and is
  checked against the live leader record in the same atomic step; a stale fence raises `StaleLeader`
  and writes nothing.
- Writes return a `Result`; only `RECORDED` changed state. An identical retry returns `ALREADY` with
  the recorded outcome; conflicting content, a superseded attempt or a moved parent change nothing.
- A contribution is admitted only for the exact `Assignment` recorded for its task and attempt, with
  evidence of its shared update in three distinct hospital regions (verified by C4).
- `ControlStore.outcome(contribution_id, base_version)` is a `staging.OutcomeSource`: owners settle
  staged private checkpoints from it.
- Backends: in memory (T4.1) and etcd (C3, `EtcdControlStore`). Both pass the same 40 contract tests.
  In etcd every protected write is one transaction comparing the live leader fence and every record
  the decision read.
- Artifact garbage collection (C4): `condemn` records a digest only while no committed version or
  admitted contribution names it; admission and publication refuse a condemned or collected digest
  until it is replicated again and `rearm`ed with the collection count observed. Shared suite:
  `tests/unit/control/collection_contract.py`.
- Aggregation windows (T5.3): `open_window(fence, WindowRecord)` is create-only per parent on the head
  (parent, one pinned attempt per eligible owner, budget, floor, deadline length; reopening identical
  terms is `ALREADY`). `freeze_window(fence, run, parent, closure, frozen)` is create-only and `frozen`
  must be exactly the pinned attempts admitted then, in owner order. A publication on a windowed
  parent consumes exactly the frozen cohort; a frozen window admits nothing more. The deadline runs
  on the store's clock (etcd: a lease); `window_remaining` gives the seconds left, never a client
  timestamp. Shared suite: `tests/unit/control/window_contract.py`.
- Slot ledger on etcd (T5.3, `etcd_slots.EtcdSlotLedger`): both slot keys of an assignment in one
  transaction, bound to one etcd lease, created only if absent; the etcd lease id is the `lease_id`;
  `check_lease` decides renew / release / complete. Every value under the namespace is JSON.
- Source: `coordinator/control/`; contract tests: `tests/unit/control/contract.py`.

## 14. Shared artifact store (distributed path)

- `coordinator/artifacts/`. Only shared artifacts (`backbone`, `contribution`). Private Head, Tail and
  optimizer checkpoints stay at their home hospital, and the witness is never a destination.
- Keys per run: `runs/<run>/objects/sha256/<digest>` and `runs/<run>/manifests/sha256/<digest>.json`
  (canonical JSON: format, run, kind, sha256, size, object key).
- `ArtifactStore.replicate(kind, bytes)` returns per-region outcomes. `evidence()` is the control
  store's `ArtifactManifest(digest, manifest key, verified hospital regions)`, given only when at least
  three distinct eligible hospital regions verified the object's SHA-256 and the manifest bytes.

## 15. Session driver (distributed path)

- `coordinator/session/`. One leader drives a sequential session over the control store (§13), the
  shared artifact store (§14) and the split-step channel (§12).
- Task id `r<round>-<owner>`, one per `build_schedule` turn. Learning rate
  `base * LRSchedule(kind, rounds * hospitals, warmup).factor(index)`, fixed per task.
- Assignment: `base_version` = the head, `sampler_cursor` = the owner's committed cursor, `attempt` =
  the first number the store has no record of, `lease_epoch` = the leader's epoch. Contribution id
  `run/task/attempt`.
- Artifacts: the update payload names its contribution id, base version and batch count; the
  Backbone payload names its run and version (`payload.py`, torch format, `weights_only` loading).
  Readers check the SHA-256 (`ArtifactStore.read`) and the named run, version or contribution.
- Publication (sequential): parent = the contribution's base, new version = parent + 1, one accepted
  attempt and consumed contribution, cursor = `next_cursor` for its owner.
- The owner settles every staged contribution from `ControlStore.outcome` after publication and on
  return from an absence (round boundary only).
- Recovery (C5): a successor takes a fresh fence in the same generation, then `recover(driver)` reads
  the manifest, the head (three verified regions), every reachable hospital's settlements and the
  frontier task's attempts, and returns `resume_index` for `driver.run`. An earlier epoch's admitted
  contribution is published under the new fence only with three verified shared copies and the
  owner's staged digest equal to `private_digest`; otherwise the task runs again under a fresh attempt.
  `ControlStore.admitted(run, contribution_id)` returns the admitted contribution and its evidence.
- Restore (C6): `etcdutl snapshot restore` with a new cluster token and a revision bump, then
  `establish_generation(previous, new)` (generation key replaced and the restored leader record deleted
  in one transaction) before any client writes; clients configured for another generation get
  `WrongGeneration`. Then `restore.reconcile_restored(driver)` before `recovery.recover`. A private
  checkpoint belongs to the restored history only if the version it names consumed its contribution and
  the admitted `private_digest` equals its fingerprint. Promotions keep an archived copy under
  `institutions/archive/<site>/`; quarantined files go to `institutions/quarantine/<site>/`.

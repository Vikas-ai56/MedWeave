# Wire contracts

| Contract | Proto | Generated Python | Status |
|---|---|---|---|
| Split step, `medweave.splitstep.v1` | `coordinator/transport/split_step.proto` | `coordinator/transport/split_step_pb2{,_grpc}.py`, `.pyi` | proposed with SPEC phase 4 item 3 (T0.5); not yet served |

The proto path mirrors the Python package so the generated modules import each other as
`coordinator.transport.split_step_pb2`.

## Regenerating

Generator: `grpcio-tools==1.81.2` (`protos/requirements.txt`), the newest release whose output runs on
protobuf 6, which flwr 1.43 requires. Runtime pins `grpcio==1.85.4` and `protobuf==6.33.6` are in
`requirements.txt`. From the repository root:

```
python -m grpc_tools.protoc -Iprotos --python_out=. --pyi_out=. --grpc_python_out=. protos/coordinator/transport/split_step.proto
```

Commit the proto and the three generated files together. `tests/unit/transport` regenerates into a
temporary directory and fails if a committed file differs. Ruff skips the generated files (`ruff.toml`).

## Split step

The data owner calls its compute provider directly. Each batch is two unary calls, and only one batch is
in flight per attempt: `Forward(0) Backward(0) Forward(1) … Backward(n-1)`, with `n` the assignment's
`work_budget`.

| Call | Request tensor | Reply tensor | Replaces relay kinds |
|---|---|---|---|
| `Forward` | the owner's noisy Head output `[B, 32, 14, 14]` | Backbone output `[B, 128, 7, 7]` | `activations` → `backbone_output` |
| `Backward` | d loss / d Backbone output `[B, 128, 7, 7]` | d loss / d Head output `[B, 32, 14, 14]` | `gradient` → `input_gradient` |

The shapes are for `path_cnn_v1` (`MODEL_CONFIG`). The manifest's `boundary` spec is authoritative. At
B = 64, each tensor is 1,605,632 bytes, below gRPC's 4 MiB default message limit.

There is no `done` call. The provider knows from the assignment that the attempt ends after `n`
Backwards, and the control plane ends an abandoned attempt.

### Identity

| Field | Source | Role |
|---|---|---|
| `attempt.run_id`, `attempt.task_id`, `attempt.attempt` | the engine `Assignment` | which attempt; joined by `/` they are the contribution id (T1.3) |
| `sequence` | owner | batch index within the attempt, from 0; it must be present, so it is declared `optional`. Sampler position = `sampler_cursor + sequence` |
| `kind` | owner | `FORWARD` or `BACKWARD`; must match the method called |
| `attempt.base_version` | the `Assignment` | the Backbone version the attempt trains from. The receiver checks it against the assignment, and it is not part of identity |
| `delivery` | owner | 1 on the first send, +1 per resend. For tracing only, and not part of identity |

The operation key is `(run_id, task_id, attempt, sequence, kind)`. A reply echoes `attempt`, `sequence`
and `kind` so the owner can match it to its request.

- **Resend after a lost reply:** the owner resends the stored request with only `delivery` raised. It
  never recomputes it, because a new noise draw would give different bytes. The resend has the same key
  and the same tensor.
- **Backward for the same batch:** same `sequence`, different `kind`, so it is a different operation.
- **Reassigned task:** a new `attempt`, so every one of its steps is a new operation, even for the same
  batch, base and provider.
- **Concurrent owners from one base:** different `task_id`, so their steps never share a key.
- **One contribution:** all `n` Forward/Backward pairs of one attempt make up the contribution with id
  `run/task/attempt`.

### Tensor

`shape` (outermost first, batch first), `dtype = FLOAT32`, `codec = RAW_LE` (C-contiguous little-endian
element bytes, no compression), `data`, and `data_sha256`. The `UNSPECIFIED` zero values are invalid.
`len(data)` must equal `product(shape) × 4`.

**`data_sha256` is the SHA-256 of the `data` bytes exactly as sent, and of nothing else.** Shape, dtype
and codec are fixed by the run manifest's tensor schema, and the receiver checks them against that
schema rather than through the digest. Two requests with the same key are the same step only if their
`data_sha256` and tensor header are both equal.

### Retry semantics for the server and client (T3.2, T3.3)

| Situation | Provider answers | Owner then |
|---|---|---|
| Identical resend (same key, same tensor) of a served step | the cached reply, without stepping again | uses it |
| Same key, different tensor | `ALREADY_EXISTS` | stops the attempt |
| Out-of-order sequence, unknown or superseded attempt, wrong `base_version` | `FAILED_PRECONDITION` | stops and asks the control plane |
| Malformed: missing `sequence`, kind ≠ method, bad encoding, digest mismatch, schema or size | `INVALID_ARGUMENT` | stops the attempt |
| `UNAVAILABLE`, `DEADLINE_EXCEEDED` | n/a | resends the same request, within a finite jittered budget |

All checks run before any tensor reaches PyTorch. The cache bound and the acknowledged frontier are
defined in T3.2.

### Compatibility

Field numbers are never reused. Adding fields or enum values is compatible. Changing a field's meaning
needs a new package (`medweave.splitstep.v2`).

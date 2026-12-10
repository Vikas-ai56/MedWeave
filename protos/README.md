# Wire contracts

| Contract | Proto | Generated Python | Status |
|---|---|---|---|
| Split step, `medweave.splitstep.v1` | `coordinator/transport/split_step.proto` | `coordinator/transport/split_step_pb2{,_grpc}.py`, `.pyi` | proposed with SPEC phase 4 item 3 (T0.5); served by `coordinator/transport/server.py` (T3.2) over per-site mutual TLS (T3.4) |
| Inference, `medweave.inference.v1` | `serving/wire/inference.proto` | `serving/wire/inference_pb2.py`, `serving/wire/inference_pb2_grpc.py` | inference slice 01 (`docs/inference/01-contracts-and-wire.md`); proposed with the inference track |

The proto path mirrors the Python package so the generated modules import each other as
`coordinator.transport.split_step_pb2`.

## Regenerating

Generator: `grpcio-tools==1.81.2` (`protos/requirements.txt`), the newest release whose output runs on
protobuf 6, which flwr 1.43 requires. Runtime pins `grpcio==1.85.4` and `protobuf==6.33.6` are in
`requirements.txt`. From the repository root:

```
python -m grpc_tools.protoc -Iprotos --python_out=. --pyi_out=. --grpc_python_out=. protos/coordinator/transport/split_step.proto
python -m grpc_tools.protoc -Iprotos --python_out=. --grpc_python_out=. protos/serving/wire/inference.proto
```

Commit the proto and the three generated files together. `tests/unit/transport` and
`tests/unit/serving/wire` regenerate into a temporary directory and fail if a committed file differs. Ruff skips the generated files (`ruff.toml`).

## etcd bindings (C3)

The control store talks to etcd v3.6.17 through bindings generated from etcd's own protos, committed in
`coordinator/control/etcdpb/` and never edited by hand. `experiments/distributed/etcd_probe/protos.py`
pins each source's SHA-256 and strips Go-only options. It also places each proto at
`coordinator/control/etcdpb/<name>.proto` and rewrites its imports to match, so the modules import as
`coordinator.control.etcdpb.*` and need no top-level `etcd` package. Proto package names are unchanged,
so gRPC method names (`/etcdserverpb.KV/Txn`, ...) match the server. Regenerate from the repository root:

    python -m experiments.distributed.etcd_probe.protos .medweave_local/c1

Only one copy of these bindings may be loaded per process: protobuf refuses a second file defining the
same `etcdserverpb.*` symbols.

## Split step

The data owner calls its compute provider directly. Each batch is two unary calls, and only one batch is
in flight per attempt: `Forward(0) Backward(0) Forward(1) … Backward(n-1)`, with `n` the assignment's
`work_budget`.

| Call | Request tensor | Reply tensor | Replaces relay kinds |
|---|---|---|---|
| `Forward` | the owner's noisy Head output `[B, 32, 14, 14]` | Backbone output `[B, 128, 7, 7]` | `activations` → `backbone_output` |
| `Backward` | d loss / d Backbone output `[B, 128, 7, 7]` | d loss / d Head output `[B, 32, 14, 14]` | `gradient` → `input_gradient` |

The shapes are for `path_cnn_v1` (`MODEL_CONFIG`). The manifest's `head_boundary` and
`backbone_boundary` specs, at the run's batch size, are authoritative. At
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

### Retry semantics (server: T3.2; owner retry policy: T3.3)

| Situation | Provider answers | Owner then |
|---|---|---|
| Identical resend of a step whose reply is still cached | the original reply bytes, without stepping again | uses it |
| Same key, different signature (whether or not its reply is cached) | `ALREADY_EXISTS` | stops the attempt |
| Identical resend of a step whose reply was evicted | `FAILED_PRECONDITION`; the step does not run again | stops and asks the control plane |
| Authenticated caller is not the open attempt's owner, or a site-bound provider sees no certificate | `PERMISSION_DENIED`, before any other check, cache lookup or compute | stops after one send |
| Step out of order (e.g. Backward before its Forward), unknown or superseded attempt, wrong `base_version`, failed attempt, nothing open (restart) | `FAILED_PRECONDITION` | stops and asks the control plane |
| Malformed: kind ≠ method, no attempt, no `sequence`, `delivery` 0, sequence beyond the budget, encoding, shape, size limit, byte length, digest | `INVALID_ARGUMENT` | stops the attempt |
| The compute step itself failed | `INTERNAL`; the attempt is marked failed | stops and asks the control plane |
| `UNAVAILABLE`, `DEADLINE_EXCEEDED` | n/a | resends the same request, within a finite jittered budget |

The provider checks the request, then the attempt, then the tensor (dtype, codec, manifest shape,
size limit, exact byte length, digest), all before any tensor reaches PyTorch, and only then looks
for a duplicate. A malformed or conflicting resend therefore never receives a cached reply.

**Retry equality.** Two requests are the same step when their signature is equal: operation key,
`base_version`, tensor shape, dtype, codec and `data_sha256`. `delivery` may differ. The digest has
already been checked against the bytes, so an equal digest means an equal payload.

**Frontier and cache.** Steps run in the order F0 B0 F1 B1 …, at position `2 × sequence` (+1 for
Backward). `completed` counts the steps that have run. With one batch in flight, the owner sends step
p only once it holds reply p − 1, so accepting p *acknowledges* every earlier step. Only acknowledged
replies are evicted, oldest first, down to `cache_size` (default 2, at least 1). The newest reply is
always kept for a resend. Every completed step's signature is kept for the life of the attempt, so a
delayed copy of an evicted step is still recognised and never runs again. Simultaneous copies are
serialised by one lock over the checks and the compute step: one runs, the others get its reply.

**Lifetime.** Deduplication lasts while the attempt is open in the provider process. Opening another
attempt supersedes it, and its steps are then refused. Everything is in memory, including the Backbone
and optimizer state being trained. After a restart nothing is open, so a resend for the old attempt
gets `FAILED_PRECONDITION` and nothing runs twice. Recovery is a new attempt, and later (G4) a paired
mid-turn checkpoint. A process refuses to reopen an attempt it has already served.

gRPC itself rejects a message above `max_message_bytes` (payload limit + 64 KiB) with
`RESOURCE_EXHAUSTED` before the provider sees it.

### Owner retry policy (T3.3)

`coordinator/transport/client.py` holds one channel and one generated stub per provider. It reuses
them for every Forward and Backward, across attempts, and closes the channel when the client closes.

- **Each step is built once.** The noise is applied and the tensor encoded into one `StepRequest`.
  A resend raises `delivery` and nothing else: operation key, base version, tensor metadata, digest
  and payload bytes stay the same.
- **Only `UNAVAILABLE` and `DEADLINE_EXCEEDED` are resent.** Every other status stops the step at
  once. gRPC's transparent retries are off (`grpc.enable_retries = 0`), so every send is counted.
- **Each step is bounded twice:** by `max_sends`, and by `step_deadline` on a monotonic clock. Each
  send's timeout is `min(rpc_timeout, remaining)`.
- **Backoff is full jitter:** a draw in `[0, cap]`, where
  `cap = min(max_backoff, initial_backoff × multiplier^(sends − 1))`. The pause is also cut to the
  remaining budget.

| `RetryPolicy` | Default | Note |
|---|---|---|
| `max_sends` | 4 | first send plus up to 3 resends |
| `step_deadline` | 30 s | whole step, first send to last answer |
| `rpc_timeout` | 10 s | per send; loopback Forward/Backward at B = 64 take about 40 ms (p50), at most 87 ms |
| `initial_backoff`, `multiplier`, `max_backoff` | 0.2 s, 2, 2 s | caps 0.2, 0.4, 0.8 s |

The timeouts are placeholders until the WAN measurements (T3.7, P5) set them per link and step kind.

When a step fails, `StepFailed` carries the operation key, the last status, the number of sends and
`may_have_run`. That flag becomes true once any send ended without an answer, or the answer was
unusable. After a failure the attempt sends nothing more: the client does not advance to the next
step and never opens a replacement attempt. The control plane settles whether the step ran.

### Site identity and mutual TLS (T3.4)

Each site has one certificate from the deployment CA. The certificate establishes which site is on the
other end of a connection. The assignment decides which role that site may play for one attempt, since
the same hospital owns one turn and provides compute for another. Issue the certificates with:

```
coordinator/flower_app/make_certs.sh <dir> --site inst-1 --site inst-2 --site inst-3 --site inst-4
```

This writes `sites/<id>.crt` and `sites/<id>.key` next to `ca.crt`:
- **CN and SAN:** CN = `<id>`, and the only subject alternative name is `DNS:<id>`.
- **Key usage:** both server and client authentication, so the one certificate serves either role.
- **Re-running:** keeps existing files and only adds missing sites. The Flower relay's `server.crt`
  flow is unchanged.
- **Distribution:** each site receives its own key, its certificate and `ca.crt`. Keys are
  git-ignored (`*.key`, `certs/`).

**Owner.** `SplitStepClient.connect_tls(target, provider_id, SiteTLS.from_dir(dir, my_id))`:
- **Before the handshake.** The client sets `grpc.ssl_target_name_override` to the assignment's
  `provider_id`. The handshake then succeeds only if the server's certificate names that provider,
  whatever address answered. No tensor is sent before then.
- **Before sending.** `attempt()` refuses an assignment whose provider or owner differs from the
  channel's pair.

**Provider.** `start_server(SplitStepPeer(site_id=my_id), tls=SiteTLS.from_dir(dir, my_id))`:
- **Client certificate.** The server requires one from the deployment CA. It reads the caller's site
  ID from the verified certificate (`tls.caller_site`: the single DNS name).
- **Owner check.** That ID must be the open attempt's `owner_id` before any other check, any cache
  lookup or any compute. A different site, even one resending the owner's exact bytes, gets
  `PERMISSION_DENIED` and no tensor.
- **Attempt check.** The provider opens only attempts assigned to its own site.
- **Local tests.** `SplitStepPeer()` without a `site_id`, and `start_server` without `tls`, remain
  for local tests only. A site-bound provider behind a plain port denies every caller.

| Failure | Where it stops | What the owner sees |
|---|---|---|
| No client certificate, untrusted CA on either side, server certificate for another site | TLS handshake; the provider's application never sees the request | `UNAVAILABLE`, resent within the T3.3 budget (3 sends in the tests), then `StepFailed` |
| Trusted site that is not the attempt's owner | after the handshake, first check in `SplitStepPeer.handle` | `PERMISSION_DENIED` after one send, `may_have_run` false |

### Fault injection for tests (T3.6)

`coordinator/transport/faults.py` provides `FaultInjector`, a gRPC server interceptor installed only
by `start_server(..., faults=FaultInjector(plan))`. It acts on whole application messages after TLS and
before the provider.

| Direction | Actions | Meaning |
|---|---|---|
| request | `drop` | aborted with `UNAVAILABLE` before the provider runs anything |
| request | `duplicate` | delivered twice back to back; the copy must get the same (cached) reply |
| request | `delay` | delivered after a fixed time |
| request | `hold` | delivered only after the provider has replied to a named later step (reordering within one batch in flight) |
| reply | `drop` | the provider has run the step; the reply is replaced by `UNAVAILABLE` |
| reply | `delay` | the reply leaves after a fixed time |

**Selection.** Which fault a message gets is a pure function of the plan and the message identity:
operation key, `delivery` and direction.
- `SeededFaults(seed, rates)` draws it from `derive_seed(seed, key, delivery, direction)`.
- `ScheduledFaults({(direction, kind, sequence, delivery): Fault})` names each fault explicitly.

**Trace.** Every message is recorded in the order the injector saw it, with seed, key, delivery,
direction, action and a note ("held", "released", "copy got the same reply", "rejected: …").
`replay_schedule(events)` turns the faults that fired into a schedule that repeats them.

### Compatibility

Field numbers are never reused. Adding fields or enum values is compatible. Changing a field's meaning
needs a new package (`medweave.splitstep.v2`).

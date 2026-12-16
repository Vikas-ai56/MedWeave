# 05 — Client queue

**Status:** BUILT 2026-12-13 on `feature/inference-node` for the regional-node design ·
Security-sensitive: yes (stores references and predictions on the PC) · Depends on: 03.

> **As built** (`serving/client/store.py`, `durable.py`; evidence in [PROGRESS.md](PROGRESS.md)). The design
> below is the original spec; the build follows it with these differences. The API is `DurableClient`
> (`submit` returns a ticket once the row is on disk, `result(ticket, wait)` hands the prediction over once,
> `predict` submits and waits, `status`), not `HospitalClient.predict -> Prediction | Pending`. Classes are
> the scheduler's (urgent, routine, batch), not the model's criticality; a request keeps its class across
> attempts. Expiry is per class (urgent 60 s, routine 1 h, batch 24 h, configurable), not 24 h for all, and
> every request that ends without an answer is reported to an alert callback. Backoff doubles from a
> per-class start to a per-class cap, with jitter, and never waits less than a node's retry-after. A row
> held by a sender that died is claimed again when its lease ends. The "release not served, refresh
> `Status`" row is not built (it belongs with the release lifecycle, 06). The queue file is created with owner-only permissions on POSIX,
> written with `synchronous=FULL` and `secure_delete`; it holds input file paths and, until taken, the
> prediction, never an input or a tensor. The hospital supplies disk encryption. On Windows, use directories
> with access control restricted to the intended account for both queues and private keys. The POSIX
> permission tests cannot establish Windows access control.

## Goal

A doctor's request is never lost. When the service cannot answer within the 5 s budget (outage, busy,
cold start), the request waits on the PC and completes automatically.

## Decisions locked

L13, L14 in [00-overview.md](00-overview.md); queue expiry R4.

## Design (`serving/client/`)

- **API change.** `HospitalClient.predict(model_name, source: InputRef) -> Prediction | Pending` and
  `HospitalClient.result(ticket) -> Prediction | Pending`. `InputRef` points at an input in the
  hospital's own storage (P0: one `.npy` file per Head input). The client loads it
  each time it tries, so the queue never needs a copy.
- **`queue.py` — a SQLite file (standard library)** at `~/.medweave/serving/queue.sqlite`, shared by
  every client process on the PC. A row holds: ticket, input reference, model, created time, attempts,
  next attempt time, state (`pending`, `done`, `failed`), the reason when failed, and the prediction
  once done. Never input bytes or tensors.

| Outcome of a call | What happens |
|---|---|
| Success within budget | `Prediction` returned; nothing written |
| `UNAVAILABLE` or `DEADLINE_EXCEEDED` after the one resend | Queued; `Pending(ticket)` returned |
| `RESOURCE_EXHAUSTED` | Queued with backoff; never resent at once |
| `FAILED_PRECONDITION` "release not served" | Refresh `Status`, switch plugs (06), then queue |
| `INVALID_ARGUMENT`, `UNAUTHENTICATED`, `PERMISSION_DENIED` | Failed at once, not queued |
| Tail output not finite | Failed at once with "invalid output", not queued |

- **Draining.** A background thread in each client process claims due rows atomically, so two processes
  never send the same row at once. Each attempt reloads the input and runs the Head of the release served
  at that moment, so a queued request never sends an old tensor.
- **Priority.** Each row records its model's criticality (from `Status`, 01).
  - Due rows are sent `CRITICAL` first, then oldest first.
  - Backoff is exponential with jitter: `CRITICAL` starts at 1 s with a 15 s ceiling, `ROUTINE` starts
    at 5 s with a 5 min ceiling (configuration).
- **Expiry and alerts.** A row older than R4 (24 h) fails with the reason "expired". A `CRITICAL` row
  still pending after 60 s (configuration), or expiring, raises an alert through a callback the caller
  shows to the user. The queue survives a restart of the client or the PC.
- **Prediction** gains `queued_for` (seconds spent waiting); `Pending` carries the ticket and the
  model's criticality.

## Per-file change map

| Path | Change | Drift risk | Why |
|---|---|---|---|
| `serving/client/queue.py` | new | med | local persistence |
| `serving/client/predict.py`, `__main__.py` | `InputRef`, `Pending`, `result`; CLI `queue` command (pending and failed rows) | med | public API |
| `serving/__init__.py` | export `HospitalClient`, `Prediction`, `Pending` | low | |

## Tests (`tests/unit/serving/client/`, loopback gateway)

- Gateway stopped: the request is queued, shows as pending, and completes after the gateway returns;
  the same across a client restart.
- `RESOURCE_EXHAUSTED` is queued with backoff, not resent at once.
- Two client processes share the queue and each row is sent once at a time.
- A row older than the expiry fails with its reason.
- With routine and critical rows due together, critical rows are sent first; a critical row pending past
  its alert time raises exactly one alert.
- A release switch while queued: the completed prediction reports the release that answered it.
- The queue file contains no input bytes and no tensors, only references and completed predictions.
- Runs on Linux and Windows CI.

## Docs in the same PR

- `docs/features/inference.md`: what "pending" means and where the queue lives.
- `docs/DECISIONS.md`: mark the queue decision implemented.
- `docs/inference/PROGRESS.md` row 05.

## Done when

All tests pass on Linux and Windows CI.

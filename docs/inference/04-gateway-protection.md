# 04 — Gateway protection

**Status:** SPEC, not built · Grounded at `970e971` · Security-sensitive: **yes** (second-agent review
required) · Gated by proposal item 4 · Depends on: 03.

> **Built differently in the regional-node build (2026-12-16, `feature/inference-mvp`).** Lost devices,
> fair share and admission now live in the node, not a gateway. The deny list is `denied_devices` in the
> serving manifest, not a separate SSM parameter; a PC's identity comes from its own certificate
> (`serving/node/identity.py`); fair share and admission are the node's scheduler. See DECISIONS
> 2026-12-16 "One certificate per hospital PC; the deny list and the registry are the serving manifest".
> Open from this spec: a per-hospital limit on calls in flight ahead of the global cap (found 2026-12-16:
> the cap of capacity + queue + 4 calls applies to all hospitals together, so a flood can refuse another
> hospital before the fair scheduler sees it).

## Goal

Finish the gateway's defences: block lost devices, keep one hospital's burst from slowing another,
refuse work that cannot finish in time, and prove with named tests that every refusal happens before a
worker is called and that nothing sensitive is logged.

## Decisions locked

L9, L13 in [00-overview.md](00-overview.md).

## Design (additions to `serving/gateway/`)

- **`deny.py` — lost devices.** A deny-list of device ids (certificate SHA-256), read from SSM parameter
  `/medweave/serving/deny-list` (a `FileSource` in tests) and polled with the manifest. A denied device
  is refused right after the TLS check. Blocking takes effect within one poll interval (30 s).
  `pki.sh device` prints the id to add.
- **`admission.py` — fair share and model priority.** The class of a request is the criticality of the
  model that owns its release in the serving manifest, never something the request says.
  - **Reserved capacity:** of the gateway's N worker threads, R are reserved for `CRITICAL` models.
    `ROUTINE` requests are admitted only while fewer than N − R routine requests are in flight.
  - **Per-site caps per class:** each site has a routine cap and a separate critical cap, both
    non-blocking. A routine burst from a hospital therefore never blocks that hospital's critical
    requests.
  - A request over a limit gets `RESOURCE_EXHAUSTED` at once (the client queues it, 05).
  - The server's `maximum_concurrent_rpcs` equals N, so the pool never holds more work than it can run.
  - N, R and the caps are configuration, sized from 07's measurements.
- **Deadline admission.** If the remaining deadline is below the measured warm forward time (p95 from
  03, per model, in configuration) plus the 200 ms margin, the gateway answers `DEADLINE_EXCEEDED`
  without calling the worker.

**Final check order for `Forward`**

| # | Check | Refusal |
|---|---|---|
| 1 | TLS present, single DNS name | `UNAUTHENTICATED` |
| 2 | Device not on the deny-list | `PERMISSION_DENIED` |
| 3 | Release served: latest or outgoing (one lookup in the release index) | `FAILED_PRECONDITION` |
| 4 | Site in the release's sites | `PERMISSION_DENIED` |
| 5 | Capacity for the release's class: reserved share and the site's cap for that class | `RESOURCE_EXHAUSTED` |
| 6 | Enough deadline left | `DEADLINE_EXCEEDED` |
| 7 | Request id is a UUID; tensor count and byte lengths match the contract | `INVALID_ARGUMENT` |
| 8 | Worker call | `UNAVAILABLE` / `DEADLINE_EXCEEDED` |
| 9 | Reply ids match; tensor count and byte lengths match the contract | `INTERNAL` |

The release lookup comes before admission because the class comes from the release. Messages over the
receive limit are refused by the transport before any step (03). Every refusal carries a fixed message
and no traceback.

## Per-file change map

| Path | Change | Drift risk | Why |
|---|---|---|---|
| `serving/gateway/deny.py`, `admission.py` | new | high | security boundary |
| `serving/gateway/service.py` | final check order | high | |
| `serving/deploy/aws/TEARDOWN.md` | add the deny-list parameter | low | inventory |
| `.github/scripts/require_passed.py` call in `ci.yml` | name the security tests | low | pytest exits 0 on skips |

## Tests (`tests/unit/serving/gateway/`, loopback with mTLS)

The worker call counter must read 0 after every refusal at steps 1–7.

- A deny-listed device is refused; another device of the same site is not.
- A burst from site A at its cap: site B's requests complete within their deadline.
- A routine burst that fills every routine slot: critical requests from the same and other sites are
  still admitted and complete within their deadline.
- A request cannot change its class: criticality is taken from the manifest only.
- A request for an unserved release is refused before it takes a capacity slot.
- A request arriving with less deadline than the configured forward time is refused without a call.
- A replayed `request_id` computes again from its own tensors; one caller never receives another's
  reply.
- Sites A and B interleaved from many threads: every reply equals its single-request reference.
- An oversized message is refused by the transport before it is read; a wrong tensor length is
  refused without a worker call.
- Canary: across every refusal path, no tensor bytes, values or hex forms in logs or errors.
- These tests are named in `require_passed.py`, so a skip fails CI.

## Docs in the same PR

- `docs/features/inference.md`: blocking a lost device.
- `docs/DECISIONS.md`: caps and forward-time settings once measured.
- `docs/inference/PROGRESS.md` row 04.

## Done when

All tests pass on Linux CI and are named in `require_passed.py`; a second agent's fresh-context review
has no open findings.

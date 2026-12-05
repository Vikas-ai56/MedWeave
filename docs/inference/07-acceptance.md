# 07 — Acceptance and evidence

**Status:** SPEC, not built · Grounded at `970e971` · Owner: the inference lead; every member reviews ·
Gated by the proposal · Depends on: 04, 05, 06.

## Goal

Show with measurements that inference works end to end, stays correct under faults, keeps data where it
belongs, meets the 5 s budget, and has a known capacity per worker. Anything not measured is reported
as "designed only".

## Harness

`experiments/inference/` (new): starts N client processes against either the loopback stack or the
deployed gateway, drives an open-loop arrival rate, writes JSON evidence to
`experiments/results/inference/`. Warm-up is excluded and cold starts are reported separately; every
result records sample counts, spread, hardware and versions.

## Gates

| Gate | What must be shown | Evidence |
|---|---|---|
| **A1 Correctness** | All 7,180 PathMNIST test images through the deployed path: top class equals the release's parity reference on every image; probabilities within 1e-3; every prediction names one release | `correctness.json` |
| **A2 Security** | Every 03 and 04 security test passes and is named in `require_passed.py`; canary scan finds no tensor or input bytes in gateway, worker or client logs, errors, files or the queue | CI report |
| **A3 Independence** | 16 client processes at one hospital: one deliberately slowed request delays no other; a burst from site A at its cap leaves site B within 5 s | `independence.json` |
| **A4 Release** | Publish, switch during a burst with no mixed releases, withdraw back, expire, on the deployed path | `release.json` |
| **A5 Faults** | Gateway stopped: requests queue and complete when it returns, also across a PC restart; a `ROUTINE` model scaled to zero: the first request queues or completes and none is lost; a worker killed mid-burst loses no prediction reported as successful | `faults.json` |
| **A6 Measurement** | Per request: Head and Tail time on the reference PC, bytes each way, end-to-end p50/p95/p99, split into client, network, gateway and worker; cold-start time; requests per second per worker within budget (the capacity unit); share of predictions within 5 s per hospital | `latency.json` |
| **A7 From a hospital network** | A6 from a real hospital (or a network like one) in the R1 region | `wan.json` |

## Demo

1. Show the served release and its cut contract.
2. Classify public test images from two hospitals at once; show that only cut tensors crossed (byte
   counts) and the input and prediction stayed on each PC.
3. Burst from one hospital; the other stays within 5 s.
4. Cut the network: the request shows pending and completes when the network returns.
5. Withdraw the release; every hospital falls back to the previous one; predict again.

## Docs in the same PR

- `docs/features/inference.md`: results summary linking each evidence file.
- `docs/DECISIONS.md`: measured capacity per worker, cold-start time, chosen caps and windows.
- `docs/inference/PROGRESS.md`: gate rows with evidence links.

## Done when

A1–A6 pass with evidence committed; A7 is measured or listed as open with the reason.

# 08 — Neighbour-region placement

**Status:** BUILT (not committed) · Security-sensitive: **yes** · Depends on: regional node, scheduler (04).

A node that cannot serve a request in time hands it to a neighbouring node and returns the neighbour's
answer to the hospital. The hospital sees a slower answer instead of a refusal.

## When a node forwards

| Trigger | Condition |
|---|---|
| Workers down | All of this node's workers failed for the release (remembered for a cooldown, default 3 s). While down, requests go straight to a neighbour; after the cooldown the next request probes the workers again. |
| Busy | The scheduler would refuse the request ("busy"). The neighbours are tried before the refusal is sent. |
| Faster neighbour | Urgent requests only: a neighbour's expected wait plus the round trip beats this node's own expected wait by a margin (default 20 ms). |

A request that expired while waiting for a slot is not forwarded (no time left). With no neighbours
configured nothing changes: a node behaves as before and the client fails over between nodes.

## Choosing a neighbour

Each node polls its neighbours (`Report`, default every 1 s) for load and for the releases whose workers
can serve now, and measures the round trip. A neighbour is a candidate when its report is fresh (under 3
intervals), it can serve the release, it did not recently fail to answer (2 s cooldown), and
round trip + expected wait + service time fits in the time left. Candidates are tried in order of
(expected wait + round trip). The wait is computed from the report the way the scheduler computes it.

## Rules

- **One hop.** A node never forwards what it received from a neighbour.
- **Same request.** The request id, class and deadline travel; the deadline shrinks by the time already spent.
- **Neighbour caps foreign work.** At most `max(1, capacity/2)` forwarded requests at once, else `RESOURCE_EXHAUSTED`.
  Forwarded work is scheduled under the hospital's own name, so fair share still counts it, and under the
  lowest of requested class, site ceiling and model ceiling.
- **Neighbour re-checks.** Entitlement and tensor sizes are checked again; the origin's word is not enough.
- **Origin limits itself.** At most 8 forwards in flight (`--max-forwards`).
- **Identity.** Nodes call each other with a *peer* certificate (`python -m serving.pki issue-peer`): client
  authentication only, unit `peer`. A neighbour accepts `Relay` and `Report` only from a certificate whose
  unit is `peer` and whose name is one of its own configured neighbours (so neighbours are configured in
  both directions). A hospital's device certificate and an unlisted node are refused; a peer certificate
  cannot pass as a hospital on `Forward`.
- **Privacy.** Only the cut tensor moves, as before.

## What the hospital sees

Trailing metadata `x-medweave-served-by` (the node whose workers ran it), `x-medweave-forward-ms` (time spent
forwarding) next to the existing node and class headers. `Prediction.served_by`, `.forward_ms`, `.forwarded`.

## Running it

`python -m serving.node ... --peer frankfurt=10.0.0.4:7001 --peer mumbai=10.0.0.9:7001 --peer-cert node-a-peer.crt --peer-key node-a-peer.key`
(`--report-interval`, `--forward-margin`, `--max-forwards`).

## Not done

- Per-model fair share across forwarded work; TLS name override for neighbours addressed by IP.
- The neighbour's urgent cap is not modelled in the load estimate (a demoted urgent request waits as routine).

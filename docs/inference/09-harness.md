# 09 — Measurement and fault-injection harness

**Status:** Built at `66532ec` · Code: `serving/harness/` · Run: `python -m serving.harness <scenario>`

Runs a cluster of real processes on one machine (a Backbone worker and a regional node per region, mutual TLS,
neighbours configured) and applies a load while faults happen on a timeline. Every link goes through a TCP
proxy, so distance, a slow worker, a hung link and a cut link are injected with no change to the code under test.
The harness kills workers and nodes with `Popen.kill()`. The separate `worker-hang` scenario
requires POSIX stop and continue signals. Run that scenario on Linux or macOS.

Loopback connections to the proxy target have a 200 ms connect timeout. Windows can take about
two seconds to refuse a connection after a worker dies. The proxy disables Nagle buffering in both
directions so that small writes follow the configured link delay. Remote connections retain the
five-second connect timeout. The CPU runner uses one thread per ONNX operation and allows concurrent
requests. Record the revision and settings when comparing timings with older runs.

- **Load:** open loop. Arrivals are drawn up front (Poisson), latency is counted from when a request was due, so
  queueing is not hidden. The report carries `gen lag`, how late the generator started requests; above 100 ms it
  prints a warning, because then the numbers measure the generator. One process drives about 150 requests/s.
- **Distance:** approximate one-way latencies between the four regions (Mumbai-Singapore 35 ms ... Mumbai-Sydney
  75 ms) are applied on client-to-node and node-to-neighbour links. They are rough; real numbers come from EC2.
- **Model cost:** the PathCNN Backbone takes 0.1 ms, so a node cannot be saturated on one laptop. `service_ms` adds
  delay on the node-to-worker link (in each direction) to stand in for a heavier model.

| Scenario | What it shows |
|---|---|
| `baseline` | reference latency and throughput |
| `worker-failure` | a region's workers die; same fault met three ways: alone, client failover, neighbours |
| `node-failure` | a whole node dies; its hospitals fail over, others never notice; the node returns and is used again |
| `worker-hang` | a frozen worker (alive, silent): slower to detect than a dead one |
| `priority-flood` | batch flood far beyond capacity; urgent keeps its latency |
| `scale-out` | goodput on 1, 2, 3, 4 nodes at the same per-node load |
| `scale-up` | goodput on one node with 1, 2, 4, 8 slots |

## Results (this laptop, 2026-12-14; `service_ms` 60 for scale-out and flood, 40 for scale-up)

- **worker-failure** (Mumbai workers killed 6 s to 16 s, 20 requests/s from Mumbai's hospital):
  alone 0% answered during the fault (outage 9.9 s); failover 100%, median 84 ms (was 9 ms);
  neighbours 100%, all forwarded, median 84 ms. After restart the neighbour variant keeps forwarding about 15%
  of requests for a few seconds (the 3 s cooldown before the node tries its workers again).
- **node-failure:** Mumbai's hospital 100% answered throughout, median 84 ms while its node was down, back to 7.5 ms
  after; Tokyo's hospital unaffected. (Found and fixed on the way: gRPC's default reconnect wait of up to two
  minutes left a recovered node unused; the client and node channels now reconnect within 2 s.)
- **worker-hang:** 79% answered while frozen (36 requests lost, longest outage 1.8 s), then 100%.
- **priority-flood** (120 batch requests/s at one 2-slot node): urgent 100% answered, median 142 ms, p95 322 ms;
  batch 18% answered, median 1.9 s.
- **scale-out:** 31, 62, 92, 121 answers/s on 1 to 4 nodes (about 30 per node, 93% of the 33/s the slots allow).
- **scale-up:** 11.3, 22.3, 45.0, 88.9 answers/s with 1, 2, 4, 8 slots.

## Limits

Numbers are from one machine with an untrained model, simulated distance and simulated model cost. They show
behaviour and scaling shape, not WAN or GPU performance. The harness needs only the cluster's address list, so
the same scenarios can later point at EC2 nodes (not done).

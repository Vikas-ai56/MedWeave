# MedWeave Observatory

A walkthrough of the distributed training pipeline, built for showing it to someone in about fifteen
minutes. Eight screens, one per idea: who coordinates, what one batch sends, how four hospitals train
together, what happens when messages go wrong, how a version is published, what happens when the
coordinator dies mid-publish, how the model is served, and what is proven versus still pending.

Nothing on the live screens is drawn from a script. Each button starts the real code (etcd voters,
hospital processes, the coordinator, the split-step transport, the serving scheduler) and the page shows
what those processes report.

## Running it

```bash
venv/Scripts/python.exe -m observatory --build     # first time: builds the page, then serves it
venv/Scripts/python.exe -m observatory             # afterwards
```

Open <http://127.0.0.1:8090>. Press **Start the demo** once: it starts five etcd voters and a run
(about 15–20 s). Use ← / → to move between screens.

Requirements:

- the project venv (system Python has the wrong protobuf for the generated stubs);
- etcd 3.6.17: `MEDWEAVE_ETCD_BIN`, else the bundled copy under `.medweave_local/c1/etcd/`, else `etcd` on `PATH`;
- Git history containing `6cf2b07` for Serve. In a shallow checkout, use the fetch command shown by the screen.
- Node 20+ only to build the page (`observatory/web`, `npm install` then `npm run build`).

Data: if the real PathMNIST partitions exist under `.medweave_local/t21-data/pathmnist/partition-seed0/`,
the demo trains on them with 32 batches per hospital. Otherwise it provisions a tiny synthetic set
through the production partitioning code and uses 4 batches; the page says which in its footer.
`MEDWEAVE_DEMO_SYNTHETIC=1` forces the synthetic set.

Everything the demo writes goes to `.medweave_local/observatory/` (runs, certificates, evidence files).
Each live scenario gets its own etcd namespace, so runs never see each other.

## The screens and where each one reads from

| Screen | Mode | Source |
|---|---|---|
| 1 Cluster | live | etcd's own status of each voter (leader, term, raft index), the coordinator's leader key and its lease TTL. Clicking a voter stops or restarts it. |
| 2 One batch | live | one owner turn through `SplitStepClient` / `SplitStepPeer` over mutual TLS; tensor shapes, sizes and SHA-256 are read off the wire. |
| 3 Train together | recorded / live | the T5.3 overlap run (`recorded/t53-overlap.json`, revision `970e971`), or the round from screen 5 once it has run. |
| 4 Faults | live | the production `FaultInjector` on a real turn; the fingerprints are compared with the same turn run with no fault. |
| 5 Publish | live | `overlap_run` from the four-process harness: hospital processes, the coordinator's report, the artifact regions, a same-work reference. |
| 6 Recover | live | a coordinator stopped at the lock point and killed; hospital A takes over through etcd and finishes from the records. Seven checks, each from etcd or the checkpoints. |
| 7 Serve | live | the inference scheduler pinned to `6cf2b07`, extracted with `git show` and run unchanged. Model time is a 40 ms sleep, so the numbers measure the queue. |
| 8 Evidence | recorded | `recorded.py`: each headline number with the commit and date it was measured at, plus a block for whatever ran during this session. |

## Layout

```
observatory/
  app.py          FastAPI routes; serves the built page
  lab.py          the live lab: etcd voters, launches, publish and recover scenarios, a 0.3 s observer
  narration.py    turns coordinator report lines into plain sentences
  transport.py    one-batch and fault scenarios on the split-step transport
  serving.py      loads and drives the pinned serving scheduler
  recorded.py     the recorded overlap replay and the evidence table
  environment.py  etcd, data and certificate discovery
  web/            Vite + React page (one file per screen in src/screens/)
```

The page polls `GET /api/state?since=<seq>` every 500 ms; everything else is a plain POST that starts a
scenario in a background thread. Only one scenario runs at a time (409 otherwise).

## Honesty notes

- Screen 3's recorded overlap is one machine, one run. Screen 5's live number varies with the laptop.
- In the recover scenario, D's update is held back on purpose so the locked list is A, B and C; D did
  not crash.
- The serving scheduler is a teammate's branch that is not merged here; screen 7 says so.
- The evidence table marks scale-out and scale-up as pending because those benchmarks have not been run.

# MedWeave Observatory

One page that explains and demonstrates MedWeave: four hospitals in four AWS regions train one PathMNIST
classifier together while their images stay home. It replaces the earlier eight-screen Observatory page
and the separate session dashboard (`dashboard/frontend`).

The page mixes three kinds of data, and every panel says which one it shows:

| Label | Meaning |
|---|---|
| Live · this machine | read from processes the backend started on this computer (etcd voters, hospitals, coordinator) |
| Lab offline | a live panel whose backend is not answering; nothing on it is presented as current |
| Recorded · AWS | from the AWS run `g3-1216` or the inference evaluation, through the evidence bundle |
| Recorded · local | from a recorded run on one machine (four-process overlap, etcd failover, noise, T2.1) |
| Simulation | generated in the browser or with a fixed service time; always named as such |
| Explanation | a diagram or interactive explainer, not a measurement |

Nothing falls back from live to simulation without saying so, and no view invents a prediction.

## Running it

Windows (PowerShell), from the repository root:

```powershell
venv\Scripts\python.exe -m observatory            # builds web\dist on first run, then serves http://127.0.0.1:8090
venv\Scripts\python.exe -m observatory --build    # rebuild the page after changing web\
```

Linux or WSL (use a Linux venv; the Windows `venv\` does not run there):

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m observatory                   # http://127.0.0.1:8090
```

Page development with hot reload, backend in a second terminal:

```powershell
cd observatory\web; npm install; npm run dev      # http://localhost:5173, proxies /api and /session to :8090
```

```bash
cd observatory/web && npm install && npm run dev
```

Reading the AWS deployment (Resilience › AWS, and an "AWS · n/5 up" chip in the top bar):

```powershell
venv\Scripts\python.exe -m observatory --cloud     # uses AWS_PROFILE, else the `medweave` profile
```

The backend asks each of the five hosts over SSM, every 15 s, which `medweave-*` services are active and
what its etcd voter sees, and reads epoch, coordinator lease and latest version from Mumbai's etcd. It is
read-only for servers: nothing on the page starts, stops or changes one. Inference › One request can
also send one of the nine bundled test tiles for a real prediction (`POST /api/cloud/infer`): the backend
relays it over SSM to the control plane on Mumbai (`127.0.0.1:8095/api/infer`), which runs Head and Tail
and calls a Backbone gateway over mTLS gRPC. Expect about 2 s per request, most of it the SSM relay. Credentials stay in the backend; the
browser gets `/api/cloud` without instance ids, the account id or addresses. The instances must already be
running (about $0.81/h for the five); the page does not start them.

Requirements: Node 20+ to build the page. For the live lab: etcd 3.6.17 (`MEDWEAVE_ETCD_BIN`, else
`.medweave_local/c1/etcd/`, else `etcd` on `PATH`) and Git history containing `6cf2b07` for the priority
queue. Recorded views work with neither.

Checks:

```bash
cd observatory/web && npm run typecheck && npm run build
PW_CHANNEL=msedge npm run test:e2e                # or: npx playwright install chromium, then npm run test:e2e
python -m pytest tests/unit/observatory -q
```

The end-to-end suite builds the page, serves it with `vite preview` and mocks the backend, so it needs no
lab, etcd or cloud access.

## What is on the page

| Area | Views |
|---|---|
| Overview | 3D globe of Mumbai A, Singapore B, Tokyo C, Sydney D and the Seoul witness (2D map toggle, reset view, click a site to fly to it and open its inspector); per-round training traffic and publication; overlap, accuracy and cost |
| Training | Follow one image (nine stages, the image never crosses the boundary, plus one real turn from the lab); the split model in 3D with an explode slider; train together (AWS round Gantt with clock uncertainty, local four-process replay); placement ("Why this provider?"); publish (recorded v0 to v5, live round); boundary and its limits; the sequential session (coordinator database or labelled simulation) |
| Inference | one request stage by stage (research prototype, no prediction shown); the priority queue (real scheduler, 40 ms simulated service time); results measured on AWS |
| Resilience | cluster (start and stop the lab, stop and start voters); recover (kill the coordinator mid-publish); message faults; why three of five voters |
| Experiments | every recorded chart with a table view, CSV, its source and "What this means" |
| Evidence | properties with honest statuses, the 17-claim manifest, what this session has shown |

Always available: the source indicator, the live model version, **Guided demo** (quick, about 3 minutes;
full walkthrough, about 10 minutes, which also shows each step's technical detail and gives time to read
it), full screen, motion and theme settings (night, paper), map layers, and **Ctrl K** to jump anywhere.
The guided demo is a recorded replay: it moves between views and drives their animations, and it starts
no process and sends no write request.

## Where the old screens went

| Before | Now |
|---|---|
| Observatory 1 Cluster, lab start and stop | Resilience › Cluster |
| Observatory 2 One batch | Training › Follow one image, "Run one real turn" |
| Observatory 3 Train together, recorded replay | Training › Train together (AWS rounds and the local replay) |
| Observatory 4 Faults | Resilience › Message faults |
| Observatory 5 Publish | Training › Publish, "Run it here" |
| Observatory 6 Recover | Resilience › Recover |
| Observatory 7 Serve | Inference › Priority queue |
| Observatory 8 Evidence | Evidence › Properties and This session |
| Session dashboard: weave, institutions, turns, session, events | Training › Session |
| Session dashboard: CSV of turns, simulation mode | Training › Session (CSV button; Simulation toggle, labelled) |
| Session dashboard: loading, empty, stale and error states | Training › Session, same states, worded for each case |

The session dashboard's API is mounted under `/session` on the Observatory backend
(`observatory/app.py`), so one process serves both. `dashboard/` itself is unchanged and still runs alone.

## Layout

```
observatory/
  app.py              FastAPI: lab routes under /api, the session dashboard under /session, the built page
  evidence_bundle.py  builds web/src/records/recorded.json and web/public/samples from recorded evidence
  lab.py, transport.py, serving.py, recorded.py, narration.py, environment.py   the live lab (unchanged)
  web/
    src/api/          typed client: one function per backend route, polling of /api/state
    src/records/      the evidence bundle and its typed accessors, the session simulation
    src/domain/       sites, model parts, classes, rounds
    src/scene/        three.js: the globe and the split model
    src/demo/         guided demo script and its single timer
    src/views/        one folder per area
    src/components/   provenance labels, charts (hand-drawn SVG), sheets, lab gate
    e2e/              Playwright suite
```

State uses small stores read through `useSyncExternalStore`; routing is the URL hash, so every view can be
linked and reloaded. There is no chart library: charts are SVG with a table view and CSV for each.

## Evidence bundle

`web/src/records/recorded.json` is generated, not hand-edited:

```bash
python -m observatory.evidence_bundle --ref docs/ieee-paper --samples PATH/pathmnist.npz
```

It reads the evidence tables from the given Git ref and keeps only sanitized fields: no account ids,
instance ids, private addresses, credentials or raw logs. Regenerate it when the recorded evidence
changes, and commit it with the change that needed it.

## Limitations

- The page reads AWS results as recorded evidence. It does not connect to, start or change any cloud
  resource, and it has no AWS credentials.
- The live lab runs five etcd voters and four hospitals on one machine. Its timings show the mechanism,
  not WAN behaviour.
- etcd failover with two voters down was measured on one machine only. The same test across regions has
  not been recorded.
- Inference shows measured timings and the ground-truth label. It shows no prediction, because the page is
  not connected to the inference deployment.
- The priority queue runs the real scheduler with a 40 ms sleep in place of the model.
- The boundary view does not claim formal privacy: feature maps can leak information, and the noise
  results are a single seed.
- Averaging four concurrent updates scored 9.93 points below sequential turns (T2.1). The page shows
  this as a negative result.
- The guided demo is a replay. Live scenarios start only from their own buttons.

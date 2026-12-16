# 03 — Deployed path

**Status:** SPEC, not built · Grounded at `970e971` · Security-sensitive: **yes** (internet-facing;
second-agent review required) · Gated by proposal items 1–4, 7 and an explicit AWS and Modal go-ahead ·
Depends on: 02.

## Goal

One image travels PC → gateway on AWS → worker on Modal → PC and gives the right answer, with a
time breakdown. The same code runs on loopback in CI. The gateway is internet-facing from its first
deploy, so its safety core is part of this slice, not a later one.

## Decisions locked

L9, L10, L11, L13, L18, L19 in [00-overview.md](00-overview.md).

## Worker (`serving/worker/`)

- **`app.py` — a plain ASGI app on uvicorn (already pinned, `requirements.txt`).**
  - Startup, once: reads `release.json` and the Backbone file its card names (`part_file_name`, 01)
    from its deployment folder; loads it with `load_backbone` (02), which checks the card's SHA-256
    before the runtime reads the bytes, loads only the runner for the card's format, and checks the
    file's inputs and outputs against the contract; keeps the contract's specs and request size; runs
    one warm-up input.
    `GET /healthz` answers only after that.
  - `POST /v1/forward`, in this order:
    1. `X-MedWeave-Worker-Key` equals the worker key (constant-time compare) → else 401;
    2. body no larger than this release's request size plus 1 KiB, and parses as `ForwardRequest` →
       else 400;
    3. `release_id` is this deployment's → else 409;
    4. `from_bytes` (01): tensor count and byte sizes match the contract → else 400;
    5. run the Backbone, `to_bytes`, reply `ForwardReply` with the same `request_id` and `release_id`.
  - Error bodies are fixed strings. One log line per request: time, `request_id`, status, bytes,
    compute ms. Never tensor bytes, values or hashes of values. The request path is constant, because
    Modal records request paths.
- **`providers/modal_server.py` — Modal glue, the only file that imports `modal`.**
  - One Modal app per release, named from the model and a short release id.
  - Image: Python with `serving/requirements/worker.txt`, the `serving` package and the release folder
    without `plugs/`.
  - Runs `app.py` as a Modal Server, not a Function, because Functions keep inputs and outputs for up to
    7 days. The exact decorator and options are taken from Modal's Servers guide when building.
  - Settings: region from R1; minimum containers 2 for `CRITICAL`, 0 for `ROUTINE`; a maximum
    concurrency per container; the worker key from a Modal Secret; Modal's proxy authentication on
    (the default); no memory snapshots.
  - Worker hardware (CPU or a GPU type) is a per-model setting of the release tool, not of the
    importer. PathCNN v1 runs on CPU. A TensorRT or Torch-TensorRT Backbone runs only on the GPU type
    it was imported on, so `import-backbone` runs on that GPU type and the release tool deploys there.
  - GPU work that lands with the first GPU worker: a device option for the ONNX and PyTorch runners
    (TF32 off); the worker image pinned to the set tested on an L4 on 2026-12-05 (02: torch 2.15.0 with
    CUDA 13.2, `torch-tensorrt==2.15.0`, `tensorrt-cu13==11.4.0.106`, `cuda-python==13.5.0`); and the
    trained checkpoint imported in a TensorRT format on the worker's own GPU type.

## Gateway (`serving/gateway/`, no model runtime)

| Module | Job |
|---|---|
| `tls.py` | Server credentials from this slice's PKI with client certificates required. Site id = the single `peer_dns` name in the verified certificate; device id = SHA-256 of the certificate. Same approach as training's `coordinator/transport/tls.py:44`, `:50-56`, written separately so serving does not import `coordinator` |
| `manifest.py` | `ManifestSource` protocol with `FileSource` (tests, local) and `SsmSource` (deploy: parameter `/medweave/serving/manifest`, polled every 30 s, the last good copy kept when a read fails or does not parse). Each load builds a release index once (release id → model, class, sites, worker, contract), so a request needs one lookup. A manifest with a release whose request exceeds the receive limit is refused the same way, with a log line naming the release |
| `workers.py` | `WorkerClient`: one httpx client for the process, created at start, that keeps connections to each worker open and reuses them, so a TLS handshake happens per connection, not per request; headers `Authorization: Bearer <Modal proxy token>` and `X-MedWeave-Worker-Key`; on 503 or a connection error, retries with backoff until the deadline less a 200 ms margin, then gives up |
| `service.py` | `Forward` and `Status` handlers |
| `__main__.py` | `python -m serving.gateway --config gateway.toml` |

**`Forward` check order in this slice** (04 adds the deny-list, fair share and deadline admission):

1. TLS present and a single DNS name → else `UNAUTHENTICATED`;
2. `release_id` is the latest or outgoing release of a served model (one lookup in the release index)
   → else `FAILED_PRECONDITION` "release not served";
3. the caller's site is in that release's `sites` → else `PERMISSION_DENIED`;
4. `request_id` is a UUID; `from_bytes` (01) against the release's contract inputs → else
   `INVALID_ARGUMENT`;
5. forward to the release's worker with the remaining deadline less 200 ms; worker gave up →
   `UNAVAILABLE`; deadline passed → `DEADLINE_EXCEEDED`;
6. `reply_matches` and `from_bytes` against the contract outputs → else `INTERNAL` with a fixed
   message and nothing returned.

The gateway checks sizes with `from_bytes` (a read-only view, no copy) and forwards the bytes. The gRPC
receive limit is set once at start from `max_request_bytes` in `gateway.toml` (default 4 MiB, gRPC's
own default), so the transport refuses an oversized message before it is read; raising it needs a
restart. `Status` returns only the releases whose `sites` include the caller. Logging follows the worker's rule; the
gateway's line adds site, device id prefix, model and release.

## Client, first version (`serving/client/`)

- `plugs.py`: plug store at `~/.medweave/serving/plugs/<release_id>/`, holding `release.json` and
  `<site>/`. A release is loaded once, not per request: `release_id(...)` (01) over its cards must equal
  its `release_id`; its Head and Tail cards' contract id and Backbone SHA must equal the release's; each part's
  inputs and outputs must equal the contract (02). The loaded release keeps the contract's specs for
  `to_bytes` and `from_bytes`.
- `call.py`: one gRPC channel per process with the device certificate, server name pinned, opened once
  and kept open, so the mTLS handshake happens once rather than per request. Deadline =
  5 s less the time already spent. One resend of the same bytes on `UNAVAILABLE` or
  `DEADLINE_EXCEEDED`, inside the deadline (the resend pattern of training's `RetryPolicy`,
  `coordinator/transport/client.py:63-82`, with two sends instead of its default four; written
  separately).
- `predict.py`: `HospitalClient.predict(model_name, inputs, head=None, tail=None) -> Prediction` with
  `Prediction(request_id, model_name, release_id, outputs, timings)`. `inputs` and `outputs` are named
  arrays as the Head and Tail cards declare them; `head` and `tail` pick a plug by name when a site
  has several. Labels stay in the Tail card. Head → `to_bytes` → `Forward` → `reply_matches` and
  `from_bytes` → Tail. A Tail output that is not finite fails the request with "invalid
  output" and is never shown. Slice 05 changes the input to a reference and adds `Pending`.
- `__main__.py`: `predict --model <name> --input <tensor>=<file.npy>` (prints the top label of each
  labelled output); `status`.

## Certificates (`serving/deploy/pki.sh`)

A CA used only for inference, separate from training's `make_certs.sh`, so training certificates never
grant inference access.

| Command | Issues |
|---|---|
| `pki.sh init` | Inference CA |
| `pki.sh gateway <dns-or-ip>` | Gateway server certificate |
| `pki.sh device <site-id> <device-id>` | Client certificate: SAN `DNS:<site-id>`, CN `<device-id>`; prints the fingerprint for the deny-list |

Site ids must be lowercase DNS labels, the same check as `make_certs.sh:29`; the extension layout
follows `make_certs.sh:73`.

## AWS (`serving/deploy/aws/`)

| Item | P0 choice | Why |
|---|---|---|
| Instance | One t4g.small (arm64), Amazon Linux 2023, public subnet, Elastic IP | Cheapest setup that keeps mTLS in the gateway (about $16/month in us-east-1; less in Mumbai) |
| Network | Security group: 443 from R7's allow-list; 22 from the operator's address only | |
| Secrets | SSM Parameter Store SecureString: Modal proxy token, worker key | No extra charge; read once at start |
| Manifest | SSM parameter `/medweave/serving/manifest` (its version history is the audit trail) | Written by the release tool (06) |
| Permissions | Instance role: `ssm:GetParameter` on `/medweave/serving/*` only | |
| Inventory | One CloudFormation stack, tag `project=medweave-inference`; SecureStrings are created with the AWS CLI and listed in `TEARDOWN.md` | Deleting the stack plus that list removes everything |
| Budget | One monthly AWS Budget with actual and forecast alerts | Free |
| Install | `install_gateway.sh` over SSH: venv from `serving/requirements/gateway.txt`, systemd unit | No container runtime on the host |

Files: `gateway.yaml` (CloudFormation), `install_gateway.sh`, `TEARDOWN.md`, `README.md`.

## Dependencies (new)

| Package | Where | Why |
|---|---|---|
| `httpx==0.28.1` | gateway | worker calls; already installed as a transitive package, now pinned directly |
| `boto3` (pinned at build) | gateway, operator | SSM parameters |
| `modal` (pinned at build) | operator only | deploying workers |

## Per-file change map

| Path | Change | Drift risk | Why |
|---|---|---|---|
| `serving/worker/` | new: `app.py`, `providers/modal_server.py`, `__main__.py`, `__init__.py` | high | runs on a third party |
| `serving/gateway/` | new: `tls.py`, `manifest.py`, `workers.py`, `service.py`, `__main__.py`, `__init__.py` | high | security boundary |
| `serving/wire/inference_pb2_grpc.py` | generated: add `--grpc_python_out=.` to the command in `protos/README.md` | low | the `Inference` client stub and server base the gateway and client need |
| `serving/client/` | new: `plugs.py`, `call.py`, `predict.py`, `__main__.py`, `__init__.py` | high | holds a device certificate |
| `serving/deploy/` | new: `pki.sh`, `aws/gateway.yaml`, `aws/install_gateway.sh`, `aws/TEARDOWN.md`, `README.md`, `smoke.py` | med | provisioning |
| `serving/requirements/` | new: `gateway.txt`, `operator.txt` | low | |
| `requirements.txt` | add `httpx`, `boto3` with reason lines | low | CI |
| `.github/workflows/ci.yml` | Windows job runs `tests/unit/serving/client` | low | PCs may run Windows |

No training file changes.

## Tests

**CI, loopback (`tests/unit/serving/gateway/`, `…/worker/`, `…/client/`):** the real gateway with a
`FileSource` manifest, the real worker app under uvicorn, the real client, and a release built in the
test from a seeded, untrained PathCNN (02).

- End to end equals the local chain of the same files exactly (same runners, same CPU).
- Gateway refuses, without calling the worker (call counter stays 0): no client certificate, an untrusted
  CA, a certificate with two DNS names, an unserved release, a site outside the release, a wrong tensor
  count, a wrong tensor length, a message over the receive limit, a non-UUID request id.
- Worker refuses: a missing or wrong key, another release's id, an oversized body, a wrong tensor count
  or length.
- A manifest with a release larger than the receive limit is refused, and the last good copy stays
  served.
- `WorkerClient`: retries 503 until the deadline less the margin, then `UNAVAILABLE`.
- A worker reply with another `request_id` or `release_id`, or a wrong tensor count or length, is
  discarded.
- A Tail output containing NaN is never shown; the request fails with "invalid output".
- A client whose `release.json` cards do not give its release id refuses to load it.
- Connections are reused: across 100 requests from one client, the gateway sees one client connection
  and opens one connection to the worker.
- `Status` lists only releases that include the caller's site.
- Canary tensor: its bytes, values and hex form appear in no log line or error at the gateway, worker
  or client; none of them writes a file.
- Import rules: the gateway imports no runtime library (`onnxruntime`, `torch`, `tensorrt`).

**Deployed (`serving/deploy/smoke.py`, run by hand):** one image, then all 7,180 test images through
the deployed path; JSON with per-request timings (client Head and Tail, network, gateway, worker
compute) for the first cold request and for warm requests, written to
`experiments/results/inference/deployed_smoke.json`.

## Risks

- A Server with no warm container answers 503 and does not queue. `ROUTINE` models rely on the gateway
  retry plus the client queue (05); measure the cold start here.
- Modal logs (stdout, stderr, request paths) are stored in the US. Nothing the worker prints may
  contain data.
- One gateway instance is a single point of failure. Accepted for P0; the client queue absorbs outages.

## Docs in the same PR

- `docs/CODEBASE.md`: rows for `serving/worker/`, `serving/gateway/`, `serving/client/`,
  `serving/deploy/`.
- `docs/features/inference.md`: running a client; what leaves the PC; where things are deployed.
- `serving/deploy/README.md` and `TEARDOWN.md`: every provisioned resource and how to remove it.
- `docs/DECISIONS.md`: measured cold and warm latency; the region chosen (R1).
- `docs/inference/PROGRESS.md` row 03.

## Done when

CI loopback suite green on Linux (client tests also on Windows); the deployed path answers one image
correctly and all 7,180 with 100% top-class agreement against the release's parity reference; timings
recorded; the teardown list matches what exists; a second agent's fresh-context review has no open
findings.

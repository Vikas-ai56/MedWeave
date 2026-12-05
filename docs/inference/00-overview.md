# 00 — Inference overview

**Status:** SPEC, not built · Written 2026-12-03, grounded at `970e971` (`feature/distributed-training`) ·
Security-sensitive: yes (new internet-facing service, two new trust parties) · Owner: the inference
lead · Gated by [proposal.md](proposal.md) for slices 03–07.

## What inference is

MedWeave serves the **latest stable checkpoint** of each model to every hospital node that is allowed
to use it. Producing checkpoints (parallel training, merging, conflicts) is the training team's work;
inference takes a finished checkpoint and serves it.

A hospital PC runs that hospital's private **Head** and **Tail**. MedWeave runs the shared **Backbone**:
a **gateway** on AWS that every PC connects to, and **workers** on a serverless GPU provider (Modal
first) behind it. Per request, only the cut tensors cross the network; the input and the prediction
stay on the PC.

```text
Hospital PC                         Gateway (AWS)                        Worker (Modal)
───────────                         ─────────────                        ──────────────
input (e.g. image) ─▶ Head plug
   cut tensors ────────── mTLS ────▶ who is calling (certificate)
                                     allowed for this release?
                                     right number and size of tensors?
                                     ───────────── HTTPS ──────────────▶ Backbone (one release)
   ◀──────────────────────────────── reply checked ◀─────────────────── features
features ─▶ Tail plug ─▶ prediction (stays on the PC)

No answer within the 5 s budget → the request waits in the PC's queue and completes later.
```

## Terms

| Term | Meaning |
|---|---|
| **Model** | What a hospital asks for by name (e.g. `pathmnist`), with a criticality |
| **Release** | One checkpoint of a model prepared for serving: one Backbone, its plugs, a release manifest. Id = content fingerprint |
| **Backbone** | The shared middle part. Runs only on workers |
| **Plug** | A Head or a Tail of one hospital. A site can have several Heads (one per input type) and several Tails (one per task), each with a name. Runs only on PCs. Its file stays at its hospital |
| **Cut contract** | The tensors the Backbone takes in and gives out: names, order, number type, shape. Fixed per release, so requests carry only bytes. Id = fingerprint |
| **Importer** | Turns a training checkpoint into release files with one pipeline for every model. Each model family supplies an **adapter**: how to build its parts from training's code, what its plugs take in and give out, and its parity samples. Each file format has one **exporter** |
| **Runner** | Runs one part file. One runner class per file format: ONNX Runtime, PyTorch (`torch.export`), TensorRT engine, Torch-TensorRT. The part's card names its format |
| **Serving manifest** | The gateway's list: per model, the latest release and, during a handover, the outgoing one |

## Boundaries

1. **Serving never imports training code**, except inside an importer.
2. **The gateway never runs a model.** It checks identity and bytes, and routes.
3. **Workers run only a Backbone; PCs run only plugs.**
4. **A plug fits exactly one release.** Plugs can differ by input type (image, text, sensor) as long as
   they match the release's cut contract. A plug never moves to another Backbone version, because
   training adapts the Head and Tail to one Backbone.
5. **What can be served is decided case by case.** See "Serving cases" below.

## Serving cases

A Head and Tail are trained together with one Backbone version, so they always ship together. Matching tensor shapes alone is not enough. The deciding question for each case is how the computation runs per request.

| Case | Example | What travels per request | Status |
|---|---|---|---|
| A. Single prediction | Today: a 28×28 tissue tile → 9 tissue classes | One tensor each way, 25,088 B | P0 |
| B. Several tasks, one Backbone | Separate Tails for tissue class, tumour grade, a risk score | Same as A; each Tail is a plug | Fits; training trains each Tail |
| C. Several input types, one Backbone | Heads for different scanners, stains or another imaging modality | Same as A; each Head is a plug | Fits; training makes each Head work with the Backbone |
| D. Embeddings for search | The Tail outputs a vector for similar-case search or cross-lab quality checks; the index stays on the PC | Same as A | Fits; the PC's index is rebuilt for each new release |
| E. Large images | A whole-slide image cut into thousands of tiles, one answer per slide | One request per tile; the PC combines the results | Fits per tile; needs batching later for time and cost |
| F. Several inputs in one prediction | A tile plus clinical values together | Several tensors in one request, in contract order | Format ready; refused in P0 |
| G. Over time | Video, monitoring streams, sensor or robot state | A running state from one request to the next | Later; possible without memory on the service if the PC keeps the state and sends it each time |
| H. Generative | Writing a report word by word, generating images | One round trip per step and memory on the service | Out; needs a different design |

**The rule behind the statuses:** one pass per request; fixed tensor sizes per release; a private Head
(published attacks rebuild images from what a known public Head sends); plugs light enough for an
ordinary CPU PC. An open-weights model is served when it is split, its Head is trained privately
through MedWeave, and it falls in cases A–E.

## Components

| Component | Runs on | Runtime | Package |
|---|---|---|---|
| Hospital client | Hospital PCs (Windows, Linux) | the runner its plugs' format needs (ONNX Runtime or PyTorch on CPU), gRPC | `serving/client/` |
| Gateway | One AWS EC2 instance (P0) | gRPC, httpx, boto3; no model runtime | `serving/gateway/` |
| Worker | Modal Server, one deployment per release | the runner its Backbone's format needs (ONNX Runtime, PyTorch, TensorRT, Torch-TensorRT), uvicorn | `serving/worker/` |
| Importers | MedWeave (Backbone) and each hospital (its own plugs) | torch, onnx; TensorRT libraries for the TensorRT formats | `serving/importers/` |
| Release tool | Operator's machine | Modal CLI, boto3 | `serving/release/` |
| Contracts and wire | Everywhere | pydantic, numpy, protobuf | `serving/contract/`, `serving/wire/` |

## Locked decisions

Each is a **Proposed** entry in `docs/DECISIONS.md`, 2026-12-03, until the proposal is approved.

| # | Decision |
|---|---|
| L1 | Scope: serve the latest stable checkpoint of each model; training produces checkpoints. |
| L2 | MedWeave serves only models trained through MedWeave; open weights enter only as starting points trained through MedWeave. |
| L3 | Split serving: plugs on PCs, Backbone on workers; only cut tensors leave the PC; one request = one input. |
| L4 | What can be served is decided case by case (see "Serving cases"): A–E in scope, F–G later, H out. |
| L5 | No activation noise at inference. |
| L6 | Each served part is one file in the format its card names: ONNX, `torch.export`, TensorRT engine or Torch-TensorRT (2026-12-05). One runner class per format loads it after a SHA-256 check. Plugs are complete: a Head takes the input as the hospital's app has it, a Tail returns the final answer, and whatever lies between (e.g. PathCNN's ÷255 and softmax) is the adapter's choice. Only importers import training code. |
| L7 | Plug files stay at their hospital; MedWeave holds the Backbone and the plug cards (fingerprints) only. |
| L8 | A plug fits one release (its Backbone digest and cut contract). |
| L9 | Gateway P0: one EC2 instance with an Elastic IP, mutual TLS ended in the gateway process. Identity = the site id in the device certificate, issued by a CA used only for inference. A deny-list blocks lost devices. |
| L10 | Workers run as Modal **Servers**, not Functions, one deployment per release, no memory snapshots. |
| L11 | The serving manifest is an SSM parameter written by the release tool; the gateway polls it and never reads training's control store. |
| L12 | Latest stable only. Publishing makes a release latest; the previous one stays served for the handover window; withdrawing is rollback and takes effect within one poll interval. |
| L13 | 5 s end-to-end budget; success = predictions delivered within 5 s, per hospital. |
| L14 | Unreachable, busy or too slow: the PC queues the request (a reference to the input, never a tensor) and completes it later. |
| L15 | Criticality per model, taken from the serving manifest, never from a request. `CRITICAL`: at least two warm workers, reserved gateway capacity and its own per-site cap, sent first from the PC queue with faster retries and an alert if it waits. `ROUTINE`: scales to zero and yields to critical work. |
| L16 | Check once, send only bytes. The cut contract (ordered, named float32 tensors with fixed dims and a batch of 1) is fixed per release and checked when things load. A request carries `request_id`, `release_id` and the tensor bytes in contract order; per request only the tensor count and byte lengths are checked. No checksums (TLS covers integrity); no session, cache, generation, priority or per-request metadata fields. |
| L17 | Parity is measured, not assumed bit-exact: gate 1e-3 max absolute difference and 100% top-label agreement. MedWeave checks the Backbone file against PyTorch on the machine that serves it; each hospital checks its plugs with the PyTorch Backbone in both chains (2026-12-05). TF32 off on GPUs. |
| L18 | Serving lives in `serving/` and changes no training code. |
| L19 | Build the deployed path first; CI runs the same path on loopback. |

## Open decisions

| # | Decision | Default | Needed by |
|---|---|---|---|
| R1 | AWS and Modal regions | Depends on hospital countries. India: AWS `ap-south-1`, Modal `in` / `ap-south`. Singapore is not confirmed on Modal | 03 |
| R2 | Provider BAA/DPA | Required before any real patient data; P0 uses public PathMNIST only | before real data |
| R3 | Handover window | 24 h | 06 |
| R4 | Queue expiry | 24 h | 05 |
| R5 | Getting plug files onto PCs | P0: each hospital copies its release folder by hand | 06 |
| R6 | Code style: one module docstring, no inline comments (inference lead's rule) vs `global_rules.md` §3 | Inference lead's rule for `serving/`, recorded in global_rules | 01 |
| R7 | Who may reach the gateway's port | Allow-list of hospital egress addresses; if unknown, open 443 with mTLS only | 03 |

## Slices

```text
01 contracts and wire ──▶ 02 artifacts and importer ──▶ 03 deployed path ──┬──▶ 04 gateway protection ──┐
                                                                            ├──▶ 05 client queue ────────┼──▶ 07 acceptance
                                                                            └──▶ 06 release lifecycle ───┘
```

| Slice | Done when | Spec |
|---|---|---|
| 01 | Contract types and wire messages exist and are tested | [01-contracts-and-wire.md](01-contracts-and-wire.md) |
| 02 | The test checkpoint becomes a release in every CPU format; the served files match PyTorch | [02-artifacts-and-importer.md](02-artifacts-and-importer.md) |
| 03 | One image goes PC → AWS → Modal → PC correctly; CI runs the same path on loopback | [03-deployed-path.md](03-deployed-path.md) |
| 04 | Deny-list, fair share, deadline admission, security suite | [04-gateway-protection.md](04-gateway-protection.md) |
| 05 | Requests survive outages and restarts | [05-client-queue.md](05-client-queue.md) |
| 06 | Publish, handover, withdraw, expire | [06-release-lifecycle.md](06-release-lifecycle.md) |
| 07 | Gates A1–A7 with evidence | [07-acceptance.md](07-acceptance.md) |

**After P0:** known-answer probes; confidential compute; batching on the worker; several gateway
instances behind a TCP pass-through load balancer; automatic plug distribution; routing by predicted
finish time.

## Package layout and dependency direction

```text
serving/
  contract/     types and ids                     stdlib, pydantic
  wire/         proto, generated code, bytes      contract, numpy, protobuf, grpcio
  artifacts/    one runner per file format        contract; onnxruntime, torch, tensorrt (each only in its runner)
  importers/    training format → release         contract, artifacts, torch, onnx, split_learning, institution_data; tensorrt, torch_tensorrt (exporters)
  worker/       Backbone HTTP app, provider glue  contract, wire, artifacts, uvicorn
  gateway/      front door                        contract, wire, grpcio, httpx, boto3
  client/       hospital client, queue, CLI       contract, wire, artifacts, grpcio
  release/      operator tool                     contract, importers, provider glue, boto3
  deploy/       PKI script, AWS stack, install    —
```

`serving` imports nothing from `coordinator`. Only `serving/importers/` imports `split_learning` or
`institution_data`. Each runtime library is imported only by its own runner or exporter, and a runner is
imported only when its format is loaded, so a PC with ONNX plugs never imports torch. Tests in 01 and 02
check these rules by parsing imports and by loading an ONNX part in a fresh process.

## Invariants

| Invariant | Where it is enforced |
|---|---|
| Inputs and predictions never leave the PC | Wire messages carry only cut tensor bytes and two ids (01) |
| No tensor is stored or logged by the gateway or the worker | Logging rules and canary tests (03, 04); Modal Servers do not persist payloads (L10) |
| A part file is the file its card names | SHA-256 checked before any runtime reads the bytes. ONNX: separate weight files refused, no custom-op libraries. TensorRT: code embedded in an engine never runs. `torch.export` and Torch-TensorRT files are opened with pickle, so only the party that made them opens them: MedWeave's workers for the Backbone, the hospital's own PCs for its plugs (02). Protobuf parsing only on the wire |
| Identity is checked before anything else | Gateway check order (03, 04) |
| A plug is used only with its own release | Checked once when the client loads a release (03); every request names its release id, checked at the gateway and the worker |
| Training code and its tests are unchanged | Change maps in every slice list no training files |

## Research basis

Sources were checked on 2026-12-03; summaries are in `~/Downloads/MedWeave_Research_Sources/`.

- **Modal:** Functions keep inputs and outputs up to 7 days, Servers never write payloads to disk; a
  Server with no warm container answers 503; logs are stored in the US; memory snapshots are outside
  the BAA; India is a selectable region ([security](https://modal.com/docs/guide/security),
  [servers](https://modal.com/docs/guide/servers),
  [region selection](https://modal.com/docs/guide/region-selection)).
- **AWS:** the new NLB mTLS gives targets no certificate data; ALB mTLS identity headers are not
  documented as spoof-proof; API Gateway cannot carry gRPC
  ([NLB mTLS](https://docs.aws.amazon.com/elasticloadbalancing/latest/network/mutual-authentication.html),
  [ALB mTLS](https://docs.aws.amazon.com/elasticloadbalancing/latest/application/mutual-authentication.html)).
- **Formats:** TorchScript is deprecated since PyTorch 2.10; `torch.export.load` uses pickle; ONNX is
  self-describing and runs no code; onnxruntime is a 17–28 MB wheel with Python 3.14 builds.
- **Integrity:** TLS 1.3 protects every record with authenticated encryption, so a changed byte
  fails at the receiver ([RFC 8446 §5.2](https://www.rfc-editor.org/rfc/rfc8446#section-5.2)); a
  checksum inside the message adds nothing.
- **Measured here:** the test checkpoint exported to ONNX (opset 23) gives the same top class as PyTorch
  on all 7,180 PathMNIST test images, max absolute difference 5.7e-5. The exporter writes weights to
  separate `.data` files by default; importers must embed them.
- **Cut tensors can be inverted:** UnSplit (2022), FORA (CVPR 2024) and He et al. (ACSAC 2019)
  rebuild input images from what a split model sends; vision transformers are easier to invert than CNNs (DIA, CVPRW
  2024). Split generative models need a round trip per step and memory on the server (Petals, NeurIPS
  2023).
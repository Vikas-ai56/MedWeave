# 01 — Contracts and wire

**Status:** built on `feature/inference` · Grounded at `970e971` · Security-sensitive:
yes (defines what crosses the network) · Not gated · Depends on: nothing.

## Goal

Plain definitions every other slice uses: what a tensor, a cut contract, a model, a Backbone, a Head, a
Tail, a release and the serving manifest are; how releases get ids; and the messages between PC,
gateway and worker. No model runtime, no connections, no release-building rules.

**Check once, send only bytes.** Tensor names, number types and shapes are fixed by the release, so a
request carries only its two ids and the raw tensor bytes. Per request, only the tensor count and byte
sizes are checked.

## What 01 leaves to later slices

| Rule | Slice |
|---|---|
| A Head/Tail fits its Backbone and contract; at least one Head and one Tail per site, unique plug names; the release id matches the cards | `assemble` (02), and the client when it loads a release (03) |
| Parity report and its gate | 02 |
| Worker address rules, gateway checks, request id format | 03 |
| `Status` helpers (criticality on the wire) | 03, 05 |

## `serving/contract/` (pydantic)

Every type extends `FrozenModel` (`base.py`): frozen, strict (no silent conversions), unknown fields
refused. Invalid input raises `ValidationError`. JSON uses `model_dump_json()` and
`model_validate_json()`.

| File | Types | Validation |
|---|---|---|
| `tensors.py` | `DType` (`FLOAT32`, `UINT8`, `INT64`); `TensorSpec(name, dtype, shape)` with `nbytes`; `TensorSpecs` | shape starts with a batch of 1; dims positive |
| `formats.py` | `FileFormat` (`ONNX`, `TORCH_EXPORT`, `TENSORRT`, `TORCH_TENSORRT`); `part_file_name(name, file_format)` (`.onnx`, `.pt2`, `.engine`, `.pt2`) | one runner and one exporter per format (02) |
| `cards.py` | `Criticality` (`CRITICAL`, `ROUTINE`); `ModelCard(model_name, criticality)`; `CutContract(inputs, outputs)`; `BackboneCard(model_name, contract_id, file_format, file_sha256, checkpoint_sha256)`; `HeadCard(name, site_id, backbone_sha256, contract_id, inputs, file_format, file_sha256)`; `TailCard(name, site_id, backbone_sha256, contract_id, outputs, labels, file_format, file_sha256)`; `ReleaseManifest(release_id, model, contract, backbone, heads, tails, created_at)` | every list of tensors is non-empty with unique names; cut tensors are float32; a Tail's `labels` belong to one of its outputs and name each of its values |
| `serving_manifest.py` | `ServedRelease(release_id, contract, site_ids, worker_url)`; `ServedModel(model_name, criticality, latest, previous, previous_until)`; `ServingManifest(version, models)` | `previous` and `previous_until` set together; model names and release ids unique |
| `ids.py` | `contract_id(contract)`; `release_id(model, contract, backbone, heads, tails)` | SHA-256 of canonical JSON (sorted keys, no spaces, UTF-8). A release id leaves out `release_id` and `created_at`, so the same cards always give the same id |

The order of a contract's tensors is the order they travel in. `UINT8` and `INT64` are only for a Head's own
inputs (image pixels, token ids), which never leave the PC. Plugs are not limited to one image in
and class probabilities out: a Head can take several inputs, and a Tail can return a score or an
embedding without labels. Each part card names its own file format, so a site may serve ONNX plugs
next to a TensorRT Backbone. `BackboneCard.checkpoint_sha256` names the checkpoint the Backbone file was
made from; hospitals must check their plugs against that checkpoint (02).

## Wire (`protos/serving/wire/inference.proto` → `serving/wire/`)

Package `medweave.inference.v1`, generated with the pinned `grpcio-tools==1.81.2`.

```text
service Inference { Forward(ForwardRequest) → ForwardReply;  Status(StatusRequest) → StatusReply }
ForwardRequest { request_id, release_id, repeated bytes tensors }
ForwardReply   { request_id, release_id, repeated bytes tensors }
StatusReply    { repeated ReleaseStatus releases }
ReleaseStatus  { model_name, release_id, latest, Criticality criticality }
```

| Not in the messages | Why |
|---|---|
| Tensor names, types, shapes | The release fixes them |
| Checksums | TLS already authenticates every byte (RFC 8446 §5.2) |
| `model_name`, `contract_id` in a request | The release id fixes both |
| Site, device, patient data | Identity comes from the certificate |
| Deadline, priority | gRPC carries the deadline; the serving manifest decides a model's class |

The gateway forwards the same `ForwardRequest` bytes to the worker over HTTPS (`POST /v1/forward`).

| File | Functions |
|---|---|
| `tensor_bytes.py` | `to_bytes(arrays, specs)`: each array's raw bytes in contract order. `from_bytes(payloads, specs)`: checks the count and each size, then reads each payload in place as an array (no copy); else `TensorSizeError` |
| `messages.py` | `make_request(release_id, payloads)` with a fresh UUID; `make_reply(request, payloads)` echoing both ids; `reply_matches(request, reply)` |

Raw float32 is the smallest lossless form short of compression: 25,088 bytes each way for PathCNN v1.
gRPC's gzip or float16 are later options if measurements (07) show the network matters.

## Files

| Path | Change |
|---|---|
| `serving/__init__.py`, `serving/README.md` | new |
| `serving/contract/`: `base.py`, `tensors.py`, `formats.py`, `cards.py`, `serving_manifest.py`, `ids.py`, `__init__.py` | new (`formats.py` and the card format fields added with the runtimes, 2026-12-05) |
| `protos/serving/wire/inference.proto`; generated `serving/wire/inference_pb2.py` (messages only; slice 03 adds the gRPC stub file) | new; never edited by hand |
| `serving/wire/`: `tensor_bytes.py`, `messages.py`, `__init__.py` | new |
| `tests/unit/serving/`: `conftest.py`, `test_import_rules.py`, `contract/test_{tensors,cards,serving_manifest,ids}.py`, `wire/test_{tensor_bytes,messages,generated_code}.py` | new |
| `protos/README.md` (row + regeneration command), `ruff.toml` (skip generated files), `requirements.txt` (`pydantic==2.14.3`) | small edits |

No training file changes.

## Tests (31)

- Sizes: 25,088 bytes each way for PathCNN v1; refused shapes.
- Contract: refuses an empty side, a uint8 cut tensor, duplicate names.
- Plugs: a two-input int64 Head and an unlabelled embedding Tail are valid; labels for an unknown
  output or with the wrong count are refused.
- Bytes per value for uint8 and int64.
- JSON round trip of a release manifest and a serving manifest.
- Serving manifest: `previous` needs `previous_until`; unique model names and release ids.
- Ids: key order does not matter; any tensor or order change gives a new contract id; a release id
  ignores the time and changes when a card changes.
- Tensor bytes: exact round trip, contract order, read without a copy, wrong count or size refused.
- Messages: fresh request ids; a reply matches only its own request.
- `inference_pb2.py` equals a fresh generation; messages have exactly the fields above.
- Import rules: `serving/contract` needs only stdlib and pydantic; `serving` never imports
  `coordinator`; only `serving/importers/` may import training packages; each runtime library is
  imported only by its own runner or exporter (02).

## Done when

All tests pass on Linux CI.
